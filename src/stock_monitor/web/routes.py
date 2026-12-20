"""Web 路由：首页、自选、选股、决策、复盘。"""
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .. import alerts, analyzer, cache, instruments, intraday, jobs, monitor, quotes as watch_quotes, trading_days
from .. import t_ledger, styles
from ..backfill import MAX_DAYS as BACKFILL_MAX_DAYS
from ..config import get_settings
from ..datasource import em, market, stock
from ..db import get_db, get_setting, loads, today
from ..review import diagnostics, evaluator, inputs, stats, triggers
from . import live

log = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory=str(__import__("pathlib").Path(__file__).parent / "templates"))


def money(value, signed: bool = False) -> str:
    """金额千分位格式化：1000000 -> 1,000,000；signed 加正负号。"""
    if value is None:
        return "—"
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:,.0f}"


templates.env.filters["money"] = money
templates.env.globals.update(styles=styles, strategy_choices=analyzer.choices)

DECISION_BADGE = {"buy": "买入", "hold": "观望", "avoid": "回避", "pending": "待核实"}
# 持仓应对动作 → (徽章样式类, 文案)；约束源是 Decision.holder_action 的 pattern
HOLDER_BADGE = {"exit": ("avoid", "离场"), "reduce": ("hold", "减仓"), "hold": ("buy", "持有")}


# —— A2 自选股行序（DECISION-6）：有真实持仓 > 今日已有新决策 > 今日异动 > 其他。
# 「今日异动」定义写死（可解释，不搞隐藏口径）：|今日涨跌幅| ≥ 3% 或 量比 ≥ 2。
ACTIVE_PCT = 3.0
ACTIVE_VOLUME_RATIO = 2.0
ROW_CLS = {0: "row-holding", 1: "row-today", 2: "row-active", 3: "row-other"}


def _row_group(row: dict) -> int:
    """行序分组键（0 最高）。组内次序由既有 added_at DESC 顺序经稳定排序保留。"""
    if row.get("cost_price") and row.get("quantity"):
        return 0
    la = row.get("latest_analysis")
    if la and la["created_at"] >= today() and la.get("strategy_version") != "mock":
        return 1
    spot, ind = row.get("spot") or {}, row.get("indicators") or {}
    pct, vr = spot.get("pct_change"), ind.get("volume_ratio")
    if (pct is not None and abs(pct) >= ACTIVE_PCT) or (vr is not None and vr >= ACTIVE_VOLUME_RATIO):
        return 2
    return 3


def _tech_summary(ind: dict | None) -> tuple[str, str, str]:
    """技术面一句话结论（DECISION-6，替代 5日/均线/MACD/RSI/量比 五列裸数字）。

    规则：均线多头且（MACD 金叉或红柱）=转强；空头且（死叉或绿柱）=转弱；其余=震荡。
    结论格式如「转强 · 金叉 · RSI38」；原始数值进 title 提示。指标缺失 =（"—", "", "muted"）。
    单点指标快照算不出价格-指标背离，不做「背离」承诺（TA-6）。
    """
    if not ind:
        return "—", "", "muted"
    bull = bool(ind.get("ma_bullish"))
    cross = ind.get("macd_cross")
    hist = ind.get("macd_hist")
    if bull and (cross == "golden" or (hist is not None and hist > 0)):
        trend, cls = "转强", "up"
    elif not bull and (cross == "dead" or (hist is not None and hist < 0)):
        trend, cls = "转弱", "down"
    else:
        trend, cls = "震荡", "muted"
    parts = [trend]
    if cross == "golden":
        parts.append("金叉")
    elif cross == "dead":
        parts.append("死叉")
    if ind.get("rsi14") is not None:
        parts.append(f"RSI{round(ind['rsi14'])}")

    def _fmt(v, suffix=""):
        return "—" if v is None else f"{v}{suffix}"

    def _fmt_signed(v, suffix=""):
        return "—" if v is None else f"{v:+}{suffix}"

    title = (f"5日 {_fmt_signed(ind.get('pct_change_5d'), '%')} · 均线{'多头' if bull else '空头'}"
             f" · MACD柱 {_fmt(ind.get('macd_hist'))} · RSI14 {_fmt(ind.get('rsi14'))}"
             f" · 量比 {_fmt(ind.get('volume_ratio'))}")
    return " · ".join(parts), title, cls


def _watch_analyses(fields, *, show_selected=False):
    """只取最新正式决策。历史回填、试跑和测试记录不挤掉自选结论。"""
    version = analyzer.default_version()
    # 单次指定的正式分析应在自选页可见，不计作默认模式的定时任务。
    selected = """OR (CASE WHEN json_valid(snapshot)
        THEN json_extract(snapshot,'$.strategy_context.user_selected') END = 1)""" if show_selected else ""
    with get_db() as db:
        return db.execute(f"""
            SELECT {fields} FROM watchlist w
            JOIN analyses a ON a.id = (
                SELECT id FROM analyses
                WHERE symbol = w.symbol AND source = 'live' AND strategy_version != 'mock'
                  AND ({styles.entry_sql(version)} = ? {selected})
                ORDER BY created_at DESC, id DESC LIMIT 1
            )""", (version,)).fetchall()


def _latest_analysis_map() -> dict[str, dict]:
    fields = """a.symbol, a.id, a.decision, a.confidence, a.holder_action, a.entry_trigger,
                a.created_at, a.strategy_version"""
    return {r["symbol"]: {**dict(r), "strategy_label": styles.label(r["strategy_version"])}
            for r in _watch_analyses(fields, show_selected=True)}


def _saved_indicators():
    """历史技术面带日期，不参与现价、异动排序或分析。"""
    rows = _watch_analyses("a.symbol, a.snapshot")
    saved = {}
    for row in rows:
        try:
            data = (loads(row["snapshot"]) or {}).get("stock") or {}
            indicators = data.get("indicators") or {}
            if indicators.get("date"):
                saved[row["symbol"]] = (indicators["date"], *_tech_summary(indicators))
        except (ValueError, TypeError, AttributeError):
            continue
    return saved


def _watchlist_rows() -> tuple[list[dict], bool]:
    """看板自选股行，返回 (rows, ctx_loading)。

    行序（DECISION-6）：有真实持仓 > 今日已有新决策 > 今日异动 > 其他（异动定义见
    ACTIVE_PCT/ACTIVE_VOLUME_RATIO 注释）；组内保持添加时间倒序。
    冷启动（DECISION-10）：不阻塞等待行情——只取缓存中已就绪的上下文（cache.peek），
    未命中的行先出骨架（spot/indicators 为 None，页面显示「行情加载中…」），同时后台
    线程预热，由 5 秒行情轮询与退避式局部表格刷新接上。
    """
    with get_db() as db:
        watch = [dict(r) for r in db.execute("SELECT * FROM watchlist ORDER BY added_at DESC").fetchall()]
    latest_map = _latest_analysis_map()
    rows, cold = [], []
    symbols = sorted(w["symbol"] for w in watch)
    batch = cache.peek_stale(watch_quotes.key(symbols))
    boards = cache.peek("boards") or {}
    halted = cache.peek("page:halted") or set()
    saved = None
    for w in watch:
        sym = w["symbol"]
        ctx = cache.peek(f"ctx:{sym}")
        pending = ctx is None and not cache.peek(f"ctx_failed:{sym}")
        if pending:
            cold.append(sym)
        row = {**w, **(ctx or {}), "latest_analysis": latest_map.get(sym), "pending": pending}
        if batch and sym in batch["quotes"]:
            row["spot"] = batch["quotes"][sym]
        row["halted"] = sym in halted or row.get("halted", False)
        if not row.get("industry"):
            row["industry"] = cache.peek(f"industry:{sym}") or (cache.peek(f"profile:{sym}") or {}).get("industry")
        board = market._match_board([row.get("industry")], boards)
        if board and isinstance(board.get("pct_change"), (int, float)):
            row["board_today"] = board
        if not row.get("indicators"):
            row["indicators"] = cache.peek(f"ind:{sym}")
        row["tech"], row["tech_title"], row["tech_cls"] = _tech_summary(row.get("indicators"))
        if not row["indicators"]:
            if saved is None:
                saved = _saved_indicators()
            if sym in saved:
                row["saved_date"], row["tech"], row["tech_title"], _ = saved[sym]
        row["row_cls"] = ROW_CLS[_row_group(row)]
        # 批量分析默认勾选（DECISION-11）：今日未分析者优先 + 有真实持仓优先；
        # 规则随页面一句话说明，用户可自行增减。mock 分析不算"今日已分析"（口径同 DECISION-1）。
        la = row.get("latest_analysis")
        row["analyzed_today"] = bool(la and la["created_at"] >= today() and la.get("strategy_version") != "mock")
        row["batch_default"] = bool(row.get("cost_price") and row.get("quantity")) or not row["analyzed_today"]
        rows.append(row)
    if cold:
        _warm_async(cold)
    rows.sort(key=_row_group)  # 稳定排序：组内保持 added_at DESC
    return rows, bool(cold)


# —— A6 冷启动预热（DECISION-10）：启动（lifespan）与调度器 warm 任务共用的入口；
# 请求路径上的骨架兜底也走 _warm_async（同一时刻仅一个预热线程，防并发页面重复拉行情）。
_warm_lock = threading.Lock()
_warm_active = False


def warm_dashboard_cache(symbols: list[str] | None = None) -> dict:
    """只预热页面需要的字段。行情与指标并行，逐行发布，单股失败短暂退避。"""
    full = symbols is None
    if symbols is None:
        symbols = sorted(_watchlist_names())

    def warm_one(symbol):
        try:
            ctx = market.dashboard_context(symbol)
            if ctx.get("indicators") or ctx.get("spot"):
                cache.store(f"ctx:{symbol}", get_settings().refresh_minutes * 60, ctx)
                return True
        except Exception as exc:
            log.warning("预热 %s 失败: %s", symbol, exc)
        cache.store(f"ctx_failed:{symbol}", 30, True)
        return False

    with ThreadPoolExecutor(max_workers=5) as pool:
        if full and symbols:
            pool.submit(watch_quotes.snapshot, symbols)
        ok = sum(pool.map(warm_one, symbols))
    log.info("自选股指标预热完成：%d 成功 / %d 失败", ok, len(symbols) - ok)
    return {"ok": ok, "fail": len(symbols) - ok, "total": len(symbols)}


def _warm_async(symbols: list[str] | None = None) -> None:
    """后台线程预热（不阻塞页面响应）；同一时刻仅一个预热线程。

    服务启动（main.lifespan）、调度器 warm 任务与请求路径骨架兜底共用本入口，
    symbols=None 表示预热全部自选。
    """
    global _warm_active
    with _warm_lock:
        if _warm_active:
            return
        _warm_active = True

    def _run():
        global _warm_active
        try:
            if symbols is None:
                _overview()
            warm_dashboard_cache(symbols)
        finally:
            with _warm_lock:
                _warm_active = False

    threading.Thread(target=_run, daemon=True, name="ctx-warm").start()


def _today_brief(now_dt=None, *, calendar_state="sync", trade_date=None) -> dict:
    """A1 今日要点区聚合（DECISION-5）：看板顶部只放今日真事，旧时间戳不冒充今日。

    - 日循环状态三态读 settings 键 daily_cycle_at（scheduler.run_daily_cycle 完成时写入）：
      今日已跑 / 今日未跑（含 15:20 自动执行提示）/ 暂无执行记录（不显示误导性的"未知"）。
    - 盘前态（L4B-1：工作日 now<09:25 即按盘前渲染，不依赖日历当日确认——is_trade_date
      要等 09:15 集合竞价才有当日数据，8:50 打开不能落成"今日未跑"警报）：昨日决策摘要
      （持仓股逐只列决策+结论）与做T计划 09:25 生成；不显示"今日新决策"等盘前
      不存在的内容（N-1 教训）。
    - 非交易日态（L4B-4）：日历确认非交易日且已出盘前窗口（周末全天/节假日 09:25 后）
      → cycle 显示"今日非交易日"，不出"未跑"警报、不渲染"可点分析"邀请。
    - 逐项容错：任何单项查询失败置空并记日志，不阻断整个区块。
    """
    from datetime import datetime, time as dtime

    now_dt = now_dt or datetime.now()
    tday = today()
    brief: dict = {
        "today": tday, "premarket": False, "calendar_confirmed": False, "non_trading": False,
        "cycle": None,
        "n_today": 0, "n_buy": 0, "buys": [], "threshold": None,
        "yesterday": None, "tplan_note": "09:25 准备持仓报价，最早 09:45 按分时评估做 T（持仓股）",
    }
    if calendar_state == "sync":
        try:
            trade_date = trading_days.is_trade_date(tday)
        except Exception as e:
            log.warning("今日要点·交易日判定失败: %s", e)
            calendar_state = "failed"
    brief["calendar_state"] = calendar_state
    confirmed = bool(trade_date)
    brief["calendar_confirmed"] = confirmed
    brief["premarket"] = now_dt.weekday() < 5 and now_dt.time() < dtime(9, 25)
    brief["non_trading"] = trade_date is False and not brief["premarket"]
    if brief["premarket"]:
        if confirmed:
            brief["tplan_note"] = "09:25 准备持仓报价，最早 09:45 按分时评估做 T（持仓股）"
        else:
            brief["tplan_note"] = "09:25 准备持仓报价，最早 09:45 按分时评估做 T（持仓股；今日是否交易日以日历确认为准）"
        # 昨日决策摘要：最近一个有分析记录的交易日（不含 mock，口径同 DECISION-1）；
        # 持仓股逐只列决策+一句话结论（L4B-1：纯计数看不出"我的票昨天怎么说"）
        try:
            dv = analyzer.default_version()
            with get_db() as db:
                row = db.execute(
                    f"""SELECT MAX(substr(created_at, 1, 10)) AS d FROM analyses
                       WHERE source = 'live' AND decision!='pending' AND {styles.entry_sql(dv)} = ? AND created_at < ?""",
                    (dv, tday)).fetchone()
                day_rows = []
                holding_syms: set[str] = set()
                if row and row["d"]:
                    day_rows = [dict(r) for r in db.execute(
                        f"""SELECT id, symbol, name, decision, confidence, summary, created_at
                           FROM analyses
                           WHERE source = 'live' AND decision!='pending' AND {styles.entry_sql(dv)} = ? AND substr(created_at, 1, 10) = ?
                           ORDER BY created_at, id""", (dv, row["d"])).fetchall()]
                    holding_syms = {r["symbol"] for r in db.execute(
                        """SELECT symbol FROM watchlist
                           WHERE cost_price IS NOT NULL AND quantity IS NOT NULL""").fetchall()}
            if day_rows:
                latest: dict[str, dict] = {}
                for r in day_rows:  # id 升序遍历，同股留最新一条
                    latest[r["symbol"]] = r
                holdings = []
                for r in latest.values():
                    if r["symbol"] not in holding_syms:
                        continue
                    r = dict(r)
                    text = r["summary"] or ""
                    r["summary"] = text[:60] + ("…" if len(text) > 60 else "")
                    holdings.append(r)
                holdings.sort(key=lambda r: r["symbol"])
                brief["yesterday"] = {
                    "date": day_rows[0]["created_at"][:10], "n": len(day_rows),
                    "buys": sum(1 for r in day_rows if r["decision"] == "buy"),
                    "holdings": holdings,
                }
        except Exception as e:
            log.warning("今日要点·昨日摘要查询失败: %s", e)
    # 日循环状态三态（今天 15:20 定时与手动「跑一轮」共用写键，读侧只认当日记录）
    try:
        raw = get_setting("daily_cycle_at")
        data = loads(raw) if raw else None
        if data and data.get("date") == tday:
            brief["cycle"] = {"state": "run", **data}
        elif data:
            brief["cycle"] = {"state": "not_run", "last_date": data.get("date"), "last_time": data.get("time")}
        else:
            brief["cycle"] = {"state": "missing"}
    except Exception as e:
        log.warning("今日要点·日循环状态读取失败: %s", e)
        brief["cycle"] = {"state": "missing"}
    # 非交易日（L4B-4）："未跑/暂无记录"都不算警报——日循环本就不在非交易日执行
    if brief["non_trading"] and brief["cycle"] and brief["cycle"]["state"] != "run":
        brief["cycle"] = {"state": "non_trading"}
    if not brief["premarket"]:
        try:
            # 只计算当前正式策略的实时决策，试跑及历史回填单列。
            dv = analyzer.default_version()
            with get_db() as db:
                today_rows = [dict(r) for r in db.execute(
                    f"""SELECT id, symbol, name, decision, confidence, holder_action, reasons, created_at
                       FROM analyses
                       WHERE created_at >= ? AND {styles.entry_sql(dv)} = ? AND source = 'live' AND decision!='pending' ORDER BY id DESC""",
                    (tday, dv)).fetchall()]
            for r in today_rows:
                try:
                    r["reasons"] = (loads(r["reasons"]) or [])[:2]  # 一句话理由取前 1~2 条
                except Exception:
                    r["reasons"] = []
            brief["n_today"] = len(today_rows)
            brief["buys"] = [r for r in today_rows if r["decision"] == "buy"]
            brief["n_buy"] = len(brief["buys"])
        except Exception as e:
            log.warning("今日要点·今日决策查询失败: %s", e)
        # 仅统计同模型与模板、已满 T+5 的有效实时记录。
        try:
            from .. import iterate

            version = analyzer.default_version()
            th = iterate.threshold_status("v1" if version == "auto" else version)
            brief["threshold"] = {
                "version": th["version"],
                "span": th["days_span"], "days_total": iterate.MIN_TRADE_DAYS,
                "tracked": th["tracked"], "tracked_total": iterate.MIN_TRACKED_DECISIONS,
                "ok": th["ok"], "eta_days": th["eta_days"],
            }
        except Exception as e:
            log.warning("今日要点·门槛进度读取失败: %s", e)
    return brief


def _redirect(url: str, err: str | None = None, msg: str | None = None) -> RedirectResponse:
    from urllib.parse import quote

    sep = "&" if "?" in url else "?"  # url 可能已带透传的排序 query（_bottom_back），此时用 &
    if err:
        url = f"{url}{sep}err={quote(err)}"
    elif msg:
        url = f"{url}{sep}msg={quote(msg)}"
    return RedirectResponse(url, status_code=303)


def _page_back(request: Request, base: str) -> str:
    """回跳地址：透传当前 query（剔除 err/msg）。

    排序/筛选状态以服务端 query 参数为唯一事实源（TA-9）——POST 表单 action 已带
    query（L2B-1），处理器回跳经本函数保形；刷新/回退同样不丢。
    """
    from urllib.parse import urlencode

    keep = {k: v for k, v in request.query_params.items() if k not in ("err", "msg")}
    return f"{base}?{urlencode(keep)}" if keep else base


def _bottom_back(request: Request) -> str:
    """/bottom 回跳地址（见 _page_back）。"""
    return _page_back(request, "/bottom")


# —— A3/A4 服务端排序（DECISION-7/8）：query 参数白名单校验防注入，非法值回退默认。
# key → 行字段名；抄底名单与扫描候选各有一套字段。方向缺省取每键最有用的方向
# （如近20日跌幅默认升序=最深优先、连续未涨默认降序=最久优先）。
BOTTOM_SORT_FIELDS = {
    "near20_pct": "drop_20d",     # 近20日跌幅
    "stall_days": "consec_down",  # 连续未涨天数
    "ma20_bias": "bias_ma20",     # MA20乖离
    "drawdown": "drawdown_80d",   # 80日回撤
}
SCAN_SORT_FIELDS = {"pct_change": "pct_change", "price": "price"}
PER_KEY_DEFAULT_DIR = {"near20_pct": "asc", "stall_days": "desc", "ma20_bias": "asc",
                       "drawdown": "asc", "pct_change": "desc", "price": "desc"}
# 方向下拉的人话标签：(asc, desc)。注意回撤/跌幅存的是负值，"最深"=数值最小=升序
SORT_DIR_LABELS = {
    "near20_pct": ("跌幅最深优先", "跌幅最浅优先"),
    "stall_days": ("最少优先", "最久优先"),
    "ma20_bias": ("最低优先", "最高优先"),
    "drawdown": ("回撤最深优先", "回撤最浅优先"),
    "pct_change": ("涨幅最高优先", "跌幅最深优先"),
    "price": ("股价最高优先", "股价最低优先"),
}
# 懒加载分页（L4B-2：保序截断，第 1 行仍是答案；631 行全渲染手机不可接受）
FLAT_PAGE = 50   # 平铺排序视图首屏行数
GROUP_PAGE = 100  # 分组/平铺「加载更多」每页行数


def parse_sort(sort: str | None, direction: str | None, fields: dict) -> tuple[str, str] | None:
    """排序 query 参数白名单校验（A3/A4 共用）。非法/缺省返回 None（=不排序的默认视图）。"""
    if not sort or sort not in fields:
        return None
    d = direction if direction in ("asc", "desc") else PER_KEY_DEFAULT_DIR[sort]
    return sort, d


def sort_rows(rows: list[dict], key: str, direction: str, fields: dict) -> list[dict]:
    """按白名单字段全场平铺排序（展示层纯函数；字段值缺失按 0，watch_rows 已有默认值兜底）。"""
    field = fields[key]
    return sorted(
        rows,
        key=lambda r: r.get(field) if r.get(field) is not None else 0.0,
        reverse=(direction == "desc"),
    )


def _sort_th_links(sort_key: str | None, sort_dir: str | None, base: str, fields: dict) -> dict:
    """表头排序链接：当前列=点击反向切换（带 ▲▼ 标记）；其他列=该键默认方向。"""
    links = {}
    for key in fields:
        if sort_key == key:
            d = "desc" if sort_dir == "asc" else "asc"
            links[key] = {"href": f"{base}?sort={key}&dir={d}",
                          "mark": "▲" if sort_dir == "asc" else "▼"}
        else:
            links[key] = {"href": f"{base}?sort={key}&dir={PER_KEY_DEFAULT_DIR[key]}", "mark": ""}
    return links


def _overview():
    value, state = live.read("market_overview", market.market_overview)
    if value is None:
        # 批量快照先就绪时不等八条趋势线。保留 loading 标记，趋势到达后再局部补齐。
        snapshot = [dict(r, pct_change_5d=None) for r in cache.peek("idx_spot:all") or []
                    if isinstance(r.get("pct_change"), (int, float))]
        value = {"china": [r for r in snapshot if r["name"] in market.CHINA_INDICES],
                 "overseas": [r for r in snapshot if r["name"] in market.OVERSEAS_INDICES],
                 "usdcny": None}
    return value, state


def _boards():
    return live.read("boards", lambda: cache.cached_fallback("boards", 120, em.all_boards, dict))


def _bottom_boards():
    from .. import bottom as bottom_mod

    return live.read("bottom:boards", bottom_mod.board_map)


@router.get("/monitor", response_class=HTMLResponse)
def monitor_page(request: Request, err: str | None = None, msg: str | None = None, tplan: str | None = None):
    """自选管理与实时监控。外部行情不阻塞页面。"""
    rows, ctx_loading = _watchlist_rows()
    settings = get_settings()
    plan=intraday.current_plan(tplan) if tplan and tplan in {r["symbol"] for r in rows} else None
    when=stock._now()
    return templates.TemplateResponse(
        request, "monitor.html",
        {
            "rows": rows, "ctx_loading": ctx_loading, "version": analyzer.default_version(),
            "tplan_manual": settings.shared_mode,
            "tplan": plan, "t_rounds": t_ledger.detail(tplan) if plan else [],
            "t_preview": getattr(request.state,"t_preview",None) if plan and getattr(request.state,"t_token",None)==plan["plan"]["revision"] else None,
            "t_closed": when.hour>=15,
            "t_old": plan and intraday.outdated(plan["plan"],when),
            "quote_snapshot": cache.peek_stale(watch_quotes.key(sorted(r["symbol"] for r in rows))),
            "err": err, "msg": msg,
            "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE,
            "alerts": alerts.today_alerts(), "t_events": intraday.today_events(), "t_event_label": intraday.EVENT_LABEL,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
            # 批量分析成本估算常量（DECISION-11：「约 X~Y 元（估算）」，仅估算展示）
            "cost_min": settings.llm_cost_est_min, "cost_max": settings.llm_cost_est_max,
        },
    )


@router.get("/jobs/status")
def jobs_status():
    return JSONResponse(jobs.summary(), headers={"Cache-Control": "no-store"})


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    accepted = jobs.cancel(job_id)
    return JSONResponse({"accepted": accepted}, status_code=202 if accepted else 409)


@router.post("/watchlist/add")
def watchlist_add(request: Request, symbol: str = Form(...)):
    """添加自选（DECISION-3 无效代码拦截）：行情源必须真实返回名称，否则拒绝不入库。"""
    symbol = symbol.strip()
    wants_json = "application/json" in request.headers.get("accept", "")

    def reject(message, status=400):
        if wants_json:
            return JSONResponse({"error": message}, status_code=status)
        return _redirect("/monitor", err=message)

    try:
        from ..datasource import stock as ds

        symbol, _ = ds.normalize_symbol(symbol)
        name = instruments.name(symbol)
        if not name:
            name = ds.fetch_name(symbol)
    except ValueError:
        return reject(f"代码格式无效：{symbol}（应为 6 位数字，如 600519）")
    except Exception as e:
        log.warning("添加自选拉取行情失败 %s: %s", symbol, e)
        return reject(f"行情源暂时不可用，未能确认 {symbol}，请稍后重试", 503)
    if not name.strip() or name.strip() == symbol:  # 名称缺失回退为代码本身 = 行情源查无此股
        return reject(f"代码无效或行情源查无此股：{symbol}，未添加")
    with get_db() as db:
        db.execute(
            "INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, datetime('now','localtime')) "
            "ON CONFLICT(symbol) DO UPDATE SET name = excluded.name",
            (symbol, name),
        )
    if wants_json:
        return JSONResponse({"ok": True, "symbol": symbol, "name": name})
    return _redirect("/monitor")


@router.post("/watchlist/{symbol}/delete")
def watchlist_delete(symbol: str):
    with get_db() as db:
        monitor.remove(db, symbol)
        db.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,))
    cache.invalidate(f"ctx:{symbol}")
    return _redirect("/monitor")


@router.post("/watchlist/{symbol}/holding")
def watchlist_holding(symbol: str, cost_price: str = Form(""), quantity: str = Form(""),
                      entry_date: str = Form("")):
    """录入/清除真实持仓（成本/数量/买入日期）。空值存 NULL=无持仓；仅作决策输入，不接券商。"""
    from datetime import date
    from math import isfinite

    cost_price, quantity, entry_date = cost_price.strip(), quantity.strip(), entry_date.strip()
    cost = qty = None
    if cost_price or quantity or entry_date:
        if not cost_price or not quantity:
            return _redirect("/monitor", err="成本与股数需同时填写，清除持仓请将三项都留空")
        try:
            cost, qty = float(cost_price), float(quantity)
            if not (isfinite(cost) and cost > 0 and qty.is_integer() and 0 < qty <= 1e12):
                raise ValueError
        except ValueError:
            return _redirect("/monitor", err="成本须为正数，股数须为正整数")
        if entry_date:
            try:
                if date.fromisoformat(entry_date).isoformat() != entry_date or entry_date > today():
                    raise ValueError
            except ValueError:
                return _redirect("/monitor", err="买入日期须为有效的日期且不能晚于今天")
    with get_db() as db:
        row = db.execute("SELECT symbol FROM watchlist WHERE symbol = ?", (symbol,)).fetchone()
        if row is None:
            return _redirect("/monitor", err=f"自选股不存在: {symbol}")
        db.execute(
            "UPDATE watchlist SET cost_price = ?, quantity = ?, entry_date = ? WHERE symbol = ?",
            (cost, qty, entry_date.strip() or None, symbol),
        )
    cache.invalidate(f"ctx:{symbol}")
    return _redirect("/monitor", msg=f"{symbol} 持仓已保存")


@router.post("/watchlist/{symbol}/tplan")
def watchlist_tplan(symbol: str):
    """在当前分时窗口内共享同股研判。"""
    symbol = symbol.strip()
    if not re.fullmatch(r"[0-9]{6}", symbol):
        return _redirect("/monitor", err="请输入有效股票代码")
    try:
        plan = intraday.generate_plan(symbol)
    except intraday.PlanUnavailable as exc:
        return _redirect("/monitor",err=str(exc))
    except Exception as exc:
        log.exception("做T计划生成失败 %s: %s", symbol, type(exc).__name__)
        return _redirect("/monitor", err="做T计划生成异常，未采用本次结果。")
    if plan is None:
        return _redirect("/monitor", err=f"{symbol} 未录入持仓（成本+股数），不生成做T计划")
    return _redirect(f"/monitor?tplan={symbol}#tplan")


@router.post("/watchlist/{symbol}/tcalc")
def t_calc(
    request: Request,
    symbol: str,
    token: str = Form(),
    qty: int = Form(),
    sellable: int = Form(),
    cash: str = Form(),
    fees: str = Form(),
    slip: str = Form(),
):
    if not re.fullmatch("[0-9]{6}", symbol):
        return _redirect("/monitor", err="股票代码无效")
    row = intraday.current_plan(symbol)
    if not row or row["plan"]["revision"] != token:
        return _redirect("/monitor", err="行情已更新，请重新测算")
    try:
        request.state.t_token = token
        request.state.t_preview = t_ledger.preview(
            row["plan"], qty, sellable, cash, fees, slip
        )
    except ValueError as exc:
        return _redirect("/monitor?tplan=" + symbol, err=str(exc))
    return monitor_page(request, tplan=symbol)


@router.post("/watchlist/{symbol}/tfill")
def t_fill(
    symbol: str,
    token: str = Form(),
    version: int = Form(),
    side: str = Form(),
    qty: int = Form(),
    price: str = Form(),
    fee: str = Form(),
    estimate2: str = Form("0"),
    sellable: int = Form(0),
):
    if not re.fullmatch("[0-9]{6}", symbol):
        return _redirect("/monitor", err="股票代码无效")
    try:
        t_ledger.record(
            symbol, token, version, side, qty, price, fee, estimate2, sellable
        )
    except ValueError as exc:
        return _redirect("/monitor?tplan=" + symbol, err=str(exc))
    return _redirect(f"/monitor?tplan={symbol}#tplan")


@router.get("/intraday/events")
def intraday_events():
    """今日做T触发事件 + 提醒中心警报（看板 30 秒轮询，DECISION-15 提醒区数据源）。"""
    from datetime import datetime

    from .. import alerts

    return JSONResponse(
        {"events": intraday.today_events(), "alerts": alerts.today_alerts(),
         "time": datetime.now().strftime("%H:%M:%S")}
    )


def _run_batch(symbols: list[str], names: dict[str, str], version: str | None = None,
               task_label: str = "批量分析") -> str:
    """逐只分析并记录进度，版本试跑和常规分析共用同股互斥。"""
    done = partial = 0
    failures: list[dict] = []
    jobs.report(total=len(symbols), done=0, failed=0, current_label="", failures=failures)
    for sym in symbols:
        label = names.get(sym, sym)
        jobs.report(current_label=label)
        if not jobs.try_acquire_symbol(sym, task_label):
            # L2C-3/L2C-5：跳过文案带实际占用者（可能是日循环/精选/单股），不再只说"单股分析"
            failures.append({"symbol": sym, "name": label,
                             "reason": f"该股正由「{jobs.symbol_owner(sym)}」分析，本轮跳过"})
            jobs.report(done=done, failed=len(failures), failures=failures, partial=partial)
            continue
        try:
            if version and task_label == "批量分析":
                record = analyzer.analyze(sym, strategy_version=version, user_selected=True)
            else:
                record = analyzer.analyze(sym, strategy_version=version) if version else analyzer.analyze(sym)
            if isinstance(record, dict) and record.get("decision") == "pending":
                partial += 1
            else:
                done += 1
        except Exception as e:
            log.exception("批量分析失败 %s: %s", sym, e)
            failures.append({"symbol": sym, "name": label, "reason": jobs.classify_error(str(e))})
        finally:
            jobs.release_symbol(sym, task_label)
        jobs.report(done=done, failed=len(failures), failures=failures, partial=partial)
    text = f"{task_label}完成：成功 {done} · 失败 {len(failures)}"
    if partial:
        text += f" · 资金待核 {partial}"
    if failures:
        detail = "；".join(f"{f['name']}（{f['reason']}）" for f in failures[:5])
        text += "。失败：" + detail + ("…" if len(failures) > 5 else "")
    # L4C-8：防止误以为批量=闭环完成——完成汇报里明示本批边界与收盘全流程入口
    text += "。本批只做分析，复盘可用「跑一轮」或等 15:20 日循环"
    return text


@router.post("/analyze/batch")
def analyze_batch(request: Request, symbols: list[str] = Form(...), version: str = Form("")):
    """批量分析（DECISION-11）：勾选的 N 只提交为**一个**稳定名任务「批量分析」，
    内部逐只跑（见 _run_batch），不是 N 个独立任务——进度/互斥对象都只有 1 个（CB-1）。

    参数校验：去重去空后必须全部在自选股内；未配置 LLM Key 拒绝（批量要花真钱）。
    重复提交不拒绝而是排队（DECISION-13：exclusive=False，走 llm 池排队 +
    队列位次可见）；但已有同名批量在排队时再提交拒绝（L4C-5：第一个排队可以，
    防连点把同一批堆成串行长队）。同股防双跑由 _run_batch 内的同股互斥登记兜底。
    注意路由注册须在 /analyze/{symbol} 之前，否则 "batch" 会被路径参数吞掉。
    """
    if version and version not in analyzer.choices():
        return _redirect("/monitor", err="策略不存在，已取消批量分析")
    syms: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            syms.append(s)
    if not syms:
        return _redirect("/monitor", err="未勾选任何股票，已取消批量分析")
    with get_db() as db:
        known = {r["symbol"]: (r["name"] or r["symbol"])
                 for r in db.execute("SELECT symbol, name FROM watchlist").fetchall()}
    unknown = [s for s in syms if s not in known]
    if unknown:
        return _redirect("/monitor", err=f"以下代码不在自选股中，已取消批量分析：{'、'.join(unknown)}")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/monitor", err="未配置 LLM API Key，请到「设置」页填写后再批量分析")
    est = get_settings()
    cost = f"{len(syms) * est.llm_cost_est_min:.2f}~{len(syms) * est.llm_cost_est_max:.2f}"

    def task():
        return _run_batch(syms, known, version=version) if version else _run_batch(syms, known)

    if jobs.count_queued("批量分析"):  # L4C-5：已有同名排队→拒绝，防连点堆积串行长队
        return _redirect("/monitor", err="已有批量任务排队中，请等它开跑")
    jobs.submit("批量分析", task, resources=("llm",), exclusive=False)
    return _redirect("/monitor", msg=f"已提交批量分析 {len(syms)} 只（预估约 {cost} 元，估算；进度见顶部任务条）"
                              "。本批只做分析，复盘可用「跑一轮」或等 15:20 日循环")


def _analysis_message(record):
    if record["decision"] == "pending":
        jobs.mark_partial(record.get("id"))
        return "资金表述待核实，其他研究资料已保存，未生成操作建议"
    return f"{DECISION_BADGE[record['decision']]} ({record['confidence']:.0%})"


@router.post("/analyze/{symbol}")
def analyze(symbol: str, request: Request, version: str = Form("")):
    """提交后台分析：立即返回，看板轮询进度，完成后顶部通知展示结果。

    资源声明 llm 池（DECISION-13）；同股防双跑（L2C-1）：除同名任务互斥外，与批量/
    日循环/精选/抄底评估共享 jobs 同股互斥登记（被占时拒绝提交，任务体内再登记一次
    兜住提交后窗口）。
    """
    try:
        symbol, _ = stock.normalize_symbol(symbol)
    except ValueError:
        return _redirect("/monitor", err="请输入有效股票代码")
    back = f"/stock/{symbol}" if request.query_params.get("view") == "stock" else "/monitor"
    if version and version not in analyzer.choices():
        return _redirect(back, err="策略不存在，未提交模型请求")
    if jobs.find_running(f"analyze:{symbol}"):
        return _redirect(back, err=f"{symbol} 已在分析中，请稍候")
    if jobs.symbol_owner(symbol):
        return _redirect(back, err=f"{symbol} 正由「{jobs.symbol_owner(symbol)}」分析，请稍候")

    with_depth = back.startswith("/stock/") and request.query_params.get("depth") == "1"

    def task():
        if not jobs.try_acquire_symbol(symbol, "单股分析"):
            raise RuntimeError(f"同股分析冲突：{symbol} 正由「{jobs.symbol_owner(symbol)}」分析")
        try:
            record = analyzer.analyze(symbol, strategy_version=version, user_selected=True) if version else analyzer.analyze(symbol)
            actual = record.get("strategy_version") or version or analyzer.default_version()
            message = f"{record['name']} · {styles.label(actual)} · {_analysis_message(record)}"
            if with_depth and record["decision"] != "pending":
                # 正式判断已提交。独立任务等待当前任务归还模型资源，不阻塞正式结果。
                from .. import deep_reports
                try:
                    queued = deep_reports.submit(record["id"])
                except Exception as exc:
                    log.warning("无法排队深度研判 %s", type(exc).__name__)
                    queued = None
                jobs.link_depth(record["id"],queued)
                message = "正式分析已保存 · " + message + (" · 研判结果请单独查看" if queued else " · 深度研判未发起")
            return message
        finally:
            jobs.release_symbol(symbol, "单股分析")

    job_id = jobs.submit(f"analyze:{symbol}", task, resources=("llm",))
    if job_id is None:
        return _redirect(back, err=f"{symbol} 已在分析中，请稍候")
    if back.startswith("/stock/"):
        return _redirect(f"{back}?analysis_job={job_id}")
    return _redirect(back, msg=f"已提交 {symbol} 分析，正在后台运行（完成后顶部通知）")


@router.post("/run/daily")
def run_daily(request: Request):
    """后台跑一轮收盘流程：全自选分析 → 复盘（全流程语义，与批量分析区分）。

    与 15:20 定时共用稳定名「收盘日循环」，同名互斥——定时与手动不再可能双跑
    （DECISION-13 堵缺口#6）；资源声明 llm+quote（日循环尾部的批量评估是 K 线大户）。
    trigger="manual" 写入 daily_cycle_at，看板区分手动/定时/补跑（DECISION-14）。
    """
    from functools import partial

    from ..scheduler import DAILY_CYCLE_NAME, DAILY_CYCLE_RESOURCES, run_daily_cycle

    if jobs.submit(DAILY_CYCLE_NAME, partial(run_daily_cycle, "manual"),
                   resources=DAILY_CYCLE_RESOURCES) is None:
        return _redirect("/", err="收盘日循环已在进行中（定时 15:20 或手动触发过）")
    return _redirect("/", msg="已提交收盘日循环（分析→复盘），正在后台运行（完成后顶部通知）")


@router.get("/analyses", response_class=HTMLResponse)
def analyses(request: Request, q: str = Query("", max_length=32),
             source: Literal["", "live", "backfill"] = "",
             version: str = Query("", max_length=64),
             decision: Literal["", "buy", "hold", "avoid", "pending"] = "", page: int = Query(1, ge=1, le=100000),
             err: str | None = None):
    size = 40
    filters = {"q": q.strip(), "source": source, "version": version, "decision": decision}
    rows = evaluator.review_rows(size + 1, offset=(page - 1) * size, **filters)
    with get_db() as db:
        versions = [r[0] for r in db.execute("SELECT DISTINCT strategy_version FROM analyses ORDER BY 1")]
    return templates.TemplateResponse(
        request, "analyses.html",
        {"rows": rows[:size], "badge": DECISION_BADGE, "filters": filters, "versions": versions,
         "err": err, "page": page, "more": len(rows)>size, "query": urlencode(filters)}
    )


@router.post("/analysis/{analysis_id}/depth")
def request_depth(analysis_id: int, prior: str = Form("", max_length=32)):
    from .. import deep_reports

    record = analyzer.get_analysis(analysis_id)
    if not record:
        return _redirect("/analyses", err="记录不存在")
    deep_reports.submit(analysis_id, prior)
    return _redirect(f"/analysis/{analysis_id}#deep-research")


@router.get("/analysis/{analysis_id}", response_class=HTMLResponse)
def analysis_detail(request: Request, analysis_id: int):
    record = analyzer.get_analysis(analysis_id)
    if record is None:
        return _redirect("/analyses", err="记录不存在")
    from .. import ai_quality, deep_reports
    from .diagnostic import view
    quality = ai_quality.for_analysis(analysis_id,record["symbol"])
    snap = record.get("snapshot") or {}
    audit = snap.get("audit") or {}
    pool = stats.sample_set(source=record["source"], version=record["strategy_version"])
    verified = [r for r in pool["rows"] if r["verified"]]
    version_stats = None
    period = styles.period(record["strategy_version"], record.get("holding_period"))
    if any(r["id"] == analysis_id for r in verified):
        version_stats = next((r for r in stats.period_stats({"rows": verified})
                              if r["primary"] == r["n"] == period), None)
    tracker = triggers.summary(record["source"], analysis_id) if record["decision"] == "buy" else None
    return templates.TemplateResponse(
        request, "analysis_detail.html",
        {"a": record, "quality":quality, "deep":deep_reports.panel(analysis_id), "diag":view(record,quality), "context_text": analyzer.format_context(snap) if (snap.get("stock") or {}).get("symbol") else "快照缺失",
         "quant": snap.get("quant"), "triggers": tracker, "audit": audit, "period": period,
         "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE, "vstats": version_stats},
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/review", response_class=HTMLResponse)
def review(request: Request, err: str | None = None, msg: str | None = None,
           source: Literal["", "live", "backfill"] = "", mock: int = 0):
    source = source or "live"
    scope = {"include_mock": bool(mock), "source": source}
    pool = stats.sample_set(**scope)
    proposal_links = {}
    with get_db() as db:
        has_mock = db.execute("SELECT 1 FROM analyses WHERE strategy_version='mock' LIMIT 1").fetchone()
        for row in db.execute("SELECT id,base_version,proposed_version FROM iteration_proposals ORDER BY id DESC LIMIT 20"):
            proposal_links.setdefault(row["proposed_version"], dict(row))
    anchor = stats.last_observed_day(samples=pool)
    summary = stats.strategy_stats(samples=pool)
    versions = stats.version_compare(samples=pool) if len(summary) > 1 else []
    return templates.TemplateResponse(
        request, "review.html",
        {"diagnostics": diagnostics.summary(source, samples=pool), "inputs": inputs.summary(source),
         "period_rows": stats.period_stats(pool), "stats_rows": summary, "rows": evaluator.review_rows(15, **scope),
         "vrows": versions, "proposal_links": proposal_links, "source": source, "anchor": anchor,
         "weeks": stats.weekly_compare(anchor, samples=pool) if anchor else None,
         "week_errors": stats.weekly_errors(anchor, samples=pool) if anchor else [],
         "t_round_stats": t_ledger.summary() if source != "backfill" else None,
         "t_rounds": t_ledger.records() if source != "backfill" else [],
         "tstats": intraday.t1_stats() if source != "backfill" else None,
         "trows": intraday.event_rows(15) if source != "backfill" else [],
         "t_event_label": intraday.EVENT_LABEL, "badge": DECISION_BADGE,
         "err": err, "msg": msg, "show_mock": bool(mock), "has_mock": bool(has_mock)},
    )


@router.get("/review/conditions", response_class=HTMLResponse)
def condition_results(request: Request, source: Literal["live", "backfill"] = "live"):
    return templates.TemplateResponse(request, "_triggers.html", {"triggers": triggers.summary(source)})


@router.post("/review/evaluate")
def review_evaluate(request: Request, source: Literal["", "live", "backfill"] = Form("")):
    from ..scheduler import submit_review

    dest = "/review" + (f"?source={source}" if source else "")
    if not submit_review():
        return _redirect(dest, err="复盘评估正在进行中")
    return _redirect(dest, msg="已提交后台复盘评估，完成后刷新查看结果")


BACKFILL_DEFAULT_DAYS = 10  # 回填天数默认值（预估与表单一致）


def _watchlist_names() -> dict[str, str]:
    with get_db() as db:
        return {r["symbol"]: (r["name"] or r["symbol"])
                for r in db.execute("SELECT symbol, name FROM watchlist").fetchall()}


def _slice_notes(version: str, index_pct: dict, pool=None) -> list[dict]:
    """迭代页归因切片引导（DECISION-16）：三切片样本是否足够；不足时给
    「还差 N 条，预计 X 个交易日」（按近期日均决策量推算，数据不足为 None 显示"—"）。"""
    from .. import iterate
    from ..report import attribution_slices

    notes = []
    try:
        slices = attribution_slices(version=version, index_pct=index_pct, samples=pool)
    except Exception as e:
        log.warning("迭代页切片统计失败: %s", e)
        return notes
    for s in slices:
        if s.get("kind") not in ("avoid", "hold", "mono"):
            continue
        note = {"name": s["name"], "kind": s["kind"],
                "n": (s.get("overall") or {}).get("n") if s.get("overall") else
                     sum(b["n"] for b in s.get("buckets", []))}
        gap = iterate.slice_gap_note(s)
        if gap:
            note.update({"ready": False, "gap": gap["need"], "gap_group": gap["group"],
                         "eta": iterate.estimate_days(gap["need"], version=version, samples=pool)})
            notes.append(note)
            continue
        note["ready"] = True
        if s["kind"] == "mono":
            note["verdict"] = "三桶单调递增 ✓" if s.get("monotonic") else "各置信度分组收益未依次上升，需按决策方向分别核对"
        else:
            metric = "miss_rate" if s["kind"] == "avoid" else "jump_rate"
            sig = any(iterate.significant_gap(c["a"], c["b"], metric) is not None
                      for c in s.get("cuts", []))
            note["verdict"] = "存在显著组间差（可支撑提案修订）" if sig else "样本已足，暂无显著组间差"
        notes.append(note)
    return notes


@router.get("/iterate", response_class=HTMLResponse)
def iterate_page(request: Request, msg: str | None = None, err: str | None = None):
    from .. import iterate
    from ..analyzer import default_version, list_strategies

    versions = [v for v in list_strategies() if v.startswith("v")] or ["v1"]
    cur_default = default_version()
    # 迭代只能修订综合模板。自动匹配没有独立的模板与提案资格。
    base_version = cur_default if cur_default in versions else "v1"
    # 回填加速预估（DECISION-16）：全部自选 × 天数 → 调用次数与人民币估算
    #（口径同批次三 llm_cost_est_min/max 常量；窗口重叠已分析过的日期会跳过，实耗更低）
    n_watch = len(_watchlist_names())
    settings = get_settings()
    estimate = {
        "n_symbols": n_watch, "days": BACKFILL_DEFAULT_DAYS,
        "calls": n_watch * BACKFILL_DEFAULT_DAYS,
        "cost_min": round(n_watch * BACKFILL_DEFAULT_DAYS * settings.llm_cost_est_min, 2),
        "cost_max": round(n_watch * BACKFILL_DEFAULT_DAYS * settings.llm_cost_est_max, 2),
        "cost_unit_min": settings.llm_cost_est_min, "cost_unit_max": settings.llm_cost_est_max,
        "max_days": BACKFILL_MAX_DAYS,
    }
    from .. import report

    def load_index():
        daily = report._index_daily_pct()
        if daily:
            cache.store("page:index_pct", 300, daily)

    pool = stats.sample_set()
    thresholds = [iterate.threshold_status(v, samples=pool) for v in versions]
    index_pct, index_state = None, "ready"
    if any(t["version"] == base_version and t["tracked"] for t in thresholds):
        index_pct, index_state = live.read("page:index_pct", load_index)
    return templates.TemplateResponse(
        request, "iterate.html",
        {"thresholds": thresholds,
         "min_tracked": iterate.MIN_TRACKED_DECISIONS, "min_days": iterate.MIN_TRADE_DAYS,
         "default_version": cur_default, "versions": versions,
         "slice_notes": _slice_notes(base_version, index_pct or {}, pool), "base_version": base_version,
         "index_state": index_state,
         "backfill": estimate,
         "proposals": iterate.list_proposals(), "msg": msg, "err": err},
    )


@router.post("/iterate/generate")
def iterate_generate(request: Request, version: str = Form("v1")):
    from .. import iterate

    result = iterate.generate_proposal(version)
    if result["ok"]:
        return _redirect("/iterate",
                         msg=f"提案 #{result['id']}（{version} → {result['proposed_version']}）已生成，"
                             f"含 {result['n_changes']} 条修订，待审核")
    return _redirect("/iterate", err=f"未生成提案：{result['reason']}")


@router.post("/iterate/decide")
def iterate_decide(request: Request, id: int = Form(...), approve: str = Form("0")):
    from .. import iterate

    try:
        result = iterate.decide(id, approve == "1")
    except ValueError as e:
        return _redirect("/iterate", err=str(e))
    # L2-7：decide 返回 {ok, msg}——「已处理过/拒绝覆盖」属未执行成功，走 err 黄条
    if result["ok"]:
        return _redirect("/iterate", msg=result["msg"])
    return _redirect("/iterate", err=result["msg"])


@router.post("/iterate/trial")
def iterate_trial(request: Request, version: str = Form(...)):
    """试跑指定策略版本，单独统计样本，不改变默认版本。"""
    version = version.strip()
    if version not in analyzer.list_strategies() or not version.startswith("v"):
        return _redirect("/iterate", err=f"策略版本不存在: {version}")
    if version == analyzer.default_version():
        return _redirect("/iterate", err=f"{version} 已是默认版本，走正常分析链路即可，无需试跑")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/iterate", err="未配置 LLM API Key，请到「设置」页填写后再试跑")
    names = _watchlist_names()
    if not names:
        return _redirect("/iterate", err="自选股为空，先在自选监控里添加股票再试跑")
    settings = get_settings()
    n = len(names)
    cost = f"{n * settings.llm_cost_est_min:.2f}~{n * settings.llm_cost_est_max:.2f}"

    def task():
        return _run_batch(sorted(names), names, version=version,
                          task_label=f"试跑分析（{version}）")

    if jobs.find_running(f"试跑分析:{version}"):
        return _redirect("/iterate", err=f"{version} 试跑已在进行中")
    jobs.submit(f"试跑分析:{version}", task, resources=("llm",))
    return _redirect("/iterate",
                     msg=f"已提交 {version} 试跑 {n} 只（预估约 {cost} 元，估算；进度见顶部任务条）。"
                         "积累 T+5 后到「复盘」页看新旧版本对比")


@router.post("/iterate/backfill")
def iterate_backfill(request: Request, version: str = Form("auto"), days: str = Form("10")):
    """用指定版本逐日回填，保留来源并防止同日重复记录。"""
    version = version.strip()
    if version not in analyzer.choices():
        return _redirect("/iterate", err="策略版本不存在")
    try:
        n_days = int(days)
    except ValueError:
        return _redirect("/iterate", err="回填天数须为整数")
    if not 1 <= n_days <= BACKFILL_MAX_DAYS:
        return _redirect("/iterate", err=f"回填天数须在 1~{BACKFILL_MAX_DAYS} 之间（成本护栏）")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/iterate", err="未配置 LLM API Key，请到「设置」页填写后再回填（回填要花真钱）")
    names = _watchlist_names()
    if not names:
        return _redirect("/iterate", err="自选股为空，回填针对自选股历史行情执行")
    syms = sorted(names)
    calls = len(syms) * n_days
    settings = get_settings()
    cost = f"{calls * settings.llm_cost_est_min:.2f}~{calls * settings.llm_cost_est_max:.2f}"

    def task():
        from ..backfill import run_decisions

        r = run_decisions(syms, n_days, version, progress=jobs.report)
        count = evaluator.evaluate_pending()
        text = (f"回填加速完成（{styles.label(version)} × {n_days} 交易日）：新增决策 {r['decisions']} 条"
                f"（跳过已有 {r['skipped']} · 失败 {r['errors']}），记录均已标注 backfill。复盘新增或补齐 {count} 条")
        if r["errors"]:
            text += "。失败明细见任务进度条"
        return text

    if jobs.count_queued("回填加速"):
        return _redirect("/iterate", err="已有回填任务排队中，请等它完成")
    jobs.submit("回填加速", task, resources=("llm","quote"), exclusive=False)
    return _redirect("/iterate",
                     msg=f"已提交回填加速（{styles.label(version)} × {n_days} 天 ≈ {calls} 次调用，约 {cost} 元，估算；"
                         "进度见顶部任务条）。回填写入决策并按策略周期跟踪，默认版本不变")



@router.get("/quotes")
def quotes():
    """报价时间为实际抓取时间；决策实时读库，不随价格缓存。"""
    symbols = sorted(_watchlist_names())
    snapshot = watch_quotes.snapshot(symbols)
    data = dict(snapshot["quotes"]) if snapshot else {}
    return JSONResponse({
        "ok": snapshot is not None, "quotes": data, "decisions": _latest_analysis_map(),
        "pending": bool(snapshot and snapshot.get("pending")),
        "time": snapshot["time"] if snapshot else None,
        "source": snapshot["source"] if snapshot else None,
        "missing": [s for s in symbols if s not in data],
    })


@router.post("/quotes/refresh")
def quotes_refresh():
    """强制刷新和轮询共用同一个快照，避免下一轮退回旧价格。"""
    cache.invalidate("quotes:")
    cache.invalidate("spot:")
    return quotes()


@router.get("/scan", response_class=HTMLResponse)
def scan(request: Request, err: str | None = None, msg: str | None = None,
         sort: str | None = None, direction: str | None = Query(None, alias="dir"),
         style: Literal["", "momentum", "trend", "reversal"] = "",
         q: str = Query("", max_length=32), page: int = Query(1, ge=1, le=1000)):
    from ..datasource import listings
    from ..scanner import candidate_pages, market_scan

    snapshot, scan_state = live.read("listings:market", listings.market_snapshot)
    boards, board_state = _boards() if scan_state != "failed" else ({}, "failed")
    sk = parse_sort(sort, direction, SCAN_SORT_FIELDS)
    query = q.strip()
    data = None
    if snapshot:
        # 只在内存中筛选。行情换代时立即重算，板块加载速度不影响候选。
        key = f"scan:{snapshot['date']}:{snapshot['fetched']}:{id(snapshot)}"
        data = cache.cached(key, 120, lambda: market_scan(snapshot))
        if sk:
            data = {**data, "styles": [
                {**st, "candidates": sort_rows(st["candidates"], *sk, SCAN_SORT_FIELDS)}
                for st in data["styles"]
            ]}
        data = candidate_pages(data, style, query, page)
    elif scan_state == "ready":
        scan_state = "failed"
    sort_key, sort_dir = sk or ("", "")
    params = {"sort": sort_key, "dir": sort_dir} if sk else {}
    if query:
        params["q"] = query
    return templates.TemplateResponse(
        request, "scan.html",
        {
            "boards": boards or {}, "board_state": board_state, "scan_state": scan_state,
            "scan": data, "err": err, "msg": msg, "query": query,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
            "sort_key": sort_key, "sort_dir": sort_dir,
            "th_links": _sort_th_links(sort_key, sort_dir, "/scan", SCAN_SORT_FIELDS),
            "watch_symbols": sorted(_watchlist_names()),
            "scan_qs": urlencode(params), "filter_qs": urlencode({"q": query}) if query else "",
        },
    )


@router.post("/scan/analyze")
def scan_analyze(request: Request, n: int = Form(5, ge=1, le=10)):
    from ..scanner import analyze_top

    if not analyzer.llm_config()["api_key"]:
        return _redirect(_page_back(request,"/scan"),err="请在系统设置中配置模型后再开始分析")

    def task():
        r = analyze_top(n)
        pending = f" · 资金待核 {r['partial']}" if r.get("partial") else ""
        return f"精选完成：成功 {r['analyzed']} · 失败 {r['errors']}{pending}"

    # 稳定任务名（DECISION-13 堵缺口#4：原名内嵌 n，不同 n 即不同名可并发抢 LLM 配额）；
    # 资源声明 llm 池
    if jobs.submit("LLM精选", task, resources=("llm",)) is None:
        return _redirect(_page_back(request, "/scan"), err="精选任务已在进行中")
    return _redirect(_page_back(request, "/scan"), msg=f"已提交精选前 {n} 只，后台运行中（完成后顶部通知）")


def _bottom_refresh():
    """先展示库中的观察记录，后台用已核验的本地日线复核。"""
    from .. import bottom

    def refresh():
        try:
            counts = bottom.refresh_members()
        except Exception:
            log.exception("无法刷新观察名单")
            counts = {"unavailable": True}
        incomplete = counts.get("unavailable") or counts.get("failed") and not counts.get("refreshed")
        cache.store("bottom:watch", 60 if incomplete else bottom.cache_ttl(), counts)
        return counts

    return live.read("bottom:watch", refresh)


@router.get("/bottom", response_class=HTMLResponse)
def bottom(request: Request, err: str | None = None, msg: str | None = None,
           sort: str | None = None, direction: str | None = Query(None, alias="dir")):
    """重点前 20 只优先，剩余按状态懒加载；指定排序时按全场排序后分页。"""
    from .. import bottom as bottom_mod

    refresh, state = _bottom_refresh()
    refreshing = state == "loading"
    rows = bottom_mod.watch_rows()
    sk = parse_sort(sort, direction, BOTTOM_SORT_FIELDS)
    flat = sk is not None
    group_counts = None
    flat_more = None
    if flat:
        rows = sort_rows(rows, sk[0], sk[1], BOTTOM_SORT_FIELDS)
        flat_total = len(rows)
        rows = rows[:FLAT_PAGE]  # L4B-2：保序截断（第 1 行仍是答案），其余走「加载更多」懒加载
        if flat_total > FLAT_PAGE:
            flat_more = {"status": "all", "sort": sk[0], "dir": sk[1], "exclude": "",
                         "offset": FLAT_PAGE, "remaining": flat_total - FLAT_PAGE}
    else:
        # 默认重点视图：全场近20日跌幅升序（最深在前），前 20 单列，其余进状态分组
        rows.sort(key=lambda r: r["drop_20d"] or 0.0)
        rest = rows[20:]
        group_counts = {st: sum(1 for r in rest if r["status"] == st)
                        for st in ("falling", "stabilizing", "recovered")}
        rows = rows[:20]
    # 排序和分页后只查本页分析。板块是详情附加项，慢源不阻塞主表或懒加载。
    latest = bottom_mod.latest_analyses([r["symbol"] for r in rows])
    rows = [{**r, "analysis": latest.get(r["symbol"])} for r in rows]
    boards, board_state = _bottom_boards() if rows else ({}, "ready")
    return templates.TemplateResponse(
        request, "bottom.html",
        {"rows": rows, "refresh": refresh, "refreshing": refreshing, "scheduler": get_settings().scheduler_enabled,
         "exited_n": bottom_mod.exited_count(),
         "full_scan_at": get_setting(bottom_mod.FULL_SCAN_KEY),
         "status_label": bottom_mod.STATUS_LABEL, "today_rows": bottom_mod.today_records(),
         "boards": boards or {}, "board_state": board_state,
         "badge": DECISION_BADGE, "llm_ok": bool(analyzer.llm_config()["api_key"]),
         "err": err, "msg": msg,
         "flat": flat, "sort_key": sk[0] if sk else "", "sort_dir": sk[1] if sk else "",
         "dir_labels": SORT_DIR_LABELS[sk[0]] if sk else SORT_DIR_LABELS["near20_pct"],
         "th_links": _sort_th_links(sk[0] if sk else None, sk[1] if sk else None,
                                    "/bottom", BOTTOM_SORT_FIELDS),
         "group_counts": group_counts, "flat_total": flat_total if flat else 0,
         "flat_more": flat_more,
         # 表单 action 透传当前排序（L2B-1：浏览器表单提交不自动带页面 query）；
         # 只含 sort/dir，不含一次性 err/msg
         "bottom_qs": f"sort={sk[0]}&dir={sk[1]}" if sk else ""},
    )


@router.get("/bottom/group", response_class=HTMLResponse)
def bottom_group(request: Request, status: str = "", sort: str | None = None,
                 direction: str | None = Query(None, alias="dir"), exclude: str = "",
                 offset: str = "0"):
    """分组/平铺余量懒加载（DECISION-7 + L4B-2）：每页 GROUP_PAGE 行、保序截断（第 1 行
    仍是答案），剩余经片段尾部「加载更多」按钮翻页。

    返回 HTML 片段（<tr> 列表，前端插入 tbody）。status 白名单，"all"=全场平铺余量
    （排序视图加载更多）；exclude=已在重点区展示的代码（防与重点 20 重复）；排序沿用
    与主表同一套白名单参数（缺省近20日跌幅升序）；offset 非法回 0。
    """
    from .. import bottom as bottom_mod

    if status == "all":
        try:
            rows = bottom_mod.watch_rows()
        except Exception as e:
            log.warning("抄底平铺余量加载失败: %s", e)
            return HTMLResponse('<tr><td colspan="7" class="muted">加载失败，点击重试</td></tr>')
    elif status in bottom_mod.STATUS_LABEL:
        try:
            rows = bottom_mod.watch_rows(statuses=[status])
        except Exception as e:
            log.warning("抄底分组 %s 加载失败: %s", status, e)
            return HTMLResponse('<tr><td colspan="7" class="muted">加载失败，收起后再展开可重试</td></tr>')
    else:
        return HTMLResponse('<tr><td colspan="7" class="muted">未知的状态分组</td></tr>')
    sk_raw = parse_sort(sort, direction, BOTTOM_SORT_FIELDS)
    sk = sk_raw or ("near20_pct", "asc")
    rows = sort_rows(rows, sk[0], sk[1], BOTTOM_SORT_FIELDS)
    # 片段内分析表单只透传请求里显式带的 sort/dir（默认视图的分组 fetch 不带 → 保持裸
    # 路径，避免提交后把用户从分组视图拽到平铺视图）
    qs = f"sort={sk_raw[0]}&dir={sk_raw[1]}" if sk_raw else ""
    if exclude:
        ex = {s.strip() for s in exclude.split(",") if re.fullmatch(r"[0-9A-Za-z]{4,6}", s.strip())}
        rows = [r for r in rows if r["symbol"] not in ex]
    try:
        offset = max(int(offset), 0)
    except ValueError:
        offset = 0  # 容错降级：非法 offset 回首页，不抛 422
    total = len(rows)
    page = rows[offset:offset + GROUP_PAGE]
    if not page:
        if offset == 0:
            tip = "观察名单为空" if status == "all" else "本组股票已全部在重点前 20 中展示"
            return HTMLResponse(f'<tr><td colspan="7" class="muted">{tip}</td></tr>')
        return HTMLResponse('<tr><td colspan="7" class="muted">没有更多了</td></tr>')
    latest = bottom_mod.latest_analyses([r["symbol"] for r in page])
    page = [{**r, "analysis": latest.get(r["symbol"])} for r in page]
    boards, _ = _bottom_boards()
    remaining = total - offset - len(page)
    more = None
    if remaining > 0:
        more = {"status": status, "sort": sk[0], "dir": sk[1], "exclude": exclude,
                "offset": offset + len(page), "remaining": remaining}
    return templates.TemplateResponse(
        request, "_bottom_rows.html",
        {"rows": page, "boards": boards or {}, "status_label": bottom_mod.STATUS_LABEL,
         "badge": DECISION_BADGE, "llm_ok": bool(analyzer.llm_config()["api_key"]),
         "qs": qs, "more": more},
    )


@router.get("/bottom/sector/{symbol}")
def bottom_sector(symbol: str):
    """板块走势弹窗数据：板块概要 + 近 5/20/60 日涨跌 + 最近 10 个交易日明细。"""
    from .. import bottom as bottom_mod
    from ..datasource import stock as ds

    try:
        sym, _ = ds.normalize_symbol(symbol)
    except ValueError as e:
        return JSONResponse({"ok": False, "error": str(e)})
    return JSONResponse(bottom_mod.sector_info(sym))


@router.post("/bottom/watch")
def bottom_watch_add(request: Request, symbol: str = Form(...)):
    """手动点名加入观察：不受进池三门槛限制，只需在深跌区（近20日跌幅≤-8%）。

    无效代码拦截与 /watchlist/add 同款（批次一 L4-3 挂账）：格式校验 + 行情源必须
    真实返回名称，拒绝文案说人话，不拼原始异常。
    """
    from .. import bottom as bottom_mod
    from ..datasource import stock as ds

    symbol = symbol.strip()
    try:
        symbol, _ = ds.normalize_symbol(symbol)
    except ValueError:
        return _redirect(_bottom_back(request), err=f"代码格式无效：{symbol}（应为 6 位数字，如 600519）")
    try:
        name = ds.fetch_name(symbol)
    except Exception as e:
        log.warning("加入观察拉取行情失败 %s: %s", symbol, e)
        return _redirect(_bottom_back(request), err=f"行情源暂时不可用，未能确认 {symbol}，请稍后重试")
    if not name.strip() or name.strip() == symbol:  # 名称缺失回退为代码本身 = 行情源查无此股
        return _redirect(_bottom_back(request), err=f"代码无效或行情源查无此股：{symbol}，未添加")
    try:
        ok, text = bottom_mod.watch_add(symbol, name)
    except Exception as e:
        log.warning("加入观察失败 %s: %s", symbol, e)
        return _redirect(_bottom_back(request), err=f"加入观察失败：行情源暂时不可用，未能确认 {symbol}")
    if ok:
        return _redirect(_bottom_back(request), msg=text)
    return _redirect(_bottom_back(request), err=text)


@router.post("/bottom/scan/full")
def bottom_full_scan(request: Request):
    """同步缺失日线并批量更新抄底观察名单。"""
    from ..scheduler import sync_market

    if jobs.find_running("日线同步") or jobs.submit(
        "抄底全市场扫描", lambda: sync_market(scan=True), resources=("quote",)
    ) is None:
        return _redirect(_bottom_back(request), err="日线同步或全市场扫描已在进行中")
    return _redirect(_bottom_back(request), msg="已提交全市场扫描，正在检查本地日线并同步缺失交易日，完成后顶部通知")


@router.post("/bottom/analyze/{symbol}")
def bottom_analyze(symbol: str, request: Request):
    """提交单股抄底评估：只出分析与建议（复盘页自动跟踪 T+5 验证）。

    同股防双跑（L2C-1）：除同名任务互斥外，与批量/日循环/精选/单股共享同股互斥登记。
    """
    from .. import bottom as bottom_mod

    symbol = symbol.strip()
    if jobs.find_running(f"bottom-analyze:{symbol}"):
        return _redirect(_bottom_back(request), err=f"{symbol} 已在分析中，请稍候")
    if jobs.symbol_owner(symbol):
        return _redirect(_bottom_back(request),
                         err=f"{symbol} 正由「{jobs.symbol_owner(symbol)}」分析，请稍候")
    if not analyzer.llm_config()["api_key"]:
        return _redirect(_bottom_back(request), err="未配置 LLM API Key，请到「设置」页填写")
    with get_db() as db:
        row = db.execute("SELECT name, status FROM bottom_watchlist WHERE symbol = ?", (symbol,)).fetchone()
    if row is None:
        return _redirect(_bottom_back(request), err=f"{symbol} 不在抄底观察名单（可在页面下方手动加入观察后再评估）")
    if row["status"] == "exited":
        return _redirect(_bottom_back(request),
                         err=f"{row['name']} 已出池（{bottom_mod.EXIT_REASON}），不再提供抄底评估")

    def task():
        # 同股互斥登记（L2C-1）：兜住路由检查之后的提交窗口
        if not jobs.try_acquire_symbol(symbol, "抄底评估"):
            raise RuntimeError(f"同股分析冲突：{symbol} 正由「{jobs.symbol_owner(symbol)}」分析")
        try:
            # 用最新 K 线重算证据：页面缓存最长 1 小时，旧值会与实时【技术指标】段矛盾
            ev = bottom_mod.analyze_evidence(symbol)
            record = analyzer.analyze(symbol, strategy_version="bottom", extra_evidence=ev)
            return f"{record['name']} 抄底评估: {_analysis_message(record)}"
        finally:
            jobs.release_symbol(symbol, "抄底评估")

    if jobs.submit(f"bottom-analyze:{symbol}", task, resources=("llm",)) is None:
        return _redirect(_bottom_back(request), err=f"{symbol} 已在分析中，请稍候")
    return _redirect(_bottom_back(request), msg=f"已提交 {symbol} 抄底评估，正在后台运行（完成后顶部通知）")
