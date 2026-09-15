"""Web 路由：看板 / 扫描 / 决策 / 模拟盘 / 复盘 / 设置。"""
import logging
import os
import re
import threading

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .. import analyzer, cache, intraday, jobs
from ..config import get_settings
from ..datasource import em, market
from ..db import get_db, get_setting, loads, set_setting, today
from ..paper import engine
from ..review import evaluator, stats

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

DECISION_BADGE = {"buy": "买入", "hold": "观望", "avoid": "回避"}
# 持仓应对动作 → (徽章样式类, 文案)；约束源是 Decision.holder_action 的 pattern
HOLDER_BADGE = {"exit": ("avoid", "离场"), "reduce": ("hold", "减仓"), "hold": ("buy", "持有")}


def _ctx(symbol: str) -> dict:
    """个股上下文（行情+指标+板块+资金+新闻），带缓存。"""
    ttl = get_settings().refresh_minutes * 60
    return cache.cached(f"ctx:{symbol}", ttl, lambda: market.stock_context(symbol))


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


def _latest_analysis_map() -> dict[str, dict]:
    """各 symbol 最新一条分析（看板「最新决策」列与 /quotes 轮询共用同一查询，
    保证 data-fp 指纹一致，局部上屏不误判）。

    strategy_version 供"今日已分析"判定剔除 mock（DECISION-1 口径；此前查询漏带该列，
    mock 剔除判断形同虚设——本批 C1 默认勾选依赖该口径，一并修正）。
    """
    with get_db() as db:
        return {
            r["symbol"]: dict(r) for r in db.execute(
                """SELECT symbol, id, decision, confidence, holder_action, entry_trigger,
                          created_at, strategy_version
                   FROM analyses a
                   WHERE id IN (SELECT MAX(id) FROM analyses GROUP BY symbol)"""
            ).fetchall()
        }


def _watchlist_rows() -> tuple[list[dict], bool]:
    """看板自选股行，返回 (rows, ctx_loading)。

    行序（DECISION-6）：有真实持仓 > 今日已有新决策 > 今日异动 > 其他（异动定义见
    ACTIVE_PCT/ACTIVE_VOLUME_RATIO 注释）；组内保持添加时间倒序。
    冷启动（DECISION-10）：不阻塞等待行情——只取缓存中已就绪的上下文（cache.peek），
    未命中的行先出骨架（spot/indicators 为 None，页面显示「行情加载中…」），同时后台
    线程预热，由 5 秒行情轮询与一次性局部表格刷新接上。单股上下文失败已由 stock_context
    内部逐项降级，这里不再二次包装。
    """
    with get_db() as db:
        watch = [dict(r) for r in db.execute("SELECT * FROM watchlist ORDER BY added_at DESC").fetchall()]
    latest_map = _latest_analysis_map()
    rows, cold = [], []
    for w in watch:
        ctx = cache.peek(f"ctx:{w['symbol']}")
        if ctx is None:
            cold.append(w["symbol"])
        row = {**w, **(ctx or {}), "latest_analysis": latest_map.get(w["symbol"])}
        row["tech"], row["tech_title"], row["tech_cls"] = _tech_summary(row.get("indicators"))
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
    """逐只重建自选股上下文缓存（先失效再重建 =「过期前主动预热」），并顺带热市场概览。

    单只失败计数降级不中断（容错）；返回成功/失败计数供测试与日志。
    """
    if symbols is None:
        with get_db() as db:
            symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall()]
    ok = fail = 0
    for s in symbols:
        try:
            cache.invalidate(f"ctx:{s}")
            _ctx(s)
            ok += 1
        except Exception as e:
            fail += 1
            log.warning("预热 %s 失败: %s", s, e)
    try:
        market.market_overview()  # 指数条与 ctx 共享子缓存，一并焐热
    except Exception as e:
        log.warning("预热市场概览失败: %s", e)
    log.info("自选股上下文预热完成：%d 成功 / %d 失败", ok, fail)
    return {"ok": ok, "fail": fail, "total": len(symbols)}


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
            warm_dashboard_cache(symbols)
        finally:
            with _warm_lock:
                _warm_active = False

    threading.Thread(target=_run, daemon=True, name="ctx-warm").start()


def _today_brief(now_dt=None) -> dict:
    """A1 今日要点区聚合（DECISION-5）：看板顶部只放今日真事，旧时间戳不冒充今日。

    - 日循环状态三态读 settings 键 daily_cycle_at（scheduler.run_daily_cycle 完成时写入）：
      今日已跑 / 今日未跑（含 15:20 自动执行提示）/ 暂无执行记录（不显示误导性的"未知"）。
    - 盘前态（L4B-1：工作日 now<09:25 即按盘前渲染，不依赖日历当日确认——is_trade_date
      要等 09:15 集合竞价才有当日数据，8:50 打开不能落成"今日未跑"警报）：昨日决策摘要
      （持仓股逐只列决策+结论）与做T计划 09:25 生成；不显示"今日新决策/结算"等盘前
      不存在的内容（N-1 教训）。
    - 非交易日态（L4B-4）：日历确认非交易日且已出盘前窗口（周末全天/节假日 09:25 后）
      → cycle 显示"今日非交易日"，不出"未跑"警报、不渲染"可点分析"邀请。
    - 逐项容错：任何单项查询失败置空并记日志，不阻断整个区块。
    """
    from datetime import datetime, time as dtime

    from .. import trading_days

    now_dt = now_dt or datetime.now()
    tday = today()
    brief: dict = {
        "today": tday, "premarket": False, "calendar_confirmed": False, "non_trading": False,
        "cycle": None, "settle_text": None,
        "n_today": 0, "n_buy": 0, "buys": [], "threshold": None,
        "empty_note": None, "yesterday": None, "tplan_note": "今日做T计划将于 09:25 自动生成（持仓股）",
    }
    confirmed = False
    try:
        confirmed = bool(trading_days.is_trade_date(tday))
    except Exception as e:
        log.warning("今日要点·交易日判定失败: %s", e)
    brief["calendar_confirmed"] = confirmed
    brief["premarket"] = now_dt.weekday() < 5 and now_dt.time() < dtime(9, 25)
    brief["non_trading"] = not confirmed and not brief["premarket"]
    if brief["premarket"]:
        if confirmed:
            brief["tplan_note"] = "今日做T计划将于 09:25 自动生成（持仓股）"
        else:
            brief["tplan_note"] = "今日做T计划将于 09:25 自动生成（持仓股；今日是否交易日以日历确认为准）"
        # 昨日决策摘要：最近一个有分析记录的交易日（不含 mock，口径同 DECISION-1）；
        # 持仓股逐只列决策+一句话结论（L4B-1：纯计数看不出"我的票昨天怎么说"）
        try:
            with get_db() as db:
                row = db.execute(
                    """SELECT MAX(substr(created_at, 1, 10)) AS d FROM analyses
                       WHERE strategy_version != 'mock' AND substr(created_at, 1, 10) < ?""",
                    (tday,)).fetchone()
                day_rows = []
                holding_syms: set[str] = set()
                if row and row["d"]:
                    day_rows = [dict(r) for r in db.execute(
                        """SELECT id, symbol, name, decision, confidence, summary, created_at
                           FROM analyses
                           WHERE strategy_version != 'mock' AND substr(created_at, 1, 10) = ?
                           ORDER BY id""", (row["d"],)).fetchall()]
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
            parts = []
            if data.get("settle_filled"):
                parts.append(f"成交待买 {data['settle_filled']}")
            if data.get("settle_closed"):
                parts.append(f"平仓 {data['settle_closed']}")
            if data.get("settle_skipped"):
                parts.append(f"顺延 {data['settle_skipped']}")
            brief["settle_text"] = "今日结算：" + (" · ".join(parts) if parts else "无变化")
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
            # L2D-1：只显示当前默认版本的决策（看板统一「正式口径」：与 KPI/结算的
            # default 账户、门槛行的 default_version 同一对齐）——试跑（vN 版本）决策
            # 不混入「今日新决策」：试跑 buy 登记在试跑账户而非 default 账户，混入会让
            # n_buy/空仓解释的「已登记待成交」承诺再次指向错误账户（L2B-2 复发路径）。
            # 试跑结果在迭代页与 /analyses 决策记录仍可见。bottom（抄底评估）本就不进
            # 正式决策流，此前混入还会触发"buy 均未进入模拟盘"误报，一并收口。
            dv = analyzer.default_version()
            with get_db() as db:
                today_rows = [dict(r) for r in db.execute(
                    """SELECT id, symbol, name, decision, confidence, holder_action, reasons, created_at
                       FROM analyses
                       WHERE created_at >= ? AND strategy_version = ? ORDER BY id DESC""",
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
        # 迭代门槛进度（DECISION-16 新口径：跨度 ≥20 交易日 OR 已跟踪 T+5 决策 ≥50 条，
        # 不限买/观/避；版本取当前默认版本——L2B-4：不再硬编码 v1，人工切换后自动跟随）
        try:
            from .. import iterate

            th = iterate.threshold_status(analyzer.default_version())
            brief["threshold"] = {
                "version": th["version"],
                "span": th["days_span"], "days_total": iterate.MIN_TRADE_DAYS,
                "tracked": th["tracked"], "tracked_total": iterate.MIN_TRACKED_DECISIONS,
                "ok": th["ok"], "faster": th["faster"], "eta_days": th["eta_days"],
            }
        except Exception as e:
            log.warning("今日要点·门槛进度读取失败: %s", e)
        # 空仓解释（S3-7/L4-6）：今日有分析但模拟盘今日无新开仓时，主动说清为什么。
        # L2D-1：只查 default 正式账户——试跑账户（vN）的 pending/open 不参与：看板
        # 空仓解释讲的是正式账户（KPI 默认视图同款），试跑账户登记了待成交不代表
        # 正式账户会成交，混查会错误承诺「已登记待成交」（L2B-2 复发）。
        if brief["n_today"]:
            try:
                with get_db() as db:
                    row = db.execute(
                        """SELECT COUNT(*) AS opens,
                                  COALESCE(SUM(status = 'pending_entry'), 0) AS pending
                           FROM sim_trades
                           WHERE created_at >= ? AND strategy_version != 'mock'
                             AND account = 'default'
                             AND status IN ('pending_entry', 'open')""",
                        (tday,)).fetchone()
                opens, pending = row["opens"], row["pending"]
                if opens == 0:
                    if brief["n_buy"] == 0:
                        brief["empty_note"] = f"今日无新开仓：{brief['n_today']} 条决策中 0 条 buy"
                    else:
                        # buy 全部被模拟盘拒绝（handle_decision 返回空：已有持仓/组合约束/
                        # 资金不足）——不得承诺"待成交"（L2B-2：永不兑现的承诺）
                        brief["empty_note"] = (f"今日 {brief['n_buy']} 条 buy 均未进入模拟盘"
                                               "（已有持仓/组合约束/资金不足等被拒），明细见「模拟盘」页")
                elif pending:
                    # 只有真实存在待成交登记单时才承诺成交（opens>0 且 pending=0 = 已成交开仓，无需解释）
                    brief["empty_note"] = f"今日 {brief['n_buy']} 条 buy 已登记，待下一交易日开盘价成交"
            except Exception as e:
                log.warning("今日要点·开仓查询失败: %s", e)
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


def _board_options(boards: dict) -> list[dict]:
    """板块选择器选项：有当日涨幅的按涨幅降序排前，无数据的排后（同组按名称）。"""
    rows = [dict(b, name=n) for n, b in boards.items()]
    rows.sort(key=lambda b: (
        -(b["pct_change"]) if isinstance(b.get("pct_change"), (int, float)) else 9999.0,
        b["name"],
    ))
    return rows


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, err: str | None = None, msg: str | None = None, mock: int = 0):
    """看板。?mock=1 切换「含测试数据」视图（DECISION-1：KPI 默认只算真实交易）。

    今日要点区（DECISION-5）为纯 DB 聚合，始终渲染；行情上下文未就绪时表格先出
    骨架、后台预热补上（DECISION-10），页面不再阻塞等待行情源。
    """
    try:
        overview = market.market_overview()
    except Exception as e:
        log.warning("市场概览失败: %s", e)
        overview = {"china": [], "overseas": [], "usdcny": None}
    from .. import alerts

    rows, ctx_loading = _watchlist_rows()
    settings = get_settings()
    return templates.TemplateResponse(
        request, "dashboard.html",
        {
            "overview": overview, "rows": rows, "ctx_loading": ctx_loading,
            "brief": _today_brief(),
            "account": engine.account_summary(include_mock=bool(mock)), "err": err, "msg": msg,
            "show_mock": bool(mock),
            "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE,
            "t_events": intraday.today_events(), "t_event_label": intraday.EVENT_LABEL,
            # 提醒中心（DECISION-15）：持仓警报/异常信号，与做T触发同进看板顶部提醒区
            "alerts": alerts.today_alerts(), "alert_kind": alerts.KIND_LABEL,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
            # 批量分析成本估算常量（DECISION-11：「约 X~Y 元（估算）」，仅估算展示）
            "cost_min": settings.llm_cost_est_min, "cost_max": settings.llm_cost_est_max,
        },
    )


@router.get("/jobs/status")
def jobs_status():
    return JSONResponse(jobs.summary())


@router.post("/watchlist/add")
def watchlist_add(request: Request, symbol: str = Form(...)):
    """添加自选（DECISION-3 无效代码拦截）：行情源必须真实返回名称，否则拒绝不入库。"""
    symbol = symbol.strip()
    try:
        from ..datasource import stock as ds

        ds.normalize_symbol(symbol)
        name = ds.fetch_name(symbol)
    except ValueError:
        return _redirect("/", err=f"代码格式无效：{symbol}（应为 6 位数字，如 600519）")
    except Exception as e:
        log.warning("添加自选拉取行情失败 %s: %s", symbol, e)
        return _redirect("/", err=f"行情源暂时不可用，未能确认 {symbol}，请稍后重试")
    if not name.strip() or name.strip() == symbol:  # 名称缺失回退为代码本身 = 行情源查无此股
        return _redirect("/", err=f"代码无效或行情源查无此股：{symbol}，未添加")
    with get_db() as db:
        db.execute(
            "INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, datetime('now','localtime')) "
            "ON CONFLICT(symbol) DO UPDATE SET name = excluded.name",
            (symbol, name),
        )
    return _redirect("/")


@router.post("/watchlist/{symbol}/delete")
def watchlist_delete(symbol: str):
    with get_db() as db:
        db.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,))
    cache.invalidate(f"ctx:{symbol}")
    return _redirect("/")


@router.post("/watchlist/{symbol}/holding")
def watchlist_holding(symbol: str, cost_price: str = Form(""), quantity: str = Form(""),
                      entry_date: str = Form("")):
    """录入/清除真实持仓（成本/数量/买入日期）。空值存 NULL=无持仓；仅作决策输入，不接券商。"""
    def _num(v: str) -> float | None:
        try:
            return float(v) if v.strip() else None
        except ValueError:
            return None

    cost, qty = _num(cost_price), _num(quantity)
    if (cost is None) != (qty is None):  # 成本/数量必须成对（只填一个会导致渲染异常）
        return _redirect("/", err="成本与股数需同时填写（都留空表示清除持仓）")
    with get_db() as db:
        row = db.execute("SELECT symbol FROM watchlist WHERE symbol = ?", (symbol,)).fetchone()
        if row is None:
            return _redirect("/", err=f"自选股不存在: {symbol}")
        db.execute(
            "UPDATE watchlist SET cost_price = ?, quantity = ?, entry_date = ? WHERE symbol = ?",
            (cost, qty, entry_date.strip() or None, symbol),
        )
    cache.invalidate(f"ctx:{symbol}")
    return _redirect("/", msg=f"{symbol} 持仓已保存")


@router.post("/watchlist/{symbol}/tplan")
def watchlist_tplan(symbol: str):
    """手动生成/查看当日做T计划（仅已录入持仓的自选股；已有计划直接查看）。"""
    symbol = symbol.strip()
    try:
        existing = intraday.get_plan(symbol)
        plan = existing["plan"] if existing else intraday.generate_plan(symbol)
    except Exception as e:
        log.warning("做T计划生成失败 %s: %s", symbol, e)
        return _redirect("/", err="做T计划生成失败（行情或模型暂时不可用），请稍后重试")
    if plan is None:
        return _redirect("/", err=f"{symbol} 未录入持仓（成本+股数），不生成做T计划")
    return _redirect("/", msg=plan["advice_text"])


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
               account: str = engine.DEFAULT_ACCOUNT, task_label: str = "批量分析") -> str:
    """批量分析任务体（DECISION-11）：逐只复用单股分析逻辑（analyze + handle_decision
    + trade_id 回写），buy 照常进模拟盘、avoid 照常平仓；单只失败记录人话原因不中断
    整批；不夹带结算/复盘（与「跑一轮」全流程语义区分，评估由 15:20 日循环兜底）。

    DECISION-17 试跑复用：version+account 传 vN 即「用 vN 试跑」——分析走 vN 模板、
    交易走隔离账户 vN（资金/持仓/组合约束独立，不污染 default 账户）；缺省
    version=None（当前默认版本）+ account='default' 与改造前行为一致。

    进度经 jobs.report 上报（DECISION-12）；同股防双跑：逐只先抢 jobs 同股互斥登记，
    被单股分析占用的股记为「跳过」并给出原因，不中断。
    """
    done = 0
    failures: list[dict] = []
    jobs.report(total=len(symbols), done=0, failed=0, current_label="", failures=failures)
    for sym in symbols:
        label = names.get(sym, sym)
        jobs.report(current_label=label)
        if not jobs.try_acquire_symbol(sym, task_label):
            # L2C-3/L2C-5：跳过文案带实际占用者（可能是日循环/精选/单股），不再只说"单股分析"
            failures.append({"symbol": sym, "name": label,
                             "reason": f"该股正由「{jobs.symbol_owner(sym)}」分析，本轮跳过"})
            jobs.report(done=done, failed=len(failures), failures=failures)
            continue
        try:
            record = analyzer.analyze(sym, strategy_version=version) if version else analyzer.analyze(sym)
            trade_id = engine.handle_decision(record, account=account)
            if trade_id:
                with get_db() as db:
                    db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
            done += 1
        except Exception as e:
            log.exception("批量分析失败 %s: %s", sym, e)
            failures.append({"symbol": sym, "name": label, "reason": jobs.classify_error(str(e))})
        finally:
            jobs.release_symbol(sym, task_label)
        jobs.report(done=done, failed=len(failures), failures=failures)
    text = f"{task_label}完成：成功 {done} · 失败 {len(failures)}"
    if failures:
        detail = "；".join(f"{f['name']}（{f['reason']}）" for f in failures[:5])
        text += "。失败：" + detail + ("…" if len(failures) > 5 else "")
    # L4C-8：防止误以为批量=闭环完成——完成汇报里明示本批边界与收盘全流程入口
    text += "。本批不含结算复盘；收盘全流程用「跑一轮」或等 15:20 日循环"
    return text


@router.post("/analyze/batch")
def analyze_batch(request: Request, symbols: list[str] = Form(...)):
    """批量分析（DECISION-11）：勾选的 N 只提交为**一个**稳定名任务「批量分析」，
    内部逐只跑（见 _run_batch），不是 N 个独立任务——进度/互斥对象都只有 1 个（CB-1）。

    参数校验：去重去空后必须全部在自选股内；未配置 LLM Key 拒绝（批量要花真钱）。
    重复提交不拒绝而是排队（DECISION-13：exclusive=False，走 llm 池排队 +
    队列位次可见）；但已有同名批量在排队时再提交拒绝（L4C-5：第一个排队可以，
    防连点把同一批堆成串行长队）。同股防双跑由 _run_batch 内的同股互斥登记兜底。
    注意路由注册须在 /analyze/{symbol} 之前，否则 "batch" 会被路径参数吞掉。
    """
    syms: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            syms.append(s)
    if not syms:
        return _redirect("/", err="未勾选任何股票，已取消批量分析")
    with get_db() as db:
        known = {r["symbol"]: (r["name"] or r["symbol"])
                 for r in db.execute("SELECT symbol, name FROM watchlist").fetchall()}
    unknown = [s for s in syms if s not in known]
    if unknown:
        return _redirect("/", err=f"以下代码不在自选股中，已取消批量分析：{'、'.join(unknown)}")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/", err="未配置 LLM API Key，请到「设置」页填写后再批量分析")
    est = get_settings()
    cost = f"{len(syms) * est.llm_cost_est_min:.2f}~{len(syms) * est.llm_cost_est_max:.2f}"

    def task():
        return _run_batch(syms, known)

    if jobs.count_queued("批量分析"):  # L4C-5：已有同名排队→拒绝，防连点堆积串行长队
        return _redirect("/", err="已有批量任务排队中，请等它开跑")
    jobs.submit("批量分析", task, resources=("llm",), exclusive=False)
    return _redirect("/", msg=f"已提交批量分析 {len(syms)} 只（预估约 {cost} 元，估算；进度见顶部任务条）"
                              "。本批不含结算复盘；收盘全流程用「跑一轮」或等 15:20 日循环")


@router.post("/analyze/{symbol}")
def analyze(symbol: str, request: Request):
    """提交后台分析：立即返回，看板轮询进度，完成后顶部通知展示结果。

    资源声明 llm 池（DECISION-13）；同股防双跑（L2C-1）：除同名任务互斥外，与批量/
    日循环/精选/抄底评估共享 jobs 同股互斥登记（被占时拒绝提交，任务体内再登记一次
    兜住提交后窗口）。
    """
    if jobs.find_running(f"analyze:{symbol}"):
        return _redirect("/", err=f"{symbol} 已在分析中，请稍候")
    symbol = symbol.strip()
    if jobs.symbol_owner(symbol):
        return _redirect("/", err=f"{symbol} 正由「{jobs.symbol_owner(symbol)}」分析，请稍候")

    def task():
        if not jobs.try_acquire_symbol(symbol, "单股分析"):
            raise RuntimeError(f"同股分析冲突：{symbol} 正由「{jobs.symbol_owner(symbol)}」分析")
        try:
            record = analyzer.analyze(symbol)
            trade_id = engine.handle_decision(record)
            if trade_id:
                with get_db() as db:
                    db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
            return f"{record['name']} {DECISION_BADGE[record['decision']]} ({record['confidence']:.0%})"
        finally:
            jobs.release_symbol(symbol, "单股分析")

    if jobs.submit(f"analyze:{symbol}", task, resources=("llm",)) is None:
        return _redirect("/", err=f"{symbol} 已在分析中，请稍候")
    return _redirect("/", msg=f"已提交 {symbol} 分析，正在后台运行（完成后顶部通知）")


@router.post("/run/daily")
def run_daily(request: Request):
    """后台跑一轮收盘流程：全自选分析 → 结算 → 复盘（全流程语义，与批量分析区分）。

    与 15:20 定时共用稳定名「收盘日循环」，同名互斥——定时与手动不再可能双跑
    （DECISION-13 堵缺口#6）；资源声明 llm+quote（日循环尾部的批量评估是 K 线大户）。
    trigger="manual" 写入 daily_cycle_at，看板区分手动/定时/补跑（DECISION-14）。
    """
    from functools import partial

    from ..scheduler import DAILY_CYCLE_NAME, DAILY_CYCLE_RESOURCES, run_daily_cycle

    if jobs.submit(DAILY_CYCLE_NAME, partial(run_daily_cycle, "manual"),
                   resources=DAILY_CYCLE_RESOURCES) is None:
        return _redirect("/", err="收盘日循环已在进行中（定时 15:20 或手动触发过）")
    return _redirect("/", msg="已提交收盘日循环（分析→结算→复盘），正在后台运行（完成后顶部通知）")


@router.get("/analyses", response_class=HTMLResponse)
def analyses(request: Request):
    return templates.TemplateResponse(
        request, "analyses.html", {"rows": evaluator.review_rows(200), "badge": DECISION_BADGE}
    )


@router.get("/analysis/{analysis_id}", response_class=HTMLResponse)
def analysis_detail(request: Request, analysis_id: int):
    record = analyzer.get_analysis(analysis_id)
    if record is None:
        return _redirect("/analyses", err="记录不存在")
    # 策略历史战绩锚：这条建议出自的策略版本历史上有多准（复盘统计）
    version_stats = next(
        (s for s in stats.strategy_stats() if s["strategy_version"] == record["strategy_version"]), None
    )
    return templates.TemplateResponse(
        request, "analysis_detail.html",
        {"a": record, "context_text": analyzer.format_context(record["snapshot"]),
         "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE, "vstats": version_stats},
    )


@router.get("/paper", response_class=HTMLResponse)
def paper(request: Request, mock: int = 0, account: str = "default",
          err: str | None = None, msg: str | None = None):
    """模拟盘。?mock=1 切换「含测试数据」视图（DECISION-1：KPI 默认只算真实交易）。

    ?account= 切换账户（DECISION-17/D5 版本隔离账户）：default=正式账户，vN=试跑账户
    （与 default 资金/持仓/约束完全独立，试跑交易不计入 default 账户 KPI）；
    账户名白名单校验，非法回退 default。
    """
    accounts = engine.list_accounts()
    names = {a["name"] for a in accounts}
    if account not in names:
        account = engine.DEFAULT_ACCOUNT
    return templates.TemplateResponse(
        request, "paper.html",
        {"account": engine.account_summary(include_mock=bool(mock), account=account),
         "positions": engine.positions(include_mock=bool(mock), account=account),
         "trades": engine.trades(100, include_mock=bool(mock), account=account),
         "accounts": accounts, "current_account": account,
         "badge": DECISION_BADGE, "show_mock": bool(mock), "err": err, "msg": msg},
    )


def _settle_text(summary: dict) -> str:
    """结算摘要 dict → 人话文案（DECISION-2：不再暴露 Python dict 原文）。"""
    parts = []
    if summary.get("filled"):
        parts.append(f"成交待买 {summary['filled']}")
    if summary.get("closed"):
        parts.append(f"平仓 {summary['closed']}")
    if summary.get("skipped"):
        parts.append(f"顺延 {summary['skipped']}")
    return "结算完成：" + (" · ".join(parts) if parts else "无变化")


@router.post("/paper/settle")
def paper_settle(request: Request):
    summary = engine.settle()
    return _redirect("/paper", msg=_settle_text(summary))


@router.get("/review", response_class=HTMLResponse)
def review(request: Request, err: str | None = None, msg: str | None = None, mock: int = 0):
    """复盘。?mock=1 切换「含测试数据」视图（DECISION-1：对比表默认剔除 mock）。

    has_mock：库里已无 mock 数据时不再渲染「含测试数据」开关（批次一 L4-1① 挂账，
    避免白点一次进去和默认视图一模一样）。
    DECISION-17/18 新增：版本并排对比卡（全决策指标 + 提案溯源链接）、本周 vs 上周
    对比行、本周错误决策清单（阈值与迭代切片同一组常量，CB-8）。
    """
    with get_db() as db:
        has_mock = db.execute(
            """SELECT (SELECT COUNT(*) FROM analyses WHERE strategy_version = 'mock')
                    + (SELECT COUNT(*) FROM sim_trades WHERE strategy_version = 'mock')"""
        ).fetchone()[0] > 0
    from ..review.stats import version_compare, weekly_compare, weekly_errors

    # 版本对比卡：提案修订依据溯源（proposed_version → 提案 #id 锚点链接）
    proposal_links: dict[str, dict] = {}
    try:
        from .. import iterate

        for p in iterate.list_proposals():
            proposal_links.setdefault(p["proposed_version"], p)
    except Exception as e:
        log.warning("复盘·提案溯源读取失败: %s", e)
    try:
        vrows = version_compare(include_mock=bool(mock))
    except Exception as e:
        log.warning("复盘·版本对比统计失败: %s", e)
        vrows = []
    try:
        weeks = weekly_compare(include_mock=bool(mock))
    except Exception as e:
        log.warning("复盘·周对比统计失败: %s", e)
        weeks = {"this": None, "prev": None}
    try:
        errors = weekly_errors(include_mock=bool(mock))
    except Exception as e:
        log.warning("复盘·错误清单统计失败: %s", e)
        errors = []
    return templates.TemplateResponse(
        request, "review.html",
        {"stats_rows": stats.strategy_stats(include_mock=bool(mock)), "rows": evaluator.review_rows(100),
         "vrows": vrows, "proposal_links": proposal_links,
         "weeks": weeks, "week_errors": errors,
         "tstats": intraday.t1_stats(), "trows": intraday.event_rows(50),
         "t_event_label": intraday.EVENT_LABEL, "badge": DECISION_BADGE,
         "err": err, "msg": msg, "show_mock": bool(mock), "has_mock": has_mock},
    )


@router.post("/review/evaluate")
def review_evaluate(request: Request):
    n = evaluator.evaluate_pending()
    n_t = intraday.evaluate_events_t1()
    # 异常信号检查（DECISION-15）：手动评估也是 evaluate_pending 完成处，与日循环同款
    # 检查（冷却去重，重复评估不重复提醒）；逐项容错不影响评估本身。
    try:
        from .. import alerts

        n_a = len(alerts.run_anomaly_checks())
    except Exception as e:
        log.warning("异常信号检查失败（不影响评估）: %s", e)
        n_a = 0
    text = f"已评估 {n} 条决策、{n_t} 条做T事件"
    if n_a:
        text += f"、发现 {n_a} 条异常信号（见看板提醒区）"
    return _redirect("/review", msg=text)


# DECISION-16 绑定条款：回填加速入口与 B4 绑定交付（用户 §4.6 一：「B4 未验收，回填
# 不得启用」）。本批 B3 与 B4 同批交付且均已实现（版本隔离账户 + 试跑链路），置 True
# 启用回填入口；若后续评审把 B4 打回回滚，把此开关置 False 即整体禁用回填（路由给
# 人话提示），无需删功能。安全红线不受此开关影响：回填只落决策，永不切换默认版本。
BACKFILL_NEEDS_B4 = True
BACKFILL_MAX_DAYS = 20   # 单次回填天数上限（成本护栏；回填窗口本身受 K 线 21 根余量约束）
BACKFILL_DEFAULT_DAYS = 10  # 回填天数默认值（预估与表单一致）


def _watchlist_names() -> dict[str, str]:
    with get_db() as db:
        return {r["symbol"]: (r["name"] or r["symbol"])
                for r in db.execute("SELECT symbol, name FROM watchlist").fetchall()}


def _slice_notes(version: str) -> list[dict]:
    """迭代页归因切片引导（DECISION-16）：三切片样本是否足够；不足时给
    「还差 N 条，预计 X 个交易日」（按近期日均决策量推算，数据不足为 None 显示"—"）。"""
    from .. import iterate
    from ..report import attribution_slices

    notes = []
    try:
        slices = attribution_slices(version=version)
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
                         "eta": iterate.estimate_days(gap["need"], version=None)})
            notes.append(note)
            continue
        note["ready"] = True
        if s["kind"] == "mono":
            note["verdict"] = "三桶单调递增 ✓" if s.get("monotonic") else "样本已足，但尚未单调（置信度失准）"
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
    return templates.TemplateResponse(
        request, "iterate.html",
        {"thresholds": [iterate.threshold_status(v) for v in versions],
         "min_tracked": iterate.MIN_TRACKED_DECISIONS, "min_days": iterate.MIN_TRADE_DAYS,
         "default_version": cur_default, "versions": versions,
         "slice_notes": _slice_notes(cur_default),
         "backfill": estimate, "backfill_enabled": BACKFILL_NEEDS_B4,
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
    """用 vN 试跑（DECISION-17/D5 版本隔离账户）：批量把自选股用 vN 模板 + 隔离账户 vN
    跑一轮分析（复用批量基础设施，resources=("llm",)）。

    - 账户隔离：交易全部进账户 vN（资金/持仓/组合约束独立），不碰 default 账户；
    - 只允许试跑非默认版本（默认版本走正常链路，无「试跑」语义）；
    - 系统任何路径不会因此切换默认版本（安全红线，切换仅在设置页人工操作）。
    """
    version = version.strip()
    if version not in analyzer.list_strategies() or not version.startswith("v"):
        return _redirect("/iterate", err=f"策略版本不存在: {version}")
    if version == analyzer.default_version():
        return _redirect("/iterate", err=f"{version} 已是默认版本，走正常分析链路即可，无需试跑")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/iterate", err="未配置 LLM API Key，请到「设置」页填写后再试跑")
    names = _watchlist_names()
    if not names:
        return _redirect("/iterate", err="自选股为空，先在看板添加自选再试跑")
    settings = get_settings()
    n = len(names)
    cost = f"{n * settings.llm_cost_est_min:.2f}~{n * settings.llm_cost_est_max:.2f}"
    engine.ensure_account(version)  # 试跑账户懒创建（初始资金同 default，资金独立）

    def task():
        return _run_batch(sorted(names), names, version=version, account=version,
                          task_label=f"试跑分析（{version}）")

    if jobs.find_running(f"试跑分析:{version}"):
        return _redirect("/iterate", err=f"{version} 试跑已在进行中")
    jobs.submit(f"试跑分析:{version}", task, resources=("llm",))
    return _redirect("/iterate",
                     msg=f"已提交 {version} 试跑 {n} 只（预估约 {cost} 元，估算；进度见顶部任务条）。"
                         f"分析与模拟交易全部走隔离账户 {version}，不影响 default 账户；"
                         "积累 T+5 后到「复盘」页看新旧版本对比")


@router.post("/iterate/backfill")
def iterate_backfill(request: Request, version: str = Form("v1"), days: str = Form("10")):
    """回填加速（DECISION-16/B3）：真 LLM 逐日回填历史决策，加速迭代门槛与归因样本积累。

    - 入口语义 =「预估 → 确认 → 真跑」：页面展示 N 次调用约 X~Y 元（估算常量口径，
      同批次三），confirm 弹窗二次确认后才提交任务（本路由不再二次收费校验之外加跑）；
    - 走 jobs.submit（llm 池）后台执行（backfill.run_decisions）：只落决策与跟踪，
      不进模拟盘；记录标注 analyses.source='backfill'（门槛精确匹配不受影响，CB-6③）；
    - 与 B4 绑定交付（BACKFILL_NEEDS_B4）：B4 未验收回填不得启用——本批同批交付，
      开关开启；B4 若被回滚，置 False 即禁用。
    """
    if not BACKFILL_NEEDS_B4:
        return _redirect("/iterate", err="回填加速未启用：该入口与 B4（试跑/版本隔离账户）绑定验收，B4 未验收前不得启用")
    version = version.strip()
    if version not in analyzer.list_strategies() or not version.startswith("v"):
        return _redirect("/iterate", err=f"策略版本不存在: {version}")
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
        text = (f"回填加速完成（{version} × {n_days} 交易日）：新增决策 {r['decisions']} 条"
                f"（跳过已有 {r['skipped']} · 失败 {r['errors']}），记录均已标注 backfill")
        if r["errors"]:
            text += "。失败明细见任务进度条"
        return text

    if jobs.count_queued("回填加速"):
        return _redirect("/iterate", err="已有回填任务排队中，请等它完成")
    jobs.submit("回填加速", task, resources=("llm",), exclusive=False)
    return _redirect("/iterate",
                     msg=f"已提交回填加速（{version} × {n_days} 天 ≈ {calls} 次调用，约 {cost} 元，估算；"
                         "进度见顶部任务条）。回填只补决策与 T+5 跟踪，不进模拟盘、不改默认版本")



def _mask_key(key: str | None) -> str:
    if not key:
        return ""
    return f"••••••{key[-4:]}" if len(key) > 8 else "••••••"


@router.get("/quotes")
def quotes():
    """自选股实时价格 + 各股最新决策摘要（轮询接口，行情 4 秒缓存，决策实时读库）。

    decisions 供看板把分析完成后的新决策徽章局部上屏（DECISION-6 / 批次一 L4-7①
    挂账）：任务完成 toast 说"完成了"的同时，5 秒轮询顺带把该行徽章换新，无需整页刷新。
    """
    from datetime import datetime

    with get_db() as db:
        symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall()]
    data = cache.cached("quotes", 4, lambda: em.batch_spot(symbols))
    return JSONResponse(
        {"quotes": data, "decisions": _latest_analysis_map(),
         "time": datetime.now().strftime("%H:%M:%S")}
    )


@router.post("/quotes/refresh")
def quotes_refresh():
    """手动强制刷新：清缓存后立即重新拉取行情。"""
    from datetime import datetime

    cache.invalidate("quotes")
    cache.invalidate("spot:")
    with get_db() as db:
        symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall()]
    data = em.batch_spot(symbols)
    return JSONResponse(
        {"quotes": data, "decisions": _latest_analysis_map(),
         "time": datetime.now().strftime("%H:%M:%S")}
    )


@router.get("/scan", response_class=HTMLResponse)
def scan(request: Request, err: str | None = None, msg: str | None = None,
         sort: str | None = None, direction: str | None = Query(None, alias="dir")):
    from ..scanner import market_scan

    overview = market.market_overview()
    boards = cache.cached("boards", 120, em.all_boards)
    top_boards = sorted(
        (b for b in boards.values() if isinstance(b.get("pct_change"), (int, float))),
        key=lambda b: -b["pct_change"],
    )[:8]
    scan_data = cache.cached("scan_candidates", 300, market_scan)
    # 候选表排序（DECISION-8）：与抄底页同一套服务端参数/白名单（A3 复用）；
    # 不排序时保持 scanner 原序（按各风格命中强度），浅拷贝不写回共享缓存
    sk = parse_sort(sort, direction, SCAN_SORT_FIELDS)
    if sk:
        scan_data = {**scan_data, "styles": [
            {**st, "candidates": sort_rows(st["candidates"], sk[0], sk[1], SCAN_SORT_FIELDS)}
            for st in scan_data["styles"]
        ]}
    # 今日已精选的分析结果（含理由，供扫描页展示证据链）
    from ..db import loads

    with get_db() as db:
        today_rows = []
        for r in db.execute(
            """SELECT id, symbol, name, decision, confidence, reasons, summary, created_at
               FROM analyses WHERE created_at >= date('now','localtime') ORDER BY id DESC LIMIT 20"""
        ).fetchall():
            row = dict(r)
            row["reasons"] = (loads(row["reasons"]) or [])[:2]
            today_rows.append(row)
    # 策略历史表现锚点（可靠性参考）
    stats_rows = stats.strategy_stats()
    # 已自选集合（L4B-3）：板块成份股行内「加自选」按钮对已自选股显示"已自选"标注
    with get_db() as db:
        watch_symbols = sorted(r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall())
    return templates.TemplateResponse(
        request, "scan.html",
        {
            "overview": overview, "top_boards": top_boards,
            "scan": scan_data, "today_results": today_rows,
            "stats_rows": stats_rows,
            "badge": DECISION_BADGE, "err": err, "msg": msg,
            "sort_key": sk[0] if sk else "", "sort_dir": sk[1] if sk else "",
            "dir_labels": SORT_DIR_LABELS[sk[0]] if sk else ("涨幅最高优先", "跌幅最深优先"),
            "th_links": _sort_th_links(sk[0] if sk else None, sk[1] if sk else None, "/scan", SCAN_SORT_FIELDS),
            "board_options": _board_options(boards),
            "watch_symbols": watch_symbols,
            # 表单 action 透传当前排序（L2B-1 同根因横向：精选 POST 后回 /scan 不丢排序）
            "scan_qs": f"sort={sk[0]}&dir={sk[1]}" if sk else "",
        },
    )


@router.post("/scan/analyze")
def scan_analyze(request: Request, n: int = Form(5)):
    from ..scanner import analyze_top

    def task():
        r = analyze_top(n)
        return f"精选完成：成功 {r['analyzed']} · 失败 {r['errors']}"

    # 稳定任务名（DECISION-13 堵缺口#4：原名内嵌 n，不同 n 即不同名可并发抢 LLM 配额）；
    # 资源声明 llm 池
    if jobs.submit("LLM精选", task, resources=("llm",)) is None:
        return _redirect(_page_back(request, "/scan"), err="精选任务已在进行中")
    return _redirect(_page_back(request, "/scan"), msg=f"已提交精选前 {n} 只，后台运行中（完成后顶部通知）")


# 板块代码形态（东财行业/概念板块统一 BK+数字）；用于 /board/{code} 白名单校验防注入
_BOARD_CODE_RE = re.compile(r"^BK\d{4,6}$")


@router.get("/boards")
def boards_list():
    """全部板块清单（行业+概念），板块选择器数据接口（DECISION-8）。

    与 /scan 页共用同一 TTL 缓存（cache key=boards，120 秒）；行情源故障降级为
    ok=False + 人话错误，不抛 500。
    """
    try:
        boards = cache.cached("boards", 120, em.all_boards)
    except Exception as e:
        log.warning("板块清单拉取失败: %s", e)
        return JSONResponse({"ok": False, "error": "板块清单拉取失败（行情源异常），请稍后再试", "boards": []})
    return JSONResponse({"ok": True, "boards": _board_options(boards)})


@router.get("/board/{code}")
def board_constituents_view(code: str):
    """板块成份股行情表现（DECISION-8 全量板块选择器）：任意板块可查，不限当日强势。

    数据源 em.board_constituents（按当日涨跌幅降序，pz=100 单页上限一次拉全），
    TTL 缓存 120 秒；code 白名单（BK+数字）防注入；行情源故障返回人话错误不抛 500。
    """
    code = code.strip().upper()
    if not _BOARD_CODE_RE.fullmatch(code):
        return JSONResponse({"ok": False, "error": "板块代码格式无效"})
    try:
        rows = cache.cached(f"board:cons:{code}", 120, lambda: em.board_constituents(code, limit=100))
    except Exception as e:
        log.warning("板块成份股拉取失败 %s: %s", code, e)
        return JSONResponse({"ok": False, "error": "板块成份股拉取失败（行情源异常），请稍后再试"})
    return JSONResponse({"ok": True, "code": code, "rows": rows})


# —— L4B-10：/bottom 心跳后台化（看板 A6 stale-while-revalidate 等价应用）。
# 冷启动/缓存过期时 refresh_members 对在池成员逐只拉K（600+ 只实测 12~19s），原先
# 同步阻塞首请求。改为：cache.peek 未命中 → 后台单飞线程刷新（完成后自然写回 TTL 缓存），
# 页面立即用 DB 里上次扫描结果渲染（watch_rows 纯 DB 读，不拉网），前端提示条+轮询换新。
_bh_lock = threading.Lock()
_bh_active = False


def _in_pytest() -> bool:
    """R-1 守卫：是否处于 pytest 进程内。

    pytest 运行时自动设置 PYTEST_CURRENT_TEST 且整个进程存续期常驻（不随单个测试
    结束清除），对「daemon 心跳线程在 monkeypatch 恢复后/测试收尾时才真正执行
    refresh_members（真拉K + UPDATE 共享 bottom_watchlist 全表）」的延迟场景天然
    覆盖，业务侧零配置；选它而非自定义 env（如 STOCK_MONITOR_NO_HEARTBEAT）是因
    为后者需要每个测试入口配合设置，漏配即失效。模块级函数便于测试覆写。
    """
    return "PYTEST_CURRENT_TEST" in os.environ


def _bottom_heartbeat_async() -> None:
    """后台单飞刷新抄底名单心跳（同一时刻仅一个线程，防重复拉K）。

    R-1 守卫：pytest 进程内不起后台线程——心跳会绕过 tmp_db 隔离写真实共享库
    （回归实测：574 测试运行窗口内 bottom_watchlist 631 行 updated_at 被批量刷新、
    库文件 sha256 变化）。页面语义不受影响：peek miss 仍渲染 stale 行 +
    refreshing=True 提示条，依赖线程真实触发的测试显式覆写 _in_pytest。
    """
    if _in_pytest():
        return
    global _bh_active
    with _bh_lock:
        if _bh_active:
            return
        _bh_active = True

    def _run():
        global _bh_active
        try:
            from .. import bottom as bottom_mod

            cache.cached("bottom:watch", bottom_mod.cache_ttl(), bottom_mod.refresh_members)
            log.info("抄底名单后台心跳完成")
        except Exception as e:
            log.warning("抄底名单后台心跳失败: %s", e)
        finally:
            with _bh_lock:
                _bh_active = False

    threading.Thread(target=_run, daemon=True, name="bottom-heartbeat").start()


@router.get("/bottom", response_class=HTMLResponse)
def bottom(request: Request, err: str | None = None, msg: str | None = None,
           sort: str | None = None, direction: str | None = Query(None, alias="dir")):
    """抄底观察名单：粘性状态机（阴跌中→已现止跌→收复MA20→出池），进池后不因转涨丢失。

    视图（DECISION-7）：默认 = 全场按近20日跌幅（最深在前）的「重点前 20」，修复 A-06
    组内榜一误导（全场最深必在第 1 行）；其余按状态分组折叠、真懒加载（默认页不渲染
    600+ 行，展开才拉 /bottom/group）。带合法 sort 参数 = 全场数据平铺排序（状态分组
    不生效——TA-8：排序语义必须全场一致）。query 参数是排序状态唯一事实源（TA-9）。

    L4B-10 冷启动：心跳缓存命中（TTL 内）照旧同步拿刷新计数；未命中（服务刚启动/
    数据过期）不再阻塞 12~19s——后台单飞刷新，页面先用上次扫描结果渲染（stale），
    顶部提示条 + 前端轮询自动换新（local 换新不整页导航，T4 同款保护）。
    """
    from .. import bottom as bottom_mod
    from ..db import get_setting

    refresh = cache.peek("bottom:watch")
    refreshing = refresh is None
    if refreshing:
        _bottom_heartbeat_async()
    rows = bottom_mod.watch_rows()
    latest = bottom_mod.latest_analyses([r["symbol"] for r in rows])
    # 渲染前浅拷贝：不把展示字段写进共享缓存对象
    rows = [{**r, "analysis": latest.get(r["symbol"])} for r in rows]
    boards = bottom_mod.board_map() if rows else {}  # 空名单不发板块清单请求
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
    return templates.TemplateResponse(
        request, "bottom.html",
        {"rows": rows, "refresh": refresh, "refreshing": refreshing,
         "exited_n": bottom_mod.exited_count(),
         "full_scan_at": get_setting(bottom_mod.FULL_SCAN_KEY),
         "status_label": bottom_mod.STATUS_LABEL, "today_rows": bottom_mod.today_records(),
         "boards": boards,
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
    boards = bottom_mod.board_map() if page else {}
    remaining = total - offset - len(page)
    more = None
    if remaining > 0:
        more = {"status": status, "sort": sk[0], "dir": sk[1], "exclude": exclude,
                "offset": offset + len(page), "remaining": remaining}
    return templates.TemplateResponse(
        request, "_bottom_rows.html",
        {"rows": page, "boards": boards, "status_label": bottom_mod.STATUS_LABEL,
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
    """后台跑全市场完美扫描：全清单逐只日K → 进池/流转/出池（约 3~6 分钟，零预筛盲区）。"""
    from .. import bottom as bottom_mod

    def task():
        r = bottom_mod.full_scan()
        return (f"全市场扫描完成：清单 {r['universe']} 只、K线成功 {r['kline_ok']}（失败 {r['kline_failed']}），"
                f"新入池 {r['entered']}、状态流转 {r['transitions']}、出池 {r['exited']}")

    if jobs.submit("抄底全市场扫描", task, resources=("quote",)) is None:
        return _redirect(_bottom_back(request), err="全市场扫描已在进行中")
    return _redirect(_bottom_back(request), msg="已提交全市场扫描（约3-5分钟），完成后顶部通知")


@router.post("/bottom/analyze/{symbol}")
def bottom_analyze(symbol: str, request: Request):
    """提交单股抄底评估：只出分析与建议，不进模拟盘（复盘页自动跟踪 T+5 验证）。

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
            return f"{record['name']} 抄底评估: {DECISION_BADGE[record['decision']]} ({record['confidence']:.0%})"
        finally:
            jobs.release_symbol(symbol, "抄底评估")

    if jobs.submit(f"bottom-analyze:{symbol}", task, resources=("llm",)) is None:
        return _redirect(_bottom_back(request), err=f"{symbol} 已在分析中，请稍候")
    return _redirect(_bottom_back(request), msg=f"已提交 {symbol} 抄底评估，正在后台运行（完成后顶部通知）")


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, err: str | None = None, msg: str | None = None):
    from ..db import get_setting

    cfg = analyzer.llm_config()
    return templates.TemplateResponse(
        request, "settings.html",
        {
            "base_url": get_setting("llm_base_url") or cfg["base_url"],
            "model": get_setting("llm_model") or cfg["model"],
            "timeout": cfg["timeout"],
            "saved_key": get_setting("llm_api_key"),
            "masked_key": _mask_key(cfg["api_key"]),
            "configured": bool(cfg["api_key"]),
            "env_key_exists": bool(get_settings().llm_api_key),
            # 默认策略版本（DECISION-17 人工切换入口）：当前值 + 全部可选模板
            "versions": analyzer.list_strategies(),
            "default_version": analyzer.default_version(),
            "err": err, "msg": msg,
        },
    )


@router.post("/settings/default-version")
def settings_default_version(request: Request, version: str = Form(...)):
    """默认策略版本人工切换（DECISION-17）：系统里唯一的切换写入入口。

    安全红线（任务书 B.7）：系统任何情况下不自动切换默认版本——定时任务/迭代提案/
    分析链路均无写该键的路径（可全仓 grep default_strategy_version 验证，仅
    analyzer.set_default_version 写入且只被本路由调用）；切换动作在服务日志显式记录。
    """
    version = version.strip()
    if version not in analyzer.list_strategies():
        return _redirect("/settings", err=f"策略模板不存在，切换被拒绝: {version}")
    prev = analyzer.default_version()
    if version == prev:
        return _redirect("/settings", msg=f"默认策略版本已是 {version}，无需切换")
    analyzer.set_default_version(version)
    return _redirect("/settings",
                     msg=f"默认策略版本已切换：{prev} → {version}（人工操作，已记入服务日志；"
                         "系统不会自动切换/切回，日循环与单股分析即刻使用新默认版本）")


@router.post("/settings/save")
def settings_save(request: Request, base_url: str = Form(""), model: str = Form(""),
                  api_key: str = Form(""), llm_timeout: str = Form("")):
    base_url, model, api_key = base_url.strip(), model.strip(), api_key.strip()
    if not base_url.startswith(("http://", "https://")):
        return _redirect("/settings", err="Base URL 必须以 http:// 或 https:// 开头")
    set_setting("llm_base_url", analyzer.normalize_base_url(base_url))
    set_setting("llm_model", model)
    if llm_timeout.strip():
        try:
            timeout = int(llm_timeout)
            if not (5 <= timeout <= 600):
                raise ValueError
            set_setting("llm_timeout", str(timeout))
        except ValueError:
            return _redirect("/settings", err="超时秒数须为 5~600 的整数")
    if api_key:  # 留空表示不修改已保存的 key
        set_setting("llm_api_key", api_key)
    return _redirect("/settings", msg="已保存")


@router.post("/settings/test")
def settings_test(request: Request, base_url: str = Form(""), model: str = Form(""),
                  api_key: str = Form("")):
    """用表单当前值测试（留空的字段回退到已保存配置），不落库。"""
    saved = analyzer.llm_config()
    cfg = {
        "base_url": base_url.strip() or saved["base_url"],
        "model": model.strip() or saved["model"],
        "api_key": api_key.strip() or saved["api_key"],
        "timeout": saved["timeout"],
    }
    try:
        reply = analyzer.chat_llm("你是连通性测试助手。", '请只回复 JSON: {"ok": true}', cfg=cfg)
        import json as _json

        parsed = _json.loads(reply.strip().removeprefix("```json").removesuffix("```").strip())
        if not isinstance(parsed, dict) or "ok" not in parsed:
            raise ValueError(f"返回内容异常: {reply[:100]}")
        return _redirect("/settings", msg=f"连接成功，模型 {cfg['model']} 返回正常")
    except Exception as e:
        log.warning("LLM 连接测试失败: %s", e)
        return _redirect("/settings", err="连接失败：请检查 Base URL、模型名与 API Key 是否正确（详见服务日志）")
