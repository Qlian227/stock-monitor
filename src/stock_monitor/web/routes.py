"""Web 路由：看板 / 扫描 / 决策 / 模拟盘 / 复盘 / 设置。"""
import logging

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .. import analyzer, cache, intraday, jobs
from ..config import get_settings
from ..datasource import em, market
from ..db import get_db, set_setting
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


def _watchlist_rows() -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    with get_db() as db:
        watch = [dict(r) for r in db.execute("SELECT * FROM watchlist ORDER BY added_at DESC").fetchall()]
        latest_map = {
            r["symbol"]: dict(r) for r in db.execute(
                """SELECT symbol, id, decision, confidence, holder_action, entry_trigger, created_at
                   FROM analyses a
                   WHERE id IN (SELECT MAX(id) FROM analyses GROUP BY symbol)"""
            ).fetchall()
        }
    # 个股上下文互相独立，并行抓取（冷缓存时串行会明显变慢）
    with ThreadPoolExecutor(max_workers=8) as pool:
        ctxs = list(pool.map(lambda w: _ctx(w["symbol"]), watch))
    rows = []
    for w, ctx in zip(watch, ctxs):
        row = {**w, **ctx, "latest_analysis": latest_map.get(w["symbol"])}
        rows.append(row)
    return rows


def _redirect(url: str, err: str | None = None, msg: str | None = None) -> RedirectResponse:
    from urllib.parse import quote

    if err:
        url = f"{url}?err={quote(err)}"
    elif msg:
        url = f"{url}?msg={quote(msg)}"
    return RedirectResponse(url, status_code=303)


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, err: str | None = None, msg: str | None = None, mock: int = 0):
    """看板。?mock=1 切换「含测试数据」视图（DECISION-1：KPI 默认只算真实交易）。"""
    try:
        overview = market.market_overview()
    except Exception as e:
        log.warning("市场概览失败: %s", e)
        overview = {"china": [], "overseas": [], "usdcny": None}
    return templates.TemplateResponse(
        request, "dashboard.html",
        {
            "overview": overview, "rows": _watchlist_rows(),
            "account": engine.account_summary(include_mock=bool(mock)), "err": err, "msg": msg,
            "show_mock": bool(mock),
            "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE,
            "t_events": intraday.today_events(), "t_event_label": intraday.EVENT_LABEL,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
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
    """今日做T触发事件（看板 30 秒轮询）。"""
    from datetime import datetime

    return JSONResponse(
        {"events": intraday.today_events(), "time": datetime.now().strftime("%H:%M:%S")}
    )


@router.post("/analyze/{symbol}")
def analyze(symbol: str, request: Request):
    """提交后台分析：立即返回，看板轮询进度，完成后顶部通知展示结果。"""
    if jobs.find_running(f"analyze:{symbol}"):
        return _redirect("/", err=f"{symbol} 已在分析中，请稍候")
    symbol = symbol.strip()

    def task():
        record = analyzer.analyze(symbol)
        trade_id = engine.handle_decision(record)
        if trade_id:
            with get_db() as db:
                db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
        return f"{record['name']} {DECISION_BADGE[record['decision']]} ({record['confidence']:.0%})"

    if jobs.submit(f"analyze:{symbol}", task) is None:
        return _redirect("/", err=f"{symbol} 已在分析中，请稍候")
    return _redirect("/", msg=f"已提交 {symbol} 分析，正在后台运行（完成后顶部通知）")


@router.post("/run/daily")
def run_daily(request: Request):
    """后台跑一轮收盘流程：全自选分析 → 结算 → 复盘。"""
    from ..scheduler import run_daily_cycle

    if jobs.submit("全量分析→结算→复盘", run_daily_cycle) is None:
        return _redirect("/", err="全量分析已在进行中")
    return _redirect("/", msg="已提交全量分析，正在后台运行（完成后顶部通知）")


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
def paper(request: Request, mock: int = 0, err: str | None = None, msg: str | None = None):
    """模拟盘。?mock=1 切换「含测试数据」视图（DECISION-1：KPI 默认只算真实交易）。"""
    return templates.TemplateResponse(
        request, "paper.html",
        {"account": engine.account_summary(include_mock=bool(mock)),
         "positions": engine.positions(include_mock=bool(mock)),
         "trades": engine.trades(100, include_mock=bool(mock)),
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
    """复盘。?mock=1 切换「含测试数据」视图（DECISION-1：对比表默认剔除 mock）。"""
    return templates.TemplateResponse(
        request, "review.html",
        {"stats_rows": stats.strategy_stats(include_mock=bool(mock)), "rows": evaluator.review_rows(100),
         "tstats": intraday.t1_stats(), "trows": intraday.event_rows(50),
         "t_event_label": intraday.EVENT_LABEL, "badge": DECISION_BADGE,
         "err": err, "msg": msg, "show_mock": bool(mock)},
    )


@router.post("/review/evaluate")
def review_evaluate(request: Request):
    n = evaluator.evaluate_pending()
    n_t = intraday.evaluate_events_t1()
    return _redirect("/review", msg=f"已评估 {n} 条决策、{n_t} 条做T事件")


@router.get("/iterate", response_class=HTMLResponse)
def iterate_page(request: Request, msg: str | None = None, err: str | None = None):
    from .. import iterate
    from ..analyzer import list_strategies

    versions = [v for v in list_strategies() if v.startswith("v")] or ["v1"]
    return templates.TemplateResponse(
        request, "iterate.html",
        {"thresholds": [iterate.threshold_status(v) for v in versions],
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
        msg = iterate.decide(id, approve == "1")
    except ValueError as e:
        return _redirect("/iterate", err=str(e))
    return _redirect("/iterate", msg=msg)


def _mask_key(key: str | None) -> str:
    if not key:
        return ""
    return f"••••••{key[-4:]}" if len(key) > 8 else "••••••"


@router.get("/quotes")
def quotes():
    """自选股实时价格（轮询接口，4 秒缓存）。"""
    from datetime import datetime

    with get_db() as db:
        symbols = [r["symbol"] for r in db.execute("SELECT symbol FROM watchlist").fetchall()]
    data = cache.cached("quotes", 4, lambda: em.batch_spot(symbols))
    return JSONResponse(
        {"quotes": data, "time": datetime.now().strftime("%H:%M:%S")}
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
        {"quotes": data, "time": datetime.now().strftime("%H:%M:%S")}
    )


@router.get("/scan", response_class=HTMLResponse)
def scan(request: Request, err: str | None = None, msg: str | None = None):
    from ..scanner import market_scan

    overview = market.market_overview()
    boards = cache.cached("boards", 120, em.all_boards)
    top_boards = sorted(
        (b for b in boards.values() if isinstance(b.get("pct_change"), (int, float))),
        key=lambda b: -b["pct_change"],
    )[:8]
    scan_data = cache.cached("scan_candidates", 300, market_scan)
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
    return templates.TemplateResponse(
        request, "scan.html",
        {
            "overview": overview, "top_boards": top_boards,
            "scan": scan_data, "today_results": today_rows,
            "stats_rows": stats_rows,
            "badge": DECISION_BADGE, "err": err, "msg": msg,
        },
    )


@router.post("/scan/analyze")
def scan_analyze(request: Request, n: int = Form(5)):
    from ..scanner import analyze_top

    if jobs.submit(f"LLM精选{n}只", lambda: analyze_top(n)) is None:
        return _redirect("/scan", err="精选任务已在进行中")
    return _redirect("/scan", msg=f"已提交精选前 {n} 只，后台运行中（完成后顶部通知）")


@router.get("/bottom", response_class=HTMLResponse)
def bottom(request: Request, err: str | None = None, msg: str | None = None):
    """抄底观察名单：粘性状态机（阴跌中→已现止跌→收复MA20→出池），进池后不因转涨丢失。"""
    from .. import bottom as bottom_mod
    from ..db import get_setting

    try:
        # 心跳：刷新在池成员状态（TTL 缓存，冷启动对名单逐只拉K线，约几秒到十几秒）
        refresh = cache.cached("bottom:watch", bottom_mod.cache_ttl(), bottom_mod.refresh_members)
    except Exception as e:
        log.warning("抄底观察刷新失败: %s", e)
        refresh = None
        err = err or "观察名单状态刷新失败（行情源异常），当前显示上次结果"
    rows = bottom_mod.watch_rows()
    latest = bottom_mod.latest_analyses([r["symbol"] for r in rows])
    # 渲染前浅拷贝：不把展示字段写进共享缓存对象
    rows = [{**r, "analysis": latest.get(r["symbol"])} for r in rows]
    boards = bottom_mod.board_map() if rows else {}  # 空名单不发板块清单请求
    return templates.TemplateResponse(
        request, "bottom.html",
        {"rows": rows, "refresh": refresh, "exited_n": bottom_mod.exited_count(),
         "full_scan_at": get_setting(bottom_mod.FULL_SCAN_KEY),
         "status_label": bottom_mod.STATUS_LABEL, "today_rows": bottom_mod.today_records(),
         "boards": boards,
         "badge": DECISION_BADGE, "llm_ok": bool(analyzer.llm_config()["api_key"]),
         "err": err, "msg": msg},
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
    """手动点名加入观察：不受进池三门槛限制，只需在深跌区（近20日跌幅≤-8%）。"""
    from .. import bottom as bottom_mod
    from ..datasource import stock as ds

    symbol = symbol.strip()
    try:
        symbol, _ = ds.normalize_symbol(symbol)
        name = ds.fetch_name(symbol)
        ok, text = bottom_mod.watch_add(symbol, name)
    except Exception as e:
        log.warning("加入观察失败 %s: %s", symbol, e)
        return _redirect("/bottom", err=f"加入观察失败：行情源暂时不可用，未能确认 {symbol}")
    if ok:
        return _redirect("/bottom", msg=text)
    return _redirect("/bottom", err=text)


@router.post("/bottom/scan/full")
def bottom_full_scan(request: Request):
    """后台跑全市场完美扫描：全清单逐只日K → 进池/流转/出池（约 3~6 分钟，零预筛盲区）。"""
    from .. import bottom as bottom_mod

    def task():
        r = bottom_mod.full_scan()
        return (f"全市场扫描完成：清单 {r['universe']} 只、K线成功 {r['kline_ok']}（失败 {r['kline_failed']}），"
                f"新入池 {r['entered']}、状态流转 {r['transitions']}、出池 {r['exited']}")

    if jobs.submit("抄底全市场扫描", task) is None:
        return _redirect("/bottom", err="全市场扫描已在进行中")
    return _redirect("/bottom", msg="已提交全市场扫描（约3-5分钟），完成后顶部通知")


@router.post("/bottom/analyze/{symbol}")
def bottom_analyze(symbol: str, request: Request):
    """提交单股抄底评估：只出分析与建议，不进模拟盘（复盘页自动跟踪 T+5 验证）。"""
    from .. import bottom as bottom_mod

    symbol = symbol.strip()
    if jobs.find_running(f"bottom-analyze:{symbol}"):
        return _redirect("/bottom", err=f"{symbol} 已在分析中，请稍候")
    if not analyzer.llm_config()["api_key"]:
        return _redirect("/bottom", err="未配置 LLM API Key，请到「设置」页填写")
    with get_db() as db:
        row = db.execute("SELECT name, status FROM bottom_watchlist WHERE symbol = ?", (symbol,)).fetchone()
    if row is None:
        return _redirect("/bottom", err=f"{symbol} 不在抄底观察名单（可在页面下方手动加入观察后再评估）")
    if row["status"] == "exited":
        return _redirect("/bottom", err=f"{row['name']} 已出池（{bottom_mod.EXIT_REASON}），不再提供抄底评估")

    def task():
        # 用最新 K 线重算证据：页面缓存最长 1 小时，旧值会与实时【技术指标】段矛盾
        ev = bottom_mod.analyze_evidence(symbol)
        record = analyzer.analyze(symbol, strategy_version="bottom", extra_evidence=ev)
        return f"{record['name']} 抄底评估: {DECISION_BADGE[record['decision']]} ({record['confidence']:.0%})"

    if jobs.submit(f"bottom-analyze:{symbol}", task) is None:
        return _redirect("/bottom", err=f"{symbol} 已在分析中，请稍候")
    return _redirect("/bottom", msg=f"已提交 {symbol} 抄底评估，正在后台运行（完成后顶部通知）")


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
            "err": err, "msg": msg,
        },
    )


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
