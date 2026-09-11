"""Web 路由：看板 / 扫描 / 决策 / 模拟盘 / 复盘 / 设置。"""
import logging

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .. import analyzer, cache, jobs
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
def dashboard(request: Request, err: str | None = None, msg: str | None = None):
    try:
        overview = market.market_overview()
    except Exception as e:
        log.warning("市场概览失败: %s", e)
        overview = {"china": [], "overseas": [], "usdcny": None}
    return templates.TemplateResponse(
        request, "dashboard.html",
        {
            "overview": overview, "rows": _watchlist_rows(),
            "account": engine.account_summary(), "err": err, "msg": msg,
            "badge": DECISION_BADGE, "hbadge": HOLDER_BADGE,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
        },
    )


@router.get("/jobs/status")
def jobs_status():
    return JSONResponse(jobs.summary())


@router.post("/watchlist/add")
def watchlist_add(request: Request, symbol: str = Form(...)):
    symbol = symbol.strip()
    try:
        from ..datasource import stock as ds

        ds.normalize_symbol(symbol)
        name = ds.fetch_name(symbol)
    except Exception as e:
        return _redirect("/", err=f"无效代码或行情接口失败: {symbol}（{e}）")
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


@router.post("/analyze/{symbol}")
def analyze(symbol: str, request: Request):
    """提交后台分析：立即返回，看板轮询进度，完成后自动刷新展示。"""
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
    return _redirect("/", msg=f"已提交 {symbol} 分析，正在后台运行（完成后本页自动刷新）")


@router.post("/run/daily")
def run_daily(request: Request):
    """后台跑一轮收盘流程：全自选分析 → 结算 → 复盘。"""
    from ..scheduler import run_daily_cycle

    if jobs.submit("全量分析→结算→复盘", run_daily_cycle) is None:
        return _redirect("/", err="全量分析已在进行中")
    return _redirect("/", msg="已提交全量分析，正在后台运行（完成后自动刷新）")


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
def paper(request: Request):
    return templates.TemplateResponse(
        request, "paper.html",
        {"account": engine.account_summary(), "positions": engine.positions(),
         "trades": engine.trades(100), "badge": DECISION_BADGE},
    )


@router.post("/paper/settle")
def paper_settle(request: Request):
    summary = engine.settle()
    return _redirect("/paper", err=f"结算完成: {summary}")


@router.get("/review", response_class=HTMLResponse)
def review(request: Request, err: str | None = None):
    return templates.TemplateResponse(
        request, "review.html",
        {"stats_rows": stats.strategy_stats(), "rows": evaluator.review_rows(100), "badge": DECISION_BADGE, "err": err},
    )


@router.post("/review/evaluate")
def review_evaluate(request: Request):
    n = evaluator.evaluate_pending()
    return _redirect("/review", err=f"已评估 {n} 条决策")


@router.get("/iterate", response_class=HTMLResponse)
def iterate_page(request: Request, msg: str | None = None):
    from .. import iterate
    from ..analyzer import list_strategies

    versions = [v for v in list_strategies() if v.startswith("v")] or ["v1"]
    return templates.TemplateResponse(
        request, "iterate.html",
        {"thresholds": [iterate.threshold_status(v) for v in versions],
         "proposals": iterate.list_proposals(), "msg": msg},
    )


@router.post("/iterate/generate")
def iterate_generate(request: Request, version: str = Form("v1")):
    from .. import iterate

    result = iterate.generate_proposal(version)
    msg = (f"提案 #{result['id']}（{version} → {result['proposed_version']}）已生成，含 {result['n_changes']} 条修订，待审核"
           if result["ok"] else f"未生成提案：{result['reason']}")
    return _redirect("/iterate", msg=msg)


@router.post("/iterate/decide")
def iterate_decide(request: Request, id: int = Form(...), approve: str = Form("0")):
    from .. import iterate

    try:
        msg = iterate.decide(id, approve == "1")
    except ValueError as e:
        msg = str(e)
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
def scan(request: Request, err: str | None = None):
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
            "badge": DECISION_BADGE, "err": err,
        },
    )


@router.post("/scan/analyze")
def scan_analyze(request: Request, n: int = Form(5)):
    from ..scanner import analyze_top

    if jobs.submit(f"LLM精选{n}只", lambda: analyze_top(n)) is None:
        return _redirect("/scan", err="精选任务已在进行中")
    return _redirect("/scan", msg=f"已提交精选前 {n} 只，后台运行中（完成后自动刷新）")


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, err: str | None = None):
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
            "err": err,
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
    return _redirect("/settings", err="已保存")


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
        return _redirect("/settings", err=f"连接成功，模型 {cfg['model']} 返回正常")
    except Exception as e:
        return _redirect("/settings", err=f"连接失败: {e}")
