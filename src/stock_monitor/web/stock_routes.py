"""个股入口和独立加载的资料页。缓存键含代码，切换标的不混用上一只的结果。"""

from typing import Annotated, Literal

from fastapi import APIRouter, Path, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import analyzer, cache, dossier, instruments, llmtools
from ..datasource import listings, market, stock
from ..db import get_db
from . import live
from .opportunity_routes import ensure_month
from .routes import DECISION_BADGE, templates

router = APIRouter(prefix="/stock")
Symbol = Annotated[str, Path(pattern="^[0-9]{6}$")]


@router.get("", response_class=HTMLResponse)
def stock_landing(request: Request):
    with get_db() as db:
        watching = db.execute("""SELECT symbol, name FROM watchlist
            ORDER BY quantity IS NOT NULL DESC, added_at DESC""").fetchall()
        recent = db.execute("""SELECT symbol,name,MAX(created_at) AS stamp FROM analyses
            WHERE source='live' AND strategy_version!='mock' GROUP BY symbol ORDER BY stamp DESC LIMIT 8""").fetchall()
    return templates.TemplateResponse(request, "stock_index.html", {"watching": watching, "recent": recent})


@router.get("/{symbol}", response_class=HTMLResponse)
def stock_detail(symbol: Symbol, request: Request, err: str | None = None, msg: str | None = None):
    with get_db() as db:
        holding = db.execute("SELECT * FROM watchlist WHERE symbol=?", (symbol,)).fetchone()
        records = db.execute(
            """
            SELECT a.id,a.created_at,a.decision,a.confidence,a.strategy_version,a.summary,
                   a.entry_trigger,a.invalidation,a.holding_period,o.t5_pct,w.windows,
                   CASE WHEN json_valid(a.snapshot) THEN json_extract(a.snapshot,'$.strategy_context.requested') END requested
              FROM analyses a LEFT JOIN decision_outcomes o ON o.analysis_id=a.id
              LEFT JOIN strategy_outcomes w ON w.analysis_id=a.id
             WHERE a.symbol=? AND a.source='live' AND a.strategy_version!='mock'
             ORDER BY a.created_at DESC, a.id DESC LIMIT 3""",
            (symbol,),
        ).fetchall()
        from ..db import loads
        from .diagnostic import daily

        flow_record = None
        for item in db.execute(
            """SELECT id,snapshot FROM analyses WHERE symbol=? AND source='live'
                AND strategy_version!='mock' AND snapshot LIKE '%"fund_flow"%'
                ORDER BY created_at DESC,id DESC LIMIT 30""",
            (symbol,),
        ):
            rows, _ = daily((loads(item["snapshot"]) or {}).get("stock"))
            if any(v != "缺失" for _, _, v in rows):
                flow_record = item["id"]
                break
    from .. import ai_quality, deep_reports

    from ..review.evaluator import display_result
    records = [display_result(r) for r in records]
    attempts = ai_quality.recent(symbol=symbol, limit=1)
    last = attempts[0] if attempts else None
    return templates.TemplateResponse(
        request,
        "stock.html",
        {
            "symbol": symbol,
            "name": instruments.name(symbol) or (holding["name"] if holding else ""),
            "holding": holding,
            "records": records,
            "deep": deep_reports.panel(records[0]["id"]) if records else None,
            "flow_record": flow_record,
            "quality": last if last and last["status"] in ("draft", "failed", "partial") else None,
            "badge": DECISION_BADGE,
            "err": err,
            "msg": msg,
            "llm_ok": bool(analyzer.llm_config()["api_key"]),
            "version": analyzer.default_version(),
        },
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/{symbol}/quant", response_class=HTMLResponse)
def stock_evidence(symbol: Symbol, request: Request):
    from .. import evidence
    from ..datasource import history

    day = history.status()["last_day"]
    if not day:
        return HTMLResponse(
            '<section class="card muted">尚无收盘日线，请到<a href="/settings">系统设置</a>同步。</section>'
        )
    quant = evidence.build(symbol, day, listings.last_close())
    return templates.TemplateResponse(request, "_quant.html", {"quant": quant})


@router.get("/{symbol}/{part}")
def stock_section(symbol: Symbol, part: Literal["facts", "quote", "funds", "financials", "news"]):
    parts = {
        "facts": (180, dossier.candles),
        "quote": (15, dossier.quote),
        "funds": (300, stock.fetch_fund_flow),
        "financials": (3600, llmtools.financials),
        "news": (600, market.stock_news),
    }
    if part in ("facts", "quote"):
        snapshot, market_state = live.read("listings:market", listings.market_snapshot)
        if part == "quote" and snapshot:
            row = dossier.market_quote(symbol, snapshot)
            if row:
                return JSONResponse({"data": row})
    if part == "facts":
        _, month_state = ensure_month()
    ttl, load = parts[part]
    key = f"stock:{part}:{symbol}"

    def fetch():
        # 阴性结果也要有终态，不能让空公告变成无限加载。
        return {"data": load(symbol)}

    result, state = live.read(key, lambda: cache.cached(key, ttl, fetch))
    if state == "loading":
        return JSONResponse({"state": "loading"}, status_code=202)
    if state == "failed" and part == "quote" and market_state == "loading":
        return JSONResponse({"state": "loading"}, status_code=202)
    if state == "failed":
        return JSONResponse({"error": "暂时无法核验该资料，30 秒后可重试"}, status_code=503)
    if part == "facts":
        payload = dossier.facts(symbol, result["data"])
        payload["pending"] = market_state == "loading" or (
            market_state == "ready" and month_state == "loading"
        )
        return JSONResponse({"data": payload})
    return JSONResponse(result)
