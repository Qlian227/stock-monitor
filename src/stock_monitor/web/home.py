"""首页只读本地快照。指数、板块、个股各自就绪即显示，不串行等外部行情。"""

import math
from datetime import datetime

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import alerts, analyzer, cache, instruments, monitor, quotes, research, trading_days
from ..config import get_settings
from ..datasource import listings, local
from ..db import get_db, today
from . import live
from .opportunity_routes import ensure_month
from .routes import DECISION_BADGE, _overview, _today_brief, _watchlist_names, templates

router = APIRouter()


@router.get("/symbols")
def symbols(q: str = Query("", max_length=36)):
    if not q.strip():
        return {"rows": []}
    rows = instruments.search(q, _watchlist_names())
    if not rows and not instruments.directory() and not cache.peek("listings:market"):
        _, state = live.read("directory:cninfo", listings.stock_directory)
        if state == "loading":
            return JSONResponse({"rows": []}, status_code=202)
    return {"rows": rows}


def _distribution(market):
    if not market or not market.get("rows"):
        return None
    cached = cache.peek("home:distribution")
    if cached and cached[0] is market:
        return cached[1]
    rows = [r for r in market["rows"] if type(r.get("f3")) in (int, float) and math.isfinite(r["f3"])]
    moves = [r["f3"] for r in rows]
    amounts = [r["f6"] for r in rows if type(r.get("f6")) in (int, float) and 0 <= r["f6"] < math.inf]
    if not moves:
        return None
    n = len(moves)
    up = sum(m > 0 for m in moves)
    down = sum(m < 0 for m in moves)
    data = {
        "day": market["date"],
        "source": market.get("source", "东财"),
        "fetched": market.get("fetched"),
        "up": up,
        "down": down,
        "flat": n - up - down,
        "n": n,
        "rise5": sum(m >= 5 for m in moves),
        "drop5": sum(m <= -5 for m in moves),
        "n_amount": len(amounts),
        "turnover": sum(amounts) / 1e8 if amounts else None,
    }
    cache.store("home:distribution", 120, (market, data))
    return data


def _focus(market):
    with get_db() as db:
        rows = [
            dict(r)
            for r in db.execute(
                "SELECT symbol,name,cost_price,quantity FROM watchlist ORDER BY added_at DESC"
            )
        ]
    symbols = sorted(r["symbol"] for r in rows)
    key = quotes.key(symbols)
    snapshot = cache.peek_stale(key) or {}
    pending = False
    idx = instruments.market_index(market)
    if symbols and (monitor.in_window() or any(s not in idx for s in symbols)):
        value, state = live.read(key, lambda: quotes.snapshot(symbols))
        snapshot = value or snapshot
        pending = state == "loading" or bool(snapshot.get("pending"))
    expired = cache.peek(key) is None and not snapshot.get("pending")
    for r in rows:
        item = idx.get(r["symbol"], {})
        q = quotes.for_display(snapshot.get("quotes", {}).get(r["symbol"], {})) or {}
        price = quotes.market_price(item, market.get("date") if market else None) or {}
        if q and (q.get("quote_time") or 0) >= (price.get("quote_time") or 0):
            price = q
            price["stale"] |= expired
        r.update(
            name=item.get("f14") or q.get("name") or r["name"],
            price=price.get("price"),
            change=price.get("pct_change"),
            ts=price.get("quote_time"),
            old=price.get("stale", False),
        )
        r["time"] = datetime.fromtimestamp(r["ts"], local.CN).strftime("%m-%d %H:%M") if r["ts"] else None
        r["profit"] = (
            (r["price"] / r["cost_price"] - 1) * 100
            if r["cost_price"] and r["price"] and r["quantity"]
            else None
        )
    rows.sort(key=lambda r: (not r["quantity"], -abs(r["change"] or 0)))
    return {
        "pending": pending,
        "priced": sum(bool(r["price"]) for r in rows),
        "symbols": symbols,
        "count": len(rows),
        "holding": sum(bool(r["quantity"]) for r in rows),
        "rows": rows[:5],
    }


def _home_data():
    day = today()
    key = f"calendar:{day}"
    if datetime.fromisoformat(day).weekday() >= 5:
        trade, cal_state = False, "ready"
    else:
        trade, cal_state = live.read(
            key, lambda: cache.cached(key, 60, lambda: trading_days.is_trade_date(day))
        )
    overview, overview_state = _overview()
    market, market_state = live.read("listings:market", listings.market_snapshot)
    boards, board_state = live.read("listings:boards", listings.board_quotes)
    _, signal_state = ensure_month()
    if signal_state == "loading" and market_state == "failed" and not listings.has_saved_market():
        signal_state = "failed"
    settings = get_settings()
    focus = _focus(market)
    # 回退只在渲染层，严禁送回交易日历、监控或模型。
    old_market = old_boards = old_indices = None
    if not market:
        market, old_market = local.display_only("market")
    if not boards:
        boards, old_boards = local.display_only("boards")
    if not overview.get("china"):
        from ..datasource.market import CHINA_INDICES
        saved, old_indices = local.display_only("indices")
        if saved:
            overview = dict(overview, china=[r for r in saved if r["name"] in CHINA_INDICES])
    if not old_indices:
        for item in overview.get("china", []):
            if item.get("quote_time"):
                overview = dict(overview, asof=datetime.fromtimestamp(item["quote_time"], local.CN).strftime("%m-%d %H:%M"))
                break
    if trade is None and market and not old_market and market.get("date") == day:
        trade, cal_state = True, "ready"
    return {
        "brief": _today_brief(calendar_state=cal_state, trade_date=trade),
        "badge": DECISION_BADGE,
        "overview": overview,
        "overview_state": overview_state,
        "breadth": _distribution(market),
        "market_state": market_state,
        "focus": focus,
        "alerts": monitor.summary(limit=3),
        "anomalies": alerts.today_alerts(),
        "radar": research.radar(snapshot=boards),
        "old_market": old_market, "old_boards": old_boards, "old_indices": old_indices,
        "board_state": board_state,
        "signals": research.signals(limit=0, watching=focus["symbols"]),
        "signal_state": signal_state,
        "labels": research.LABELS,
        "scheduler": settings.scheduler_enabled or settings.shared_mode,
        "llm_ok": bool(analyzer.llm_config()["api_key"]),
    }


@router.get("/", response_class=HTMLResponse)
def home(request: Request, err: str | None = None, msg: str | None = None):
    return templates.TemplateResponse(request, "dashboard.html", {**_home_data(), "err": err, "msg": msg})


@router.get("/home/sections", response_class=HTMLResponse)
def sections(request: Request):
    return templates.TemplateResponse(request, "_home.html", _home_data())
