"""个人持仓计划按版本保存。清仓后旧计划自动归档，不带入下一次持仓。"""

import logging
from collections import defaultdict
from datetime import date, datetime

from . import db, monitor
from .intel_facts import number

SCHEMA = """
CREATE TABLE IF NOT EXISTS intel_sector(
 symbol TEXT PRIMARY KEY, day TEXT NOT NULL, source TEXT NOT NULL, industry TEXT NOT NULL,
 asof TEXT NOT NULL, state TEXT NOT NULL, breadth REAL NOT NULL, spread_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS intel_plan(
 id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, thesis TEXT NOT NULL, theme TEXT NOT NULL,
 expected TEXT NOT NULL, due TEXT NOT NULL, invalid_if TEXT NOT NULL, floor REAL,
 basis TEXT NOT NULL, created TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
 result TEXT DEFAULT '', note TEXT DEFAULT '', reviewed TEXT DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS intel_one_plan ON intel_plan(symbol) WHERE active=1;
CREATE TRIGGER IF NOT EXISTS intel_exit AFTER UPDATE ON watchlist
WHEN NEW.quantity IS NULL OR NEW.quantity<=0 OR NEW.cost_price IS NULL OR OLD.entry_date IS NOT NEW.entry_date
BEGIN UPDATE intel_plan SET active=0 WHERE symbol=OLD.symbol AND active=1; END;
CREATE TRIGGER IF NOT EXISTS intel_remove AFTER DELETE ON watchlist
BEGIN UPDATE intel_plan SET active=0 WHERE symbol=OLD.symbol AND active=1; END;
"""


def stamp(now):
    return now.strftime("%Y-%m-%d %H:%M:%S")


def save(symbol, thesis, theme, expected, due, invalid_if, floor, basis):
    if not thesis.strip() or not invalid_if.strip() or basis not in {"close", "live"}:
        raise ValueError("需填写初始逻辑和失效条件")
    if floor is not None and (not number(floor) or not 0 < floor <= 1e6):
        raise ValueError("失效价须为正数")
    if due:
        due = date.fromisoformat(due).isoformat()
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute(
            "SELECT 1 FROM watchlist WHERE symbol=? AND quantity>0 AND cost_price>0", (symbol,)
        ).fetchone():
            raise ValueError("请先登记持仓")
        conn.execute("UPDATE intel_plan SET active=0 WHERE symbol=? AND active=1", (symbol,))
        conn.execute(
            """INSERT INTO intel_plan(symbol,thesis,theme,expected,due,invalid_if,floor,basis,created)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (symbol, thesis, theme, expected, due, invalid_if, floor, basis, stamp(datetime.now(monitor.CN))),
        )


def watchlist():
    with db.get_db() as conn:
        return {
            r["symbol"]: dict(r, held=bool(r["quantity"] and r["cost_price"]))
            for r in conn.execute("SELECT * FROM watchlist")
        }


def plans():
    with db.get_db() as conn:
        return {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM intel_plan WHERE active=1")}


def exposure(watch, plans, daily):
    """只有全部持仓都有同日收盘价时才给市值权重，始终保留成本口径。"""
    held = [r for r in watch.values() if r["held"]]
    quotes = daily.get("quotes") or {}
    complete = all(
        number(quotes.get(r["symbol"], {}).get("price")) and quotes[r["symbol"]]["price"] > 0 for r in held
    )
    total = 0
    groups = defaultdict(lambda: {"symbols": [], "value": 0})
    for r in held:
        symbol = r["symbol"]
        q = quotes.get(symbol, {})
        value = r["quantity"] * (q["price"] if complete else r["cost_price"])
        total += value
        for kind, name in (("行业", q.get("industry") or "未分类"), ("主题", plans.get(symbol, {}).get("theme"))):
            if name:
                group = groups[(kind, name)]
                group["value"] += value
                group["symbols"].append(symbol)
    rows = [dict(kind=k, name=n, weight=g["value"] / total * 100, **g) for (k, n), g in groups.items() if total]
    return sorted(rows, key=lambda r: -r["weight"]), (
        daily.get("day", "") + " 收盘市值" if complete else "录入成本"
    )


def _live_risk(watch, plans, daily, live, now, persist):
    """同源、当日成员才可对比盘中广度。只记持仓关联的最近状态和当日扩散时刻。"""
    day = now.date().isoformat()
    source = live.get("source")
    if (
        not source
        or live.get("day") != day
        or live.get("industry_day") != day
        or live.get("state") not in {"ready", "warming"}
        or now.hour >= 15
        or not monitor.in_window(now, grace=0)
        or not live.get("asof")
    ):
        return []
    market = live.get("market") or {}
    held = {
        s: q
        for s, r in watch.items()
        if r["held"]
        and (q := market.get(s))
        and q.get("source") == source
        and q.get("industry")
        and monitor.is_fresh(q, now)
        and now.timestamp() - q["quote_time"] <= 100
    }
    if not held:
        return []
    from . import radar

    current = radar.live_rotation(live, daily)
    groups = {r["industry"]: r for r in current["sectors"] if r["n"] >= 10 and r["state"] != "旧成分对照"}
    previous = (
        {r["industry"]: r for r in daily.get("sectors", []) if r["n"] >= 10}
        if (daily.get("state") == "ready" and daily.get("day", "") < day)
        else {}
    )
    events = []
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE" if persist else "BEGIN")
        for s, q in held.items():
            industry = q["industry"]
            g = groups.get(industry)
            if not g:
                continue
            when = stamp(datetime.fromtimestamp(q["quote_time"], monitor.CN))
            prev = conn.execute(
                "SELECT * FROM intel_sector WHERE symbol=? AND day=? AND source=? AND industry=?",
                (s, day, source, industry),
            ).fetchone()
            if prev and prev["asof"] > when:
                continue
            spread = when if g["state"] == "扩散" else prev["spread_at"] if prev else ""
            if persist:
                conn.execute(
                    "INSERT OR REPLACE INTO intel_sector VALUES(?,?,?,?,?,?,?,?)",
                    (s, day, source, industry, when, g["state"], g["breadth"], spread),
                )
            if not g["risk"] or g["state"] not in ("头部集中", "普遍走弱"):
                continue
            reason = [f"{industry} · {g['state']}，{g['n']} 只可比，上涨占比 {g['breadth']:.1f}%"]
            if spread:
                reason.append(f"本日 {spread[11:]} 曾扩散")
            if old := previous.get(industry):
                reason.append(f"{daily['day']} 收盘为{old['state']}，上涨占比 {old['breadth']:.1f}%")
            plan = plans.get(s, {})
            if plan and not plan.get("result"):
                reason.append(
                    f"复核原逻辑「{plan['thesis']}」和条件「{plan['invalid_if']}」，行业转弱不判定个股失效"
                )
            events.append(
                dict(
                    event_id=f"plan:{s}:intraday-sector:{day}",
                    kind="plan_intraday_sector",
                    symbol=s,
                    industry=industry,
                    name=watch[s]["name"],
                    day=day,
                    risk=True,
                    stage="watch",
                    asof=when,
                    price=q["price"],
                    label="行业扩散后转弱" if spread else "持仓行业盘中风险",
                    reason="。".join(reason),
                    source=source,
                    plan=plan,
                    sector=g,
                )
            )
    return events


def check(watch, plans, daily, live, now, *, persist=True):
    today = now.date().isoformat()
    closed = daily.get("day") == today and daily.get("state") == "ready" and now.hour >= 15
    sectors = {x["industry"]: x for x in daily.get("sectors", []) if x.get("risk")} if closed else {}
    try:
        events = _live_risk(watch, plans, daily, live, now, persist)
    except Exception as exc:
        logging.getLogger(__name__).warning("持仓盘中行业暂缺 %s", type(exc).__name__)
        events = []
    for symbol, holding in watch.items():
        if not holding["held"]:
            continue
        plan = plans.get(symbol, {})
        q = (daily.get("quotes") or {}).get(symbol, {}) if closed else {}
        industry = q.get("industry", "")

        def add(key, label, reason, stage, when, price=None):
            events.append(
                dict(
                    event_id=f"plan:{symbol}:{key}",
                    kind="plan_" + key.split(":")[0],
                    symbol=symbol,
                    industry=industry,
                    name=holding["name"],
                    day=today,
                    risk=True,
                    stage=stage,
                    asof=when,
                    price=price,
                    label=label,
                    reason=reason,
                    source="持仓跟踪",
                    plan=plan,
                )
            )

        if sector := sectors.get(industry):
            add(
                "sector:" + today,
                "持仓行业转弱",
                f"{industry} · {sector['state']}，复查同业广度与集中度",
                "watch",
                daily["asof"],
            )
        if not plan or plan["result"]:
            continue
        version = str(plan["id"])
        if plan["due"] and plan["due"] <= today:
            add(
                "due:" + version,
                "预期事项到期",
                f"{plan['due']} · {plan['expected'] or plan['thesis']}，请登记兑现情况",
                "watch",
                stamp(now),
            )
        floor = plan["floor"]
        if not floor:
            continue
        if plan["basis"] == "close" and closed:
            price = q.get("price")
            if number(price) and 0 < price <= floor and daily["asof"] > plan["created"]:
                add(
                    "close:" + version,
                    "收盘失效条件触发",
                    f"收盘 {price:g} ≤ {floor:g} 元 · {plan['invalid_if']}",
                    "invalid",
                    daily["asof"],
                    price,
                )
        intraday = (live.get("market") or {}).get(symbol)
        if not intraday or live.get("state") not in {"ready", "warming"} or not monitor.is_fresh(intraday, now):
            continue
        when = stamp(datetime.fromtimestamp(intraday["quote_time"], monitor.CN))
        if when <= plan["created"] or intraday["price"] > floor:
            continue
        confirm = plan["basis"] == "live"
        add(
            "live:" + version + ("" if confirm else ":" + today),
            "盘中失效条件触发" if confirm else "盘中预警，等待收盘",
            f"报价 {intraday['price']:g} ≤ {floor:g} 元 · {plan['invalid_if']}",
            "invalid" if confirm else "watch",
            when,
            intraday["price"],
        )
    return events
