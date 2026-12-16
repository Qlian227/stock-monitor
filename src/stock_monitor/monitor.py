"""自选股站内提醒。用交易所行情时间判定新鲜度，触发状态与记录在同一事务落库。"""

import math
from datetime import datetime
from zoneinfo import ZoneInfo

from . import db as storage

CN = ZoneInfo("Asia/Shanghai")
MAX_AGE = 300
COOLDOWN = 300
TITLES = {
    "above": "股价达到上限",
    "below": "股价达到下限",
    "rise": "当日涨幅达标",
    "fall": "当日跌幅达标",
    "drawdown": "日内高点回撤",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS monitor_rules (
    symbol      TEXT NOT NULL,
    kind        TEXT NOT NULL,
    threshold   REAL NOT NULL CHECK (threshold > 0),
    enabled     INTEGER NOT NULL,
    latched     INTEGER NOT NULL DEFAULT 0,
    last_quote  INTEGER NOT NULL DEFAULT 0,
    last_fired  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(symbol, kind)
);
CREATE TABLE IF NOT EXISTS monitor_events (
    id          INTEGER PRIMARY KEY,
    symbol      TEXT NOT NULL,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    price       REAL NOT NULL,
    source      TEXT NOT NULL,
    quote_time  INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    read        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_monitor_unread ON monitor_events(id) WHERE read=0;
"""


def remove(db, symbol: str) -> None:
    """移除自选时停用全部规则，触发历史独立保留。"""
    db.execute("DELETE FROM monitor_rules WHERE symbol=?", (symbol,))


def has_rules() -> bool:
    with storage.get_db() as db:
        return db.execute("SELECT 1 FROM monitor_rules WHERE enabled=1 LIMIT 1").fetchone() is not None


def save(symbol: str, values: dict[str, float], enabled: bool) -> bool:
    """整组替换。未变的门槛保留判定状态，暂停再开启也不会绕过冷却时间。"""
    with storage.get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM watchlist WHERE symbol=?", (symbol,)).fetchone():
            return False
        db.executemany(
            "DELETE FROM monitor_rules WHERE symbol=? AND kind=?",
            [(symbol, k) for k in TITLES.keys() - values.keys()],
        )
        db.executemany(
            """
            INSERT INTO monitor_rules (symbol, kind, threshold, enabled) VALUES (?, ?, ?, ?)
            ON CONFLICT(symbol, kind) DO UPDATE SET
              threshold=excluded.threshold, enabled=excluded.enabled,
              latched=CASE WHEN threshold=excluded.threshold THEN latched ELSE 0 END,
              last_fired=CASE WHEN threshold=excluded.threshold THEN last_fired ELSE 0 END,
              last_quote=CASE WHEN threshold=excluded.threshold THEN last_quote ELSE 0 END
            WHERE threshold!=excluded.threshold OR enabled!=excluded.enabled
        """,
            [(symbol, k, v, enabled) for k, v in values.items()],
        )
        return True


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def in_window(now: datetime | None = None, *, grace=MAX_AGE) -> bool:
    """工作日监控窗口，允许已收盘的报价延时到达。源时间校验时传 grace=0。"""
    when = now or datetime.now(CN)
    if when.tzinfo:
        when = when.astimezone(CN)
    secs = (when.hour * 60 + when.minute) * 60 + when.second
    return when.weekday() < 5 and (
        9 * 3600 + 1800 <= secs <= 11 * 3600 + 1800 + grace or 13 * 3600 <= secs <= 15 * 3600 + grace
    )


def is_fresh(quote: dict, now: datetime) -> bool:
    timestamp, price = quote.get("quote_time"), quote.get("price")
    if not _number(price) or price <= 0 or quote.get("halted") or quote.get("stale"):
        return False
    if not _number(timestamp) or not 0 <= now.timestamp() - timestamp <= MAX_AGE:
        return False
    when = datetime.fromtimestamp(timestamp, CN)
    return when.date() == now.date() and in_window(when, grace=0)


def _match(quote, kind, threshold):
    """返回是否命中与证据。缺少该条件的输入时不改变原状态。"""
    price = quote["price"]
    if kind in ("above", "below"):
        above = kind == "above"
        return (
            price >= threshold if above else price <= threshold,
            f"现价 {price:g} 元 {'≥' if above else '≤'} {threshold:g} 元",
        )
    if kind == "drawdown":
        high = quote.get("high")
        if not _number(high) or high < price:
            return None
        change = (1 - price / high) * 100
        reason = f"日内高点 {high:g} 元，现价 {price:g} 元，回撤"
    else:
        pct = quote.get("pct_change")
        if not _number(pct):
            return None
        change = pct if kind == "rise" else -pct
        reason = "当日涨幅" if kind == "rise" else "当日跌幅"
    return change + 1e-9 >= threshold, f"{reason} {change:.2f}% ≥ {threshold:g}%"


def evaluate(quotes: dict, source: str, *, now: datetime | None = None) -> int:
    """报价到达时批量检查。相同或乱序快照不重放，跨日复位，同一规则至少间隔 5 分钟。"""
    now = now or datetime.now(CN)
    now = now.astimezone(CN) if now.tzinfo else now.replace(tzinfo=CN)
    if not in_window(now):
        return 0
    fresh = {s: q for s, q in quotes.items() if q and is_fresh(q, now)}
    if not fresh:
        return 0
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    updated, events = [], []
    with storage.get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        for rule in db.execute("""SELECT r.*, w.name FROM monitor_rules r
                                  JOIN watchlist w ON w.symbol=r.symbol WHERE r.enabled=1"""):
            symbol, kind = rule["symbol"], rule["kind"]
            q = fresh.get(symbol)
            if not q or int(q["quote_time"]) <= rule["last_quote"]:
                continue
            match = _match(q, kind, rule["threshold"])
            if match is None:
                continue
            hit, text = match
            stamp, last = int(q["quote_time"]), rule["last_fired"]
            already_hit = rule["latched"] and rule["last_quote"] >= midnight
            if hit and not already_hit and stamp - last >= COOLDOWN:
                last = stamp
                events.append(
                    (
                        symbol,
                        rule["name"],
                        kind,
                        text,
                        q["price"],
                        q.get("source") or source,
                        stamp,
                        now.strftime("%Y-%m-%d %H:%M:%S"),
                    )
                )
            updated.append((hit, stamp, last, symbol, kind))
        db.executemany(
            """UPDATE monitor_rules SET latched=?, last_quote=?, last_fired=?
                          WHERE symbol=? AND kind=?""",
            updated,
        )
        db.executemany(
            """INSERT INTO monitor_events
                          (symbol, name, kind, text, price, source, quote_time, created_at)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            events,
        )
    return len(events)


def _events(db, limit, before=None):
    where = "WHERE id<?" if before else ""
    args = (before, limit) if before else (limit,)
    rows = db.execute(f"SELECT * FROM monitor_events {where} ORDER BY id DESC LIMIT ?", args)
    return [dict(row, title=TITLES[row["kind"]], read=bool(row["read"])) for row in rows]


def history(before: int, limit: int) -> list[dict]:
    with storage.get_db() as db:
        return _events(db, limit, before)


def summary(limit: int = 5, *, with_rules: bool = False) -> dict:
    with storage.get_db() as db:
        db.execute("BEGIN")
        result = {
            "active": db.execute("SELECT COUNT(*) FROM monitor_rules WHERE enabled=1").fetchone()[0],
            "unread": db.execute("SELECT COUNT(*) FROM monitor_events WHERE read=0").fetchone()[0],
            "events": _events(db, limit),
        }
        if with_rules:
            rules = {}
            for row in db.execute("SELECT * FROM monitor_rules ORDER BY symbol, kind"):
                rule = rules.setdefault(row["symbol"], {"enabled": bool(row["enabled"]), "values": {}})
                rule["values"][row["kind"]] = row["threshold"]
            result["rules"] = rules
        return result


def mark_read(event_id: int, through: bool) -> None:
    """批量已读只覆盖请求发起前已展示的记录，不误读并发触发的新事件。"""
    with storage.get_db() as db:
        op = "<=" if through else "="
        db.execute(f"UPDATE monitor_events SET read=1 WHERE read=0 AND id{op}?", (event_id,))
