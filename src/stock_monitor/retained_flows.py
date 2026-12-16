"""仅对新分析复用本账户同日收盘后的整组东财日资金，不读其他账户、不联网。"""

import re
import sqlite3
from datetime import datetime

from . import db
from .datasource import history, local, market, stock

_NETS = ("main_net", "big_net", "huge_net", "mid_net", "small_net")
_DAILY = ("东财历史资金流", "东财资金流")
_QUOTE = "东财行情快照 f62"
_UNAVAILABLE = {"无报价日资金流或同日主力净额冲突", "资金仅有单日或日期不连续，不推断连续流入或流出"}


def note(stock_data):
    provenance = stock_data.get("flow_reuse") or {}
    if not isinstance(provenance, dict) or provenance.get("source") not in _DAILY:
        return ""
    idx, stamp, day = (provenance.get(k) for k in ("analysis_id", "created_at", "day"))
    if (
        type(idx) is not int
        or idx < 1
        or not isinstance(stamp, str)
        or not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", stamp)
        or stamp[:10] != day
    ):
        return ""
    return (
        f"本次日资金不完整，复用 {stamp} 分析 #{idx} 保存的{provenance['source']}。"
        f"截至 {day} 收盘的五个交易日，非实时数据，未拼接其他时点的金额。"
    )


def _closed(data, symbol, day, observed):
    spot = data.get("spot") or {}
    return (
        data.get("symbol") == symbol
        and data.get("evidence_day") == day
        and not data.get("halted")
        and not data.get("flow_conflict")
        and not data.get("flow_reuse")
        and spot.get("source") in ("东财", "腾讯")
        and spot.get("price_basis", "收盘报价") == "收盘报价"
        and stock.spot_basis(symbol, spot, observed, day) == "收盘报价"
    )


def _rows(data, symbol, dates):
    """仅提取可追溯的金额，额外字段不会带入新分析。"""
    raw = data.get("fund_flow")
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > 5:
        raise ValueError
    rows = {}
    for row in raw:
        day, source = row["date"], row["source"]
        if (
            day in rows
            or day not in dates
            or source not in (*_DAILY, _QUOTE)
            or (source == _QUOTE and day != dates[-1])
            or any(row.get(k) not in (None, "", symbol) for k in ("code", "symbol"))
        ):
            raise ValueError
        amounts = {}
        for key in _NETS:
            value = row.get(key)
            if value is None and key != "main_net":
                continue
            if type(value) not in (int, float) or not abs(value) <= 1e15:
                raise ValueError
            amounts[key] = value
        rows[day] = {"date": day, "source": source, **amounts}
    if list(rows) != sorted(rows):
        raise ValueError
    return rows


def _full(rows, dates):
    return (
        list(rows) == dates
        and len({r["source"] for r in rows.values()}) == 1
        and all(r["source"] in _DAILY and all(k in r for k in _NETS) for r in rows.values())
    )


def _consistent(rows, summary, day, *, complete):
    if not rows:
        return not summary
    _, actual = market._flows(list(rows.values()), {}, day)
    if not actual or not isinstance(summary, dict):
        return False
    # 旧版没有保存 calendar，仍须逐日与当次独立的本地交易日历一致。
    for key, value in actual.items():
        if key not in summary:
            if complete and key != "calendar":
                return False
            continue
        if summary[key] != value or isinstance(value, bool) != isinstance(summary[key], bool):
            return False
    return True


def _candidate(data, dates, now):
    day, symbol = dates[-1], data["symbol"]
    current = _rows(data, symbol, dates)
    if _full(current, dates) or not _consistent(current, data.get("flow_summary"), day, complete=False):
        return None
    # 全部重叠字段只用于交叉核对，最终始终整组采用同一份原始日资金。
    observed = {}

    def compare(rows):
        for date, row in rows.items():
            for key in _NETS:
                if key in row and observed.setdefault((date, key), row[key]) != row[key]:
                    raise ValueError

    compare(current)
    candidate = None
    with db.get_db() as conn:
        records = conn.execute(
            """SELECT id,created_at,snapshot FROM analyses WHERE symbol=?
             AND source='live' AND strategy_version!='mock' AND created_at>=? AND created_at<?
             ORDER BY created_at DESC,id DESC""",
            (symbol, day + " 16:00:00", now.strftime("%Y-%m-%d %H:%M:%S")),
        )
        for record in records:
            snapshot = db.loads(record["snapshot"]) or {}
            source = snapshot.get("stock") or {}
            if "as_of" in snapshot or not source or source.get("flow_reuse"):
                continue
            if source.get("flow_conflict"):
                return None
            if not source.get("fund_flow"):
                continue
            if not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", record["created_at"]):
                return None
            prior = datetime.fromisoformat(record["created_at"]).replace(tzinfo=local.CN)
            audit = snapshot.get("audit") or {}
            if (
                prior >= now
                or prior.date() != now.date()
                or audit.get("asof") != day
                or audit.get("quality") not in ("partial", "verified")
                or not _closed(source, symbol, day, prior)
                or (
                    audit.get("quote_time")
                    and audit["quote_time"]
                    != datetime.fromtimestamp(source["spot"]["quote_time"], local.CN).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                )
                or source["spot"]["price"] != data["spot"]["price"]
                or source["spot"]["quote_time"] > data["spot"]["quote_time"]
            ):
                return None
            rows = _rows(source, symbol, dates)
            full = _full(rows, dates)
            if not _consistent(rows, source.get("flow_summary"), day, complete=full):
                return None
            compare(rows)
            if full and candidate is None:
                candidate = (
                    list(rows.values()),
                    {
                        "analysis_id": record["id"],
                        "created_at": record["created_at"],
                        "day": day,
                        "source": rows[day]["source"],
                    },
                )
    return candidate


def _lookup(snapshot, stamp):
    if "as_of" in snapshot:
        return None
    data = snapshot["stock"]
    now = datetime.fromisoformat(stamp).replace(tzinfo=local.CN)
    day = now.date().isoformat()
    symbol = data["symbol"]
    if now.hour < 16 or not re.fullmatch("[0-9]{6}", symbol) or not _closed(data, symbol, day, now):
        return None
    dates = [d for d in history.closed_days() if d <= day][-5:]
    if len(dates) != 5 or dates[-1] != day or dates != sorted(set(dates)):
        return None
    candidate = _candidate(data, dates, now)
    if not candidate:
        return None
    rows, provenance = candidate
    flows, summary = market._flows(rows, {}, day)
    if not summary or summary.get("calendar") != dates or not summary["continuous"] or summary["days"] != 5:
        return None
    return flows, summary, provenance


_LOOKUP_ERRORS = (ValueError, TypeError, AttributeError, KeyError, OverflowError, OSError, sqlite3.Error)


def reference(analysis):
    """历史详情只给出同账户更早记录的入口，完全不改写当时的可见资料。"""
    try:
        if not analysis or analysis.get("decision") != "pending" or analysis.get("source") != "live":
            return None
        snapshot = analysis["snapshot"]
        data = snapshot["stock"]
        if data.get("symbol") != analysis["symbol"] or analysis["created_at"] > db.now():
            return None
        prior = _lookup(snapshot, analysis["created_at"])
        return prior[2] if prior else None
    except _LOOKUP_ERRORS:
        return None


def restore(snapshot):
    """失败时不改变现有快照。只能在实时分析开始时调用，不能用于历史重算。"""
    try:
        candidate = _lookup(snapshot, db.now())
        if not candidate:
            return False
        flows, summary, provenance = candidate
        data = snapshot["stock"]
        issues = [s for s in data.get("data_issues") or [] if s not in _UNAVAILABLE]
        data.update(fund_flow=flows, flow_summary=summary, flow_reuse=provenance, data_issues=issues)
        return True
    except _LOOKUP_ERRORS:
        return False
