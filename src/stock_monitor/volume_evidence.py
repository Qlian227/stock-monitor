"""只读取当前账户当时已有的资料。不得将结果放进公共行情缓存。"""

import json
import math
import os
from datetime import datetime
from urllib.parse import urlsplit

from . import db, intel
from .datasource import local

_FLOW_SOURCES = {"东财资金流", "东财历史资金流", "东财行情快照 f62"}
_DOC_HOSTS = {"static.cninfo.com.cn", "data.eastmoney.com", "pdf.dfcfw.com"}


def _flow(symbol, day, cutoff):
    with db.get_db() as conn:
        snapshots = conn.execute(
            """SELECT id, created_at, snapshot FROM analyses
               WHERE symbol=? AND source='live' AND strategy_version!='mock'
               AND created_at BETWEEN ? AND ?
               ORDER BY created_at DESC, id DESC LIMIT 10""",
            (symbol, day + " 09:15:00", cutoff),
        )
        for row in snapshots:
            try:
                stock = json.loads(row["snapshot"])["stock"]
                if stock["symbol"] != symbol or stock["evidence_day"] != day:
                    continue
                for flow in stock.get("fund_flow") or ():
                    net = flow.get("main_net")
                    if (
                        flow.get("date") == day
                        and flow.get("source") in _FLOW_SOURCES
                        and type(net) in (float, int)
                        and math.isfinite(net)
                    ):
                        return {
                            "net": net,
                            "source": flow["source"],
                            "at": row["created_at"],
                            "id": row["id"],
                        }
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                continue
    return None


def _link(raw):
    try:
        url = urlsplit(raw)
        return raw if url.scheme == "https" and url.netloc in _DOC_HOSTS else ""
    except (TypeError, ValueError, AttributeError):
        return ""


def for_symbol(symbol, day, cutoff=None):
    cutoff = min(cutoff or day + " 15:00:00", day + " 15:00:00")
    data = intel.evidence(symbol, cutoff)

    def visible(r):
        return (
            r.get("symbol", symbol) == symbol
            and r.get("day", "") <= day
            and (r.get("published") or "") <= cutoff
            and "" < r.get("first_seen", "") <= r.get("visible", "") <= cutoff
        )

    docs = [dict(r, url=_link(r.get("url"))) for r in data["docs"] if visible(r)]
    drivers = [r for r in intel.indicators(symbol, cutoff) if r["day"] <= day]
    return {
        "cutoff": cutoff,
        "docs": docs[:5],
        "checked": data["checked"],
        "counts": data["counts"],
        "drivers": drivers[:3],
        "facts": data["facts"] if visible(data["facts"]) else {},
        "flow": _flow(symbol, day, cutoff) or _public_flow(symbol, day, cutoff),
    }


def _public_flow(symbol, day, cutoff):
    """东财原始行情。采集时刻、批次与行情时刻均需可核验，盘后补采不可回填。"""
    if symbol[:2] not in ("60", "68", "00", "30"):
        return None
    market = 1 if symbol.startswith("6") else 0
    valid = []
    for path in (local.close_path("market"), local.market_dir() / "live-market.json"):
        try:
            with path.open("rb") as src:
                written = datetime.fromtimestamp(os.fstat(src.fileno()).st_mtime, local.CN)
                if not day + " 09:15:00" <= written.replace(tzinfo=None).isoformat(" ") <= cutoff:
                    continue
                raw = json.load(src)
            if raw["date"] != day or raw["source"] != "东财":
                continue
            started = datetime.fromtimestamp(raw["batch_started"], local.CN)
            fetched = datetime.strptime(day[:5] + raw["fetched"], "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=local.CN
            )
            if not (started.date() == fetched.date() == written.date() and started <= fetched <= written):
                continue
            matching = [r for r in raw["rows"] if r.get("f12") == symbol and r.get("f13") == market]
            if len(matching) != 1:
                continue
            row = matching[0]
            net = row.get("f62")
            when = datetime.fromtimestamp(row["f124"], local.CN)
            if (
                row.get("source") == "东财"
                and not row.get("unit_error")
                and type(net) in (float, int)
                and math.isfinite(net)
                and when.date() == fetched.date()
                and 0 <= (fetched - when).total_seconds() <= 105
            ):
                valid.append(
                    {"net": net, "source": "东财行情快照 f62", "at": fetched.strftime("%Y-%m-%d %H:%M:%S")}
                )
        except (OSError, AttributeError, OverflowError, TypeError, ValueError, KeyError):
            continue
    return max(valid, key=lambda r: r["at"], default=None)
