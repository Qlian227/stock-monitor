"""本地证券查找。目录只补充名称和首字母，行情一律来自带交易日的快照。"""

import json
import re
import threading
from functools import lru_cache
from itertools import chain

from . import cache
from .datasource import listings

_lock = threading.Lock()
_empty = {}
_last_snapshot = None
_market = {}


def market_index(snapshot=None) -> dict[str, dict]:
    global _last_snapshot, _market
    if snapshot is None:
        snapshot = cache.peek("listings:market")
    if not snapshot:
        return _empty
    with _lock:
        if snapshot is not _last_snapshot:
            _market = {r["f12"]: r for r in snapshot["rows"]}
            _last_snapshot = snapshot
        return _market


@lru_cache(maxsize=1)
def _load(path, mtime):
    data = json.loads(path.read_bytes())["stocks"]
    return {
        s: (str(v[0]), str(v[1]).casefold())
        for s, v in data.items()
        if isinstance(v, list) and len(v) == 2 and re.fullmatch("[0-9]{6}", s)
    }


def directory():
    path = listings.directory_path()
    try:
        return _load(path, path.stat().st_mtime_ns)
    except (OSError, KeyError, ValueError, AttributeError, TypeError):
        return _empty


def name(symbol):
    return market_index().get(symbol, {}).get("f14") or directory().get(symbol, ("", ""))[0]


def _entry(code, title, initials, sector):
    key = title.casefold()
    # 用不可见分隔符避免在代码、名称、缩写的边界产生跨字段命中。
    searchable = "\0".join((code, key, initials, sector.casefold()))
    return searchable, code, title, initials, key, sector


_search_data = None


def _search_index(idx, names):
    """每次更新行情或目录时重建一次，逐键输入只扫描已归一化的本地字符串。"""
    global _search_data
    with _lock:
        if _search_data is None or _search_data[0] is not idx or _search_data[1] is not names:
            items = []
            for code in idx or names:
                title, initials = names.get(code, ("", ""))
                row = idx.get(code, {})
                items.append(_entry(code, row.get("f14") or title, initials, row.get("f100") or ""))
            _search_data = idx, names, items
        return _search_data[2]


def search(query: str, watching: dict[str, str], limit=9) -> list[dict]:
    """精确代码、名称、首字母优先，其次为前缀、子串及行业。同级优先自选。"""
    q = query.strip().casefold()
    if not q or "\0" in q:
        return []
    if re.fullmatch(r"(sh|sz|bj)[0-9]+", q):
        q = q[2:]
    idx, names = market_index(), directory()
    if re.fullmatch("[0-9]{6}", q):
        if q not in idx and q not in names and q not in watching:
            return []
        row = idx.get(q, {})
        return [
            dict(
                symbol=q,
                name=row.get("f14") or watching.get(q) or names.get(q, ("",))[0],
                industry=row.get("f100") or "",
                watching=q in watching,
            )
        ]
    matches = []
    # ETF 等自选可能不在沪深个股报价中，不随市场索引一起缓存。
    extras = (_entry(s, name or "", "", "") for s, name in watching.items() if s not in (idx or names))
    for searchable, code, title, initials, key, sector in chain(_search_index(idx, names), extras):
        if q not in searchable:
            continue
        if q in (code, key, initials):
            rank = 0
        elif code.startswith(q) or key.startswith(q) or initials.startswith(q):
            rank = 1
        elif q in code or q in key or q in initials:
            rank = 2
        else:
            rank = 3
        matches.append((rank, code not in watching, code, title, sector))
    matches.sort()
    return [
        dict(symbol=s, name=name, industry=industry, watching=not other)
        for _, other, s, name, industry in matches[:limit]
    ]
