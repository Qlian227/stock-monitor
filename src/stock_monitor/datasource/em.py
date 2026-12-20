"""东财行情快照数据源（push2delay 网关）。

东财数值字段按整数放大传输：价格/涨跌幅一律除以 10^f59（A股/指数/美股均为 2 位）。
"""
import atexit
import logging
import math
from datetime import date, datetime
import time

import httpx

log = logging.getLogger(__name__)

_client = httpx.Client(limits=httpx.Limits(max_connections=24, max_keepalive_connections=12))
atexit.register(_client.close)

BASE = "https://push2delay.eastmoney.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Referer": "https://quote.eastmoney.com/",
}

# 大盘/海外指数 secid
INDEX_SECIDS = {
    "上证指数": "1.000001",
    "深证成指": "0.399001",
    "创业板指": "0.399006",
    "沪深300": "1.000300",
    "恒生指数": "100.HSI",
    "道琼斯": "100.DJIA",
    "纳斯达克": "100.NDX",  # 东财代码，与腾讯 usIXIC / 新浪 .IXIC 对应
    "标普500": "100.SPX",
}


def _get(path: str, params: dict, tries: int = 2, timeout: float = 8) -> dict:
    for i in range(tries):
        try:
            r = _client.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(0.5 * (i + 1))
    raise RuntimeError("unreachable")


def _scale(value, precision) -> float | None:
    """东财整数行情还原：value / 10^precision。缺失返回 None。"""
    if value in (None, "-", ""):
        return None
    p = precision if precision in (1, 2, 3, 4) else 2
    return value / (10**p)


def secid_of(symbol: str) -> str:
    """'600519' -> '1.600519'；'000858' -> '0.000858'；'562590'(沪ETF) -> '1.562590'。

    沪市前缀：5(基金)/6(股票)/9；其余（深市 0/1/2/3、北交所 4/8）归 0。
    """
    s = symbol.strip().lower()
    code = s[2:] if s[:2] in ("sh", "sz", "bj") and len(s) == 8 else s
    market = "1" if code[0] in "569" and not code.startswith("920") else "0"
    return f"{market}.{code}"


def index_update_date() -> str | None:
    from . import alternate, local
    try:
        result = _east_index_day()
        if result == datetime.now(local.CN).date().isoformat():
            return result
    except Exception:
        pass
    return local.day(alternate.indices()[0]["quote_time"])


def _east_index_day() -> str | None:
    """上证指数行情最近更新日期。集合竞价 09:15 起即为当日，供交易日历在当日K线
    生成前确认"今天是否交易日"；拿不到返回 None。个股 f124 在 stock/get 上恒 0，
    指数要用 ulist.np 取（实测）。"""
    from datetime import datetime

    data = _get("/api/qt/ulist.np/get", {"secids": "1.000001", "fields": "f124"}).get("data") or {}
    diff = data.get("diff") or []
    if isinstance(diff, dict):
        diff = list(diff.values())
    ts = diff[0].get("f124") if diff else None
    if not ts:
        return None
    return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d")


def stock_spot(symbol: str) -> dict:
    """个股实时（延时）快照：名称、最新价、涨跌幅、开盘、最高最低、量额、总股本。"""
    data = _get(
        "/api/qt/stock/get",
        {"secid": secid_of(symbol), "fields": "f43,f44,f45,f46,f47,f48,f51,f52,f57,f58,f59,f60,f84,f124,f169,f170"},
    ).get("data") or {}
    p = data.get("f59")
    out = {
        "code": data.get("f57"),
        "name": data.get("f58"),
        "price": _scale(data.get("f43"), p),
        "quote_time": data.get("f124") if isinstance(data.get("f124"), int) else None,
        "pct_change": _scale(data.get("f170"), 2),
        "change": _scale(data.get("f169"), p),
        "open": _scale(data.get("f46"), p),
        "high": _scale(data.get("f44"), p),
        "low": _scale(data.get("f45"), p),
        "prev_close": _scale(data.get("f60"), p),
        "limit_up": _scale(data.get("f51"), p),
        "limit_down": _scale(data.get("f52"), p),
        "volume": data.get("f47"),   # 手
        "amount": data.get("f48"),   # 元
        "total_shares": data.get("f84"),  # 总股本（股），估值推算用
    }
    if out["price"] is None:
        raise ValueError(f"快照无价格（停牌或代码无效）: {symbol}")
    return out


def batch_spot(symbols: list[str], *, quick: bool = False) -> dict[str, dict]:
    """批量个股实时（延时）快照，一次请求。返回 {code: {price, pct_change, name}}。

    f1 是 f2（价格）的小数位精度；批量接口的 f59 不是精度（实测返回 0.0/垃圾值，
    若按它还原，3 位小数的沪市 ETF 会被放大 10 倍——562590 曾显示 9.22，实为 0.922。
    """
    if not symbols:
        return {}
    secids = ",".join(secid_of(s) for s in symbols)
    data = _get(
        "/api/qt/ulist.np/get",
        {"secids": secids, "fields": "f1,f2,f3,f5,f6,f12,f13,f14,f15,f16,f18,f100,f124"},
        **({"tries": 1, "timeout": 4} if quick else {}),
    ).get("data") or {}
    diff = data.get("diff") or []
    if isinstance(diff, dict):  # 东财在部分场景返回 {secid: row} 对象
        diff = list(diff.values())
    out = {}
    for row in diff:
        out[row.get("f12")] = {
            "price": _scale(row.get("f2"), row.get("f1")),
            "high": _scale(row.get("f15"), row.get("f1")),
            "low": _scale(row.get("f16"), row.get("f1")),
            "prev_close": _scale(row.get("f18"), row.get("f1")),
            "volume": row.get("f5"),
            "amount": row.get("f6"),
            "quote_time": row.get("f124") if isinstance(row.get("f124"), int) else None,
            "halted": row.get("f5") in (0, "-"),
            "pct_change": _scale(row.get("f3"), 2),
            "industry": row.get("f100") if row.get("f100") != "-" else None,
            "name": row.get("f14"),
        }
    return out


def index_snapshot(names: list[str]) -> list[dict]:
    from . import alternate

    try:
        rows = _index_primary(names)
    except Exception as exc:
        log.warning("东财指数不可用 %s", type(exc).__name__)
        rows = []
    found = {r["name"]: r for r in rows}
    try:
        for r in alternate.overseas([n for n in names if n not in found]):
            found[r["name"]] = r
    except Exception as exc:
        log.warning("腾讯海外指数不可用 %s", type(exc).__name__)
    return [found[n] for n in names if n in found]


def _index_primary(names: list[str]) -> list[dict]:
    """批量指数快照，保持传入顺序。"""
    secids = {INDEX_SECIDS[n]: n for n in names}
    data = _get("/api/qt/ulist.np/get", {
        "secids": ",".join(secids), "fields": "f2,f3,f4,f12,f13,f14,f109,f124", "fltt": 2, "invt": 2,
    }).get("data") or {}
    rows = data.get("diff") or []
    if isinstance(rows, dict):
        rows = rows.values()
    found = {f"{r['f13']}.{r['f12']}": r for r in rows}
    out = []
    for secid, name in secids.items():
        row = found.get(secid) or {}
        if not all(isinstance(row.get(k), (float, int)) for k in ("f2", "f3", "f4")):
            continue
        info = {"name": name, "code": row["f12"], "price": row["f2"],
                "quote_time": row.get("f124"), "source":"东财指数",
                "pct_change": row["f3"], "change": row["f4"]}
        # 美股 f109 实测与近 5 日收盘涨幅不符，只复用沪深和香港指数的值。
        if (row["f13"] != 100 or row["f12"] == "HSI") and isinstance(row.get("f109"), (float, int)):
            info["pct_change_5d"] = row["f109"]
        out.append(info)
    return out


def all_boards() -> dict[str, dict]:
    """按名称查询。行业优先，避免把同名概念板块当作股票所属行业。"""
    from . import listings

    return {r["f14"]: {"code": r["f12"], "name": r["f14"], "pct_change": r["f3"],
                       "date": listings.quote_day(r), "source": r.get("source", "东财板块行情"),
                       "industry_day": r.get("industry_day", listings.quote_day(r)), "main_net": r.get("f62"),
                       "up_count": r.get("f104"), "down_count": r.get("f105"), "level": r["level"]}
            for r in sorted(listings.board_quotes(), key=lambda r: (r["level"] != "concept", r["level"] == "2"))}


def stock_profile(symbol: str) -> dict:
    """个股画像：名称、所属行业(f127)、地域(f128)、概念(f129)。"""
    data = _get(
        "/api/qt/stock/get",
        {"secid": secid_of(symbol), "fields": "f57,f58,f127,f128,f129"}, tries=1, timeout=2,
    ).get("data") or {}
    if data.get("f57") != symbol:
        raise ValueError("个股资料代码不符")
    return {
        "code": data.get("f57"),
        "name": data.get("f58"),
        "industry": data.get("f127"),
        "region": data.get("f128"),
        "concept": data.get("f129"),
    }


def fund_flow(symbol: str, days: int = 5) -> list[dict] | None:
    """个股资金流日K（主力/小/中/大/超大单净流入，元）。失败返回 None。"""
    params = {"secid": secid_of(symbol), "fields1": "f1,f2,f3,f7",
              "fields2": "f51,f52,f53,f54,f55,f56", "klt": 101, "lmt": days, "end": "20500101"}
    keys = ("main_net", "small_net", "mid_net", "big_net", "huge_net")
    for source in ("东财历史资金流", "东财资金流"):
        try:
            if source == "东财历史资金流":
                response = _client.get("https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
                                       params=params, headers=HEADERS, timeout=2)
                response.raise_for_status()
                data = response.json().get("data") or {}
            else:
                data = _get("/api/qt/stock/fflow/kline/get", params, tries=1, timeout=2).get("data") or {}
            if f"{data.get('market')}.{data.get('code')}" != params["secid"]:
                raise ValueError("资金流代码或市场不符")
            rows = {}
            for line in data.get("klines") or []:
                raw, *fields = line.split(",")
                day = date.fromisoformat(raw).isoformat()
                values = list(map(float, fields[:5]))
                if day in rows or len(values) != 5 or not all(map(math.isfinite, values)):
                    raise ValueError("资金流重复或金额无效")
                rows[day] = dict(date=day, source=source, **dict(zip(keys, values)))
            if rows:
                return [rows[d] for d in sorted(rows)[-days:]]
        except Exception as e:
            log.warning("%s(%s) 失败: %s", source, symbol, e)
    return None


def forex_usdcny() -> dict | None:
    """美元兑离岸人民币快照。失败返回 None。"""
    try:
        data = _get(
            "/api/qt/stock/get",
            {"secid": "133.USDCNH", "fields": "f43,f57,f58,f59,f124,f170"},
        ).get("data") or {}
        if data.get("f57") != "USDCNH":
            return None
        p = data.get("f59")
        return {
            "name": data.get("f58") or "USDCNH", "source": "东财外汇",
            "price": _scale(data.get("f43"), p),
            "quote_time": data.get("f124") if isinstance(data.get("f124"), int) else None,
            "pct_change": _scale(data.get("f170"), 2),
        }
    except Exception as e:
        log.warning("forex_usdcny 失败: %s", e)
        return None


def industry_fund_flow() -> list[dict]:
    """行业板块主力资金流排名（行业板块互斥，可加总），按主力净流入降序。

    字段：板块代码/名称/涨跌幅/主力净流入(元)/主力净占比(%)/领涨股。
    """
    from . import listings

    levels = listings.board_levels()
    quotes = [r for r in listings.board_quotes() if r["level"] == "2"]
    # 不用前 100 名或多级板块的合计代替全行业资金流。
    if {r["f12"] for r in quotes if isinstance(r.get("f62"), (int, float))} != {
        code for code, level in levels.items() if level == "2"
    }:
        raise ValueError("行业资金流不完整")
    rows = [
        {
            "code": row.get("f12"),
            "name": row.get("f14"),
            "pct_change": row.get("f3"),
            "main_net": row.get("f62"),
            "main_pct": row.get("f184"),
            "date": listings.quote_day(row),
            "leader": row.get("f204"),
        }
        for row in quotes
        if isinstance(row.get("f62"), (int, float))
    ]
    return sorted(rows, key=lambda r: -r["main_net"])


def board_constituents(board_code: str, limit: int = 8) -> list[dict]:
    """板块成分股（按当日涨跌幅降序取前 limit，带主力净流入）。"""
    from . import listings

    quotes = listings.constituents(board_code, "f3", limit)
    rows = [
        {
            "symbol": str(row.get("f12")),
            "source": row.get("source", "东财"), "industry_day": row.get("industry_day"),
            "name": row.get("f14"),
            "price": row.get("f2"),
            "pct_change": row.get("f3"),
            "main_net": row.get("f62") if isinstance(row.get("f62"), (int, float)) else None,
        }
        for row in quotes
        if isinstance(row.get("f2"), (int, float))
    ]
    return rows[:limit]
