"""东财行情快照数据源（push2delay 网关，本网络下 push2/push2his 不可达）。

东财数值字段按整数放大传输：价格/涨跌幅一律除以 10^f59（A股/指数/美股均为 2 位）。
"""
import logging
import time

import httpx

log = logging.getLogger(__name__)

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
    "纳斯达克": "100.IXIC",
    "标普500": "100.SPX",
}


def _get(path: str, params: dict, tries: int = 3) -> dict:
    for i in range(tries):
        try:
            r = httpx.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.0 * (i + 1))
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
    market = "1" if code[0] in "569" else "0"
    return f"{market}.{code}"


def index_update_date() -> str | None:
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
        {"secid": secid_of(symbol), "fields": "f43,f44,f45,f46,f47,f48,f57,f58,f59,f60,f84,f169,f170"},
    ).get("data") or {}
    p = data.get("f59")
    out = {
        "code": data.get("f57"),
        "name": data.get("f58"),
        "price": _scale(data.get("f43"), p),
        "pct_change": _scale(data.get("f170"), 2),
        "change": _scale(data.get("f169"), p),
        "open": _scale(data.get("f46"), p),
        "high": _scale(data.get("f44"), p),
        "low": _scale(data.get("f45"), p),
        "prev_close": _scale(data.get("f60"), p),
        "volume": data.get("f47"),   # 手
        "amount": data.get("f48"),   # 元
        "total_shares": data.get("f84"),  # 总股本（股），估值推算用
    }
    if out["price"] is None:
        raise ValueError(f"快照无价格（停牌或代码无效）: {symbol}")
    return out


def batch_spot(symbols: list[str]) -> dict[str, dict]:
    """批量个股实时（延时）快照，一次请求。返回 {code: {price, pct_change, name}}。

    f1 是 f2（价格）的小数位精度；批量接口的 f59 不是精度（实测返回 0.0/垃圾值，
    若按它还原，3 位小数的沪市 ETF 会被放大 10 倍——562590 曾显示 9.22，实为 0.922。
    """
    if not symbols:
        return {}
    secids = ",".join(secid_of(s) for s in symbols)
    data = _get(
        "/api/qt/ulist.np/get",
        {"secids": secids, "fields": "f1,f2,f3,f12,f13,f14"},
    ).get("data") or {}
    diff = data.get("diff") or []
    if isinstance(diff, dict):  # 东财在部分场景返回 {secid: row} 对象
        diff = list(diff.values())
    out = {}
    for row in diff:
        out[row.get("f12")] = {
            "price": _scale(row.get("f2"), row.get("f1")),
            "pct_change": _scale(row.get("f3"), 2),
            "name": row.get("f14"),
        }
    return out


def index_snapshot(names: list[str]) -> list[dict]:
    """批量指数快照，保持传入顺序。"""
    secids = ",".join(INDEX_SECIDS[n] for n in names)
    data = _get(
        "/api/qt/ulist.np/get",
        {"secids": secids, "fields": "f2,f3,f4,f12,f13,f14,f59"},
    ).get("data") or {}
    rows = data.get("diff") or []
    out = []
    for row in rows:
        p = row.get("f59")
        out.append(
            {
                "code": row.get("f12"),
                "name": row.get("f14"),
                "price": _scale(row.get("f2"), p),
                "pct_change": _scale(row.get("f3"), 2),
                "change": _scale(row.get("f4"), p),
            }
        )
    return out


def _board_page(fs: str, pn: int) -> tuple[int, list[dict]]:
    data = _get(
        "/api/qt/clist/get",
        {
            "pn": pn, "pz": 100, "po": 1, "np": 1, "fltt": 2, "invt": 2,
            "fid": "f3", "fs": fs,
            "fields": "f3,f12,f14,f104,f105",
        },
    ).get("data") or {}
    rows = [
        {
            "code": row.get("f12"),
            "name": row.get("f14"),
            "pct_change": row.get("f3"),
            "up_count": row.get("f104"),
            "down_count": row.get("f105"),
        }
        for row in data.get("diff") or []
    ]
    return data.get("total", 0), rows


def all_boards() -> dict[str, dict]:
    """行业板块(t:2) + 概念板块(t:3) 全量：名称 -> 信息。接口单页上限 100，分页拉取。"""
    boards: dict[str, dict] = {}
    for fs in ("m:90 t:2", "m:90 t:3"):
        pn, total = 1, 0
        while True:
            total, rows = _board_page(fs, pn)
            for row in rows:
                boards[row["name"]] = row
            pn += 1
            if not rows or len(boards) >= total or pn > 10:
                break
    return boards


def stock_profile(symbol: str) -> dict:
    """个股画像：名称、所属行业(f127)、地域(f128)、概念(f129)。"""
    data = _get(
        "/api/qt/stock/get",
        {"secid": secid_of(symbol), "fields": "f57,f58,f127,f128,f129"},
    ).get("data") or {}
    return {
        "code": data.get("f57"),
        "name": data.get("f58"),
        "industry": data.get("f127"),
        "region": data.get("f128"),
        "concept": data.get("f129"),
    }


def fund_flow(symbol: str, days: int = 5) -> list[dict] | None:
    """个股资金流日K（主力/小/中/大/超大单净流入，元）。失败返回 None。"""
    try:
        data = _get(
            "/api/qt/stock/fflow/kline/get",
            {
                "secid": secid_of(symbol),
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56",
                "klt": 101, "lmt": days, "end": "20500101",
            },
        ).get("data") or {}
        rows = []
        for line in data.get("klines") or []:
            parts = line.split(",")
            rows.append(
                {
                    "date": parts[0],
                    "main_net": float(parts[1]),       # 主力净流入
                    "small_net": float(parts[2]),      # 小单
                    "mid_net": float(parts[3]),        # 中单
                    "big_net": float(parts[4]),        # 大单
                    "huge_net": float(parts[5]),       # 超大单
                }
            )
        return rows or None
    except Exception as e:
        log.warning("fund_flow(%s) 失败: %s", symbol, e)
        return None


def forex_usdcny() -> dict | None:
    """美元兑离岸人民币快照。失败返回 None。"""
    try:
        data = _get(
            "/api/qt/stock/get",
            {"secid": "133.USDCNH", "fields": "f43,f57,f58,f59,f170"},
        ).get("data") or {}
        p = data.get("f59")
        return {
            "name": data.get("f58") or "USDCNH",
            "price": _scale(data.get("f43"), p),
            "pct_change": _scale(data.get("f170"), 2),
        }
    except Exception as e:
        log.warning("forex_usdcny 失败: %s", e)
        return None


def industry_fund_flow() -> list[dict]:
    """行业板块主力资金流排名（行业板块互斥，可加总），按主力净流入降序。

    字段：板块代码/名称/涨跌幅/主力净流入(元)/主力净占比(%)/领涨股。
    """
    data = _get(
        "/api/qt/clist/get",
        {
            "pn": 1, "pz": 100, "po": 1, "np": 1, "fltt": 2, "invt": 2,
            "fid": "f62", "fs": "m:90 t:2",
            "fields": "f12,f14,f3,f62,f184,f204",
        },
    ).get("data") or {}
    rows = [
        {
            "code": row.get("f12"),
            "name": row.get("f14"),
            "pct_change": row.get("f3"),
            "main_net": row.get("f62"),
            "main_pct": row.get("f184"),
            "leader": row.get("f204"),
        }
        for row in (data.get("diff") or [])
        if isinstance(row.get("f62"), (int, float))
    ]
    return rows


def board_constituents(board_code: str, limit: int = 8) -> list[dict]:
    """板块成分股（按当日涨跌幅降序取前 limit，带主力净流入）。"""
    data = _get(
        "/api/qt/clist/get",
        {
            "pn": 1, "pz": 100, "po": 1, "np": 1, "fltt": 2, "invt": 2,
            "fid": "f3", "fs": f"b:{board_code}",
            "fields": "f2,f3,f12,f14,f62",
        },
    ).get("data") or {}
    rows = [
        {
            "symbol": str(row.get("f12")),
            "name": row.get("f14"),
            "price": row.get("f2"),
            "pct_change": row.get("f3"),
            "main_net": row.get("f62") if isinstance(row.get("f62"), (int, float)) else None,
        }
        for row in (data.get("diff") or [])
        if isinstance(row.get("f2"), (int, float))
    ]
    return rows[:limit]
