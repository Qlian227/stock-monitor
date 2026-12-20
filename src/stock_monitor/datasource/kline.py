"""日 K 统一入口。每次采用一个来源的整段序列，不跨源拼接复权价格。"""
import atexit
import json
import logging
import math
import re
import time
from datetime import date, datetime

import httpx
import pandas as pd

from .. import cache
from . import em, local

log = logging.getLogger(__name__)

# 共享连接池，批量刷新时复用 TCP/TLS。主域故障后短时优先备用域，仍保留双域兜底。
_client = httpx.Client(limits=httpx.Limits(max_connections=32, max_keepalive_connections=16))
atexit.register(_client.close)
_prefer_backup_until = 0.0

KLINE_URLS = (
    "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get",
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


_SINA_HEADERS = {**HEADERS, "Referer": "https://finance.sina.com.cn/"}
_OVERSEAS = {"hkHSI": "100.HSI", "usDJI": "100.DJIA", "usINX": "100.SPX", "usIXIC": "100.NDX"}


def _frame(rows, source):
    """验证完再交给指标计算。A 股成交量统一为手，日期不能重复。"""
    records = []
    for row in rows:
        day = date.fromisoformat(str(row[0])).isoformat()
        op, close, high, low, vol = map(float, row[1:6])
        if (not all(map(math.isfinite, (op, close, high, low, vol))) or vol < 0
                or not 0 < low <= min(op, close) <= max(op, close) <= high):
            raise ValueError(f"{source} K线数值异常 {day}")
        records.append((day, op, close, high, low, vol))
    if not records or len({r[0] for r in records}) != len(records):
        raise ValueError(f"{source} K线为空或日期重复")
    df = pd.DataFrame(sorted(records), columns=["date", "open", "close", "high", "low", "volume"])
    df.attrs["source"] = source
    return df


def _sina_factors(symbol):
    # 只解析指定变量后的 JSON，不执行远端 JS。无复权信息时切源，不能当成原价。
    r = _client.get(f"https://finance.sina.com.cn/realstock/company/{symbol}/qfq.js",
                    headers=_SINA_HEADERS, timeout=4)
    r.raise_for_status()
    name, _, raw = r.text.partition("=")
    if name.strip() != f"var {symbol}qfq":
        raise ValueError("新浪复权因子代码不符")
    data, _ = json.JSONDecoder().raw_decode(raw.lstrip())
    factors = {}
    for item in data["data"]:
        day = date.fromisoformat(item["d"]).isoformat()
        # ETF 拆分用 s。含现金修正项的基金改走支持直接前复权的行情源。
        if float(item.get("u", 0)) != 0:
            raise ValueError("基金复权含现金调整项")
        factor = float(item["s"] if "s" in item else item["f"])
        if not math.isfinite(factor) or factor <= 0 or day in factors:
            raise ValueError("新浪复权因子无效")
        factors[day] = factor
    if not factors or factors[max(factors)] != 1 or len(factors) != int(data["total"]):
        raise ValueError("新浪复权因子不完整")
    return sorted(factors.items())


def _sina(symbol, bars, fq):
    r = _client.get("https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
                    params={"symbol": symbol, "scale": 240, "ma": "no", "datalen": bars},
                    headers=_SINA_HEADERS, timeout=4)
    r.raise_for_status()
    candles = sorted(r.json(), key=lambda x: x["day"])[-bars:]
    if not candles:
        raise ValueError("新浪日K为空")
    factors = []
    if fq:
        # 缓存按股票而非按日建键，跨交易日重新取因子，长期运行也不会逐日累积。
        key = f"sina:qfq:{symbol}"
        day = candles[-1]["day"]
        cached = cache.peek(key)
        if cached and cached[0] != day:
            cache.invalidate(key)
        _, factors = cache.cached(key, 3600, lambda: (day, _sina_factors(symbol)))
    rows = []
    i, factor = 0, 1.0
    for item in candles:
        day = item["day"]
        while i < len(factors) and factors[i][0] <= day:
            factor = factors[i][1]
            i += 1
        if fq and not i:
            raise ValueError("复权因子未覆盖起始交易日")
        prices = [float(item[k]) / factor for k in ("open", "close", "high", "low")]
        rows.append([day, *prices, float(item["volume"]) / 100])
    if fq and factor != 1:
        raise ValueError("复权因子与最新行情日期不匹配")
    return _frame(rows, "新浪")


def _index_daily(symbol, bars, fq):
    # 普通日 K 与复权接口独立。美股请求 usIXIC 对应响应中的 us.IXIC。
    response = _client.get("https://web.ifzq.gtimg.cn/appstock/app/kline/kline",
                           params={"param": f"{symbol},day,,,{bars},"}, headers=HEADERS, timeout=4)
    response.raise_for_status()
    key = "us." + symbol[2:] if symbol.startswith("us") else symbol
    rows = response.json()["data"][key]["day"]
    if len(rows) < min(6, bars):
        raise ValueError("指数日K不足")
    return _frame(rows[-bars:], "腾讯指数")


def _sina_us(symbol, bars, fq):
    response = _client.get("https://stock.finance.sina.com.cn/usstock/api/json_v2.php/US_MinKService.getDailyK",
                           params={"symbol": "." + symbol[2:]}, headers=_SINA_HEADERS, timeout=5)
    response.raise_for_status()
    return _frame([[r[k] for k in ("d", "o", "c", "h", "l", "v")]
                   for r in response.json()[-bars:]], "新浪美股")


def _eastmoney(symbol, bars, fq):
    secid = _OVERSEAS.get(symbol)
    if not secid:
        # 不能仅按首位数字判断，上证指数 sh000001 和平安银行 sz000001 代码相同。
        secid = ("1." if symbol.startswith("sh") else "0.") + symbol[2:]
    r = _client.get("https://push2his.eastmoney.com/api/qt/stock/kline/get",
                    params={"secid": secid, "klt": 101, "fqt": {"": 0, "qfq": 1, "hfq": 2}[fq],
                            "lmt": bars, "end": "20500101", "fields1": "f1,f2,f3,f4,f5,f6",
                            "fields2": "f51,f52,f53,f54,f55,f56"}, headers=em.HEADERS, timeout=4)
    r.raise_for_status()
    data = r.json().get("data") or {}
    if f"{data.get('market')}.{data.get('code')}" != secid:
        raise ValueError("东财日K代码与请求不符")
    return _frame([line.split(",") for line in data["klines"][-bars:]], "东财")


def fetch_kline(tc_symbol: str, bars: int = 140, fq: str = "qfq") -> pd.DataFrame:
    """沪深北优先新浪，海外指数优先腾讯普通日K。网络故障短暂退避，单股数据异常只切换该股。"""
    domestic = re.fullmatch(r"(?:sh|sz|bj)[0-9]{6}", tc_symbol)
    providers = []
    if domestic and fq in ("", "qfq"):
        providers.append(_sina)
    if not fq and tc_symbol in _OVERSEAS:
        providers.append(_index_daily)
        if tc_symbol.startswith("us"):
            providers.append(_sina_us)
    if domestic or tc_symbol in _OVERSEAS:
        providers.append(_eastmoney)
    providers.append(_tencent)
    failures = []
    for provider in providers:
        key = "kline:down:" + provider.__name__
        if cache.peek(key):
            failures.append(f"{provider.__name__} 暂停重试")
            continue
        try:
            return provider(tc_symbol, bars, fq)
        except Exception as exc:
            cause = exc.__cause__ or exc
            if isinstance(cause, httpx.TransportError) or (
                isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code in (403, 429, 500, 501, 502, 503, 504)
            ):
                cache.store(key, 45, True)
            failures.append(f"{provider.__name__} {type(cause).__name__}")
    raise ValueError(f"K线所有域名均失败: {tc_symbol}（{', '.join(failures)}）")


def _tencent(tc_symbol, bars, fq):
    global _prefer_backup_until
    param = f"{tc_symbol},day,,,{bars},{fq}"
    payload, last_err = None, None
    for attempt in range(2):
        urls = KLINE_URLS[::-1] if time.monotonic() < _prefer_backup_until else KLINE_URLS
        for url in urls:
            try:
                r = _client.get(url, params={"param": param}, headers=HEADERS, timeout=4)
                r.raise_for_status()
                payload = r.json()["data"][tc_symbol]
                break
            except Exception as e:
                last_err = e
                if url == KLINE_URLS[0] and isinstance(e, (httpx.HTTPStatusError, httpx.TransportError)):
                    _prefer_backup_until = time.monotonic() + 60
        if payload is not None:
            break
        if attempt == 0:
            time.sleep(0.6)
    if payload is None:
        raise ValueError(f"腾讯K线所有域名均失败: {tc_symbol}（{last_err}）") from last_err
    rows = payload.get(f"{fq}day") or []
    if not rows:
        raise ValueError(f"腾讯K线返回为空: {tc_symbol}")
    return _frame(rows[-bars:], "腾讯")


def _qt_symbol(symbol: str) -> str:
    """'600519' -> 'sh600519'（腾讯前缀：4/8/920 北，5/6/其余 9 沪，其余深）。"""
    code = symbol.strip().lower()
    if code[:2] in ("sh", "sz", "bj") and len(code) == 8:
        return code
    if len(code) == 6 and code.isdigit():
        if code.startswith(("4", "8", "920")):
            return "bj" + code
        return ("sh" if code[0] in "569" else "sz") + code
    raise ValueError(f"无法识别的 A 股代码: {symbol}")


def fetch_spot(symbol: str) -> dict:
    """腾讯实时快照（qt.gtimg.cn，GBK 编码）：东财快照断连时的兜底源。

    字段位经股票/ETF 实测一致（~ 分隔）：1 名称 / 2 代码 / 3 现价 / 4 昨收 /
    5 今开 / 6 成交量(手) / 31 涨跌 / 32 涨跌% / 33 最高 / 34 最低 / 37 成交额(万)。
    返回结构与 em.stock_spot 对齐（缺失维度为 None），消费方可无缝切换。
    """
    sym = _qt_symbol(symbol)
    r = _client.get("https://qt.gtimg.cn/q=" + sym, headers=HEADERS, timeout=4)
    r.raise_for_status()
    text = r.content.decode("gbk", errors="replace")
    prefix = f'v_{sym}="'
    if not text.startswith(prefix):
        raise ValueError(f"腾讯快照返回异常: {symbol}（{text[:50]!r}）")
    return _parse_spot(symbol, text[len(prefix):])


def batch_spot(symbols: list[str]) -> dict[str, dict]:
    """东财整批断连时由腾讯批量兜底，仅供看板，不改变盯价交易逻辑。"""
    wanted = {_qt_symbol(s): s for s in symbols}
    if not wanted:
        return {}
    response = _client.get("https://qt.gtimg.cn/q=" + ",".join(wanted), headers=HEADERS, timeout=4)
    response.raise_for_status()
    result = {}
    for line in response.content.decode("gbk", errors="replace").split(";"):
        name, _, body = line.strip().partition('="')
        symbol = wanted.get(name.removeprefix("v_"))
        if symbol:
            try:
                result[symbol] = _parse_spot(symbol, body)
            except ValueError:
                continue
    return result


def _parse_spot(symbol, body):
    fields = body.rstrip('";\r\n').split("~")

    def _num(i, scale=1.0):
        try:
            return float(fields[i]) * scale
        except (IndexError, ValueError):
            return None

    try:
        stamp = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=local.CN)
        quote_time = int(stamp.timestamp())
    except (IndexError, ValueError):
        quote_time = None
    if len(fields) > 2 and fields[2] != symbol[-6:]:
        raise ValueError("腾讯快照代码不符")
    price, prev_close = _num(3), _num(4)
    if not price:
        raise ValueError(f"腾讯快照无价格（停牌或代码无效）: {symbol}")
    # 腾讯科创板按股返回，普通 A 股按手返回。成交明细末项为元，避免万元整数截断。
    volume = _num(6, .01 if fields[2].startswith("68") else 1)
    amount = _num(37, 10_000)
    detail = fields[35].split("/") if len(fields) > 35 else []
    if len(detail) == 3 and amount is not None:
        try:
            exact = float(detail[2])
            if exact > 0 and abs(exact - amount) <= 10000:
                amount = exact
        except ValueError:
            pass
    pct_change = _num(32)
    if pct_change is None and prev_close:
        pct_change = (price / prev_close - 1) * 100
    return {
        "code": fields[2],
        "quote_time": quote_time,
        "halted": _num(6) == 0,
        "name": fields[1] if len(fields) > 1 else symbol,
        "price": price,
        "pct_change": round(pct_change, 2) if pct_change is not None else None,
        "change": _num(31),
        "open": _num(5),
        "high": _num(33),
        "low": _num(34),
        "prev_close": prev_close,
        "limit_up": _num(47), "limit_down": _num(48),
        "volume": volume,           # 手
        "amount": amount,           # 元
        "total_shares": None,        # 腾讯快照不提供，估值推算走东财主路径
    }
