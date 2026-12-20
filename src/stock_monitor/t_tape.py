"""做 T 的行情适配。不同来源独立构造完整窗口，不在一条分时序列内拼源。"""

import json
import logging
from datetime import datetime

import httpx

from .datasource import kline, local
from .t_market import Bar, check_limits, validate

log = logging.getLogger(__name__)
TC_URL = "https://web.ifzq.gtimg.cn/appstock/app/day/query"
SINA_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20data=/CN_MarketDataService.getKLineData"


def elapsed(clock):
    minutes = int(clock[:2]) * 60 + int(clock[2:])
    return max(0, min(120, minutes - 570)) + max(0, min(120, minutes - 780))


def slot(clock):
    if len(clock) != 4 or not clock.isdigit() or int(clock[2:]) >= 60:
        raise ValueError("非法分时时间")
    if not ("0930" < clock <= "1130" or "1300" < clock <= "1500"):
        return None
    t = elapsed(clock)
    return t if t % 5 == 0 else None


def parse_tc(day, symbol, until=240):
    out = []
    factor = 1 if symbol.startswith("68") else 100
    for line in day["data"]:
        time, px, v, amount, *_ = line.split()
        t = slot(time)
        if t and t <= until:
            out.append(Bar(t, float(px), float(v) * factor, float(amount)))
    return out


def parse_sina(items, day, until):
    out = {}
    volume = amount = 0
    for item in items:
        stamp = datetime.strptime(item["day"], "%Y-%m-%d %H:%M:%S")
        key = stamp.date().isoformat()
        t = slot(stamp.strftime("%H%M"))
        if not t or key > day or key == day and t > until:
            continue
        if key not in out:
            volume = amount = 0
            out[key] = []
        v, a = float(item["volume"]), float(item["amount"])
        if v < 0 or a < 0:
            raise ValueError("负成交")
        volume += v
        amount += a
        out[key].append(Bar(t, float(item["close"]), volume, amount))
    return out


def checked(tapes, day, cutoff, daily, spot, limits, source):
    check_limits(spot["price"], spot["prev_close"], limits)
    current = tapes[day]
    validate(current)
    if len(current) != cutoff // 5:
        raise ValueError("分时落后于报价")
    # 分时不能与当日已报告的价格范围冲突。
    if (
        spot.get("high")
        and spot.get("low")
        and any(
            not spot["low"] - 0.005 <= x.price <= spot["high"] + 0.005 for x in current
        )
    ):
        raise ValueError("分时与快照矛盾")
    past = {}
    for row in daily.tail(4).itertuples():
        date = str(row.date)
        if date >= day or date not in tapes:
            continue
        path = tapes[date]
        validate(path, True)
        if abs(path[-1].price - float(row.close)) > 0.005:
            raise ValueError("分时收盘与日线不符")
        if any(not row.low - 0.005 <= b.price <= row.high + 0.005 for b in path):
            raise ValueError("历史分时超界")
        past[date] = path
    if len(past) < 3:
        raise ValueError("完整样本不足")
    return (limits, current, list(past.values())), source, list(past)


def load(symbol, spot, quoted, daily):
    day = quoted[:10]
    cutoff = elapsed(quoted[11:16].replace(":", ""))
    tc = kline._qt_symbol(symbol)
    limits = (spot.get("limit_down"), spot.get("limit_up"))
    try:
        r = httpx.get(TC_URL, params={"code": tc}, headers=kline.HEADERS, timeout=4)
        doc = r.raise_for_status().json()["data"][tc]
        q = doc["qt"][tc]
        if (
            q[2] != symbol
            or q[30][:8] != day.replace("-", "")
            or float(q[4]) != spot["prev_close"]
        ):
            raise ValueError("代码、日期或昨收错配")
        bounds = (float(q[48]), float(q[47]))
        check_limits(spot["price"], spot["prev_close"], bounds)
        if all(limits) and bounds != limits:
            raise ValueError("价格边界不一致")
        limits = bounds
        tapes = {}
        for row in doc["data"]:
            key = datetime.strptime(row["date"], "%Y%m%d").date().isoformat()
            if (
                key > day
                or key in tapes
                or key == day
                and float(row["prec"]) != spot["prev_close"]
            ):
                raise ValueError("日期或基准错配")
            tapes[key] = parse_tc(row, symbol, cutoff if key == day else 240)
        return checked(tapes, day, cutoff, daily, spot, limits, "腾讯逐分钟")
    except Exception as exc:
        log.info("分时首源不可用 %s %s", symbol, type(exc).__name__)
    check_limits(spot["price"], spot["prev_close"], limits)
    url = SINA_URL
    r = httpx.get(
        url,
        params={"symbol": tc, "scale": 5, "ma": "no", "datalen": 300},
        headers=kline.HEADERS,
        timeout=5,
    )
    # 不执行 JSONP，只解析固定变量中的数组。用四日收盘及日内价格范围独立验源。
    raw = r.raise_for_status().text.partition("var data=(")[2].partition(");")[0]
    return checked(
        parse_sina(json.loads(raw), day, cutoff),
        day,
        cutoff,
        daily,
        spot,
        limits,
        "新浪五分钟",
    )


def backdrop(symbol, stamp):
    """只取与报价同日且不晚于报价的本地市场快照，缺失不跨日填充。"""
    import re

    def read(name):
        return json.loads(
            (local.market_dir() / ("live-" + name + ".json")).read_bytes()
        )

    def fresh(t):
        return (
            type(t) is int
            and 0 <= stamp - t <= 300
            and local.day(t) == local.day(stamp)
        )

    facts = {}
    try:
        for row in read("indices"):
            if (
                row["code"] == "000300"
                and row["name"] == "沪深300"
                and fresh(row["quote_time"])
            ):
                when = datetime.fromtimestamp(row["quote_time"], local.CN)
                if abs(float(row["pct_change"])) <= 30:
                    facts["index"] = (
                        f"沪深三百指数 {when:%H:%M:%S} 涨跌 {float(row['pct_change']):+.2f}%"
                    )
        industry = next(
            (
                r.get("f100")
                for r in read("market")
                if r["f12"] == symbol and fresh(r["f124"])
            ),
            None,
        )
        if not industry or not re.fullmatch(r"[\u3400-\u9fff]{2,12}", industry):
            return facts
        for r in read("boards"):
            if (
                r["f14"] == industry
                and r.get("source") == "成分股等权"
                and fresh(r["f124"])
                and r.get("industry_day") == local.day(stamp)
                and abs(float(r["f3"])) <= 30
            ):
                when = datetime.fromtimestamp(r["f124"], local.CN)
                facts["industry"] = (
                    f"{industry}成分股等权 {when:%H:%M:%S} 涨跌 {float(r['f3']):+.2f}%"
                )
                break
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return facts
