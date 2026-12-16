"""沪深备用行情。单次快照只用一家报价，历史分类与当日报价分开。"""
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import fmean

import numpy as np

from . import history, kline, local

log = logging.getLogger(__name__)
INDICES = {"上证指数": "sh000001", "深证成指": "sz399001", "创业板指": "sz399006", "沪深300": "sh000300"}


def batch(symbols, source):
    if source == "腾讯":
        return kline.batch_spot(symbols)
    result = {}
    wanted = set(symbols)
    response = kline._client.get("https://hq.sinajs.cn/list=" + ",".join(symbols),
                                 headers=kline._SINA_HEADERS, timeout=5)
    response.raise_for_status()
    for line in response.content.decode("gb18030", "replace").splitlines():
        name, _, data = line.partition('="')
        symbol = name.removeprefix("var hq_str_")
        if symbol not in wanted:
            continue
        fields = data.rstrip('";').split(",")
        try:
            prev, price, high, low = map(float, fields[2:6])
            stamp = datetime.fromisoformat(fields[30] + "T" + fields[31]).replace(tzinfo=local.CN)
            result[symbol] = dict(name=fields[0], price=price, high=high, low=low,
                                  prev_close=prev, volume=float(fields[8])/100,
                                  quote_time=int(stamp.timestamp()), amount=float(fields[9]))
        except (ValueError, IndexError):
            continue
    return result


def fresh(stamp, now):
    if type(stamp) is not int or stamp <= 0 or stamp > now.timestamp() + 5:
        return False
    when = datetime.fromtimestamp(stamp, local.CN)
    if when.weekday() >= 5 or (now.date() - when.date()).days > 10 or when.hour < 9:
        return False
    if now.weekday() < 5 and (now.hour, now.minute) >= (9, 15):
        if when.date() != now.date():
            return False
        end = min(now, now.replace(hour=15, minute=0))
        if (11, 30) <= (now.hour, now.minute) < (13, 5):
            end = now.replace(hour=11, minute=30)
        if (end - when).total_seconds() > 600:
            return False
    return True


def validated(q, now):
    def positive(v):
        return type(v) in (float, int) and math.isfinite(v) and v > 0
    if not q or not q.get("name") or not fresh(q.get("quote_time"), now):
        return False
    if not all(positive(q.get(k)) for k in ("price", "prev_close", "high", "low")):
        return False
    if q.get("halted") or not (positive(q["volume"]) if q.get("volume") is not None else positive(q.get("amount"))):
        return False
    if not q["low"] <= q["price"] <= q["high"]:
        return False
    pct = (q["price"] / q["prev_close"] - 1) * 100
    return q.get("pct_change") is None or abs(q["pct_change"] - pct) <= .025


def indices():
    for source in ("腾讯", "新浪"):
        try:
            raw = batch(list(INDICES.values()), source)
            now = datetime.now(local.CN)
            rows = []
            for name, symbol in INDICES.items():
                q = raw.get(symbol)
                if validated(q, now):
                    rows.append(dict(name=name, code=symbol[2:], source=source, price=q["price"],
                                     change=round(q["price"]-q["prev_close"], 4), quote_time=q["quote_time"],
                                     pct_change=round((q["price"]/q["prev_close"]-1)*100, 2)))
            if len(rows) == len(INDICES) and len({local.day(r["quote_time"]) for r in rows}) == 1:
                return rows
        except Exception as exc:
            log.warning("%s指数不可用 %s", source, type(exc).__name__)
    raise ValueError("无可核验的沪深指数")


def reference(key):
    try:
        return json.loads(local.close_path(key).read_bytes())
    except (OSError, ValueError):
        return None


def returns(rows, day):
    """按逐日收盘/昨收连乘。只拼接相邻交易日，盘中最后一项用当前价/当日昨收。"""
    from .. import trading_days
    days = trading_days.trade_dates()
    if day not in days or days.index(day) < 20:
        return
    i = days.index(day)
    try:
        panel = history.panel(days[i-1], bars=19)
    except history.HistoryUnavailable:
        return
    if tuple(days[i-19:i]) != panel.dates:
        return
    by_code = {s: j for j, s in enumerate(panel.symbols)}
    for n, field in ((5, "f109"), (20, "f110")):
        factors = np.prod(1 + panel.pct_change[:, -(n-1):]/100, axis=1)
        for row in rows:
            j = by_code.get(row["f12"])
            if j is not None and math.isfinite(factors[j]):
                row[field] = round((float(factors[j]) * (1 + row["f3"]/100) - 1)*100, 2)


def market(codes, source):
    symbols = ["sh000001"] + [kline._qt_symbol(code) for code in codes]
    chunks = [symbols[i:i+300] for i in range(0, len(symbols), 300)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw = {s:q for group in pool.map(lambda chunk: batch(chunk, source), chunks) for s,q in group.items()}
    now = datetime.now(local.CN)
    if not validated(raw.get("sh000001"), now):
        raise ValueError("上证指数缺失或超时")
    day = local.day(raw["sh000001"]["quote_time"])
    saved = reference("market") or {}
    industry_day = saved.get("industry_day", saved.get("date"))
    industry = {r["f12"]: r.get("f100") for r in saved.get("rows", [])}
    if not industry_day or industry_day > day:
        industry_day, industry = None, {}
    directory = {}
    if len(codes) >= 4800 and (industry_day != day or len(industry) < 4800 or not reference("boards")):
        from .. import cache
        directory = cache.cached_fallback(f"directory:industry:{local.market_dir()}:{day}", 3600,
                                          lambda: _classification(day), dict, neg_ttl=600)
        if directory:
            industry, industry_day = directory["names"], day
    rows = []
    for sym in symbols[1:]:
        q = raw.get(sym)
        if not validated(q, now) or local.day(q["quote_time"]) != day:
            continue
        volume, amount, issue = local.turnover(q.get("volume"), q.get("amount"), q["low"], q["high"])
        rows.append(dict(f12=sym[2:], f13=int(sym.startswith("sh")), f14=q["name"],
                         f124=q["quote_time"], f2=q["price"], f5=volume, f6=amount, source=source,
                         f15=q["high"], f16=q["low"], f18=q["prev_close"],
                         volume_unit="手", amount_unit="元", unit_error=issue,
                         f100=industry.get(sym[2:]), f3=round((q["price"]/q["prev_close"]-1)*100, 2)))
    if len(rows) < .90*len(codes) or len({r["f12"] for r in rows}) != len(rows):
        raise ValueError(f"{source}同日有效覆盖不足 {len(rows)}/{len(codes)}")
    returns(rows, day)
    return dict(rows=rows, date=day, source=source, requested=len(codes),
                industry_day=industry_day, industry_catalog=directory.get("catalog"),
                industry_fetched=directory.get("fetched"), fetched=now.strftime("%m-%d %H:%M:%S"))


def industries(snapshot):
    catalog = snapshot.get("industry_catalog") or reference("boards") or []
    groups = {}
    for r in snapshot["rows"]:
        if r.get("f100"):
            groups.setdefault(r["f100"], []).append(r)
    out = []
    for item in catalog:
        group = groups.get(item["f14"])
        if item.get("level") != "2" or not group:
            continue
        row = dict(f12=item["f12"], f14=item["f14"], level="2", f13=90,
                   f124=min(r["f124"] for r in group), source="成分股等权", industry_day=snapshot.get("industry_day", snapshot["date"]),
                   f104=sum(r["f3"] > 0 for r in group), f105=sum(r["f3"] < 0 for r in group))
        for field in ("f3", "f109", "f110"):
            values = [r[field] for r in group if isinstance(r.get(field), (float,int)) and math.isfinite(r[field])]
            if len(values) >= .9*len(group):
                row[field] = round(fmean(values), 3)
        if "f3" in row:
            out.append(row)
    if len(out) < 50:
        raise ValueError("行业分类覆盖不足")
    return out


def _classification(day):
    """东财证券资料接口的当前二级行业。没有生效日，禁止补写到以往行情日。"""
    from . import em, listings

    if day != datetime.now(local.CN).date().isoformat():
        return {}
    path = local.market_dir() / "industry-directory.json"
    try:
        saved = json.loads(path.read_bytes())
        if (saved["day"] == day and len(saved["names"]) >= 4800 and len(saved["catalog"]) >= 100
                and isinstance(saved["names"], dict) and isinstance(saved["catalog"], list)):
            return saved
    except (OSError, ValueError, TypeError, KeyError):
        pass
    response = em._client.get("https://datacenter-web.eastmoney.com/api/data/v1/get", params={
        "reportName": "RPT_F10_CORETHEME_BOARDTYPE", "pageNumber": 1, "pageSize": 10000,
        "columns": "SECURITY_CODE,NEW_BOARD_CODE,BOARD_NAME,BOARD_LEVEL",
        "filter": '(BOARD_LEVEL="2")',
    }, headers=em.HEADERS, timeout=7)
    response.raise_for_status()
    result = response.json()["result"]
    if result["pages"] != 1 or result["count"] != len(result["data"]):
        raise ValueError("行业目录截断")
    names, groups = {}, {}
    for item in result["data"]:
        code, board, name = item["SECURITY_CODE"], item["NEW_BOARD_CODE"], item["BOARD_NAME"]
        if not listings._STOCK.fullmatch(code):
            continue
        if (item["BOARD_LEVEL"] != "2" or not listings._BOARD.fullmatch(board)
                or code in names or not name or groups.get(board, name) != name):
            raise ValueError("行业目录重复或层级不符")
        names[code], groups[board] = name, name
    if len(names) < 4800 or len(groups) < 100 or len(set(groups.values())) != len(groups):
        raise ValueError("二级行业覆盖不足")
    data = dict(day=day, names=names, source="东财证券资料", fetched=datetime.now(local.CN).isoformat(),
                catalog=[dict(f12=k, f14=v, level="2") for k, v in groups.items()])
    try:
        local.write_json(path, data)
    except OSError:
        log.warning("保存二级行业目录失败")
    return data


def overseas(names):
    """腾讯指数的日期使用交易所当地时钟。只在主源缺失时补充，拒绝错码或时钟异常。"""
    from zoneinfo import ZoneInfo

    mapping = {"hkHSI": "恒生指数", "usDJI": "道琼斯", "usIXIC": "纳斯达克", "usINX": "标普500"}
    wanted = [key for key, name in mapping.items() if name in names]
    if not wanted:
        return []
    response = kline._client.get("https://qt.gtimg.cn/q=" + ",".join(wanted), headers=kline.HEADERS, timeout=4)
    response.raise_for_status()
    now, rows = datetime.now(local.CN), {}
    for line in response.content.decode("gb18030", "replace").split(";"):
        key, _, body = line.strip().partition('="')
        symbol = key.removeprefix("v_")
        if symbol not in wanted:
            continue
        fields = body.rstrip('"').split("~")
        try:
            us = symbol.startswith("us")
            if fields[2] != ("." if us else "") + symbol[2:]:
                continue
            zone = ZoneInfo("America/New_York") if us else local.CN
            when = datetime.fromisoformat(fields[30].replace("/", "-")).replace(tzinfo=zone)
            price, prev, pct = float(fields[3]), float(fields[4]), float(fields[32])
            if (not all(math.isfinite(x) and x > 0 for x in (price, prev)) or not math.isfinite(pct)
                    or abs((price / prev - 1)*100 - pct) > .025 or when.weekday() > 4
                    or not 0 <= (now - when).total_seconds() <= 5*86400):
                continue
            rows[symbol] = dict(name=mapping[symbol], code=fields[2], quote_time=int(when.timestamp()),
                                price=price, pct_change=pct, change=round(price-prev, 4), source="腾讯指数")
        except (ValueError, IndexError):
            continue
    return list(rows.values())
