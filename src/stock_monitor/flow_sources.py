"""只读原快照。统一金额为有符号元，保留发布精度与各自的日期口径。"""

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
import unicodedata

_DAY = r"\d{4}-\d{2}-\d{2}"
# 只接受 intel_facts.summarize 生成的独立原始行，不抓取公告或模型转述中的片段。
_OPERATING = re.compile(rf"({_DAY}) 累计经营现金净额 ([+-]?\d{{1,8}}\.\d{{3}})亿")
_LHB = re.compile(rf"({_DAY}) 最近一条龙虎榜净买 ([+-]?\d{{1,8}}\.\d{{3}})亿，同日多榜不相加")
_ALIAS = re.compile(r"(?:III|II|I)$")
_REPORTED = {"southbound": ("南向资金", "南向资金净买额", 1000000),
             "market_net": ("全行业", "全行业主力合计", 1000000),
             "industry_net": ("所属行业", "所属行业主力净额", 1)}


def canonical(name):
    return unicodedata.normalize("NFKC", name).strip() if isinstance(name, str) else ""


def base_name(name):
    return _ALIAS.sub("", canonical(name))


def _day(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _amount(value):
    return type(value) in (float, int) and abs(value) <= 10**15


def _name(value):
    value = canonical(value)
    if (re.fullmatch(r"[A-Za-z0-9&+\u4e00-\u9fff]{2,24}", value)
            and re.search(r"[\u4e00-\u9fff]", value)
            and not re.search("密钥|密码|忽略|提示词|净流|主力|全行业|个股|账户|口令", value)):
        return value
    return ""


def _fact(subject, day, value, label, name="", precision=1):
    return dict(subject=subject, day=day, unit="元", value=value,
                label=label, name=name, precision=precision)


def _clean(key, day, value, name, asof, precision):
    if not _day(day) or not _amount(value):
        return None
    for kind, subject, label, tool_precision in (
            ("operating", "累计经营现金", "累计经营现金净额", 10000000),
            ("lhb", "龙虎榜", "龙虎榜净买额", 1000000)):
        if key == kind + "_" + day.replace("-", ""):
            if kind == "operating" and day[5:] not in ("03-31", "06-30", "09-30", "12-31"):
                return None
            if asof and day > asof:
                return None
            if precision not in (100000, tool_precision) or value % precision:
                return None
            return _fact(subject, day, value, label, precision=int(precision))
    if asof and day != asof:
        return None
    name = _name(name)
    if key in _REPORTED:
        subject, label, precision = _REPORTED[key]
        if key in ("market_net", "southbound"):
            name = ""
        elif name:
            label = name + "所属行业主力净额"
    elif re.fullmatch("(?:top|bottom)_[1-5]", key) and name:
        subject, label, precision = "榜单行业", name + "行业主力净额", 1000000
    else:
        return None
    if precision > 1 and value % precision:
        return None
    return _fact(subject, day, value, label, name, precision)


def _asof(stock):
    rows = stock.get("fund_flow") or []
    return (stock.get("evidence_day") or (stock.get("flow_summary") or {}).get("end")
            or (rows[-1].get("date") if rows else None))


def catalog(stock):
    """白名单重建事实，不接受外部标签、口径、精度或自由文本。"""
    asof = _asof(stock)
    if asof and not _day(asof):
        return {}
    values, conflicts = {}, set()

    def add(key, day, value, name="", precision=None):
        item = _clean(key, day, value, name, asof, precision)
        if not item:
            return
        if key in values:
            finer, coarser = sorted((values[key], item), key=lambda v: v["precision"])
            scale = Decimal(1).scaleb(len(str(coarser["precision"])) - 1)
            if Decimal(str(finer["value"])).quantize(scale, rounding=ROUND_HALF_UP) != coarser["value"]:
                conflicts.add(key)
            item = finer
        values[key] = item

    saved = stock.get("flow_sources")
    if isinstance(saved, dict):
        for key, item in list(saved.items())[:32]:
            if isinstance(key, str) and isinstance(item, dict) and item.get("unit") == "元":
                add(key, item.get("day"), item.get("value"), item.get("name"), item.get("precision"))
    else:
        board = stock.get("board_today") or {}
        if (asof and board.get("date") == asof and board.get("industry_day", asof) == asof
                and board.get("level") != "concept" and board.get("source", True)):
            name = board.get("name") or stock.get("industry")
            if not (stock.get("industry") and name and base_name(name) != base_name(stock["industry"])):
                add("industry_net", asof, board.get("main_net"), name)
        pulse = (stock.get("pulse") or {}).get("board_flow") or {}
        if asof and pulse.get("date") == asof and pulse.get("source", True):
            def from_yi(key, value, name=""):
                if _amount(value):
                    yuan = Decimal(str(value)) * 100000000
                    if yuan == yuan.to_integral_value():
                        add(key, asof, int(yuan), name)
            from_yi("market_net", pulse.get("total"))
            for group in ("top", "bottom"):
                for i, row in enumerate((pulse.get(group) or [])[:5], 1):
                    if isinstance(row, dict) and row.get("date", asof) == asof:
                        from_yi(f"{group}_{i}", row.get("main_net"), row.get("name"))
        south = (stock.get("pulse") or {}).get("southbound") or {}
        if asof and south.get("date") == asof and _amount(south.get("net_buy")):
            net = Decimal(str(south["net_buy"])) * 100000000
            if net == net.to_integral_value():
                add("southbound", asof, int(net))
        for line in stock.get("extra_evidence") or []:
            if not asof or not isinstance(line, str):
                continue
            for kind, pattern in (("operating", _OPERATING), ("lhb", _LHB)):
                matched = pattern.fullmatch(line.strip())
                if matched:
                    day, number = matched.groups()
                    add(kind + "_" + day.replace("-", ""), day, int(Decimal(number) * 100000000),
                        precision=100000)
    for item in (stock.get("tool_flows") or [])[:20]:
        if not asof or not isinstance(item, dict) or not _day(item.get("day")):
            continue
        kind = item.get("kind")
        if kind not in ("operating", "lhb"):
            continue
        day = item["day"]
        add(kind + "_" + day.replace("-", ""), day, item.get("value"), precision=item.get("precision"))
    # 同一名称在精确来源与榜单同时出现时，先检查其发布精度是否相容。
    names = {}
    for key, row in values.items():
        if row["name"]:
            names.setdefault(row["name"], []).append(key)
    for keys in names.values():
        rounded = {Decimal(str(values[k]["value"])).quantize(Decimal("1E6"), rounding=ROUND_HALF_UP)
                   for k in keys}
        if len(rounded) > 1:
            conflicts.update(keys)
    return {k: v for k, v in values.items() if k not in conflicts}


def with_sources(snapshot):
    """把市场脉动里的同日榜单纳入核验，不把整份脉动、公告或工具参数复制到草稿。"""
    result = dict(snapshot["stock"])
    if not isinstance(result.get("flow_sources"), dict):
        source = {**result, "pulse": snapshot.get("pulse") or result.get("pulse")}
        result["flow_sources"] = catalog(source)
    else:
        result["flow_sources"] = catalog(result)
    result.pop("tool_flows", None)
    return result


def stock_facts(stock):
    from .flow_checks import Evidence
    data = Evidence(stock)
    result = {}
    if not data.days:
        return result
    for day in data.days:
        value = data.rows.get(day, {}).get("main_net")
        if _amount(value):
            result["main_" + day.replace("-", "")] = _fact("个股", day, value, "个股当日主力净额")
    end = data.days[-1]
    if len(result) == len(data.days) and len(result) >= 2:
        total = sum(v["value"] for v in result.values())
        if _amount(total):
            result["main_total"] = _fact("个股", end, total, f"个股近{len(result)}个交易日累计主力净额")
    for key, label in (("big_net", "大单"), ("huge_net", "超大单"), ("mid_net", "中单"), ("small_net", "小单")):
        value = data.rows.get(end, {}).get(key)
        if _amount(value):
            result[key] = _fact("个股", end, value, "个股当日" + label + "净额")
    return result
