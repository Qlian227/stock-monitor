"""解析本次白名单工具的固定输出，不从完整提示词、新闻、模型回复或旧任务推断金额。"""

import re
from datetime import date
from decimal import Decimal

_FINANCE = re.compile(
    r"(营收|归母净利|经营现金流|营收同比|净利同比|ROE|毛利率)（新→旧 ([0-9]{8}(?: / [0-9]{8}){0,3})）：(.+)"
)
_LHB = re.compile(
    r"【([0-9]{6}) 东财近10日龙虎榜 ([0-9-]{10}) 至 ([0-9-]{10})】共 ([1-9][0-9]{0,2}) 次上榜：(.+)"
)
_RECORD = re.compile(r"([0-9-]{10}) 净买额([+-][0-9]{1,7}\.[0-9]{2}亿|缺)（[^；\n]{0,300}）")


def _amount(kind, day, number, precision):
    return {"kind": kind, "day": day, "value": int(Decimal(number[:-1]) * 100000000), "precision": precision}


def _financial(text, symbol, asof):
    lines = text.splitlines()
    if not lines or lines[0] != f"【{symbol} 财务摘要 · AKShare】（报告期降序，金额折亿，同比为累计口径）":
        return []
    result = []
    seen = set()
    columns = None
    for line in lines[1:]:
        match = _FINANCE.fullmatch(line)
        if not match:
            return []
        label, periods, values = match.groups()
        if label in seen or columns and periods != columns:
            return []
        columns = periods
        seen.add(label)
        days = periods.split(" / ")
        cells = values.split(" / ")
        if len(cells) != len(days) or days != sorted(set(days), reverse=True):
            return []
        for cell, stamp in zip(cells, days, strict=True):
            day = date.fromisoformat(stamp)
            if stamp[4:] not in {"0331", "0630", "0930", "1231"} or not 0 <= (asof - day).days <= 731:
                return []
            if cell == "—":
                continue
            unit = "亿" if label in ("经营现金流", "营收", "归母净利") else "%"
            if not re.fullmatch(r"[+-]?[0-9]{1,7}\.[0-9]" + unit, cell):
                return []
            if label == "经营现金流":
                result.append(_amount("operating", day.isoformat(), cell, 10_000_000))
    return result


def _billboard(text, symbol, asof):
    header = _LHB.fullmatch(text)
    if not header or header[1] != symbol or header[3] != asof.isoformat():
        return []
    first = date.fromisoformat(header[2])
    records = header[5].split("；")
    if not 0 <= (asof - first).days <= 35 or len(records) != min(int(header[4]), 5):
        return []
    result = []
    last = asof
    for row in records:
        match = _RECORD.fullmatch(row)
        if not match:
            return []
        day = date.fromisoformat(match[1])
        if not first <= day <= last:
            return []
        last = day
        if match[2] != "缺":
            result.append(_amount("lhb", match[1], match[2], 1_000_000))
    return result


def extract(stock, trace):
    from .llmtools import RESULT_LIMIT

    if not isinstance(trace, (list, tuple)):
        return []
    day = stock.get("evidence_day")
    symbol = stock.get("symbol")
    if not isinstance(symbol, str) or not re.fullmatch("[0-9]{6}", symbol):
        return []
    try:
        asof = date.fromisoformat(day)
    except (ValueError, TypeError):
        return []
    result = []
    parsers = {"get_fundamental_snapshot": _financial, "get_lhb_info": _billboard}
    for entry in trace:
        if not isinstance(entry, dict) or entry.get("ok") is not True or entry.get("args", {}) != {}:
            continue
        if entry.get("symbol", symbol) != symbol or entry.get("date", day) != day:
            continue
        name, text = entry.get("name"), entry.get("result")
        if (
            not isinstance(name, str)
            or name not in parsers
            or not isinstance(text, str)
            or len(text) > RESULT_LIMIT
        ):
            continue
        try:
            for item in parsers[name](text, symbol, asof):
                if item not in result:
                    result.append(item)
        except (ValueError, OverflowError):
            continue
    return result
