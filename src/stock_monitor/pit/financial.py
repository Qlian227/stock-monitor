"""核对发行人、报告期、列含义、单位及分位金额。数据商历史复述不独立构成当时事实。"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from .sources import FLOW, GUIDE, INCOME, report

FIELDS = {
    "revenue": (INCOME, "TOTAL_OPERATE_INCOME", r"营业(?:总)?收入", "营业收入"),
    "profit": (INCOME, "PARENT_NETPROFIT", r"归属于(?:上市公司|母公司|本行)股东的?净利润", "归母净利润"),
    "core": (
        INCOME,
        "DEDUCT_PARENT_NETPROFIT",
        r"(?:归属于(?:上市公司|母公司)股东的?扣除非经常性损益后?的?净利润|扣除非经常性损益后归属于本行股东的净利润)",
        "扣非归母净利润",
    ),
    "cash": (FLOW, "NETCASH_OPERATE", r"经营活动产生的现金流量净额", "经营活动现金流净额"),
}
UNIT = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1_000_000, "亿元": 100_000_000}
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
VALUE = rf"(?:[+-]?{NUM}|\({NUM}\))"
DATE_NAMES = {"03-31": r"(?:第一|一)季度", "06-30": "半年度", "09-30": r"(?:第三|三)季度", "12-31": "年度"}
AMOUNT_UNIT = r"(?:人民币)?(百万元|千元|万元|亿元|元)"


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("−", "-").replace("–", "-").replace("﹣", "-")


def compact(text):
    return re.sub(r"\s+", "", clean(text))


def fen(value, multiplier=1):
    """拒绝缺值、浮点、越界、非分精度及有歧义的分隔符。"""
    if type(value) not in (str, int, Decimal):
        return None
    if isinstance(value, str) and not re.fullmatch(VALUE, value):
        return None
    try:
        val = Decimal(str(value).replace(",", "").replace("(", "-").replace(")", ""))
        if not val.is_finite() or abs(val) >= 10**15 or len(val.as_tuple().digits) > 22:
            return None
        v = val * 100 * multiplier
        if abs(v) >= 10**17 or v != v.to_integral_value():
            return None
        return int(v)
    except (ValueError, InvalidOperation, OverflowError):
        return None


def identity(pages, s, period, kind="报告"):
    if not pages or period[5:] not in DATE_NAMES:
        return False
    cover = compact("".join(pages[:2]))[:1800]
    header = period[:4] + "年" + DATE_NAMES[period[5:]] + kind
    if not re.search(header, cover):
        return False
    ids = re.findall(r"(?:证券|公司|股票|A股)(?:代码|代号):?([0-9]{6})(?![0-9])", compact("".join(pages)))
    return s in ids and not any(x != s for x in ids)


def _pair(rows, s, period, disclosed):
    prior = str(int(period[:4]) - 1) + period[4:]
    if (
        len(rows) not in (1, 2)
        or not period < disclosed
        or any(
            r["SECURITY_CODE"] != s
            or r["REPORT_DATE"][:10] not in (period, prior)
            or r["NOTICE_DATE"][:10] > disclosed
            or r["NOTICE_DATE"][:10] <= r["REPORT_DATE"][:10]
            for r in rows
        )
    ):
        return None, None
    table = {r["REPORT_DATE"][:10]: r for r in rows}
    if len(table) != len(rows) or period not in table or table[period]["NOTICE_DATE"][:10] != disclosed:
        return None, None
    return table[period], table.get(prior)


def _line(text):
    # 金额之间保留列界。去掉跨行中文标签中的空格，不能把相邻的数字粘成另一个金额。
    text = re.sub(r"(?<=[0-9)%用—-])\s+(?=[0-9(+-]|不适用)", "|", clean(text))
    return re.sub(r"\s+", "", text)


def _column_prefix(piece, category, q3):
    if not q3:
        return piece
    if category == "cash":
        drop = re.match(r"(?:(?:不适用|—+|--|/)\|?){1,2}", piece)
    else:
        drop = re.match(VALUE + r"\|(?:不适用|—+|--|[-+]?\d+(?:\.\d+)?%?)\|?", piece)
    return piece[drop.end() :].lstrip("|") if drop else ""


def _row(text, pos, category, q3):
    context = text[max(0, pos - 1300) : pos]
    # 银行表格可能将前三季现金流单列为本期、上期两列，收入和利润仍按单季及累计列示。
    header = context.rsplit("(人民币百万元,特别注明除外)", 1)[-1]
    if q3 and category == "cash" and re.search(r"20[12][0-9]年1-9月20[12][0-9]年1-9月同比增减", header):
        q3 = False
    if q3 and not re.search(r"年初至报告期(?:期)?末|年初至本报告期末|20[12][0-9]年1-9月", context):
        return
    if not q3 and not re.search(r"上年同期|上年度|20[12]\d年|本期(?:金额|发生额)", context):
        return
    if re.search("母公司(?:利润|现金流量)表", context[-300:]):
        return
    part = text[pos:]
    start = re.match(FIELDS[category][2], part).end()
    suffix = part[start:].lstrip("|")
    units = list(re.finditer(r"(?:单位:|\((?=人民币))" + AMOUNT_UNIT, context))
    explicit = re.match(r"\(" + AMOUNT_UNIT + r"\)", suffix)
    if not units and not explicit:
        return
    unit = explicit[1] if explicit else units[-1][1]
    if explicit and units and units[-1][1] != unit:
        return
    if re.search("币种:(?!人民币)|美元|港元|欧元", context[-440:]):
        return
    if explicit:
        suffix = suffix[explicit.end() :].lstrip("|")
    column = _column_prefix(suffix, category, q3)
    match = re.match(r"(" + VALUE + r")(?=\||不适用|—|--|$)", column)
    if not match:
        return
    cur = fen(match[1], UNIT[unit])
    if cur is None:
        return
    pos2 = match.end()
    remain = column[pos2:].lstrip("|")
    prev = None
    if not q3:
        other = re.match(r"(" + VALUE + r")(?=\||不适用|—|--|$)", remain)
        if other:
            prev = fen(other[1], UNIT[unit])
            remain = remain[other.end() :].lstrip("|")
    ratio = re.match(r"([+-]?[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{1,3})?)%?(?![\d.,])", remain)
    quote = part[: len(part) - len(remain) + (ratio.end() if ratio else 0)]
    return cur, prev, ratio[1].replace(",", "") if ratio else None, unit, quote.replace("|", " ")


def _verified_change(ratio, now, prior):
    if ratio is None or not prior or prior < 0:
        return False
    expected = Decimal(100) * (now - prior) / prior
    observed = Decimal(ratio)
    tolerance = Decimal(5).scaleb(observed.as_tuple().exponent - 1)
    return abs(expected - observed) <= tolerance and (expected >= 0) == (observed >= 0)


def statement(doc, pages, rows):
    """只采纳财报与结构化报表精确吻合的数值。同比基数必须在同份财报中出现。"""
    period = report(doc)
    s = doc["symbol"]
    if not period or not identity(pages, s, period):
        return {}
    q3 = period.endswith("09-30")
    parsed = list(map(_line, pages[:12]))
    result = {}
    for category, (table, col, pattern, label) in FIELDS.items():
        current, last = _pair(rows.get(table, []), s, period, doc["day"])
        if not current or (actual := fen(current.get(col))) is None:
            continue
        old = fen(last.get(col)) if last else None
        hits = []
        for no, text in enumerate(parsed, 1):
            for m in re.finditer(pattern, text):
                rec = _row(text, m.start(), category, q3)
                if rec is None:
                    continue
                value, prev, ratio, unit, quote = rec
                if value != actual:
                    continue
                row = dict(
                    label="营业总收入" if category == "revenue" and quote.startswith("营业总收入") else label,
                    fen=value,
                    page=no,
                    unit=unit,
                    quote=quote,
                    dataset=table,
                    field=col,
                )
                if old is not None and old == prev:
                    row["prior_fen"] = old
                if (
                    old is not None
                    and (q3 and prev is None or old == prev)
                    and _verified_change(ratio, value, old)
                ):
                    row["growth_pct"] = ratio
                hits.append(row)
        if hits and len({(v.get("prior_fen"), v.get("growth_pct")) for v in hits}) == 1:
            result[category] = hits[0]
    return result


def _guidance_value(piece, unit, kind):
    value = fen(piece, UNIT[unit])
    if value is None or kind == "盈利" and value < 0:
        return None
    return -abs(value) if kind == "亏损" else value


def forecast(doc, pages, rows):
    """具有明确会计科目、盈利或亏损、金额和期间的公司业绩预告。禁止代称分析师预期。"""
    if "业绩预告" not in doc["title"] or re.search("修正|更正|补充|提示性|快报", doc["title"]):
        return None
    match = [
        r
        for r in rows
        if r["SECURITY_CODE"] == doc["symbol"]
        and r["NOTICE_DATE"][:10] == doc["day"]
        and r["PREDICT_FINANCE_CODE"] == "004"
        and r["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"
    ]
    if len(match) != 1:
        return None
    r = match[0]
    period = r["REPORT_DATE"][:10]
    if not identity(pages, doc["symbol"], period, "业绩预告"):
        return None
    lo, hi = fen(r["PREDICT_AMT_LOWER"]), fen(r["PREDICT_AMT_UPPER"])
    if lo is None or hi is None or lo > hi:
        return None
    pattern = (
        r"归属于上市公司股东的净利润(?:\(万元\))?(盈利|亏损):?(约)?([+-]?"
        + NUM
        + ")"
        + AMOUNT_UNIT
        + r"(?:(?:至|到|~|—|-)(盈利|亏损)?([+-]?"
        + NUM
        + ")"
        + AMOUNT_UNIT
        + r")?"
    )
    for no, text in enumerate(pages[:3], 1):
        m = re.search(pattern, compact(text))
        if not m:
            continue
        a = _guidance_value(m[3], m[4], m[1])
        # 上下界可能分别注明盈亏，绝不把第二端的“盈利”继承为前端的“亏损”。
        b = _guidance_value(m[6], m[7], m[5] or m[1]) if m[6] else a
        if a is not None and b is not None and sorted([a, b]) == [lo, hi] and bool(m[6]) == (hi != lo):
            return dict(
                period=period,
                low_fen=lo,
                high_fen=hi,
                approximate=bool(m[2]),
                page=no,
                quote=m[0],
                dataset=GUIDE,
            )
    return None
