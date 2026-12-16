"""模型可以选择已有事实，不能决定事实的主体、时点、单位和数值。"""

from __future__ import annotations

import json
import math
import re
from datetime import date

from . import ai_diagnostics
from .decision import LLMError

LABELS = {
    "price": "现价",
    "volume_ratio": "量比",
    "board_pct": "行业涨跌幅",
    "pct_change_1d": "1日涨跌幅",
    "pct_change_5d": "5日涨跌幅",
    "rsi14": "RSI14",
    "atr14": "ATR14",
    "high_20d": "20日最高价",
    "low_20d": "20日最低价",
    "main_net_yuan": "当日主力净额",
    **{f"ma{n}": f"{n}日均线" for n in (5, 10, 20, 60)},
}
FIELDS = {
    "reasons": "依据",
    "risks": "风险",
    "summary": "摘要",
    "counterevidence": "反证",
    "change_reason": "变化依据",
    "anchors": "锚点",
    "fact_refs": "事实引用",
    "watch": "观察重点",
}
CATEGORIES = {
    "value": "数值不符",
    "duplicate": "重复引用同一证据",
    "relation": "高低关系不符",
    "unknown": "目录中无此事实",
    "mismatch": "字段与事实不符",
    "format": "引用格式错误",
    "enum": "选择了目录外的标签",
    "too_long": "条目数超过上限",
    "too_short": "条目数不足",
    "unexpected": "包含未定义的字段",
    "missing": "缺少必填字段",
    "shape": "字段的类型或结构不符",
    "unit": "单位不符",
}
POINT_PARTS = {"point": "论点", "group": "论点列表", "view": "观点", "before": "前项", "middle": "中项", "after": "后项"}
RELATIONS = {"gt": "高于", "lt": "低于", "eq": "等于", "ge": "不低于", "le": "不高于"}


def finite(x, limit=10**16):
    return type(x) in (float, int) and abs(x) <= limit and math.isfinite(x)


def clean_details(items):
    """诊断不接收任何模型原文，仅保留可重新渲染的价格、指标枚举和关系。"""
    rows = []
    if not isinstance(items, list):
        return rows
    for item in items[:10]:
        if not isinstance(item, dict):
            continue
        field, category = item.get("field"), item.get("category")
        if (
            not isinstance(field, str)
            or field not in FIELDS
            or not isinstance(category, str)
            or category not in CATEGORIES
        ):
            continue
        row = {"field": field, "category": category}
        if isinstance(item.get("slot"), str) and item["slot"] in POINT_PARTS:
            row["slot"] = item["slot"]
        for key in ("key", "other_key"):
            if isinstance(item.get(key), str) and item[key] in LABELS:
                row[key] = item[key]
        if isinstance(item.get("relation"), str) and item["relation"] in RELATIONS:
            row["relation"] = item["relation"]
        if row.get("key") in ("price", "ma5", "ma10", "ma20", "ma60"):
            for key in ("claimed", "actual", "other_actual"):
                if finite(item.get(key), 100000):
                    row[key] = round(item[key], 6)
        rows.append(row)
    return rows


def describe(item):
    rows = clean_details([item])
    if not rows:
        return ""
    row = rows[0]
    label = POINT_PARTS.get(row.get("slot"), "") + LABELS.get(row.get("key"), "")
    text = FIELDS[row["field"]] + " · " + label + CATEGORIES[row["category"]]
    if "claimed" in row and "actual" in row:
        return text + f"。模型写为 {row['claimed']} 元，核实值 {row['actual']} 元"
    if all(k in row for k in ("relation", "other_key", "actual", "other_actual")):
        other = LABELS[row["other_key"]]
        return (
            text
            + f"。模型称{label}{RELATIONS[row['relation']]}{other}，核实值分别为 {row['actual']} 和 {row['other_actual']} 元"
        )
    return text


def note(field, category, **info):
    ai_diagnostics.update(fact_details=clean_details([{"field": field, "category": category, **info}]))


# 日期和单位由本地创建。资金目录另按原始同日证据重建，不能用模型提供的名字与标签。
_UNITS = {"volume_ratio": "倍", "rsi14": "点", "pct_change_1d": "%", "pct_change_5d": "%", "board_pct": "%"}
_MARKER = re.compile(r"\[fact:([a-z][a-z0-9_]{0,39})\]")
_SUSPECT = re.compile(r"[\[【{]\s*fact\s*[:：]", re.IGNORECASE)
_SLOTS = ("reasons", "risks", "summary", "counterevidence", "change_reason")
GUIDE = (
    "可选引用下方原始证据 ID。在 reasons、summary、risks、counterevidence 和 change_reason 中，"
    "直接用 [fact:price] 这样的标记替代完整的指标名、数值和单位，系统按目录替换。"
    "若使用 fact_refs 列表，每项只能含 field 与 id，须与文内标记完全对应。"
    "不得将行业、全行业或财报现金作为个股主力。锚点 anchors 仍须直接填原始数字，"
    "至少两条不同依据。可写 [fact:price] 高于 [fact:ma20]，仅在确有对应证据且关系成立时使用。"
)


def _iso(day):
    try:
        return isinstance(day, str) and date.fromisoformat(day).isoformat() == day
    except ValueError:
        return False


def clean_catalog(data):
    """仅暂存有引用的价量项，资金与现金流从原始白名单数据再次生成。"""
    checked = {}
    if not isinstance(data, dict):
        return checked
    for key, label in LABELS.items():
        row = data.get(key)
        if not isinstance(row, dict) or not _iso(row.get("day")) or not finite(row.get("value")):
            continue
        unit = _UNITS.get(key, "元")
        subject = "所属行业" if key == "board_pct" else "个股"
        if row.get("subject") != subject or row.get("unit") != unit:
            continue
        checked[key] = {
            "subject": subject,
            "day": row["day"],
            "value": row["value"],
            "label": label,
            "unit": unit,
        }
    return checked


def catalog(snapshot, values):
    from . import flow_sources

    stock = snapshot["stock"]
    day = stock.get("evidence_day") or snapshot.get("as_of")
    bar = (stock.get("indicators") or {}).get("date")
    board = stock.get("board_today") or {}
    data = {}
    for key, value in values.items():
        if key not in LABELS:
            continue
        stamp = day if key in ("price", "main_net_yuan") else board.get("date") if key == "board_pct" else bar
        if not _iso(stamp) or not _iso(day) or stamp > day:
            continue
        if key == "board_pct" and (stamp != day or board.get("industry_day", day) != day):
            continue
        if key == "main_net_yuan" and ((stock.get("fund_flow") or [{}])[-1].get("date") != day):
            continue
        data[key] = {
            "subject": "所属行业" if key == "board_pct" else "个股",
            "day": stamp,
            "unit": _UNITS.get(key, "元"),
            "value": value,
        }
    return {**clean_catalog(data), **flow_sources.catalog(stock), **flow_sources.stock_facts(stock)}


def prompt(items):
    cols = ("subject", "label", "day", "value", "unit", "precision")
    raw = {key: {c: item[c] for c in cols if c in item} for key, item in items.items()}
    return "【同一快照证据目录】日期为指标对应日或财报期末，带符号金额统一用元。" + json.dumps(
        raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _phrase(key, item):
    number = item["value"]
    if key in LABELS:
        separator = " " if item["label"][-1].isdigit() else ""
        return f"{item['label']}{separator}{number}{item['unit']}"
    if not number:
        return f"{item['day']} {item['label']}0元"
    precision = item.get("precision", 1)
    if precision in (100000, 1000000, 10000000):
        digits = {100000: 3, 1000000: 2, 10000000: 1}[precision]
        amount = f"{number / 1e8:+.{digits}f}亿元"
    else:
        amount = f"{number:+}元"
    return f"{item['day']} {item['label']}{amount}"


def _fail(field, category, key=None):
    note(field, category, key=key)
    raise LLMError("证据校验失败，" + FIELDS.get(field, "事实引用") + "的事实引用无效或与原始目录不符")


def bind(d, items, *, recheck=False):
    """标记是整项事实，不是任意数字占位符。重新验证时只接受原来已渲染的同一事实。"""
    from .decision import FactRef

    declared = {(ref.field, ref.id) for ref in d.fact_refs}
    if len(declared) != len(d.fact_refs):
        _fail("fact_refs", "format")
    found = []
    for field in _SLOTS:
        raw = getattr(d, field)
        texts = raw if isinstance(raw, list) else [raw]
        for name, key in declared:
            if field == name and key not in items:
                _fail(field, "unknown", key)
        if recheck:
            for name, key in declared:
                if field == name and not any(_phrase(key, items[key]) in s for s in texts):
                    _fail(field, "mismatch", key)

        def replace(match, field=field):
            key = match[1]
            if key not in items:
                _fail(field, "unknown", key)
            before = match.string[: match.start()].rstrip()
            after = match.string[match.end() :].lstrip()
            day = re.search(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:的|日|，|,)?$", before)
            if day and day[1] != items[key]["day"]:
                _fail(field, "mismatch", key)
            if re.search(
                r"(?:股价|现价|报价|价格|均线|均价|MA\d+|主力|净额|个股|全行业|板块|财报|经营现金|净流入|净流出)[为是：:=]?$",
                before,
                re.IGNORECASE,
            ) or re.match(r"元|亿|万|%|％|倍|手|[0-9]", after):
                _fail(field, "mismatch", key)
            if (field, key) not in found:
                found.append((field, key))
            return _phrase(key, items[key])

        rendered = [_MARKER.sub(replace, s) for s in texts]
        if any(_SUSPECT.search(s) for s in rendered):
            _fail(field, "format")
        setattr(d, field, rendered if isinstance(raw, list) else rendered[0])
    if recheck:
        if found:
            _fail("fact_refs", "mismatch")
        return
    if "fact_refs" in d.model_fields_set and declared != set(found):
        _fail("fact_refs", "mismatch")
    if len(found) > 24:
        _fail("fact_refs", "format")
    d.fact_refs = [FactRef(field=field, id=key) for field, key in found]


def rendered(refs, items, blocked=()):
    records = []
    for ref in refs:
        key = ref["id"]
        if ref["field"] in blocked:
            continue
        item = items[key]
        phrase = _phrase(key, item)
        text = f"{item['day']} {item['subject']} · {phrase}" if key in LABELS else phrase
        records.append({"field": ref["field"], "id": key, "text": text})
    return records


def audit_refs(snapshot, price):
    """详情页只读本地原始快照，忽略记录中的自由文本和所有额外值。"""
    from . import decision

    if not isinstance(snapshot, dict) or not finite(price) or price <= 0:
        return []
    try:
        stock = snapshot["stock"]
        items = catalog(snapshot, decision.anchors(stock, price))
        refs = snapshot["audit"].get("fact_refs")
        if not isinstance(refs, list):
            return []
        safe = [
            {"field": r["field"], "id": r["id"]}
            for r in refs[:24]
            if isinstance(r, dict)
            and r.get("field") in _SLOTS
            and isinstance(r.get("id"), str)
            and r["id"] in items
        ]
        return rendered(safe, items)
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError):
        return []


def with_tools(snapshot, trace):
    """只承认本次实际返回且通过检查的工具条目，重复的不同精度事实再由来源模块交叉核对。"""
    from . import ai_tool_facts, flow_sources

    stock = dict(snapshot["stock"])
    stock.pop("tool_flows", None)
    facts = ai_tool_facts.extract(stock, trace)
    if facts:
        stock["tool_flows"] = facts
    return flow_sources.with_sources({**snapshot, "stock": stock})
