"""按当时快照显示核对结果，不使用当前行情、持仓或外部接口。"""

import math
from decimal import ROUND_HALF_UP, Decimal

from .. import ai_facts, decision, flow_sources, retained_flows
from .. import ai_quality as aq
from ..flow_checks import Evidence

FIELDS = {
    **aq.FLOW_FIELDS,
    **aq._FIELDS,
    "decision": "结论",
    "invalid_if": "失效条件",
    "outlook": "分期方向",
    "anchors": "数值证据",
    "watch": "观察重点",
    "entry": "入场条件",
    "suggested_position": "仓位",
    "holding_period": "期限",
    "holder_action": "持仓应对",
}
TYPE = {
    "missing": "未提供",
    "null": "空值",
    "number": "数字",
    "string": "字符串",
    "boolean": "布尔值",
    "array": "数组",
    "object": "对象",
}
STAGE = {
    "prepare": "准备资料",
    "request": "请求模型",
    "parse": "解析回复",
    "validate": "证据核验",
    "flow": "资金核对",
    "complete": "处理完成",
}
FINISH = {
    "stop": "正常结束",
    "length": "达到长度限制",
    "content_filter": "被过滤",
    "tool_calls": "请求工具",
    "missing": "未提供",
    "refusal": "模型拒答",
    "other": "异常结束",
}


def daily(stock):
    if not isinstance(stock, dict) or not stock.get("fund_flow"):
        return [], ""
    try:
        ev = Evidence(stock)
        rows = []
        for day in ev.days:
            value = ev.rows.get(day, {}).get("main_net")
            source = ev.rows.get(day, {}).get("source")
            if source not in ("东财历史资金流", "东财资金流", "东财行情快照 f62"):
                source = "未标注来源"
            rows.append(
                (
                    day,
                    source,
                    f"{value:+,}" if type(value) in (int, float) and math.isfinite(value) else "缺失",
                )
            )
        return rows, decision.flow_fact(stock)
    except (TypeError, AttributeError, ValueError, OverflowError):
        return [], ""


def _amounts(snap, details):
    """对照当时留存的分项。同额或近似只能提示排查口径，不能恢复被删原句。"""
    try:
        if snap.get("tool_calls"):
            facts = ai_facts.with_tools(snap, snap["tool_calls"])["flow_sources"]
        else:
            facts = flow_sources.with_sources(snap)["flow_sources"]
    except (KeyError, TypeError, AttributeError, ValueError, ArithmeticError):
        return []
    groups = []
    for key, item in facts.items():
        if key == "industry_net":
            source = "所属行业行情"
        elif key == "market_net":
            source = "行业行情汇总"
        elif key.startswith("operating_"):
            source = "财报期末 · 累计口径"
        elif key.startswith("lhb_"):
            source = "龙虎榜 · 单条披露"
        elif key == "southbound":
            source = "南向资金 · 当日"
        elif key.startswith(("top_", "bottom_")):
            source = "行业资金榜"
        else:
            continue
        # 榜单金额按亿元保留两位，经营现金按原快照中的三位精度。
        precision = Decimal({100000: "0.001", 10000000: "0.1"}.get(item.get("precision"), "0.01"))
        value = Decimal(str(item["value"])) / 100000000
        amount = value.quantize(precision, ROUND_HALF_UP)
        matched = []
        for detail in details:
            reported = detail.get("reported_amount")
            if (
                not reported
                or detail.get("end_date", item["day"]) != item["day"]
                or not detail["claim"].startswith(("主力", "其他主体"))
            ):
                continue
            if amount and (Decimal(str(reported)) / 100000000).quantize(precision, ROUND_HALF_UP) == amount:
                matched.append(FIELDS[detail["field"]])
        if key.startswith(("top_", "bottom_")) and not matched:
            continue
        groups.append(
            {
                "day": item["day"],
                "name": item["label"],
                "amount": f"{amount:+f} 亿元" if amount or not value else f"{item['value']:+,} 元",
                "source": source,
                "matches": "、".join(dict.fromkeys(matched)),
            }
        )
    return sorted(groups, key=lambda g: not g["matches"])


def view(analysis, quality):
    snap = (analysis or {}).get("snapshot") or {}
    audit = snap.get("audit") or {}
    diag = (quality or {}).get("diagnostics") or aq.clean_diagnostics(audit.get("diagnostics"))
    details = diag.get("flow_details") or aq.flow_details(audit.get("flow_details"))
    fields = [FIELDS[k] for k in (audit.get("flow_issues") or []) if k in aq.FLOW_FIELDS]
    rows, fact = daily(snap.get("stock"))
    check = []
    if diag:
        for k, title, labels in (
            ("stage", "处理阶段", STAGE),
            ("finish_reason", "模型结束状态", FINISH),
            (
                "response_format",
                "输出方式",
                {"json_object": "JSON 对象", "json_schema": "JSON Schema", "strict_tool": "严格工具提交（Beta）", "off": "兼容模式"},
            ),
        ):
            if diag.get(k) in labels:
                check.append((title, labels[diag[k]]))
        if "confidence_type" in diag:
            result = {**aq.CONFIDENCE, "valid": "格式合规"}.get(diag.get("confidence_status"), "未核实")
            check.append(("置信度", TYPE[diag["confidence_type"]] + " · " + result))
        if diag.get("changed"):
            check.append(
                (
                    "结论有变化",
                    {**aq.CHANGE, "valid": "变化依据通过核验"}.get(diag.get("change_status"), "依据尚未核实"),
                )
            )
        if diag.get("missing_fields"):
            check.append(("缺少字段", "、".join(FIELDS.get(k, "其他必填项") for k in diag["missing_fields"])))
        for k, title in (
            ("calls", "模型请求次数"),
            ("submissions", "其中正式提交请求"),
            ("elapsed_ms", "分析耗时（毫秒）"),
            ("tool_calls", "工具调用"),
            ("tool_errors", "工具未取得结果"),
            ("prompt_tokens", "已报告输入 Token"),
            ("completion_tokens", "已报告输出 Token"),
            ("total_tokens", "已报告总 Token"),
            ("prompt_hash", "模板指纹"),
        ):
            if k in diag:
                check.append((title, diag[k]))
    stock = snap.get("stock") or {}
    reuse = retained_flows.note(stock)
    reference = retained_flows.reference(analysis) if not reuse and len(rows) < 5 else None
    facts = ai_facts.clean_details(diag.get("fact_details"))
    references = []
    if audit.get("fact_refs"):
        references = ai_facts.audit_refs(snap, (analysis or {}).get("price_at_decision"))
    return {
        "fact_errors": [ai_facts.describe(item) for item in facts],
        "price_unknown": not facts and aq.previous_price_issue((quality or {}).get("reason")),
        "references": references,
        "amounts": _amounts(snap, details) if details or audit.get("flow_issues") else [],
        "continuity": not details or all((i.get("days") or 0) > 1 for i in details),
        "reference": reference,
        "reuse": reuse,
        "source_id": stock["flow_reuse"]["analysis_id"] if reuse else None,
        "rows": rows,
        "fact": fact,
        "fields": fields,
        "details": details,
        "labels": FIELDS,
        "check": check,
        "pending": (analysis or {}).get("decision") == "pending"
        or (quality or {}).get("status") == "partial",
    }
