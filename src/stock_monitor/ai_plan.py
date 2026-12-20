"""结构化研判。只允许模型选择证据并解释其权重，程序生成全部可核验事实。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import (
    ai_changes,
    ai_contract,
    ai_diagnostics,
    ai_facts,
    decision,
    research_evidence,
)
from .decision import Boundary, Decision, Entry, LLMError
from .research_views import (
    VIEW_LABELS,
    VIEWS,
    WATCH_LABELS,
    WATCHES,
    WHY_LABELS,
    WHYS,
    View,
    Watch,
    Why,
    supports_topic,
)

Side = Literal["buy", "hold", "avoid"]
EvidenceID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Point(StrictModel):
    facts: list[EvidenceID] = Field(min_length=1, max_length=3)
    view: View


class Change(StrictModel):
    previous: Side
    current: Side
    basis: EvidenceID
    why: Why


GROUP_LIMITS = {"reasons": (2, 5), "risks": (1, 4)}


def _group(name):
    minimum, maximum = GROUP_LIMITS[name]
    return Field(min_length=minimum, max_length=maximum)


class Plan(StrictModel):
    decision: Side
    confidence: float = Field(ge=0, le=1)
    reasons: list[Point] = _group("reasons")
    risks: list[Point] = _group("risks")
    watch: Watch
    counterevidence: Point
    change_reason: Change | None = None
    outlook: dict[str, Literal["up", "down", "unclear"]]
    invalid_if: Boundary
    suggested_position: float | None = Field(default=None, gt=0, le=1)
    holding_period: Literal["short", "mid"] | None = None
    holder_action: Literal["", "hold", "reduce", "exit"] = ""
    entry: Entry | None = None


class _Incomplete(Plan):
    confidence: None = None


def _reject(field, category, reason):
    ai_facts.note(field, category)
    raise LLMError("证据校验失败，" + ai_facts.FIELDS[field] + reason)


def _compose(plan, snapshot, values, trace, version, gaps):
    items, claims = research_evidence.build(snapshot, values)
    refs, used, anchors = {}, [], {}
    reason_groups = []
    previous = (snapshot.get("previous") or {}).get("decision")
    changed = bool(previous and previous != plan.decision)

    def cite(field, index, ident):
        if ident not in claims:
            _reject(field, "unknown", "引用不存在或方向不符的证据")
        claim = claims[ident]
        for key in claim.keys:
            refs[field, key] = {"field": field, "id": key}
            if field in ("reasons", "change_reason") and key in values:
                anchors[key] = items[key]["value"]
        row = {
            "field": field,
            "index": index,
            "id": ident,
            "keys": list(claim.keys),
            "relation": claim.relation,
            "days": [items[k]["day"] for k in claim.keys],
        }
        if claim.previous_price is not None:
            row["previous_price"] = claim.previous_price
        used.append(row)
        return claim

    def render(field, point, index=0):
        if len(set(point.facts)) != len(point.facts):
            _reject(field, "duplicate", "重复引用同一证据")
        # 论点次序有权重。组内只表达一个集合，所有协议按同一规则展示。
        evidence = [cite(field, index, ident) for ident in sorted(point.facts)]
        keys = frozenset(k for claim in evidence for k in claim.keys)
        if not supports_topic(point.view, keys):
            _reject(field, "mismatch", "缺少与观点匹配的证据")
        if field == "reasons":
            reason_groups.append(keys)
        return (
            research_evidence.describe(evidence)
            + "。"
            + VIEWS[VIEW_LABELS[point.view]]
            + "。"
        )

    reasons = [render("reasons", p, i) for i, p in enumerate(plan.reasons)]
    if len(set(reason_groups)) < 2 or len({p.view for p in plan.reasons}) < 2:
        _reject("reasons", "duplicate", "重复引用同一证据")
    if len(anchors) < 2:
        _reject("anchors", "mismatch", "未在依据中引用两项已核实的数值")
    risks = [render("risks", p, i) for i, p in enumerate(plan.risks)]
    counter = render("counterevidence", plan.counterevidence)
    first = plan.reasons[0]
    if plan.counterevidence.view == first.view and set(plan.counterevidence.facts) == set(first.facts):
        _reject("counterevidence", "duplicate", "重复引用同一证据")
    counter += "综合权衡后更看重首条依据所支持的情景。"
    summary = ai_changes.label(plan.decision) + "。" + reasons[0] + WATCHES[WATCH_LABELS[plan.watch]] + "。"
    change = plan.change_reason
    explanation = ""
    if change:
        if not changed or (change.previous, change.current) != (
            previous,
            plan.decision,
        ):
            ai_diagnostics.update(change_status="contradiction")
            _reject("change_reason", "mismatch", "与前后判断不符")
        basis = cite("change_reason", 0, change.basis)
        if basis.relation not in ("gt", "lt", "eq") or basis.keys[0] != "price":
            ai_diagnostics.update(change_status="vague")
            _reject("change_reason", "relation", "缺少可验证的价格比较")
        why_label = WHY_LABELS[change.why]
        why = WHYS[why_label]
        upward = plan.decision == "buy" or previous == "avoid"
        bullish = why_label in ("趋势权重上升", "修复机会增加", "风险收益改善")
        if (why_label == "等待确认" and plan.decision != "hold") or (
            why_label != "等待确认" and upward != bullish
        ):
            ai_diagnostics.update(change_status="contradiction")
            _reject("change_reason", "mismatch", "与前后判断不符")
        explanation = f"由{ai_changes.label(previous)}调整为{ai_changes.label(plan.decision)}。{basis.text}。{why}。"
        ai_diagnostics.update(change_status="valid")
    elif changed:
        if gaps is None:
            raise LLMError("证据校验失败，未说明结论变化的依据")
        gaps.append("change_reason")
    if plan.decision != "buy" and any(
        item is not None
        for item in (plan.entry, plan.suggested_position, plan.holding_period)
    ):
        raise LLMError("证据校验失败，非买入判断包含入场条件或仓位")
    if not snapshot["stock"].get("holding") and plan.holder_action:
        raise LLMError("证据校验失败，空仓却给出了持仓动作")
    if len(refs) > 24:
        _reject("fact_refs", "format", "超过证据引用上限")
    payload = plan.model_dump(
        exclude={"reasons", "risks", "watch", "counterevidence", "change_reason"}
    )
    cls = ai_contract._Incomplete if plan.confidence is None else Decision
    result = ai_contract._validate(
        cls,
        dict(
            **payload,
            reasons=reasons,
            risks=risks,
            summary=summary,
            counterevidence=counter,
            change_reason=explanation,
            anchors=anchors,
            fact_refs=list(refs.values()),
        ),
    )
    decision.validate_common(result, snapshot, values, trace, version)
    if (
        version == "trend"
        and plan.decision == "buy"
        and not any(
            field == "reasons" and key.startswith("operating_") for field, key in refs
        )
    ):
        raise LLMError("证据不足，趋势买入缺少可核验财务资料")
    return result, used, items


def checked(
    text, snapshot, values, trace, version, cfg, *, asof, quote_time, prompt_hash
):
    secret = cfg.get("api_key")
    if secret and len(secret) >= 6 and isinstance(text, str) and secret in text:
        raise LLMError("证据校验失败，模型回复含敏感内容，已拒绝保存")
    raw = ai_contract._object(text, patch=True)
    if cfg.get("strict_submission"):
        from . import ai_submission

        _, catalog = research_evidence.build(snapshot, values)
        raw = ai_submission.decode(raw, catalog, snapshot)
    ai_diagnostics.fields(raw, snapshot.get("previous"), structured=True)
    if raw.get("decision") == "insufficient":
        raise LLMError("证据不足，模型暂不判断，未纳入复盘")
    live = "as_of" not in snapshot
    kind, issue = ai_contract._confidence(raw)
    if kind != "number":
        issue = issue or "confidence 使用了字符串，必须提供 0 到 1 的 JSON 数字"
        if not live:
            raise LLMError("证据校验失败，" + issue)
        raw.pop("confidence", None)
    plan = ai_contract._validate(_Incomplete if issue else Plan, raw, structured=True)
    ai_diagnostics.update(stage="validate")
    gaps = ["confidence"] if issue else []
    result, used, items = _compose(
        plan, snapshot, values, trace, version, gaps if live else None
    )
    if gaps:
        ai_contract.keep_draft(
            result,
            items,
            snapshot,
            values,
            trace,
            version,
            cfg,
            asof,
            quote_time,
            prompt_hash,
            gaps,
            issue,
            [],
            plan=plan.model_dump(exclude=set(gaps)),
        )
    return result, {
        "claims": used,
        "views": [VIEW_LABELS[p.view] for p in plan.reasons],
        "risk_views": [VIEW_LABELS[p.view] for p in plan.risks],
        "counter_view": VIEW_LABELS[plan.counterevidence.view],
        "watch": WATCH_LABELS[plan.watch],
        "watch_id": plan.watch,
        "why": WHY_LABELS[plan.change_reason.why] if plan.change_reason else None,
    }


def restore_snapshot(draft):
    c = draft["context"]
    table = ai_facts.clean_catalog(c["fact_catalog"])
    if any(
        row["value"] != draft["values"].get(key) or row["day"] > draft["asof"]
        for key, row in table.items()
    ):
        raise LLMError("修复未通过，原始事实与锚点不符")
    dates = {
        row["day"]
        for key, row in table.items()
        if key not in ("price", "board_pct", "main_net_yuan")
    }
    if len(dates) > 1 or table.get("price", {}).get("day") != draft["asof"]:
        raise LLMError("修复未通过，原始报价或指标日期不符")
    stock = ai_contract._pick(
        c, ("holding", "flow_summary", "fund_flow", "board_today", "flow_sources")
    )
    stock.update(
        evidence_day=draft["asof"],
        symbol=draft["symbol"],
        indicators={"date": next(iter(dates), None)},
    )
    if "board_pct" in table:
        stock["board_today"] = {"date": table["board_pct"]["day"]}
    return {
        "stock": stock,
        "previous": draft["previous"],
        "pulse": {"sentiment": ai_contract._pick(c, ("limit_up", "breadth"))},
    }


def repair(draft, patch):
    if set(patch).intersection(draft["plan"]):
        raise LLMError("修复不能改变原判断")
    plan = ai_contract._validate(Plan, {**draft["plan"], **patch}, structured=True)
    trace = [
        {"name": "get_fundamental_snapshot", "ok": draft["context"]["fundamental"]}
    ]
    result, _, _ = _compose(
        plan, restore_snapshot(draft), draft["values"], trace, draft["version"], None
    )
    original = draft["decision"]
    data = result.model_dump()
    refs = [r for r in data["fact_refs"] if r["field"] not in patch]
    if (
        refs != original["fact_refs"]
        or any(data["anchors"].get(k) != v for k, v in original["anchors"].items())
        or any(
            data[k] != v
            for k, v in original.items()
            if k not in ("fact_refs", "anchors")
        )
    ):
        raise LLMError("修复不能改变原判断")
    return ai_contract._pick(data, draft["fields"])
