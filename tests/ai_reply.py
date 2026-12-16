"""离线模型替身。明确引用传入快照的两个数值。"""

import json


def reply(decision="hold", confidence=0.6, **fields):
    payload = dict(
        decision=decision,
        confidence=confidence,
        reasons=["报价1290.88仍在MA20下方", "MA20为1305.17，趋势未确认"],
        anchors={"price": 1290.88, "ma20": 1305.17},
        risks=["支撑位失守后波动放大"],
        summary="跟踪均线附近的收盘表现",
        counterevidence="低位存在修复可能，不能排除放量反转",
        outlook={"1": "unclear", "5": "down", "20": "unclear"},
        invalid_if={"kind": "close_below", "price": 1250},
    )
    if decision == "buy":
        payload.update(
            suggested_position=0.2,
            holding_period="short",
            entry={"kind": "close_above", "price": 1305, "valid_days": 4},
        )
    return json.dumps({**payload, **fields}, ensure_ascii=False)


def plan_reply(decision="hold", confidence=0.6, *, relation="price_lt_ma20", second="price", **fields):
    payload = dict(
        decision=decision, confidence=confidence,
        reasons=[{"facts": [relation], "view": "V10"}, {"facts": [second], "view": "V23"}],
        risks=[{"facts": ["ma20"], "view": "V15"}],
        watch="W1",
        counterevidence={"facts": ["price"], "view": "V2"},
        outlook={"1": "unclear", "5": "down", "20": "unclear"},
        invalid_if={"kind": "close_below", "price": 1250},
    )
    if decision == "buy":
        payload.update(suggested_position=0.2, holding_period="short",
                       entry={"kind": "close_above", "price": 1305, "valid_days": 4})
    return json.dumps({**payload, **fields}, ensure_ascii=False)


def replay_text(monkeypatch, snap, text, version="v1"):
    """直接复核留存的旧协议文本，覆盖旧资料、旧草稿和展示。线上入口不接受此协议。"""
    from stock_monitor import ai_contract, ai_diagnostics, ai_facts, analyzer, decision

    def replay():
        snapshot = analyzer._live_snapshot(snap)
        stock = snapshot["stock"] = ai_facts.with_tools(snapshot, [])
        price = stock["spot"]["price"]
        values = decision.anchors(stock, price)
        day = stock["evidence_day"]
        cfg = analyzer.llm_config()
        result, kind = ai_contract.checked(text, snapshot, values, [], version, cfg, asof=day,
                                           quote_time=day, prompt_hash=analyzer.prompt_hash(version))
        data = result.model_dump()
        details = []
        issues = decision.isolate_unverified_flows(data, stock, details=details)
        ai_diagnostics.update(flow_details=details)
        refs = data.pop("fact_refs")
        audit = {"quality": "partial" if issues else "verified", "flow_issues": issues, "flow_details": details,
                 "previous": snapshot.pop("previous", None), "asof": day, "quote_time": day,
                 "confidence_format": kind, "model": "offline", "normalizations": [], "missing": [],
                 "fact_refs": ai_facts.rendered(refs, ai_facts.catalog(snapshot, values), issues)}
        for key in ("outlook", "anchors", "invalid_if", "entry", "counterevidence", "change_reason"):
            audit[key] = data.pop(key)
        return dict(**data, price_at_decision=price, symbol=stock["symbol"], name=stock["name"],
                    strategy_version=version, industry=stock.get("industry", ""),
                    snapshot={**snapshot, "audit": audit, "tool_calls": []})

    return ai_diagnostics.collect(replay)
