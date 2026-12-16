"""一次分析的进程内诊断。只采集允许的类型、计数和枚举，不接收提示词或回复文本。"""

import re
import time
from contextvars import ContextVar
from decimal import Decimal

from .decision import LLMError

_ACTIVE = ContextVar("analysis_diagnostics", default=None)
_ALLOWED = {"buy", "hold", "avoid", "insufficient"}
_REQUIRED = (
    "decision",
    "confidence",
    "reasons",
    "risks",
    "anchors",
    "invalid_if",
    "outlook",
    "summary",
    "counterevidence",
)


def update(**fields):
    current = _ACTIVE.get()
    if current is not None:
        current.update(fields)
        if "stage" in fields or "tool_calls" in fields:
            from .analysis_worker import heartbeat

            heartbeat(current)


def collect(fn, *args):
    """在同一线程内隔离调用。子进程只回传处理后的标量与受控字段。"""
    if _ACTIVE.get() is not None:
        return fn(*args)
    start = time.monotonic()
    data = {"stage": "prepare", "calls": 0, "tool_calls": 0, "tool_errors": 0}
    token = _ACTIVE.set(data)
    try:
        result = fn(*args)
        data.update(stage="complete", elapsed_ms=int(1000 * (time.monotonic() - start)))
        result["snapshot"]["audit"]["diagnostics"] = data
        return result
    except Exception as exc:
        data["elapsed_ms"] = int(1000 * (time.monotonic() - start))
        if isinstance(exc, LLMError):
            exc.diagnostics = data
            exc.model = data.get("model", "")
            raise
        from .ai_contract import safe_error

        error = safe_error(exc)
        error.diagnostics = data
        error.model = data.get("model", "")
        raise error from None
    finally:
        _ACTIVE.reset(token)


def model_name(cfg):
    model = cfg.get("model", "")
    secret = cfg.get("api_key")
    if (
        not isinstance(model, str)
        or not re.fullmatch(r"[a-zA-Z0-9_./:+@-]{1,128}", model)
        or re.search("sk-|://|secret|token|password", model, re.IGNORECASE)
        or (secret and len(secret) >= 6 and secret in model)
    ):
        return "未标识"
    return model


def before_request():
    data = _ACTIVE.get()
    if data is not None:
        update(stage="request", calls=data["calls"] + 1, finish_reason="missing")


def response(reply, *, tools=False, strict=False):
    """校验结束原因和轮次，模型响应中的其他内容均不得进入诊断。"""
    from .analyzer import LLMServiceError

    data = _ACTIVE.get()
    if data is None and not strict:
        return
    choice = reply["choices"][0]
    message = choice["message"]
    reason = choice.get("finish_reason")
    if message.get("refusal"):
        reason = "refusal"
    elif not reason:
        reason = "missing"
    elif reason not in ("stop", "length", "content_filter", "tool_calls"):
        reason = "other"
    if data is not None:
        data["finish_reason"] = reason
        usage = reply.get("usage")
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                n = usage.get(key)
                if type(n) is int and 0 <= n <= 100_000_000:
                    data[key] = data.get(key, 0) + n
    if reason == "tool_calls" and tools and message.get("tool_calls"):
        return
    if reason != "stop" or message.get("tool_calls"):
        hints = {
            "length": "模型输出达到长度限制，已截断",
            "content_filter": "模型输出被服务商过滤",
            "refusal": "模型拒绝回答",
            "missing": "模型未提供结束状态，无法确认回复完整",
            "tool_calls": "模型在最终结论阶段仍请求工具",
        }
        raise LLMServiceError(hints.get(reason, "模型输出异常结束，未采用本次回复"))


def tool_stats(trace):
    update(tool_calls=len(trace), tool_errors=sum(not x.get("ok") for x in trace))


def kind(raw, key):
    if key not in raw:
        return "missing"
    value = raw[key]
    if value is None:
        return "null"
    return {
        int: "number",
        float: "number",
        Decimal: "number",
        bool: "boolean",
        str: "string",
        list: "array",
        dict: "object",
    }.get(type(value), "object")


def fields(raw, previous, *, structured=False):
    data = _ACTIVE.get()
    if data is None:
        return
    before = (previous or {}).get("decision")
    current = raw.get("decision")
    before = before if isinstance(before, str) and before in _ALLOWED else ""
    current = current if isinstance(current, str) and current in _ALLOWED else ""
    changed = bool(before and current and current != "insufficient" and before != current)
    ct, rt = kind(raw, "confidence"), kind(raw, "change_reason")
    confidence = raw.get("confidence")
    status = {"missing": "missing", "null": "empty"}.get(ct, "invalid")
    if ct == "number":
        if -100 <= confidence <= 100:
            data["confidence_value"] = float(confidence)
        status = (
            "valid" if 0 <= confidence <= 1 and (not confidence or float(confidence) > 0) else "out_of_range"
        )
    elif ct == "string":
        value = confidence.strip()
        if not value:
            status = "empty"
        elif len(value) <= 50 and re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:\s*[%％])?", value):
            status = "percent_string" if value.endswith(("%", "％")) else "decimal_string"
    required = [k for k in _REQUIRED if not structured or k != "anchors"]
    if structured:
        required[required.index("summary")] = "watch"
    if changed:
        required.append("change_reason")
    if current == "buy":
        required.extend(("entry", "suggested_position", "holding_period"))
    data.update(
        confidence_type=ct,
        confidence_status=status,
        change_type=rt,
        previous_decision=before,
        current_decision=current,
        changed=changed,
        missing_fields=[k for k in required if k not in raw],
    )
    if not changed:
        data["change_status"] = "not_required"
    elif rt == "missing":
        data["change_status"] = "missing"
    elif rt == "null" or rt == "string" and not raw["change_reason"].strip():
        data["change_status"] = "empty"
    elif rt != ("object" if structured else "string"):
        data["change_status"] = "wrong_type"
    else:
        data["change_status"] = "unverified"
