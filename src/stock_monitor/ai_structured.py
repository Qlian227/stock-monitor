"""研判与盘中计划共用的单次结构化提交，拒绝多次提交、额外正文和截断响应。"""

import json

from . import ai_contract, ai_diagnostics, ai_submission, analyzer


class Rejected(Exception):
    """仅使用程序定义的类别，拒绝持久化模型返回的异常值。"""

    def __init__(self, code, field="", rule=""):
        super().__init__(code)
        self.field = field
        self.rule = rule


def request(cfg, usage, name, schema, system, data):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    secret = cfg["api_key"]
    if secret and secret in body:
        raise Rejected("unsafe")
    params = dict(cfg, single_attempt=True)
    params["base_url"] = analyzer.normalize_base_url(cfg["base_url"])
    payload = {
        "model": cfg["model"],
        "temperature": 0.0,
    }
    strict = cfg.get("mode") == "strict_tool"
    if strict:
        endpoint = analyzer.strict_endpoint(params)
        if not endpoint:
            raise Rejected("configuration")
        params["base_url"] = endpoint
        decline = ai_submission._function(
            "insufficient", "证据不足，暂缓研判。", ai_submission._closed()
        )
        payload["tools"] = [
            ai_submission._function(name, "只提交本阶段结果，不加正文。", schema),
            decline,
        ]
        payload["tool_choice"] = "auto"
        system += f"仅调用一次 {name} 工具提交。证据不足时只调用 insufficient。"
    else:
        if cfg.get("mode") == "json_schema":
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": name,
                    "strict": True,
                    "schema": ai_submission._closed(
                        result={"anyOf": [schema, ai_submission._enum("insufficient")]}
                    ),
                },
            }
            system += "只返回 JSON 对象，用 result 承载本阶段的结果。证据不足时 result 为字符串 insufficient。"
        elif cfg.get("mode") in ("off", "json_object"):
            if cfg.get("mode") == "json_object":
                params["response_format"] = {"type": "json_object"}
            system += (
                '只返回符合下列结构的单个 JSON 对象，证据不足返回 {"insufficient":true}。'
                + json.dumps(schema)
            )
        else:
            raise Rejected("configuration")
    payload["messages"] = [
        {"role": "system", "content": system},
        {"role": "user", "content": body},
    ]
    usage["calls"] += 1
    reply = analyzer._post_chat(params, payload)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = (reply.get("usage") or {}).get(key)
        if type(value) is int and 0 <= value <= 100000000:
            usage[key] = usage.get(key, 0) + value
    ai_diagnostics.response(reply, tools=strict, strict=True)
    if len(reply["choices"]) != 1:
        raise Rejected("shape")
    message = reply["choices"][0]["message"]
    raw = message.get("content")
    if strict:
        calls = ai_submission._calls(message)
        if len(calls) != 1 or raw not in ("", None):
            raise Rejected("shape")
        fn = calls[0]["function"]
        if fn["name"] == "insufficient" and not ai_contract._object(
            fn["arguments"], patch=True
        ):
            raise Rejected("insufficient")
        if fn["name"] != name:
            raise Rejected("shape")
        raw = fn["arguments"]
    if not isinstance(raw, str) or len(raw) > 10000 or secret and secret in raw:
        raise Rejected("unsafe")
    result = ai_contract._object(raw, patch=True)
    if cfg.get("mode") == "json_schema":
        if set(result) != {"result"}:
            raise Rejected("shape")
        result = result["result"]
        if result == "insufficient":
            raise Rejected("insufficient")
        if not isinstance(result, dict):
            raise Rejected("shape")
    if result == {"insufficient": True}:
        raise Rejected("insufficient")
    return result
