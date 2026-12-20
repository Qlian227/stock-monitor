from stock_monitor import analyzer as a


def test_go_routing_and_session(monkeypatch):
    calls = []
    class Reply:
        is_success = True
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}
    def post(url, headers, json, timeout):
        calls.append((url, headers, json))
        return Reply()
    monkeypatch.setattr(a.httpx, "post", post)
    cfg = dict(base_url=a.GO_BASE, api_key="fake", model=a.GO_MODEL, timeout=60)
    assert a.strict_endpoint(cfg) == a.GO_BASE
    assert a.strict_endpoint(dict(cfg, base_url=a.GO_BASE + ".invalid")) is None
    assert a.strict_endpoint(dict(cfg, model="deepseek-flash")) is None
    for c in (cfg, cfg, {**cfg}, dict(cfg,base_url="https://api.deepseek.com")):
        a._post_chat(c, {})
    assert calls[0][0] == a.GO_BASE + "/chat/completions"
    ids = [h.get("x-opencode-session") for _,h,_ in calls]
    assert ids[0] and ids[0] == ids[1] and ids[2] and ids[2] != ids[0]
    assert ids[3] is None
    assert calls[0][1]["User-Agent"].startswith("stock-monitor/")
    assert calls[0][2] == {"reasoning_effort": "high"}
    assert calls[3][2] == {}

