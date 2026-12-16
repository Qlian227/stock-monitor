"""腾讯 K 线拉取重试：双域名整轮失败后重试一轮（2026-09-13 实测突发失败率约 20%）。"""
import httpx
import pytest

from stock_monitor.datasource import kline


class _Resp:
    def raise_for_status(self):
        pass

    def json(self):
        return {"data": {"sz600001": {"qfqday": [["2026-09-11", 10.0, 9.0, 10.0, 9.0, 1000.0]]}}}


def _patch_sleep(monkeypatch):
    monkeypatch.setattr(kline.time, "sleep", lambda s: None)


def test_retry_after_both_domains_fail_once(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:  # 第一轮两个域名都拒绝
            raise httpx.ConnectError("refused")
        return _Resp()

    monkeypatch.setattr(kline._client, "get", fake_get)
    _patch_sleep(monkeypatch)
    df = kline._tencent("sz600001", 30, "qfq")
    assert calls["n"] == 3 and len(df) == 1


def test_all_attempts_fail_raises(monkeypatch):
    def boom(url, **kw):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(kline._client, "get", boom)
    _patch_sleep(monkeypatch)
    with pytest.raises(ValueError, match="所有域名均失败"):
        kline._tencent("sz600001", 140, "qfq")


def test_first_domain_success_no_retry(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, **kw):
        calls["n"] += 1
        return _Resp()

    monkeypatch.setattr(kline._client, "get", fake_get)
    df = kline._tencent("sz600001", 30, "qfq")
    assert calls["n"] == 1 and len(df) == 1
