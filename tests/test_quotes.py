"""实时行情批量接口测试：mock 东财响应，不触网。"""
from stock_monitor.datasource import em


def test_batch_spot_parses_diff_list(monkeypatch):
    fake = {"data": {"diff": [
        {"f2": 129088, "f3": -141, "f12": "600519", "f14": "贵州茅台", "f59": 2},
        {"f2": 370, "f3": -819, "f12": "002437", "f14": "誉衡药业", "f59": 2},
    ]}}
    monkeypatch.setattr(em, "_get", lambda path, params: fake)
    out = em.batch_spot(["600519", "002437"])
    assert out["600519"]["price"] == 1290.88
    assert out["600519"]["pct_change"] == -1.41
    assert out["002437"]["price"] == 3.7


def test_batch_spot_handles_dict_diff(monkeypatch):
    """东财部分场景 diff 返回 {secid: row} 对象。"""
    fake = {"data": {"diff": {"1.600519": {"f2": 129088, "f3": -141, "f12": "600519", "f14": "贵州茅台", "f59": 2}}}}
    monkeypatch.setattr(em, "_get", lambda path, params: fake)
    out = em.batch_spot(["600519"])
    assert out["600519"]["price"] == 1290.88


def test_batch_spot_empty(monkeypatch):
    monkeypatch.setattr(em, "_get", lambda path, params: {})
    assert em.batch_spot([]) == {}
    assert em.batch_spot(["600519"]) == {}
