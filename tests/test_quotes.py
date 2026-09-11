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


class TestSecidOf:
    """市场前缀路由：沪 5/6/9（含 ETF），深 0/1/2/3，北交 4/8。"""

    def test_sh_stock_and_etf(self):
        assert em.secid_of("600519") == "1.600519"
        assert em.secid_of("562590") == "1.562590"  # 沪市 ETF（回归：曾错归深市取不到行情）
        assert em.secid_of("900901") == "1.900901"  # 沪市 B 股

    def test_sz_and_bj(self):
        assert em.secid_of("000858") == "0.000858"
        assert em.secid_of("300750") == "0.300750"
        assert em.secid_of("159915") == "0.159915"  # 深市 ETF
        assert em.secid_of("831010") == "0.831010"  # 北交所

    def test_prefixed_input(self):
        assert em.secid_of("sh600519") == "1.600519"
        assert em.secid_of("SZ159915") == "0.159915"
