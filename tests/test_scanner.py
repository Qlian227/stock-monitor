"""市场扫描分风格粗筛与三档分类测试：合成盘中数据，不触网。"""
import pytest

from stock_monitor import cache
from stock_monitor.datasource import em
from stock_monitor.scanner import market_scan


def row(symbol, name, price=10.0, pct=5.0, turnover=10.0, vr=3.0, main=5e7,
        pct60=None, pct5=None, pe=None, industry="电子"):
    return {"f2": price, "f3": pct, "f8": turnover, "f10": vr, "f12": symbol, "f14": name,
            "f24": pct60, "f62": main, "f100": industry, "f109": pct5, "f115": pe}


@pytest.fixture
def feed(monkeypatch):
    """注入合成行情：第1页有数据、第2页空；板块表含「电子」。"""
    boards = {"电子": {"name": "电子", "pct_change": 2.1, "up_count": 30, "down_count": 10}}

    def _feed(rows):
        cache._cache.clear()
        monkeypatch.setattr(em, "all_boards", lambda: boards)

        def fake_get(path, params):
            if params.get("pn", 1) > 1:
                return {"data": {"total": 5558, "diff": []}}
            return {"data": {"total": 5558, "diff": rows}}

        monkeypatch.setattr(em, "_get", fake_get)

    return _feed


def styles_by_key(scan):
    return {st["style"]: st for st in scan["styles"]}


class TestStylePools:
    def test_momentum_filters_and_reasons(self, feed):
        feed([
            row("300001", "强势放量A", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("300002", "缩量B", pct=5.0, vr=1.0, turnover=10.0, main=5e7),      # 量比不足
            row("300003", "低换手C", pct=5.0, vr=3.0, turnover=1.0, main=5e7),     # 换手不足
            row("300004", "流出D", pct=5.0, vr=3.0, turnover=10.0, main=-1e7),    # 主力流出
        ])
        scan = market_scan()
        cands = styles_by_key(scan)["momentum"]["candidates"]
        assert [c["symbol"] for c in cands] == ["300001"]
        c = cands[0]
        assert c["reasons"][0] == "今日 +5.00%"
        assert c["reasons"][1] == "量比 3.00 放量"
        assert "主力净流入 +0.50亿" in c["reasons"][2]
        assert "板块「电子」今日 +2.10%（30涨/10跌）" in c["reasons"][3]

    def test_trend_filters(self, feed):
        feed([
            row("600001", "白马A", pct=3.0, vr=1.5, main=3e7, pct60=25.0, pct5=4.0, pe=30.0),
            row("600002", "暴跌B", pct=3.0, vr=1.5, main=3e7, pct60=-5.0, pct5=4.0, pe=30.0),   # 60日趋势不足
            row("600003", "急拉C", pct=3.0, vr=1.5, main=3e7, pct60=25.0, pct5=4.0, pe=-5.0),   # 亏损股
            row("600004", "过热D", pct=3.0, vr=5.0, main=3e7, pct60=25.0, pct5=4.0, pe=30.0),   # 量比过热
        ])
        scan = market_scan()
        cands = styles_by_key(scan)["trend"]["candidates"]
        assert [c["symbol"] for c in cands] == ["600001"]
        assert "60日 +25.0% 趋势向上" in cands[0]["reasons"][0]

    def test_reversal_filters(self, feed):
        feed([
            row("000001", "深跌止跌A", pct=1.0, vr=1.5, main=2e7, pct60=-20.0, pct5=-15.0, pe=25.0),
            row("000002", "续跌B", pct=-3.5, vr=1.5, main=2e7, pct60=-20.0, pct5=-15.0, pe=25.0),  # 未止跌
            row("000003", "浅跌C", pct=1.0, vr=1.5, main=2e7, pct60=-5.0, pct5=-6.0, pe=25.0),     # 跌幅不足
        ])
        scan = market_scan()
        cands = styles_by_key(scan)["reversal"]["candidates"]
        assert [c["symbol"] for c in cands] == ["000001"]
        assert "5日 -15.0% 深跌后今日 +1.00% 止跌" in cands[0]["reasons"][0]

    def test_st_and_low_price_excluded(self, feed):
        feed([
            row("300009", "ST整理", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("300010", "退市股", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("300011", "低价股", price=2.0, pct=5.0, vr=3.0, turnover=10.0, main=5e7),
        ])
        scan = market_scan()
        assert styles_by_key(scan)["momentum"]["candidates"] == []


class TestThreeTierClassification:
    def test_avoid_pool_signals(self, feed):
        feed([
            row("400001", "ST风险", pct=4.9, vr=2.0, turnover=10.0, main=5e7),
            row("400002", "涨停封死", pct=10.0, vr=3.0, turnover=10.0, main=5e7),
            row("400003", "放量出货", pct=5.0, vr=3.0, turnover=10.0, main=-6e7),
            row("400004", "深跌续跌", pct=-4.0, vr=3.0, turnover=10.0, main=5e7, pct5=-15.0),
        ])
        scan = market_scan()
        avoid = {c["symbol"]: c["reasons"] for c in scan["avoid_pool"]}
        assert set(avoid) == {"400001", "400002", "400003", "400004"}
        assert avoid["400001"][0] == "ST/退市风险股"
        assert "涨停封死" in avoid["400002"][0]
        assert "放量出货嫌疑" in avoid["400003"][0]
        assert "未见止跌信号" in avoid["400004"][0]

    def test_watch_pool_active_but_no_style(self, feed):
        feed([row("500001", "活跃观望", pct=5.0, vr=1.5, turnover=10.0, main=3e7, pct60=5.0, pct5=-6.0, pe=30.0)])
        scan = market_scan()
        assert [c["symbol"] for c in scan["watch_pool"]] == ["500001"]
        assert any("未达任何风格门槛" in r for r in scan["watch_pool"][0]["reasons"])

    def test_buy_candidates_not_in_watch(self, feed):
        feed([row("300001", "强势放量A", pct=5.0, vr=3.0, turnover=10.0, main=5e7)])
        scan = market_scan()
        assert scan["buy_pool"][0]["symbol"] == "300001"
        assert scan["watch_pool"] == []


class TestAnalyzeTop:
    def test_style_uses_own_strategy(self, feed, tmp_db, monkeypatch):
        from stock_monitor import analyzer
        from stock_monitor.paper import engine

        feed([
            row("300001", "动量股", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("600001", "白马股", pct=3.0, vr=1.5, main=3e7, pct60=25.0, pct5=4.0, pe=30.0),
            row("000001", "反弹股", pct=1.0, vr=1.5, main=2e7, pct60=-20.0, pct5=-15.0, pe=25.0),
        ])
        captured = []

        def fake_analyze(symbol, strategy_version="v1"):
            captured.append((symbol, strategy_version))
            return {"id": len(captured), "symbol": symbol, "name": symbol,
                    "decision": "hold", "confidence": 0.5, "strategy_version": strategy_version}

        monkeypatch.setattr(analyzer, "analyze", fake_analyze)
        monkeypatch.setattr(engine, "handle_decision", lambda rec, **kw: None)
        from stock_monitor.scanner import analyze_top
        result = analyze_top(3)
        assert result["analyzed"] == 3
        versions = {sym: ver for sym, ver in captured}
        assert versions["300001"] == "momentum"
        assert versions["600001"] == "trend"
        assert versions["000001"] == "reversal"
