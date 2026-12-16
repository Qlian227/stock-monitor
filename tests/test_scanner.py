"""全市场风格条件、风险提示及模型取样。合成数据，不访问外网。"""
import pytest

from stock_monitor import cache, scanner
from stock_monitor.datasource import listings
from stock_monitor.scanner import market_scan


def row(symbol, name, price=10.0, pct=5.0, turnover=10.0, vr=3.0, main=5e7,
        pct60=None, pct5=None, pe=None, industry="电子"):
    return {"f2": price, "f3": pct, "f8": turnover, "f10": vr, "f12": symbol, "f14": name,
            "f24": pct60, "f62": main, "f100": industry, "f109": pct5, "f115": pe}


@pytest.fixture
def feed(monkeypatch):
    """所有风格使用同一份已校验行情。"""

    def _feed(rows):
        cache._cache.clear()

        monkeypatch.setattr(listings, "market_snapshot", lambda: {
            "rows": rows, "date": "2026-12-11", "requested": len(rows), "fetched": "15:10"
        })

    return _feed


def styles_by_key(scan):
    return {st["style"]: st for st in scan["styles"]}


class TestStylePools:
    def test_momentum_filters_and_evidence(self, feed):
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
        assert c["pct_change"] == 5 and c["volume_ratio"] == 3
        assert c["main_net"] == 5e7 and c["turnover"] == 10 and c["industry"] == "电子"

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
        assert cands[0]["pct_60d"] == 25 and cands[0]["pe"] == 30

    def test_reversal_filters(self, feed):
        feed([
            row("000001", "深跌止跌A", pct=1.0, vr=1.5, main=2e7, pct60=-20.0, pct5=-15.0, pe=25.0),
            row("000002", "续跌B", pct=-3.5, vr=1.5, main=2e7, pct60=-20.0, pct5=-15.0, pe=25.0),  # 未止跌
            row("000003", "浅跌C", pct=1.0, vr=1.5, main=2e7, pct60=-5.0, pct5=-6.0, pe=25.0),     # 跌幅不足
        ])
        scan = market_scan()
        cands = styles_by_key(scan)["reversal"]["candidates"]
        assert [c["symbol"] for c in cands] == ["000001"]
        assert cands[0]["pct_5d"] == -15 and cands[0]["pct_change"] == 1

    def test_st_and_low_price_excluded(self, feed):
        feed([
            row("300009", "ST整理", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("300010", "退市股", pct=5.0, vr=3.0, turnover=10.0, main=5e7),
            row("300011", "低价股", price=2.0, pct=5.0, vr=3.0, turnover=10.0, main=5e7),
        ])
        scan = market_scan()
        assert styles_by_key(scan)["momentum"]["candidates"] == []


class TestObservations:
    def test_risk_pool_reports_observable_facts(self, feed):
        feed([
            row("400001", "ST风险", pct=4.9, vr=2.0, turnover=10.0, main=5e7),
            row("400002", "涨停封死", pct=10.0, vr=3.0, turnover=10.0, main=5e7),
            row("400003", "放量出货", pct=5.0, vr=3.0, turnover=10.0, main=-6e7),
            row("400004", "深跌续跌", pct=-4.0, vr=3.0, turnover=10.0, main=5e7, pct5=-15.0),
        ])
        scan = market_scan()
        risk = {c["symbol"]: c["risk"] for c in scan["risk_pool"]}
        assert set(risk) == {"400001", "400002", "400003", "400004"}
        assert "ST" in risk["400001"]
        assert "涨幅" in risk["400002"] and "涨停" not in risk["400002"]
        assert "净流出 0.60 亿" in risk["400003"] and "出货" not in risk["400003"]
        assert "5 日 -15.00%" in risk["400004"]

    def test_watch_pool_active_but_no_style(self, feed):
        feed([row("500001", "活跃观望", pct=5.0, vr=1.5, turnover=10.0, main=3e7, pct60=5.0, pct5=-6.0, pe=30.0)])
        scan = market_scan()
        assert [c["symbol"] for c in scan["watch_pool"]] == ["500001"]
        assert scan["watch_count"] == 1 and scan["matched"] == 0

    def test_candidates_not_in_watch(self, feed):
        feed([row("300001", "强势放量A", pct=5.0, vr=3.0, turnover=10.0, main=5e7)])
        scan = market_scan()
        assert scan["matched"] == 1
        assert scan["watch_pool"] == []


class TestAnalyzeTop:
    def test_style_uses_own_strategy(self, feed, tmp_db, monkeypatch):
        from stock_monitor import analyzer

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
        from stock_monitor.scanner import analyze_top
        result = analyze_top(3)
        assert result["analyzed"] == 3
        versions = {sym: ver for sym, ver in captured}
        assert versions["300001"] == "momentum"
        assert versions["600001"] == "trend"
        assert versions["000001"] == "reversal"

    def test_multiple_styles_call_model_once_per_stock(self, feed, tmp_db, monkeypatch):
        from stock_monitor import analyzer

        feed([
            row("000001", "多风格", pct=4, vr=3, pct60=30, pct5=-12, pe=18),
            row("000002", "动量", pct=6, vr=2),
            row("000003", "趋势", pct=1, vr=1, pct60=19, pe=18),
            row("000004", "止跌", pct=0, vr=1.5, pct5=-12),
        ])
        scan = market_scan()
        assert scan["matched"] == 4 and sum(len(s["candidates"]) for s in scan["styles"]) == 6
        calls = []

        def fake(symbol, strategy_version):
            calls.append((symbol, strategy_version))
            return {"id": len(calls), "name": symbol, "decision": "hold", "confidence": .5}

        monkeypatch.setattr(analyzer, "analyze", fake)
        result = scanner.analyze_top(4)
        assert result["analyzed"] == 4 and result["errors"] == 0
        assert calls == [("000001", "momentum"), ("000002", "momentum"),
                         ("000003", "trend"), ("000004", "reversal")]


def test_full_universe_before_ranking_and_risk_sampling(feed):
    # 旧版先取涨幅榜前 200，只会看到不能命中的大涨股，也会漏掉连续下跌样本。
    feed([row(str(600000 + i), "样本", pct=10, vr=1) for i in range(230)] + [
        row("300002", "命中", pct=4, vr=2),
        row("300003", "活跃", pct=2, vr=1.1),
        row("300004", "深跌续跌", pct=-4, pct5=-13),
        row("300005", "多日急跌", pct=0, pct5=-12, vr=1.2),
    ])
    result = market_scan()
    assert result["pool_size"] == 234
    assert [c["symbol"] for c in styles_by_key(result)["momentum"]["candidates"]] == ["300002"]
    assert [c["symbol"] for c in styles_by_key(result)["reversal"]["candidates"]] == ["300005"]
    assert [c["symbol"] for c in result["watch_pool"]] == ["300003"]
    assert len(result["risk_pool"]) == 12 and result["risk_count"] == 231
    assert any(c["symbol"] == "300004" for c in result["risk_pool"])


def test_missing_fields_and_non_finite_quotes(feed):
    feed([
        row("600001", "缺换手", turnover=None),
        row("600002", "缺量比", vr="-"),
        row("600003", "空价格", price=None),
        row("600004", "坏价格", price=float("nan")),
        row("600005", "主力", main=float("inf")),
        row("600006", "缺必要项", vr=1, pct60=32, pe=float("nan")),
        row("600007", "空涨幅", pct=None),
        row("600008", "无报价", price=0),
        row("600009", "合格", turnover=3, pct=3, vr=2, price=3),
        row("无效代码", "无效"),
    ])
    result = market_scan()
    assert result["pool_size"] == 5 and result["matched"] == 1
    assert [c["symbol"] for c in styles_by_key(result)["momentum"]["candidates"]] == ["600009"]
    assert not styles_by_key(result)["trend"]["candidates"]


def test_pages_scope_and_search_are_read_only(feed):
    feed([row(str(600000 + i), f"公司{i}", vr=2 + i / 100, industry="汽车" if i == 17 else "电子")
          for i in range(45)])
    scan = market_scan()
    values = styles_by_key(scan)["momentum"]["candidates"]
    assert len(values) == 45
    second = scanner.candidate_pages(scan, "momentum", "", 2)
    assert styles_by_key(second)["momentum"]["candidates"] == values[15:30]
    for q in ("公司17", "汽车", "600017"):
        page = scanner.candidate_pages(scan, "", q, 999)
        hits = styles_by_key(page)["momentum"]
        assert hits["page"] == 1 and hits["count"] == 1 and hits["pages"] == 1
        assert [c["symbol"] for c in hits["candidates"]] == ["600017"]
    assert len(styles_by_key(scan)["momentum"]["candidates"]) == 45


def test_paid_action_requires_configuration_and_bounded_count(tmp_db, monkeypatch):
    from fastapi.testclient import TestClient
    from stock_monitor.main import app
    from stock_monitor.web import routes

    client = TestClient(app)
    monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": ""})
    monkeypatch.setattr(routes.jobs, "submit", lambda *a, **kw: pytest.fail("不得发起分析"))
    response = client.post("/scan/analyze", data={"n": 5}, follow_redirects=False)
    assert response.status_code == 303 and "err=" in response.headers["location"]
    for n in (0, 11, -1):
        assert client.post("/scan/analyze", data={"n": n}).status_code == 422
