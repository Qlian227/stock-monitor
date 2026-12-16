"""历史回填只使用决策日可见的价格、日历和指数。外部行情和模型用测试替身。"""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.ai_reply import plan_reply as reply

from stock_monitor import analyzer
from stock_monitor import backfill as bf
from stock_monitor.db import get_db, loads


@pytest.fixture
def market(tmp_db, monkeypatch):
    dates = pd.bdate_range("2026-03-02", periods=70).strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({"date": dates, "open": 10., "high": 11., "low": 9., "close": 10., "volume": 1000.})
    monkeypatch.setattr(bf.history, "cutoff", lambda: dates[-1])
    monkeypatch.setattr(bf.history, "panel", lambda *a: (_ for _ in ()).throw(bf.history.HistoryUnavailable("无本地面板")))
    monkeypatch.setattr(bf, "_index_asof_cache", lambda names: {"沪深300": frame.copy()})
    monkeypatch.setattr(bf, "fetch_daily", lambda *a, **kw: frame.copy())
    monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "isolated-test", "model": "offline"})
    monkeypatch.setattr(analyzer, "chat_llm_agentic", lambda *a, **kw: pytest.fail("回填不允许实时工具"))
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: reply(confidence=0.6, relation="price_eq_ma20", invalid_if={"kind":"close_below","price":9}))
    return frame, dates


@pytest.mark.parametrize("count", [-22, -1, 0, 21, True, 1.5])
def test_cost_guard_before_fetch_or_model(market, monkeypatch, count):
    monkeypatch.setattr(bf, "_index_asof_cache", lambda names: pytest.fail("越界参数不应访问行情"))
    with pytest.raises(ValueError):
        bf.run_decisions(["600519"], count, "v1")


def test_reference_chain_anchored_to_day_and_no_future_data(market):
    frame, dates = market
    frame["previous"] = 10.
    frame.loc[35:, ["open", "high", "low", "close", "previous"]] /= 2
    frame.loc[35, "close"] = 5.25
    frame.loc[36:, "high"] = 999
    snap = bf.backfill_snapshot("600519", frame, dates[35], {"恒生指数": frame})
    stock = snap["stock"]
    assert stock["spot"]["date"] == dates[35]
    assert stock["spot"]["price"] == stock["indicators"]["price"] == 5.25
    assert stock["spot"]["prev_close"] == 5
    assert stock["spot"]["pct_change"] == stock["indicators"]["pct_change_1d"] == 5
    assert stock["indicators"]["ma5"] == pytest.approx(5.05)
    assert not snap["market"]["overseas"]
    assert bf.backfill_snapshot("600519", frame.iloc[:36], dates[35], {}) == snap


def test_calendar_independent_of_later_suspension_and_skip_existing(market, monkeypatch):
    frame, dates = market
    df = frame.drop(index=61)
    calls = []
    def fetch(symbol, **kwargs):
        calls.append(symbol)
        return df.copy()
    monkeypatch.setattr(bf, "fetch_daily", fetch)
    result = bf.run_decisions(["600519", "sh600519", " 600519 "], 2, "v1")
    assert result["decisions"] == 2 and result["symbols"] == 1
    result = bf.run_decisions(["600519"], 2, "v1")
    assert result["decisions"] == 0 and result["skipped"] == 2
    assert calls == ["600519"]
    with get_db() as db:
        rows = db.execute("SELECT * FROM analyses ORDER BY created_at").fetchall()
    assert [r["created_at"][:10] for r in rows] == dates[-22:-20]
    assert loads(rows[-1]["snapshot"])["stock"]["spot"]["price"] == 10


def test_no_assumed_calendar_or_fabricated_trade(market, monkeypatch):
    frame, dates = market
    monkeypatch.setattr(bf, "_index_asof_cache", lambda names: {})
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: pytest.fail("无日历不应付费"))
    with pytest.raises(ValueError):
        bf.run_decisions(["600519"], 2, "v1")
    with pytest.raises(ValueError):
        bf.backfill_snapshot("600519", frame.drop(index=38), dates[38], {})
    with pytest.raises(ValueError):
        bf.backfill_snapshot("600519", frame, "2026-01-01", {})


def test_local_panel_precedes_raw_external_quotes(market, monkeypatch):
    frame, dates = market
    fields = {col: np.array([frame[col]]) for col in ("open", "high", "low", "close", "volume")}
    panel = SimpleNamespace(dates=tuple(dates), symbols=("600519",), previous=fields["close"], **fields)
    monkeypatch.setattr(bf.history, "panel", lambda: panel)
    monkeypatch.setattr(bf, "fetch_daily", lambda *a, **kw: pytest.fail("本地已覆盖"))
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **kw: pytest.fail("规则模式不调用模型"))
    summary = bf.run_decisions(["600519"], 1, "v1", use_mock=True)
    assert summary["decisions"] == 1 and summary["errors"] == 0


def test_concurrent_backfills_cannot_double_charge(market, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def answer(*args, **kwargs):
        calls.append(1)
        entered.set()
        release.wait(3)
        return reply(confidence=0.8, relation="price_eq_ma20", invalid_if={"kind":"close_below","price":9})
    monkeypatch.setattr(analyzer, "chat_llm", answer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(bf.run_decisions, ["600519"], 1, "v1")
        try:
            assert entered.wait(1)
            with pytest.raises(RuntimeError, match="回填"):
                bf.run_decisions(["600519"], 1, "v1")
        finally:
            release.set()
        assert first.result()["decisions"] == 1
    assert calls == [1]


def test_missing_index_day_does_not_shift_return_window(market, monkeypatch):
    frame, _ = market
    monkeypatch.setattr(bf, "_index_asof_cache", lambda names: {
        "上证指数": frame, "沪深300": frame.drop(index=48), "深证成指": frame.drop(index=45)})
    assert bf.run_decisions(["600519"], 1, "v1")["decisions"] == 1
    with get_db() as db:
        snap = loads(db.execute("SELECT snapshot FROM analyses").fetchone()[0])
    assert [index["name"] for index in snap["market"]["china"]] == ["上证指数"]


def test_known_exchange_day_missing_in_every_series_is_not_a_holiday(market, monkeypatch):
    frame, dates = market
    frame.drop(index=49, inplace=True)
    monkeypatch.setattr(bf.history, "closed_days", lambda: dates)
    monkeypatch.setattr(analyzer, "chat_llm", lambda *a, **k: pytest.fail("缺决策日收盘不应调用模型"))
    summary = bf.run_decisions(["600519"], 1, "v1")
    assert summary["decisions"] == 0 and summary["errors"] == 1


def test_raw_fallback_never_asks_for_current_adjustment(monkeypatch):
    calls = []
    monkeypatch.setattr(bf.kline, "fetch_kline", lambda symbol, bars, fq: calls.append((symbol, bars, fq)))
    bf.fetch_daily("600519", bars=180)
    assert calls == [("sh600519", 180, "")]


def test_provider_failure_stops_batch_and_releases_lock(market, monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise analyzer.LLMServiceError("配额不足")

    monkeypatch.setattr(analyzer, "chat_llm", fail)
    with pytest.raises(analyzer.LLMServiceError):
        bf.run_decisions(["600519", "000001"], 3, "v1")
    assert len(calls) == 1
    assert bf.run_decisions(["600519"], 1, "v1", use_mock=True)["decisions"] == 1
