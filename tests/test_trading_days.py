"""交易日历测试：上证指数日K推导、短TTL补当日、快照确认、失败降级链（不依赖 akshare）。"""
from datetime import datetime

import pandas as pd
import pytest

from stock_monitor import trading_days as td


class _FakeDT(datetime):
    """可控时钟：替换 trading_days.datetime，让刷新窗口/今天判定可测。"""
    _fixed = datetime(2026, 1, 5, 10, 0, 0)  # 周一 10:00，默认在刷新窗口内

    @classmethod
    def now(cls, tz=None):
        return cls._fixed


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch):
    """隔离模块级缓存与失败退避；默认打桩指数快照，保证全离线。"""
    from stock_monitor.datasource import em as em_mod

    monkeypatch.setattr(td, "_cache", None)
    monkeypatch.setattr(td, "_last_fail", 0.0)
    monkeypatch.setattr(em_mod, "index_update_date", lambda: None)


def _patch_kline(monkeypatch, days, counter=None, fail=False):
    from stock_monitor.datasource import kline as kline_mod

    def fake(symbol, bars=140, fq="qfq"):
        assert symbol == "sh000001" and fq == ""
        if counter is not None:
            counter.append((symbol, bars))
        if fail:
            raise ValueError("接口失败")
        return pd.DataFrame({"date": days, "close": [1.0] * len(days)})

    monkeypatch.setattr(kline_mod, "fetch_kline", fake)


def _patch_spot(monkeypatch, date, counter=None):
    from stock_monitor.datasource import em as em_mod

    def fake():
        if counter is not None:
            counter.append(1)
        return date

    monkeypatch.setattr(em_mod, "index_update_date", fake)


class TestTradeDates:
    def test_from_index_kline(self, monkeypatch):
        _patch_kline(monkeypatch, ["2026-01-01", "2026-01-02", "2026-01-05"])
        assert td.trade_dates() == ("2026-01-01", "2026-01-02", "2026-01-05")
        assert td.is_trade_date("2026-01-05")
        assert not td.is_trade_date("2026-01-04")

    def test_ttl_cache_avoids_refetch(self, monkeypatch):
        counter = []
        _patch_kline(monkeypatch, ["2026-01-02", "2026-01-05"], counter)
        td.trade_dates()
        td.trade_dates()
        assert counter == [("sh000001", td._CAL_BARS)]  # 第二次命中 12h 缓存

    def test_missing_today_triggers_short_ttl_refresh(self, monkeypatch):
        """缓存缺"今天"且在刷新窗口内：TTL 缩短为 _REFRESH_TTL，过期即重拉。"""
        counter = []
        monkeypatch.setattr(td, "datetime", _FakeDT)
        monkeypatch.setattr(td.time, "monotonic", lambda: 0.0)
        _patch_kline(monkeypatch, ["2026-01-01", "2026-01-02"], counter)  # 不含今天 01-05
        td.trade_dates()
        monkeypatch.setattr(td.time, "monotonic", lambda: td._REFRESH_TTL - 1)
        td.trade_dates()
        assert len(counter) == 1  # TTL 内不重拉
        monkeypatch.setattr(td.time, "monotonic", lambda: td._REFRESH_TTL + 1)
        td.trade_dates()
        assert len(counter) == 2  # 超过短 TTL 即重拉

    def test_spot_confirm_appends_today(self, monkeypatch):
        """当日K线未生成但指数快照已在今天跳动（集合竞价后）：今天补进日历。"""
        monkeypatch.setattr(td, "datetime", _FakeDT)  # 2026-01-05 10:00
        _patch_kline(monkeypatch, ["2026-01-01", "2026-01-02"])
        _patch_spot(monkeypatch, "2026-01-05")
        assert td.is_trade_date("2026-01-05")

    def test_no_confirm_when_spot_stale(self, monkeypatch):
        monkeypatch.setattr(td, "datetime", _FakeDT)
        _patch_kline(monkeypatch, ["2026-01-01", "2026-01-02"])
        _patch_spot(monkeypatch, "2026-01-02")  # 快照还停在上一交易日
        assert not td.is_trade_date("2026-01-05")

    def test_no_confirm_outside_window(self, monkeypatch):
        """窗口外（凌晨）不做快照确认，也不缩短 TTL。"""
        class Night(_FakeDT):
            _fixed = datetime(2026, 1, 5, 3, 0, 0)

        monkeypatch.setattr(td, "datetime", Night)
        spot_calls = []
        _patch_kline(monkeypatch, ["2026-01-01", "2026-01-02"])
        _patch_spot(monkeypatch, "2026-01-05", spot_calls)
        assert not td.is_trade_date("2026-01-05")
        assert spot_calls == []

    def test_cold_failure_never_invents_open_days(self, monkeypatch, tmp_db):
        monkeypatch.setattr(td, "datetime", _FakeDT)
        counter = []
        _patch_kline(monkeypatch, [], counter=counter, fail=True)
        assert td.trade_dates() == ()
        assert td.is_trade_date("2026-01-05") is None  # 周一，无数据
        assert td.is_trade_date("2026-01-03") is False  # 周六
        assert td.next_trade_date("2026-01-02") is None
        assert len(counter) == 1

    def test_cold_failure_uses_verified_file_without_recursion(self, monkeypatch, tmp_db):
        (tmp_db.parent / "close-dates.json").write_text('["2026-01-02", "2026-01-05"]')
        _patch_kline(monkeypatch, [], fail=True)
        assert td.trade_dates() == ("2026-01-02", "2026-01-05")
        assert td.is_trade_date("2026-01-05") is True
        assert td.next_trade_date("2026-01-02") == "2026-01-05"
        assert td.is_trade_date("2026-01-06") is None

    @pytest.mark.parametrize("days", [
        ["2026-01-01", "2026-01-06"],  # 未来
        ["2026-01-02", "2026-01-03"],  # 周末
        ["2026-01-05", "2026-01-05"],  # 重复
        ["2026-01-05", "2026-01-02"],  # 逆序
    ])
    def test_invalid_index_does_not_confirm_today(self, monkeypatch, tmp_db, days):
        monkeypatch.setattr(td, "datetime", _FakeDT)
        _patch_kline(monkeypatch, days)
        assert td.is_trade_date("2026-01-05") is None

    def test_failure_keeps_stale_cache(self, monkeypatch):
        """刷新失败时沿用旧缓存，而不是退化为工作日（旧数据仍比近似好）。"""
        monkeypatch.setattr(td, "datetime", _FakeDT)
        _patch_kline(monkeypatch, [], fail=True)
        monkeypatch.setattr(td, "_cache", (td.time.monotonic() - td._CAL_TTL - 1, ("2026-01-05",)))
        assert td.trade_dates() == ("2026-01-05",)

    def test_failure_backoff_skips_network(self, monkeypatch):
        """失败退避期内不再打网络，直接返回旧值。"""
        monkeypatch.setattr(td, "datetime", _FakeDT)
        monkeypatch.setattr(td.time, "monotonic", lambda: 1000.0)
        counter = []
        _patch_kline(monkeypatch, [], counter=counter, fail=True)
        monkeypatch.setattr(td, "_cache", (1000.0 - td._CAL_TTL - 1, ("2026-01-05",)))
        td.trade_dates()  # 失败，记 _last_fail
        monkeypatch.setattr(td.time, "monotonic", lambda: 1000.0 + td._FAIL_BACKOFF - 1)
        days = td.trade_dates()
        assert days == ("2026-01-05",)
        assert len(counter) == 1  # 退避期内未重试

    def test_days_between(self, monkeypatch):
        dates = ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08")
        monkeypatch.setattr(td, "_cache", (td.time.monotonic(), dates))
        monkeypatch.setattr(td, "trade_dates", lambda: pytest.fail("持仓天数不联网"))
        assert td.trade_days_between("2026-01-05", "2026-01-08") == 3

    def test_days_between_local_calendar_without_network(self, monkeypatch):
        from stock_monitor.datasource import history

        monkeypatch.setattr(td, "trade_dates", lambda: pytest.fail("持仓天数不联网"))
        monkeypatch.setattr(history, "closed_days", lambda: ["2026-02-13", "2026-02-24"])
        assert td.trade_days_between("2026-02-13", "2026-02-24") == 1

    @pytest.mark.parametrize("cache", [(), ("2026-01-06", "2026-01-09"),
                                      ("2026-01-01", "2026-01-07"), ("2026-01-01", "2099-12-31")])
    def test_days_between_rejects_partial_or_assumed_calendar(self, monkeypatch, cache):
        from stock_monitor.datasource import history

        monkeypatch.setattr(td, "_cache", (td.time.monotonic(), cache))
        monkeypatch.setattr(history, "closed_days", list)
        monkeypatch.setattr(td, "trade_dates", lambda: pytest.fail("持仓天数不联网"))
        with pytest.raises(ValueError, match="交易日历"):
            td.trade_days_between("2026-01-05", "2026-01-08")
