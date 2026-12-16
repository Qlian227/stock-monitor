"""抄底观察模块测试：kline_stats 口径、粘性状态机（进池/流转/出池/复活）、
全市场扫描、手动加入、路由校验、页面渲染。"""
import numpy as np
import pandas as pd
import pytest

from stock_monitor import bottom, cache
from stock_monitor.analyzer import format_context
from stock_monitor.datasource import history, listings, stock
from stock_monitor.db import get_db, get_setting, now
from stock_monitor.web import routes


@pytest.fixture(autouse=True)
def isolate_closed_prices():
    cache.invalidate("closed:")
    yield
    cache.invalidate("closed:")


def _loc(resp) -> str:
    from urllib.parse import unquote

    return unquote(resp.headers["location"])


def make_df(closes, volumes=None):
    n = len(closes)
    vols = volumes or [1000.0] * n
    return pd.DataFrame({
        "date": pd.bdate_range(end="2025-12-11", periods=n).strftime("%Y-%m-%d"),
        "open": closes, "close": closes, "high": closes, "low": closes, "volume": vols,
    })


def mock_window(monkeypatch, by_symbol, *, day="2026-12-11"):
    """不同长度的股票序列右对齐，模拟上市或中途停牌。"""
    dates = tuple(d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=day, periods=history.HORIZON))
    codes = tuple(sorted(by_symbol))
    closes = np.full((len(codes), len(dates)), np.nan)
    volume = np.full_like(closes, np.nan)
    for i, sym in enumerate(codes):
        df = by_symbol[sym]
        closes[i, -len(df):] = df.close
        volume[i, -len(df):] = df.volume

    def local_window(asof, bars, *, sync=False, partial=False, progress=None):
        if progress:
            progress(bars, bars)
        c = closes[:, -bars:]
        return history.Window(dates[-bars:], codes, c, c, c, c, volume[:, -bars:],
                              np.full_like(c, np.nan), np.isfinite(c).all(axis=1))

    monkeypatch.setattr(history, "expected_day", lambda snapshot: day)
    monkeypatch.setattr(history, "window", local_window)
    monkeypatch.setattr(stock, "fetch_daily", lambda *args, **kwargs: pytest.fail("扫描不应逐股请求"))


# 标准形态：26 根，深跌 -18.2%、连跌 5、10日涨 0 → 进池门槛全过、状态 falling
DEEP = [11.0] * 21 + [10.0, 9.8, 9.5, 9.3, 9.0]
# 末日收阳（9.2 > 9.0）→ consec=0 → 已现止跌；近20日 -16.4% 仍在进池深跌区
STAB = [11.0] * 21 + [10.0, 9.8, 9.2, 9.0, 9.2]
# 强反弹收复（10.9/11 - 1 = -0.9% > -8）→ 出池
EXIT = [11.0] * 21 + [10.0, 9.8, 9.5, 9.3, 10.9]
FLAT = [10.0] * 26  # 无深跌


def _fake_request():
    from starlette.requests import Request

    scope = {"type": "http", "method": "GET", "path": "/bottom", "scheme": "http",
             "server": ("testserver", 80), "query_string": b"", "headers": []}
    return Request(scope)


class TestKlineStats:
    def test_consecutive_flat_counts_as_down(self):
        """连跌口径：平盘计跌（close<=prev），「跌-平-跌」不清零。"""
        closes = [11.0] * 21 + [10.0, 10.5, 9.5, 9.5, 9.0]
        st = bottom.kline_stats("600001", make_df(closes))
        assert st["consec_down"] == 3  # 9.5(平) 不清零，10.5 上涨截断
        assert st["up_days_10"] == 1   # 平盘不算上涨

    def test_drop_windows_and_bias(self):
        closes = [11.0] * 21 + [10.0, 10.5, 9.5, 9.5, 9.0]
        st = bottom.kline_stats("600001", make_df(closes))
        assert st["drop_5d"] == pytest.approx((9.0 / 11.0 - 1) * 100)  # c[-6]=11.0，百分数口径
        assert st["drop_20d"] == pytest.approx((9.0 / 11.0 - 1) * 100)
        assert st["drawdown_80d"] == pytest.approx((9.0 / 11.0 - 1) * 100)
        expect_bias = (9.0 / (sum([11.0] * 15 + [10.0, 10.5, 9.5, 9.5, 9.0]) / 20) - 1) * 100
        assert st["bias_ma20"] == pytest.approx(expect_bias)

    def test_limit_down_threshold_by_board(self):
        """跌停计数按收盘跌幅：-12% 只有创业板/科创板(19.8cm)不算跌停，主板(9.8cm)算。"""
        closes = [10.0] * 25 + [8.8]  # 末日 -12%
        assert bottom.kline_stats("600000", make_df(closes))["zt_20d"] == 1
        assert bottom.kline_stats("688888", make_df(closes))["zt_20d"] == 0
        closes2 = [10.0] * 25 + [7.9]  # 末日 -21%：两板都算
        assert bottom.kline_stats("600000", make_df(closes2))["zt_20d"] == 1
        assert bottom.kline_stats("688888", make_df(closes2))["zt_20d"] == 1

    def test_short_history_returns_none(self):
        assert bottom.kline_stats("600001", make_df([10.0] * 25)) is None
        assert bottom.kline_stats("600001", None) is None

    def test_volume_note(self):
        st = bottom.kline_stats("600001", make_df([10.0] * 26, volumes=[100] * 25 + [20]))
        assert "缩量" in st["vol_note"]


class TestStatusMachine:
    """状态推导与进池门槛（纯函数口径）。"""

    def test_status_precedence(self):
        assert bottom.status_for({"drop_20d": -5.0, "bias_ma20": 2.0, "consec_down": 0}) == "exited"
        assert bottom.status_for({"drop_20d": -10.0, "bias_ma20": 0.5, "consec_down": 0}) == "recovered"
        assert bottom.status_for({"drop_20d": -10.0, "bias_ma20": 0.0, "consec_down": 1}) == "recovered"  # 恰收复
        assert bottom.status_for({"drop_20d": -20.0, "bias_ma20": -9.0, "consec_down": 2}) == "stabilizing"
        assert bottom.status_for({"drop_20d": -20.0, "bias_ma20": -9.0, "consec_down": 5}) == "falling"
        # 出池边界：恰好 -8% 不出池
        assert bottom.status_for({"drop_20d": -8.0, "bias_ma20": -9.0, "consec_down": 5}) == "falling"

    def test_entry_gates(self):
        """进池只看深跌+上涨稀少；连续未涨降级为状态分界（刚止跌的也能进池）。"""
        ok = {"drop_20d": -18.0, "consec_down": 3, "up_days_10": 4}
        assert bottom.entry_ok(ok)
        assert bottom.entry_ok({**ok, "consec_down": 0})  # 刚止跌也进池（状态=已现止跌）
        assert not bottom.entry_ok({**ok, "drop_20d": -14.9})
        assert not bottom.entry_ok({**ok, "up_days_10": 5})


class TestFullScan:
    def _row(self, symbol, name, f109=-6.0, f24=-20.0):
        return {"f12": symbol, "f14": name, "f2": 9.0, "f3": -2.0, "f8": 5.0, "f10": 1.5,
                "f24": f24, "f109": f109, "f62": -3e7, "f100": "白酒", "f115": 30.0}

    def _run_scan(self, monkeypatch, rows, df_by_sym):
        for r in rows:
            if r["f12"] in df_by_sym:
                r["f2"] = float(df_by_sym[r["f12"]].close.iloc[-1])
        monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": "2026-12-11", "rows": rows})
        mock_window(monkeypatch, df_by_sym)
        return bottom.full_scan()

    def test_scan_enters_gates_and_skips_others(self, tmp_db, monkeypatch):
        rows = [self._row("600001", "深跌股"), self._row("600002", "平淡股"), self._row("600003", "ST惨案")]
        df_by_sym = {"600001": make_df(DEEP), "600002": make_df(FLAT), "600003": make_df(DEEP)}
        counts = self._run_scan(monkeypatch, rows, df_by_sym)
        assert counts["universe"] == 2 and counts["kline_ok"] == 2  # ST 被 base_ok 排除
        assert counts["entered"] == 1 and counts["transitions"] == 0
        assert get_setting(bottom.FULL_SCAN_KEY) is not None
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM bottom_watchlist WHERE symbol='600001'").fetchone())
            assert row["status"] == "falling" and row["industry"] == "白酒" and row["exit_reason"] is None
            assert db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist").fetchone()["n"] == 1

    def test_scan_enters_freshly_stabilized(self, tmp_db, monkeypatch):
        """刚止跌的深跌股直接以「已现止跌」进池（旧版因连跌门槛永远进不来——状态机断点）。"""
        rows = [self._row("600005", "刚止跌股")]
        counts = self._run_scan(monkeypatch, rows, {"600005": make_df(STAB)})
        assert counts["entered"] == 1
        with get_db() as db:
            assert db.execute("SELECT status FROM bottom_watchlist WHERE symbol='600005'").fetchone()["status"] == "stabilizing"

    def test_limited_history_skipped_no_individual_retries(self, tmp_db, monkeypatch):
        rows = [self._row("600001", "深跌股"), self._row("600004", "次新")]
        result = self._run_scan(monkeypatch, rows, {"600001": make_df(DEEP), "600004": make_df(DEEP[-12:])})
        assert result["entered"] == 1 and result["kline_failed"] == 1
        assert result["quote_day"] == bottom.watch_rows()[0]["quote_day"] == "2026-12-11"

    def test_severe_price_mismatch_never_changes_watchlist(self, tmp_db, monkeypatch):
        rows = [self._row("600001", "深跌股")]
        self._run_scan(monkeypatch, rows, {"600001": make_df(DEEP)})
        original = bottom.watch_rows()
        mock_window(monkeypatch, {"600001": make_df(EXIT)})
        with pytest.raises(history.HistoryUnavailable):
            bottom.full_scan()
        assert bottom.watch_rows() == original

    def test_intraday_snapshot_does_not_replace_closed_prices(self, tmp_db, monkeypatch):
        monkeypatch.setattr(listings, "market_snapshot",
                            lambda: {"date": "2026-12-11", "rows": [self._row("600001", "深跌股")]})
        mock_window(monkeypatch, {"600001": make_df(STAB)}, day="2026-12-10")
        progress = []
        result = bottom.full_scan(progress=lambda done, total: progress.append((done, total)))
        assert progress == [(history.HORIZON, history.HORIZON)]
        assert result["quote_day"] == "2026-12-10"
        assert bottom.watch_rows()[0]["price"] == 9.2

    def test_full_scan_db_writes_are_atomic(self, tmp_db, monkeypatch):
        rows = [self._row("600001", "甲"), self._row("600002", "乙")]
        save = bottom._save_stats

        def broken(db, symbol, *args, **kwargs):
            if symbol == "600002":
                raise RuntimeError("模拟落库失败")
            return save(db, symbol, *args, **kwargs)

        monkeypatch.setattr(bottom, "_save_stats", broken)
        with pytest.raises(RuntimeError):
            self._run_scan(monkeypatch, rows, {r["f12"]: make_df(DEEP) for r in rows})
        assert bottom.watch_rows() == [] and get_setting(bottom.FULL_SCAN_KEY) is None

    def test_reactivate_after_exit(self, tmp_db, monkeypatch):
        """出池股重新深跌会复活：新观察周期（first_seen 重置、exit_reason 清空）。"""
        rows = [self._row("600001", "深跌股")]
        df_by_sym = {"600001": make_df(EXIT)}
        self._run_scan(monkeypatch, rows, df_by_sym)  # EXIT 不满足进池门槛 → 不进池
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, exit_reason, stats, updated_at)
                   VALUES ('600001', '深跌股', 'exited', '2000-01-01 00:00:00', '2000-01-01 00:00:00',
                           '涨离击球区（近20日跌幅收窄至 -8% 以内）', '{}', '2000-01-01 00:00:00')""")
        counts = self._run_scan(monkeypatch, rows, {"600001": make_df(DEEP)})
        assert counts["entered"] == 1
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM bottom_watchlist WHERE symbol='600001'").fetchone())
        assert row["status"] == "falling" and row["exit_reason"] is None
        assert row["first_seen"] != "2000-01-01 00:00:00"


class TestRefreshMembers:
    def _seed(self, symbol="600001", status="falling", name="深跌股"):
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, stats, updated_at)
                   VALUES (?, ?, ?, '2026-09-13 10:00:00', '2026-09-13 10:00:00', '{}', '2026-09-13 10:00:00')""",
                (symbol, name, status))

    def _mock_fetch(self, monkeypatch, df_by_sym):
        mock_window(monkeypatch, df_by_sym)

    def test_transition_falling_to_stabilizing_to_exited(self, tmp_db, monkeypatch):
        self._seed()
        self._mock_fetch(monkeypatch, {"600001": make_df(STAB)})
        counts = bottom.refresh_members()
        assert counts["members"] == 1 and counts["refreshed"] == 1 and counts["transitions"] == 1
        with get_db() as db:
            assert db.execute("SELECT status FROM bottom_watchlist WHERE symbol='600001'").fetchone()["status"] == "stabilizing"

        self._mock_fetch(monkeypatch, {"600001": make_df(EXIT)})
        counts = bottom.refresh_members()
        assert counts["exited"] == 1
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM bottom_watchlist WHERE symbol='600001'").fetchone())
        assert row["status"] == "exited" and bottom.EXIT_REASON in row["exit_reason"]
        assert bottom.watch_rows() == [] and bottom.exited_count() == 1

    def test_fetch_failure_retains_old_status(self, tmp_db, monkeypatch):
        self._seed()
        self._mock_fetch(monkeypatch, {})  # 全部失败
        counts = bottom.refresh_members()
        assert counts["refreshed"] == 0 and counts["failed"] == 1 and counts["transitions"] == 0
        with get_db() as db:
            assert db.execute("SELECT status FROM bottom_watchlist WHERE symbol='600001'").fetchone()["status"] == "falling"

    def test_empty_watchlist_noop(self, tmp_db, monkeypatch):
        self._mock_fetch(monkeypatch, {})
        assert bottom.refresh_members() == {"members": 0, "refreshed": 0, "failed": 0, "transitions": 0, "exited": 0}

    def test_watch_rows_dirty_stats_get_defaults(self, tmp_db):
        """stats JSON 损坏/缺键时摊平补默认值，一行脏数据不炸整页。"""
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, stats, updated_at)
                   VALUES ('600009', '脏数据股', 'falling', '2026-09-13 10:00:00', '2026-09-13 10:00:00', '{}', '2026-09-13 10:00:00')""")
        rows = bottom.watch_rows()
        assert len(rows) == 1
        r = rows[0]
        assert r["price"] is None and r["drop_20d"] == 0.0 and r["consec_down"] == 0 and r["vol_note"] == "—"


class TestWatchAdd:
    def _mock(self, monkeypatch, df, name="深跌股"):
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_daily", lambda s, bars=80: df)
        monkeypatch.setattr(ds, "fetch_name", lambda s: name)

    def test_add_deep_stock(self, tmp_db, monkeypatch):
        self._mock(monkeypatch, make_df(DEEP))
        ok, msg = bottom.watch_add("600001", "深跌股")
        assert ok and "已加入观察" in msg
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM bottom_watchlist WHERE symbol='600001'").fetchone())
        assert row["status"] == "falling" and row["name"] == "深跌股"

    def test_reject_out_of_zone(self, tmp_db, monkeypatch):
        self._mock(monkeypatch, make_df(FLAT))
        ok, msg = bottom.watch_add("600001", "平淡股")
        assert not ok and "不在深跌区" in msg
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist").fetchone()["n"] == 0

    def test_reject_new_listing(self, tmp_db, monkeypatch):
        self._mock(monkeypatch, make_df([10.0] * 25))
        ok, msg = bottom.watch_add("600001", "次新股")
        assert not ok and "次新" in msg

    def test_readd_active_keeps_first_seen(self, tmp_db, monkeypatch):
        self._seed(first_seen="2026-09-01 09:00:00")
        self._mock(monkeypatch, make_df(STAB))
        ok, msg = bottom.watch_add("600001", "深跌股")
        assert ok and "观察已更新" in msg
        with get_db() as db:
            row = dict(db.execute("SELECT * FROM bottom_watchlist WHERE symbol='600001'").fetchone())
        assert row["status"] == "stabilizing" and row["first_seen"] == "2026-09-01 09:00:00"

    def _seed(self, symbol="600001", status="falling", first_seen="2026-09-13 10:00:00"):
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, first_seen, last_seen, stats, updated_at)
                   VALUES (?, '深跌股', ?, ?, '2026-09-13 10:00:00', '{}', '2026-09-13 10:00:00')""",
                (symbol, status, first_seen))


class TestAnalyzeEvidence:
    def test_lines_and_limit_down_note(self, tmp_db, monkeypatch):
        closes = [10.0] * 25 + [7.9]  # 末日 -21%，20cm 板算收盘跌停
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_daily", lambda s, bars=80: make_df(closes))
        lines = bottom.analyze_evidence("688888")
        assert any("近20个交易日累计跌幅" in x for x in lines)
        assert any("近10个交易日仅" in x for x in lines)
        assert any("收盘跌停" in x and "20cm" in x for x in lines)

    def test_failure_degrades_to_none(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds

        def boom(s, bars=80):
            raise RuntimeError("kline down")

        monkeypatch.setattr(ds, "fetch_daily", boom)
        assert bottom.analyze_evidence("600001") is None


class TestRecords:
    def test_latest_and_today_filter_by_strategy(self, tmp_db):
        day = now()[:10]  # 用当天日期生成，测试不随日期漂移失效
        with get_db() as db:
            db.execute(
                f"""INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                         strategy_version, snapshot, created_at)
                   VALUES ('600001', '深跌股', 'hold', 0.6, '[]', '[]', 's', 'bottom', '{{}}', '{day} 10:00:00')""")
            db.execute(
                f"""INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                         strategy_version, snapshot, created_at)
                   VALUES ('600001', '深跌股', 'buy', 0.7, '[]', '[]', 's', 'v1', '{{}}', '{day} 11:00:00')""")
        latest = bottom.latest_analyses(["600001"])
        # 库里 v1 的 buy（id 更大）插入在后；只有按 strategy_version 过滤，最新一条才是 bottom 的 hold
        assert latest["600001"]["decision"] == "hold"
        today = bottom.today_records()
        assert len(today) == 1 and today[0]["decision"] == "hold"


class TestRoutes:
    def _seed(self, status="falling", symbol="600001"):
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, industry, first_seen, last_seen, stats, updated_at)
                   VALUES (?, '深跌股', ?, '白酒', '2026-09-13 10:00:00', '2026-09-13 15:00:00',
                           '{"price": 9.0, "pct_change": -2.0, "drop_20d": -25.0, "consec_down": 5,
                             "up_days_10": 1, "bias_ma20": -15.0, "drawdown_80d": -31.0, "vol_note": "缩量阴跌"}',
                           '2026-09-13 15:00:00')""",
                (symbol, status))

    def test_bottom_page_renders_watchlist(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:watch")  # 合跑时前序测试可能已写入共享缓存
        self._seed()
        monkeypatch.setattr(bottom, "cache_ttl", lambda: 300)
        monkeypatch.setattr(bottom, "refresh_members",
                            lambda: {"members": 1, "refreshed": 1, "failed": 0, "transitions": 0, "exited": 0})
        monkeypatch.setattr(bottom, "board_map", lambda: {})
        resp = routes.bottom(_fake_request())
        assert resp.status_code == 200
        assert resp.context["rows"][0]["symbol"] == "600001"
        assert resp.context["exited_n"] == 0

    def test_bottom_page_refresh_failure_degrades(self, tmp_db, monkeypatch):
        """心跳失败降级：L4B-10 后心跳后台化——冷缓存（peek miss）不再同步拉K/报错条，
        页面立即用上次落库结果渲染并转入后台刷新态（refreshing=True + 提示条）。"""
        cache.invalidate("bottom:watch")
        self._seed()

        def boom():
            raise RuntimeError("source down")

        monkeypatch.setattr(bottom, "cache_ttl", lambda: 300)
        monkeypatch.setattr(bottom, "refresh_members", boom)
        monkeypatch.setattr(bottom, "board_map", lambda: {})
        resp = routes.bottom(_fake_request())
        assert resp.status_code == 200
        assert resp.context["refreshing"] is True  # 后台刷新态（原同步失败 err 黄条契约随之变更）
        assert resp.context["rows"][0]["symbol"] == "600001"  # 显示上次落库结果

    def test_watch_add_route(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_name", lambda s: "深跌股")
        monkeypatch.setattr(ds, "fetch_daily", lambda s, bars=80: make_df(DEEP))
        resp = routes.bottom_watch_add(_fake_request(), symbol="600001")
        assert "已加入观察" in _loc(resp)
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist").fetchone()["n"] == 1

    def test_watch_add_route_invalid_symbol(self, tmp_db, monkeypatch):
        # 批次二挂账1（L4-3）：无效代码拦截前移到格式校验，人话报错（原走"加入观察失败"兜底）
        resp = routes.bottom_watch_add(_fake_request(), symbol="abc")
        assert "代码格式无效" in _loc(resp)

    def test_full_scan_route_submits(self, tmp_db, monkeypatch):
        captured = {}
        monkeypatch.setattr(routes.jobs, "find_running", lambda name: None)
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: captured.update(name=name, fn=fn, kw=kw) or "job1")
        def scan(progress):
            assert callable(progress)
            return {"universe": 2, "kline_ok": 2, "kline_failed": 0, "quote_day": "2026-12-11",
                    "entered": 1, "transitions": 0, "exited": 0}

        monkeypatch.setattr(bottom, "full_scan", scan)
        resp = routes.bottom_full_scan(_fake_request())
        assert "msg=" in _loc(resp) and captured["name"] == "抄底全市场扫描"
        assert "新入池 1" in captured["fn"]()

    def test_full_scan_route_dedupe(self, tmp_db, monkeypatch):
        # 去重由 jobs.submit 同名拒绝实现（返回 None），路由转成 err 提示
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: None)
        resp = routes.bottom_full_scan(_fake_request())
        assert "已在进行中" in _loc(resp)

    def test_analyze_requires_llm_key(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": ""})
        resp = routes.bottom_analyze("600001", _fake_request())
        assert "err=" in _loc(resp)

    def test_analyze_not_in_watchlist(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})
        resp = routes.bottom_analyze("600001", _fake_request())
        assert "不在抄底观察名单" in _loc(resp)

    def test_analyze_exited_rejected(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})
        self._seed(status="exited")
        resp = routes.bottom_analyze("600001", _fake_request())
        assert "已出池" in _loc(resp)

    def test_analyze_submits_with_evidence(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})
        self._seed()
        captured = {}
        monkeypatch.setattr(routes.jobs, "find_running", lambda name: None)
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: captured.update(name=name, fn=fn, kw=kw) or "job1")
        monkeypatch.setattr(bottom, "analyze_evidence", lambda s: ["近20个交易日累计跌幅 -25.0%"])
        monkeypatch.setattr(
            routes.analyzer, "analyze",
            lambda symbol, strategy_version="v1", extra_evidence=None: captured.update(
                symbol=symbol, strategy_version=strategy_version, extra_evidence=extra_evidence)
            or {"name": "深跌股", "decision": "hold", "confidence": 0.62})
        resp = routes.bottom_analyze("600001", _fake_request())
        assert "msg=" in _loc(resp)
        captured["fn"]()
        assert captured["strategy_version"] == "bottom"
        assert captured["extra_evidence"] == ["近20个交易日累计跌幅 -25.0%"]
        assert captured["symbol"] == "600001"

    def test_analyze_dedupe_running(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})
        monkeypatch.setattr(routes.jobs, "find_running", lambda name: {"name": name})
        resp = routes.bottom_analyze("600001", _fake_request())
        assert "已在分析中" in _loc(resp)


class TestTemplateRender:
    def _env(self):
        from pathlib import Path

        from jinja2 import Environment, FileSystemLoader, select_autoescape

        env = Environment(
            loader=FileSystemLoader(Path(__file__).parents[1] / "src/stock_monitor/web/templates"),
            autoescape=select_autoescape(),
        )
        return env

    def _render(self, rows="default", today_rows=(), llm_ok=True, badge=None,
                exited_n=0, full_scan_at=None, refresh=None, boards=None):
        badge = badge or {"buy": "买入", "hold": "观望", "avoid": "回避"}
        status_label = bottom.STATUS_LABEL
        if rows == "default":
            rows = [{
                "symbol": "600001", "name": "深跌股", "status": "falling", "industry": "白酒",
                "first_seen": "2026-09-13 10:00:00", "last_seen": "2026-09-13 15:00:00",
                "price": 9.0, "pct_change": -2.0, "drop_5d": -8.0, "drop_20d": -25.0,
                "consec_down": 5, "up_days_10": 1, "bias_ma20": -15.0, "drawdown_80d": -31.0,
                "vol_note": "缩量阴跌（今日量为5日均量0.60倍）", "analysis": None,
            }]
        return self._env().get_template("bottom.html").render(
            rows=rows, refresh=refresh, exited_n=exited_n, full_scan_at=full_scan_at,
            status_label=status_label, today_rows=today_rows, badge=badge, llm_ok=llm_ok,
            boards=boards or {}, err=None, msg=None,
            # DECISION-7 新上下文：默认=重点视图（无排序参数）；th_links 与路由 _sort_th_links 同构
            flat=False, sort_key="", sort_dir="",
            dir_labels=("跌幅最深优先", "跌幅最浅优先"),
            th_links={"near20_pct": {"href": "/bottom?sort=near20_pct&dir=asc", "mark": ""},
                      "stall_days": {"href": "/bottom?sort=stall_days&dir=desc", "mark": ""}},
            group_counts={}, bottom_qs="")

    def test_criteria_buttons_and_sticky_copy(self):
        html = self._render()
        assert "近20个交易日跌幅 ≤ -15%" in html and "近10日上涨 ≤ 4 次" in html
        assert "入选与移出规则" in html and "已现止跌" in html and "收复MA20" in html
        assert 'action="/bottom/scan/full"' in html and 'action="/bottom/watch"' in html
        assert 'action="/bottom/analyze/600001"' in html
        assert "连续未涨" in html and "MA20乖离" in html

    def test_term_rule(self):
        """术语铁律：不得出现当日回转/短线进出类表述（含「做T」「低吸高抛」）。"""
        html = self._render()
        assert "当日买入" not in html and "做T" not in html and "低吸高抛" not in html

    def test_sector_column_and_modal(self):
        """板块列（DECISION-7 移入行展开详情）：行业名可点开弹窗（带板块当日涨跌徽章）；无行业显示占位。"""
        html = self._render(boards={"白酒": {"code": "BK0194", "pct_today": 1.23}})
        assert 'data-label="板块"' in html  # 板块不再是常显列表头，进展开详情
        assert "openSector('600001')" in html and "白酒" in html
        assert "+1.2%" in html and 'class="up"' in html  # 板块今日涨跌徽章（红涨）
        from pathlib import Path
        assert "sector-modal" in html and "/static/bottom.js" in html
        assert "/bottom/sector/" in (Path(routes.__file__).parent / "static/bottom.js").read_text()
        html2 = self._render()
        assert "openSector('600001')" in html2  # 有行业但 boards 缺行情时仍可点开（弹窗内提示）
        rows = [dict(self._row_dict())]  # industry 为空
        html3 = self._render(rows=rows)
        assert "openSector('600002')" not in html3

    def test_status_badge_rendered(self):
        html = self._render()
        assert 'badge st-falling' in html and "阴跌中" in html
        stabilizing = [dict(self._row_dict(), status="stabilizing")]
        html2 = self._render(rows=stabilizing)
        assert 'badge st-stabilizing' in html2 and "已现止跌" in html2

    def _row_dict(self):
        return {
            "symbol": "600002", "name": "企稳股", "status": "stabilizing", "industry": "",
            "first_seen": "2026-09-13 10:00:00", "last_seen": "2026-09-13 15:00:00",
            "price": 9.5, "pct_change": 2.1, "drop_20d": -18.0, "consec_down": 0,
            "up_days_10": 1, "bias_ma20": -9.0, "drawdown_80d": -28.0,
            "vol_note": "量能持平", "analysis": None,
        }

    def test_full_scan_time_and_exited_count(self):
        html = self._render(exited_n=3, full_scan_at="2026-09-13 17:05:00")
        assert "累计出池 3 只" in html and "2026-09-13 17:05" in html
        assert "尚未运行" in self._render(full_scan_at=None)

    def test_latest_analysis_badge_and_reanalyze(self):
        rows = [dict(self._row_dict2(), analysis={"id": 9, "decision": "hold", "confidence": 0.62})]
        html = self._render(rows=rows)
        assert 'href="/analysis/9"' in html and "观望" in html and "重新分析" in html

    def _row_dict2(self):
        return {
            "symbol": "600001", "name": "深跌股", "status": "falling", "industry": "白酒",
            "first_seen": "2026-09-13 10:00:00", "last_seen": "2026-09-13 15:00:00",
            "price": 9.0, "pct_change": -2.0, "drop_20d": -25.0, "consec_down": 5,
            "up_days_10": 1, "bias_ma20": -15.0, "drawdown_80d": -31.0,
            "vol_note": "缩量阴跌", "analysis": None,
        }

    def test_llm_not_configured_hides_button(self):
        html = self._render(llm_ok=False)
        assert 'action="/bottom/analyze' not in html and "未配置 LLM" in html

    def test_empty_state(self):
        assert "观察名单为空" in self._render(rows=[])

    def test_today_records_section(self):
        html = self._render(today_rows=[
            {"id": 3, "symbol": "600001", "name": "深跌股", "decision": "hold",
             "confidence": 0.62, "summary": "连跌未止跌，等企稳信号", "created_at": "2026-09-13 10:00:00"}])
        assert "今日抄底评估记录" in html and "等企稳信号" in html and 'href="/analysis/3"' in html


class TestFormatContextEvidence:
    def _snapshot(self):
        return {"stock": {"symbol": "600001", "name": "深跌股", "spot": None, "indicators": None,
                          "industry": "白酒", "board_today": None, "fund_flow": None, "news": None,
                          "board_news": None, "holding": None},
                "market": {"china": [], "overseas": [], "usdcny": None}}

    def test_absent_by_default(self):
        assert "【补充证据】" not in format_context(self._snapshot())

    def test_rendered_when_present(self):
        s = self._snapshot()
        s["stock"]["extra_evidence"] = ["连续 5 日未涨（平盘计跌）"]
        text = format_context(s)
        assert "【补充证据】" in text and "连续 5 日未涨" in text


def test_local_history_is_shared_by_manual_add_analysis_and_sector(tmp_db, monkeypatch):
    from stock_monitor.datasource import board

    cache.invalidate()
    prices = [10.0] * 54 + STAB
    by_symbol = {f"60000{i}": make_df(prices) for i in range(3)}
    mock_window(monkeypatch, by_symbol)
    cache.store("listings:market", 120, {"date": "2026-12-11",
                                        "rows": [{"f12": code, "f2": STAB[-1]} for code in by_symbol]})
    monkeypatch.setattr(board, "board_constituents", lambda code, n: [{"code": c} for c in by_symbol])
    try:
        assert bottom.watch_add("600001", "甲")[0]
        assert bottom.watch_rows()[0]["quote_day"] == "2026-12-11"
        assert any("2026-12-11" in line for line in bottom.analyze_evidence("600001"))
        assert bottom._composite_trend("BK0001")["last_date"] == "2026-12-11"
    finally:
        cache.invalidate()


def test_manual_analysis_never_reads_open_or_future_candle(tmp_db, monkeypatch):
    from datetime import datetime

    class Morning(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 10, 11, tzinfo=tz)

    monkeypatch.setattr(history, "datetime", Morning)
    df = make_df(DEEP + [10.9, 11])
    df["date"] = pd.bdate_range(end="2026-12-11", periods=len(df)).strftime("%Y-%m-%d")
    monkeypatch.setattr(stock, "fetch_daily", lambda *a, **kw: df)
    assert bottom.watch_add("600001", "甲")[0]
    row = bottom.watch_rows()[0]
    assert row["quote_day"] == "2026-12-09" and row["price"] == 9.0


def test_stale_heartbeat_cannot_reverse_newer_state(tmp_db, monkeypatch):
    mock_window(monkeypatch, {"600001": make_df(STAB)})
    assert bottom.watch_add("600001", "甲")[0]
    current = bottom.watch_rows()
    mock_window(monkeypatch, {"600001": make_df(EXIT)}, day="2026-12-10")
    feedback = bottom.refresh_members()
    assert feedback["transitions"] == 0
    assert bottom.watch_rows() == current


def test_heartbeat_skips_mismatched_price_without_skipping_others(tmp_db, monkeypatch):
    cache.invalidate()
    mock_window(monkeypatch, {"600001": make_df(DEEP), "600002": make_df(DEEP)})
    for sym in ("600001", "600002"):
        assert bottom.watch_add(sym, sym)[0]
    mock_window(monkeypatch, {"600001": make_df(EXIT), "600002": make_df(STAB)})
    cache.store("listings:market", 120, {"date": "2026-12-11",
                                        "rows": [{"f12": "600001", "f2": 9.0}, {"f12": "600002", "f2": 9.2}]})
    try:
        counts = bottom.refresh_members()
        rows = {r["symbol"]: r for r in bottom.watch_rows()}
        assert counts["refreshed"] == 1 and counts["failed"] == 1
        assert rows["600001"]["price"] == 9.0 and rows["600002"]["price"] == 9.2
        assert bottom.analyze_evidence("600001") is None
    finally:
        cache.invalidate()


def test_thresholds_stable_at_exact_percentage_boundaries():
    # 11.5 / 12.5 的二进制浮点尾差不应导致恰好 -8% 的标的提前出池。
    row = bottom.kline_stats("600001", make_df([12.5]*25 + [11.5]))
    assert bottom.status_for(row) != "exited"


def test_manual_readd_cannot_overwrite_newer_closed_day(tmp_db, monkeypatch):
    mock_window(monkeypatch, {"600001": make_df(STAB)})
    assert bottom.watch_add("600001", "甲")[0]
    saved = bottom.watch_rows()
    mock_window(monkeypatch, {"600001": make_df(DEEP)}, day="2026-12-10")
    ok, msg = bottom.watch_add("600001", "甲")
    assert not ok and "收盘日" in msg
    assert bottom.watch_rows() == saved


def test_evidence_does_not_claim_more_history_than_available(tmp_db, monkeypatch):
    mock_window(monkeypatch, {"600001": make_df(STAB)})
    lines = bottom.analyze_evidence("600001")
    assert any("近26日最高收盘" in line for line in lines)


def test_full_scan_rejects_market_snapshot_older_than_local_calendar(tmp_db, monkeypatch):
    rows = [{"f12": "600001", "f14": "深跌股", "f2": 9.0, "f3": -2.0,
             "f8": 2.0, "f10": 1.5, "f100": "白酒"}]
    monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": "2026-12-10", "rows": rows})
    mock_window(monkeypatch, {"600001": make_df(DEEP)}, day="2026-12-11")
    with pytest.raises(history.HistoryUnavailable, match="滞后"):
        bottom.full_scan()
    assert bottom.watch_rows() == [] and get_setting(bottom.FULL_SCAN_KEY) is None
