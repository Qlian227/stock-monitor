"""批次二第一段测试（DECISION-5 今日要点 / DECISION-6 自选股重点化 / DECISION-10 冷启动 + 批次一挂账），全离线 mock。"""
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, intraday, scheduler, trading_days
from stock_monitor.datasource import kline
from stock_monitor.db import dumps, get_db, get_setting, loads, set_setting, today
from stock_monitor.main import app
from stock_monitor.review import evaluator as evaluator_mod
from stock_monitor.web import home, routes

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器/预热线程）

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """看板相关路由默认离线：交易日历 mock、行情概览 mock、缓存清空。"""
    monkeypatch.setattr(routes.em, "batch_spot", lambda symbols, **kwargs: {})
    monkeypatch.setattr(kline, "batch_spot", lambda symbols, **kwargs: {})
    monkeypatch.setattr(routes.stock, "fetch_spot", lambda symbol: {})
    monkeypatch.setattr(routes.em, "all_boards", dict)
    monkeypatch.setattr(routes.market, "halted_symbols", set)
    monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
    monkeypatch.setattr(routes.market, "market_overview",
                        lambda: {"china": [], "overseas": [], "usdcny": None})
    routes.cache._cache.clear()
    yield
    routes.cache._cache.clear()


def _insert_symbol(symbol="600519", name="贵州茅台"):
    with get_db() as db:
        db.execute("INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, datetime('now','localtime'))",
                   (symbol, name))


def _insert_analysis(symbol="600519", name="贵州茅台", decision="buy", version="v1",
                     created=None, reasons=None, holder_action=None):
    with get_db() as db:
        db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     strategy_version, snapshot, holder_action, entry_trigger, created_at)
               VALUES (?, ?, ?, 0.6, ?, '[]', 's', ?, '{}', ?, '', ?)""",
            (symbol, name, decision, dumps(reasons or []), version, holder_action,
             created or f"{today()} 15:30:00"))


def _mock_cycle(monkeypatch, *, analyze=None, evaluate=5, t1=0):
    """日循环依赖全部 mock（零 LLM / 零网络）。"""
    monkeypatch.setattr(analyzer, "analyze",
                        analyze or (lambda symbol: {"id": 1, "symbol": symbol, "decision": "buy",
                                                    "confidence": 0.6, "name": "贵州茅台"}))
    monkeypatch.setattr(evaluator_mod, "evaluate_pending", lambda: evaluate)
    monkeypatch.setattr(intraday, "evaluate_events_t1", lambda: t1)


class TestDailyCycleKey:
    """DECISION-5：run_daily_cycle 完成时写 daily_cycle_at（手动全量与定时 15:20 共用）。"""

    def test_writes_key_on_completion(self, tmp_db, monkeypatch):
        _insert_symbol()
        _mock_cycle(monkeypatch, t1=2)
        scheduler.run_daily_cycle()
        data = loads(get_setting("daily_cycle_at"))
        assert data["date"] == today() and "time" in data
        assert data["analyzed"] == 1 and data["errors"] == 0
        assert data["t1_evaluated"] == 2
        assert data["evaluated"] == 5

    def test_errors_recorded_but_key_still_written(self, tmp_db, monkeypatch):
        """逐只失败计入 errors 仍算"完成（带失败）"：键照写，看板如实展示失败数。"""
        _insert_symbol()

        def boom(symbol):
            raise RuntimeError("llm down")

        _mock_cycle(monkeypatch, analyze=boom)
        res = scheduler.run_daily_cycle()
        assert res["analyzed"] == 0 and res["errors"] == 1
        data = loads(get_setting("daily_cycle_at"))
        assert data["errors"] == 1 and data["analyzed"] == 0

    def test_key_not_written_when_crash_midway(self, tmp_db, monkeypatch):
        """防半程：复盘抛错 = 整轮未完成，不写键（看板显示"今日未跑"，不冒充已跑）。"""
        _insert_symbol()

        def boom():
            raise RuntimeError("review down")

        _mock_cycle(monkeypatch)
        monkeypatch.setattr(evaluator_mod, "evaluate_pending", boom)
        with pytest.raises(RuntimeError):
            scheduler.run_daily_cycle()
        assert get_setting("daily_cycle_at") is None


class TestTodayBrief:
    """DECISION-5：A1 今日要点区聚合逻辑（三态 / 盘前态 / mock 剔除）。"""

    def test_cycle_missing_state(self, tmp_db):
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 15, 0))
        assert b["cycle"] == {"state": "missing"}

    def test_cycle_run_today(self, tmp_db):
        set_setting("daily_cycle_at", dumps({"date": today(), "time": "15:36", "analyzed": 7, "errors": 1,
                                             "symbols": 8, "evaluated": 5, "t1_evaluated": 0}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["cycle"]["state"] == "run" and b["cycle"]["analyzed"] == 7
        assert b["cycle"]["evaluated"] == 5 and b["cycle"]["errors"] == 1

    def test_cycle_not_run_when_key_is_stale(self, tmp_db):
        set_setting("daily_cycle_at", dumps({"date": "2026-09-14", "time": "15:36", "analyzed": 7,
                                             "errors": 0, "symbols": 8, "evaluated": 5}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["cycle"]["state"] == "not_run" and b["cycle"]["last_date"] == "2026-09-14"

    def test_premarket_shows_yesterday_only(self, tmp_db):
        """盘前态：只承诺昨日决策摘要 + 做T计划 09:25 生成，不查"今日"内容（N-1 教训）。"""
        _insert_analysis(created="2026-09-14 15:21:00", decision="buy")
        _insert_analysis(created="2026-09-14 15:24:00", decision="hold")
        _insert_analysis(created=f"{today()} 08:00:00", decision="avoid")
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 8, 50))
        assert b["premarket"] is True
        assert (b["yesterday"]["date"], b["yesterday"]["n"], b["yesterday"]["buys"]) == ("2026-09-14", 2, 1)
        assert b["yesterday"]["holdings"] == []  # 昨日决策均非持仓股（L4B-1 持仓明细为空）
        assert "09:25" in b["tplan_note"]
        assert b["n_today"] == 0 and not b["buys"]  # 不制造盘前空头内容

    def test_today_decisions_with_buy(self, tmp_db):
        _insert_analysis(decision="hold")
        _insert_analysis(symbol="000858", name="五粮液", decision="buy",
                         reasons=["缩量回踩MA20", "板块转强", "第三条不该出现"], holder_action="hold")
        _insert_analysis(symbol="002674", name="曙光股份", decision="avoid")
        _insert_analysis(version="mock", decision="buy")  # mock 不进今日要点（DECISION-1 口径）
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["n_today"] == 3 and b["n_buy"] == 1
        buy = b["buys"][0]
        assert buy["name"] == "五粮液" and len(buy["reasons"]) == 2  # 一句话理由取前 1~2 条

    def test_no_buys_when_all_decisions_hold_or_avoid(self, tmp_db):
        _insert_analysis(decision="hold")
        _insert_analysis(symbol="000858", name="五粮液", decision="avoid")
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["n_today"] == 2 and b["n_buy"] == 0 and b["buys"] == []

    def test_threshold_progress_present(self, tmp_db):
        from stock_monitor import iterate

        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["threshold"] is not None
        assert b["threshold"]["days_total"] == iterate.MIN_TRADE_DAYS  # 口径保持现状（B3 才改）
        assert b["threshold"]["tracked_total"] == iterate.MIN_TRACKED_DECISIONS


class TestWatchlistOrder:
    """DECISION-6：行序纯函数（持仓 > 今日新决策 > 今日异动 > 其他；异动口径写死）。"""

    def _row(self, **kw):
        row = {"symbol": "600519", "cost_price": None, "quantity": None, "spot": None,
               "indicators": None, "latest_analysis": None}
        row.update(kw)
        return row

    def _today_analysis(self, version="v1"):
        return {"created_at": f"{today()} 10:00:00", "strategy_version": version}

    def test_group_priority_order(self):
        holding = self._row(cost_price=45.4, quantity=100)
        today_dec = self._row(latest_analysis=self._today_analysis())
        active_pct = self._row(spot={"pct_change": -3.2})
        active_vr = self._row(indicators={"volume_ratio": 2.5})
        normal = self._row()
        rows = [normal, active_vr, active_pct, today_dec, holding]
        rows.sort(key=routes._row_group)
        # 组序正确即可；同组内由稳定排序保持 added_at DESC（输入序），不做跨组硬编码断言
        assert [routes._row_group(r) for r in rows] == [0, 1, 2, 2, 3]
        assert rows[0] is holding and rows[1] is today_dec and rows[-1] is normal

    def test_active_boundaries(self):
        assert routes._row_group(self._row(spot={"pct_change": 2.99})) == 3
        assert routes._row_group(self._row(spot={"pct_change": -3.0})) == 2  # |涨跌幅| ≥ 3% 含边界
        assert routes._row_group(self._row(indicators={"volume_ratio": 1.99})) == 3
        assert routes._row_group(self._row(indicators={"volume_ratio": 2.0})) == 2  # 量比 ≥ 2 含边界

    def test_today_decision_requires_today_and_non_mock(self):
        assert routes._row_group(self._row(latest_analysis={"created_at": "2026-09-01 10:00:00",
                                                            "strategy_version": "v1"})) == 3
        assert routes._row_group(self._row(latest_analysis=self._today_analysis(version="mock"))) == 3

    def test_holding_wins_over_everything(self):
        assert routes._row_group(self._row(cost_price=1.0, quantity=1,
                                           latest_analysis=self._today_analysis())) == 0


class TestTechSummary:
    """DECISION-6：技术面一句话结论纯函数（转强/转弱/震荡；不承诺"背离"）。"""

    def test_missing_indicators(self):
        text, title, cls = routes._tech_summary(None)
        assert text == "—" and title == "" and cls == "muted"

    def _ind(self, **kw):
        ind = {"ma_bullish": True, "macd_cross": None, "macd_hist": 0.5,
               "rsi14": 38.0, "volume_ratio": 1.5, "pct_change_5d": 2.3}
        ind.update(kw)
        return ind

    def test_bullish_golden(self):
        text, title, cls = routes._tech_summary(self._ind(macd_cross="golden"))
        assert text.startswith("转强") and "金叉" in text and "RSI38" in text and cls == "up"
        assert "5日 +2.3%" in title and "量比 1.5" in title  # 原始数值进 title

    def test_bearish_dead(self):
        text, _, cls = routes._tech_summary(self._ind(ma_bullish=False, macd_cross="dead",
                                                      macd_hist=-0.5, rsi14=22.0))
        assert text.startswith("转弱") and "死叉" in text and cls == "down"

    def test_bullish_red_hist_no_cross(self):
        text, _, _ = routes._tech_summary(self._ind())
        assert text.startswith("转强") and "金叉" not in text

    def test_bullish_green_hist_is_neutral(self):
        text, _, cls = routes._tech_summary(self._ind(macd_hist=-0.3, rsi14=45.0))
        assert text.startswith("震荡") and cls == "muted"

    def test_bearish_green_hist(self):
        text, _, _ = routes._tech_summary(self._ind(ma_bullish=False, macd_hist=-0.2, rsi14=None))
        assert text.startswith("转弱") and "RSI" not in text  # 指标缺失该段不出现在结论里

    def test_bearish_golden_is_neutral(self):
        text, _, _ = routes._tech_summary(self._ind(ma_bullish=False, macd_cross="golden", macd_hist=0.1))
        assert text.startswith("震荡")  # 空头排列下的金叉不轻许"转强"

    def test_title_carries_raw_values(self):
        _, title, _ = routes._tech_summary(self._ind(ma_bullish=False, macd_cross="dead",
                                                     macd_hist=-0.4, rsi14=22.0,
                                                     volume_ratio=0.8, pct_change_5d=-4.1))
        assert "MACD柱 -0.4" in title and "RSI14 22.0" in title and "5日 -4.1%" in title


class TestColdStart:
    """DECISION-10：骨架兜底 + 后台预热容错。"""

    def test_skeleton_when_ctx_cold(self, tmp_db, monkeypatch):
        warmed = []
        _insert_symbol()
        monkeypatch.setattr(routes, "_warm_async", lambda syms: warmed.extend(syms))
        routes.cache._cache.clear()
        r = client.get("/monitor")
        assert r.status_code == 200
        assert "行情加载中" in r.text and 'data-loading="1"' in r.text
        assert 'id="tech-600519"' in r.text and 'id="price-600519"' in r.text
        assert 'src="/static/monitor.js?v=styles"' in r.text
        assert "/monitor/context" in client.get("/static/monitor.js").text
        assert warmed == ["600519"]  # 骨架同时触发后台预热

    def test_warm_fills_cache_and_page(self, tmp_db, monkeypatch):
        _insert_symbol()
        ctx = {"spot": {"price": 14.0, "pct_change": 2.1},
               "indicators": {"ma_bullish": True, "macd_cross": "golden", "macd_hist": 0.5,
                              "rsi14": 38.0, "volume_ratio": 1.5, "pct_change_5d": 2.3},
               "name": "贵州茅台", "industry": "白酒", "halted": False}
        monkeypatch.setattr(routes.market, "dashboard_context", lambda symbol: ctx)
        routes.cache._cache.clear()
        assert routes.warm_dashboard_cache() == {"ok": 1, "fail": 0, "total": 1}
        r = client.get("/monitor")
        assert "行情加载中" not in r.text and "14.0" in r.text
        assert "转强 · 金叉 · RSI38" in r.text  # 技术面结论列上屏
        assert 'class="row-other"' in r.text  # 行语义 class 供 A5 复用

    def test_warm_tolerates_per_symbol_failure(self, tmp_db, monkeypatch):
        _insert_symbol()

        def boom(symbol):
            raise RuntimeError("source down")

        monkeypatch.setattr(routes.market, "dashboard_context", boom)
        routes.cache._cache.clear()
        res = routes.warm_dashboard_cache()
        assert res == {"ok": 0, "fail": 1, "total": 1}  # 单只失败不中断

    def test_warm_counts_degraded_as_fail(self, tmp_db, monkeypatch):
        """数据源整体故障的降级 ctx（无快照）计为 fail 并告警，不再假报「11 成功 / 0 失败」。

        2026-09-23 东财断连日：预热把 spot=None 的空壳计入 ok，日志误导排查。
        """
        _insert_symbol()
        monkeypatch.setattr(
            routes.market, "dashboard_context",
            lambda symbol: {"spot": None, "indicators": None},
        )
        routes.cache._cache.clear()
        assert routes.warm_dashboard_cache() == {"ok": 0, "fail": 1, "total": 1}

    def test_ctx_does_not_cache_degraded(self, tmp_db, monkeypatch):
        """全源降级 ctx（行情+指标双缺）不写缓存：下次访问/预热立即重试而非钉死在 TTL 里。"""
        monkeypatch.setattr(
            routes.market, "dashboard_context",
            lambda symbol: {"symbol": "600519", "spot": None, "indicators": None},
        )
        routes.cache._cache.clear()
        assert routes.warm_dashboard_cache(["600519"])["fail"]==1
        assert routes.cache.peek("ctx:600519") is None  # 降级产物不占缓存
        monkeypatch.setattr(
            routes.market, "dashboard_context",
            lambda symbol: {"spot": {"price": 1.0}, "indicators": {"ma_bullish": True}},
        )
        assert routes.warm_dashboard_cache(["600519"])["ok"]==1
        assert routes.cache.peek("ctx:600519") is not None  # 正常数据照常缓存

    def test_warm_async_runs_in_background(self, tmp_db, monkeypatch):
        import threading

        done = threading.Event()
        seen = {}

        def fake_ctx(symbol):
            seen["symbol"] = symbol
            done.set()
            return {}

        monkeypatch.setattr(routes.market, "dashboard_context", fake_ctx)
        routes.cache._cache.clear()
        routes._warm_async(["600519"])
        assert done.wait(timeout=5) and seen["symbol"] == "600519"


class TestQuotesDecisionPayload:
    """DECISION-6：/quotes 轮询带最新决策摘要（新决策 ≤10 秒局部上屏的数据源）。"""

    def test_quotes_carries_decisions(self, tmp_db, monkeypatch):
        _insert_symbol()
        _insert_analysis(decision="buy", holder_action="hold")
        monkeypatch.setattr(routes.em, "batch_spot", lambda symbols, **kwargs: {"600519": {"price": 1.0, "pct_change": 0.5}})
        routes.cache._cache.clear()
        body = client.get("/quotes").json()
        dec = body["decisions"]["600519"]
        assert dec["decision"] == "buy" and "id" in dec and "created_at" in dec
        assert "entry_trigger" in dec  # JS 重建单元格与模板同构

    def test_quotes_refresh_also_carries_decisions(self, tmp_db, monkeypatch):
        _insert_symbol()
        _insert_analysis()
        monkeypatch.setattr(routes.em, "batch_spot", lambda symbols, **kwargs: {})
        body = client.post("/quotes/refresh").json()
        assert "600519" in body["decisions"]

    def test_quotes_degrades_to_200_when_source_down(self, tmp_db, monkeypatch):
        """行情源故障（东财断连）时 /quotes 返回 200 + ok:false，不再 500 被前端静默吞掉。

        2026-09-23 故障日：batch_spot 抛 RemoteProtocolError 未捕获 → 123 次 500，
        轮询端只 catch 不重试，价格列在故障期完全无法更新。
        """
        _insert_symbol()
        _insert_analysis()

        def boom(symbols, **kwargs):
            raise RuntimeError("server disconnected")

        monkeypatch.setattr(routes.em, "batch_spot", boom)
        routes.cache._cache.clear()
        r = client.get("/quotes")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False and body["quotes"] == {}
        assert "600519" in body["decisions"]  # 决策摘要不依赖行情源，照常返回

    def test_quotes_refresh_degrades_too(self, tmp_db, monkeypatch):
        _insert_symbol()

        def boom(symbols, **kwargs):
            raise RuntimeError("server disconnected")

        monkeypatch.setattr(routes.em, "batch_spot", boom)
        r = client.post("/quotes/refresh")
        assert r.status_code == 200
        assert r.json()["ok"] is False

    def test_quotes_backfills_batch_missing_symbol(self, tmp_db, monkeypatch):
        """东财批量接口丢行时用腾讯批量补齐，单股故障不拖住整页。"""
        _insert_symbol("600519")
        monkeypatch.setattr(routes.em, "batch_spot", lambda symbols, **kwargs: {})  # 极端：整批无行
        monkeypatch.setattr(kline, "batch_spot",
                            lambda syms: {"600519": {"price": 12.34, "pct_change": 1.2, "name": "贵州茅台"}})
        routes.cache._cache.clear()
        body = client.get("/quotes").json()
        assert body["ok"] is True
        assert body["quotes"]["600519"]["price"] == 12.34

    def test_quotes_backfill_failure_stays_quiet(self, tmp_db, monkeypatch):
        """腾讯补齐失败时留空，不返回 500。"""
        _insert_symbol("600519")
        monkeypatch.setattr(routes.em, "batch_spot", lambda symbols, **kwargs: {})

        def boom(s):
            raise RuntimeError("down")

        monkeypatch.setattr(kline, "batch_spot", boom)
        routes.cache._cache.clear()
        r = client.get("/quotes")
        assert r.status_code == 200
        assert r.json()["quotes"] == {}


class TestDashboardRender:
    """看板整页渲染断言（真 TestClient 走路由聚合路径）。"""

    @pytest.fixture(autouse=True)
    def _home_feeds(self, monkeypatch):
        routes.cache.store("listings:market", 60, {})
        routes.cache.store("listings:boards", 60, {})
        self.now = datetime(2026, 9, 15, 16)
        monkeypatch.setattr(home, "today", lambda: self.now.date().isoformat())
        monkeypatch.setattr(routes, "today", home.today)
        routes.cache.store(f"calendar:{home.today()}", 60, True)
        monkeypatch.setattr(home, "_today_brief",
                            lambda **kw: routes._today_brief(now_dt=self.now, **kw))

    def _get(self):
        return client.get("/")

    def test_cycle_run_state_renders(self, tmp_db):
        set_setting("daily_cycle_at", dumps({"date": home.today(), "time": "15:36", "analyzed": 7, "errors": 0,
                                             "symbols": 8, "evaluated": 5, "t1_evaluated": 0}))
        r = self._get()
        assert "今日日循环已跑" in r.text and "15:36" in r.text
        assert "分析 7 只" in r.text and "评估 5 条" in r.text

    def test_cycle_missing_renders_honest_text(self, tmp_db):
        r = self._get()
        assert "暂无日循环执行记录" in r.text
        assert "未知" not in r.text.split("今日要点")[1].split("</div>")[0]  # 不显示误导性的"未知"

    def test_premarket_renders_yesterday_summary(self, tmp_db):
        _insert_analysis(created="2026-09-14 15:21:00", decision="hold")
        self.now = datetime(2026, 9, 15, 8, 50)
        html = self._get().text
        assert "昨日决策摘要" in html and "2026-09-14" in html and "今日新决策" not in html

    def test_independent_title(self, tmp_db):
        assert "<title>首页" in self._get().text
        assert "<title>自选监控" in client.get("/monitor").text


class TestBatch1Debts:
    """批次一红队挂账兑现（L4-1/L4-3/L4-5/L4-7 对应项）。"""

    def post(self, url, data=None):
        return client.post(url, data=data, follow_redirects=False)

    def _loc(self, r):
        from urllib.parse import unquote

        assert r.status_code == 303, r.status_code
        return unquote(r.headers["location"])

    # —— 挂账1：/bottom/watch 无效代码拦截（与 T3 同款人话报错）
    def test_bottom_watch_rejects_name_fallback(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_name", lambda s: "999999")  # 行情源查无 → 回退代码本身
        loc = self._loc(self.post("/bottom/watch", data={"symbol": "999999"}))
        assert "err=" in loc and "查无此股" in loc
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist").fetchone()["n"] == 0

    def test_bottom_watch_rejects_bad_format(self, tmp_db):
        loc = self._loc(self.post("/bottom/watch", data={"symbol": "abc123"}))
        assert "err=" in loc and "代码格式无效" in loc

    def test_bottom_watch_valid_code_passes_through(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds
        from stock_monitor import bottom as bottom_mod

        monkeypatch.setattr(ds, "fetch_name", lambda s: "深跌股A")
        seen = {}

        def fake_watch_add(symbol, name):
            seen.update(symbol=symbol, name=name)
            return True, "已加入观察：深跌股A"

        monkeypatch.setattr(bottom_mod, "watch_add", fake_watch_add)
        loc = self._loc(self.post("/bottom/watch", data={"symbol": "600519"}))
        assert "msg=" in loc and "已加入观察" in loc
        assert seen == {"symbol": "600519", "name": "深跌股A"}

    def test_bottom_watch_source_down_no_raw_exception(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds

        def boom(symbol):
            raise RuntimeError("conn refused to push2his")

        monkeypatch.setattr(ds, "fetch_name", boom)
        loc = self._loc(self.post("/bottom/watch", data={"symbol": "600519"}))
        assert "err=" in loc and "行情源暂时不可用" in loc
        assert "conn refused" not in loc  # 不拼原始异常

    # —— 挂账3：/review「含测试数据」开关仅在有 mock 数据时渲染
    def test_review_switch_hidden_without_mock(self, tmp_db):
        r = client.get("/review")
        assert 'href="/review?mock=1"' not in r.text  # 无 mock 不渲染开关

    def test_review_switch_shown_with_mock(self, tmp_db):
        _insert_analysis(version="mock")
        r = client.get("/review")
        assert 'href="/review?mock=1"' in r.text

    # —— 挂账4：/analyses mock 决策行加「测试」徽章
    def test_analyses_mock_badge(self, tmp_db):
        _insert_analysis(decision="hold")
        _insert_analysis(symbol="000858", name="五粮液", decision="buy", version="mock")
        r = client.get("/analyses")
        assert r.text.count('>测试</span>') == 1  # 仅 mock 行有徽章

    # —— 挂账5：toast 9s + 积压强刷 + 扣住小字（base.html 护栏）
    def test_base_html_guards(self):
        base = (TPL_DIR / "base.html").read_text() + (TPL_DIR.parent / "static/app.js").read_text()
        assert "9000" in base  # toast 时长 4.5s → 9s
        assert "pendingFlush.length > 3" in base and "60000" in base  # 积压强刷兜底
        assert 'id="pending-hint"' in base and "updatePendingHint" in base  # 扣住小字提示
        assert "条通知等您离开输入框后显示" in base

    def test_dashboard_template_guards(self):
        home = (TPL_DIR / "_home.html").read_text()
        assert 'id="today-brief"' in home and 'href="/monitor"' in home
        watch = (TPL_DIR / "monitor.html").read_text()
        js = (TPL_DIR.parent / "static/monitor.js").read_text()
        css = (TPL_DIR.parent / "static/monitor.css").read_text()
        assert set(routes.ROW_CLS.values()) == {"row-holding", "row-today", "row-active", "row-other"}
        assert "r.row_cls" in watch
        for cls in ("cell-price", "cell-tech", "cell-decision", "cell-ops"):
            assert cls in watch
        assert "data-fp" in watch and "decCellHTML" in js
        assert ".m-remove { margin-left:" in css
