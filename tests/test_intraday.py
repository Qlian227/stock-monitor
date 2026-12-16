"""做T盘中模块测试：计划生成/规则盯价/调度集成/LLM降级/T+1复盘/路由与渲染。不触网。"""
import json
from pathlib import Path

import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

from stock_monitor import intraday
from stock_monitor.analyzer import LLMError
from stock_monitor.db import get_db
from stock_monitor.datasource import em
from stock_monitor.web import routes

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"
env = Environment(loader=FileSystemLoader(TPL_DIR), autoescape=select_autoescape())
env.filters["money"] = routes.money  # 对齐 routes.py 注册的模板过滤器


def hist_df(dates, base=1300.0, spread=10.0):
    """合成日K：close 围绕 base 微动，high/low 差 spread。"""
    n = len(dates)
    closes = [base + (i % 5) - 2 for i in range(n)]
    return pd.DataFrame({
        "date": dates,
        "open": closes, "close": closes,
        "high": [c + spread / 2 for c in closes],
        "low": [c - spread / 2 for c in closes],
        "volume": [10000.0] * n,
    })


def insert_plan(symbol="600519", trade_date="2026-01-06", plan=None, status="active") -> int:
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO intraday_plans (symbol, trade_date, plan_json, status, created_at) "
            "VALUES (?, ?, ?, ?, '2026-01-06 09:25:00')",
            (symbol, trade_date, intraday.dumps(plan or intraday.build_plan(
                symbol, 100.0, 1000, 100.0, 2.0)), status),
        )
        return cur.lastrowid


def insert_event(plan_id, symbol="600519", event_type="dip_buy", trigger=98.0, actual=97.5,
                 created_at="2026-01-06 10:31:00", llm_confirmed=None) -> int:
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO intraday_events (plan_id, symbol, event_type, trigger_price, actual_price, "
            "llm_confirmed, advice_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (plan_id, symbol, event_type, trigger, actual, llm_confirmed, "规则提醒：测试", created_at),
        )
        return cur.lastrowid


class TestBuildPlan:
    def test_normal_formula(self):
        """cost=1300 qty=1000 昨收=1290 atr=1.8%：公式价与文本。"""
        p = intraday.build_plan("600519", 1300.0, 1000, 1290.0, 1.8, 2.1)
        assert p["low"] == pytest.approx(max(1300 * 0.982, 1290 * 0.964), abs=0.01)
        assert p["high"] == pytest.approx(min(1300 * 1.027, 1290 * 1.045), abs=0.01)
        assert p["stop"] == pytest.approx(p["low"] * 0.991, abs=0.01)
        assert p["neutral"] == [p["low"], p["high"]]
        assert p["half_qty"] == 500 and p["atr_source"] == "indicators"
        assert "持有 1000 股@成本1300" in p["advice_text"]
        assert "低吸参考" in p["advice_text"] and "昨日振幅 2.1%" in p["advice_text"]
        assert p["low"] <= 1300.0 < p["high"] < p["stop"] * 1.1 or p["stop"] < p["low"] < p["high"]

    def test_atr_missing_falls_back_default(self):
        p = intraday.build_plan("600519", 100.0, 1000, 100.0, None)
        assert p["atr_pct"] == 2.5 and p["atr_source"] == "default"
        assert "默认 2.5%" in p["basis"]
        assert p["low"] == pytest.approx(97.5) and p["high"] == pytest.approx(103.75)

    def test_low_capped_at_cost(self):
        """昨收远高于成本时，低吸价不得高于成本。"""
        p = intraday.build_plan("600519", 100.0, 1000, 140.0, 2.5)
        assert p["low"] <= 100.0
        assert p["stop"] < p["low"] <= p["high"]

    def test_high_atr_clamped_to_usable_band(self):
        """高波动股 ATR 封顶：600206 ATR 7.7% 时区间按 3% 算，价位当日可触发。"""
        p = intraday.build_plan("600206", 45.4, 100, 46.79, 7.7, 5.2, anchor=45.55)
        assert p["low"] == pytest.approx(max(45.4 * 0.97, 46.79 * 0.94), abs=0.01)   # ≈44.04
        assert p["high"] == pytest.approx(min(45.4 * 1.045, 46.79 * 1.075), abs=0.01)  # ≈47.44
        assert p["atr_pct"] == 7.7  # 展示用真实波动率保留
        assert "封顶" in p["basis"]
        assert -0.04 < p["low"] / p["cost"] - 1 < 0  # 低吸在成本 -4% 以内

    def test_dual_basis_percentages_in_text(self):
        """涨跌幅双基准标注：昨收（市场惯例）+ 成本（盈亏参照），并披露现价/竞价。"""
        p = intraday.build_plan("600206", 45.4, 100, 46.79, 7.7, 5.2, anchor=45.55)
        t = p["advice_text"]
        assert "昨收 46.79，现价/竞价 45.55" in t
        assert f"较昨收{p['low'] / 46.79 * 100 - 100:+.1f}%" in t
        assert f"较成本{p['low'] / 45.4 * 100 - 100:+.1f}%" in t
        assert f"较昨收{p['high'] / 46.79 * 100 - 100:+.1f}%" in t

    def test_anchor_prevents_instant_trigger_on_gaps(self):
        """跳空日：低吸必须低于现价、高抛必须高于现价，否则开盘即误触发。"""
        # 深度低开：现价 43.5 已低于成本锚价位 → 低吸被现价锚压到现价下方
        p = intraday.build_plan("600206", 45.4, 100, 46.79, 7.7, 5.2, anchor=43.5)
        assert p["low"] == pytest.approx(43.5 * (1 - 0.5 * 3.0 / 100), abs=0.01)
        assert p["low"] < 43.5
        # 高开：现价 48 高于规则高抛 → 高抛被现价锚抬到现价上方
        p2 = intraday.build_plan("600206", 45.4, 100, 46.79, 7.7, 5.2, anchor=48.0)
        assert p2["high"] == pytest.approx(max(min(45.4 * 1.045, 46.79 * 1.075), 48 * 1.015), abs=0.01)
        assert p2["low"] < 48.0 < p2["high"]


class TestReviewPlan:
    PLAN = intraday.build_plan("600206", 45.4, 100, 46.79, 7.7, 5.2, anchor=45.55)

    def _with_key(self, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "http://x", "model": "m", "timeout": 5})
        monkeypatch.setattr(intraday.ds, "fetch_daily", lambda s, bars=15: hist_df(
            pd.bdate_range(end="2026-09-10", periods=10).strftime("%Y-%m-%d"), base=46.0))

    def test_no_key_returns_rule_plan(self, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": ""})
        p = intraday.review_plan(dict(self.PLAN))
        assert p["llm_review"] is None and "LLM点评" not in p["advice_text"]
        assert p["low"] == 44.04

    def test_llm_adjusts_levels(self, monkeypatch):
        self._with_key(monkeypatch)
        monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a, **k: json.dumps({
            "suitable": True, "reason": "回踩9月4日前低支撑，适合低吸做T", "low": 44.5, "high": None}))
        p = intraday.review_plan(dict(self.PLAN))
        assert p["low"] == 44.5 and p["high"] == 47.44  # null 维持规则价
        assert p["stop"] == pytest.approx(44.5 * (1 - 0.5 * 3.0 / 100), abs=0.01)  # 止损随新低吸价重算
        assert p["llm_review"]["suitable"] is True
        assert "LLM点评：今日适合做T——回踩9月4日前低支撑" in p["advice_text"]

    def test_llm_rejects_day_keeps_levels(self, monkeypatch):
        self._with_key(monkeypatch)
        monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a, **k: json.dumps({
            "suitable": False, "reason": "单边破位下跌，做T接飞风险大", "low": None, "high": None}))
        p = intraday.review_plan(dict(self.PLAN))
        assert p["low"] == 44.04 and p["high"] == 47.44  # 价位不动
        assert "LLM点评：今日不适合做T——单边破位下跌" in p["advice_text"]

    def test_llm_invalid_adjustment_discarded(self, monkeypatch):
        """LLM 给的低价高于成本或高于现价（方向错误）→ 丢弃，维持规则价。"""
        self._with_key(monkeypatch)
        monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a, **k: json.dumps({
            "suitable": True, "reason": "x", "low": 48.0, "high": 40.0}))
        p = intraday.review_plan(dict(self.PLAN))
        assert p["low"] == 44.04 and p["high"] == 47.44 and p["stop"] == 43.38

    def test_llm_low_above_anchor_discarded(self, monkeypatch):
        """LLM 调的低吸价高于现价/竞价（会立即触发）→ 丢弃。"""
        self._with_key(monkeypatch)
        monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a, **k: json.dumps({
            "suitable": True, "reason": "x", "low": 45.8, "high": None}))
        p = intraday.review_plan(dict(self.PLAN))
        assert p["low"] == 44.04  # anchor=45.55，45.8 > 45.55 被拒

    def test_llm_error_falls_back_rule(self, monkeypatch):
        self._with_key(monkeypatch)
        def boom(*a, **k):
            raise LLMError("接口返回 400: invalid")
        monkeypatch.setattr(intraday.analyzer, "chat_llm", boom)
        p = intraday.review_plan(dict(self.PLAN))
        assert p["llm_review"] is None and "LLM点评" not in p["advice_text"]

    def test_terminology_clean(self):
        assert "当日买入又当日卖出" not in intraday.REVIEW_SYSTEM


class TestWatchPrice:
    PLAN = {"low": 1284.0, "high": 1322.0, "stop": 1277.0, "half_qty": 500}

    def test_cross_low_fires_dip_buy(self):
        e = intraday.watch_price("600519", self.PLAN, 1280.0)
        assert e["event_type"] == "dip_buy" and e["trigger_price"] == 1284.0
        assert e["actual_price"] == 1280.0

    def test_cross_high_fires_rally_sell(self):
        e = intraday.watch_price("600519", self.PLAN, 1325.0)
        assert e["event_type"] == "rally_sell" and e["trigger_price"] == 1322.0

    def test_stop_after_dip_fires_stop_exit(self):
        e = intraday.watch_price("600519", self.PLAN, 1276.0, fired_types={"dip_buy"})
        assert e["event_type"] == "stop_exit" and e["trigger_price"] == 1277.0

    def test_debounce_same_type_once(self):
        assert intraday.watch_price("600519", self.PLAN, 1280.0, fired_types={"dip_buy"}) is None
        assert intraday.watch_price("600519", self.PLAN, 1276.0, fired_types={"dip_buy", "stop_exit"}) is None
        assert intraday.watch_price("600519", self.PLAN, 1325.0, fired_types={"rally_sell"}) is None

    def test_neutral_zone_no_event(self):
        assert intraday.watch_price("600519", self.PLAN, 1300.0) is None
        # 跌破止损价但尚未低吸触发过：先发 dip_buy，不直接止损
        e = intraday.watch_price("600519", self.PLAN, 1270.0)
        assert e["event_type"] == "dip_buy"


@pytest.fixture
def plan_in_db(tmp_db, monkeypatch):
    """生成真实计划落库：mock 快照与日K、LLM 无 key（计划走规则路径），不触网。"""
    dates = pd.bdate_range(end="2026-09-10", periods=30).strftime("%Y-%m-%d")
    monkeypatch.setattr(em, "stock_spot", lambda s: {"prev_close": 1290.0, "price": 1291.0})
    monkeypatch.setattr(intraday.ds, "fetch_daily", lambda s, bars=140: hist_df(dates))
    monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": ""})
    with get_db() as db:
        db.execute("INSERT INTO watchlist (symbol, name, cost_price, quantity, added_at) "
                   "VALUES ('600519', '贵州茅台', 1300.0, 1000, '2026-09-01')")
    plan = intraday.generate_plan("600519")
    assert plan is not None
    return plan


class TestCycle:
    def test_generate_plan_persists(self, plan_in_db):
        row = intraday.get_plan("600519")
        assert row["status"] == "active"
        assert row["plan"]["low"] == plan_in_db["low"]
        assert row["plan"]["atr_source"] == "indicators"
        # 幂等：同日再生成覆盖同一行
        intraday.generate_plan("600519")
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM intraday_plans").fetchone()["n"] == 1

    def test_watch_cycle_fires_and_debounces(self, plan_in_db, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": ""})
        from datetime import datetime
        current = datetime.fromisoformat("2026-12-11T10:11:00+08:00")
        spot = {"600519": {"price": plan_in_db["low"] - 1, "pct_change": -2.0, "quote_time": current.timestamp()}}
        events = intraday.watch_cycle(spot_map=spot, now_cn=current)
        assert len(events) == 1 and events[0]["event_type"] == "dip_buy"
        assert events[0]["llm_confirmed"] is None  # 无 key 降级
        assert events[0]["advice_text"].startswith("规则提醒")
        with get_db() as db:
            row = db.execute("SELECT * FROM intraday_events").fetchone()
            assert row["trigger_price"] == plan_in_db["low"]
            assert row["llm_confirmed"] is None
        # 去抖：同价再跑一轮不重复落库
        assert intraday.watch_cycle(spot_map=spot, now_cn=current) == []
        assert intraday.watch_cycle(spot_map={"600519": {"price": 1300.0}}) == []

    def test_watch_cycle_no_plans(self, tmp_db):
        assert intraday.watch_cycle(spot_map={"600519": {"price": 100.0}}) == []

    def test_expire_plans(self, plan_in_db):
        assert intraday.expire_plans() == 1
        assert intraday.get_plan("600519")["status"] == "expired"
        assert intraday.expire_plans() == 0


class TestLLMConfirm:
    EVENT = {"event_type": "rally_sell", "trigger_price": 1322.0, "actual_price": 1324.0}
    PLAN = {"low": 1284.0, "high": 1322.0, "stop": 1277.0, "half_qty": 500, "cost": 1300.0}

    def test_no_key_degrades_to_rule(self, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key": ""})
        confirmed, advice = intraday.confirm_event(self.EVENT, self.PLAN, "600519")
        assert confirmed is None
        assert advice.startswith("规则提醒") and "1324" in advice

    def test_llm_400_degrades_to_rule(self, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "http://x", "model": "m", "timeout": 5})
        monkeypatch.setattr(intraday, "day_context", lambda s, d=None: {"vwap": 1300.0})
        def boom(*a, **k):
            raise LLMError("接口返回 400: invalid")
        monkeypatch.setattr(intraday.analyzer, "chat_llm", boom)
        confirmed, advice = intraday.confirm_event(self.EVENT, self.PLAN, "600519")
        assert confirmed is None and advice.startswith("规则提醒")

    def test_llm_confirm_success(self, monkeypatch):
        monkeypatch.setattr(intraday.analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "http://x", "model": "m", "timeout": 5})
        monkeypatch.setattr(intraday, "day_context", lambda s, d=None: {"vwap": 1300.0})
        monkeypatch.setattr(intraday.analyzer, "chat_llm",
                            lambda *a, **k: '{"confirmed": true, "reason": "放量回踩分时均价企稳"}')
        confirmed, advice = intraday.confirm_event(self.EVENT, self.PLAN, "600519")
        assert confirmed == 1
        assert advice.startswith("LLM确认") and "放量回踩" in advice

    def test_llm_temperature_is_02(self, monkeypatch):
        """LLM 确认调用温度 0.2。"""
        seen = {}
        monkeypatch.setattr(intraday.analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "http://x", "model": "m", "timeout": 5})
        monkeypatch.setattr(intraday, "day_context", lambda s, d=None: {"vwap": 1300.0})
        def fake_chat(system, user, cfg=None, temperature=0.3):
            seen["t"] = temperature
            return '{"confirmed": false, "reason": "缩量假拉升"}'
        monkeypatch.setattr(intraday.analyzer, "chat_llm", fake_chat)
        confirmed, advice = intraday.confirm_event(self.EVENT, self.PLAN, "600519")
        assert seen["t"] == 0.2 and confirmed == 0 and "LLM证伪" in advice


class TestMinuteSummary:
    def _fake_get(self, payload):
        class R:
            def raise_for_status(self): pass
            def json(self): return payload
        return lambda url, params=None, headers=None, timeout=None: R()

    def test_parse_vwap_and_guard(self, monkeypatch):
        payload = {"data": {"sh600519": {"data": {
            "data": ["0930 10.00 100 100000.00", "0931 10.20 200 200000.00"],
            "date": "20260911"}}}}
        monkeypatch.setattr(intraday.httpx, "get", self._fake_get(payload))
        m = intraday.minute_summary("600519", "2026-09-11")
        assert m["vwap"] == 10.0 and m["high"] == 10.2 and m["source"] == "tencent_minute"
        # 非当日数据不冒充当日
        assert intraday.minute_summary("600519", "2026-09-12") is None

    def test_request_failure_returns_none(self, monkeypatch):
        def fail(*a, **k):
            raise ConnectionError("down")
        monkeypatch.setattr(intraday.httpx, "get", fail)
        assert intraday.minute_summary("600519") is None


class TestT1Evaluate:
    def test_directions_next_close_only(self, tmp_db, monkeypatch):
        import numpy as np
        from types import SimpleNamespace
        from stock_monitor.datasource import history
        pid = insert_plan()
        for action in ("dip_buy", "rally_sell", "stop_exit"):
            insert_event(pid, event_type=action, trigger=98, actual=100)
        insert_event(pid, actual=0)
        days = ["2026-01-06", "2026-01-07"]
        panel = SimpleNamespace(dates=days, symbols=("600519",), close=np.array([[105., 55.]]),
                                previous=np.array([[100., 52.5]]), volume=np.ones((1,2)))
        monkeypatch.setattr(history, "panel", lambda: panel)
        monkeypatch.setattr(history, "closed_days", lambda: days[:1])
        assert intraday.evaluate_events_t1() == 0
        monkeypatch.setattr(history, "closed_days", lambda: days)
        panel.volume[0,1] = 0
        assert intraday.evaluate_events_t1() == 0
        panel.volume[0,1] = 1
        assert intraday.evaluate_events_t1() == 3
        rows = intraday.event_rows()
        assert [r["direction_pct"] for r in rows]==[None,-10.,-10.,10.]
        assert rows[-1]["day"]==days[-1]
        assert intraday.evaluate_events_t1()==0

    def test_stats_hit_rate(self, tmp_db):
        pid = insert_plan()
        for result in (0.8, 1.2, -0.3, 0.4, None):
            event_id = insert_event(pid)
            if result is not None:
                with get_db() as db:
                    db.execute("INSERT INTO intraday_outcomes VALUES (?, '2026-01-07', ?)",(event_id,result))
        assert intraday.t1_stats()==dict(n_events=5,n_evaluated=4,n_effective=2,hit_rate=50.0)


def test_missing_evidence_skip_model(monkeypatch):
    monkeypatch.setattr(intraday.analyzer, "llm_config", lambda: {"api_key":"k"})
    monkeypatch.setattr(intraday, "day_context", lambda *a: None)
    monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a,**kw: pytest.fail("无行情不应调模型"))
    assert intraday.confirm_event(TestLLMConfirm.EVENT,TestLLMConfirm.PLAN,"600519")[0] is None
    assert intraday.review_plan(TestReviewPlan.PLAN, pd.DataFrame()) == TestReviewPlan.PLAN


@pytest.mark.parametrize("flag,reason", [("false","无效"), (1,"无效"), (True,"  "), (False, 1)])
def test_boolean_and_reason_must_be_strict(monkeypatch,flag,reason):
    TestReviewPlan()._with_key(monkeypatch)
    monkeypatch.setattr(intraday, "day_context", lambda *a: {"vwap":1300})
    monkeypatch.setattr(intraday.analyzer, "chat_llm", lambda *a, **k:
                        json.dumps(dict(confirmed=flag,suitable=flag,reason=reason,low=44.5)))
    assert intraday.confirm_event(TestLLMConfirm.EVENT,TestLLMConfirm.PLAN,"600519")[0] is None
    assert intraday.review_plan(TestReviewPlan.PLAN)==TestReviewPlan.PLAN


@pytest.mark.parametrize("suitable,high", [(False,48), (True,float("inf")), (True,float("nan"))])
def test_rejection_or_nonfinite_levels_never_adjust(monkeypatch,suitable,high):
    TestReviewPlan()._with_key(monkeypatch)
    monkeypatch.setattr(intraday.analyzer,"chat_llm",lambda *a,**k:
                        json.dumps(dict(suitable=suitable,reason="拒绝",low=44.5,high=high)))
    result=intraday.review_plan(TestReviewPlan.PLAN)
    assert result["neutral"]==TestReviewPlan.PLAN["neutral"]


class TestRoutes:
    def test_tplan_route_generates(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.intraday, "get_plan", lambda s: None)
        monkeypatch.setattr(routes.intraday, "generate_plan", lambda s: {"advice_text": "TESTPLAN-低吸参考"})
        resp = routes.watchlist_tplan("600519")
        assert resp.status_code == 303
        assert "TESTPLAN" in resp.headers["location"]

    def test_tplan_route_without_holding(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.intraday, "get_plan", lambda s: None)
        monkeypatch.setattr(routes.intraday, "generate_plan", lambda s: None)
        resp = routes.watchlist_tplan("600519")
        assert resp.status_code == 303 and "err" in resp.headers["location"]
        assert "%E6%8C%81%E4%BB%93" in resp.headers["location"]  # 「持仓」URL 编码

    def test_intraday_events_json(self, tmp_db):
        pid = insert_plan(trade_date="2026-01-06")
        insert_event(pid, created_at=intraday.now())  # today_events 只取当日事件
        resp = routes.intraday_events()
        data = json.loads(resp.body)
        assert len(data["events"]) == 1
        assert data["events"][0]["event_type"] == "dip_buy"
        assert data["events"][0]["plan_status"] == "active"
        assert "time" in data

    def test_review_route_context(self, tmp_db):
        pid = insert_plan()
        insert_event(pid)
        resp = routes.review(_fake_request())
        assert resp.status_code == 200
        assert resp.context["tstats"]["n_events"] == 1
        assert resp.context["trows"][0]["event_type"] == "dip_buy"


def _fake_request():
    from starlette.requests import Request

    scope = {"type": "http", "method": "GET", "path": "/review", "scheme": "http",
             "server": ("testserver", 80), "query_string": b"", "headers": []}
    return Request(scope)


class TestDashboardRender:
    def _render(self, rows, t_events=()):
        return env.get_template("monitor.html").render(
            llm_ok=True, cost_min=0.1, cost_max=0.2,
            rows=rows, badge={"buy": "买入", "hold": "观望", "avoid": "回避"},
            hbadge={"exit": ("avoid", "离场"), "reduce": ("hold", "减仓"), "hold": ("buy", "持有")},
            t_events=list(t_events), t_event_label=intraday.EVENT_LABEL,
            err=None, msg=None,
        )

    def test_tplan_button_for_holders(self):
        html = self._render([
            {"symbol": "600519", "name": "贵州茅台", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": 1300.0, "quantity": 1000.0,
             "entry_date": "2026-09-01", "halted": False, "latest_analysis": None},
        ])
        assert "/watchlist/600519/tplan" in html and "做T" in html
        # 无持仓行不显示做T按钮
        html2 = self._render([
            {"symbol": "000858", "name": "五粮液", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": None, "quantity": None,
             "entry_date": None, "halted": False, "latest_analysis": None},
        ])
        assert "tplan" not in html2

    def test_holding_cell_compact_details(self):
        """持仓列默认收起：有持仓=摘要+做T+改持仓入口；无持仓=只显示记持仓，不再常驻一排空输入框。"""
        html = self._render([
            {"symbol": "600519", "name": "贵州茅台", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": 1300.0, "quantity": 1000.0,
             "entry_date": "2026-09-01", "halted": False, "latest_analysis": None},
        ])
        assert '<details class="hold-edit"' in html and "改持仓" in html and "做T" in html
        html2 = self._render([
            {"symbol": "000858", "name": "五粮液", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": None, "quantity": None,
             "entry_date": None, "halted": False, "latest_analysis": None},
        ])
        assert '<details class="hold-edit"' in html2 and "记持仓" in html2
        assert "tplan" not in html2  # 无持仓行不得出现做T入口

    def test_event_alert_bar(self):
        events = [{
            "id": 1, "symbol": "600519", "event_type": "dip_buy", "trigger_price": 1284.0,
            "actual_price": 1283.0, "llm_confirmed": None,
            "advice_text": "规则提醒：现价 1283 触及低吸参考 1284", "created_at": "2026-09-11 10:31:00",
            "plan_status": "active",
        }]
        html = self._render([], t_events=events)
        assert "低吸触发" in html and "规则提醒" in html and "1283" in html
        # 策略与做T事件共用提醒条
        assert "策略与做T提醒" in html
        # LLM 确认状态徽章
        events[0]["llm_confirmed"] = 1
        assert "LLM已确认" in self._render([], t_events=events)
        events[0]["llm_confirmed"] = 0
        assert "LLM证伪" in self._render([], t_events=events)
        # 无事件不渲染提醒条（tbar 元素不存在；JS 常量文本除外）
        assert 'id="tbar"' not in self._render([])

    def test_alert_bar_terminology(self):
        """术语铁律：文案不得出现「当日买入又当日卖出」表述。"""
        events = [{
            "id": 1, "symbol": "600519", "event_type": "rally_sell", "trigger_price": 1322.0,
            "actual_price": 1323.0, "llm_confirmed": 1,
            "advice_text": intraday.rule_advice(
                {"event_type": "rally_sell", "trigger_price": 1322.0, "actual_price": 1323.0},
                {"low": 1284.0, "high": 1322.0, "half_qty": 500}),
            "created_at": "2026-09-11 10:31:00", "plan_status": "active",
        }]
        html = self._render([], t_events=events)
        assert "当日买入又当日卖出" not in html
        plan = intraday.build_plan("600519", 1300.0, 1000, 1290.0, 1.8, 2.1)
        assert "当日买入又当日卖出" not in plan["advice_text"]
        assert "当日买入又当日卖出" not in intraday.CONFIRM_SYSTEM


def test_no_intraday_signal_from_stale_quote(plan_in_db, monkeypatch):
    monkeypatch.setattr(intraday, "confirm_event", lambda *args:pytest.fail("缺报价时间不能确认"))
    assert not intraday.watch_cycle({"600519":{"price":plan_in_db["low"]-1}})
    assert not intraday.watch_cycle({"600519":{"price":plan_in_db["low"]-1,"quote_time":1234}})
