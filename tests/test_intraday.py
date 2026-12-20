"""做T盘中模块测试：计划生成/规则盯价/调度集成/LLM降级/T+1复盘/路由与渲染。不触网。"""

import json
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from stock_monitor import intraday
from stock_monitor.db import get_db
from stock_monitor.web import routes

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"
env = Environment(loader=FileSystemLoader(TPL_DIR), autoescape=select_autoescape())
env.globals.update(routes.templates.env.globals)
env.filters["money"] = routes.money  # 对齐 routes.py 注册的模板过滤器


def hist_df(dates, base=1300.0, spread=10.0):
    """合成日K：close 围绕 base 微动，high/low 差 spread。"""
    n = len(dates)
    closes = [base + (i % 5) - 2 for i in range(n)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "close": closes,
            "high": [c + spread / 2 for c in closes],
            "low": [c - spread / 2 for c in closes],
            "volume": [10000.0] * n,
        }
    )


def insert_plan(
    symbol="600519", trade_date="2026-01-06", plan=None, status="active"
) -> int:
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO intraday_plans (symbol, trade_date, plan_json, status, created_at) "
            "VALUES (?, ?, ?, ?, '2026-01-06 09:25:00')",
            (
                symbol,
                trade_date,
                intraday.dumps(plan or {"symbol": symbol, "version": 1}),
                status,
            ),
        )
        return cur.lastrowid


def insert_event(
    plan_id,
    symbol="600519",
    event_type="dip_buy",
    trigger=98.0,
    actual=97.5,
    created_at="2026-01-06 10:31:00",
    llm_confirmed=None,
) -> int:
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO intraday_events (plan_id, symbol, event_type, trigger_price, actual_price, "
            "llm_confirmed, advice_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                plan_id,
                symbol,
                event_type,
                trigger,
                actual,
                llm_confirmed,
                "规则提醒：测试",
                created_at,
            ),
        )
        return cur.lastrowid


class TestMinuteSummary:
    def _fake_get(self, payload):
        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return payload

        return lambda url, params=None, headers=None, timeout=None: R()

    def test_parse_vwap_and_guard(self, monkeypatch):
        payload = {
            "data": {
                "sh600519": {
                    "data": {
                        "data": [
                            "0930 10.00 100 100000.00",
                            "0931 10.20 200 200000.00",
                        ],
                        "date": "20260911",
                    }
                }
            }
        }
        monkeypatch.setattr(intraday.httpx, "get", self._fake_get(payload))
        m = intraday.minute_summary("600519", "2026-09-11")
        assert (
            m["vwap"] == 10.0 and m["high"] == 10.2 and m["source"] == "tencent_minute"
        )
        # 非当日数据不冒充当日
        assert intraday.minute_summary("600519", "2026-09-12") is None

    def test_request_failure_returns_none(self, monkeypatch):
        def fail(*a, **k):
            raise ConnectionError("down")

        monkeypatch.setattr(intraday.httpx, "get", fail)
        assert intraday.minute_summary("600519") is None


class TestT1Evaluate:
    def test_directions_next_close_only(self, tmp_db, monkeypatch):
        from types import SimpleNamespace

        import numpy as np

        from stock_monitor.datasource import history

        pid = insert_plan()
        for action in ("dip_buy", "rally_sell", "stop_exit"):
            insert_event(pid, event_type=action, trigger=98, actual=100)
        insert_event(pid, actual=0)
        days = ["2026-01-06", "2026-01-07"]
        panel = SimpleNamespace(
            dates=days,
            symbols=("600519",),
            close=np.array([[105.0, 55.0]]),
            previous=np.array([[100.0, 52.5]]),
            volume=np.ones((1, 2)),
        )
        monkeypatch.setattr(history, "panel", lambda: panel)
        monkeypatch.setattr(history, "closed_days", lambda: days[:1])
        assert intraday.evaluate_events_t1() == 0
        monkeypatch.setattr(history, "closed_days", lambda: days)
        panel.volume[0, 1] = 0
        assert intraday.evaluate_events_t1() == 0
        panel.volume[0, 1] = 1
        assert intraday.evaluate_events_t1() == 3
        rows = intraday.event_rows()
        assert [r["direction_pct"] for r in rows] == [None, -10.0, -10.0, 10.0]
        assert rows[-1]["day"] == days[-1]
        assert intraday.evaluate_events_t1() == 0

    def test_stats_hit_rate(self, tmp_db):
        pid = insert_plan()
        for result in (0.8, 1.2, -0.3, 0.4, None):
            event_id = insert_event(pid)
            if result is not None:
                with get_db() as db:
                    db.execute(
                        "INSERT INTO intraday_outcomes VALUES (?, '2026-01-07', ?)",
                        (event_id, result),
                    )
        assert intraday.t1_stats() == dict(
            n_events=5, n_evaluated=4, n_effective=2, hit_rate=50.0
        )


class TestRoutes:
    def test_tplan_route_generates(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.intraday, "get_plan", lambda s: None)
        monkeypatch.setattr(
            routes.intraday,
            "generate_plan",
            lambda s: {"advice_text": "TESTPLAN-低吸参考"},
        )
        resp = routes.watchlist_tplan("600519")
        assert resp.status_code == 303
        assert resp.headers["location"] == "/monitor?tplan=600519#tplan"
        assert "TESTPLAN" not in resp.headers["location"]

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

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/review",
        "scheme": "http",
        "server": ("testserver", 80),
        "query_string": b"",
        "headers": [],
    }
    return Request(scope)


class TestDashboardRender:
    def _render(self, rows, t_events=()):
        return env.get_template("monitor.html").render(
            llm_ok=True,
            cost_min=0.1,
            cost_max=0.2,
            rows=rows,
            badge={"buy": "买入", "hold": "观望", "avoid": "回避"},
            hbadge={
                "exit": ("avoid", "离场"),
                "reduce": ("hold", "减仓"),
                "hold": ("buy", "持有"),
            },
            t_events=list(t_events),
            t_event_label=intraday.EVENT_LABEL,
            err=None,
            msg=None,
        )

    def test_tplan_button_for_holders(self):
        html = self._render(
            [
                {
                    "symbol": "600519",
                    "name": "贵州茅台",
                    "spot": None,
                    "indicators": None,
                    "board_today": None,
                    "industry": "白酒",
                    "cost_price": 1300.0,
                    "quantity": 1000.0,
                    "entry_date": "2026-09-01",
                    "halted": False,
                    "latest_analysis": None,
                },
            ]
        )
        assert "/watchlist/600519/tplan" in html and "做T" in html
        # 无持仓行不显示做T按钮
        html2 = self._render(
            [
                {
                    "symbol": "000858",
                    "name": "五粮液",
                    "spot": None,
                    "indicators": None,
                    "board_today": None,
                    "industry": "白酒",
                    "cost_price": None,
                    "quantity": None,
                    "entry_date": None,
                    "halted": False,
                    "latest_analysis": None,
                },
            ]
        )
        assert "tplan" not in html2

    def test_holding_cell_compact_details(self):
        """持仓列默认收起：有持仓=摘要+做T+改持仓入口；无持仓=只显示记持仓，不再常驻一排空输入框。"""
        html = self._render(
            [
                {
                    "symbol": "600519",
                    "name": "贵州茅台",
                    "spot": None,
                    "indicators": None,
                    "board_today": None,
                    "industry": "白酒",
                    "cost_price": 1300.0,
                    "quantity": 1000.0,
                    "entry_date": "2026-09-01",
                    "halted": False,
                    "latest_analysis": None,
                },
            ]
        )
        assert (
            '<details class="hold-edit"' in html and "改持仓" in html and "做T" in html
        )
        html2 = self._render(
            [
                {
                    "symbol": "000858",
                    "name": "五粮液",
                    "spot": None,
                    "indicators": None,
                    "board_today": None,
                    "industry": "白酒",
                    "cost_price": None,
                    "quantity": None,
                    "entry_date": None,
                    "halted": False,
                    "latest_analysis": None,
                },
            ]
        )
        assert '<details class="hold-edit"' in html2 and "记持仓" in html2
        assert "tplan" not in html2  # 无持仓行不得出现做T入口

    def test_event_alert_bar(self):
        events = [
            {
                "id": 1,
                "symbol": "600519",
                "event_type": "dip_buy",
                "trigger_price": 1284.0,
                "actual_price": 1283.0,
                "llm_confirmed": None,
                "advice_text": "规则提醒：现价 1283 触及低吸参考 1284",
                "created_at": "2026-09-11 10:31:00",
                "plan_status": "active",
            }
        ]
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
