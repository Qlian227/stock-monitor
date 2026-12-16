"""持仓字段与持仓/空仓操作框架测试（提示词 C）：不触网。"""
import pytest

from stock_monitor import trading_days
from stock_monitor.analyzer import Decision, format_context, parse_decision
from stock_monitor.db import get_db
from stock_monitor.web.routes import watchlist_holding

from tests.test_analyzer import fake_snapshot


@pytest.fixture(autouse=True)
def fixed_cal(monkeypatch):
    """交易日历固定，避免 format_context 的持仓天数计算触网。"""
    monkeypatch.setattr(trading_days, "trade_days_between", lambda start, end: 10)


class TestDbMigration:
    def test_new_columns_exist(self, tmp_db):
        with get_db() as db:
            wl_cols = [r["name"] for r in db.execute("PRAGMA table_info(watchlist)").fetchall()]
            an_cols = [r["name"] for r in db.execute("PRAGMA table_info(analyses)").fetchall()]
        assert {"cost_price", "quantity", "entry_date"} <= set(wl_cols)
        assert {"holder_action", "entry_trigger"} <= set(an_cols)


class TestFormatContextHolding:
    def test_holding_rendered_with_pnl(self):
        snap = fake_snapshot()
        snap["stock"]["holding"] = {"cost": 1300.0, "qty": 100, "entry_date": "2026-08-20"}
        text = format_context(snap)
        assert "【真实持仓】" in text
        assert "成本 1300 元" in text and "数量 100 股" in text
        assert "浮动盈亏 -0.7%" in text  # 1290.88 / 1300 - 1
        assert "已持有 10 个交易日" in text
        assert "禁止影响 decision" in text  # 铁律随行提示

    def test_no_holding_marked(self):
        text = format_context(fake_snapshot())
        assert "【真实持仓】无" in text

    def test_holding_without_entry_date_still_renders(self):
        snap = fake_snapshot()
        snap["stock"]["holding"] = {"cost": 1300.0, "qty": 100, "entry_date": ""}
        text = format_context(snap)
        assert "成本 1300 元" in text
        assert "已持有" not in text


class TestDecisionHoldingFields:
    def test_holder_action_parsed(self):
        d = parse_decision(
            '{"decision": "hold", "confidence": 0.6, "reasons": [], "risks": [], "summary": "", '
            '"holder_action": "reduce", "entry_trigger": "放量站稳MA20（现值1305）"}'
        )
        assert d.holder_action == "reduce"
        assert d.entry_trigger.startswith("放量")

    def test_defaults_backward_compatible(self):
        d = parse_decision('{"decision": "buy", "confidence": 0.5, "reasons": [], "risks": [], "summary": ""}')
        assert d.holder_action == "" and d.entry_trigger == ""

    def test_invalid_holder_action_rejected(self):
        with pytest.raises(Exception):
            Decision(decision="buy", confidence=0.5, holder_action="double")


class TestStrategyTemplates:
    @pytest.mark.parametrize("name", ["v1", "momentum", "trend", "reversal"])
    def test_framework_section_present(self, name):
        from stock_monitor.analyzer import load_strategy

        tpl = load_strategy(name)
        assert "持仓与空仓操作框架" in tpl
        assert "entry_trigger" in tpl and "holder_action" in tpl

    @pytest.mark.parametrize("name", ["v1", "momentum", "trend", "reversal", "bottom"])
    def test_single_output_contract(self, name):
        from stock_monitor.analyzer import load_strategy
        from stock_monitor.decision import contract

        tpl = load_strategy(name)
        assert tpl.count("## 输出格式") == 1 and tpl.count("{context}") == 1
        from stock_monitor import ai_submission

        assert "系统指定的提交格式" in tpl and "返回 insufficient" not in tpl
        assert "JSON" not in tpl.split("## 输出格式", 1)[1]
        assert "最终只输出一个 JSON" in contract(name)
        assert ai_submission.SUBMIT in ai_submission.instructions()
        assert ai_submission.DECLINE in ai_submission.instructions()
        assert "最终只输出一个 JSON" not in ai_submission.contract(name)
        assert all(field in contract(name) for field in ("outlook", "anchors", "invalid_if", "entry", "insufficient"))

    @pytest.mark.parametrize("name", ["momentum", "reversal"])
    def test_sentiment_cycle_rules_present(self, name):
        from stock_monitor.analyzer import load_strategy

        assert "情绪周期规则" in load_strategy(name)


class TestHoldingRoute:
    def _add_watch(self, symbol="600519"):
        with get_db() as db:
            db.execute(
                "INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, datetime('now','localtime'))",
                (symbol, "贵州茅台"),
            )

    def test_save_and_clear(self, tmp_db):
        self._add_watch()
        resp = watchlist_holding("600519", cost_price="1300", quantity="100", entry_date="2026-09-01")
        assert resp.status_code == 303
        with get_db() as db:
            row = db.execute("SELECT * FROM watchlist WHERE symbol = '600519'").fetchone()
        assert row["cost_price"] == 1300.0 and row["quantity"] == 100.0
        assert row["entry_date"] == "2026-09-01"
        # 清除：空值存 NULL
        watchlist_holding("600519", cost_price="", quantity="", entry_date="")
        with get_db() as db:
            row = db.execute("SELECT * FROM watchlist WHERE symbol = '600519'").fetchone()
        assert row["cost_price"] is None and row["quantity"] is None and row["entry_date"] is None

    def test_unknown_symbol_redirects_with_error(self, tmp_db):
        resp = watchlist_holding("999999", cost_price="1", quantity="1", entry_date="")
        assert resp.status_code == 303
        assert "err=" in str(resp.headers.get("location"))

    def test_cost_without_qty_rejected(self, tmp_db):
        """只填成本不填股数：拒绝入库（防看板渲染 500 自锁）。"""
        self._add_watch()
        resp = watchlist_holding("600519", cost_price="1300", quantity="", entry_date="")
        assert resp.status_code == 303
        assert "err=" in str(resp.headers.get("location"))
        with get_db() as db:
            row = db.execute("SELECT cost_price, quantity FROM watchlist WHERE symbol = '600519'").fetchone()
        assert row["cost_price"] is None and row["quantity"] is None
