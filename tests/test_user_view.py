"""股民视角优化测试：看板持仓应对动作/买入触发/停牌标记、详情页策略战绩锚。"""
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from stock_monitor.db import get_db
from stock_monitor.web import routes

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"
env = Environment(loader=FileSystemLoader(TPL_DIR), autoescape=select_autoescape())  # 对齐生产 autoescape
env.filters["money"] = routes.money  # 对齐 routes.py 注册的模板过滤器
BADGE = {"buy": "买入", "hold": "观望", "avoid": "回避"}
HBADGE = {"exit": ("avoid", "离场"), "reduce": ("hold", "减仓"), "hold": ("buy", "持有")}


class TestDashboardRender:
    def _render(self, rows):
        return env.get_template("dashboard.html").render(
            llm_ok=True, overview={"china": [], "overseas": [], "usdcny": None},
            account={"equity": 0, "cash": 0, "market_value": 0, "total_pnl": 0, "total_pnl_pct": 0},
            rows=rows, badge=BADGE, hbadge=HBADGE, err=None, msg=None,
        )

    def test_holder_action_badge_visible(self):
        html = self._render([
            {"symbol": "600519", "name": "贵州茅台", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": 1300.0, "quantity": 100.0,
             "entry_date": "2026-09-01", "halted": False,
             "latest_analysis": {"id": 1, "decision": "avoid", "confidence": 0.72,
                                 "holder_action": "exit", "entry_trigger": "", "created_at": "2026-09-11 15:20:00"}},
        ])
        assert "离场" in html  # 持有者最关心的行动建议在看板一眼可见

    def test_null_holder_action_renders_no_badge(self):
        """旧库迁移行 holder_action 为 NULL：不得渲染行动徽章也不得 500。"""
        html = self._render([
            {"symbol": "600519", "name": "贵州茅台", "spot": None, "indicators": None,
             "board_today": None, "industry": "白酒", "cost_price": None, "quantity": None,
             "entry_date": None, "halted": False,
             "latest_analysis": {"id": 1, "decision": "hold", "confidence": 0.5,
                                 "holder_action": None, "entry_trigger": None, "created_at": "2026-09-11 15:20:00"}},
        ])
        assert "离场" not in html and "减仓" not in html and ">持有<" not in html

    def test_entry_trigger_truncation_boundary(self):
        def render_with(trigger):
            return self._render([
                {"symbol": "000858", "name": "五粮液", "spot": {"price": 120.0, "pct_change": 1.0},
                 "indicators": None, "board_today": None, "industry": "白酒",
                 "cost_price": None, "quantity": None, "entry_date": None, "halted": False,
                 "latest_analysis": {"id": 2, "decision": "buy", "confidence": 0.6,
                                     "holder_action": "", "entry_trigger": trigger,
                                     "created_at": "2026-09-11 15:20:00"}},
            ])

        assert "触发：" in render_with("放量（量比>1.2）收盘站稳MA20（现值118.5）") and "站稳MA20" in render_with("放量（量比>1.2）收盘站稳MA20（现值118.5）")
        assert ("一" * 26 + "</div>") in render_with("一" * 26)  # 恰 26 字不截断
        assert ("一" * 26 + "…") in render_with("一" * 27)  # 27 字截断为 26 字+省略号

    def test_non_buy_hides_entry_trigger(self):
        html = self._render([
            {"symbol": "000858", "name": "五粮液", "spot": {"price": 120.0, "pct_change": 1.0},
             "indicators": None, "board_today": None, "industry": "白酒",
             "cost_price": None, "quantity": None, "entry_date": None, "halted": False,
             "latest_analysis": {"id": 3, "decision": "hold", "confidence": 0.6,
                                 "holder_action": "", "entry_trigger": "站稳MA20",
                                 "created_at": "2026-09-11 15:20:00"}},
        ])
        assert "触发：" not in html.split("<script>")[0]  # 仅 buy 决策显示买入触发（页面标记部分；
        # <script> 里的 decCellHTML 含同款文案常量供局部上屏复用，排除——同 test_intraday tbar 断言先例）

    def test_halted_mark(self):
        html = self._render([
            {"symbol": "600000", "name": "浦发银行", "spot": {"price": 8.0, "pct_change": 0.0},
             "indicators": None, "board_today": None, "industry": "银行",
             "cost_price": None, "quantity": None, "entry_date": None, "halted": True,
             "latest_analysis": None},
        ])
        assert "停牌" in html


class TestLayoutRobustness:
    """全站布局兜底：每张表格必须有滚动容器，nowrap 内容不得顶破卡片（决策记录页溢出事故的回归测试）。"""

    def test_every_table_wrapped(self):
        for tpl in sorted(TPL_DIR.glob("*.html")):
            text = tpl.read_text()
            if "<table" not in text:
                continue
            assert text.count("<table") == text.count('<div class="table-wrap">'), \
                f"{tpl.name}: 表格数与 table-wrap 容器数不一致"
            for m in re.finditer(r"<table", text):
                assert 'table-wrap">' in text[max(0, m.start() - 80):m.start()], \
                    f"{tpl.name}: 偏移 {m.start()} 的表格缺少 table-wrap 包裹"

    def test_card_overflow_safety_net_and_mono(self):
        css = (TPL_DIR / "base.html").read_text()
        assert ".card {" in css and "overflow-x: auto" in css  # 卡片级兜底，漏包裹也不破版
        assert ".mono {" in css  # analysis_detail 引用的等宽样式必须真实定义


class TestWatchlistRows:
    def test_latest_analysis_carries_action_fields(self, tmp_db, monkeypatch):
        with get_db() as db:
            db.execute("INSERT INTO watchlist (symbol, name, added_at) VALUES ('600519', '贵州茅台', '2026-09-01')")
            db.execute(
                """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                         strategy_version, snapshot, holder_action, entry_trigger, created_at)
                   VALUES ('600519', '贵州茅台', 'avoid', 0.72, '[]', '[]', 's', 'v1', '{}', 'exit', '', '2026-09-11 15:20:00')""",
            )
        monkeypatch.setattr(routes, "_ctx", lambda symbol: {"symbol": symbol, "spot": None, "indicators": None})
        monkeypatch.setattr(routes, "_warm_async", lambda symbols: None)  # 不起后台线程
        rows, _ = routes._watchlist_rows()
        la = rows[0]["latest_analysis"]
        assert la["holder_action"] == "exit" and la["entry_trigger"] == ""


class TestAnalysisDetailRender:
    def test_strategy_stats_anchor(self):
        html = env.get_template("analysis_detail.html").render(
            a={"decision": "buy", "name": "贵州茅台", "symbol": "600519", "created_at": "2026-09-11 15:20:00",
               "strategy_version": "v1", "confidence": 0.7, "summary": "s", "reasons": [], "risks": [],
               "suggested_position": 0.5, "holding_period": "mid", "invalidation": "",
               "holder_action": "", "entry_trigger": "", "snapshot": None},
            vstats={"hit_rate_t5": 55.0, "buy_hit_t5": 22, "buy_with_t5": 40, "avg_excess_t5": 0.8},
            badge=BADGE, hbadge=HBADGE, context_text="（快照）",
        )
        assert "历史战绩" in html and "55%" in html and "22/40" in html

    def test_no_stats_renders_without_anchor(self):
        html = env.get_template("analysis_detail.html").render(
            a={"decision": "hold", "name": "x", "symbol": "1", "created_at": "t", "strategy_version": "v1",
               "confidence": 0.5, "summary": "", "reasons": [], "risks": [], "suggested_position": None,
               "holding_period": "", "invalidation": "", "holder_action": "", "entry_trigger": "", "snapshot": None},
            vstats=None, badge=BADGE, hbadge=HBADGE, context_text="",
        )
        assert "历史战绩" not in html
