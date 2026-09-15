"""批次四第二段测试（DECISION-16/17/18）：门槛新口径、归因三切片、回填标注与成本预估、
版本隔离账户（D5）、默认版本人工切换（无自动路径）、复盘周对比/错误清单/版本对比。
全离线：mock 行情与 LLM，不触网。"""
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, iterate, report, trading_days
from stock_monitor.backfill import run_decisions
from stock_monitor.db import get_db, get_setting, set_setting, today
from stock_monitor.datasource import stock as ds
from stock_monitor.main import app
from stock_monitor.paper import engine
from stock_monitor.review import stats

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器）


def post(url, data=None):
    return client.post(url, data=data, follow_redirects=False)  # 303 不自动跟随


def redirect_of(r) -> str:
    from urllib.parse import unquote

    assert r.status_code == 303, r.status_code
    return unquote(r.headers["location"])


def seed_tracked(db, symbol, decision, t5, conf=0.6, created="2026-08-01",
                 version="v1", board_pct=1.0, excess=None, source="live"):
    """落一条已跟踪 T+5 的决策（analyses + decision_outcomes）。"""
    cur = db.execute(
        """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                 price_at_decision, strategy_version, snapshot, source, created_at)
           VALUES (?, ?, ?, ?, '[]', '[]', '', 10.0, ?, ?, ?, ?)""",
        (symbol, symbol, decision, conf, version,
         json.dumps({"stock": {"board_today": {"pct_change": board_pct}}}), source, created),
    )
    db.execute(
        """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct, excess_t5_pct)
           VALUES (?, ?, ?, 10.0, ?, ?)""",
        (cur.lastrowid, symbol, decision, t5, t5 - 1 if excess is None else excess),
    )


@pytest.fixture
def no_index(monkeypatch):
    """归因切片依赖沪深300行情，注入固定涨跌（偶数日收涨/奇数日收跌）。"""
    dates = [f"2026-08-{d:02d}" for d in range(1, 21)]
    closes = [3000 + (i if i % 2 == 0 else -5) for i in range(20)]
    df = pd.DataFrame({"date": dates, "close": closes})
    monkeypatch.setattr(report, "_csi300_daily", lambda: df)
    return dates


def analysis(decision: str, symbol: str = "600519", version: str = "v1") -> dict:
    return {"id": 1, "symbol": symbol, "name": "贵州茅台", "decision": decision,
            "strategy_version": version}


def set_bars(monkeypatch, bars: dict):
    """按 symbol 注入合成日K（engine._latest_bar 调用形如 fetch_daily(symbol, bars=60)）。"""
    table = bars  # 引擎以 bars= 关键字调用，fake 形参须叫 bars——闭包字典改名避让

    def fake(symbol, bars=30):
        return pd.DataFrame([table[symbol]])
    monkeypatch.setattr(ds, "fetch_daily", fake)


# ============================ DECISION-16：门槛新口径 ============================

class TestThresholdNewRule:
    """D1 拍板：跨度 ≥20 交易日 OR 已跟踪决策（不限 buy）≥50 条。"""

    def test_tracked_counts_all_decisions_not_only_buy(self, tmp_db):
        with get_db() as db:
            for i in range(50):  # 全是 hold/avoid，0 条 buy
                seed_tracked(db, f"6{i:05d}", "hold" if i % 2 else "avoid", 1.0)
        th = iterate.threshold_status("v1")
        assert th["tracked"] == 50 and th["tracked_buys"] == 0
        assert th["ok"] is True  # 旧口径（只数 buy）下永远不达标——新口径修复

    def test_span_path_alone_suffices(self, tmp_db):
        with get_db() as db:
            for i in range(20):  # 20 个不同日期，每条仅 1 条决策
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=f"2026-08-{i + 1:02d}")
        th = iterate.threshold_status("v1")
        assert th["days_span"] == 20 and th["ok"] is True

    def test_below_both_not_ok(self, tmp_db):
        with get_db() as db:
            for i in range(10):
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=f"2026-08-{i + 1:02d}")
        th = iterate.threshold_status("v1")
        assert th["ok"] is False and "不限" in th["rule"]

    def test_eta_faster_path_tracked(self, tmp_db):
        base = datetime.now()
        with get_db() as db:
            for j in range(10):  # 近两天各 10 条 → 日均 10 条
                for i in range(2):
                    d = (base - timedelta(days=i)).strftime("%Y-%m-%d")
                    seed_tracked(db, f"6{j:02d}{i:03d}", "hold", 1.0, created=f"{d} 15:15:00")
        th = iterate.threshold_status("v1")
        assert th["tracked"] == 20 and th["tracked_eta"] == 3  # 还差 30 条 ÷ 10 条/日 = 3 天
        assert th["faster"] == "tracked" and th["eta_days"] == 3

    def test_eta_none_without_recent_output(self, tmp_db):
        with get_db() as db:
            for i in range(5):  # 全是 20 天前的旧决策
                d = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=f"{d} 15:15:00")
        th = iterate.threshold_status("v1")
        assert th["tracked_eta"] is None  # 数据不足不给拍脑袋数字（页面显示“—”）
        assert th["span_eta"] == iterate.MIN_TRADE_DAYS - 1
        assert th["faster"] == "span"


# ============================ DECISION-16：归因三切片 ============================

class TestAttributionSlices:
    def test_zero_buy_produces_three_slices(self, tmp_db, no_index):
        """0-buy 数据必须产出归因切片（修「提案恒空」隐藏 blocker）。"""
        with get_db() as db:
            for i in range(6):
                seed_tracked(db, f"6{i:05d}", "avoid", 4.0, created="2026-08-02")  # 收涨日错杀
            for i in range(4):
                seed_tracked(db, f"7{i:05d}", "hold", 6.0, created="2026-08-03")
        slices = {s["name"]: s for s in report.attribution_slices(version="v1")}
        assert {"avoid 错杀率", "hold 踏空率", "置信度-收益单调性"} <= set(slices)
        avoid = slices["avoid 错杀率"]
        assert avoid["overall"]["n"] == 6 and avoid["overall"]["miss_rate"] == 100.0
        assert len(avoid["cuts"]) == 3  # 大盘/板块/置信度三刀
        hold = slices["hold 踏空率"]
        assert hold["overall"]["jump_rate"] == 100.0

    def test_miss_threshold_semantics(self, tmp_db, no_index):
        """错杀必须带涨幅门槛：t5=+0.1% 的回避是正确回避，不计错杀；边界值 t5=+3% 计入。"""
        with get_db() as db:
            seed_tracked(db, "600001", "avoid", 0.1, created="2026-08-02")
            seed_tracked(db, "600002", "avoid", 3.0, created="2026-08-02")
            seed_tracked(db, "600003", "avoid", 1.0, excess=1.5, created="2026-08-02")  # 超额路径边界
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "avoid 错杀率")
        assert s["overall"]["n"] == 3 and s["overall"]["miss_rate"] == pytest.approx(66.7)

    def test_hold_slice_reports_loss_side(self, tmp_db, no_index):
        with get_db() as db:
            seed_tracked(db, "600001", "hold", 6.0, created="2026-08-02")
            seed_tracked(db, "600002", "hold", -6.0, created="2026-08-02")
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "hold 踏空率")
        assert s["overall"]["jump_rate"] == 50.0 and s["overall"]["loss_rate"] == 50.0

    def test_mono_monotonic_detection(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(4):
                seed_tracked(db, f"a{i}", "hold", 1.0, conf=0.3, created="2026-08-02")
                seed_tracked(db, f"b{i}", "hold", 3.0, conf=0.6, created="2026-08-02")
                seed_tracked(db, f"c{i}", "hold", 6.0, conf=0.9, created="2026-08-02")
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "置信度-收益单调性")
        assert s["monotonic"] is True
        assert [b["avg_t5"] for b in s["buckets"]] == [1.0, 3.0, 6.0]

    def test_slice_gap_note_counts_shortage(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(6):
                seed_tracked(db, f"6{i:05d}", "avoid", 4.0, created="2026-08-02")
        slices = report.attribution_slices(version="v1")
        avoid = next(x for x in slices if x["name"] == "avoid 错杀率")
        gap = iterate.slice_gap_note(avoid)
        assert gap is not None and gap["need"] >= 4 and "大盘" in gap["group"]
        mono = next(x for x in slices if x["name"] == "置信度-收益单调性")
        assert iterate.slice_gap_note(mono) is not None  # 三桶全空 → 缺口 10

    def test_build_changes_new_slice_templates(self, tmp_db, no_index):
        """构造显著错杀差（收涨日 10 条全错杀 vs 收跌日 10 条 0 错杀）→ 提案含回避修订。

        no_index 注入的指数：08-02 为收跌日（i=1 收 2995），08-03 为收涨日（i=2 收 3002）。
        """
        with get_db() as db:
            for i in range(10):
                seed_tracked(db, f"u{i:03d}", "avoid", 5.0, created="2026-08-03")  # 收涨日错杀
                seed_tracked(db, f"d{i:03d}", "avoid", -1.0, created="2026-08-02")  # 收跌日正确回避
            for i in range(20):  # 跨度补到 20 天达标
                seed_tracked(db, f"s{i:03d}", "hold", 0.5, created=f"2026-07-{i + 1:02d}")
        result = iterate.generate_proposal("v1")
        assert result["ok"], result
        sections = {c["section"] for c in result["changes"]}
        assert "决策标准-大盘维度(回避)" in sections
        change = next(c for c in result["changes"] if c["section"] == "决策标准-大盘维度(回避)")
        assert "错杀率" in change["evidence"] and "100.0%" in change["evidence"]


# ============================ DECISION-16：回填加速与标注 ============================

class TestBackfillDecisions:
    @pytest.fixture
    def fake_market(self, monkeypatch):
        # 60 根日K：决策窗口落在 [-23:-21]，且决策日之前有 ≥26 根K（backfill_snapshot 门槛）
        start = datetime(2026, 5, 1)
        dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(60)]
        df = pd.DataFrame({
            "date": dates, "open": 100.0, "close": 101.0, "high": 102.0, "low": 99.0,
            "volume": 1000.0,
        })
        import stock_monitor.backfill as bf

        monkeypatch.setattr(bf, "fetch_daily", lambda s, bars=180: df)
        monkeypatch.setattr(ds, "fetch_name", lambda s: "贵州茅台")
        monkeypatch.setattr(bf, "_index_asof_cache", lambda names, bars=140: {})

        def fake_snapshot(snapshot, version):
            return {
                "symbol": snapshot["stock"]["symbol"], "name": "贵州茅台", "decision": "hold",
                "confidence": 0.5, "reasons": ["回填"], "risks": [], "summary": "回填链路",
                "price_at_decision": 101.0, "strategy_version": version,
                "suggested_position": 1.0, "holding_period": "mid", "invalidation": "",
                "holder_action": "", "entry_trigger": "", "snapshot": snapshot,
            }
        monkeypatch.setattr(analyzer, "analyze_snapshot", fake_snapshot)

    def test_run_decisions_marks_source_and_skips_sim(self, tmp_db, fake_market):
        summary = run_decisions(["600519"], days=2, version="v1")
        assert summary["decisions"] == 2 and summary["errors"] == 0
        with get_db() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT source, created_at, strategy_version FROM analyses").fetchall()]
            assert len(rows) == 2
            assert all(r["source"] == "backfill" for r in rows)  # 回填标注（CB-6③）
            assert all(r["created_at"].endswith("15:15:00") for r in rows)
            assert all(r["strategy_version"] == "v1" for r in rows)  # 版本串不掺水，门槛匹配不受影响
            assert db.execute("SELECT COUNT(*) FROM sim_trades").fetchone()[0] == 0  # 不进模拟盘
        assert engine.account_summary()["cash"] == 1_000_000  # 账户分文未动

    def test_run_decisions_idempotent_on_same_date(self, tmp_db, fake_market):
        run_decisions(["600519"], days=2, version="v1")
        summary = run_decisions(["600519"], days=2, version="v1")
        assert summary["decisions"] == 0 and summary["skipped"] == 2  # 行级幂等：同日跳过


# ============================ DECISION-17：版本隔离账户 ============================

class TestAccountIsolation:
    def test_same_symbol_buy_both_accounts(self, tmp_db):
        engine.ensure_account("v2")
        t1 = engine.handle_decision(analysis("buy"), account="default")
        t2 = engine.handle_decision(analysis("buy", version="v2"), account="v2")
        assert t1 is not None and t2 is not None and t1 != t2
        assert len(engine.positions(account="default")) == 1
        assert len(engine.positions(account="v2")) == 1

    def test_v2_account_starts_with_same_capital(self, tmp_db):
        acc = engine.ensure_account("v2")
        assert acc["cash"] == 1_000_000 == acc["initial_capital"]
        assert engine.ensure_account("v2")["name"] == "v2"  # 幂等：不重复建

    def test_avoid_only_closes_own_account_position(self, tmp_db, monkeypatch):
        """CB-7③ 深坑修复：v2 试跑 avoid 不再平掉 default 账户的仓。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100, "close": 95,
                                          "high": 100, "low": 95, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.handle_decision(analysis("buy", version="v2"), account="v2")
        engine.settle(date="2999-01-01")
        engine.handle_decision(analysis("avoid", version="v2"),
                               decision_time="2999-01-01 15:15:00", account="v2")
        assert engine.positions(account="default")[0]["status"] == "open"   # default 仓完好
        assert engine.positions(account="v2") == []                          # 只平自己账户
        assert engine.get_account("default")["cash"] == pytest.approx(900_000)
        # v2: 1M - 100k(成交) + 1000股×95(平仓回款) = 995k
        assert engine.get_account("v2")["cash"] == pytest.approx(995_000)

    def test_settle_all_accounts_cash_consistency(self, tmp_db, monkeypatch):
        """现金一致性（账户隔离核心）：一轮结算同时成交两账户，现金各归各、对账恒等。"""
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100, "close": 100,
                                          "high": 100, "low": 100, "volume": 1},
                               "000858": {"date": "2999-01-01", "open": 50, "close": 50,
                                          "high": 50, "low": 50, "volume": 1}})
        engine.handle_decision(analysis("buy"))  # default: 600519 → 1000股×100 = 100k
        engine.handle_decision(analysis("buy", version="v2", symbol="000858"), account="v2")
        summary = engine.settle(date="2999-01-01")  # account=None → 全账户
        assert summary["filled"] == 2
        d = engine.account_summary(account="default")
        v = engine.account_summary(account="v2")
        # 000858 开盘 50 元 → 一手 5,000 → 2000 股 = 100k（整手取整后金额仍=基准仓位）
        assert d["cash"] == pytest.approx(900_000) and d["market_value"] == pytest.approx(100_000)
        assert v["cash"] == pytest.approx(900_000) and v["market_value"] == pytest.approx(100_000)
        # 对账恒等式：权益 = 现金 + 市值；试跑交易绝不进 default 账户 KPI
        assert d["equity"] == pytest.approx(d["cash"] + d["market_value"]) == pytest.approx(1_000_000)
        assert v["equity"] == pytest.approx(1_000_000)
        assert d["total_pnl"] == 0 and v["total_pnl"] == 0
        assert engine.list_accounts()[0]["name"] == "default"  # 正式账户排最前

    def test_settle_single_account_scope(self, tmp_db, monkeypatch):
        set_bars(monkeypatch, {"600519": {"date": "2999-01-01", "open": 100, "close": 100,
                                          "high": 100, "low": 100, "volume": 1},
                               "000858": {"date": "2999-01-01", "open": 100, "close": 100,
                                          "high": 100, "low": 100, "volume": 1}})
        engine.handle_decision(analysis("buy"))
        engine.handle_decision(analysis("buy", symbol="000858"), account="v2")
        summary = engine.settle(date="2999-01-01", account="v2")  # 只结算 v2
        assert summary["filled"] == 1
        assert engine.positions(account="default")[0]["status"] == "pending_entry"

    def test_portfolio_constraints_independent_per_account(self, tmp_db, monkeypatch):
        """组合约束按账户独立：default 打满总仓位上限后，v2 账户照常可买。"""
        set_bars(monkeypatch, {f"6005{i}": {"date": "2999-01-01", "open": 100, "close": 100,
                                            "high": 100, "low": 100, "volume": 1} for i in range(9)})
        for i in range(8):  # default: 8 笔 × 100k = 800k 敞口（80% 上限打满）
            engine.handle_decision(analysis("buy", symbol=f"6005{i}"))
        assert engine.settle(date="2999-01-01")["filled"] == 8
        # 第 9 笔 default 被总仓位约束拒绝（压缩后不足基准两成）
        assert engine.handle_decision(analysis("buy", symbol="60058")) is None
        # v2 账户独立核算：同样的买照常登记（约束在账户内计算）
        assert engine.handle_decision(analysis("buy", symbol="60058", version="v2"),
                                      account="v2") is not None

    def test_intraday_stop_account_scoped_and_idempotent(self, tmp_db, monkeypatch):
        """盘中止损按账户平仓 + 幂等（段1 止损幂等测试风格的账户版）。"""
        bars = {"date": "2999-01-01", "open": 100, "close": 100, "high": 100, "low": 100, "volume": 1}
        set_bars(monkeypatch, {"600519": bars})
        engine.handle_decision(analysis("buy"))
        engine.handle_decision(analysis("buy", version="v2"), account="v2")
        engine.settle(date="2999-01-01")
        r = engine.intraday_stop_exit("600519", 80.0, exit_time="2999-01-02 10:00:00", account="v2")
        assert r and r["closed"] == 1 and r["pnl"] == pytest.approx(-20_000)
        assert engine.positions(account="v2") == []
        assert len(engine.positions(account="default")) == 1  # default 仓不受影响
        cash_after = engine.get_account("v2")["cash"]
        assert engine.intraday_stop_exit("600519", 70.0, account="v2") is None  # 已无持仓：幂等
        assert engine.get_account("v2")["cash"] == cash_after  # 重复触发不再动钱

    def test_check_stops_all_accounts_by_default(self, tmp_db, monkeypatch):
        bars = {"date": "2999-01-01", "open": 100, "close": 100, "high": 100, "low": 100, "volume": 1}
        set_bars(monkeypatch, {"600519": bars})
        engine.handle_decision(analysis("buy"))
        engine.handle_decision(analysis("buy", version="v2"), account="v2")
        engine.settle(date="2999-01-01")
        actions = engine.check_stops(spot_map={"600519": {"price": 80.0}})  # account=None 全账户
        assert len(actions) == 2
        assert engine.positions(account="default") == [] and engine.positions(account="v2") == []


# ============================ DECISION-17：默认版本人工切换 ============================

class TestDefaultVersionSwitch:
    def test_default_version_reads_settings_with_fallback(self, tmp_db):
        assert analyzer.default_version() == "v1"  # 未设置回退 v1
        set_setting(analyzer.DEFAULT_VERSION_KEY, "nonexistent")
        assert analyzer.default_version() == "v1"  # 模板不存在也回退 v1（防炸）

    def test_switch_route_writes_and_logs(self, tmp_db, tmp_path, monkeypatch, caplog):
        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("v1", encoding="utf-8")
        (strategy_dir / "v2.md").write_text("v2", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        with caplog.at_level(logging.INFO, logger="stock_monitor.analyzer"):
            loc = redirect_of(post("/settings/default-version", data={"version": "v2"}))
        assert "msg=" in loc and "v1 → v2" in loc
        assert get_setting(analyzer.DEFAULT_VERSION_KEY) == "v2"
        assert any("人工切换" in r.message and "v2" in r.message for r in caplog.records)
        assert analyzer.default_version() == "v2"

    def test_switch_route_rejects_unknown_and_noop(self, tmp_db, monkeypatch):
        loc = redirect_of(post("/settings/default-version", data={"version": "v99"}))
        assert "err=" in loc and "不存在" in loc
        loc = redirect_of(post("/settings/default-version", data={"version": "v1"}))
        assert "msg=" in loc and "已是 v1" in loc

    def test_scheduler_and_brief_follow_default(self, tmp_db, tmp_path, monkeypatch):
        """日循环幂等口径与看板门槛行跟随默认版本（L2B-4：不再硬编码 v1）。"""
        from stock_monitor import scheduler
        from stock_monitor.web import routes

        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("v1", encoding="utf-8")
        (strategy_dir / "v2.md").write_text("v2", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        set_setting(analyzer.DEFAULT_VERSION_KEY, "v2")
        assert scheduler._current_default_version() == "v2"
        with get_db() as db:
            db.execute(
                "INSERT INTO watchlist (symbol, name, added_at) VALUES ('600519', '贵州茅台', '2026-01-01')")
        # 注入盘后时间（门槛进度只在非盘前分支渲染）
        brief = routes._today_brief(now_dt=datetime.now().replace(hour=20, minute=0))
        assert brief["threshold"]["version"] == "v2"

    def test_no_auto_switch_write_path(self):
        """红队护栏（源码扫描）：默认版本 settings 键的**写入调用**全仓只允许
        analyzer.set_default_version 一处——定时/迭代/回填/路由均无自动切换路径。"""
        src = Path(analyzer.__file__).parent
        write_patterns = ("set_setting(DEFAULT_VERSION_KEY", 'set_setting("default_strategy_version"')
        offenders = []
        for p in src.rglob("*.py"):
            text = p.read_text(encoding="utf-8")
            if any(w in text for w in write_patterns) and p.name != "analyzer.py":
                offenders.append(p.name)
        assert offenders == [], f"默认版本键出现越权写入: {offenders}"


# ============================ DECISION-17：试跑 / 回填路由 ============================

class TestTrialAndBackfillRoutes:
    @pytest.fixture
    def one_watch(self, tmp_db):
        with get_db() as db:
            db.execute(
                "INSERT INTO watchlist (symbol, name, added_at) VALUES ('600519', '贵州茅台', '2026-01-01')")

    def test_trial_route_validations(self, tmp_db, monkeypatch, one_watch):
        loc = redirect_of(post("/iterate/trial", data={"version": "trend"}))
        assert "err=" in loc and "策略版本不存在" in loc  # 非 vN 模板不可试跑
        loc = redirect_of(post("/iterate/trial", data={"version": "v1"}))
        assert "err=" in loc and "已是默认版本" in loc  # 默认版本无试跑语义

    def test_trial_route_submits_isolated_account_job(self, tmp_db, monkeypatch, one_watch):
        from stock_monitor import jobs as jobs_mod

        monkeypatch.setattr(analyzer, "list_strategies", lambda: ["v1", "v2"])
        monkeypatch.setattr(analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "https://x", "model": "m", "timeout": 30})
        captured = {}
        monkeypatch.setattr(jobs_mod, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        loc = redirect_of(post("/iterate/trial", data={"version": "v2"}))
        assert "msg=" in loc and "试跑" in loc and "隔离账户" in loc
        assert captured["name"] == "试跑分析:v2"  # 按版本稳定名互斥
        assert captured["kw"]["resources"] == ("llm",)
        acc = engine.get_account("v2")
        assert acc and acc["cash"] == 1_000_000  # 试跑账户懒创建，初始资金同 default

    def test_backfill_route_estimate_confirm_and_gate(self, tmp_db, monkeypatch, one_watch):
        from stock_monitor import jobs as jobs_mod

        monkeypatch.setattr(analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "https://x", "model": "m", "timeout": 30})
        captured = {}
        monkeypatch.setattr(jobs_mod, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        loc = redirect_of(post("/iterate/backfill", data={"version": "v1", "days": "10"}))
        assert "msg=" in loc and "10 次调用" in loc and "0.10~0.20 元" in loc  # 1 只 × 10 天
        assert captured["name"] == "回填加速"
        # 天数护栏
        loc = redirect_of(post("/iterate/backfill", data={"version": "v1", "days": "99"}))
        assert "err=" in loc and "1~20" in loc
        loc = redirect_of(post("/iterate/backfill", data={"version": "v1", "days": "abc"}))
        assert "err=" in loc and "整数" in loc

    def test_backfill_disabled_when_b4_not_accepted(self, tmp_db, monkeypatch, one_watch):
        """绑定条款：B4 未验收（开关 False）时回填入口拒绝并给出人话提示。"""
        from stock_monitor.web import routes

        monkeypatch.setattr(routes, "BACKFILL_NEEDS_B4", False)
        loc = redirect_of(post("/iterate/backfill", data={"version": "v1", "days": "10"}))
        assert "err=" in loc and "B4" in loc

    def test_iterate_decide_double_process_uses_err_channel(self, tmp_db):
        """L2-7：『已处理过』走 err 黄条（原走绿条冒充成功）。"""
        with get_db() as db:
            db.execute(
                """INSERT INTO iteration_proposals (base_version, proposed_version, trigger_stats,
                                                    changes, content, status, created_at)
                   VALUES ('v1', 'v2', '{}', '[]', 'c', 'approved', '2026-01-01')""")
        loc = redirect_of(post("/iterate/decide", data={"id": "1", "approve": "1"}))
        assert "err=" in loc and "已处理过" in loc

    def test_iterate_page_renders_progress_and_backfill(self, tmp_db, one_watch):
        html = client.get("/iterate").text
        assert "回填加速" in html and "元（估算）" in html and "bfConfirm" in html
        assert "路径" in html and "已跟踪 T+5 决策" in html
        assert "归因切片样本进度" in html  # 切片引导区块（空库显示缺卡说明）

    def test_backfill_card_window_note(self, tmp_db, one_watch):
        """L4D-6（L4 红队条件）：回填卡必须有一句话窗口说明——回填的是约一个月前的
        交易日（留 21 根 K 线余量保证 T+20 可验证），不是最近 N 天，防「回填了怎么
        看不到最近几天」的困惑。"""
        html = client.get("/iterate").text
        assert "约一个月前的交易日" in html
        assert "21 根 K 线余量" in html and "T+20 可验证" in html
        assert "不是最近 N 天" in html


# ============================ DECISION-18：周对比 / 错误清单 / 口径统一 ============================

class TestWeeklyCompareAndErrors:
    def test_weekly_compare_windows(self, tmp_db):
        with get_db() as db:
            # 本周（2026-03-09~15）：周一 buy 赢 2、hold 1；上周：buy 亏 1
            seed_tracked(db, "a1", "buy", 2.0, created="2026-03-09 15:15:00")
            seed_tracked(db, "a2", "buy", 4.0, created="2026-03-09 15:20:00")
            seed_tracked(db, "a3", "hold", 1.0, created="2026-03-10 15:15:00")
            seed_tracked(db, "b1", "buy", -2.0, created="2026-03-03 15:15:00")
        weeks = stats.weekly_compare(today_str="2026-03-11")  # 周三
        assert weeks["this"]["n"] == 3 and weeks["this"]["n_buy"] == 2
        assert weeks["this"]["hit_rate"] == 100.0
        assert weeks["prev"]["n"] == 1 and weeks["prev"]["hit_rate"] == 0.0
        assert weeks["this"]["label"].startswith("2026-03-09")  # 周一~周日窗口

    def test_weekly_errors_three_kinds_sorted(self, tmp_db):
        with get_db() as db:
            seed_tracked(db, "a1", "avoid", 4.0, created="2026-03-10 15:15:00")   # 错杀 4.0
            seed_tracked(db, "a2", "avoid", 1.0, created="2026-03-10 15:15:00")   # 正确回避（不进清单）
            seed_tracked(db, "a3", "hold", 6.0, created="2026-03-10 15:15:00")    # 踏空 6.0
            seed_tracked(db, "a4", "buy", -8.0, created="2026-03-10 15:15:00")    # 亏损 8.0
            seed_tracked(db, "a5", "avoid", 9.0, created="2026-03-10 15:15:00", version="mock")  # mock 剔除
        errors = stats.weekly_errors(today_str="2026-03-11")
        assert [e["kind"] for e in errors] == ["loss_buy", "jump_hold", "miss_avoid"]  # 倒序按幅度
        assert errors[0]["t5_pct"] == -8.0
        assert all(e["symbol"] != "a5" for e in errors)

    def test_stats_b9_single_counting_basis(self, tmp_db):
        """B-9：决策数 = 买/观/避合计（不再用 outcomes 条数造出第二套数）。"""
        with get_db() as db:
            cur = db.execute(
                """INSERT INTO analyses (symbol, name, decision, confidence, strategy_version, created_at)
                   VALUES ('600519', 'X', 'buy', 0.6, 'v1', '2026-03-10 15:15:00')""")
            db.execute(
                """INSERT INTO analyses (symbol, name, decision, confidence, strategy_version, created_at)
                   VALUES ('000858', 'Y', 'hold', 0.5, 'v1', '2026-03-10 15:16:00')""")
            db.execute(  # 只给 1 条 outcome → 旧口径 n_analyses=1 与买/观/避=2 打架
                """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct)
                   VALUES (?, '600519', 'buy', 10, 1.0)""", (cur.lastrowid,))
        s = stats.strategy_stats()[0]
        assert s["n_analyses"] == s["n_buy"] + s["n_hold"] + s["n_avoid"] == 2
        assert s["n_tracked"] == 1 and s["n_backfill"] == 0

    def test_version_compare_rows(self, tmp_db):
        with get_db() as db:
            seed_tracked(db, "a1", "avoid", 5.0, conf=0.8, created="2026-03-10", version="v1")
            seed_tracked(db, "b1", "avoid", 5.0, conf=0.8, created="2026-03-10", version="v2")
            seed_tracked(db, "b2", "avoid", -1.0, conf=0.8, created="2026-03-10", version="v2")
        rows = {r["version"]: r for r in stats.version_compare()}
        assert rows["v1"]["miss_rate"] == 100.0 and rows["v2"]["miss_rate"] == 50.0
        assert rows["v1"]["tracked"] == 1 and rows["v2"]["tracked"] == 2

    def test_review_page_renders_compare_week_errors(self, tmp_db):
        with get_db() as db:
            seed_tracked(db, "a1", "buy", 3.0, created=f"{today()} 15:15:00")
            seed_tracked(db, "b1", "avoid", 5.0, version="v2", created=f"{today()} 15:16:00")
        html = client.get("/review").text
        assert "本周 vs 上周" in html and "本周错误决策清单" in html
        assert "错杀回避" in html  # 今日 avoid t5=+5 进清单（本周窗口）
        assert "新旧版本对比" in html  # v1/v2 两个版本 → 并排对比卡渲染


# ============================ 迁移兼容：旧库升级 ============================

class TestMigrationCompat:
    def test_old_db_single_row_account_migrates(self, tmp_path, monkeypatch):
        """旧库（CHECK id=1 单行账户、无 source/account 列）→ init_db 迁移后数据保全。"""
        import sqlite3

        db_path = tmp_path / "legacy.db"
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE sim_account (id INTEGER PRIMARY KEY CHECK (id = 1), cash REAL NOT NULL,
                                      initial_capital REAL NOT NULL, updated_at TEXT);
            CREATE TABLE sim_trades (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
                                     status TEXT NOT NULL, target_amount REAL NOT NULL,
                                     strategy_version TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
            INSERT INTO sim_account VALUES (1, 888888.0, 1000000.0, '2026-01-01');
            INSERT INTO sim_trades (symbol, status, target_amount, created_at)
                VALUES ('600519', 'open', 100000, '2026-01-02');
        """)
        conn.commit()
        conn.close()
        monkeypatch.setenv("DB_PATH", str(db_path))
        from stock_monitor.config import get_settings
        import stock_monitor.db as db_mod

        get_settings.cache_clear()
        try:
            db_mod.init_db()
            with get_db() as db:
                acc = db.execute("SELECT name, cash, initial_capital FROM sim_account").fetchall()
                assert len(acc) == 1
                assert acc[0]["name"] == "default" and acc[0]["cash"] == 888888.0  # 数据保全
                cols = {r["name"] for r in db.execute("PRAGMA table_info(sim_trades)")}
                assert "account" in cols
                assert db.execute(
                    "SELECT account FROM sim_trades").fetchone()["account"] == "default"
            engine.ensure_account("v2")  # 迁移后的库可正常建试跑账户
            assert engine.get_account("v2")["initial_capital"] == 1000000.0
        finally:
            get_settings.cache_clear()
