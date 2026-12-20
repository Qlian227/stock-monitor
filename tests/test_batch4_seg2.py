"""批次四第二段测试（DECISION-16/17/18）：门槛新口径、归因三切片、回填标注与成本预估、
默认版本人工切换（无自动路径）、复盘周对比/错误清单/版本对比。
全离线：mock 行情与 LLM，不触网。"""
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_monitor import analyzer, iterate, report
from stock_monitor.backfill import run_decisions
from stock_monitor.db import get_db, get_setting, set_setting
from stock_monitor.main import app
from stock_monitor.review import stats

from .review_samples import local_review, snapshot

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
         snapshot(created,version,{"board_today":{"pct_change":board_pct}}), source,
         created if len(created)>10 else created+" 16:00:00"),
    )
    db.execute(
        """INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close, t5_pct, idx_t5_pct,excess_t5_pct)
           VALUES (?, ?, ?, 10.0, ?, ?,?)""",
        (cur.lastrowid, symbol, decision, t5, 1 if excess is None else t5-excess, t5 - 1 if excess is None else excess),
    )


@pytest.fixture
def no_index(monkeypatch):
    """归因切片依赖沪深300行情，注入固定涨跌（偶数日收涨/奇数日收跌）。"""
    dates = [d for d in local_review(monkeypatch) if d.startswith("2026-08")][:20]
    closes = [3000 + (i if i % 2 == 0 else -5) for i in range(20)]
    df = pd.DataFrame({"date": dates, "close": closes})
    monkeypatch.setattr(report, "_csi300_daily", lambda: df)
    return dates


# ============================ DECISION-16：门槛新口径 ============================

class TestThresholdNewRule:
    """有效 T+5 决策需同时覆盖足够多的交易日和样本。"""

    @pytest.fixture(autouse=True)
    def _calendar(self,monkeypatch):
        self.days=local_review(monkeypatch)

    def test_tracked_counts_all_decisions_not_only_buy(self, tmp_db):
        with get_db() as db:
            for i in range(50):  # 全是 hold/avoid，0 条 buy
                seed_tracked(db, f"6{i:05d}", "hold" if i % 2 else "avoid", 1.0,created=self.days[i%20])
        th = iterate.threshold_status("v1")
        assert th["tracked"] == 50 and th["tracked_buys"] == 0
        assert th["ok"] is True  # 旧口径（只数 buy）下永远不达标——新口径修复

    def test_span_without_count_is_insufficient(self, tmp_db):
        with get_db() as db:
            for i in range(20):  # 20 个不同日期，每条仅 1 条决策
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=self.days[i])
        th = iterate.threshold_status("v1")
        assert th["days_span"] == 20 and th["ok"] is False

    def test_below_both_not_ok(self, tmp_db):
        with get_db() as db:
            for i in range(10):
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=self.days[i])
        th = iterate.threshold_status("v1")
        assert th["ok"] is False and "不限" in th["rule"]

    def test_eta_requires_both_conditions(self, tmp_db):
        with get_db() as db:
            for j in range(10):  # 近两天各 10 条 → 日均 10 条
                for i in range(2):
                    d = self.days[-6-i]
                    seed_tracked(db, f"6{j:02d}{i:03d}", "hold", 1.0, created=f"{d} 15:15:00")
        th = iterate.threshold_status("v1")
        assert th["tracked"] == 20 and th["tracked_eta"] == 3  # 还差 30 条 ÷ 10 条/日 = 3 天
        assert th["span_eta"] == th["eta_days"] == 18

    def test_eta_none_without_recent_output(self, tmp_db):
        with get_db() as db:
            for i in range(5):  # 全是 20 天前的旧决策
                d = self.days[-30]
                seed_tracked(db, f"6{i:05d}", "hold", 1.0, created=f"{d} 15:15:00")
        th = iterate.threshold_status("v1")
        assert th["tracked_eta"] is None  # 数据不足不给拍脑袋数字（页面显示“—”）
        assert th["span_eta"] == iterate.MIN_TRADE_DAYS - 1
        assert th["eta_days"] is None


# ============================ DECISION-16：归因三切片 ============================

class TestAttributionSlices:
    def test_zero_buy_produces_three_slices(self, tmp_db, no_index):
        """0-buy 数据必须产出归因切片（修「提案恒空」隐藏 blocker）。"""
        with get_db() as db:
            for i in range(6):
                seed_tracked(db, f"6{i:05d}", "avoid", 4.0, created=no_index[1])  # 收涨日错杀
            for i in range(4):
                seed_tracked(db, f"7{i:05d}", "hold", 6.0, created=no_index[2])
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
            seed_tracked(db, "600001", "avoid", 0.1, created=no_index[1])
            seed_tracked(db, "600002", "avoid", 3.0, created=no_index[1])
            seed_tracked(db, "600003", "avoid", 1.0, excess=1.5, created=no_index[1])  # 超额路径边界
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "avoid 错杀率")
        assert s["overall"]["n"] == 3 and s["overall"]["miss_rate"] == pytest.approx(66.7)

    def test_hold_slice_reports_loss_side(self, tmp_db, no_index):
        with get_db() as db:
            seed_tracked(db, "600001", "hold", 6.0, created=no_index[1])
            seed_tracked(db, "600002", "hold", -6.0, created=no_index[1])
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "hold 踏空率")
        assert s["overall"]["jump_rate"] == 50.0 and s["overall"]["loss_rate"] == 50.0

    def test_mono_monotonic_detection(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(4):
                seed_tracked(db, f"a{i}", "buy", 1.0, conf=0.3, created=no_index[1])
                seed_tracked(db, f"b{i}", "buy", 3.0, conf=0.6, created=no_index[1])
                seed_tracked(db, f"c{i}", "buy", 6.0, conf=0.9, created=no_index[1])
        s = next(x for x in report.attribution_slices(version="v1") if x["name"] == "置信度-收益单调性")
        assert s["monotonic"] is True
        assert [b["avg_t5"] for b in s["buckets"]] == [1.0, 3.0, 6.0]

    def test_slice_gap_note_counts_shortage(self, tmp_db, no_index):
        with get_db() as db:
            for i in range(6):
                seed_tracked(db, f"6{i:05d}", "avoid", 4.0, created=no_index[1])
        slices = report.attribution_slices(version="v1")
        avoid = next(x for x in slices if x["name"] == "avoid 错杀率")
        gap = iterate.slice_gap_note(avoid)
        assert gap is not None and gap["need"] >= 4 and "大盘" in gap["group"]
        mono = next(x for x in slices if x["name"] == "置信度-收益单调性")
        assert iterate.slice_gap_note(mono) is not None  # 三桶全空 → 缺口 10

    def test_build_changes_new_slice_templates(self, tmp_db, no_index):
        """构造显著错杀差（收涨日 15 条全错杀 vs 收跌日 15 条 0 错杀）→ 提案含回避修订。

        no_index 注入的指数：i=1、3 等收跌，i=2、4 等收涨。
        """
        with get_db() as db:
            for i in range(15):
                seed_tracked(db, f"u{i:03d}", "avoid", 5.0, created=no_index[2+2*(i%5)])  # 收涨日错杀
                seed_tracked(db, f"d{i:03d}", "avoid", -1.0, created=no_index[1+2*(i%5)])  # 收跌日正确回避
            for i in range(20):  # 跨度补到 20 天达标
                seed_tracked(db, f"s{i:03d}", "hold", 0.5, created=no_index[i])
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
        # 60 根已收盘日线，统一预留完整的 20 个交易日供复盘
        start = datetime(2026, 5, 1)
        dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(60)]
        df = pd.DataFrame({
            "date": dates, "open": 100.0, "close": 101.0, "high": 102.0, "low": 99.0,
            "volume": 1000.0,
        })
        import stock_monitor.backfill as bf

        monkeypatch.setattr(bf, "fetch_daily", lambda s, bars=180: df)
        monkeypatch.setattr(bf.history, "panel", lambda: None)
        monkeypatch.setattr(analyzer, "llm_config", lambda: {"api_key": "local-test"})
        monkeypatch.setattr(bf, "_index_asof_cache", lambda names, bars=140: {"沪深300": df})

        def fake_snapshot(snapshot, version):
            return {
                "symbol": snapshot["stock"]["symbol"], "name": "贵州茅台", "decision": "hold",
                "confidence": 0.5, "reasons": ["回填"], "risks": [], "summary": "回填链路",
                "price_at_decision": 101.0, "strategy_version": version,
                "suggested_position": 1.0, "holding_period": "mid", "invalidation": "",
                "holder_action": "", "entry_trigger": "", "snapshot": snapshot,
            }
        monkeypatch.setattr(analyzer, "analyze_snapshot", fake_snapshot)

    def test_run_decisions_marks_source_and_version(self, tmp_db, fake_market):
        summary = run_decisions(["600519"], days=2, version="v1")
        assert summary["decisions"] == 2 and summary["errors"] == 0
        with get_db() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT source, created_at, strategy_version FROM analyses").fetchall()]
            assert len(rows) == 2
            assert all(r["source"] == "backfill" for r in rows)  # 回填标注（CB-6③）
            assert all(r["created_at"].endswith("15:15:00") for r in rows)
            assert all(r["strategy_version"] == "v1" for r in rows)  # 版本串不掺水，门槛匹配不受影响

    def test_run_decisions_idempotent_on_same_date(self, tmp_db, fake_market):
        run_decisions(["600519"], days=2, version="v1")
        summary = run_decisions(["600519"], days=2, version="v1")
        assert summary["decisions"] == 0 and summary["skipped"] == 2  # 行级幂等：同日跳过




# ============================ DECISION-17：默认版本人工切换 ============================

class TestDefaultVersionSwitch:
    def test_default_version_reads_settings_with_fallback(self, tmp_db):
        assert analyzer.default_version() == "auto"  # 未指定模板，逐股自动选择
        set_setting(analyzer.DEFAULT_VERSION_KEY, "nonexistent")
        assert analyzer.default_version() == "auto"  # 无效旧配置不直接加载路径

    def test_switch_route_writes_and_logs(self, tmp_db, tmp_path, monkeypatch, caplog):
        strategy_dir = tmp_path / "strategy"
        strategy_dir.mkdir()
        (strategy_dir / "v1.md").write_text("v1", encoding="utf-8")
        (strategy_dir / "v2.md").write_text("v2", encoding="utf-8")
        monkeypatch.setattr(analyzer, "STRATEGY_DIR", strategy_dir)
        with caplog.at_level(logging.INFO, logger="stock_monitor.analyzer"):
            loc = redirect_of(post("/settings/default-version", data={"version": "v2"}))
        assert "msg=" in loc and "自动匹配 → 综合研判·第2版" in loc
        assert get_setting(analyzer.DEFAULT_VERSION_KEY) == "v2"
        assert any("人工切换" in r.message and "v2" in r.message for r in caplog.records)
        assert analyzer.default_version() == "v2"

    def test_switch_route_rejects_unknown_and_noop(self, tmp_db, monkeypatch):
        loc = redirect_of(post("/settings/default-version", data={"version": "v99"}))
        assert "err=" in loc and "不存在" in loc
        loc = redirect_of(post("/settings/default-version", data={"version": "auto"}))
        assert "msg=" in loc and "已是 自动匹配" in loc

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
        analyzer.set_default_version("v1")
        loc = redirect_of(post("/iterate/trial", data={"version": "v1"}))
        assert "err=" in loc and "已是默认版本" in loc  # 默认版本无试跑语义

    def test_trial_route_submits_versioned_job(self, tmp_db, monkeypatch, one_watch):
        from stock_monitor import jobs as jobs_mod

        monkeypatch.setattr(analyzer, "list_strategies", lambda: ["v1", "v2"])
        monkeypatch.setattr(analyzer, "llm_config",
                            lambda: {"api_key": "k", "base_url": "https://x", "model": "m", "timeout": 30})
        captured = {}
        monkeypatch.setattr(jobs_mod, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        loc = redirect_of(post("/iterate/trial", data={"version": "v2"}))
        assert "msg=" in loc and "试跑" in loc and "v2" in loc
        assert captured["name"] == "试跑分析:v2"  # 按版本稳定名互斥
        assert captured["kw"]["resources"] == ("llm",)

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
        assert "历史回填研究" in html and "元（估算）" in html and "bfConfirm" in html
        assert "回填样本不计入迭代门槛" in html
        assert "有效天数（交易日）" in html and "已跟踪 T+5 决策" in html
        assert "归因切片样本进度" in html  # 切片引导区块（空库显示缺卡说明）

    def test_backfill_card_window_note(self, tmp_db, one_watch):
        """回填保留完整的后验时间窗，并告知停牌缺失。"""
        html = client.get("/iterate").text
        assert "预留最近 20 个交易日" in html
        assert "回填从更早的交易日开始" in html and "停牌和缺失数据" in html
        assert '/review?source=backfill' in html


# ============================ DECISION-18：周对比 / 错误清单 / 口径统一 ============================

class TestWeeklyCompareAndErrors:
    @pytest.fixture(autouse=True)
    def _calendar(self, monkeypatch):
        local_review(monkeypatch)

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
            seed_tracked(db, "a1", "buy", 3.0, created="2026-03-10 15:15:00")
            seed_tracked(db, "b1", "avoid", 5.0, version="v2", created="2026-03-10 15:16:00")
        html = client.get("/review").text
        assert "已出结果的周对比" in html and "本期值得复查的判断" in html
        assert "错杀回避" in html  # 已有 T+5 的回避判断进清单
        assert "新旧版本对比" in html  # v1/v2 两个版本 → 并排对比卡渲染
