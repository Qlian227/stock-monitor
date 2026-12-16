"""批次一路由测试（T2 通道语义 / T3 无效代码拦截 / T4 事件接口），全离线 mock。

提示通道约定：成功=绿条（?msg=）、失败/拒绝=黄条（?err=），且错误文案不暴露原始异常（DECISION-2）。
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stock_monitor.db import get_db, get_setting
from stock_monitor.main import app
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器）

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"


def post(url, data=None):
    return client.post(url, data=data, follow_redirects=False)  # 303 不自动跟随，断言 Location


def redirect_of(r) -> str:
    from urllib.parse import unquote

    assert r.status_code == 303, r.status_code
    return unquote(r.headers["location"])  # 解码中文文案便于断言


def mock_fetch_name(monkeypatch, value):
    """注入 fetch_name：str=正常名称；Exception=行情源故障。"""
    from stock_monitor.datasource import stock as ds

    if isinstance(value, Exception):
        def boom(symbol):
            raise value
        monkeypatch.setattr(ds, "fetch_name", boom)
    else:
        monkeypatch.setattr(ds, "fetch_name", lambda s: value)


class TestChannelSemantics:
    """T2：全站横扫后关键端点的通道语义与人话文案。"""


    def test_evaluate_success_uses_msg_channel(self, tmp_db, monkeypatch):
        tasks = []
        monkeypatch.setattr(routes.jobs, "submit", lambda name, fn, **kw: tasks.append(fn) or "job")
        loc = redirect_of(post("/review/evaluate"))
        assert "msg=" in loc and "err=" not in loc
        assert "已提交后台复盘评估" in loc and len(tasks) == 1
        assert "新增或补齐" in tasks[0]()

    def test_settings_save_success_uses_msg_channel(self, tmp_db):
        loc = redirect_of(post("/settings/save", data={"base_url": "https://x.example.com/v4",
                                                              "model": "m", "api_key": "", "llm_timeout": ""}))
        assert "msg=" in loc and "已保存" in loc

    def test_settings_test_success_uses_msg_channel(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "chat_llm", lambda *a, **k: '{"ok": true}')
        loc = redirect_of(post("/settings/test", data={"base_url": "", "model": "", "api_key": ""}))
        assert "msg=" in loc and "连接成功" in loc

    def test_settings_test_success_persists_and_tolerates_non_json(self, tmp_db, monkeypatch):
        # 加载慢治理后测试成功自动落库；模型回复非纯 JSON（DeepSeek 附带文字）不再误判失败
        monkeypatch.setattr(routes.analyzer, "chat_llm", lambda *a, **k: "您好，我是 DeepSeek，已就绪")
        loc = redirect_of(post("/settings/test", data={
            "base_url": "https://api.deepseek.com", "model": "deepseek-flash", "api_key": "sk-ds-test"}))
        assert "msg=" in loc and "连接成功" in loc
        assert get_setting("llm_model") == "deepseek-flash"
        assert get_setting("llm_base_url") == "https://api.deepseek.com"
        assert get_setting("llm_api_key") == "sk-ds-test"

    def test_settings_test_failure_no_raw_exception(self, tmp_db, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("HTTP 401 unauthorized secret-detail")
        monkeypatch.setattr(routes.analyzer, "chat_llm", boom)
        loc = redirect_of(post("/settings/test", data={"base_url": "", "model": "", "api_key": ""}))
        assert "err=" in loc and "连接失败" in loc
        assert "secret-detail" not in loc and "RuntimeError" not in loc  # 不拼原始异常

    def test_iterate_generate_rejection_uses_err_channel(self, tmp_db):
        """空库门槛不达标：拒绝文案必须走黄条（原走绿条，B-13）。"""
        loc = redirect_of(post("/iterate/generate", data={"version": "v1"}))
        assert "err=" in loc and "msg=" not in loc
        assert "未生成提案" in loc

    def test_iterate_decide_unknown_uses_err_channel(self, tmp_db):
        """提案不存在：错误必须走黄条（原走绿条，B-15）。"""
        loc = redirect_of(post("/iterate/decide", data={"id": "999", "approve": "0"}))
        assert "err=" in loc and "提案不存在" in loc

    def test_review_page_renders_msg_banner(self, tmp_db):
        """review 页此前只有 err 通道：msg 须能渲染（base.html 绿条）。"""
        r = client.get("/review", params={"msg": "已评估 3 条决策"})
        assert r.status_code == 200 and "已评估 3 条决策" in r.text

    def test_settings_page_renders_msg_banner(self, tmp_db):
        r = client.get("/settings", params={"msg": "已保存"})
        assert r.status_code == 200 and "已保存" in r.text


class TestMessageRendering:
    """L2-1/L2-2/L3-17 复验：303 Location 之外，GET 页面必须真渲染出消息条。"""


    def test_monitor_page_renders_err_banner(self, tmp_db):
        r = client.get("/monitor", params={"err": "测试错误"})
        assert r.status_code == 200 and 'class="alert"' in r.text and "测试错误" in r.text

    def test_iterate_page_renders_err_banner(self, tmp_db):
        """generate 拒绝/decide 错误走 err：迭代页此前不接 err 形参，消息永远不渲染。"""
        loc = redirect_of(post("/iterate/decide", data={"id": "999", "approve": "0"}))
        assert "err=" in loc
        r = client.get(loc)
        assert r.status_code == 200 and "提案不存在" in r.text
        assert 'class="alert"' in r.text  # 黄条通道

    def test_iterate_msg_renders_once(self, tmp_db):
        """L3-19：msg 由 base 绿条渲染，iterate.html 灰字重复已移除。"""
        r = client.get("/iterate", params={"msg": "提示文本XYZ"})
        assert "提示文本XYZ" in r.text
        assert r.text.count("提示文本XYZ") == 1

    def test_scan_page_renders_msg_banner(self, tmp_db, monkeypatch):
        """精选提交成功走 msg：扫描页此前只接 err，消息不渲染。"""
        # scan 页会拉行情/扫描数据：mock 掉重网络调用，保持离线
        monkeypatch.setattr(routes.market, "market_overview",
                            lambda: {"china": [], "overseas": [], "usdcny": None})
        monkeypatch.setattr(routes.em, "all_boards", dict)
        monkeypatch.setattr(routes.cache, "cached", lambda key, ttl, fn: {})
        r = client.get("/scan", params={"msg": "已提交精选前 5 只"})
        assert r.status_code == 200 and "已提交精选前 5 只" in r.text


class TestWatchlistAddValidation:
    """T3：无效代码拒绝不入库；各板块正常代码不受影响（mock 行情源，不触网）。"""

    def test_invalid_code_rejected_when_name_falls_back(self, tmp_db, monkeypatch):
        mock_fetch_name(monkeypatch, "999999")  # 行情源查无名称 → 回退代码本身（A-03 根因）
        loc = redirect_of(post("/watchlist/add", data={"symbol": "999999"}))
        assert "err=" in loc and "查无此股" in loc
        with get_db() as db:
            n = db.execute("SELECT COUNT(*) AS n FROM watchlist WHERE symbol = '999999'").fetchone()["n"]
        assert n == 0  # 不入库

    def test_bad_format_rejected(self, tmp_db, monkeypatch):
        loc = redirect_of(post("/watchlist/add", data={"symbol": "abc123"}))
        assert "err=" in loc and "代码格式无效" in loc
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM watchlist").fetchone()["n"] == 0

    def test_source_down_rejected_no_raw_exception(self, tmp_db, monkeypatch):
        mock_fetch_name(monkeypatch, RuntimeError("conn refused to push2his"))
        loc = redirect_of(post("/watchlist/add", data={"symbol": "600519"}))
        assert "err=" in loc and "行情源暂时不可用" in loc
        assert "conn refused" not in loc  # 不拼原始异常
        with get_db() as db:
            assert db.execute("SELECT COUNT(*) AS n FROM watchlist").fetchone()["n"] == 0

    @pytest.mark.parametrize("symbol", [
        "600519",  # 沪主板
        "000858", "300750",  # 深主板 / 创业板
        "688981",  # 科创板
        "510300",  # 沪 ETF
        "159915",  # 深 ETF
        "832000", "430047",  # 北交所
        "002674",  # 中小板段
    ])
    def test_valid_codes_accepted(self, tmp_db, monkeypatch, symbol):
        """不得误伤：各板段正常代码 + 真实名称 → 正常入库。"""
        mock_fetch_name(monkeypatch, f"股票{symbol}")
        loc = redirect_of(post("/watchlist/add", data={"symbol": symbol}))
        assert "err=" not in loc
        with get_db() as db:
            row = db.execute("SELECT name FROM watchlist WHERE symbol = ?", (symbol,)).fetchone()
        assert row is not None and row["name"] == f"股票{symbol}"


class TestIntradayEventsApi:
    """T4 数据接口：看板轮询 /intraday/events 的返回结构（DOM 插条的数据源）。"""

    def test_events_payload_shape(self, tmp_db):
        with get_db() as db:
            cur = db.execute(
                "INSERT INTO intraday_plans (symbol, trade_date, plan_json, status, created_at) "
                "VALUES ('600519', date('now','localtime'), '{}', 'active', datetime('now','localtime'))"
            )
            db.execute(
                "INSERT INTO intraday_events (plan_id, symbol, event_type, trigger_price, actual_price, "
                "llm_confirmed, advice_text, created_at) "
                "VALUES (?, '600519', 'dip_buy', 1700.0, 1698.5, NULL, '回踩低吸，控制仓位', datetime('now','localtime'))",
                (cur.lastrowid,),
            )
        r = client.get("/intraday/events")
        assert r.status_code == 200
        body = r.json()
        assert body["events"], "今日事件应返回非空"
        ev = body["events"][0]
        assert {"id", "symbol", "event_type", "trigger_price", "actual_price",
                "llm_confirmed", "advice_text", "created_at"} <= set(ev)
        assert ev["symbol"] == "600519" and ev["advice_text"] == "回踩低吸，控制仓位"
        assert "time" in body  # 前端展示用

    def test_events_empty_when_none(self, tmp_db):
        body = client.get("/intraday/events").json()
        assert body["events"] == []


class TestTemplateRefreshGuard:
    """T4 回归护栏：轮询不得整页 reload/导航；局部更新与 dirty 保护代码必须存在。"""

    def test_dashboard_no_full_reload(self):
        assert "location.reload" not in (TPL_DIR.parent / "static/monitor.js").read_text()

    def test_base_no_fullpage_navigation(self):
        text = (TPL_DIR / "base.html").read_text() + (TPL_DIR.parent / "static/app.js").read_text()
        assert "location.href" not in text
        assert "showToast" in text and 'id="toasts"' in text  # toast 通道存在

    def test_dirty_form_guard_in_both_pollers(self):
        base = (TPL_DIR / "base.html").read_text() + (TPL_DIR.parent / "static/app.js").read_text()
        assert "formDirty" in base and "whenIdle" in base
        assert ".hold-edit[open]" in (TPL_DIR.parent / "static/monitor.js").read_text()

    def test_review_mock_switch_links(self):
        assert "?mock=1" in (TPL_DIR / "review.html").read_text()
