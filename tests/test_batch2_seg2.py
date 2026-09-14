"""批次二第二段测试（DECISION-7 抄底重点化 / DECISION-8 扫描分层+板块选择器 / DECISION-9 移动端），全离线 mock。

要点：默认视图=全场按近20日跌幅的重点前20（最深必在第1行，修复 A-06 组内榜一误导）；
排序 query 参数白名单（服务端唯一事实源）；分组真懒加载（默认页不渲染 600+ 行）；
全量板块选择器（非强势板块如银行可查）；375px 卡片化的模板护栏。
"""
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stock_monitor import bottom as bottom_mod, trading_days
from stock_monitor.db import dumps, get_db, get_setting, set_setting, today
from stock_monitor.main import app
from stock_monitor.web import routes

client = TestClient(app)  # 不进 with：不触发 lifespan（不起调度器/预热线程）

TPL_DIR = Path(__file__).parents[1] / "src/stock_monitor/web/templates"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """抄底/扫描路由默认离线：心跳、板块清单、市场概览全 mock，缓存清空。"""
    monkeypatch.setattr(routes.market, "market_overview",
                        lambda: {"china": [], "overseas": [], "usdcny": None})
    routes.cache._cache.clear()
    yield
    routes.cache._cache.clear()


def _seed_bottom(n_falling=12, n_stab=12, n_rec=4):
    """28 只覆盖三状态：跌幅递深/连跌数随序号变化，深度与连跌的榜首分属不同股票。

    falling drop=-40..-29 / stabilizing -30..-19 / recovered -18..-15；consec_down=i。
    默认视图（近20日跌幅升序）第 1 行 = 600000（全场最深 -40）；
    连跌降序平铺第 1 行 = 600027（consec=27，恰好是 recovered）。
    """
    i = 0
    specs = [("falling", n_falling, -40.0), ("stabilizing", n_stab, -30.0), ("recovered", n_rec, -18.0)]
    with get_db() as db:
        for status, n, base in specs:
            for k in range(n):
                sym = f"6{i:05d}"
                stats = {"price": 9.0, "pct_change": -2.0, "drop_20d": base + k,
                         "consec_down": i, "up_days_10": 1, "bias_ma20": -15.0,
                         "drawdown_80d": -31.0, "vol_note": "缩量阴跌"}
                db.execute(
                    """INSERT INTO bottom_watchlist (symbol, name, status, industry, first_seen, last_seen, stats, updated_at)
                       VALUES (?, ?, ?, '白酒', '2026-09-13 10:00:00', '2026-09-13 15:00:00', ?, '2026-09-13 15:00:00')""",
                    (sym, f"股票{i}", status, __import__("json").dumps(stats, ensure_ascii=False)))
                i += 1
    return i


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


def _mock_bottom_net(monkeypatch):
    """抄底页网络依赖全 mock（心跳/板块），保持测试离线；LLM 视为已配置（行内分析按钮渲染）。"""
    monkeypatch.setattr(bottom_mod, "cache_ttl", lambda: 300)
    monkeypatch.setattr(bottom_mod, "refresh_members",
                        lambda: {"members": 0, "refreshed": 0, "failed": 0, "transitions": 0, "exited": 0})
    monkeypatch.setattr(bottom_mod, "board_map", lambda: {})
    monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})


class TestSortHelpers:
    """排序纯函数与参数白名单（DECISION-7/8 共用一套实现）。"""

    def test_parse_sort_whitelist(self):
        assert routes.parse_sort("near20_pct", "asc", routes.BOTTOM_SORT_FIELDS) == ("near20_pct", "asc")
        assert routes.parse_sort("drawdown", "desc", routes.BOTTOM_SORT_FIELDS) == ("drawdown", "desc")
        # 白名单外一律回退「不排序」（默认重点视图），不抛错不注入
        assert routes.parse_sort("hack;drop", None, routes.BOTTOM_SORT_FIELDS) is None
        assert routes.parse_sort("", None, routes.BOTTOM_SORT_FIELDS) is None
        assert routes.parse_sort(None, None, routes.BOTTOM_SORT_FIELDS) is None

    def test_parse_sort_default_dir_per_key(self):
        # 方向缺省/非法时取每键最有用的方向（连跌=最久优先）
        assert routes.parse_sort("stall_days", None, routes.BOTTOM_SORT_FIELDS) == ("stall_days", "desc")
        assert routes.parse_sort("stall_days", "sideways", routes.BOTTOM_SORT_FIELDS) == ("stall_days", "desc")
        assert routes.parse_sort("near20_pct", None, routes.BOTTOM_SORT_FIELDS) == ("near20_pct", "asc")

    def test_sort_rows_flat_semantics(self):
        rows = [{"drop_20d": -10.0, "consec_down": 2, "bias_ma20": -1.0, "drawdown_80d": -20.0},
                {"drop_20d": -41.4, "consec_down": 10, "bias_ma20": -9.0, "drawdown_80d": -55.0},
                {"drop_20d": -5.0, "consec_down": 0, "bias_ma20": 2.0, "drawdown_80d": -10.0}]
        out = routes.sort_rows(rows, "near20_pct", "asc", routes.BOTTOM_SORT_FIELDS)
        assert out[0]["drop_20d"] == -41.4  # 全场最深必在第 1 行（A-06 修复）
        out = routes.sort_rows(rows, "stall_days", "desc", routes.BOTTOM_SORT_FIELDS)
        assert out[0]["consec_down"] == 10
        out = routes.sort_rows(rows, "ma20_bias", "asc", routes.BOTTOM_SORT_FIELDS)
        assert out[0]["bias_ma20"] == -9.0
        # 回撤/跌幅存负值："最深"=数值最小=升序
        out = routes.sort_rows(rows, "drawdown", "asc", routes.BOTTOM_SORT_FIELDS)
        assert out[0]["drawdown_80d"] == -55.0

    def test_th_links_toggle_and_default(self):
        links = routes._sort_th_links("near20_pct", "asc", "/bottom", routes.BOTTOM_SORT_FIELDS)
        assert links["near20_pct"]["href"].endswith("dir=desc") and links["near20_pct"]["mark"] == "▲"
        assert links["stall_days"]["href"].endswith("dir=desc") and links["stall_days"]["mark"] == ""
        links2 = routes._sort_th_links(None, None, "/bottom", routes.BOTTOM_SORT_FIELDS)
        assert links2["drawdown"]["href"].endswith("dir=asc")  # 回撤最深=数值最小=升序


class TestBottomDefaultView:
    """DECISION-7 默认视图：全场近20日跌幅升序的重点前 20 + 状态分组折叠（真懒加载）。"""

    def test_top20_only_and_deepest_first(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        n = _seed_bottom()
        assert n == 28
        resp = client.get("/bottom")
        assert resp.status_code == 200
        html = resp.text
        assert html.count('class="b-row"') == 20  # 默认页只渲染重点 20（不渲染 600+ 行）
        first_sym = html.split('data-symbol="', 1)[1].split('"', 1)[0]
        assert first_sym == "600000"  # 全场最深（-40%）在第 1 行（A-06 组内榜一误导修复）
        assert "重点规则一句话" in html and "跌幅最深的就是第 1 行" in html  # 一句话说明
        # 不在重点 20 的股票不渲染其行（懒加载前页面上不存在）
        assert '<tr class="b-row" data-symbol="600025">' not in html
        # 分组折叠：stabilizing 余 4 / recovered 余 4，falling 无余量不渲染
        assert 'data-status="stabilizing"' in html and 'data-status="recovered"' in html
        assert 'data-status="falling"' not in html
        assert html.count("（4 只）") == 2
        assert "点开按需加载" in html
        # 次要列不在常显表头（14 列瘦身为核心 6 列+操作）
        assert ">MA20乖离</th>" not in html and ">量能</th>" not in html
        assert 'data-label="MA20乖离"' in html  # 但在行展开详情里

    def test_flat_sort_any_key(self, tmp_db, monkeypatch):
        """选中任意排序键 = 全场平铺（28 行全渲染，无分组）。"""
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        resp = client.get("/bottom", params={"sort": "stall_days", "dir": "desc"})
        html = resp.text
        assert resp.status_code == 200
        assert html.count('class="b-row"') == 28  # 全场平铺
        first_sym = html.split('data-symbol="', 1)[1].split('"', 1)[0]
        assert first_sym == "600027"  # 连跌最久（27 天）在第 1 行
        assert 'id="bottom-groups"' not in html  # 平铺时状态分组不生效
        assert "全场平铺排序" in html

    def test_invalid_sort_falls_back_to_default_view(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        html = client.get("/bottom", params={"sort": "1; drop table", "dir": "asc"}).text
        assert html.count('class="b-row"') == 20  # 白名单外=默认重点视图
        assert 'id="bottom-groups"' in html

    def test_sort_th_links_and_dropdown(self, tmp_db, monkeypatch):
        from html import unescape

        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        html = unescape(client.get("/bottom").text)
        assert "/bottom?sort=near20_pct&dir=asc" in html  # 表头排序链接
        assert "/bottom?sort=stall_days&dir=desc" in html
        assert 'name="sort"' in html and "<select" in html  # 排序下拉（手机友好）
        html2 = unescape(client.get("/bottom", params={"sort": "near20_pct", "dir": "asc"}).text)
        assert "/bottom?sort=near20_pct&dir=desc" in html2  # 当前列点击=反向切换
        assert "返回重点视图" in html2


class TestBottomGroupLazyLoad:
    """DECISION-7 分组懒加载接口：白名单 + exclude 去重 + 片段渲染。"""

    def test_group_fragment_and_exclude(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        # stabilizing 共 12 只，重点 20 覆盖其中 8 只 → exclude 后余 4
        resp = client.get("/bottom/group", params={"status": "stabilizing", "exclude": "600012,600013"})
        assert resp.status_code == 200
        html = resp.text
        assert html.count('class="b-row"') == 10  # 12 - 2 个 exclude
        assert "600012" not in html and "600013" not in html
        assert 'data-symbol="600020"' in html  # stabilizing 组成员仍在

    def test_group_whitelist_and_empty(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        assert "未知的状态分组" in client.get("/bottom/group", params={"status": "hack"}).text
        # falling 全部在重点 20 内 → exclude 后为空要有人话提示
        all_falling = ",".join(f"6{i:05d}" for i in range(12))
        assert "已全部在重点前 20" in client.get(
            "/bottom/group", params={"status": "falling", "exclude": all_falling}).text

    def test_exited_group(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        with get_db() as db:
            db.execute("UPDATE bottom_watchlist SET status='exited' WHERE symbol='600027'")
        html = client.get("/bottom/group", params={"status": "exited"}).text
        assert 'data-symbol="600027"' in html  # 已出池留档可查（复活语境）
        rows = bottom_mod.watch_rows(statuses=["exited"])
        assert [r["symbol"] for r in rows] == ["600027"]
        assert "600027" not in [r["symbol"] for r in bottom_mod.watch_rows()]  # 默认仍不含出池

    def test_default_view_top20_excluded_from_groups(self, tmp_db, monkeypatch):
        """默认页 data-exclude 携带重点 20 代码，组内不重复展示。"""
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        html = client.get("/bottom").text
        exclude_attr = html.split('data-exclude="', 1)[1].split('"', 1)[0]
        assert exclude_attr.count(",") == 19 and "600000" in exclude_attr


class TestBottomRedirectKeepsSort:
    """TA-9：POST 后回跳透传排序 query（服务端参数=唯一事实源）。"""

    def test_watch_add_keeps_query(self, tmp_db, monkeypatch):
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_name", lambda s: "贵州茅台")
        monkeypatch.setattr(bottom_mod, "watch_add", lambda s, n: (True, "贵州茅台 已加入观察"))
        r = client.post("/bottom/watch", params={"sort": "stall_days", "dir": "desc"},
                        data={"symbol": "600519"}, follow_redirects=False)
        assert r.status_code == 303
        loc = r.headers["location"]
        assert "sort=stall_days" in loc and "dir=desc" in loc and "msg=" in loc

    def test_analyze_keeps_query(self, tmp_db, monkeypatch):
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": ""})
        r = client.post("/bottom/analyze/600001", params={"sort": "drawdown", "dir": "desc"},
                        follow_redirects=False)
        assert r.status_code == 303
        assert "sort=drawdown" in r.headers["location"] and "err=" in r.headers["location"]


class TestScanSortAndFold:
    """DECISION-8：候选表服务端排序（复用 A3 机制）+ 池折叠 + 靠不靠谱折叠。"""

    def _mock_scan(self, monkeypatch):
        import stock_monitor.scanner as scanner_mod
        from stock_monitor.datasource import em

        monkeypatch.setattr(em, "all_boards", lambda: {
            "银行": {"code": "BK0475", "name": "银行", "pct_change": 0.5, "up_count": 30, "down_count": 10},
            "白酒": {"code": "BK0194", "name": "白酒", "pct_change": -1.0, "up_count": 5, "down_count": 15},
            "综合": {"code": "BK0000", "name": "综合", "pct_change": "-", "up_count": 1, "down_count": 1},
        })

        def fake_scan():
            return {
                "pool_size": 5000,
                "styles": [{"style": "momentum", "label": "题材动量", "rule": "r", "strategy": "momentum",
                            "candidates": [
                                {"symbol": "600001", "name": "甲", "price": 10.0, "pct_change": 5.0, "reasons": ["放量"]},
                                {"symbol": "600002", "name": "乙", "price": 20.0, "pct_change": 1.0, "reasons": []},
                                {"symbol": "600003", "name": "丙", "price": 5.0, "pct_change": 8.0, "reasons": []},
                            ]}],
                "buy_pool": [], "watch_pool": [{"symbol": "600010", "name": "丁", "price": 3.0,
                                                "pct_change": 0.2, "reasons": ["未达门槛"]}],
                "avoid_pool": [{"symbol": "600011", "name": "戊", "price": 2.0,
                                "pct_change": -5.0, "reasons": ["ST"]}],
            }

        monkeypatch.setattr(scanner_mod, "market_scan", fake_scan)

    def test_candidates_sort_reuses_bottom_mechanism(self, tmp_db, monkeypatch):
        self._mock_scan(monkeypatch)
        html = client.get("/scan").text
        assert html.index("600001") < html.index("600002") < html.index("600003")  # 默认保持原序
        html2 = client.get("/scan", params={"sort": "pct_change", "dir": "asc"}).text
        body = html2.split("题材动量", 1)[1]
        assert body.index("600002") < body.index("600001") < body.index("600003")  # 升序：1.0 → 5.0 → 8.0
        from html import unescape

        assert "/scan?sort=pct_change&dir=desc" in unescape(html2)  # 表头反向切换
        assert 'name="sort"' in html2 and "恢复默认排序" in html2

    def test_invalid_scan_sort_keeps_default(self, tmp_db, monkeypatch):
        self._mock_scan(monkeypatch)
        html = client.get("/scan", params={"sort": "evil", "dir": "asc"}).text
        assert html.index("600001") < html.index("600002")  # 白名单外=原序

    def test_pools_and_reliability_folded(self, tmp_db, monkeypatch):
        self._mock_scan(monkeypatch)
        # 造 1 条真实策略已跟踪决策：让「靠不靠谱」卡有数据也保持折叠（DECISION-8：不占黄金位）
        from stock_monitor.db import today

        with get_db() as db:
            cur = db.execute(
                """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                         strategy_version, snapshot, created_at)
                   VALUES ('600001', '甲', 'hold', 0.6, '[]', '[]', 's', 'v1', '{}', ?)""",
                (f"{today()} 15:30:00",))
            db.execute(
                "INSERT INTO decision_outcomes (analysis_id, symbol, decision, base_close) "
                "VALUES (?, '600001', 'hold', 10.0)", (cur.lastrowid,))
        html = client.get("/scan").text
        # 观望/回避池与「靠不靠谱」默认折叠只显计数摘要（details 无 open 属性）
        assert '<details class="card fold">' in html
        assert "观望池（1 只）" in html and "回避池（1 只）" in html
        assert "这套方法靠不靠谱" in html and "buy 命中率" in html  # 折叠标题带数字摘要
        for chunk in html.split("<details")[1:]:
            assert "open" not in chunk.split(">")[0]  # 所有折叠卡默认收起
        assert 'data-label="观望原因"' in html  # 池表仍在（点开可见），供 A5 卡片化

    def test_board_selector_rendered(self, tmp_db, monkeypatch):
        self._mock_scan(monkeypatch)
        html = client.get("/scan").text
        assert 'id="board-pick"' in html
        assert ">银行（+0.50%）</option>" in html  # 任意板块（非强势也可查）
        assert 'onclick="pickBoard(\'BK0194\')' in html  # Top8 板块名可点


class TestBoardEndpoints:
    """DECISION-8 板块接口：/boards 全清单 + /board/{code} 成份股，TTL 缓存+容错+白名单。"""

    def _mock_boards(self, monkeypatch, constituents=None, boards_exc=None, cons_exc=None):
        from stock_monitor.datasource import em

        def all_boards():
            if boards_exc:
                raise boards_exc
            return {"银行": {"code": "BK0475", "name": "银行", "pct_change": 0.5},
                    "白酒": {"code": "BK0194", "name": "白酒", "pct_change": -1.0},
                    "综合": {"code": "BK0000", "name": "综合", "pct_change": "-"}}

        def board_constituents(code, limit=8):
            if cons_exc:
                raise cons_exc
            assert limit == 100  # 一次拉全（pz=100 上限），前端截断展示
            return [{"symbol": "601398", "name": "工商银行", "price": 5.4,
                     "pct_change": 1.2, "main_net": 2.3e8}]

        monkeypatch.setattr(em, "all_boards", all_boards)
        monkeypatch.setattr(em, "board_constituents", board_constituents)

    def test_boards_list_sorted(self, tmp_db, monkeypatch):
        self._mock_boards(monkeypatch)
        body = client.get("/boards").json()
        assert body["ok"] is True
        names = [b["name"] for b in body["boards"]]
        assert names == ["银行", "白酒", "综合"]  # 按当日涨幅降序，无数据的排后

    def test_boards_source_failure_degrades(self, tmp_db, monkeypatch):
        self._mock_boards(monkeypatch, boards_exc=RuntimeError("down"))
        body = client.get("/boards").json()
        assert body["ok"] is False and "行情源异常" in body["error"]

    def test_board_constituents_ok(self, tmp_db, monkeypatch):
        self._mock_boards(monkeypatch)
        body = client.get("/board/BK0475").json()
        assert body["ok"] is True and body["rows"][0]["symbol"] == "601398"
        assert body["rows"][0]["main_net"] == 2.3e8

    def test_board_code_whitelist(self, tmp_db, monkeypatch):
        self._mock_boards(monkeypatch)
        body = client.get("/board/b:90 t:3").json()
        assert body["ok"] is False and "格式无效" in body["error"]  # 注入串被白名单拦截
        assert client.get("/board/BK12").json()["ok"] is False  # 位数不符

    def test_board_constituents_failure_degrades(self, tmp_db, monkeypatch):
        self._mock_boards(monkeypatch, cons_exc=RuntimeError("down"))
        body = client.get("/board/BK0475").json()
        assert body["ok"] is False and "行情源异常" in body["error"]


class TestFormActionsCarryQuery:
    """L2B-1：/bottom（与横向 /scan）POST 表单 action 必须渲染当前排序 query。

    浏览器表单提交不会自动带上页面 URL 的 query——裸 action 提交后 303 回裸 /bottom
    丢排序。断言方式=TestClient 渲染真实页面后解析 form action（不是手工拼 POST URL）。
    """

    @staticmethod
    def _actions(html: str) -> list[str]:
        import re

        return re.findall(r'<form[^>]*action="([^"]+)"', html)

    def test_bottom_forms_carry_sort_in_flat_view(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        html = client.get("/bottom", params={"sort": "stall_days", "dir": "desc"}).text
        actions = self._actions(html)
        assert any(a.startswith("/bottom/scan/full?") and "sort=stall_days" in a
                   and "dir=desc" in a for a in actions), actions
        assert any(a.startswith("/bottom/watch?") and "sort=stall_days" in a for a in actions)
        assert any(a.startswith("/bottom/analyze/6") and "sort=stall_days" in a for a in actions)
        # 全量：排序态下页面所有 /bottom POST action 一个不漏都带 query
        posted = [a for a in actions if a.startswith(("/bottom/scan/full", "/bottom/watch", "/bottom/analyze/"))]
        assert posted and all("sort=stall_days" in a and "dir=desc" in a for a in posted)
        assert all("err=" not in a and "msg=" not in a for a in actions)  # 一次性提示不透传

    def test_bottom_forms_bare_in_default_view(self, tmp_db, monkeypatch):
        """默认视图（无排序参数）：action 保持裸路径，不画蛇添足。"""
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        actions = self._actions(client.get("/bottom").text)
        assert "/bottom/scan/full" in actions and "/bottom/watch" in actions
        assert all(not a.startswith(("/bottom/scan/full?", "/bottom/watch?")) for a in actions)

    def test_group_fragment_forms_carry_explicit_sort_only(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        # 显式带 sort 的分组调用：片段内分析表单透传
        html = client.get("/bottom/group",
                          params={"status": "falling", "sort": "stall_days", "dir": "desc"}).text
        assert any(a.startswith("/bottom/analyze/6") and "sort=stall_days" in a for a in self._actions(html))
        # 默认视图的分组 fetch（无 sort 参数）：action 裸路径——提交后仍回分组视图，不被拽到平铺
        html2 = client.get("/bottom/group", params={"status": "falling"}).text
        assert self._actions(html2) and all("sort=" not in a for a in self._actions(html2))

    def test_real_form_submission_roundtrip(self, tmp_db, monkeypatch):
        """端到端：按渲染出的 action 原样提交（浏览器形态）→ 303 回带 query 的 /bottom。"""
        from stock_monitor.datasource import stock as ds

        _mock_bottom_net(monkeypatch)
        _seed_bottom()
        monkeypatch.setattr(ds, "fetch_name", lambda s: "贵州茅台")
        monkeypatch.setattr(bottom_mod, "watch_add", lambda s, n: (True, "贵州茅台 已加入观察"))
        html = client.get("/bottom", params={"sort": "stall_days", "dir": "desc"}).text
        action = next(a for a in self._actions(html) if a.startswith("/bottom/watch"))
        assert "&amp;" in action  # 属性值中 & 按 HTML 转义渲染（浏览器解码后等效 &）
        action = action.replace("&amp;", "&")
        r = client.post(action, data={"symbol": "600519"}, follow_redirects=False)
        assert r.status_code == 303
        loc = r.headers["location"]
        assert "sort=stall_days" in loc and "dir=desc" in loc and "msg=" in loc

    def test_scan_analyze_keeps_query(self, tmp_db, monkeypatch):
        """L3B-R1：精选 POST 处理器透传 query——表单 action 带了 sort/dir，处理器不能丢。"""
        captured = {}
        monkeypatch.setattr(routes.jobs, "submit",
                            lambda name, fn, **kw: captured.update(name=name, kw=kw) or "job1")
        monkeypatch.setattr(routes.analyzer, "llm_config", lambda: {"api_key": "k"})
        r = client.post("/scan/analyze", params={"sort": "pct_change", "dir": "asc"},
                        data={"n": "5"}, follow_redirects=False)
        assert r.status_code == 303
        loc = r.headers["location"]
        assert "sort=pct_change" in loc and "dir=asc" in loc and "msg=" in loc
        assert captured["name"] == "LLM精选"  # DECISION-13：稳定任务名（不再内嵌 n）
        assert captured["kw"] == {"resources": ("llm",)}

    def test_scan_analyze_form_carries_sort(self, tmp_db, monkeypatch):
        """横向同根因（L2B-1）：/scan 精选 POST 表单同样透传当前排序。"""
        import re

        TestScanSortAndFold._mock_scan(self, monkeypatch)
        html = client.get("/scan", params={"sort": "pct_change", "dir": "asc"}).text
        actions = re.findall(r'<form[^>]*action="([^"]+)"', html)
        assert any(a.startswith("/scan/analyze?") and "sort=pct_change" in a and "dir=asc" in a
                   for a in actions), actions


class TestWarmJobSingleflight:
    """L2B-3：调度 warm 任务与启动/请求路径共用 _warm_async 单飞入口。"""

    def test_warm_cache_job_routes_via_singleflight(self, tmp_db, monkeypatch):
        from stock_monitor import scheduler

        called = []
        monkeypatch.setattr(routes, "_warm_async", lambda symbols=None: called.append(symbols))
        scheduler.warm_cache_job()
        assert called == [None]  # 不直连 warm_dashboard_cache（绕过单飞即并发双拉行情源）

    def test_warm_async_dedupes_concurrent(self, tmp_db, monkeypatch):
        """行为面：预热进行中重复调用只跑一次（任意时刻仅一个预热线程）。"""
        import threading
        import time as _t

        started, release, runs = threading.Event(), threading.Event(), []

        def fake_warm(symbols=None):
            runs.append(1)
            started.set()
            release.wait(2)

        monkeypatch.setattr(routes, "warm_dashboard_cache", fake_warm)
        routes._warm_active = False
        try:
            routes._warm_async(None)
            routes._warm_async(None)  # 第二次应被单飞挡掉
            assert started.wait(2)
            _t.sleep(0.05)
            assert len(runs) == 1
        finally:
            release.set()
            deadline = _t.time() + 2
            while routes._warm_active and _t.time() < deadline:
                _t.sleep(0.01)
            routes._warm_active = False  # 兜底复位，防污染同进程后续测试


class TestPremarketWindowAndNonTrading:
    """L4B-1/L4B-4：盘前窗口放宽（工作日 8:50 即可看，不依赖日历当日确认）+
    昨日持仓股明细 + 非交易日态（不出"未跑"警报与"可点分析"邀请）。"""

    def test_premarket_before_calendar_confirm(self, tmp_db, monkeypatch):
        """8:50 工作日、日历尚未确认当日（is_trade_date=False）：仍按盘前态渲染。"""
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 8, 50))
        assert b["premarket"] is True and b["non_trading"] is False
        assert "以日历确认为准" in b["tplan_note"]  # 未确认时说话留有余地

    def test_premarket_confirmed_no_caveat(self, tmp_db, monkeypatch):
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: True)
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 8, 50))
        assert b["premarket"] is True and b["calendar_confirmed"] is True
        assert "若为交易日" not in b["tplan_note"]

    def test_weekend_is_non_trading_not_premarket(self, tmp_db, monkeypatch):
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
        b = routes._today_brief(now_dt=datetime(2026, 9, 19, 10, 0))  # 周六
        assert b["premarket"] is False and b["non_trading"] is True
        assert b["cycle"]["state"] == "non_trading"  # 不出"今日未跑"警报

    def test_weekday_holiday_after_window_is_non_trading(self, tmp_db, monkeypatch):
        monkeypatch.setattr(trading_days, "is_trade_date", lambda d: False)
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 10, 0))  # 周二节假日 10:00
        assert b["premarket"] is False and b["non_trading"] is True
        assert b["cycle"]["state"] == "non_trading"

    def test_run_state_survives_non_trading_check(self, tmp_db):
        """今日已跑过的记录不被非交易日改写（数据在前，状态如实显示）。"""
        set_setting("daily_cycle_at", dumps({"date": today(), "time": "15:30", "analyzed": 1,
                                             "errors": 0, "symbols": 1, "evaluated": 0}))
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 16, 0))
        assert b["cycle"]["state"] == "run"

    def test_yesterday_holdings_detail(self, tmp_db):
        """盘前摘要升级（L4B-1）：昨日有决策的持仓股逐只列决策+结论；同股取最新。"""
        _insert_symbol()
        with get_db() as db:
            db.execute("UPDATE watchlist SET cost_price=45.4, quantity=100 WHERE symbol='600519'")
            db.execute("INSERT INTO watchlist (symbol, name, added_at) VALUES ('300274', '阳光电源', datetime('now','localtime'))")
        _insert_analysis(created="2026-09-14 15:21:00", decision="avoid", symbol="600519", name="有研新材")
        _insert_analysis(created="2026-09-14 15:24:00", decision="hold", symbol="600519", name="有研新材")
        _insert_analysis(created="2026-09-14 15:26:00", decision="buy", symbol="300274", name="阳光电源")  # 未录持仓
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 8, 50))
        y = b["yesterday"]
        assert y["n"] == 3 and y["buys"] == 1
        assert [h["symbol"] for h in y["holdings"]] == ["600519"]  # 只列持仓股
        assert y["holdings"][0]["decision"] == "hold" and y["holdings"][0]["name"] == "有研新材"

    def test_yesterday_no_holdings_gives_one_liner(self, tmp_db):
        _insert_analysis(created="2026-09-14 15:21:00", decision="buy")
        b = routes._today_brief(now_dt=datetime(2026, 9, 15, 8, 50))
        assert b["yesterday"]["holdings"] == []  # 无持仓决策 → 前端渲染一句话


class TestFlatPagination:
    """L4B-2：平铺排序视图前 50 截断（保序即保答案）+「加载更多」翻页；分组懒加载同样截断。"""

    def test_flat_truncated_to_50(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom(n_falling=45, n_stab=20, n_rec=10)  # 75 只
        resp = client.get("/bottom", params={"sort": "near20_pct", "dir": "asc"})
        html = resp.text
        assert html.count('class="b-row"') == routes.FLAT_PAGE  # 只渲染前 50
        assert len(html) < 150 * 1024  # 验收：排序态默认页 <150KB
        first_sym = html.split('data-symbol="', 1)[1].split('"', 1)[0]
        assert first_sym == "600000"  # 保序截断：第 1 行仍是全场最深
        assert "还有 25 只，加载更多" in html
        assert 'data-status="all"' in html and 'data-offset="50"' in html
        assert "已显示 50 / 共 75 只" in html
        assert 'id="bottom-groups"' not in html

    def test_flat_no_more_button_when_within_page(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom()  # 28 只 ≤ 50
        html = client.get("/bottom", params={"sort": "stall_days", "dir": "desc"}).text
        assert 'class="btn group-more"' not in html and "data-offset" not in html  # 无服务端翻页按钮

    def test_group_pagination(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom(n_falling=150, n_stab=0, n_rec=0)
        html = client.get("/bottom/group", params={"status": "falling"}).text
        assert html.count('class="b-row"') == routes.GROUP_PAGE
        assert "还有 50 只，加载更多" in html and 'data-offset="100"' in html
        html2 = client.get("/bottom/group", params={"status": "falling", "offset": "100"}).text
        assert html2.count('class="b-row"') == 50 and "加载更多" not in html2
        assert "没有更多了" in client.get("/bottom/group",
                                          params={"status": "falling", "offset": "300"}).text
        # offset 非法容错回首页
        assert client.get("/bottom/group", params={"status": "falling", "offset": "abc"}).text \
            .count('class="b-row"') == routes.GROUP_PAGE

    def test_group_status_all_flat_remainder(self, tmp_db, monkeypatch):
        _mock_bottom_net(monkeypatch)
        _seed_bottom(n_falling=150, n_stab=0, n_rec=0)
        html = client.get("/bottom/group", params={"status": "all", "sort": "near20_pct",
                                                   "dir": "asc", "offset": "50"}).text
        assert html.count('class="b-row"') == routes.GROUP_PAGE
        first_sym = html.split('data-symbol="', 1)[1].split('"', 1)[0]
        assert first_sym == "600050"  # offset=50：升序第 51 位起（保序接续，seed 公式 drop=-40+k）
        assert "加载更多" not in html  # 150-50-100=0，无剩余


class TestA5ResponsiveGuards:
    """DECISION-9 移动端适配：模板护栏（媒体查询 + 卡片化改造 + 懒加载先行）。"""

    def test_base_media_query_cardize(self):
        css = (TPL_DIR / "base.html").read_text()
        assert "max-width: 767.98px" in css  # <768px 生效（>=1024px 桌面零影响）
        assert ".m-cardize tr { display: block;" in css  # 行变卡片
        assert ".m-cardize td[data-label]::before" in css  # 单元格标签
        assert ".m-cardize tr[hidden] { display: none;" in css  # 展开行可收起不被顶开

    def test_dashboard_table_cardize_labels(self):
        t = (TPL_DIR / "dashboard.html").read_text()
        assert 'id="wl-table"' in t and "m-cardize" in t
        assert 'data-label="最新决策"' in t and 'data-label="操作"' in t
        assert 'data-label="技术面"' in t  # 一句话结论五要素在卡片可见

    def test_bottom_cardize_and_lazyload(self):
        t = (TPL_DIR / "bottom.html").read_text()
        frag = (TPL_DIR / "_bottom_rows.html").read_text()
        assert "m-cardize" in t and 'data-label="近20日跌幅"' in frag  # 行片段承载 data-label
        assert "/bottom/group" in t and "data-exclude" in t  # 懒加载先行（移动端不渲染 600 行）
        assert 'class="b-extra"' in frag  # 次要列进展开

    def test_scan_cardize_and_board_view(self):
        t = (TPL_DIR / "scan.html").read_text()
        assert "m-cardize" in t and 'data-label="代码"' in t
        assert 'id="board-pick"' in t and "/board/" in t
        assert 'data-label="主力净流入"' in t  # 板块成份股五要素

    def test_fragment_partial_has_no_table_skeleton(self):
        t = (TPL_DIR / "_bottom_rows.html").read_text()
        assert "<table" not in t  # 片段只输出行，插入组内 tbody

    def test_group_fetch_checks_resp_ok(self):
        """L2B-7：懒加载 fetch 检查 resp.ok，500 错误页不得注入 tbody。"""
        t = (TPL_DIR / "bottom.html").read_text()
        assert "res.ok" in t and "if (!res.ok) throw" in t

    def test_dashboard_th_rule_tooltips(self):
        """L4B-2 顺手：技术面一句话规则与今日异动定义在看板表头说清。"""
        t = (TPL_DIR / "dashboard.html").read_text()
        assert "均线多头且（MACD金叉或红柱）= 转强" in t
        assert "量比 ≥ 2 记为「今日异动」" in t

    def test_scan_board_add_to_watchlist(self):
        """L4B-3：板块成份股行内「加自选」按钮 + 已自选标注。"""
        t = (TPL_DIR / "scan.html").read_text()
        assert 'action="/watchlist/add"' in t and "WL_SET" in t and "已自选" in t

    def test_premarket_and_non_trading_branches(self):
        """L4B-1/L4B-4 模板分支：盘前持仓明细块与非交易日文案存在。"""
        t = (TPL_DIR / "dashboard.html").read_text()
        assert "昨日决策均非您的持仓股" in t and "brief.yesterday.holdings" in t
        assert "今日非交易日" in t and "可点行内「分析」" in t  # 非交易日不渲染邀请
