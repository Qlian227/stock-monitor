"""板块数据链路测试：东财板块清单分页解析、板块日K、sector_info 组装与路由。"""
import json

import pandas as pd
import pytest

from stock_monitor import bottom, cache
from stock_monitor.datasource import board
from stock_monitor.db import dumps, get_db


class TestIndustryBoards:
    def test_pagination_and_parse(self, monkeypatch):
        pages = {
            1: {"total": 201, "diff": [{"f12": f"BK{i:03d}", "f14": f"板块{i}", "f3": 1.5} for i in range(100)]},
            2: {"total": 201, "diff": [{"f12": f"BK1{i:02d}", "f14": f"板块二{i}", "f3": -0.5} for i in range(100)]},
            3: {"total": 201, "diff": [{"f12": "BK999", "f14": "末尾板块", "f3": None}]},
        }
        calls = []

        def fake_get_json(url, params, tries=2):
            calls.append(params["pn"])
            return {"data": pages[params["pn"]]}

        monkeypatch.setattr(board, "_get_json", fake_get_json)
        out = board.industry_boards()
        assert calls == [1, 2, 3]
        assert len(out) == 201
        assert out["板块0"] == {"code": "BK000", "pct_today": 1.5}
        assert out["末尾板块"]["pct_today"] is None

    def test_diff_dict_shape(self, monkeypatch):
        """东财 np=1 偶发返回 dict 形态的 diff，同样要能解析。"""

        def fake_get_json(url, params, tries=2):
            return {"data": {"total": 1, "diff": {"0": {"f12": "BK001", "f14": "白酒", "f3": 2.0}}}}

        monkeypatch.setattr(board, "_get_json", fake_get_json)
        assert board.industry_boards() == {"白酒": {"code": "BK001", "pct_today": 2.0}}

    def test_failure_raises(self, monkeypatch):
        def boom(url, params, tries=2):
            raise ValueError("接口失败")

        monkeypatch.setattr(board, "_get_json", boom)
        with pytest.raises(ValueError):
            board.industry_boards()


class TestBoardConstituents:
    def test_parse_sorted_by_cap(self, monkeypatch):
        def fake_get_json(url, params, tries=2):
            assert params["fs"] == "b:BK1036" and params["fid"] == "f20"
            return {"data": {"total": 300, "diff": [
                {"f12": "688981", "f14": "中芯国际"},
                {"f12": "002049", "f14": "紫光国微"},
                {"f12": "300661", "f14": "圣邦股份"},
            ]}}

        monkeypatch.setattr(board, "_get_json", fake_get_json)
        out = board.board_constituents("BK1036", n=3)
        assert out == [{"code": "688981", "name": "中芯国际"},
                       {"code": "002049", "name": "紫光国微"},
                       {"code": "300661", "name": "圣邦股份"}]

    def test_failure_raises(self, monkeypatch):
        def boom(url, params, tries=2):
            raise ValueError("接口失败")

        monkeypatch.setattr(board, "_get_json", boom)
        with pytest.raises(ValueError):
            board.board_constituents("BK1036")


class TestCompositeTrend:
    """等权合成：61 根日K、起点=100；错位股剔除；不足 3 只报错。"""

    def _df(self, dates, closes):
        return pd.DataFrame({"date": dates, "close": closes})

    def _dates61(self):
        return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=61)]

    def test_composite_math(self, monkeypatch):
        dates = self._dates61()
        # 三只同涨幅路径的股：每天 +1% → 等权指数也每天 +1%
        closes = [100.0 * (1.01 ** i) for i in range(61)]
        monkeypatch.setattr(board, "board_constituents",
                            lambda code, n=12: [{"code": f"30066{i}", "name": f"股{i}"} for i in range(3)])
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_daily", lambda code, bars=80: self._df(dates, closes))
        t = bottom._composite_trend("BK1036")
        assert t["members"] == 3
        assert t["last_date"] == dates[-1]
        assert t["chg_5d"] == 5.10  # (1.01**5 - 1) ≈ 5.101%
        assert t["chg_20d"] == 22.02  # (1.01**20 - 1) ≈ 22.019%
        assert t["chg_60d"] == 81.67  # (1.01**60 - 1) ≈ 81.670%
        assert len(t["recent"]) == 10
        assert t["recent"][-1] == {"date": dates[-1], "close": round(100.0 * 1.01 ** 60, 2), "pct": 1.0}
        assert t["recent"][0]["date"] == dates[51]

    def test_misaligned_and_failed_dropped(self, monkeypatch):
        dates = self._dates61()
        closes = [100.0 * (1.01 ** i) for i in range(61)]
        shifted = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-02", periods=61)]
        cands = [{"code": f"30066{i}", "name": f"股{i}"} for i in range(5)]

        def fake_fetch(code, bars=80):
            if code == "300660":  # 日期错位（停牌日历不齐）
                return self._df(shifted, closes)
            if code == "300661":  # 拉取失败
                raise ValueError("kline down")
            return self._df(dates, closes)

        monkeypatch.setattr(board, "board_constituents", lambda code, n=12: cands)
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_daily", fake_fetch)
        t = bottom._composite_trend("BK1036")
        assert t["members"] == 3  # 5 只候选，1 错位 1 失败

    def test_too_few_raises(self, monkeypatch):
        dates = self._dates61()
        monkeypatch.setattr(board, "board_constituents",
                            lambda code, n=12: [{"code": "300660", "name": "独苗"}])
        from stock_monitor.datasource import stock as ds

        monkeypatch.setattr(ds, "fetch_daily",
                            lambda code, bars=80: self._df(dates, [100.0] * 61))
        with pytest.raises(ValueError):
            bottom._composite_trend("BK1036")


class TestSectorInfo:
    def _seed(self, industry="白酒", symbol="600001"):
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, industry, first_seen, last_seen, stats, updated_at)
                   VALUES (?, '深跌股', 'falling', ?, '2026-09-13 10:00:00', '2026-09-13 15:00:00', ?, '2026-09-13 15:00:00')""",
                (symbol, industry, dumps({"drop_20d": -25.0, "price": 9.0})),
            )

    def _patch_market(self, monkeypatch, boards="default"):
        if boards == "default":
            boards = {"白酒": {"code": "BK0194", "pct_today": 1.2}}
        monkeypatch.setattr(bottom, "board_map", lambda: boards)
        monkeypatch.setattr(board, "board_constituents",
                            lambda code, n=12: [{"code": f"30066{i}", "name": f"股{i}"} for i in range(3)])
        from stock_monitor.datasource import stock as ds

        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=61)]
        closes = [100.0 * (1.01 ** i) for i in range(61)]
        monkeypatch.setattr(ds, "fetch_daily",
                            lambda code, bars=80: pd.DataFrame({"date": dates, "close": closes}))

    def test_ok_payload(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:")
        self._seed()
        self._patch_market(monkeypatch)
        d = bottom.sector_info("600001")
        assert d["ok"] and d["board"] == "白酒" and d["code"] == "BK0194"
        assert d["stock_drop_20d"] == -25.0
        assert d["chg_5d"] == 5.10 and d["chg_20d"] == 22.02 and d["chg_60d"] == 81.67
        assert d["members"] == 3
        assert len(d["recent"]) == 10 and d["recent"][-1]["pct"] == 1.0

    def test_no_row(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:")
        self._patch_market(monkeypatch)
        assert bottom.sector_info("999999")["ok"] is False

    def test_no_industry(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:")
        self._seed(industry="")
        self._patch_market(monkeypatch)
        assert "行业" in bottom.sector_info("600001")["error"]

    def test_unknown_board(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:")
        self._seed()
        self._patch_market(monkeypatch, boards={})
        assert "未找到板块" in bottom.sector_info("600001")["error"]

    def test_trend_failure_degrades(self, tmp_db, monkeypatch):
        cache.invalidate("bottom:")
        self._seed()
        monkeypatch.setattr(bottom, "board_map", lambda: {"白酒": {"code": "BK0194", "pct_today": 1.2}})

        def boom(code, n=12):
            raise ValueError("接口失败")

        monkeypatch.setattr(board, "board_constituents", boom)
        assert "拉取失败" in bottom.sector_info("600001")["error"]

    def test_corrupt_stats_degrades(self, tmp_db, monkeypatch):
        """stats 脏数据不炸路由，个股对照显示为 —。"""
        cache.invalidate("bottom:")
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, industry, first_seen, last_seen, stats, updated_at)
                   VALUES ('600001', '深跌股', 'falling', '白酒', '2026-09-13', '2026-09-13', 'not-json', '2026-09-13')""")
        self._patch_market(monkeypatch)
        d = bottom.sector_info("600001")
        assert d["ok"] and d["stock_drop_20d"] is None


class TestSectorRoute:
    def _seed(self):
        with get_db() as db:
            db.execute(
                """INSERT INTO bottom_watchlist (symbol, name, status, industry, first_seen, last_seen, stats, updated_at)
                   VALUES ('600001', '深跌股', 'falling', '白酒', '2026-09-13 10:00:00', '2026-09-13 15:00:00',
                           '{"drop_20d": -25.0}', '2026-09-13 15:00:00')""")

    def test_route_ok(self, tmp_db, monkeypatch):
        from stock_monitor.web import routes

        cache.invalidate("bottom:")
        self._seed()
        monkeypatch.setattr(bottom, "board_map", lambda: {"白酒": {"code": "BK0194", "pct_today": 0.8}})
        monkeypatch.setattr(board, "board_constituents",
                            lambda code, n=12: [{"code": f"30066{i}", "name": f"股{i}"} for i in range(3)])
        from stock_monitor.datasource import stock as ds

        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=61)]
        closes = [100.0 * (1.01 ** i) for i in range(61)]
        monkeypatch.setattr(ds, "fetch_daily",
                            lambda code, bars=80: pd.DataFrame({"date": dates, "close": closes}))
        resp = routes.bottom_sector("600001")
        data = json.loads(resp.body)
        assert data["ok"] and data["board"] == "白酒" and data["chg_5d"] == 5.10
        assert data["members"] == 3
        assert data["recent"][-1]["date"] == dates[-1]

    def test_route_unknown_symbol(self, tmp_db, monkeypatch):
        from stock_monitor.web import routes

        cache.invalidate("bottom:")
        monkeypatch.setattr(bottom, "board_map", lambda: {})
        data = json.loads(routes.bottom_sector("999999").body)
        assert data["ok"] is False

    def test_route_bad_symbol(self, tmp_db):
        from stock_monitor.web import routes

        data = json.loads(routes.bottom_sector("abc").body)
        assert data["ok"] is False
