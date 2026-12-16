"""市场研究回归。离线验证交易日、行情范围、形态时序和异步加载。"""
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from stock_monitor import cache, research
from stock_monitor.datasource import listings
from stock_monitor.main import app

DAY = "2026-12-11"
STAMP = int(datetime.fromisoformat(DAY + "T15:00:00+08:00").timestamp())
client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_db):
    cache.invalidate()

    def offline(*args, **kwargs):
        pytest.fail("意外外网请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", offline)
    yield
    cache.invalidate()


def test_only_rise_before_drop_and_inclusive_thresholds():
    assert research.find_swing([13, 8, 11, 11], 20, 10) is None
    assert research.find_swing([10, 12, 10.81], 20, 10) is None
    result = research.find_swing([10, 12, 10.8, 12.6], 20, 10)
    assert (result["low"], result["peak"], result["trough"]) == (0, 1, 2)
    assert result["from_peak"] == pytest.approx(5)
    assert result["rebound"] == pytest.approx(100 / 6)


def test_largest_qualified_decline_then_largest_rise():
    best = research.find_swing([10, 15, 12, 20, 14, 28], 20, 10)
    assert (best["low"], best["peak"], best["trough"]) == (0, 3, 4)
    assert best["drop"] == pytest.approx(30)
    tie = research.find_swing([10, 16, 12, 20, 15], 20, 10)
    assert tie["peak"] == 3


def test_directions_and_leader_scope(monkeypatch):
    base = dict(f124=STAMP, f3=3, f109=8, f110="-")
    boards = [dict(base, f12=f"BK{i:04}", f14=name, level=level)
              for i, (name, level) in enumerate([("一级", "1"), ("银行", "2"),
                                                ("芯片", "concept"), ("昨日涨停", "concept")])]
    cache.store("listings:boards", 120, boards)
    cache.store("directory:boards", 120, {b["f12"]: b["level"] for b in boards})
    rows = [dict(base, f2=12, f12=f"{i:06}", f14=name, f100=sector, f6=132, f20=666)
            for i, (name, sector) in enumerate([("银行甲", "银行"), ("*ST乙", "银行"), ("丙", "电子")], 1)]
    # 内存中尚无行情时也应先读全市场快照，不能退回单板块请求。
    monkeypatch.setattr(listings, "_load_market", lambda: {"rows": rows, "date": DAY})
    directions = client.get("/research/directions").json()["rows"]
    assert [b["kind"] for b in directions] == ["industry", "concept"]
    assert directions[0]["d5"] == 8 and directions[0]["d20"] is None
    assert client.get("/research/leaders/bad").status_code == 400
    leaders = client.get("/research/leaders/BK0001").json()
    assert leaders["day"] == DAY and [q["symbol"] for q in leaders["rows"]] == ["000001"]
    assert leaders["rows"][0]["cap"] == 666 and leaders["rows"][0]["amount"] == 132
    monkeypatch.setattr(listings, "_members", lambda code: ["000003"])
    assert research.leaders("BK0002")["rows"][0]["symbol"] == "000003"


def test_radar_filters_overlapping_periods_and_keeps_up_down_distinct():
    def board(name, one, five, twenty, up=6, down=4):
        return dict(f12=name, f14=name, f124=STAMP, level="2", f3=one, f109=five, f110=twenty,
                    f104=up, f105=down)

    assert research.radar() == []  # 首页不占用网络
    rows = [board("当日启动", 3, 4, 5), board("持续", 1, 5, 9), board("分化", 1, 4, 8, 2, 3),
            board("回调", -1, -3, 4), board("单日拉升", 7, 7, 7, 2, 1),
            board("数据不足", 5, "-", None, None, None), board("少数平盘", 3, 4, 6, 0, 0)]
    cache.store("listings:boards", 120, rows)
    result = research.radar(limit=10)
    assert [r["d5"] for r in result] == [7, 5, 4, 4, 4, -3]
    by_name = {r["name"]: r for r in research.directions()}
    assert {k: r["status"] for k, r in by_name.items()} == {
        "当日启动": "启动", "持续": "持续走强", "分化": "分化", "回调": "强势回调",
        "单日拉升": "近周走强", "数据不足": "常态", "少数平盘": "常态"}
    assert by_name["单日拉升"]["prev15"] == 0
    assert by_name["当日启动"]["prev4"] == pytest.approx(100 / 103)
    assert by_name["少数平盘"]["breadth"] is None
    assert by_name["分化"]["breadth"] == 40


def test_research_returns_only_current_day_members(monkeypatch):
    def item(symbol, day):
        return dict(f12=symbol, f124=day, f14="测试", f2=3, f3=2)
    monkeypatch.setattr(listings, "board_levels", lambda: {"BK0001": "2"})
    monkeypatch.setattr(listings, "constituents", lambda *_: [
        item("600001", STAMP), item("600002", STAMP - 86400)])
    assert [r["symbol"] for r in research.leaders("BK0001")["rows"]] == ["600001"]


def test_concept_reuses_verified_directory_after_restart_and_expires_on_new_quotes(monkeypatch, tmp_db):
    import json

    now = {"stamp": STAMP}
    snapshot = {"date": DAY, "rows": [dict(f2=9, f3=1, f14="甲", f12="600001", f124=STAMP),
                                        dict(f2=10, f3=2, f14="乙", f12="600002", f124=STAMP)]}
    levels = {"BK0001": "concept", "BK0002": "concept"}
    monkeypatch.setattr(listings, "board_levels", lambda: levels)
    monkeypatch.setattr(listings, "board_quotes", lambda: [dict(f12=c, f124=now["stamp"]) for c in levels])
    monkeypatch.setattr(listings, "market_snapshot", lambda: snapshot)
    calls = []

    def report(page, code):
        calls.append(code)
        return {"pages": 1, "count": 2, "data": [
            {"SECURITY_CODE": "60" + code[2:], "NEW_BOARD_CODE": code},
            {"SECURITY_CODE": "920003", "NEW_BOARD_CODE": code}]}

    monkeypatch.setattr(listings, "_report", report)
    for n in range(2):
        for c in levels:
            assert research.leaders(c)["rows"][0]["symbol"] == "60" + c[2:]
        cache.invalidate()
    assert calls == ["BK0001", "BK0002"]
    assert listings._members("BK0001") == ["600001"]
    path = tmp_db.parent / "board-members.json"
    doc = json.loads(path.read_bytes())
    doc["boards"]["BK0001"]["codes"] = []
    path.write_text(json.dumps(doc))
    cache.invalidate()
    assert listings._members("BK0001") == ["600001"] and len(calls) == 3
    now["stamp"] += 3 * 86400
    with pytest.raises(ValueError, match="日期"):
        research.leaders("BK0001")
    snapshot["date"] = "2026-12-14"
    for stock in snapshot["rows"]:
        stock["f124"] = now["stamp"]
    assert research.leaders("BK0001")["day"] == snapshot["date"]
    assert len(calls) == 4
    assert set(json.loads(path.read_bytes())["boards"]) == {"BK0001"}


@pytest.mark.parametrize("fault", ["partial", "duplicate", "wrong_board", "unrecognized", "pages"])
def test_corrupt_concept_source_is_not_cached(monkeypatch, tmp_db, fault):
    monkeypatch.setattr(listings, "board_levels", lambda: {"BK0001": "concept"})
    monkeypatch.setattr(listings, "board_quotes", lambda: [dict(f12="BK0001", f124=STAMP)])
    monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": DAY, "rows": []})
    records = [dict(SECURITY_CODE="600001", NEW_BOARD_CODE="BK0001"),
               dict(SECURITY_CODE="600002", NEW_BOARD_CODE="BK0001")]
    source = {"pages": 1, "count": 2, "data": records}
    if fault == "partial":
        source["count"] = 3
    elif fault == "wrong_board":
        records[1]["NEW_BOARD_CODE"] = "BK0002"
    elif fault == "duplicate":
        records[1]["SECURITY_CODE"] = "600001"
    elif fault == "unrecognized":
        records[1]["SECURITY_CODE"] = "abc"
    elif fault == "pages":
        source["pages"] = 2
    monkeypatch.setattr(listings, "_report", lambda *a: source)
    with pytest.raises(ValueError):
        listings._members("BK0001")
    assert not (tmp_db.parent / "board-members.json").exists()
    assert cache.peek("directory:members:BK0001") is None


def test_board_selector_contains_only_scope_fields():
    board = dict(f12="BK0001", f14="测试", f124=STAMP, level="2", f3=1)
    cache.store("listings:boards", 120, [board])
    response = client.get("/research/directions?compact=true")
    assert response.json()["rows"] == [{"code": "BK0001", "name": "测试", "kind": "industry"}]


def test_concurrent_board_downloads_merge_without_duplicate_calls(monkeypatch, tmp_db):
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    codes = ["BK0001", "BK0002"]
    monkeypatch.setattr(listings, "board_quotes", lambda: [dict(f12=c, f124=STAMP) for c in codes])
    monkeypatch.setattr(listings, "market_snapshot", lambda: {"date": DAY, "rows": []})
    calls = []
    barrier = threading.Barrier(2)

    def download(code):
        calls.append(code)
        barrier.wait(3)
        return ["60" + code[2:]]

    monkeypatch.setattr(listings, "_fetch_members", download)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(listings._members, codes * 4)) == [["600001"], ["600002"]] * 4
    assert sorted(calls) == codes
    manifest = tmp_db.parent / "board-members.json"
    assert sorted(json.loads(manifest.read_bytes())["boards"]) == codes
