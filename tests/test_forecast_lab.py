"""预测评估正反例。全部断网。"""

from copy import deepcopy
from datetime import date, timedelta

import numpy as np
import pytest

from stock_monitor import deep_research
from stock_monitor.datasource.history import Panel
from stock_monitor.forecast import archive, baselines, metrics, prepare, settle
from stock_monitor.forecast.run import checked, save


def data():
    rng = np.random.default_rng(917)
    shape = (48, 95)
    close = rng.uniform(7, 13, shape)
    previous = np.roll(close, 1, axis=1)
    dates = tuple((date(2025, 1, 1) + timedelta(days=j)).isoformat() for j in range(95))
    return Panel(
        dates,
        tuple(f"{i:06d}" for i in range(48)),
        close,
        close,
        close,
        close,
        rng.uniform(100, 200, shape),
        np.ones(shape),
        previous,
        100 * (close / previous - 1),
    )


@pytest.mark.parametrize("horizon", [1, 3, 5, 20])
def test_future_changes_and_truncation_cannot_affect_prior(horizon):
    panel = data()
    original = baselines.Walk(panel, panel.dates)
    before, meta = original.predict(panel.dates[63], horizon)
    assert meta["through"] == panel.dates[62]
    changed = deepcopy(panel)
    changed.close[:, 64:] *= 2
    changed.previous[:, 64:] = 1
    changed.volume[:, 70:] = 0
    after, metadata = baselines.Walk(changed, changed.dates).predict(panel.dates[63], horizon)
    np.testing.assert_array_equal(before, after)
    assert metadata == meta and not np.array_equal(
        baselines.future(panel, 63, horizon), baselines.future(changed, 63, horizon)
    )


def test_bad_calendar_or_missing_prices_fail_closed():
    panel = data()
    with pytest.raises(ValueError):
        baselines.Walk(panel, panel.dates[:-1])
    panel.previous[0, 64] = np.nan
    assert np.isnan(baselines.future(panel, 63, 5)[0])
    panel.close[1, 57] = np.nan
    assert np.isnan(baselines.Walk(panel, panel.dates).predict(panel.dates[63], 20)[0][1])
    with pytest.raises(ValueError):
        baselines.future(panel, 92, 5)


@pytest.mark.parametrize(
    "other,status",
    [
        ({1: 0.02, 2: 1.03}, "confirmed"),
        ({2: 1}, "incomplete"),
        ({1: -1, 2: 1}, "mismatch"),
        ({1: 0.02, 2: float("nan")}, "invalid"),
        ({1: 0.02, 2: -0.01}, "direction_conflict"),
    ],
)
def test_independent_price_check(other, status):
    v = {1: 0.02, 2: 0.01 if status == "direction_conflict" else 1.0}
    assert settle.compare(v, other, 2) == status


def filing():
    return dict(
        symbol="000001",
        title="2025年半年度报告",
        day="2025-08-10",
        published="2025-08-09 21:00:00",
        url="https://static.cninfo.com.cn/finalpage/2025-08-10/123.PDF",
    )


def test_time_checks():
    item = filing()
    assert not archive.visible(item, "000001", "2025-08-10")
    assert not archive.visible(item, "000002", "2025-08-11")
    assert archive.visible(item, "000001", "2025-08-11")
    item["published"] = "2025-08-11 09:30:00"
    assert not archive.visible(item, "000001", "2025-08-11")


@pytest.mark.parametrize("bad", ["symbol", "sign", "period", "notice", "unit", "revised", "prior"])
def test_receipts(bad):
    item = filing()
    pages = ["股票代码 000001", "单位：元 经营活动产生的现金流量净额 -12,345.60 34,567.81"]
    row = dict(
        SECURITY_CODE="000001", REPORT_DATE="2025-06-30", NOTICE_DATE="2025-08-10", NETCASH_OPERATE=-12345.60
    )
    assert archive.verify_cash("000001", item, row, pages)["fen"] == -1234560
    if bad == "symbol":
        pages[0] = "股票代码 000002"
    if bad == "sign":
        row["NETCASH_OPERATE"] = 12345.60
    if bad == "prior":
        row["NETCASH_OPERATE"] = 34567.81
    if bad == "period":
        row["REPORT_DATE"] = "2025-03-31"
    if bad == "notice":
        row["NOTICE_DATE"] = "2025-08-11"
    if bad == "unit":
        pages[1] = pages[1].replace("元", "万元")
    if bad == "revised":
        item["title"] += "更正"
    assert archive.verify_cash("000001", item, row, pages) is None


def test_hashed_material_and_exclusive_results(tmp_path):
    path = tmp_path / "manifest.json"
    version = save(path, {"v": "a"})
    assert checked(path, version) == {"v": "a"}
    with pytest.raises(FileExistsError):
        save(path, {"v": "b"})
    path.write_text("{}")
    with pytest.raises(ValueError):
        checked(path, version)


def test_same_snapshot_gate():
    base = dict(s="000001", d="2025-08-15", input="s", n=5)
    with pytest.raises(ValueError):
        prepare.validate_packet(base, dict(base, input="changed"))
    with pytest.raises(ValueError):
        prepare.validate_file(
            base, dict(symbol=base["s"], asof=base["d"], cash=None, events=[dict(day="2025-08-16")])
        )


def sample(i, a, b, g):
    d = date(2025, 1, 1) + timedelta(days=i)
    return dict(
        d=str(d),
        end=str(d + timedelta(days=5)),
        s=str(i),
        style="v1",
        n=5,
        input="f",
        version={k: "v" for k in metrics.AI},
        gain=g,
        status="confirmed" if g is not None else "incomplete",
        regime="分化",
        views={**dict.fromkeys(metrics.VERSIONS, "unclear"), "ordinary": a, "enhanced": b},
        probabilities={"challenger": None},
    )


def test_no_cherry_picking_flat_and_unknown():
    rows = [
        sample(1, "down", "up", 2),
        sample(2, "down", "up", -1),
        sample(3, "up", "blocked", 1),
        sample(4, "unclear", "down", 0),
        sample(5, "up", "unclear", None),
    ]
    r = metrics.evaluate(rows)
    assert not r["eligible"]
    a = r["overall"]["enhanced"]
    assert (a["attempts"], a["n"], a["blocked"], a["wrong"], a["correct"], a["net"]) == (5, 4, 1, 2, 1, -1)
    p = r["paired"]["ordinary_enhanced"]
    assert (p["fixed"], p["spoiled"], p["lost_hits"]) == (1, 1, 1)
    assert len(p["non_overlap"]["deltas"]) == 1
    assert r["probability"]["challenger"]["brier_all"] == 0.25
    with pytest.raises(ValueError):
        metrics.validate(rows + rows[:1])
    rows[0]["views"]["challenger"] = "blocked"
    rows[0]["probabilities"]["challenger"] = 0.9
    with pytest.raises(ValueError):
        metrics.validate(rows)


def test_downgrade_or_one_sided_market_is_not_a_win():
    rows = [sample(i * 7, "unclear", "down", -1.0) for i in range(10)]
    assert not metrics.evaluate(rows)["eligible"]
    assert metrics.compare(rows, "ordinary", "enhanced")["non_overlap"]["sign_p"] < 0.025


def test_production_source_does_not_expose_replay():
    with pytest.raises(TypeError):
        deep_research.source({}, replay=True)


def test_capped_disclosure_pagination_and_identity():
    from stock_monitor.datasource import disclosure

    class Reply:
        def __init__(self, body):
            self.json = lambda: body

        def raise_for_status(self):
            pass

    class Client:
        def __init__(self):
            self.calls = []

        def post(self, url, data):
            if "topSearch" in url:
                return Reply([{"orgId": "selected", "code": "000001", "category": "A股"}])
            self.calls.append(data)
            i = data["pageNum"]
            rows = [
                dict(
                    adjunctUrl=f"finalpage/2025-08-1{i}/1000{i}.PDF",
                    secCode=s,
                    announcementTitle="关于减持的公告",
                )
                for s in ("000001", "000002")
            ]
            return Reply({"totalpages": 2, "announcements": rows})

    c = Client()
    rows = disclosure.official(c, "000001", window=("2025-05-01", "2025-08-31"))
    assert len(rows) == 2 and all(x["symbol"] == "000001" for x in rows)
    assert [x["pageNum"] for x in c.calls] == [1, 2]
    assert all(x["seDate"] == "2025-05-01~2025-08-31" for x in c.calls)
    d = Client()
    assert len(disclosure.official(d, "000001")) == 1
    assert len(d.calls) == 1 and "seDate" not in d.calls[0]


def test_normal_flow_isolated_from_other_users_market_dir(tmp_db):
    from stock_monitor.datasource import local

    assert local.market_dir() == tmp_db.parent


def test_missing_or_duplicate_attempt_rejected(tmp_path):
    from stock_monitor.forecast import run

    case = dict(s="000001", d="2025-08-15", style="trend", n=20, id=1)
    (tmp_path / "inputs").mkdir()
    case["input"] = save(tmp_path / "inputs/001.json", {})
    plan = save(tmp_path / "design.json", {"rows": [case, case]})
    with pytest.raises(ValueError, match="重复"):
        run.run(tmp_path, plan, "ordinary", 1)


def test_direction_cutoffs_are_not_accuracy_filters():
    assert [baselines.direction(p, 0.05) for p in (0.44, 0.45, 0.46, 0.50, 0.54, 0.55, 0.56)] == [
        "down",
        "down",
        "unclear",
        "unclear",
        "unclear",
        "up",
        "up",
    ]
    for p in (-0.1, 1.05, True, float("inf")):
        with pytest.raises(ValueError):
            baselines.direction(p)
