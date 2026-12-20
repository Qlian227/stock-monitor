"""历史资料的身份、时点、金额以及原件完整性。测试数据均为本地构造。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from decimal import Decimal

import httpx
import pytest

from stock_monitor.datasource import disclosure as feed
from stock_monitor.pit import evidence as e
from stock_monitor.pit import financial as f
from stock_monitor.pit import industry, library
from stock_monitor.pit import sources as s
from stock_monitor.pit.library import Capture, IntegrityError, Library


@pytest.fixture
def docs():
    sym, date, heading = "002472", "2024-08-21", "2024年半年度报告"
    first = feed._item(
        sym, date, heading, "", f"https://static.cninfo.com.cn/finalpage/{date}/1222444666.PDF"
    )
    first.update(listed_on=date, issuer="样本科技")
    number = "AN20240821110233444"
    second = feed._item(
        sym,
        date,
        heading,
        "2024-08-20 20:00:00",
        f"https://data.eastmoney.com/notices/detail/{sym}/{number}.html",
        number,
    )
    return first, second


@pytest.mark.parametrize(
    "field,value",
    [
        ("published", "2024-08-23 00:00:00"),
        ("published", "2024-07-18 20:01:01"),
        ("symbol", "600001"),
        ("title", "修订后的半年报"),
        ("kind", "其他公告"),
        ("article", "AN1"),
        ("day", "2024-08-20"),
        ("url", "https://example.invalid/"),
    ],
)
def test_dual_titles_and_issuer(docs, field, value):
    a, b = docs
    assert s.match_rows([a], [b], "002472", "2024-08-23")[0]["known_at"] == a["day"]
    assert not s.match_rows([a], [{**b, field: value}], "002472", "2024-08-23")
    assert not s.match_rows([a], [b, b], "002472", "2024-08-23")
    assert not s.match_rows([a, a], [b], "002472", "2024-08-23")


def test_index_timestamp_is_not_a_publication_receipt(docs):
    a, b = docs
    b["published"] = ""
    assert not s.match_rows([a], [b], "002472", "2024-09-01")
    b["indexed_at"] = "2024-08-22 00:00:00"
    for cutoff in ("2024-08-21", "2024-08-22", "2024-08-23"):
        assert not s.match_rows([a], [b], "002472", cutoff)
    doc = s.match_rows([a], [b], "002472", "2024-08-24")[0]
    assert doc["published"] == "" and doc["known_at"] == "2024-08-22"
    assert not s.match_rows([{**a, "listed_on": "2024-08-22"}], [b], "002472", "2024-08-24")
    del a["listed_on"]
    assert not s.match_rows([a], [b], "002472", "2024-08-24")


def test_source_whitelist_and_missing_original(tmp_path, docs):
    lib = Library(tmp_path, create=True)
    cap = Capture(lib)
    with pytest.raises(IntegrityError):
        cap.get("https://static.cninfo.com.cn.example.invalid/doc.pdf")
    with pytest.raises(IntegrityError):
        cap.get(s.CASH, params={"api_key": "forbidden"})
    with pytest.raises(LookupError):
        cap.get(docs[0]["url"])
    with pytest.raises(IntegrityError):
        s.get_pdf(cap, {"url": "file:///private"})
    with pytest.raises(IntegrityError):
        s.mirror_doc(cap, {"article": "AN000000000000/../../123"})


def test_library_pinned_replay_and_collision(tmp_path, monkeypatch):
    lib = Library(tmp_path, create=True)
    spec = dict(method="GET", url=s.CASH, args={"reportName": "test"})
    monkeypatch.setattr(library, "now", lambda: "2026-08-05T10:00:00.000001+08:00")
    with ThreadPoolExecutor(4) as pool:
        keys = list(pool.map(lambda _: lib.add(spec, b'{"version":1}'), range(12)))
    assert len(set(keys)) == 1
    first = Capture(lib)
    assert first.get(s.CASH, params=spec["args"]).json()["version"] == 1
    lib.add(spec, b'{"version":2}')
    with pytest.raises(IntegrityError):
        lib.latest(spec)
    assert Capture(lib, receipts=first.used).get(s.CASH, params=spec["args"]).json()["version"] == 1
    with pytest.raises(IntegrityError):
        lib.source(keys[0], dict(spec, args={"changed": "yes"}))
    with closing(lib._con("rw")) as db, db:
        db.execute("update objects set payload=? where sha=?", (b"changed", library.sha(b'{"version":1}')))
    with pytest.raises(IntegrityError):
        lib.source(keys[0])


def test_evidence_index_rebuilt_and_checked(tmp_path):
    lib = Library(tmp_path, create=True)
    snap = dict(
        symbol="002472",
        asof="2024-09-03",
        revision=e.REVISION,
        facts={"cash": dict(family="report", known_at="2024-08-03", period="2024-06-30", value={"fen": 123})},
    )
    key = lib.seal(snap)
    assert key == lib.seal(snap) and lib.read(key) == snap
    with closing(lib._con("rw")) as db, db:
        db.execute("update evidence set period='2024-12-31'")
    with pytest.raises(IntegrityError):
        lib.read(key)


def test_pagination_with_tail_and_duplicates(docs):
    class Client:
        duplicate = False
        missing = False
        calls = 0

        def post(self, url, data):
            req = httpx.Request("POST", url)
            if "topSearch" in url:
                return httpx.Response(
                    200, request=req, json=[dict(orgId="issuer", code="002472", category="A股")]
                )
            self.calls += 1
            i = data["pageNum"]
            page = (
                range(0, 30) if i == 1 else range(29 if self.duplicate else 30, 33 if self.duplicate else 34)
            )
            items = [
                dict(announcementTitle="公告", secCode="002472", adjunctUrl=f"finalpage/2024-04-16/{x}.PDF")
                for x in page
            ]
            return httpx.Response(
                200,
                request=req,
                json=dict(
                    totalpages=1,
                    totalAnnouncement=34,
                    totalRecordNum=34,
                    hasMore=not self.missing and i == 1,
                    announcements=items,
                ),
            )

    c = Client()
    dates = ("2024-01-01", "2024-04-30")
    assert len(feed.official(c, "002472", window=dates)) == 34 and c.calls == 2
    assert len(feed.official(c, "002472")) == 30 and c.calls == 3
    c.duplicate = True
    with pytest.raises(ValueError):
        feed.official(c, "002472", window=dates)
    c.duplicate = False
    c.missing = True
    with pytest.raises(ValueError):
        feed.official(c, "002472", window=dates)


def test_east_missing_time_and_unstable_pages():
    article = "AN202404161111000221"
    meta = dict(
        notice_date="2024-04-16",
        display_time=None,
        eiTime="2024-04-15 18:55:00",
        title="年度报告",
        codes=[{"stock_code": "002472"}],
    )

    class Client:
        wrong = False

        def get(self, url, params):
            index = params["page_index"]
            block = [{**meta, "art_code": article + str(i)} for i in (range(100) if index == 1 else [100])]
            data = dict(total_hits=101, page_index=1 if self.wrong else index, page_size=100, list=block)
            return httpx.Response(200, request=httpx.Request("GET", url), json={"data": data})

    c = Client()
    rows = feed.east(c, "002472", window=("2024-01-01", "2024-08-01"))
    assert len(rows) == 101 and rows[0]["published"] == "" and rows[0]["indexed_at"] == meta["eiTime"]
    c.wrong = True
    with pytest.raises(ValueError):
        feed.east(c, "002472", window=("2024-01-01", "2024-08-01"))


@pytest.mark.parametrize(
    "heading,blocked",
    [
        ("关于修订《公司章程》并办理工商变更登记的公告", False),
        ("关于使用部分闲置募集资金临时补充流动资金的公告", False),
        ("关于使用部分闲置募集资金临时补充流动资金的更正公告", True),
        ("《董事会工作制度》（2024年4月修订）", False),
        ("关于修订《公司章程》及年度财务报表的公告", True),
        ("关于年度股东会财务报表的补充说明", True),
        ("关于财务报表追溯调整的公告", True),
        ("关于补充说明的公告", True),
        ("年度报告修订版", True),
    ],
)
def test_revisions_fail_closed(heading, blocked):
    assert s.changes_report(heading) is blocked


def test_primary_no_earlier_substitution(docs):
    a, _ = docs
    assert s.primary([a], [a], "2024-09-01") == a
    next_report = {**a, "title": "2024年第三季度报告", "day": "2024-10-20", "url": "later"}
    assert s.primary([a, next_report], [a], "2024-11-02") is None
    assert s.primary([a, {**a, "title": "更正公告"}], [a], "2024-09-01") is None
    assert s.primary([a], [a], "2025-07-01") is None


def test_mirror_must_match_bytes_and_be_distinct(monkeypatch):
    monkeypatch.setattr(e, "get_pdf", lambda c, d: (b"pdf", "1"))
    monkeypatch.setattr(e, "mirror_doc", lambda c, d: (b"other", "2"))
    with pytest.raises(ValueError):
        e._both(None, {})
    monkeypatch.setattr(e, "mirror_doc", lambda c, d: (b"pdf", "1"))
    with pytest.raises(ValueError):
        e._both(None, {})


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1.23", 123),
        ("(5,000.20)", -500020),
        ("1,000.001", None),
        ("1.230", 123),
        ("-7", -700),
        (Decimal("1.2"), 120),
        ("10,01.00", None),
        ("0.001", None),
        (True, None),
        (1.23, None),
        (float("nan"), None),
        ("1e5", None),
        (Decimal("NaN"), None),
        ("99999999999999999999", None),
    ],
)
def test_precise_fen(value, expected):
    assert f.fen(value) == expected


def _financial(docs):
    a, _ = docs
    rows = {
        s.INCOME: [
            dict(
                SECURITY_CODE="002472",
                REPORT_DATE="2024-06-30",
                NOTICE_DATE=a["day"],
                PARENT_NETPROFIT=Decimal("1234.56"),
            ),
            dict(
                SECURITY_CODE="002472",
                REPORT_DATE="2023-06-30",
                NOTICE_DATE="2023-08-10",
                PARENT_NETPROFIT=Decimal("1000.00"),
            ),
        ]
    }
    line = "证券代码：002472 样本科技 2024年半年度报告 单位：元 本期金额 上年同期 归属于上市公司股东的净利润 1,234.56 1,000.00 23.46%"
    return a, rows, line


def test_financial_column_period_currency(docs):
    doc, rows, line = _financial(docs)
    entry = f.statement(doc, [line], rows)["profit"]
    assert (entry["fen"], entry["prior_fen"], entry["growth_pct"]) == (123456, 100000, "23.46")
    assert f.statement(doc, [line.replace("23.46%", "98.71%")], rows)["profit"].get("growth_pct") is None
    for a, b in [
        ("1,234.56 1,000.00", "1,000.00 1,234.56"),
        ("单位：元", "单位：万元"),
        ("证券代码：002472", "证券代码：300000"),
        ("半年度报告", "第三季度报告"),
        ("单位：元", "币种：美元 单位：元"),
        ("本期金额", "母公司利润表 本期金额"),
    ]:
        assert not f.statement(doc, [line.replace(a, b)], rows)
    for key, val in [
        ("SECURITY_CODE", "600000"),
        ("NOTICE_DATE", "2025-08-23"),
        ("NOTICE_DATE", "2024-08-20"),
        ("REPORT_DATE", "2024-09-30"),
    ]:
        altered = deepcopy(rows)
        altered[s.INCOME][0][key] = val
        assert not f.statement(doc, [line], altered)


def test_q3_requires_cumulative_not_quarter(docs):
    doc, rows, line = _financial(docs)
    doc.update(day="2024-10-26", title="2024年第三季度报告")
    for row in rows[s.INCOME]:
        row["REPORT_DATE"] = row["REPORT_DATE"][:5] + "09-30"
    rows[s.INCOME][0]["NOTICE_DATE"] = doc["day"]
    rows[s.INCOME][1]["NOTICE_DATE"] = "2023-10-23"
    page = (
        line.replace("半年度报告", "第三季度报告")
        .replace("本期金额 上年同期", "年初至报告期末")
        .replace("1,234.56 1,000.00 23.46%", "500.00 1.00% 1,234.56 23.46%")
    )
    assert f.statement(doc, [page], rows)["profit"]["fen"] == 123456
    assert not f.statement(doc, [page.replace("500.00 1.00% 1,234.56", "1,234.56 1.00% 500.00")], rows)
    assert not f.statement(doc, [page.replace("年初至报告期末", "本报告期")], rows)


def test_signed_forecast(docs):
    doc = dict(docs[0], title="2024年半年度业绩预告")
    rows = [
        dict(
            SECURITY_CODE="002472",
            REPORT_DATE="2024-06-30",
            NOTICE_DATE=doc["day"],
            PREDICT_FINANCE_CODE="004",
            PREDICT_FINANCE="归属于上市公司股东的净利润",
            PREDICT_AMT_LOWER=-5000000,
            PREDICT_AMT_UPPER=-2000000,
        )
    ]
    line = "证券代码：002472 样本科技 2024年半年度业绩预告 归属于上市公司股东的净利润 亏损：500万元至200万元"
    assert f.forecast(doc, [line], rows)["low_fen"] == -500000000
    assert not f.forecast(doc, [line.replace("亏损", "盈利")], rows)
    assert not f.forecast(doc, [line.replace("万元", "元")], rows)
    assert not f.forecast(doc, [line.replace("至", "至盈利")], rows)
    mixed = [dict(rows[0], PREDICT_AMT_UPPER=2000000)]
    assert f.forecast(doc, [line.replace("至", "至盈利")], mixed)["high_fen"] == 200000000
    assert not f.forecast(dict(doc, title="2024年半年度业绩预告修正"), [line], rows)


def test_asof_industry_day_excluded():
    assert industry.issue("2024-04-03") is None
    assert industry.issue("2024-04-04") == "2024-04-03"
    assert industry.issue("2025-04-18") == "2024-09-30"
    assert industry.issue("2025-04-19") == "2025-04-18"
    assert industry.issue("2031-01-01") is None
