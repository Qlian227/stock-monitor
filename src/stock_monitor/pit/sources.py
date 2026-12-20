"""采集原始公告、同期报表和证券融资明细。缺页和声明不一致不能推断为未发生。"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import httpx

from ..datasource import disclosure as feed
from ..forecast.archive import CASH, document, visible
from ..forecast.run import checked
from .library import PDF, SH, SZ, Capture, IntegrityError, Library

INCOME = "RPT_DMSK_FN_INCOME"
FLOW = "RPT_DMSK_FN_CASHFLOW"
GUIDE = "RPT_PUBLIC_OP_NEWPREDICT"
CREDIT = "RPTA_WEB_RZRQ_GGMX"
COLUMNS = {
    INCOME: "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,DEDUCT_PARENT_NETPROFIT",
    FLOW: "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,NETCASH_OPERATE",
    GUIDE: "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,PREDICT_FINANCE_CODE,PREDICT_FINANCE,PREDICT_AMT_LOWER,PREDICT_AMT_UPPER",
    CREDIT: "DATE,SCODE,RZYE,RZMRE,RZCHE,RZJME",
}
EVENTS = (
    "业绩修正",
    "合同终止",
    "问询与监管",
    "财务风险",
    "异常波动",
    "合同与订单",
    "履约进展",
    "中标与采购",
    "合作意向",
    "股东减持",
    "解禁",
    "回购与增持",
    "经营披露",
)


def symbol_ok(s):
    return bool(isinstance(s, str) and re.fullmatch(r"(?:00|30|60|68)[0-9]{4}", s))


def day(x):
    return date.fromisoformat(x)


def report(row):
    if period := document(row):
        return period
    # 不能只删冒号前缀。如母公司同时披露子公司报告，仅允许当期目录的精确简称。
    issuer = re.sub(r"\s", "", row.get("issuer", ""))
    title = re.sub(r"\s", "", row["title"])
    if issuer and title.startswith(issuer):
        suffix = title[len(issuer) :].lstrip("：:")
        if period := document(dict(row, title=suffix.removeprefix("股份有限公司"))):
            return period
    # 带法定全称的条目只产生待查候选。原文仍须在两份 PDF 中逐字节相同，
    # 正文证券代码、期间、发行人、金额和公告日须同时匹配。
    suffix = re.fullmatch(r"([\u4e00-\u9fffA-Za-z()（）]{2,45}股份有限公司)(20[0-9]{2}年.+)", title)
    if issuer and suffix and not re.search("子公司|关于|参股|控股股东|转发", suffix[1]):
        return document(dict(row, title=suffix[2]))


def _same_title(a, b):
    issuer = re.sub(r"\s", "", a.get("issuer", ""))

    def norm(text):
        t = re.sub(r"\s|[《》“”]", "", text)
        if issuer and t.startswith((issuer + ":", issuer + "：")):
            t = t[len(issuer) + 1 :]
        return t

    return norm(a["title"]) == norm(b["title"])


def checked_item(item, s, d):
    return (
        visible(item, s, d)
        and item["day"] < d
        and (m := re.fullmatch(PDF, item["url"])) is not None
        and m[1] == item["day"] == item.get("listed_on", item["day"])
        and item["kind"] == feed.classify(item["title"])[0]
    )


def _safe(fn, errors, label, default=None):
    try:
        return fn()
    except IntegrityError:
        raise
    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        LookupError,
        StopIteration,
        AttributeError,
        OverflowError,
    ):
        errors.append(label)
        return default


def match_rows(official, mirror, s, d):
    used = Counter(r["key"] for r in official)
    counts = Counter(r["key"] for r in mirror)
    by_key = {r["key"]: r for r in mirror}
    pairs = []
    for row in official:
        item = by_key.get(row["key"])
        if not item or counts[row["key"]] != 1 or used[row["key"]] != 1:
            continue
        if not item["published"]:
            # 仅限日期级回放。须有巨潮公告时间、原件路径日期和东财公告日相同。
            # 附加索引时刻约束，保留一个完整自然日，后续还必须核对两份 PDF。
            indexed = item.get("indexed_at", "")[:10]
            if (
                row.get("listed_on") != row["day"]
                or not indexed
                or abs((day(indexed) - day(row["day"])).days) > 10
                or (day(d) - max(day(indexed), day(row["day"]))).days < 2
            ):
                continue
        if (
            not checked_item(row, s, d)
            or item["symbol"] != s
            or not visible(item, s, d)
            or item["kind"] != row["kind"]
            or item["day"] != row["day"]
            or not _same_title(row, item)
            or not re.fullmatch("AN[0-9]{12,24}", item["article"])
            or item["url"] != f"https://data.eastmoney.com/notices/detail/{s}/{item['article']}.html"
        ):
            continue
        pairs.append(
            dict(
                row,
                mirror=item["url"],
                article=item["article"],
                published=item["published"],
                indexed_at=item.get("indexed_at", ""),
                known_at=max(item["published"][:10], row["day"], item.get("indexed_at", "")[:10]),
            )
        )
    return sorted(pairs, key=lambda x: (x["known_at"], x["url"]), reverse=True)


def listings(cap, s, d, errors):
    if not symbol_ok(s) or day(d).isoformat() != d:
        raise ValueError("代码或截止日错误")
    window = ((day(d) - timedelta(days=160)).isoformat(), (day(d) - timedelta(days=1)).isoformat())
    official = _safe(lambda: feed.official(cap, s, window=window), errors, "巨潮目录", [])
    mirrors = _safe(lambda: feed.east(cap, s, window=window), errors, "东财目录", [])
    legal = [r for r in official if checked_item(r, s, d)]
    return legal, match_rows(legal, mirrors, s, d)


def endpoint(cap, table, s, d, period=None, first=None):
    if not symbol_ok(s) or day(d).isoformat() != d:
        raise ValueError("代码或截止日错误")
    if table == CREDIT:
        if not first or not day(first) < day(d):
            raise ValueError("证券融资窗口不合规")
        query = f"""(SCODE="{s}")(DATE>='{first}')(DATE<'{d}')"""
    else:
        query = f"""(SECURITY_CODE="{s}")(NOTICE_DATE<'{d}')"""
        if period:
            if not day(period) < day(d):
                raise ValueError("报告期错误")
            prior = str(int(period[:4]) - 1) + period[4:]
            query += f"""(REPORT_DATE in ('{period}','{prior}'))"""
        if table == GUIDE:
            query += f"""(PREDICT_FINANCE_CODE="004")(NOTICE_DATE>='{(day(d) - timedelta(days=160)).isoformat()}')"""
    resp = cap.get(CASH, params=dict(reportName=table, columns=COLUMNS[table], filter=query, pageSize=16))
    result = resp.json(parse_float=Decimal)
    if result.get("result") is None and result.get("code") == 9201:
        return [], cap.last
    data = result["result"]
    rows = data["data"]
    if (
        result.get("success") is not True
        or int(data["pages"]) > 1
        or len(rows) != int(data["count"])
        or not all(set(r) == set(COLUMNS[table].split(",")) for r in rows)
    ):
        raise ValueError("数据集不完整")
    return rows, cap.last


def changes_report(title):
    if not re.search("更正|修订|补充|调整后|差错|重述|追溯|修正", title):
        return False
    # 明确只涉及治理制度的修订不属于财报更正，任何范围不清、复合标题仍阻断。
    # “补充流动资金”是资金用途。仅消除词义歧义，含其他修订或更正字样时继续拦截。
    body = re.sub(r"\s", "", title).replace("补充流动资金", "")
    if not re.search("更正|修订|补充|调整后|差错|重述|追溯|修正", body):
        return False
    if re.search(
        "财务|会计|差错|定期报告|业绩|更正|净利润|收入|季度报告|年度报告|修正|重述|追溯|调整后", body
    ):
        return True
    name = r"(?:[\u4e00-\u9fffA-Za-z()（）]{1,40}[:：]?)?"
    if (
        re.fullmatch(
            name
            + r"关于(?:变更(?:公司)?注册资本[、，并和及]*|减少注册资本[、，并和及]*)?修订《公司章程》(?:并办理工商变更登记|及修订、制定公司部分治理制度|及制修订部分管理制度)?的公告",
            body,
        )
        and body.count("关于") == 1
        and "补充" not in body
    ):
        return False
    if (
        re.fullmatch(
            name
            + r"(?:公司章程|管理办法|议事规则|管理制度|工作细则|工作制度|行为规范|章程)[（(]20[0-9]{2}年(?:[0-9]{1,2}月)?修订[）)]",
            body,
        )
        and body.count("修订") == 1
        and "补充" not in body
    ):
        return False
    if (
        re.fullmatch(
            name
            + r"关于(?:召开)?20[0-9]{2}年(?:年度|第[一二三四五六七八九十0-9]+次临时)股东(?:大)?会(?:通知的补充公告|增加临时提案暨补充通知的公告)",
            body,
        )
        and body.count("补充") == 1
        and "修订" not in body
    ):
        return False
    governance = r"(?:《[^》]{1,55}(?:管理制度|工作细则|议事规则|内部控制制度|公司章程|工作制度)》|关于(?:制定及)?修订公司制度的公告)(?:[（(][0-9年月]+修订[）)])?"
    if re.fullmatch(governance, re.sub(r"\s", "", title)) and not re.search(
        "财务|会计|差错|定期报告|业绩|更正", title
    ):
        return False
    if re.fullmatch(r"(?:《)?(?:董事会秘书工作细则|总经理工作细则)(?:》)?（[0-9年月]+修订）", title):
        return False
    return True


ARCHIVED = {INCOME: "RPT_F10_FINANCE_GINCOME", FLOW: "RPT_F10_FINANCE_GCASHFLOW"}


def original_amounts(cap, table, s, d, doc):
    """原报告期表的公告日与后续维护时间分列，只作金额核对。不能据它推入原报告中不存在的内容。"""
    period = report(doc)
    if not symbol_ok(s) or s != doc["symbol"] or not day(period) < day(doc["day"]) < day(d):
        raise ValueError("报表日期或发行人错位")
    ticker = s + (".SH" if s[0] == "6" else ".SZ")
    flt = f"""(SECUCODE="{ticker}")(REPORT_DATE='{period}')(NOTICE_DATE='{doc["day"]}')"""
    fields = COLUMNS[table] + ",SECUCODE,UPDATE_DATE,CURRENCY"
    response = cap.get(
        CASH,
        params=dict(
            reportName=ARCHIVED[table], columns=fields, filter=flt, pageSize=2, source="HSF10", client="PC"
        ),
    )
    body = response.json(parse_float=Decimal)
    data = body["result"]
    if not body["success"] or not data or data["count"] != 1 or len(data["data"]) != 1:
        raise ValueError("历史核对行不唯一")
    r = data["data"][0]
    if (
        set(r) != set(fields.split(","))
        or r["CURRENCY"] != "CNY"
        or r["SECUCODE"] != ticker
        or r["REPORT_DATE"][:10] != period
        or r["SECURITY_CODE"] != s
        or r["NOTICE_DATE"][:10] != doc["day"]
    ):
        raise ValueError("历史核对行不匹配")
    # 不向特征层输出后续更新时间、后续重算的同比率或其他财务字段。
    return {k: r[k] for k in COLUMNS[table].split(",")}, cap.last


def matched_rows(cap, table, s, d, doc):
    period = report(doc)
    rows, ref = endpoint(cap, table, s, d, period)
    if any(r["REPORT_DATE"][:10] == period for r in rows):
        return rows, [ref], table
    # 某些历史页的 NOTICE_DATE 被覆盖为次年重述日期，不能通过放宽过滤条件读回这些记录。
    source, other = original_amounts(cap, table, s, d, doc)
    return [source, *rows], [ref, other], ARCHIVED[table]


def primary(official, pairs, d):
    reports = [r for r in official if report(r)]
    if not reports:
        return None
    last = max(map(report, reports))
    rows = [r for r in reports if report(r) == last]
    if (
        len(rows) != 1
        or (day(d) - day(last)).days > 185
        or any(changes_report(r["title"]) and r["day"] >= rows[0]["day"] for r in official)
    ):
        return None
    return next((r for r in pairs if r["url"] == rows[0]["url"]), None)


def event_docs(pairs, d):
    events = [
        r
        for r in pairs
        if r["kind"] in EVENTS
        and (day(d) - day(r["day"])).days <= 30
        and not report(r)
        and not re.search("年度报告摘要|季度报告摘要|意见|核查|专项说明|法律意见", r["title"])
    ]
    return sorted(events, key=lambda r: (-day(r["known_at"]).toordinal(), EVENTS.index(r["kind"]), r["url"]))[
        :3
    ]


def get_pdf(cap, r):
    if not re.fullmatch(PDF, r["url"]):
        raise IntegrityError("非法文件来源")
    response = cap.get(r["url"])
    return response.content, cap.last


def mirror_doc(cap, r):
    article = r["article"]
    if not re.fullmatch("AN[0-9]{12,24}", article):
        raise IntegrityError("镜像编号不合法")
    response = cap.get(f"https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf")
    return response.content, cap.last


def margin_source(cap, s, d):
    if s[0] == "6":
        params = {
            "isPagination": "true",
            "tabType": "mxtype",
            "detailsDate": d.replace("-", ""),
            "stockCode": "",
            "beginDate": "",
            "endDate": "",
            "pageHelp.pageSize": "5000",
            "pageHelp.pageNo": "1",
        }
        return cap.get(SH, params=params, headers={"Referer": "https://www.sse.com.cn/"})
    return cap.get(
        SZ,
        params={
            "SHOWTYPE": "xlsx",
            "CATALOGID": "1837_xxpl",
            "txtDate": d,
            "tab2PAGENO": "1",
            "TABKEY": "tab2",
        },
        headers={"Referer": "https://www.szse.cn/disclosure/margin/margin/index.html"},
    )


def collect(cap, case, days, *, include_margin=True):
    s, d = case["s"], case["d"]
    errors = []
    official, pairs = listings(cap, s, d, errors)
    current = primary(official, pairs, d)
    if current:
        _safe(lambda: get_pdf(cap, current), errors, "财报原文")
        _safe(lambda: mirror_doc(cap, current), errors, "财报镜像")
        for code in (INCOME, FLOW):
            _safe(lambda code=code: matched_rows(cap, code, s, d, current), errors, code)
    guides = [r for r in pairs if "业绩预告" in r["title"]]
    if guides:
        _safe(lambda: endpoint(cap, GUIDE, s, d), errors, "业绩预告")
        for r in guides[:2]:
            _safe(lambda r=r: get_pdf(cap, r), errors, "预告原文")
            if not r["published"]:
                _safe(lambda r=r: mirror_doc(cap, r), errors, "预告镜像")
    for r in event_docs(pairs, d):
        _safe(lambda r=r: get_pdf(cap, r), errors, "事件原文")
        _safe(lambda r=r: mirror_doc(cap, r), errors, "事件镜像")
    if include_margin:
        t = days.index(d)
        if t < 6:
            raise ValueError("融资窗口不足")
        data = _safe(lambda: endpoint(cap, CREDIT, s, d, first=days[t - 6]), errors, "融资记录")
        if data and data[0]:
            for j in (t - 1, t - 6):
                _safe(lambda j=j: margin_source(cap, s, days[j]), errors, "交易所明细")
    return len(official), len(pairs), report(current) if current else "-", len(cap.used), errors


def acquire(root, plan, workers, *, refresh=False):
    lib = Library(root, create=True)
    with httpx.Client(timeout=httpx.Timeout(16, connect=9), trust_env=False) as client:

        def do(case):
            cap = Capture(lib, client, refresh=refresh)
            result = collect(cap, case, plan["days"])
            print(case["id"], case["s"], *result, flush=True)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(do, plan["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("plan")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    a = parser.parse_args()
    acquire(a.library, checked(a.folder / "design.json", a.plan), a.workers, refresh=a.refresh)
