"""回放用的披露证据。仅摘取当时已经发布、同日同标题或原文金额交叉相符的记录。"""

import hashlib
import io
import re
from datetime import date, datetime, timedelta
from decimal import Decimal

import httpx
from pypdf import PdfReader

from ..datasource import disclosure as feed

CASH = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORTS = {
    "第一季度": "03-31",
    "一季度": "03-31",
    "半年度": "06-30",
    "三季度": "09-30",
    "第三季度": "09-30",
    "年度": "12-31",
}


def visible(item, symbol, asof):
    day = date.fromisoformat(item["day"])
    if item["symbol"] != symbol or not 0 < (date.fromisoformat(asof) - day).days <= 160:
        return False
    if item["published"]:
        # 双日期取晚，日级资料不猜测当天收盘前是否已可见。
        stamp = datetime.strptime(item["published"], "%Y-%m-%d %H:%M:%S").date()
        if stamp >= date.fromisoformat(asof) or abs((stamp - day).days) > 10:
            return False
    return True


def document(row):
    match = re.fullmatch(
        r"(\d{4})年(第一季度|一季度|半年度|三季度|第三季度|年度)报告(?:全文)?",
        re.sub(r"\s", "", row["title"]),
    )
    if match and (period := match[1] + "-" + REPORTS[match[2]]) < row["day"]:
        return period


def verify_cash(symbol, item, statement, pages):
    period = document(item)
    if (
        not period
        or symbol != item["symbol"]
        or statement["SECURITY_CODE"] != symbol
        or statement["REPORT_DATE"][:10] != period
        or item["day"] != statement["NOTICE_DATE"][:10]
    ):
        return None
    value = Decimal(str(statement["NETCASH_OPERATE"]))
    if not value.is_finite() or abs(value) >= 10**15 or value != value.quantize(Decimal(".01")):
        return None
    clean = [re.sub(r"\s", "", p).replace("−", "-") for p in pages]
    if not re.search(r"(?<!\d)" + symbol + r"(?!\d)", "".join(clean)):
        return None
    # 首项须精确匹配金额和单位，不允许在上年同期或百分比列搜到相同数字就通过。
    for number, text in enumerate(clean, 1):
        if "单位：元" not in text and "经营活动产生的现金流量净额（元）" not in text:
            continue
        for match in re.finditer(
            r"经营活动产生的现金流量净额(?:（元）)?(?:不适用|—+|--)?"
            r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?!%)",
            text,
        ):
            if Decimal(match[1].replace(",", "")) == value:
                return dict(
                    symbol=symbol,
                    period=period,
                    published=item["day"],
                    fen=int(value * 100),
                    source=item["url"],
                    page=number,
                    dataset="RPT_DMSK_FN_CASHFLOW",
                )
    return None


def _cash(client, symbol, official, asof):
    reports = sorted((r for r in official if document(r)), key=document, reverse=True)
    if not reports:
        return None
    report = reports[0]
    if (date.fromisoformat(asof) - date.fromisoformat(document(report))).days > 185 or any(
        re.search("更正|修订|追溯|补充公告", r["title"]) and r["day"] >= report["day"] for r in official
    ):
        return None
    response = client.get(
        CASH,
        params=dict(
            reportName="RPT_DMSK_FN_CASHFLOW",
            columns="SECURITY_CODE,REPORT_DATE,NOTICE_DATE,NETCASH_OPERATE",
            filter=f"""(SECURITY_CODE="{symbol}")(REPORT_DATE='{document(report)}')""",
            pageSize=3,
        ),
    )
    response.raise_for_status()
    rows = response.json()["result"]["data"]
    if len(rows) != 1 or rows[0].get("NETCASH_OPERATE") is None:
        return None
    with client.stream("GET", report["url"]) as response:
        response.raise_for_status()
        body = io.BytesIO()
        for chunk in response.iter_bytes():
            body.write(chunk)
            if body.tell() > 20_000_000:
                return None
    if body.getvalue()[:5] != b"%PDF-":
        return None
    pdf = PdfReader(body)
    pages = [p.extract_text() for p in pdf.pages[:10]]
    result = verify_cash(symbol, report, rows[0], pages)
    if result:
        result["sha256"] = hashlib.sha256(body.getvalue()).hexdigest()
    return result


def archive(symbol, asof):
    if not re.fullmatch(r"(?:00|30|60|68)\d{4}", symbol):
        raise ValueError("非沪深交易代码")
    data = dict(symbol=symbol, asof=asof, events=[], cash=None, errors={})
    with httpx.Client(timeout=9) as client:

        def read(fn):
            try:
                day = date.fromisoformat(asof)
                days = 160 if fn == feed.official else 30
                window = ((day - timedelta(days=days)).isoformat(), (day - timedelta(days=1)).isoformat())
                return [row for row in fn(client, symbol, window=window) if visible(row, symbol, asof)]
            except Exception as exc:
                data["errors"][fn.__name__] = type(exc).__name__
                return []

        official = read(feed.official)
        mirrors = {r["key"]: r for r in read(feed.east) if r["published"]}
        days = date.fromisoformat(asof)
        for item in sorted(official, key=lambda x: x["day"], reverse=True):
            ref = mirrors.pop(item["key"], None)
            if (
                ref
                and ref["kind"] == item["kind"]
                and item["kind"] != "其他公告"
                and (days - date.fromisoformat(item["day"])).days <= 30
            ):
                data["events"].append(
                    dict(
                        day=item["day"],
                        title=item["title"],
                        kind=item["kind"],
                        source=item["url"],
                        mirror=ref["url"],
                        published=ref["published"],
                    )
                )
        try:
            data["cash"] = _cash(client, symbol, official, asof)
        except Exception as exc:
            data["errors"]["cash"] = type(exc).__name__
    return data
