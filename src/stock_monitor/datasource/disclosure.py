"""公开公告的发行人、原文和时间校验。详情只摘录原句，绝不把计划金额当收入。"""

import hashlib
import re
import subprocess
from datetime import date, datetime, timedelta

import httpx

from .local import CN

CNINFO = "https://www.cninfo.com.cn/new/"
LIST = "https://np-anotice-stock.eastmoney.com/api/security/ann"
BODY = "https://np-cnotice-stock.eastmoney.com/api/content/ann"
CATEGORIES = (
    ("问询与监管", "问询|立案|监管函|处罚|警示函|关注函|退市", True),
    ("异常波动", "异常波动|异动|风险提示", True),
    ("股东减持", "减持", True),
    ("解禁", "限售.*上市流通|解除限售|解禁", True),
    ("合同终止", "(终止|取消|解除).*(合同|协议|项目)|(合同|协议|项目).*(终止|取消|解除)", True),
    ("业绩修正", "业绩.*修正|更正.*业绩|业绩.*更正", True),
    ("财务风险", "亏损|预亏|减值|诉讼|仲裁|违约|冻结|担保", True),
    ("经营披露", "业绩预告|业绩快报|季度报告|半年度报告|年度报告|经营数据", False),
    ("合作意向", "意向|框架协议|战略合作", False),
    ("中标与采购", "中标|预中标|招标|采购订单", False),
    ("履约进展", "交付|履约|合同.*进展|协议.*进展", False),
    ("合同与订单", "合同|签署|签订|订单", False),
    ("回购与增持", "回购|增持", False),
)


def classify(title):
    return next(
        ((label, risk) for label, pattern, risk in CATEGORIES if re.search(pattern, title)), ("其他公告", False)
    )


def _normalize(title):
    return re.sub(r"\s|<[^>]*>|[《》“”]", "", re.split("[:：]", title, maxsplit=1)[-1])


def _item(symbol, day, title, published, url, article=""):
    day = date.fromisoformat(day).isoformat()
    title = re.sub("<[^>]*>", "", title).strip()[:200]
    kind, risk = classify(title)
    key = hashlib.sha256(f"{symbol}:{day}:{_normalize(title)}".encode()).hexdigest()
    return dict(
        symbol=symbol,
        day=day,
        title=title,
        published=published,
        kind=kind,
        risk=risk,
        url=url,
        article=article,
        key=key,
    )


def east(client, symbol, *, window=None):
    params = dict(sr=-1, page_size=40, page_index=1, ann_type="A", stock_list=symbol)
    if window:
        params.update(begin_time=window[0], end_time=window[1], page_size=100)
    items = []
    count = None
    for page in range(1, 11):
        response = client.get(LIST, params=dict(params, page_index=page))
        response.raise_for_status()
        payload = response.json()["data"]
        block = payload["list"]
        items.extend(block)
        if not window:
            break
        total = int(payload["total_hits"])
        if (total < 0 or total > 1000 or count is not None and count != total
                or payload["page_index"] != page or payload["page_size"] != params["page_size"]
                or len(block) != min(params["page_size"], total - len(items) + len(block))):
            raise ValueError("东财历史公告缺页或页数不稳定")
        count = total
        if len(items) == count:
            break
    if window and len({r["art_code"] for r in items}) != len(items):
        raise ValueError("东财历史公告有重复")
    rows = []
    for r in items:
        article = r["art_code"]
        if not re.fullmatch("AN[0-9]{12,24}", article) or not any(
            c.get("stock_code") == symbol for c in r["codes"]
        ):
            continue
        # 旧公告可能没有展示时刻。采集时刻不等于公开时刻，不冒充精确时间。
        if window and not r.get("display_time"):
            published = ""
        else:
            published = str(datetime.strptime(r["display_time"][:19], "%Y-%m-%d %H:%M:%S"))
        url = f"https://data.eastmoney.com/notices/detail/{symbol}/{article}.html"
        item = _item(symbol, r["notice_date"][:10], r["title"], published, url, article)
        if window and not published and r.get("eiTime"):
            item["indexed_at"] = str(datetime.strptime(r["eiTime"][:19], "%Y-%m-%d %H:%M:%S"))
        rows.append(item)
    return rows


def official(client, symbol, *, window=None):
    search = client.post(CNINFO + "information/topSearch/query", data={"keyWord": symbol, "maxNum": 6})
    search.raise_for_status()
    org = next(r["orgId"] for r in search.json() if r["code"] == symbol and r["category"] == "A股")
    query = dict(column="szse", pageNum=1, pageSize=40, tabName="fulltext",
                 stock=f"{symbol},{org}", isHLtitle="false")
    if window:
        query.update(seDate="~".join(window), pageSize=30)
    items = []
    pages = 1
    count = None
    # 仅历史研究翻页，实时采集保持单次请求。缺页不宣称披露齐全。
    for page in range(1, 11):
        response = client.post(CNINFO + "hisAnnouncement/query", data=dict(query, pageNum=page))
        response.raise_for_status()
        payload = response.json()
        if window:
            total = int(payload["totalpages"])
            # 巨潮实际返回的 totalpages 可能只计整页。以记录总数核算尾页，再核对 hasMore。
            if "totalAnnouncement" in payload:
                n = int(payload["totalAnnouncement"])
                size = query["pageSize"]
                if (n < 0 or count is not None and n != count
                        or int(payload.get("totalRecordNum", n)) != n
                        or total not in {n // size, (n + size - 1) // size}
                        or len(payload["announcements"] or []) != min(size, n - len(items))
                        or payload["hasMore"] is not (page * size < n)):
                    raise ValueError("巨潮历史公告记录不完整")
                count = n
                total = (n + size - 1) // size
            elif count is not None:
                raise ValueError("巨潮历史公告总数丢失")
            if total > 10 or total < 0 or (page > 1 and total != pages):
                raise ValueError("公告页数不稳定")
            pages = total
            if pages and not payload["announcements"]:
                raise ValueError("公告页缺失")
        items.extend(payload["announcements"] or [])
        if page >= pages:
            break
    if window and count is not None and (
            count != len(items) or len({r["adjunctUrl"] for r in items}) != count):
        raise ValueError("巨潮历史公告缺失或重复")
    rows = []
    for r in items:
        path = r["adjunctUrl"]
        if r["secCode"] != symbol or not re.fullmatch(r"finalpage/\d{4}-\d\d-\d\d/\d+\.[Pp][Dd][Ff]", path):
            continue
        day = path.split("/")[1]
        row = _item(symbol, day, r["announcementTitle"], "", "https://static.cninfo.com.cn/" + path)
        if window:
            row["issuer"] = r.get("secName", "")
            stamp = r.get("announcementTime")
            if stamp is not None:
                row["listed_on"] = datetime.fromtimestamp(int(stamp) / 1000, CN).date().isoformat()
        rows.append(row)
    return rows


def excerpts(text):
    """结构化摘录包含匹配依据；只取明确标识的金额或股份，不把总资产、总股本误当分子。"""
    body = re.sub(r"\s+", "", text[:65000])[:45000]
    details = {}
    for key, pattern, units in (
        ("amount", r"(?:合同(?:总)?价款?|合同金额|中标(?:总)?金额|订单金额|成交金额)", "亿元|万元|元"),
        ("shares", r"(?:减持(?:股份|股数|数量)?|解除限售(?:股份)?数量|上市流通(?:股份)?数量)", "亿股|万股|股"),
    ):
        m = re.search(
            pattern + r"(?:人民币|约为|预计|约|为|不超过|合计|共|[:：]){0,6}([0-9,]+(?:\.\d+)?)(" + units + ")",
            body,
        )
        if m and re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", m[1]):
            value = float(m[1].replace(",", "")) * {"亿": 1e8, "万": 1e4}.get(m[2][0], 1)
            if 0 < value < 1e16:
                details[key] = value
                details[key + "_quote"] = body[max(0, m.start() - 12) : m.end() + 15]
    for key, pattern in (
        (
            "period",
            r"减持期间|减持时间|合同期限|履行期限|交付期|履约期限|生效日期|上市流通日|上市流通时间|解禁日期|自本公告披露之日起",
        ),
        ("warning", r"存在[^。；]{0,12}风险|尚未签署|不确定性|尚需|未能履行|预计亏损|净利润为负"),
    ):
        m = re.search("(?:" + pattern + r")[^。；]{0,75}", body)
        if m:
            details[key] = body[max(0, m.start() - 12) : m.end()]
            if key == "period":
                dates = []
                for y, mo, d in re.findall(r"(20[0-9]{2})[年./-]([0-9]{1,2})[月./-]([0-9]{1,2})(?:日|\b)", m[0]):
                    try:
                        dates.append(date(int(y), int(mo), int(d)).isoformat())
                    except ValueError:
                        continue
                if dates:
                    details["dates"] = list(dict.fromkeys(dates))
    return details


def detail(client, row):
    response = client.get(BODY, params=dict(art_code=row["article"], page_index=1, client_source="web"))
    response.raise_for_status()
    data = response.json()["data"]
    if data["art_code"] != row["article"] or not any(c["stock"] == row["symbol"] for c in data["security"]):
        raise ValueError("公告证券不一致")
    if data.get("notice_content"):
        row["details"] = excerpts(data["notice_content"])
        row["body_checked"] = True
        row["body_source"] = "东财正文首页"
    pdf = data.get("attach_url") or ""
    if re.fullmatch(r"https://pdf\.dfcfw\.com/pdf/H2_" + row["article"] + r"_\d+\.pdf(?:\?[0-9.]+pdf)?", pdf):
        row["mirror"] = pdf


def fetch(symbol, known=()):
    if not re.fullmatch("(?:00|30|60|68)[0-9]{4}", symbol):
        raise ValueError("仅支持沪深股票")
    rows, sources = {}, []
    with httpx.Client(timeout=5) as client:
        for loader, name in ((east, "东财"), (official, "巨潮")):
            try:
                result = loader(client, symbol)
                if result:
                    sources.append(name)
                for item in result:
                    rows.setdefault(item["key"], item)["url"] = item["url"]
            except (httpx.HTTPError, KeyError, ValueError, TypeError, StopIteration):
                continue
        if not rows:
            raise ValueError("公告列表不可用")
        today = datetime.now(CN).date()
        recent = [
            r
            for r in rows.values()
            if today - timedelta(days=90) <= date.fromisoformat(r["day"]) <= today
            and r["published"] <= datetime.now(CN).strftime("%Y-%m-%d %H:%M:%S")
        ]
        recent.sort(key=lambda r: (r["day"], r["published"]), reverse=True)
        candidates = [r for r in recent if r["kind"] != "其他公告" and r["key"] not in known]
        for item in candidates[:3]:
            try:
                pdf_detail(client, item)
            except (httpx.HTTPError, ValueError, OSError, TimeoutError, subprocess.TimeoutExpired):
                pass
            try:
                if not item.get("body_checked") and item["article"]:
                    detail(client, item)
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                pass
    return recent, "、".join(sources)


def pdf_detail(client, row):
    """仅从巨潮固定路径下载，解析进程不继承账户环境或个人工作目录。"""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    url = row["url"]
    if not re.fullmatch(r"https://static\.cninfo\.com\.cn/finalpage/\d{4}-\d\d-\d\d/\d+\.[Pp][Dd][Ff]", url):
        return
    module = importlib.util.find_spec("pypdf")
    if not module:
        return
    payload = bytearray()
    with client.stream("GET", url, follow_redirects=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes(65536):
            payload.extend(chunk)
            if len(payload) > 3_000_000:
                return
    if not payload.startswith(b"%PDF-"):
        return
    worker = """
import sys,io,resource,json
resource.setrlimit(resource.RLIMIT_CPU, (4,5))
if sys.platform.startswith("linux"):
    resource.setrlimit(resource.RLIMIT_AS,(384*1024*1024,384*1024*1024))
sys.path.insert(0,sys.argv[1])
from pypdf import PdfReader
reader=PdfReader(io.BytesIO(sys.stdin.buffer.read()),strict=True)
print(json.dumps("".join(p.extract_text()[:20000] for p in reader.pages[:2])))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", worker, str(Path(module.origin).parents[1])],
        input=bytes(payload),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={},
        cwd="/",
        timeout=6,
        check=False,
    )
    if result.returncode == 0:
        text = json.loads(result.stdout)
        if re.search(r"(?<!\d)" + row["symbol"] + r"(?!\d)", text[:1100]):
            row.update(body_checked=True, details=excerpts(text), body_source="巨潮 PDF 前两页")
