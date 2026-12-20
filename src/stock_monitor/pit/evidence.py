"""交叉验证额外事实。金额只保留整数分，原文只保留可定位的发行人原句。"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np

from . import financial, industry, sources
from .financial import compact, fen, forecast, identity, statement
from .library import PDF, IntegrityError
from .reader import decode
from .sources import (
    CREDIT,
    FLOW,
    GUIDE,
    INCOME,
    _safe,
    changes_report,
    day,
    endpoint,
    event_docs,
    get_pdf,
    listings,
    margin_source,
    matched_rows,
    mirror_doc,
    primary,
    report,
)

REVISION = "archive-1"
UNTRUSTED = re.compile(
    r"(?:https?:|www\.|[\x00-\x1f<>{}\[\]]|系统提示|指令|忽略|请点击|工具调用|密钥|api.?key|角色扮演|system\s*:|assistant\s*:)",
    re.I,
)


def entry(group, at, proof, values, *, doc=None, period=None, deep=False):
    item = dict(
        family=group, known_at=at, proof=list(proof), value=values, role="reserve" if deep else "common"
    )
    if doc:
        item["file"] = dict(
            day=doc["day"],
            published=doc["published"],
            source=doc["url"],
            mirror=doc["mirror"],
            title=doc["title"],
        )
        if not doc["published"]:
            item["file"]["indexed_at"] = doc["indexed_at"]
    if period:
        item["period"] = period
    return item


def _issuer(pages, s):
    ids = re.findall(r"(?:公司|证券|股票|A股)(?:代码|代号):?(\d{6})(?!\d)", compact("".join(pages))[:1300])
    return set(ids) == {s}


def extract(pages, *, financial):
    """只取完整语句。进展、计划、尚需、归因等限定语均随原文保留。"""
    topics = (
        r"营业收入|营收|净利润|现金流|毛利|经营活动|回款|业绩|费用|成本|应收"
        if financial
        else r"回购|增持|减持|合同|协议|签署|中标|订单|履行|解禁|限售|诉讼|担保|审核|减值|亏损|立案|监管|供货"
    )
    signal = (
        r"主要系|主要因|受.+?影响|主要由于|主要原因|主要是|导致|所致"
        if financial
        else r"签订|尚未|尚需|不确定|风险|不代表|并非|拟|计划|终止|实际|累计|完成|占公司|金额|数量|履行"
    )
    picks = []
    for no, text in enumerate(pages, 1):
        # 不从表格中截数，也不把跨页残句作为独立事实。
        for match in re.finditer(r"(?<=。)([^。！？]{18,420}。)", text):
            sentence = compact(match[1])
            if not 24 <= len(sentence) <= 205 or UNTRUSTED.search(sentence):
                continue
            if (
                not re.search(topics, sentence)
                or not re.search(signal, sentence)
                or re.search(
                    "董事会及|不存在虚假|备查文件|特此公告|目录|特此说明|发行人声明|不构成投资建议|请投资者|敬请|风险提示如下",
                    sentence,
                )
                or not re.search("[,，]", sentence)
                or re.search(r"\d[\d,]*\.\d{2}%?\d[\d,]*\.\d{2}", sentence)
            ):
                continue
            if sentence.count(":") > 1 or re.search(r"(股票代码|公告编号|单位:|报告全文|单位为)", sentence):
                continue
            # 归因与限制优先于宣传性描述。原句保留页码，不替代实际兑现证明。
            score = 2 * bool(re.search("尚未|尚需|不确定|并非|不代表|主要系|所致", sentence)) + bool(
                re.search("万元|亿元|万股|元", sentence)
            )
            picks.append((score, -no, -match.start(), sentence))
    if picks:
        _, neg, _, sentence = max(picks)
        return dict(page=-neg, quote=sentence)


def _both(cap, doc):
    blob, first = get_pdf(cap, doc)
    mirror, second = mirror_doc(cap, doc)
    if blob != mirror or first == second:
        raise ValueError("公告原件和镜像不一致")
    return blob, [first, second]


def _report(cap, s, d, doc, errors, facts):
    period = report(doc)

    def pages_and_proof():
        blob, proof = _both(cap, doc)
        pages = decode(blob, pages=12)
        if not identity(pages, s, period):
            raise ValueError("发行人或期间不匹配")
        header = compact(doc["title"]).split(period[:4] + "年")[0]
        if header.endswith("股份有限公司") and header not in compact("".join(pages[:3])):
            raise ValueError("发行人全称与封面不符")
        return pages, proof

    result = _safe(pages_and_proof, errors, "财报正文未核实")
    if not result:
        return
    pages, proof = result
    rows, receipts, datasets = {}, {}, {}
    for table in (INCOME, FLOW):
        data = _safe(lambda table=table: matched_rows(cap, table, s, d, doc), errors, table)
        if data:
            rows[table], receipts[table], datasets[table] = data
    parsed = statement(doc, pages, rows)
    for key, v in parsed.items():
        table = v["dataset"]
        v["dataset"] = datasets[table]
        facts[key] = entry("report", doc["known_at"], [*proof, *receipts[table]], v, doc=doc, period=period)
    for k in ("revenue", "profit", "core", "cash"):
        if k not in parsed:
            errors.append("报表字段未核实." + k)
    if parsed and (quote := extract(pages, financial=True)):
        facts["explanation"] = entry(
            "issuer", doc["known_at"], proof, quote, doc=doc, period=period, deep=True
        )


def _guide(cap, s, d, official, pairs, errors, facts):
    candidates = [r for r in pairs if "业绩预告" in r["title"]]
    if not candidates:
        return
    doc = candidates[0]
    if any(changes_report(a["title"]) and a["day"] >= doc["day"] for a in official):
        errors.append("预告可能更新")
        return

    def verify():
        if not doc["published"]:
            raw, proof = _both(cap, doc)
        else:
            raw, pdf = get_pdf(cap, doc)
            proof = [pdf]
        rows, form = endpoint(cap, GUIDE, s, d)
        data = forecast(doc, decode(raw, pages=3), rows)
        if not data or day(data["period"]) > day(d) and (day(data["period"]) - day(d)).days > 100:
            raise ValueError("预告与原文不符")
        return data, [*proof, form]

    if pair := _safe(verify, errors, "业绩预告未核实"):
        value, proof = pair
        period = value.pop("period")
        actual = facts.get("profit")
        if actual and actual["period"] == period:
            if doc["known_at"] >= actual["known_at"] or doc["day"] >= actual["file"]["day"]:
                errors.append("预告先后顺序不明")
                return
            if not value["approximate"]:
                amount = actual["value"]["fen"]
                value["vs_filing"] = (
                    "低于预告"
                    if amount < value["low_fen"]
                    else "超过预告"
                    if amount > value["high_fen"]
                    else "预告范围内"
                )
                proof = list(dict.fromkeys(proof + actual["proof"]))
        at = max(doc["known_at"], actual["known_at"]) if "vs_filing" in value else doc["known_at"]
        facts["guidance"] = entry("guidance", at, proof, value, doc=doc, period=period)


def _events(cap, s, d, pairs, errors, facts):
    for i, doc in enumerate(event_docs(pairs, d), 1):

        def verify(doc=doc):
            body, proof = _both(cap, doc)
            pages = decode(body, pages=4)
            if not _issuer(pages, s):
                raise ValueError("事件主体不一致")
            return pages, proof

        material = _safe(verify, errors, "公告正文未核实")
        if not material or UNTRUSTED.search(doc["title"]):
            continue
        pages, proof = material
        facts[f"notice{i}"] = entry("notice", doc["known_at"], proof, dict(kind=doc["kind"]), doc=doc)
        if quote := extract(pages, financial=False):
            facts[f"clause{i}"] = entry("clause", doc["known_at"], proof, quote, doc=doc, deep=True)


@lru_cache(maxsize=8)
def _sz_table(blob):
    book = decode(blob)
    table = book["融资融券交易明细"]
    if (
        len(table) < 200
        or table[0][:4] != ["证券代码", "证券简称", "融资买入额(元)", "融资余额(元)"]
        or len({r[0] for r in table[1:]}) != len(table) - 1
    ):
        raise ValueError("交易所明细列错位")
    return {r[0]: (fen(r[3]), fen(r[2])) for r in table[1:]}


def _balance(cap, s, stamp, record):
    reply = margin_source(cap, s, stamp)
    if s[0] == "6":
        rows = reply.json()["result"]
        group = [r for r in rows if r["stockCode"] == s]
        if len(group) != 1 or group[0]["opDate"] != stamp.replace("-", ""):
            raise ValueError("信用交易日或证券不符")
        info = group[0]
        pair = fen(info["rzye"]), fen(info["rzmre"])
    else:
        # 深交所下载表无日期列，必须同时匹配日期绑定的外部明细和两个独立金额。
        pair = _sz_table(reply.content)[s]
    if any(x is None or x < 0 for x in pair) or pair != (fen(record["RZYE"]), fen(record["RZMRE"])):
        raise ValueError("融资金额不一致")
    return pair[0], cap.last


def margin(cap, s, d, days):
    t = days.index(d)
    if t < 6:
        raise ValueError("缺少融资观察窗")
    horizon = days[t - 6 : t]
    rows, mirror = endpoint(cap, CREDIT, s, d, first=horizon[0])
    if not rows:
        return None
    data = sorted(rows, key=lambda r: r["DATE"])
    if [r["DATE"][:10] for r in data] != list(horizon) or any(r["SCODE"] != s for r in data):
        raise ValueError("融资交易日不连续")
    start, first = _balance(cap, s, horizon[0], data[0])
    end, last = _balance(cap, s, horizon[-1], data[-1])
    if first == last or start <= 0 or end <= 0:
        raise ValueError("融资期初期末无效")
    # 不推导净买入。余额还受其他因素影响。额度为沪深交易所拟合到相同口径的明细值。
    info = dict(start=horizon[0], through=horizon[-1], start_fen=start, end_fen=end, change_fen=end - start)
    return entry("credit", d, [mirror, first, last], info, deep=True)


def reaction(panel, s, d, anchor, src):
    """从披露日、显示日中更早的一天之前收盘起算，避免把首日反应漏在窗外。"""
    doc = src["file"]
    start = min(doc["day"], doc["published"][:10] or doc["day"])
    k = int(np.searchsorted(panel.dates, start)) - 1
    t = panel.dates.index(d)
    if k < 0 or not 1 <= t - k <= 40:
        return
    i = panel.symbols.index(s)
    ratios = panel.close[:, k + 1 : t + 1] / panel.previous[:, k + 1 : t + 1]
    valid = np.isfinite(ratios).all(1) & (ratios > 0).all(1)
    if not valid[i] or valid.sum() < 4600:
        return
    valid[i] = False
    value = float(np.prod(ratios[i]) - 1)
    moves = ratios[valid].prod(1) - 1
    market = float(np.median(moves))
    return entry(
        "release_window",
        d,
        src["proof"],
        dict(
            anchor=anchor,
            base=panel.dates[k],
            end=d,
            days=t - k,
            stock_pct=round(value * 100, 4),
            market_median_pct=round(market * 100, 4),
            relative_pp=round((value - market) * 100, 4),
            n=int(len(moves)),
        ),
        deep=True,
    )


def build(cap, panel, case, *, sector_proof=None):
    s, d = case["s"], case["d"]
    if d not in panel.dates or s not in panel.symbols:
        raise ValueError("日期或个股错位")
    errors = []
    facts = {}
    official, pairs = listings(cap, s, d, errors)
    doc = primary(official, pairs, d)
    if doc:
        _report(cap, s, d, doc, errors, facts)
    else:
        errors.append("最新财报无可验证版本")
    _guide(cap, s, d, official, pairs, errors, facts)
    _events(cap, s, d, pairs, errors, facts)
    if credit := _safe(lambda: margin(cap, s, d, panel.dates), errors, "融资明细未交叉确认"):
        facts["credit"] = credit
    else:
        errors.append("无可用融资余额")
    stamp = industry.issue(d)
    sector_refs = []
    if stamp:
        receipts, group = industry.from_archive(cap.library, stamp, pinned=sector_proof)
        sector_refs = list(receipts)
        if stats := industry.relative(panel, s, d, group):
            stats.update(issued=stamp, classification=industry.ISSUES[stamp]["period"])
            facts["peers"] = entry("industry", d, sector_refs, stats)
    if "peers" not in facts:
        errors.append("同期行业归属或同业数量不足")
    candidates = [k for k, v in facts.items() if v["family"] in ("report", "notice", "guidance")]
    if candidates:
        key = max(candidates, key=lambda k: (facts[k]["file"]["day"], k == "profit"))
        result = reaction(panel, s, d, key, facts[key])
        if result:
            facts["reaction"] = result
    # 上轮对照只接收同一时期的公告类别及能按原标准核实的现金流，不从深度保留资料构造新方向。
    events = [
        dict(
            day=r["day"],
            title=r["title"],
            kind=r["kind"],
            source=r["url"],
            mirror=r["mirror"],
            published=r["published"],
        )
        for r in pairs
        if r["published"] and r["kind"] != "其他公告" and (day(d) - day(r["day"])).days <= 30
    ]
    meta = dict(
        revision=REVISION,
        symbol=s,
        asof=d,
        input=case["input"],
        n=case["n"],
        style=case["style"],
        official=len(official),
        matched=len(pairs),
        events=events,
        receipts=cap.used,
        sector=sector_refs,
        facts=facts,
        gaps=sorted(set(errors)),
    )
    validate(meta, case)
    return meta


FAMILIES = {
    "profit": "report",
    "core": "report",
    "cash": "report",
    "revenue": "report",
    "guidance": "guidance",
    "explanation": "issuer",
    "peers": "industry",
    "credit": "credit",
    "reaction": "release_window",
    **{"notice" + str(i): "notice" for i in range(1, 4)},
    **{"clause" + str(i): "clause" for i in range(1, 4)},
}
RESERVED = {"issuer", "clause", "credit", "release_window"}


def _digest(text):
    return isinstance(text, str) and re.fullmatch("[0-9a-f]{64}", text)


def _exact(obj, required, optional=()):
    if type(obj) is not dict or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise IntegrityError("档案字段存在缺漏或越权信息")


def _definition(key, evidence):
    """验证单位、期间、科目、归属、页码和已见材料的边界。原件金额还须在 freeze.audit 重建。"""
    group = evidence["family"]
    content = evidence["value"]
    content_fields = {
        "report": {"label", "fen", "page", "unit", "quote", "dataset", "field"},
        "guidance": {"low_fen", "high_fen", "approximate", "page", "quote", "dataset"},
        "issuer": {"page", "quote"},
        "clause": {"page", "quote"},
        "notice": {"kind"},
        "credit": {"start", "through", "start_fen", "end_fen", "change_fen"},
        "industry": {
            "issued",
            "classification",
            "name",
            "code",
            "count",
            "total",
            "pages",
            "peers_sha",
            "windows",
        },
        "release_window": {
            "anchor",
            "days",
            "base",
            "end",
            "stock_pct",
            "market_median_pct",
            "relative_pp",
            "n",
        },
    }
    optional = {"report": {"prior_fen", "growth_pct"}, "guidance": {"vs_filing"}}
    keys = {"family", "role", "known_at", "value", "proof"}
    if group in ("report", "issuer", "clause", "notice", "guidance"):
        keys.add("file")
        doc = evidence.get("file")
        _exact(doc, {"day", "published", "source", "mirror", "title"}, {"indexed_at"})
        if not isinstance(doc.get("published"), str) or (bool(doc["published"]) == ("indexed_at" in doc)):
            raise IntegrityError("资料时点不完整或模糊")
    if group in ("report", "issuer", "guidance"):
        keys.add("period")
        period = evidence.get("period")
        if (
            not isinstance(period, str)
            or day(period).isoformat() != period
            or period[5:] not in financial.DATE_NAMES
        ):
            raise IntegrityError("会计期间错误")
    _exact(evidence, keys)
    _exact(content, content_fields[group], optional.get(group, ()))
    if "page" in content and (
        type(content["page"]) is not int
        or not 1 <= content["page"] <= {"guidance": 3, "clause": 4}.get(group, 12)
    ):
        raise IntegrityError("材料引用页码异常")
    if "quote" in content and (not isinstance(content["quote"], str) or not content["quote"].strip()):
        raise IntegrityError("引用内容为空")
    if group == "report":
        table, col, _, label = financial.FIELDS[key]
        valid_labels = {label, "营业总收入"} if key == "revenue" else {label}
        if (
            content["dataset"] not in (table, sources.ARCHIVED[table])
            or content["field"] != col
            or content["unit"] not in financial.UNIT
            or content["label"] not in valid_labels
            or len(evidence["proof"]) != (3 if table == content["dataset"] else 4)
            or (
                "growth_pct" in content
                and not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]{1,3})?", content["growth_pct"])
            )
        ):
            raise IntegrityError("报表科目、单位或来源错误")
    if group == "guidance" and content["dataset"] != sources.GUIDE:
        raise IntegrityError("预告来源错误")
    if group == "notice" and (
        content["kind"] not in sources.EVENTS
        or sources.feed.classify(evidence["file"]["title"])[0] != content["kind"]
    ):
        raise IntegrityError("公告类型与标题不匹配")
    if group in ("notice", "issuer", "clause") and len(evidence["proof"]) != 2:
        raise IntegrityError("公告原文凭据数量异常")


def _numbers(data, fields):
    return all(type(data[k]) in (float, int) and math.isfinite(data[k]) for k in fields)


def _peer_window(item):
    if (
        not _digest(item["peers_sha"])
        or type(item["count"]) is not int
        or type(item["total"]) is not int
        or item["issued"] not in industry.ISSUES
        or item["classification"] != industry.ISSUES[item["issued"]]["period"]
        or not re.fullmatch("[0-9]{2}", item["code"])
        or UNTRUSTED.search(item["name"])
        or len(item["pages"]) != 2
        or not all(type(x) is int and 1 <= x <= 300 for x in item["pages"])
    ):
        raise IntegrityError("行业来源、页码或规模异常")
    for val in item["windows"].values():
        fields = {"median_pct", "up_share", "relative_pp"}
        _exact(val, fields)
        if (
            not _numbers(val, fields)
            or not 0 <= val["up_share"] <= 1
            or val["median_pct"] <= -100
            or val["median_pct"] + val["relative_pp"] <= -100
        ):
            raise IntegrityError("行业观察值越界")


def _date_proof(source, known, case):
    from datetime import datetime

    official = day(source["day"])
    cutoff = day(case["d"])
    symbol = case["s"]
    if (
        not (file := re.fullmatch(PDF, source["source"]))
        or file[1] != source["day"]
        or not re.fullmatch(
            r"https://data\.eastmoney\.com/notices/detail/" + symbol + r"/AN[0-9]{12,24}\.html",
            source["mirror"],
        )
        or UNTRUSTED.search(source["title"])
        or not source["title"].strip()
    ):
        raise IntegrityError("原文来源、证券或标题不合规")
    stamp = source["published"] or source.get("indexed_at")
    if not stamp:
        raise IntegrityError("缺少原文可见时点")
    documented = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").date()
    latest = max(official, documented)
    if abs((documented - official).days) > 10 or not latest <= known < cutoff:
        raise IntegrityError("原文尚未公开")
    if not source["published"] and (cutoff - latest).days < 2:
        raise IntegrityError("日级资料未过完整观察日")
    return official


def _amount(value):
    return type(value) is int and abs(value) < 10**17


def _check_file(k, v, pack, case):
    known = day(v["known_at"])
    official = _date_proof(v["file"], known, case)
    item = v["value"]
    family = v["family"]
    if UNTRUSTED.search(item.get("quote", "")):
        raise IntegrityError("原文含有外部指令")
    if family in ("report", "issuer") and not day(v["period"]) < official:
        raise IntegrityError("财报时点错误")
    if family == "report" and (
        not _amount(item["fen"])
        or len(v["proof"]) < 3
        or "prior_fen" in item
        and not _amount(item["prior_fen"])
    ):
        raise IntegrityError("报表未核对金额或单位")
    if family == "guidance":
        low, high = item["low_fen"], item["high_fen"]
        if (
            not _amount(low)
            or not _amount(high)
            or low > high
            or type(item["approximate"]) is not bool
            or not v["file"]["published"]
            and len(v["proof"]) < 3
        ):
            raise IntegrityError("预告口径异常")
        if "vs_filing" in item:
            actual = pack["facts"].get("profit")
            if (
                not actual
                or actual["period"] != v["period"]
                or item["approximate"]
                or not v["file"]["day"] < actual["file"]["day"]
                or actual["known_at"] > v["known_at"]
                or not set(actual["proof"]) <= set(v["proof"])
            ):
                raise IntegrityError("预告与实际期间错位")
            cash = actual["value"]["fen"]
            verdict = "低于预告" if cash < low else "超过预告" if cash > high else "预告范围内"
            if item["vs_filing"] != verdict:
                raise IntegrityError("预告与实际差异的方向不一致")
    if family == "clause":
        base = pack["facts"].get("notice" + k[-1])
        if not base or any(v[key] != base[key] for key in ("file", "proof", "known_at")):
            raise IntegrityError("公告原文段落与公开标题不匹配")
    if family in ("clause", "issuer") and not 1 <= item["page"] <= 12:
        raise IntegrityError("原文页码异常")


def _check_derived(k, v, pack, case):
    item = v["value"]
    if k == "peers":
        _peer_window(item)
        if (
            not item["issued"] < case["d"]
            or item["issued"] != industry.issue(case["d"])
            or v["proof"] != pack["sector"]
            or item["count"] < max(8, item["total"] * 0.8)
            or item["count"] > item["total"]
            or set(item["windows"]) != {"5", "20"}
        ):
            raise IntegrityError("行业批次或样本异常")
    elif k == "credit":
        if (
            not day(item["start"]) < day(item["through"]) < day(case["d"])
            or len(v["proof"]) != 3
            or not all(_amount(item[a]) for a in ("start_fen", "end_fen", "change_fen"))
            or min(item["start_fen"], item["end_fen"]) <= 0
            or item["change_fen"] != item["end_fen"] - item["start_fen"]
        ):
            raise IntegrityError("融资时点、金额或凭据异常")
    elif k == "reaction":
        anchor = pack["facts"].get(item["anchor"])
        if (
            not anchor
            or anchor["family"] not in ("report", "notice", "guidance")
            or anchor["proof"] != v["proof"]
            or item["end"] != case["d"]
            or day(item["base"]) >= day(anchor["file"]["day"])
            or type(item["days"]) is not int
            or not 1 <= item["days"] <= 40
            or type(item["n"]) is not int
            or item["n"] < 4599
            or not _numbers(item, ("stock_pct", "market_median_pct", "relative_pp"))
            or abs(item["stock_pct"] - item["market_median_pct"] - item["relative_pp"]) > 0.00016
        ):
            raise IntegrityError("披露窗口或日期异常")


def validate(pack, case):
    if (
        pack.get("revision") != REVISION
        or pack["symbol"] != case["s"]
        or pack["asof"] != case["d"]
        or any(pack[k] != case[k] for k in ("n", "input", "style"))
    ):
        raise IntegrityError("归档样本不一致")
    _exact(
        pack,
        {
            "revision",
            "symbol",
            "asof",
            "input",
            "n",
            "style",
            "official",
            "matched",
            "events",
            "receipts",
            "sector",
            "facts",
            "gaps",
        },
    )
    if (
        not sources.symbol_ok(case["s"])
        or day(case["d"]).isoformat() != case["d"]
        or not all(_digest(x) for x in (*pack["receipts"], *pack["receipts"].values(), *pack["sector"]))
        or not 0 <= pack["matched"] <= pack["official"]
        or len(set(pack["sector"])) != len(pack["sector"])
    ):
        raise IntegrityError("凭据索引或发行人错误")
    shared = None
    file_refs = set(pack["receipts"].values())
    allowed = file_refs | set(pack["sector"])
    for k, v in pack["facts"].items():
        family = v["family"]
        dated = family in ("industry", "credit", "release_window")
        if (
            FAMILIES.get(k) != family
            or family is None
            or v["role"] != ("reserve" if family in RESERVED else "common")
            or len(v["proof"]) < 2
            or not set(v["proof"]) <= allowed
            or len(v["proof"]) != len(set(v["proof"]))
            or day(v["known_at"]) > day(case["d"])
            or dated != (v["known_at"] == case["d"])
        ):
            raise IntegrityError("事实可见时点、分组或凭证无效")
        _definition(k, v)
        if family != "industry" and not set(v["proof"]) <= file_refs:
            raise IntegrityError("不能用行业证明替代公告或明细")
        if family in ("report", "issuer"):
            identity = v["period"], v["file"], v["known_at"], v["proof"][:2]
            if shared is not None and shared != identity:
                raise IntegrityError("同一报告期的科目与说明必须来自同一份原件")
            shared = identity
        if dated:
            _check_derived(k, v, pack, case)
        else:
            _check_file(k, v, pack, case)
