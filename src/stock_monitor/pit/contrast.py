"""按已核实的披露和主周期生成研究问题。对照两侧的事实完全由程序绑定。"""

import re
from datetime import date
from decimal import Decimal

from ..ai_structured import Rejected

# 任一侧来自同一报告时须合并引用。表格拼列、无实质内容的套话不进入定性推理。
NOISE = re.compile(
    r"√|□|■|不适用|项目名称|变动比例|单位[:：]|_|\d\.\d{2}[+-]?\d[,0-9]*\.|"
    r"履行信息披露义务|做好信息披露工作|将主动披露|不存在虚假|风险可控,不会|"
    r"释义|本页无正文|兼并重组委员会|自查结果如下|[|]|[①②③④]|(?<!\d)\d{1,3}\.\d{2}-[0-9]"
)
TOPICS = (
    ("cash", "经营活动现金流", "现金流|经营净现金|经营活动现金"),
    ("core", "扣非归母", "扣非|非经常性"),
    ("profit", "归母净利润", "归母|归属净利"),
    ("guidance", "业绩预告", "预告"),
    ("revenue", "收入", "营业收入|营收|收入"),
    ("peers", "同业", "同行|同业"),
    ("credit", "融资余额", "融资余额"),
    ("reaction", "披露窗口", "披露窗口|公告窗口|披露前后|披露以来"),
    ("explanation", "公司解释", "公司解释|发行人解释|公司归因|公司自述"),
    ("clause", "公告条款", "公告条款|原文条款|公告原文"),
)


def readable(item):
    if item["family"] not in ("issuer", "clause"):
        return True
    text = item["value"]["quote"]
    return bool(
        text.endswith("。")
        and not NOISE.search(text)
        and not re.search(
            r"^\s*[-+,.\d]{7,}|[^年日度至为较约(,元]\d[\d,]*\.\d{2,}(?=主要系|报告期内|受)", text
        )
    )


def _which(facts, *, deep, days):
    # 先看可与实际对照的预告，其次是利润口径、回款和同业。只提供一组可被相反解释的差异。
    anchor = []
    question = ""
    if "guidance" in facts and "vs_filing" in facts["guidance"]["value"]:
        anchor = ["guidance", "profit", "core", "cash"]
        question = "实际归母与公司预告区间的关系，能否从扣非或回款口径得到独立解释"
    elif "profit" in facts and ("cash" in facts or "core" in facts):
        anchor = ["profit", "core", "cash", "revenue"]
        question = "利润质量与回款是否支持同一解释，哪些口径或时间差可能造成误判"
    elif "guidance" in facts:
        anchor = ["guidance", "profit", "cash", "revenue"]
        question = "公司的预告存在哪些兑现约束，短期相对表现是否可能来自其他因素"
    else:
        anchor = ["revenue", "core", "profit", "cash"]
        question = "个股相对同业的表现是否集中于某个窗口，哪些条件会削弱外推的依据"
    common = [k for k in anchor if k in facts]
    if "peers" in facts:
        common.append("peers")
    if not common:
        common = [k for k in sorted(facts) if k.startswith("notice")][:1]
        question = "标题能够支持的最窄推论是什么，最需核实的条件是什么"
    if not deep:
        if not common:
            raise Rejected("no_common_fact")
        return common, question, None
    # 优先取有条件、具有明确业务含义且有原文支持的新增资料。
    clauses = [k for k in sorted(facts) if k.startswith("clause") and readable(facts[k])]
    if days > 5 and "explanation" in facts and readable(facts["explanation"]):
        extra = "explanation"
    elif clauses:
        extra = clauses[0]
    else:
        extra = next(
            (k for k in ("explanation", "credit", "reaction") if k in facts and readable(facts[k])), None
        )
    if extra is None:
        raise Rejected("no_new_fact")
    if extra.startswith("clause"):
        # 该原文替代同一份标题，不能同时算作两项证据。
        common = [k for k in common if k != "notice" + extra[6:]]
        question = "公告条款中的限定条件如何影响最直观的推论，哪种后续证据会推翻它"
    elif extra == "explanation":
        question = "公司解释与可验证的数字之间，哪些环节还不足以支持趋势外推"
    elif extra == "credit":
        question = "融资余额端点差与同期表现是否给出不同线索，时点和非交易因素如何影响解释"
    else:
        question = "披露窗口的相对变化是否有不同解释，如何排除同期共同波动"
    return [*common, extra], question, extra


def _format(x):
    return f"{Decimal(x) / 100:+.2f}元"


def gaps(facts, n):
    """同日同报告才能相减，负基数只做金额差。列出相对强弱时保留期限。"""
    entries = []

    def add(keys, text):
        if not set(keys) <= facts.keys():
            raise Rejected("refs")
        entries.append({"依据": list(keys), "差异": text})

    for k in ("profit", "core", "cash", "revenue"):
        if k not in facts:
            continue
        v = facts[k]["value"]
        if "prior_fen" in v:
            add([k], v["label"] + "较表内上年同期差" + _format(v["fen"] - v["prior_fen"]))
    for k in ("core", "cash"):
        if k in facts and "profit" in facts:
            left, right = facts["profit"], facts[k]
            if left["period"] != right["period"] or left["file"]["source"] != right["file"]["source"]:
                raise Rejected("period")
            amount = left["value"]["fen"] - right["value"]["fen"]
            add(
                ["profit", k],
                "归母净利润减"
                + right["value"]["label"]
                + _format(amount)
                + "，两者口径有别，不能据此推断原因",
            )
    if "peers" in facts:
        v = facts["peers"]["value"]["windows"][str(n)]
        add(["peers"], f"最近{n}个交易日本股相对同业中位数相差{v['relative_pp']:+}个百分点，并非绝对方向")
    return entries


def strategy(packet, deep):
    facts = packet["pit"]["facts"]
    refs, question, extra = _which(facts, deep=deep, days=packet["n"])
    if (
        not refs
        or len(set(refs)) != len(refs)
        or any(facts[k]["role"] != ("reserve" if k == extra else "common") for k in refs)
    ):
        raise Rejected("refs")
    primary = extra.rstrip("123") if extra else refs[0]
    keywords = {k: (title, exp) for k, title, exp in TOPICS}
    name, pattern = keywords.get(primary, ("公告标题", r"公告标题"))
    age = {
        k: (date.fromisoformat(packet["d"]) - date.fromisoformat(facts[k]["known_at"])).days
        for k in refs
        if "file" in facts[k]
    }
    return dict(
        refs=refs,
        mandatory=name,
        pattern=pattern,
        extra=extra,
        problem=question,
        age=age,
        differences=gaps({k: facts[k] for k in refs}, packet["n"]),
    )


def attach(packet, deep, pool):
    task = strategy(packet, deep)
    data = dict(
        聚焦问题=task["problem"],
        程序绑定的证据={k: pool[k] for k in task["refs"]},
        文件可用至判断日间隔自然日=task["age"],
        程序核算的差异=task["differences"],
        必须实质讨论的对象=task["mandatory"],
    )
    if task["extra"]:
        data["普通版未见的新增材料"] = task["extra"]
    return task, data


def ground(task, *texts):
    if not any(isinstance(t, str) and re.search(task["pattern"], t) for t in texts):
        raise Rejected("focus_missing")
