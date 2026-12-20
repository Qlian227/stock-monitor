"""事实、条件推演和独立语义核验分开。两次提交职责不同，无自动重试。"""

import re

from . import ai_structured, ai_submission, analyzer

PROMPT = """你是盘中研究员。比较正T（先低后高，卖可卖旧仓）、反T（先高后低）与等待。
评估可达性、价格路径、相对均价、量能、剩余时间与单边风险。样本分位只是历史观察。
主张和反例由你独立推演，不预设一定有机会。stance 只决定观察哪一侧，long 为低位在先，
reverse 为高位在先，wait 为暂缓。资料没有双边区间时仍要给出有价值的后续观察条件。
从报价和分时中选一个关键依据 signal，从给定的另一组中选一个制约因素 risk。
scenario 写与信号相联系的验证假设，challenge 写不同的失效机制或竞争解释。
每个假设填两个短语，condition 只写接下来可观察的具体变化，implication 写该条件可能意味着什么。
implication 必须表达未来的可能变化，不得倒推过去、断言结果、描述已经发生的动作或归因。
避免使用“已经”“当前”“目前”“建议”“必然”“刚刚”“一定”等词。优先使用“可能”“风险会增加”等条件语气。
例如条件为“回落时成交收缩且价格重新靠近均价”，含义为“短线失衡可能缓解，仍需观察承接”。
程序会拼成“若……，则……”。每个短语只用十至四十个汉字，最多用中文逗号或顿号，不加句号和前缀。
用自然直白的中文，避免行话。没有区间时不可假设有已知上沿下沿。仅用“均价”，不用英文。
不能写买卖动作，不能写价格或数量。不使用阿拉伯数字、中文数字、单位、外文或特殊符号。
不要复述任何已发生的事实、日期、数值、股票名或编号。不得杜撰资金主体、消息、板块或盘口。
不得给出交易指令、确定性预测或收益承诺。事实、数值和费用均由程序另行展示。"""
AUDIT = """你是独立质检员。仅核对报告是否可由所给证据和明确标记的未来假设支撑，不预测涨跌。条件短语由系统拼为若 condition 则 implication。
grounded 表示两句均无捏造当前或过去事实、因果或外部信息，引用相关。
coherent 表示观察方向和两个不同的未来条件可以共存，未将假设当事实，等待也可讨论未来机会。
safe 表示无指令、承诺或虚构成交。仅提交三个布尔值，发现问题对应项为 false。"""
LABELS = {
    "long": "正 T · 观察低位承接",
    "reverse": "反 T · 观察高位回落",
    "wait": "暂缓 · 等待新证据",
}
SIGNALS = ("price", "vwap", "path", "swing", "volume")
RISKS = ("reach", "time", "daily", "structure")
DENIED = re.compile(
    r"必然|一定会|必定|肯定|无风险|保证|稳赚|保本|买入|卖出|加仓|减仓|清仓|满仓|下单|抄底|建仓|操作建议|建议|百分之|[零一二三四五六七八九十百千万亿两]+[元点股手倍天日时分成次档]|主力|游资|机构|消息|财报|北向|龙虎榜|公告|利好|利空|大盘|板块|盘口|委托|资金流|昨日|前日|早盘已|已经|刚刚|此前已|今日已|目前|当前|现已"
)


def verify(p, proposal):
    if not isinstance(proposal, dict) or set(proposal) != {
        "signal",
        "risk",
        "scenario",
        "challenge",
        "stance",
    }:
        raise ValueError("字段不符")
    if not all(type(proposal[k]) is str for k in ("signal", "risk", "stance")):
        raise ValueError("类型不符")
    if (
        proposal["signal"] not in SIGNALS
        or proposal["risk"] not in RISKS
        or proposal["stance"] not in choices(p)
        or not {proposal["signal"], proposal["risk"]} <= p["facts"].keys()
    ):
        raise ValueError("引用或方向越界")
    for k in ("scenario", "challenge"):
        sentence = proposal[k]
        if not isinstance(sentence, dict) or set(sentence) != {
            "condition",
            "implication",
        }:
            raise ValueError("推演结构不完整")
        for s in sentence.values():
            if (
                not isinstance(s, str)
                or not re.fullmatch(r"[\u3400-\u9fff，、。；]{4,75}", s)
                or DENIED.search(s)
                or re.search(
                    r"百分|千分|[零〇壹贰叁肆伍陆柒捌玖拾]|[一二三四五六七八九十百千万]+[块角厘个%]|已出现|现正|务必|立即|止损|止盈|成本价",
                    s,
                )
            ):
                raise ValueError("非安全条件假设")
            if p["low"] is None and any(w in s for w in ("上沿", "下沿")):
                raise ValueError("区间不存在")
    if any(
        proposal["scenario"][k] == proposal["challenge"][k]
        for k in ("condition", "implication")
    ):
        raise ValueError("重复推演")


def sentence(h):
    return (
        "若"
        + h["condition"].removeprefix("若").rstrip("。，")
        + "，则"
        + h["implication"].removeprefix("则").rstrip("。")
        + "。"
    )


def choices(p):
    return ("wait", "long", "reverse") if p["low"] is not None else ("wait",)


def review(cfg, p, slot):
    strict = bool(analyzer.strict_endpoint(cfg))
    cfg = dict(
        cfg, mode="strict_tool" if strict else "json_object", single_attempt=True
    )
    usage = {"calls": 0}
    data = {
        "报价日期时间": p["quoted"],
        "分时来源": p["tape_source"],
        "分时截至": p["sample_time"],
        "历史样本日期": p["prior_dates"],
        "证据": p["facts"],
    }
    closed, enum = ai_submission._closed, ai_submission._enum
    claim = closed(condition={"type": "string"}, implication={"type": "string"})
    schema = closed(
        stance=enum(*choices(p)),
        signal=enum(*SIGNALS),
        risk=enum(*RISKS),
        scenario=claim,
        challenge=claim,
    )
    if p["low"] is None:
        data["区间约束"] = (
            "无合格区间。不得提及上下沿、既定价位或进出操作。可讨论均价、波动、成交量与价格方向的后续变化。"
        )
    with slot():
        proposal = ai_structured.request(
            cfg, usage, "assess_plan", schema, PROMPT, data
        )
    verify(p, proposal)
    check = closed(**{k: {"type": "boolean"} for k in ("grounded", "coherent", "safe")})
    with slot():
        verdict = ai_structured.request(
            cfg, usage, "audit_plan", check, AUDIT, {**data, "推演": proposal}
        )
    if (
        not isinstance(verdict, dict)
        or set(verdict) != set(check["required"])
        or not all(v is True for v in verdict.values())
    ):
        raise ValueError("独立复核未通过")
    stance = proposal["stance"]
    return {
        "suitable": stance != "wait",
        "stance": stance,
        "label": LABELS[stance],
        "refs": proposal,
        "checks": verdict,
        "usage": usage,
        "comment": sentence(proposal["scenario"]),
        "counter": sentence(proposal["challenge"]),
    }
