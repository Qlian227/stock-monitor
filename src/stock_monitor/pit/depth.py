"""先找能区分两种解释的新材料，再看量价，最后复核。深度组与普通组共享同一时点。"""

import math
import re
from dataclasses import replace
from decimal import Decimal

from .. import ai_submission as submit
from .. import deep_research as core
from .. import styles
from ..ai_structured import Rejected, request
from ..forecast import candidate
from ..forecast import independent as base
from ..forecast.baselines import direction
from . import contrast
from . import materials as m

PROTOCOL = "falsification-5"
PATH_KEYS = ("pct_change_1d", "pct_change_5d", "volume_ratio")
FOCUS = """只提出一个能推翻直觉读法的开放问题，暂不预测，也不回答问题。结合公司同期档案找出一处具体矛盾。证据与数值由程序列出，不许补写。
必须实质使用所给的普通版未见的新增材料，问题含指定对象的完整中文名。表述限制条件和可区分性，只问如何或为什么，不用还是、或者，不偷带原因和结论。
不能从余额端点推测交易主体、净流量或杠杆意图。不能从同窗波动断言市场反应。不得把标题当事实、计划当兑现。未列的财报、行业、资金和预告不能作为已知前提。
activity 选择适合区分两种解释的后续检验，persistence 看过半交易日相对基准位置，participation 看涨跌日总成交量。问题不要包含任何字母、数字、具体日期、单位或比较断言，用中文问号结尾。"""
TASK = """问题和事实已由独立步骤锁定，禁止改写。程序已计算数值并绑定来源。你只需解释公司特定的矛盾，独立权衡后再预测。
thesis 和 alternative 分别用若开头，以可逆的条件机制解释甲乙两组互斥的未来表现。每段必须说明同一条件为什么会同时影响期末价格和路径条件。两种机制须有实质差异。不得预设任何动机、消息或未证实的经营变化。
至少一个假说和 balance 都使用所给必须讨论对象的确切中文名。回应它的事实限制，不准只罗列名称。不可从价格推断交易过程，不把披露窗口当消息因果，不推测市场消化程度。
balance 权衡两种解释最有力的依据和各自局限，解释为什么在这段周期内倾向某方或无法区分。旧财报的单点变化、同业相对强弱、融资余额变化都不能单独推出价格方向。
gap 末尾问号，要求后续取得一种具体的新资料，核对能区分这两种机制的差异，不索要已存在的资料，不预设结论。文字字段各四十至八十个字，禁止复述数值、日期和主体操作。仅用相对时间，不写汉字数字、具体天数、为正、为负、已、高于、低于。
最后填写期末收盘超过判断日收盘的概率 p 和对应 outlook。以概率平方误差衡量。概率大于等于零点五五对应 up，小于等于零点四五对应 down，中间为 unclear。不为给出方向刻意偏离中性。"""
ADDITIONAL = """审核对象只有一组正式文字。逐条独立判定，不重复生成或改写原文。
字段 study_question 至 study_coherence 按完整研判标准审核，study_test 仅核验程序生成的期末方向和路径双条件。字段 evidence_support 至 evidence_relevance 审核同一组文字的档案依据。evidence_test 专指后续核查问题 gap 能否区分该对解释，不是对照价格实验。
novelty 必须确认普通版未见的新增事实在问题、假设和最终取舍中均有实质作用。仅有名称、误认执行、猜测未披露动机或用余额代表净买卖均须否决。note 简述最关键的核查依据。若某项应拒绝，请明确在相应字段填写拒绝类型。"""
BOUNDARY = """不要撰写任何已经发生的因果故事。所有已知事实和数值单列。只分析新增事实能否改变已有线索在本周期内的解释。
若材料本身无法区分方向，可以解释证据为什么不足并选择方向不明。清楚区分假设与事实，禁止在假设里暗含任何未披露的经营变动、已成交的过程、投资者行为、计划兑现或消息被消化的程度。即使是假说，也不要提及未提供的业务或指标。
不得写出持有、卖出、买入、加仓、减仓、追涨、抄底、交易指令、已、高于、低于、为正、为负、行业涨跌幅、均线、净流入、净流出、具体期限或数值。用本期、短期、此前、末日、期末等相对时间。"""

FOCUS_LIMITS = """只问这条材料如何改变对本股近期表现的理解，或哪种具体限制会削弱这个解释。不能把未来检验本身当作问题。
不要提“两种解释”“不同机制”等空泛字眼。避免为何上涨、为何下跌这类预设方向的问题。请只用一个开放的如何或为什么问句，逐字写出本案讨论对象。"""
DISCIPLINE = """推理顺序。先看新增档案中哪一条限定最容易被误解，再检查它是否足以改变原有价格线索的判断。
不需要重述读数。假设要有明确前提，机制只包含待验证的可能性。不要把档案直接写成涨跌原因。甲乙都要能解释为何会同时出现相应方向与路径。
balance 先谈适用边界、再谈相反线索，最后给明确倾向或指出无法区分。避免复述禁止使用的断言，即便是否定它。不能单凭价格或历史频率给方向。
gap 是独立调查问题。必须提出除本股未来价格和成交量以外的一份具体新资料，说明什么可观测差异能区分甲乙，不能重复程序生成的价格检验。"""


def _window(packet, rows, extra):
    if extra != "credit":
        return {}
    v = packet["pit"]["facts"][extra]["value"]
    if (
        len(rows) != 21
        or rows[-7][0] != v["start"]
        or rows[-2][0] != v["through"]
        or rows[-1][0] != packet["d"]
    ):
        raise Rejected("credit_window")
    prior = math.prod(row[1] / row[2] for row in rows[-6:-1]) - 1
    return {
        "余额对应区间": dict(
            起点=v["start"],
            终点=v["through"],
            本股同期涨跌百分数=round(prior * 100, 4),
            余额变动百分数=round(100 * v["change_fen"] / v["start_fen"], 4),
            限定="以较早端点收盘为基准。此段不含判断日当天，余额没有成交方向含义。",
        )
    }


def _limits(packet, refs, text):
    if "guidance" in refs and not packet["pit"]["facts"]["guidance"]["value"].get("vs_filing"):
        if re.search(
            r"(?:超过|超出|好于|不及|弱于|强于|偏离).{0,6}预告|预告.{0,8}(?:差额|偏差|兑现|超出|区间内)", text
        ):
            raise Rejected("unmatched_guidance")
    if re.search(
        r"(?:融资余额|融资|杠杆).{0,8}(?:抛压|买盘|卖盘|信心|进场|离场|流入|流出|偏好|动机|抢筹)|(?:市场|资金).{0,10}(?:充分反映|消化完毕|提前知晓)",
        text,
    ):
        raise Rejected("unobserved_driver")
    if re.search("两种解释|不同机制|二者之间", text) and text.endswith("？"):
        raise Rejected("generic_question")


def _additional_test(text):
    # 价格与量的路径已经在原双条件里检验，补查必须提出新的可取得资料。
    if not re.search(
        "公告|条款|履行|履约|执行|预告|定期报告|季报|年报|财报|报表|明细|余额|偿还|融资|回款|应收|存货|同业|行业|同行|披露|合同|经营|现金流|担保|扣非|收入|归母|股东|利息|利润|订单|解禁|股份|监管|审计|审议|交付|进展|回购|投资者关系|调研|问询",
        text,
    ):
        raise Rejected("no_external_test")
    if re.search("成交量|股价|上涨日|下跌日|收盘", text) and not re.search(
        "公告|同业|行业|同行|合同|融资|偿还|担保|财报|报表|营业|回款|收入|订单|利润|审议|履约|执行|股东|利息|监管|审计|业务",
        text,
    ):
        raise Rejected("price_only_test")


def review_result(result):
    expected = {"note", "novelty", *("study_" + k for k in base.CHECKS), *("evidence_" + k for k in m.CHECKS)}
    if (
        type(result) is not dict
        or set(result) != expected
        or type(result["note"]) is not str
        or not result["note"].strip()
        or any(type(v) is not str or v not in core.VERDICTS for k, v in result.items() if k != "note")
    ):
        raise Rejected("review")
    checks = {k: result["study_" + k] for k in base.CHECKS}
    sources = {k: result["evidence_" + k] for k in m.CHECKS}
    _approved(checks)
    m.validate_review(sources)
    if result["novelty"] != "ok":
        raise Rejected("novelty_" + result["novelty"])
    return checks, sources


def _topic(packet, exam):
    task, context = contrast.attach(packet, True, m.available(packet, True))
    if (
        type(exam) is not dict
        or set(exam) != {"question", "activity"}
        or exam["activity"] not in ("persistence", "participation")
    ):
        raise Rejected("shape")
    if task["extra"] not in m.extra(packet) or task["extra"] not in task["refs"]:
        raise Rejected("no_new_fact")
    q = exam["question"]
    m.check_text(q, task["refs"], "question", question=True)
    m.check_scope(q, task["refs"], "question")
    _limits(packet, task["refs"], q)
    contrast.ground(task, q)
    return dict(
        周期交易日数=packet["n"],
        截止=packet["d"],
        档案=context.pop("程序绑定的证据"),
        **context,
        新增档案=[task["extra"]],
        待解问题=q,
    )


def _hypotheses(packet, study, refs):
    # 档案解读和独立研判共用同一对假设，双方的证据范围、正文和语义复核均须通过。
    book = m.scoped_claims(packet, refs)
    values = [study[k] for k in ("thesis", "alternative", "gap")]
    for name, text in zip(("mechanism", "rival", "check"), values):
        m.check_text(text, refs, name, question=name == "check")
        if name != "check":
            core._scope(text, list(book), book, name)
    _additional_test(study["gap"])
    if len(set(values)) != 3:
        raise Rejected("duplicate")
    contrast.ground(contrast.strategy(packet, True), *values[:2])


def _extend(src, packet, exam):
    meta = src.study
    if (
        not meta
        or packet["d"] != src.day
        or packet["s"] != meta["symbol"]
        or packet["close"] != meta["close"]
        or packet["n"] != meta["period"]
        or packet["pit"]["style"] != meta["version"]
    ):
        raise Rejected("identity")
    selected = _topic(packet, exam)
    claims = m.scoped_claims(packet, selected["档案"])
    refs = [*PATH_KEYS, *claims]
    if set(claims) & (src.claims.keys() | meta["values"].keys()):
        raise Rejected("duplicate")
    fields = dict(meta["values"], **{k: v.text for k, v in claims.items()})
    extended = replace(src, claims={**src.claims, **claims}, study=dict(meta, values=fields))
    base.check_focus(extended, {"refs": refs, "question": exam["question"]})
    return extended, selected, refs


def _context(src, packet, exam, rows):
    ext, selected, refs = _extend(src, packet, exam)
    if len(rows) != 21 or rows != base.read_path(src.study):
        raise Rejected("source")
    period = str(src.study["period"])
    info = base.writing_context(ext, rows, list(PATH_KEYS))
    info.update(_window(packet, rows, selected["新增档案"][0]))
    info["提示"] = (
        "问题只是待核查的起点。权衡应引用已披露的信息，清楚区分支持、限制和未知。新增材料带来的不确定也属于重要结论，不要推测价格背后的动机。"
    )
    # 背景只含该期限历史基准，避免把未经挑选的旧公告、现金流当作引用。
    stats = candidate.context(packet, [period])["期限交易日"][period]
    return (
        ext,
        selected,
        refs,
        dict(
            **info,
            研究侧重=styles.spec(src.study["version"]).focus,
            量价路径=base.path_facts(src.study, rows),
            档案审读=selected,
            同期历史统计仅供参考=stats,
            假设的可观察预期=base.roles(src, None, exam["activity"]),
        ),
    )


def probability(value):
    if (
        type(value) not in (Decimal, float, int)
        or not math.isfinite(value)
        or not 0 <= value <= 1
        or Decimal(str(float(value))) != Decimal(str(value))
    ):
        raise Rejected("probability")
    return float(value)


def reviewed(src, packet, data):
    if (
        type(data) is not dict
        or set(data) != {"focus", "activity", "study", "protocol", "rows", "exam", "p"}
        or data["protocol"] != PROTOCOL
    ):
        raise Rejected("shape")
    ext, selected, refs, details = _context(src, packet, data["exam"], data["rows"])
    item = {k: data[k] for k in ("focus", "activity", "study", "rows")}
    item["protocol"] = base.PROTOCOL
    audit = base.validate(ext, item)
    if data["focus"]["question"] != data["exam"]["question"]:
        raise Rejected("binding")
    _hypotheses(packet, data["study"], list(selected["档案"]))
    contrast.ground(contrast.strategy(packet, True), data["study"]["balance"])
    p = probability(data["p"])
    if (
        data["focus"]["refs"] != refs
        or data["activity"] != data["exam"]["activity"]
        or data["study"]["outlook"] != {str(src.study["period"]): direction(p, 0.05)}
    ):
        raise Rejected("coherence")
    for k, text in [
        ("question", data["focus"]["question"]),
        *((x, data["study"][x]) for x in ("balance", "thesis", "alternative", "gap")),
    ]:
        if not re.fullmatch("[一-鿿，。？！、]+", text) or m.FORBIDDEN.search(text):
            raise Rejected("scope", k, "assertion")
        if k != "gap":
            m.check_scope(text, list(selected["档案"]), k)
            _limits(packet, list(selected["档案"]), text)
    # 一份原始事实只展示一次，审核员看到的编号直接指向校验过的原文。
    source = dict(selected)
    archive = source.pop("档案")
    if any(audit["证据"]["doc_" + k] != v for k, v in archive.items()):
        raise Rejected("binding")
    source["档案编号"] = ["doc_" + k for k in archive]
    audit["核算事实"] = base.writing_context(ext, data["rows"], list(PATH_KEYS))
    audit["核算事实"].pop("要求")
    return {
        **audit,
        "档案审读": source,
        "期末上涨概率": p,
        "对应期限历史统计仅作参考": details["同期历史统计仅供参考"],
        **_window(packet, data["rows"], selected["新增档案"][0]),
    }


def _approved(checks):
    if (
        not isinstance(checks, dict)
        or set(checks) != set(base.CHECKS)
        or any(type(v) is not str or v not in core.VERDICTS for v in checks.values())
    ):
        raise Rejected("review")
    for name in base.CHECKS:
        if checks[name] != "ok":
            raise Rejected("review_" + checks[name] + "_" + name)


def binding(src, packet, data, body, checks, source_checks, novelty):
    return core.digest(
        [PROTOCOL, src.fingerprint, src.study, packet, data, body, checks, source_checks, novelty]
    )


def _followup(body, packet, data, trace):
    from . import investigation

    investigation.extra_review(data)
    body["新增核查"] = investigation.tables(packet, data["rows"], trace)
    body["独立复核版本"] = investigation.VERSION
    body["逐日来源摘要"] = core.digest(trace)
    return body


def approved(src, packet, data, audit, *, followup=None):
    expected = {"protocol", "refs", "checks", "source_checks", "novelty", "reviewed"}
    if followup is not None:
        expected.add("followup")
    if not isinstance(audit, dict) or set(audit) != expected:
        return False
    body = reviewed(src, packet, data)
    if followup is not None:
        if audit["followup"] != "ok":
            return False
        _followup(body, packet, data, followup)
    _approved(audit["checks"])
    m.validate_review(audit["source_checks"])
    return (
        audit["novelty"] == "ok"
        and audit["protocol"] == PROTOCOL
        and audit["refs"] == data["focus"]["refs"]
        and audit["reviewed"]
        == binding(src, packet, data, body, audit["checks"], audit["source_checks"], audit["novelty"])
    )


def generate(cfg, src, packet, usage, progress, audit, *, followup=None):
    closed, enum = submit._closed, submit._enum
    progress("challenge_sources")
    rows = base.read_path(src.study)
    if len(rows) != 21:
        raise Rejected("source")
    base.check_focus(src, dict(refs=list(PATH_KEYS)), initial=True)
    task, context = contrast.attach(packet, True, m.available(packet, True))
    title = task["mandatory"]
    context.update(_window(packet, rows, task["extra"]))
    mandate = (
        "本次必须逐字写出“"
        + title
        + "”这一通用名称，同时指出材料里具有个股针对性的限制。只出现名称视为无关。"
    )
    inquiry = evaluate = additional = ""
    if followup is not None:
        from . import investigation

        supplement = investigation.tables(packet, rows, followup)
        inquiry, evaluate, additional = investigation.ASK, investigation.WEIGH, investigation.CONTROL
    question = {
        **base.TEXT,
        "description": "独立的开放问题，使用" + title + "的完整称谓，约三十至四十字。",
        "pattern": "^[一-鿿，。、]*" + title + "[一-鿿，。、]*？$",
    }
    initial = closed(question=question, activity=enum("persistence", "participation"))
    exam = request(
        cfg,
        usage,
        "challenge_sources",
        initial,
        base.RULES + m.BORDER + FOCUS + FOCUS_LIMITS + BOUNDARY + mandate + inquiry,
        dict(
            截止=packet["d"], 期限=packet["n"], 同期档案=context, 可核对路径=base.path_facts(src.study, rows)
        ),
    )
    _, _, refs, details = _context(src, packet, exam, rows)
    activity = exam["activity"]
    if followup is not None:
        details["新增核查"] = supplement
    progress("path_analysis")
    n = str(src.study["period"])
    main = {
        **base.TEXT,
        "pattern": "^若[一-鿿，。？！、]*" + title + "[一-鿿，。？！、]*$",
        "description": "条件句，以若开头，直接回应" + title + "在假说甲中的作用及两个预期。",
    }
    balance = {
        **base.TEXT,
        "pattern": "^[一-鿿，。？！、]*" + title + "[一-鿿，。？！、]*$",
        "description": "明确说明" + title + "怎样影响权衡和局限，回应两边的证据后作出独立判断。",
    }
    schema = closed(
        thesis=main,
        alternative={**base.TEXT, "pattern": "^若[一-鿿，。？！、]+$"},
        balance=balance,
        gap={
            **base.TEXT,
            "description": "问一个能实际核对的新增问题。索取后续公告、报表、融资明细或同业资料中可以推翻假设的具体证据，不能仅查本股未来量价。",
        },
        outlook=closed(**{n: enum(*base.DIRECTIONS)}),
        p={"type": "number", "minimum": 0, "maximum": 1},
    )
    report = request(
        cfg,
        usage,
        "path_analysis",
        schema,
        base.RULES + m.BORDER + TASK + BOUNDARY + DISCIPLINE + mandate + evaluate,
        details,
    )
    if type(report) is not dict or set(report) != {"thesis", "alternative", "balance", "gap", "outlook", "p"}:
        raise Rejected("shape")
    p = probability(report.pop("p"))
    question = exam["question"]
    report["test"] = base.experiment(src, activity)
    data = dict(
        protocol=PROTOCOL,
        exam=exam,
        activity=activity,
        rows=rows,
        p=p,
        study=report,
        focus=dict(question=question, refs=refs),
    )
    body = reviewed(src, packet, data)
    if followup is not None:
        _followup(body, packet, data, followup)
    progress("review_falsification")
    check = enum(*core.VERDICTS)
    schema = closed(
        note={"type": "string", "description": "简述核查依据，不重述全文。"},
        **{"study_" + k: check for k in base.CHECKS},
        **{"evidence_" + k: check for k in m.CHECKS},
        novelty=check,
        **({"followup": check} if followup is not None else {}),
    )
    result = request(
        cfg,
        usage,
        "review_falsification",
        schema,
        m.BORDER + base.REVIEW + m.VETO + ADDITIONAL + additional,
        body,
    )
    if followup is not None:
        if type(result) is not dict or result.get("followup") != "ok":
            raise Rejected("unverified_followup")
        result = {k: v for k, v in result.items() if k != "followup"}
    checks, source_checks = review_result(result)
    if followup is not None:
        audit["followup"] = "ok"
    audit.update(
        protocol=PROTOCOL,
        refs=refs,
        checks=checks,
        source_checks=source_checks,
        novelty="ok",
        reviewed=binding(src, packet, data, body, checks, source_checks, "ok"),
    )
    return data
