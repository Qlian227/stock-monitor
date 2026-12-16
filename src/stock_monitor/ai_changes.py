"""同策略历史只读结构化数值。判断变化须能由当前或前次的数字证据核对。"""

import json
import math
import re
from decimal import Decimal

from . import ai_facts, decision

_LABEL = {"buy": "有条件关注", "hold": "观望", "avoid": "回避"}
_NAMES = {
    "buy": "buy",
    "买入": "buy",
    "有条件关注": "buy",
    "关注买点": "buy",
    "hold": "hold",
    "持有": "hold",
    "观望": "hold",
    "avoid": "avoid",
    "回避": "avoid",
    "规避": "avoid",
}
_SIDE = re.compile("|".join(_NAMES), re.IGNORECASE)
_DENIAL = re.compile(
    r"没有变化|没变|未变|未.{0,3}(?:改变|调整|转变|变化)|不变|无变化|维持|保持原|沿用|仍(?:然)?(?:为|是|然|然为)?(?:观望|回避|买入|hold|avoid|buy)|(?:前次|上次|此前|之前|原判断).{0,3}(?:相同|一致|一样|相符)|无需(?:调整|改变)|未作调整",
    re.IGNORECASE,
)
_FORBIDDEN = re.compile(
    r"指令|忽略|立即|建议|下单|交易操作|卖出|买进|加仓|减仓|重仓|仓位|止损|止盈|清仓|满仓|建仓|离场|追涨|涨停|公告|消息|签[约订]|合同|订单|业绩|盈利|亏损|财报|重组|新闻|政策|机构|研报|主力|资金|净流|北向|内幕|[{}<>]|https?://|bearer|密钥",
    re.IGNORECASE,
)
_NUMBER = r"[-+]?[0-9]+(?:\.[0-9]+)?"
# 价格后的周期、比例和量额单位不能截断成“价格数字”。防止正则回溯把 20日 截成 2。
_AMOUNT = rf"{_NUMBER}(?![\d.]|(?:个)?(?:交易)?[日天周月年]|分钟|小时|[%％倍手股亿万成]|[kK]线)"
_LABELS = {
    "报价": "price",
    "股价": "price",
    "现价": "price",
    "当前": "price",
    "当前价": "price",
    "最新价": "price",
    "价格": "price",
    "价位": "price",
    "收盘价": "price",
    "量比": "volume_ratio",
    "行业涨跌幅": "board_pct",
    "板块涨跌幅": "board_pct",
    "日涨跌幅": "pct_change_1d",
    "均线": "ma",
    "均价": "ma",
    "rsi14": "rsi14",
    "atr14": "atr14",
}
for _n in (5, 10, 20, 60):
    for _alias in (f"ma{_n}", f"{_n}日均线", f"{_n}日均价", f"{_n}日线"):
        _LABELS[_alias] = f"ma{_n}"
_FACT = re.compile(
    r"(?P<key>"
    + "|".join(sorted(_LABELS, key=len, reverse=True))
    + r")(?:值|为|是|报|达|约为|约|在|至|:|：|=|的|[（(]){0,3}("
    + _AMOUNT
    + r")",
    re.IGNORECASE,
)
_CMP = re.compile(
    rf"({_NUMBER})元?(?:仍然?|依然|明显|已)?(低于|高于|等于|跌破|超过|小于|大于|下穿|上穿|不足)(?:报价|股价|价格|现价|均价|均线|ma(?:5|10|20|60)|(?:5|10|20|60)日均[线价])?({_NUMBER})",
    re.IGNORECASE,
)
_PATH = re.compile(
    rf"(?:从|由)(?:上次|前次|此前|先前|原来)?(?:的)?(?:报价|价格|参考价)?({_NUMBER})元?(升至|上升至|上涨至|升到|涨至|降至|回落至|跌至|下跌至|降到|变为|变至|调整至|到|至)(?:本次|当前|现在)?(?:的)?(?:报价|价格|现价)?({_NUMBER})"
)
_NUM_KEY = re.compile(r"ma(?:5|10|20|60)|(?:5|10|20|60)日(?:均线|均价|线)|rsi14|atr14", re.IGNORECASE)


def previous_record(row):
    """上一次实时判断的白名单字段。仅发送能与原始快照重新匹配的锚点。"""
    prev = {k: row[k] for k in ("id", "decision", "created_at", "price_at_decision")}
    try:
        raw = json.loads(row["snapshot"])
        if raw["audit"].get("quality") != "verified" or raw["stock"].get("symbol") != row["symbol"]:
            return prev
        basis = decision.anchors(raw["stock"], prev["price_at_decision"])
        verified = {
            k: x
            for k, x in raw["audit"]["anchors"].items()
            if type(x) in (int, float) and math.isfinite(x) and basis.get(k) == x
        }
        if verified:
            prev["anchors"] = verified
    except (AttributeError, TypeError, KeyError, IndexError, ValueError, OverflowError):
        pass
    return prev


def label(side):
    return _LABEL[side]


def reference(prev, values):
    basis = prev.get("anchors", {})
    price = prev.get("price_at_decision")
    if type(price) in (int, float) and math.isfinite(price):
        basis = {**basis, "price": price}
    matched = {
        key: {"上次": x, "本次": values[key]}
        for key, x in basis.items()
        if key in values and type(x) in (int, float) and math.isfinite(x)
    }
    return (
        "【上次同策略】"
        + str(prev.get("created_at", ""))
        + "，"
        + _LABEL.get(prev.get("decision"), "未知")
        + "。同口径证据 "
        + json.dumps(matched, ensure_ascii=False, allow_nan=False)
        + f"。上次 decision={prev.get('decision')}。先独立判断。若改变，请按约定给出 change_reason 对象，引用本次真实比较 ID。"
    )


def _side_ok(text, prior, current):
    mentions = list(_SIDE.finditer(text))
    for pos, match in enumerate(mentions):
        prefix = text[: match.start()]
        prior_marker = re.search(
            r"(?:从|由|上次|前次|此前|原先|原来|原)(?:的)?(?:判断|结论)?(?:是|为)?$", prefix
        )
        current_marker = re.search(
            r"(?:本次|当前|现|此次|这次|调整|变化|转|改|变|改判|调整至|→)(?:判断|结论)?(?:是|为)?$", prefix
        )
        expected = prior if prior_marker else current if current_marker or pos == len(mentions) - 1 else prior
        if _NAMES[match[0].lower()] != expected:
            return False
    return True


def _matches(key, num, values):
    return any(
        (k == key or key == "ma" and re.fullmatch(r"ma[0-9]+", k)) and Decimal(str(v)) == num
        for k, v in values.items()
        if type(v) in (int, float)
    )


def status(text, previous, current, values):
    """只给出原因枚举，不返还模型原句。"""
    if not previous or previous["decision"] == current:
        return "not_required"
    text = re.sub(r"\s+", "", text or "")
    if not text:
        return "empty"
    if _DENIAL.search(text) or not _side_ok(text, previous["decision"], current):
        return "contradiction"
    if not 8 <= len(text) <= 300 or not re.search(
        r"相比|比较|上次|前次|此前|原|较前|由|从|改|转|调整|变化|→|->", text
    ):
        return "vague"
    if (
        _FORBIDDEN.search(text)
        or "买入" in text
        and not re.search("上次买入|从买入|由买入|原买入|原为买入", text)
    ):
        return "unverified"
    if _false_fact(text, values):
        return "contradiction"
    old = {**(previous.get("anchors") or {}), "price": previous.get("price_at_decision")}
    prior = previous["decision"]
    if (
        (current == "avoid" or prior == "buy")
        and re.search("风险(?:明显|有所)?(?:收窄|下降|缓解|减小|降低)", text)
        or (current == "buy" or prior == "avoid")
        and re.search("风险(?:明显|有所)?(?:增加|上升|加大|提高)", text)
    ):
        return "contradiction"
    # 指标名称中的数字不是价格。每个其余数字都必须和它所指的指标、时间一致。
    masked = list(text)
    evidence = 0
    cited_price = set()
    for m in _PATH.finditer(text):
        a, op, b = m.groups()
        a, b = Decimal(a), Decimal(b)
        if not _matches("price", a, old) or not _matches("price", b, values):
            return "unverified"
        if re.search("升|涨", op) and a >= b or re.search("跌|降|落", op) and a <= b:
            return "contradiction"
        masked[m.start() : m.end()] = " " * (m.end() - m.start())
        evidence += 2
    for m in _FACT.finditer("".join(masked)):
        key = _LABELS[m[1].lower()]
        prior_marker = re.search("(上次|前次|此前|上期|先前)(?:的)?$", text[: m.start()])
        if not _matches(key, Decimal(m[2]), old if prior_marker else values):
            return "unverified"
        masked[m.start() : m.end()] = " " * (m.end() - m.start())
        if key == "price":
            cited_price.add("previous" if prior_marker else "current")
        if not prior_marker:
            evidence += 1
    if len(cited_price) == 2:
        old_price, price = old["price"], values["price"]
        if (
            old_price >= price
            and re.search("价格上涨|价格回升|报价上涨|价格上升|价格走高", text)
            or old_price <= price
            and re.search("价格下跌|价格回落|报价下跌|价格下降|价格走低", text)
        ):
            return "contradiction"
        evidence += 1
    if re.search(r"[0-9]", _NUM_KEY.sub("", "".join(masked))) or not evidence:
        return "unverified"
    for m in _CMP.finditer(text):
        a, op, b = m.groups()
        a, b = Decimal(a), Decimal(b)
        valid = a == b if op == "等于" else a < b if op in {"低于", "跌破", "小于", "下穿", "不足"} else a > b
        if not valid:
            return "contradiction"
    if evidence < 2 or not re.search(
        r"低于|高于|小于|大于|等于|回落|上涨|跌|涨|升|降|走弱|增强|不足|改善|上方|下方|之上|之下|突破|弱于|强于|超过",
        text,
    ):
        return "vague"
    return "valid"


# 只判断可明确定位到本次报价和具体均线的陈述。未知条件、假设与历史场景不据此判错。
_PRICE = r"(?:现价|报价|当前价格|当前股价|股价|当前价|最新价|收盘价|价格)"
_AVERAGE = r"(?:ma(?:5|10|20|60)(?!\d)|(?<![\d.])(?:5|10|20|60)日(?:均线|均价|线))"
_CLAIM = re.compile(
    rf"(?P<key>{_PRICE}|{_AVERAGE})(?:值|为|是|报|约为|约|在|:|：|=|的)*[（(]?({_AMOUNT})?(?:元)?[）)]?",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"如果|假如|假设|一旦|若|倘|预计|预期|可能|未来|后续|有望|等待|待确认|需关注|能否|是否|目标|条件|计划|上次|前次|此前|昨日|昨天|前日|前期|过去|去年|曾经|当时|历史|上周|明日|明天|将|尚未|未能|并非|不再|一度|当.+时"
)
_RELATION = re.compile(
    r"(?:仍然?|依然|已经?|明显|略微?|远|尚|处于|位于|运行在|在)*(?P<op>高于|低于|等于|大于|小于|超过|上穿|下穿|跌破|站上|突破|在|比|较|相比|>=|<=|>|<|≥|≤|＝|=)?$"
)


def _rounded(display, actual):
    """按显示小数位容许半个末位的舍入，仅用于自然语言正文。"""
    stated = Decimal(display)
    return abs(stated - Decimal(str(actual))) <= Decimal("0.5").scaleb(stated.as_tuple().exponent)


def _false_fact(text, values, field="change_reason"):
    text = re.sub(r"(?i)(ma(?:5|10|20|60))\s+(?=[0-9])", r"\1:", text)
    text = re.sub(r"\s+", "", text)
    # 限定到具体分句，不能因为其后有假设就放行前面明确的现价错误。
    for sentence in re.split(
        r"[。！？；;\n]|[，,](?=如果|若|假如|后续|本次|目前|今日|现价|当前|明天|明日|未来|预计|可能|有望|昨日|此前|上次|后市|需要|等待|需关注)",
        text,
    ):
        if _UNCERTAIN.search(sentence):
            continue
        last = None
        for match in _CLAIM.finditer(sentence):
            key = _LABELS.get(match["key"].lower(), "price")
            value = values.get(key)
            if value is None:
                last = None
                continue
            if match[2] and not _rounded(match[2], value):
                ai_facts.note(field, "value", key=key, claimed=float(match[2]), actual=value)
                return True
            if last and (last[0] == "price") != (key == "price"):
                gap = sentence[last[2] : match.start()].strip("，,")
                relation = _RELATION.fullmatch(gap)
                if relation:
                    op = relation["op"]
                    tail = sentence[match.end() :]
                    if op in ("比", "较", "相比"):
                        op = (
                            "高于"
                            if tail.startswith(("高", "偏高", "略高", "更高"))
                            else "低于"
                            if tail.startswith(("低", "偏低", "略低", "更低"))
                            else ""
                        )
                    elif not op or op == "在":
                        op = (
                            "高于"
                            if tail.startswith(("上方", "之上"))
                            else "低于"
                            if tail.startswith(("下方", "之下"))
                            else ""
                        )
                    a, b = last[1], value
                    if (
                        op in ("高于", "大于", "超过", "上穿", "站上", "突破", ">")
                        and a <= b
                        or op in ("低于", "小于", "下穿", "跌破", "<")
                        and a >= b
                        or op in ("=", "＝", "等于")
                        and a != b
                        or op in (">=", "≥")
                        and a < b
                        or op in ("<=", "≤")
                        and a > b
                    ):
                        relation_code = (
                            "gt"
                            if op in ("高于", "大于", "超过", "上穿", "站上", "突破", ">")
                            else "ge"
                            if op in (">=", "≥")
                            else "le"
                            if op in ("<=", "≤")
                            else "eq"
                            if op in ("=", "＝", "等于")
                            else "lt"
                        )
                        ai_facts.note(
                            field,
                            "relation",
                            key=last[0],
                            actual=a,
                            relation=relation_code,
                            other_key=key,
                            other_actual=b,
                        )
                        return True
            last = (key, value, match.end())
    return False


def false_transition(text, current):
    """没有方向变动时，仅拦截明确宣称另一方向的陈述，不干预资金证据隔离。"""
    for part in re.split(r"[。！？；;]", re.sub(r"\s+", "", text)):
        if re.search("若|假设|如果|可能|未来|后续|不再考虑|无需|不会|并未|未曾|没有", part):
            continue
        if re.search(
            r"变为|改为|转向|转为|调整为|改判|变成|转至|调整至|下调至|上调至|→|->|由.+到|从.+到", part
        ) and any(_NAMES[match[0].lower()] != current for match in _SIDE.finditer(part)):
            return True
    return False


def validate_facts(d, values):
    for field in ("reasons", "summary", "counterevidence", "risks"):
        raw = getattr(d, field)
        if any(_false_fact(text, values, field) for text in (raw if isinstance(raw, list) else [raw])):
            raise decision.LLMError(f"证据校验失败，{field} 的报价、均线数值或高低关系与行情不符")
