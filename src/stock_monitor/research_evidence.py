"""从本次快照生成可选命题。ID 指向完整口径，数值、比较符、日期和主体不接受模型输入。"""

from dataclasses import dataclass
from decimal import Decimal

from . import ai_facts, flow_checks, flow_sources
from .decision import LLMError


@dataclass(frozen=True)
class Claim:
    keys: tuple[str, ...]
    text: str
    relation: str = ""
    previous_price: float | None = None
    day: str = ""  # 原子量或比较左项的观测日，深度研判重建时从凭据取值


def _amount(item):
    value = Decimal(str(item["value"]))
    if not value:
        return "0元"
    precision = item.get("precision", 1)
    if precision >= 100000:
        places = 8 - (len(str(precision)) - 1)
        return f"{value / 100000000:+.{places}f}亿元"
    return f"{value:+f}元"


def flow_claim(key, item):
    value = item["value"]
    sign = "pos" if value > 0 else "neg" if value < 0 else "zero"
    label = "个股当日主力净额" if key == "main_net_yuan" else item["label"]
    return key + "_" + sign, Claim(
        (key,), f"{item['day']} {label} {_amount(item)}", sign
    )


def _comparison(left, right):
    return (
        ("gt", "高于")
        if left > right
        else ("lt", "低于")
        if left < right
        else ("eq", "等于")
    )


def build(snapshot, values):
    stock = snapshot["stock"]
    items = ai_facts.catalog(snapshot, values)
    if "price" not in items:
        raise LLMError("证据不足，缺少可核验的报价日期")
    price = items["price"]
    day = price["day"]
    if any(
        spot
        and (
            spot.get("code") not in (None, "", stock["symbol"])
            or spot.get("symbol") not in (None, "", stock["symbol"])
        )
        for spot in (stock.get("spot"), stock.get("indicators"))
    ):
        raise LLMError("证据校验失败，行情证券代码不一致")
    board = stock.get("board_today") or {}
    if board.get("level") == "concept" or (
        board.get("name")
        and stock.get("industry")
        and flow_sources.base_name(board["name"])
        != flow_sources.base_name(stock["industry"])
    ):
        items.pop("board_pct", None)
        items.pop("industry_net", None)
    current = "main_" + day.replace("-", "")
    # 最后一行不能单独为主力数据背书。逐日目录已排除重复、外股和日历不符的记录。
    if (
        "main_net_yuan" in items
        and items.get(current, {}).get("value") != items["main_net_yuan"]["value"]
    ):
        items.pop("main_net_yuan")
    claims = {"price": Claim(("price",), f"{day} 现价 {price['value']}元")}
    for key, item in items.items():
        if key == "price" or (key == current and "main_net_yuan" in items):
            continue
        if key not in ai_facts.LABELS or key == "main_net_yuan":
            ident, claim = flow_claim(key, item)
            claims[ident] = claim
            continue
        text = f"{item['day']} {item['label']} {item['value']}{item['unit']}"
        claims[key] = Claim((key,), text)
        if key in ("ma5", "ma10", "ma20", "ma60"):
            relation, label = _comparison(price["value"], item["value"])
            right = text.removeprefix(day + " ")
            claims[f"price_{relation}_{key}"] = Claim(
                ("price", key), f"{claims['price'].text} {label} {right}", relation
            )
    prior = (snapshot.get("previous") or {}).get("price_at_decision")
    if ai_facts.finite(prior) and prior > 0 and prior != price["value"]:
        relation, label = _comparison(price["value"], prior)
        claims[f"price_{relation}_previous"] = Claim(
            ("price",),
            f"{claims['price'].text} {label} 上次同策略报价 {prior}元",
            relation,
            prior,
        )
    days = flow_checks.Evidence(stock).days
    streak = []
    for date in reversed(days):
        key = "main_" + date.replace("-", "")
        amount = items.get(key, {}).get("value")
        if not amount or (streak and amount * items[streak[0]]["value"] <= 0):
            break
        streak.append(key)
    if len(streak) > 1:
        side = "pos" if items[streak[0]]["value"] > 0 else "neg"
        direction = "净流入" if side == "pos" else "净流出"
        claims[f"main_streak_{len(streak)}_{side}"] = Claim(
            tuple(reversed(streak)),
            f"{items[streak[-1]]['day']} 至 {day} 个股主力连续 {len(streak)} 个交易日{direction}",
            side,
        )
    return items, claims


def prompt(claims):
    return (
        "【本次可选证据 ID】冒号后是程序生成的完整事实，只提交左侧 ID。\n"
        + "\n".join(f"{key}: {claim.text}" for key, claim in claims.items())
    )


def describe(evidence):
    """同日项目共用日期，跨日或跨报告期保留各自的时间。"""
    first = evidence[0].text
    rest = []
    for fact in evidence[1:]:
        text = fact.text
        if " 至 " not in first and " 至 " not in text:
            text = text.removeprefix(first[:11])
        rest.append(text)
    return "，".join([first, *rest])
