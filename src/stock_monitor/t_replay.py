"""按五分钟收价回放观察区间。只检验可交易性，不把价位穿越计作真实成交。"""

from . import t_market as market


def expense(price, qty):
    # 统一压力测试假设，不代表账户实际税费。
    return max(5.0, market.money(price * qty * 0.001))


def simulate(p, future, qty=200, stance=None, *, confirm=True):
    """观察最多三段。触发或确认后下一段才按该时点报价做可成交性检查，价格向不利方向滑一档。"""
    result = {"state": "no_touch", "net": 0.0, "marked": 0.0}
    if p["low"] is None or stance == "wait":
        return dict(result, state="wait")
    if (
        not future
        or future[-1].minute != 240
        or any(b.minute != p["minute"] + 5 * (i + 1) for i, b in enumerate(future))
    ):
        raise ValueError("未来样本不连续")
    floor, cap = p["limits"]
    for i, b in enumerate(future[:3]):
        if b.minute >= 225 or p["minute"] < 120 < b.minute:
            break
        kind = market.touch(p, b.price)
        if kind == "invalid":
            return dict(result, state="invalid")
        if not kind:
            continue
        first_buy = kind == "dip_buy"
        if stance and first_buy != (stance == "long"):
            continue
        side = 1 if first_buy else -1
        if confirm:
            if b.minute <= 120 < future[i + 1].minute:
                return dict(result, state="break", observed=b.minute)
            if not market.turned(
                p, "long" if first_buy else "reverse", b.price, future[i + 1].price
            ):
                return dict(result, state="no_turn", observed=future[i + 1].minute)
            i += 1
        entry = future[i + 1]
        first = market.money(entry.price + side * 0.01)
        if (
            not p["stop"] < first < p["ceiling"]
            or not floor < entry.price < cap
            or entry.shares <= future[i].shares
        ):
            return dict(result, state="gap", observed=entry.minute)
        goal = p["high"] if first_buy else p["low"]
        fees = expense(first, qty) + expense(goal, qty)
        if market.money((goal - first) * side * qty - fees - 0.01 * qty) <= 0:
            return dict(result, state="friction", observed=entry.minute)
        result.update(
            direction="long" if first_buy else "reverse",
            entry=first,
            entry_minute=entry.minute,
        )
        # 第二笔只在随后观察到目标或风险越界时模拟。无法配对时与持仓不动比较。
        for j, point in enumerate(future[i + 2 : -1], start=i + 2):
            hit = (point.price - goal) * side >= 0
            breach = (
                point.price <= p["stop"] if first_buy else point.price >= p["ceiling"]
            )
            if not hit and not breach:
                continue
            fill = future[j + 1]
            if (
                fill.minute >= 240
                or not floor < fill.price < cap
                or fill.shares <= point.shares
            ):
                continue
            second = market.money(fill.price - side * 0.01)
            buy, sell = (first, second) if first_buy else (second, first)
            net = market.net(buy, sell, qty, expense(buy, qty) + expense(sell, qty))
            return dict(
                result,
                state="target" if hit else "risk",
                exit=second,
                exit_minute=fill.minute,
                net=net,
                marked=net,
            )
        return dict(
            result,
            state="open",
            marked=market.money(
                (future[-1].price - first) * side * qty - expense(first, qty)
            ),
        )
    return result


def replay(day, prior, previous, limits, qty=200, *, confirm=True):
    """一天至多开一次，定价只接收观察时点以前的数据。"""
    market.validate(day, True)
    scans = []
    observed = 0
    for i in range(3, 45, 3):
        if i * 5 < observed:
            continue
        p = market.study(day[i - 1].price, previous, limits, day[:i], prior)
        row = simulate(p, day[i:], qty, confirm=confirm)
        observed = row.get("observed", p["minute"])
        scans.append({"minute": p["minute"], "low": p["low"], "high": p["high"], **row})
        if "entry" in row:
            break
    return scans
