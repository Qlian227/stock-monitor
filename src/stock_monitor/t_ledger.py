"""个人手动登记的日内往返。行情、提醒和模型均无权创建成交。"""

import math
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from .db import get_db, loads, now, today
from .t_market import money, net


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(raw, maximum, allow_zero=True):
    _check(type(raw) in (float, int, str), "请填写数值")
    try:
        v = float(raw)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("请填写有效数值") from None
    _check(
        math.isfinite(v)
        and 0 <= v <= maximum
        and (allow_zero or v > 0)
        and money(v) == v,
        "数值越界或超过两位小数",
    )
    return v


def _check_quantity(symbol, qty):
    _check(
        type(qty) is int
        and 0 < qty <= 10**10
        and (qty >= 200 if symbol.startswith("68") else qty % 100 == 0),
        "请核对配对数量与交易单位",
    )


def preview(p, qty, sellable, cash, fees, slip):
    _check_quantity(p["symbol"], qty)
    with get_db() as db:
        used = db.execute(
            "SELECT coalesce(sum(qty),0) FROM t_rounds WHERE symbol=? AND trade_date=?",
            (p["symbol"], today()),
        ).fetchone()[0]
        pos = db.execute(
            "SELECT entry_date FROM watchlist WHERE symbol=?", (p["symbol"],)
        ).fetchone()
    _check(pos and (pos[0] or "") < today(), "缺少可核实的旧仓")
    _check(
        type(sellable) is int and 0 < qty <= sellable <= p["quantity"] - used,
        "请核对可卖旧仓和总股数",
    )
    cash = _number(cash, 1e12)
    fees = _number(fees, 1e8)
    slip = _number(slip, 1e8)
    _check(p.get("low") is not None, "当前没有可核对的双边价差")
    expense = money(fees + slip)
    value = net(p["low"], p["high"], qty, expense)
    return dict(
        qty=qty,
        net=value,
        improvement=round(value / p["quantity"], 5),
        enough=cash >= money(qty * p["low"] + expense),
        expense=expense,
    )


def records(symbol=None, day=None, limit=40):
    with get_db() as db:
        where = " WHERE symbol=? AND trade_date=?" if symbol else ""
        args = (symbol, day or today(), limit) if symbol else (limit,)
        rows = db.execute(
            "SELECT * FROM t_rounds" + where + " ORDER BY id DESC LIMIT ?", args
        ).fetchall()
    return [dict(r) for r in rows]


def pending(symbol, day):
    rows = records(symbol, day, 1)
    return rows[0] if rows and rows[0]["net"] is None else None


def target(row):
    """保留第一笔已实际支付费用，只对未成交部分用估计费用。"""
    direction = 1 if row["side"] == "buy" else -1
    cost = Decimal(str(row["fee1"])) + Decimal(str(row["estimate2"]))
    raw = Decimal(str(row["price1"])) + direction * cost / row["qty"]
    rounding = ROUND_FLOOR if direction > 0 else ROUND_CEILING
    level = money(
        raw.quantize(Decimal(".01"), rounding=rounding) + direction * Decimal(".01")
    )
    return level if row["floor"] <= level <= row["cap"] else None


def detail(symbol):
    rows = records(symbol, limit=8)
    for r in rows:
        if r["net"] is None:
            r["target"] = target(r)
    return rows


def record(symbol, token, version, side, qty, price, fee, estimate2=0, sellable=0):
    """乐观版本防止重复提交和跨日配对。一单为一个等量往返，明细按券商成交均价汇总。"""
    price = _number(price, 1e7, False)
    fee = _number(fee, 1e8)
    day = today()
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        plan = db.execute(
            "SELECT * FROM intraday_plans WHERE symbol=? AND trade_date=?",
            (symbol, day),
        ).fetchone()
        _check(plan is not None, "请先获取今日行情")
        p = loads(plan["plan_json"])
        _check(
            p.get("revision") == token and p.get("version") == 2 and p.get("limits"),
            "计划已变化，请刷新",
        )
        last = db.execute(
            "SELECT * FROM t_rounds WHERE symbol=? AND trade_date=? ORDER BY id DESC LIMIT 1",
            (symbol, day),
        ).fetchone()
        _check(version == (last["id"] if last else 0), "重复提交或成交记录已更新")
        _check(p["limits"][0] <= price <= p["limits"][1], "成交价超出当日价格边界")
        _check(side in ("buy", "sell"), "交易方向无效")
        _check_quantity(symbol, qty)
        _check(fee < price * qty, "费用不得高于成交额")
        if last and last["net"] is None:
            _check(last["qty"] == qty and last["side"] != side, "须反向等量配对")
            buy, sell = (
                (last["price1"], price) if side == "sell" else (price, last["price1"])
            )
            value = net(buy, sell, qty, money(last["fee1"] + fee))
            db.execute(
                "UPDATE t_rounds SET price2=?,fee2=?,closed=?,net=?,improvement=? WHERE id=?",
                (price, fee, now(), value, round(value / last["total"], 6), last["id"]),
            )
        else:
            position = db.execute(
                "SELECT quantity,entry_date FROM watchlist WHERE symbol=?", (symbol,)
            ).fetchone()
            _check(
                position
                and position["quantity"] == p["quantity"]
                and (position["entry_date"] or "") < day,
                "底仓已变动或当日新增，请核对旧仓",
            )
            used = db.execute(
                "SELECT coalesce(sum(qty),0) FROM t_rounds WHERE symbol=? AND trade_date=?",
                (symbol, day),
            ).fetchone()[0]
            _check(
                qty <= sellable <= p["quantity"] - used,
                "请核对可卖旧仓，已用数量不可重复使用",
            )
            estimate2 = _number(estimate2, 1e8)
            db.execute(
                """INSERT INTO t_rounds(symbol,trade_date,side,qty,total,price1,fee1,estimate2,
                           opened,floor,cap,revision) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    symbol,
                    day,
                    side,
                    qty,
                    p["quantity"],
                    price,
                    fee,
                    estimate2,
                    now(),
                    *p["limits"],
                    token,
                ),
            )
        # 成交后，已有首笔观察不再有效。下一次研究独立获取市场条件。
        db.execute(
            "UPDATE intraday_plans SET status=? WHERE id=?",
            ("settled" if last and last["net"] is None else "pending", plan["id"]),
        )


def summary():
    with get_db() as db:
        return dict(
            db.execute(
                """SELECT count(*) AS total, count(net) AS done,
               coalesce(sum(net>0),0) AS wins, round(coalesce(sum(net),0),2) AS total_net,
               coalesce(sum(net IS NULL AND trade_date<?),0) AS incomplete
               FROM t_rounds""",
                (today(),),
            ).fetchone()
        )
