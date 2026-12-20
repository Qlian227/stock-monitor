"""做 T 日内观察、动态更新与到价提醒。真实往返另按用户登记的两笔成交配对。"""

import logging
import math
import threading
import uuid
from datetime import datetime

import httpx

from . import analyzer, monitor, quotes, t_ledger, t_market, t_reason, t_tape
from .datasource import em, history
from .datasource import stock as ds
from .db import dumps, get_db, loads, now, today
from .indicators import indicators_snapshot

log = logging.getLogger(__name__)


def _jobs_slot():
    """LLM 调用段占用全局 llm 资源池（DECISION-13/CB-3，L2C-6）。

    做T计划生成/事件确认不经 jobs.submit（interval/cron 直调），无法走任务的资源排队，
    故在 LLM 调用段细粒度包装信号量：与批量/日循环/精选等分析任务共享同一并发上限；
    池满时阻塞等待。不在整任务上包装的原因：watch_cycle 一轮大部分时间是盯价、
    tplan 逐股拉 K 都不是 LLM，整任务占池会超占并饿死分析类任务。
    """
    from . import jobs

    return jobs.resource_slot("llm")


MINUTE_URL = "https://web.ifzq.gtimg.cn/appstock/app/minute/query"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}

EVENT_LABEL = {
    "dip_buy": "低吸触发",
    "rally_sell": "高抛触发",
    "stop_exit": "止损触发",
    "invalid": "区间失效",
    "paired": "配对价差达到门槛",
    "turn": "价格回到区间",
    "observe_low": "下沿观察",
    "observe_high": "上沿观察",
}


def tc_symbol(symbol: str) -> str:
    code, prefix = ds.normalize_symbol(symbol)
    return f"{prefix}{code}"


def minute_summary(symbol: str, trade_date: str | None = None) -> dict | None:
    """当日分时摘要（腾讯 minute/query）。非当日/失败/无成交返回 None，调用方降级。

    返回 {date, vwap, high, low, last, cum_volume(手), cum_amount(元), source}。
    """
    tc = tc_symbol(symbol)
    try:
        r = httpx.get(MINUTE_URL, params={"code": tc}, headers=HEADERS, timeout=4)
        r.raise_for_status()
        node = r.json()["data"][tc]["data"]
        rows, date = node["data"], node["date"]
    except Exception as e:
        log.warning("腾讯分时获取失败 %s: %s", symbol, e)
        return None
    if trade_date and date != trade_date.replace("-", ""):
        return None  # 非当日分时（节假日/盘前），不用旧数据冒充当日
    try:
        prices = [float(row.split()[1]) for row in rows]
        cum_vol, cum_amt = float(rows[-1].split()[2]), float(rows[-1].split()[3])
    except (IndexError, ValueError) as e:
        log.warning("腾讯分时格式异常 %s: %s", symbol, e)
        return None
    if cum_vol <= 0:
        return None
    return {
        "date": date,
        "vwap": round(cum_amt / (cum_vol * 100), 2),  # 量(手)→股
        "high": max(prices),
        "low": min(prices),
        "last": prices[-1],
        "cum_volume": cum_vol,
        "cum_amount": cum_amt,
        "source": "tencent_minute",
    }


def day_context(symbol: str, trade_date: str | None = None) -> dict | None:
    """腾讯分时不可用时使用东财逐分钟成交。只采纳目标交易日的数据。"""
    summary = minute_summary(symbol, trade_date)
    if summary:
        return summary
    try:
        secid = em.secid_of(symbol)
        data = em._get(
            "/api/qt/stock/trends2/get",
            {
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "ndays": 1,
                "iscr": 0,
            },
            tries=1,
            timeout=4,
        )["data"]
        if f"{data['market']}.{data['code']}" != secid:
            return None
        bars = [line.split(",") for line in data["trends"]]
        day = bars[-1][0][:10].replace("-", "")
        if trade_date and day != trade_date.replace("-", ""):
            return None
        if any(r[0][:10].replace("-", "") != day for r in bars):
            return None
        # 东财分钟量额是增量，腾讯为累计值。均价用东财自己的均价字段，避免整手舍入误差。
        volume = sum(float(r[5]) for r in bars)
        vwap = float(bars[-1][7])
        if volume <= 0 or vwap <= 0:
            return None
        return {
            "date": day,
            "vwap": round(vwap, 2),
            "last": float(bars[-1][2]),
            "high": max(float(r[3]) for r in bars),
            "low": min(float(r[4]) for r in bars),
            "cum_volume": volume,
            "cum_amount": sum(float(r[6]) for r in bars),
            "source": "em_minute",
        }
    except Exception as exc:
        log.warning("东财分时失败 %s: %s", symbol, exc)
        return None


def build_plan(
    symbol,
    cost,
    quantity,
    prev_close,
    atr_pct,
    prev_amplitude=None,
    anchor=None,
    *,
    tape,
):
    """仅保留持仓快照用于并发校验和降本换算；定价函数无账户参数。"""
    market = t_market.study(anchor, prev_close, *tape)
    return dict(
        market,
        symbol=symbol,
        cost=cost,
        quantity=quantity,
        version=2,
        atr_pct=atr_pct,
        atr_source="indicators",
        prev_amplitude=prev_amplitude,
        llm_review=None,
    )


def _price(value):
    return t_market.positive(value)


def review_plan(plan):
    cfg = analyzer.llm_config()
    if not cfg["api_key"]:
        return plan
    try:
        review = t_reason.review(cfg, plan, _jobs_slot)
    except Exception as exc:
        log.warning("做T条件推演或复核拒绝 %s %s", plan["symbol"], type(exc).__name__)
        raise PlanUnavailable("AI 推演或独立证据复核未通过，未启用新提醒。") from exc
    return dict(plan, llm_review=review)


class PlanUnavailable(ValueError):
    """仅含可向用户显示的固定诊断。"""


_plan_locks = [threading.Lock() for _ in range(32)]


def _holding(conn, symbol):
    row = conn.execute(
        "SELECT cost_price,quantity FROM watchlist WHERE symbol=?", (symbol,)
    ).fetchone()
    if row and _price(row["quantity"]):
        return tuple(row)
    return None


def _matches(position, plan):
    return (
        plan.get("version") == 2
        and position is not None
        and position == (plan.get("cost"), plan.get("quantity"))
    )


def current_plan(symbol):
    stored = get_plan(symbol)
    if stored:
        with get_db() as conn:
            if _matches(_holding(conn, symbol), stored["plan"]):
                return stored
    return None


def _bucket(when):
    return t_tape.elapsed(when.strftime("%H%M")) // 5


def _fresh(plan, when):
    old = datetime.fromisoformat(plan["quoted"]).replace(tzinfo=monitor.CN)
    return (
        old.date() == when.date()
        and old <= when
        and _bucket(when) == _bucket(old)
        and (old.hour >= 13) == (when.hour >= 13)
        and (old.hour >= 15) == (when.hour >= 15)
        and (
            plan["price_basis"] != "集合竞价报价" or when.hour == 9 and when.minute < 30
        )
    )


def outdated(p, when):
    issued = datetime.fromisoformat(p["quoted"]).replace(tzinfo=monitor.CN)
    return (
        _bucket(when) - _bucket(issued) > 3
        or (issued.hour >= 13) != (when.hour >= 13)
        or issued.date() != when.date()
    )


def generate_plan(symbol: str, *, automatic=False) -> dict | None:
    """同一采样窗口共享结果。后台先做本地重估，仅在可交易结构出现实质变化时重新研判。"""
    with _plan_locks[hash(symbol) % len(_plan_locks)]:
        existing = current_plan(symbol)
        if existing and existing["status"] not in ("invalid", "settled", "unverified"):
            plan = existing["plan"]
            if _fresh(plan, ds._now()) and (automatic or not plan.get("local_only")):
                return plan
        try:
            return _generate(symbol, existing, automatic)
        except PlanUnavailable:
            # 新证据不可用时禁止旧条件继续产生提示；用户登记的在途配对独立保留。
            if existing:
                with get_db() as db:
                    db.execute(
                        """UPDATE intraday_plans SET status='unverified'
                        WHERE id=? AND plan_json=? AND status IN ('active','touched','confirmed')""",
                        (existing["id"], dumps(existing["plan"])),
                    )
            raise


def _reserve(symbol, day, minute, afternoon=None):
    if afternoon is None:
        afternoon = minute > 120
    # 调用前占位，拒绝/超时也计入当日预算，避免相同窗口反复消耗。
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            "SELECT minute FROM t_auto_reviews WHERE symbol=? AND trade_date=?",
            (symbol, day),
        ).fetchall()
        if len(rows) >= 2 or any((r[0] > 120) == afternoon for r in rows):
            return 0
        db.execute(
            "INSERT INTO t_auto_reviews VALUES(?,?,?)",
            (symbol, day, max(minute, 121) if afternoon else minute),
        )
        return len(rows) + 1


def _generate(symbol, existing=None, automatic=False):
    with get_db() as conn:
        position = _holding(conn, symbol)
        revision = conn.execute(
            "SELECT max(id),count(net) FROM t_rounds WHERE symbol=? AND trade_date=?",
            (symbol, today()),
        ).fetchone()
    if not position:
        return None
    if not symbol.startswith(("00", "30", "60", "68")):
        raise PlanUnavailable("做 T 暂仅支持可核对分时及价格边界的沪深 A 股。")
    day = today()
    try:
        spot = ds.fetch_spot(symbol, for_plan=True)
    except Exception as exc:
        raise PlanUnavailable("未取得可核验的今日报价和昨收，未调用模型。") from exc
    basis = ds.plan_basis(symbol, spot, ds._now())
    when = datetime.fromtimestamp(spot["quote_time"], monitor.CN)
    if not basis or when.date().isoformat() != day:
        raise PlanUnavailable("报价时间或证券不符，未生成做T计划。")
    quoted = when.strftime("%Y-%m-%d %H:%M:%S")
    prev = spot["prev_close"]
    prior = existing["plan"] if existing else {}
    auto_count = prior.get("auto_count", 0)
    p = dict(
        symbol=symbol,
        cost=position[0],
        quantity=position[1],
        version=2,
        anchor=spot["price"],
        prev_close=prev,
        low=None,
        high=None,
        stop=None,
        ceiling=None,
        llm_review=None,
        facts={},
        reason="",
        limits=None,
    )
    if _bucket(when) < 3:
        p["reason"] = "等待至少三段完整五分钟数据，最早 09:45 研判"
    else:
        try:
            bars = ds.fetch_daily(symbol)
            closed = bars[bars["date"] < day].copy()
            latest = max((d for d in history.closed_days() if d < day), default="")
            if (
                len(closed) < 10
                or closed.iloc[-1]["date"] < latest
                or closed["date"].duplicated().any()
                or not closed["date"].is_monotonic_increasing
                or abs(float(closed.iloc[-1]["close"]) - prev) > 0.005
                or not all(
                    _price(float(v))
                    for col in ("low", "high", "close", "volume")
                    for v in closed[col].tail(15)
                )
                or (closed["low"] > closed["close"]).any()
                or (closed["high"] < closed["close"]).any()
            ):
                raise ValueError("日线不一致")
            atr = indicators_snapshot(closed)["atr_pct"]
            if not _price(atr):
                raise ValueError("波动率不可用")
            last = closed.iloc[-1]
            amplitude = round(
                100 * float(last.high - last.low) / float(closed.iloc[-2].close), 2
            )
        except Exception as exc:
            raise PlanUnavailable("日线不足或昨收无法核对，未调用模型。") from exc
        try:
            tape, source, dates = t_tape.load(symbol, spot, quoted, closed)
            p = build_plan(
                symbol, *position, prev, atr, amplitude, anchor=spot["price"], tape=tape
            )
        except Exception as exc:
            log.warning("分时核验失败 %s %s", symbol, type(exc).__name__)
            raise PlanUnavailable(
                "缺少与报价、日线及涨跌停匹配的完整分时，暂不提供价位。"
            ) from exc
        tm = p["minute"] + (570 if p["minute"] <= 120 else 660)
        p.update(
            tape_source=source,
            prior_dates=dates,
            sample_time=f"{tm // 60:02}:{tm % 60:02}",
            bars_through=str(last.date),
        )
        p["facts"].update(t_tape.backdrop(symbol, spot["quote_time"]))
        p["facts"]["daily"] = (
            f"日线截至 {last.date}，ATR14 为 {atr:g}%，上一交易日振幅 {amplitude:g}%"
        )
    p.update(
        quote_source=spot["source"],
        quoted=quoted,
        price_basis=basis,
        revision=uuid.uuid4().hex,
    )
    p["advice_text"] = f"{spot['source']} · {quoted} {basis}。"
    pending = t_ledger.pending(symbol, day)
    state = "observing"
    configured = bool(analyzer.llm_config()["api_key"])
    if pending:
        state = (
            "notified" if existing and existing["status"] == "notified" else "pending"
        )
    elif p["facts"]:
        if automatic and (p["low"] is None or auto_count >= 2):
            # 控制后台开销。只做规则观察，不沿用旧判断，不把规则结果发布成 AI 结论。
            p["local_only"] = True
        else:
            if automatic and configured:
                reserved = _reserve(symbol, day, p["minute"], when.hour >= 13)
                if reserved:
                    auto_count = reserved
                    p = review_plan(p)
                else:
                    p["local_only"] = True
            else:
                p = review_plan(p)
        if p["llm_review"]:
            state = "active" if p["llm_review"]["suitable"] else "unsuitable"
        elif p["low"] is not None and not configured:
            state = "active"
    p["auto_count"] = auto_count
    current = ds._now()
    if basis == "收盘报价" or current.hour >= 15:
        state = "expired"
    elif state == "active" and not ds.plan_basis(symbol, spot, current):
        raise PlanUnavailable("研判完成时行情已过期，未启用提醒。")
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute(
            "SELECT max(id),count(net) FROM t_rounds WHERE symbol=? AND trade_date=?",
            (symbol, day),
        ).fetchone()
        if (
            day != today()
            or position != _holding(db, symbol)
            or tuple(latest) != tuple(revision)
        ):
            raise PlanUnavailable("生成期间日期、成交或持仓发生变化，本次计划未启用。")
        db.execute(
            """INSERT INTO intraday_plans (symbol,trade_date,plan_json,status,created_at)
                      VALUES(?,?,?,?,?) ON CONFLICT(symbol,trade_date) DO UPDATE SET
                      plan_json=excluded.plan_json,status=excluded.status,created_at=excluded.created_at""",
            (symbol, day, dumps(p), state, now()),
        )
    return p


def get_plan(symbol: str, trade_date: str | None = None) -> dict | None:
    """当日计划行（plan_json 已解析为 plan 字段）。"""
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM intraday_plans WHERE symbol = ? AND trade_date = ?",
            (symbol, trade_date or today()),
        ).fetchone()
    if row is None:
        return None
    out = dict(row)
    out["plan"] = loads(out.pop("plan_json"))
    return out


def active_plans(trade_date: str | None = None) -> list[dict]:
    """当日全部 active 计划（plan_json 已解析）。"""
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM intraday_plans WHERE trade_date = ? AND status = 'active'",
            ((trade_date or today()),),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["plan"] = loads(item.pop("plan_json"))
        out.append(item)
    return out


def watch_price(symbol, plan, price, fired_types=None):
    kind = t_market.touch(plan, price)
    if not kind or kind in (fired_types or set()):
        return None
    if kind == "invalid":
        threshold = plan["stop"] if price <= plan["stop"] else plan["ceiling"]
    else:
        side = (plan.get("llm_review") or {}).get("stance")
        if side and (side, kind) not in (
            ("long", "dip_buy"),
            ("reverse", "rally_sell"),
        ):
            return None
        threshold = plan["low" if kind == "dip_buy" else "high"]
    return dict(
        symbol=symbol, event_type=kind, trigger_price=threshold, actual_price=price
    )


def _save_touch(row, event, next_state, expected_round=None):
    # 状态和提醒一起提交，防止两个刷新线程、人工成交与过期计划相互覆盖。
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        live = db.execute(
            "SELECT status,plan_json FROM intraday_plans WHERE id=? AND trade_date=?",
            (row["id"], today()),
        ).fetchone()
        if (
            not live
            or live["status"] != row["status"]
            or loads(live["plan_json"])["revision"] != row["plan"]["revision"]
            or not _matches(_holding(db, row["symbol"]), row["plan"])
        ):
            return False
        if expected_round is not None:
            last = db.execute(
                "SELECT id FROM t_rounds WHERE symbol=? AND trade_date=? AND net IS NULL",
                (row["symbol"], today()),
            ).fetchone()
            if not last or last[0] != expected_round:
                return False
        db.execute(
            """INSERT INTO intraday_events(plan_id,symbol,event_type,trigger_price,actual_price,
                    llm_confirmed,advice_text,created_at) VALUES(?,?,?,?,?,NULL,?,?)""",
            (
                row["id"],
                row["symbol"],
                event["event_type"],
                event["trigger_price"],
                event["actual_price"],
                event["advice_text"],
                now(),
            ),
        )
        db.execute(
            "UPDATE intraday_plans SET status=? WHERE id=?", (next_state, row["id"])
        )
    return True


def _watch(row, q, when):
    p, s = row["plan"], row["symbol"]
    if (
        not q
        or not monitor.is_fresh(q, when)
        or q.get("code", s) != s
        or q.get("volume") == 0
    ):
        return
    px = q["price"]
    stamp = datetime.fromtimestamp(q["quote_time"], monitor.CN)
    issued = datetime.fromisoformat(p["quoted"]).replace(tzinfo=monitor.CN)
    if (
        stamp < issued
        or stamp.date() != issued.date()
        or p["limits"]
        and not p["limits"][0] <= px <= p["limits"][1]
    ):
        return
    if row["status"] == "pending":
        r = t_ledger.pending(s, today())
        if not r or stamp.strftime("%Y-%m-%d %H:%M:%S") <= r["opened"]:
            return
        target = t_ledger.target(r)
        sell = r["side"] == "buy"
        if not target or (px < target if sell else px > target):
            return
        event = dict(
            symbol=s,
            event_type="paired",
            trigger_price=target,
            actual_price=px,
            advice_text="已达到登记首笔对应的预估净差为正门槛，第二笔费用以实际成交为准。未确认成交。",
        )
        return event if _save_touch(row, event, "notified", r["id"]) else None
    if row["status"] == "notified" or _bucket(stamp) < 3:
        return
    age = _bucket(stamp) - _bucket(issued)
    if row["status"] == "touched":
        with get_db() as db:
            hit = db.execute(
                "SELECT * FROM intraday_events WHERE plan_id=? ORDER BY id DESC LIMIT 1",
                (row["id"],),
            ).fetchone()
        if hit and hit["event_type"] in ("observe_low", "observe_high"):
            tick = datetime.fromisoformat(hit["created_at"]).replace(tzinfo=monitor.CN)
            if _bucket(stamp) <= _bucket(tick):
                return
            side = "long" if hit["event_type"] == "observe_low" else "reverse"
            if (
                (stamp.hour >= 13) == (tick.hour >= 13)
                and _bucket(stamp) - _bucket(tick) == 1
                and _bucket(stamp) < 46
                and t_market.turned(p, side, hit["actual_price"], px)
            ):
                event = dict(
                    symbol=s,
                    event_type="turn",
                    trigger_price=hit["trigger_price"],
                    actual_price=px,
                    advice_text="触及后已重新进入观察区间。只核对价格路径，未确认可执行性或实际成交。",
                )
                return event if _save_touch(row, event, "confirmed") else None
    if (
        row["status"] == "active"
        and age <= 3
        and _bucket(stamp) < 45
        and (stamp.hour >= 13) == (issued.hour >= 13)
    ):
        event = watch_price(s, p, px)
        if event:
            invalid = event["event_type"] == "invalid"
            if not invalid:
                event["event_type"] = (
                    "observe_low"
                    if event["event_type"] == "dip_buy"
                    else "observe_high"
                )
            event["advice_text"] = (
                "行情已越过本次研究边界，原区间失效。"
                if invalid
                else "首次触及，等待下一段价格回到区间。未确认成交，请核对旧仓、费用和反向风险。"
            )
            return (
                event
                if _save_touch(row, event, "invalid" if invalid else "touched")
                else None
            )
    # 同日的等待判断也会重新评估。首笔触价仅做观察，不能假设已经成交。
    changed = abs(px / p["anchor"] - 1) >= 0.006 or (stamp.hour >= 13) != (
        issued.hour >= 13
    )
    if (
        (stamp.hour >= 13) != (issued.hour >= 13)
        or age >= 3
        or (
            age >= 1
            and (
                changed
                or row["status"] in ("invalid", "touched", "settled", "observing")
            )
        )
        or (not p.get("facts") and _bucket(stamp) >= 3)
        or (age >= 1 and _bucket(stamp) >= 45 and p.get("low"))
    ):
        generate_plan(s, automatic=True)


def watch_cycle(spot_map=None, *, now_cn=None):
    when = now_cn or datetime.now(monitor.CN)
    if not monitor.in_window(when, grace=0) or when.strftime("%H%M") >= "1457":
        return []
    with get_db() as db:
        rows = []
        for r in db.execute(
            "SELECT * FROM intraday_plans WHERE trade_date=? AND status!='expired'",
            (today(),),
        ):
            p = loads(r["plan_json"])
            if _matches(_holding(db, r["symbol"]), p):
                rows.append(dict(r, plan=p))
    if not rows:
        return []
    if spot_map is None:
        spot_map = quotes.current(sorted(r["symbol"] for r in rows))
    out = []
    for row in rows:
        try:
            event = _watch(row, spot_map.get(row["symbol"]), when)
            if event:
                out.append(dict(event, plan_id=row["id"], llm_confirmed=None))
        except Exception as exc:
            log.warning("做T动态复核暂不可用 %s %s", row["symbol"], type(exc).__name__)
    return out


def expire_plans(trade_date: str | None = None) -> int:
    """收盘后（15:05）：当日计划全部标 expired，停止盯价。"""
    with get_db() as db:
        cur = db.execute(
            "UPDATE intraday_plans SET status = 'expired' WHERE trade_date = ? AND status != 'expired'",
            ((trade_date or today()),),
        )
        return cur.rowcount


def today_events() -> list[dict]:
    """今日触发的做T事件（看板提醒条 / GET /intraday/events 轮询）。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT e.id, e.symbol, e.event_type, e.trigger_price, e.actual_price,
                      e.llm_confirmed, e.advice_text, e.created_at, p.status AS plan_status
               FROM intraday_events e JOIN intraday_plans p ON p.id = e.plan_id
               WHERE e.created_at >= ? ORDER BY e.id DESC""",
            (today(),),
        ).fetchall()
    return [dict(r) for r in rows]


def event_rows(limit: int = 50) -> list[dict]:
    """做T事件联计划（复盘页列表）。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT e.id, e.plan_id, e.symbol, e.event_type, e.trigger_price, e.actual_price,
                      e.llm_confirmed, e.advice_text, e.created_at, p.trade_date, o.day, o.direction_pct
               FROM intraday_events e JOIN intraday_plans p ON p.id = e.plan_id
               LEFT JOIN intraday_outcomes o ON o.event_id = e.id
               WHERE e.event_type IN ('dip_buy','rally_sell','stop_exit') ORDER BY e.id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def evaluate_events_t1() -> int:
    """事件实际报价至下一交易日收盘，吸纳按正向，卖出与止损按反向。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT e.id, e.symbol, e.event_type, e.actual_price, substr(e.created_at,1,10) AS day
               FROM intraday_events e LEFT JOIN intraday_outcomes o ON e.id=o.event_id
               WHERE o.event_id IS NULL AND e.actual_price>0 AND e.event_type IN ('dip_buy','rally_sell','stop_exit')"""
        ).fetchall()
    if not rows:
        return 0
    calendar = history.closed_days()
    following = dict(zip(calendar, calendar[1:]))
    if not any(r["day"] in following for r in rows):
        return 0
    try:
        panel = history.panel()
    except (history.HistoryUnavailable, OSError):
        return 0
    stocks = {s: i for i, s in enumerate(panel.symbols)}
    positions = {d: j for j, d in enumerate(panel.dates)}
    outcomes = []
    for row in rows:
        actual = row["actual_price"]
        next_day = following.get(row["day"])
        j = positions.get(row["day"])
        i = stocks.get(row["symbol"])
        sign = {"dip_buy": 1, "rally_sell": -1, "stop_exit": -1}.get(row["event_type"])
        if (
            i is None
            or j is None
            or positions.get(next_day) != j + 1
            or not sign
            or not _price(actual)
        ):
            continue
        start, reference, close = (
            panel.close[i, j],
            panel.previous[i, j + 1],
            panel.close[i, j + 1],
        )
        if not all(
            _price(float(v))
            for v in (
                start,
                reference,
                close,
                panel.volume[i, j],
                panel.volume[i, j + 1],
            )
        ):
            continue
        value = (
            sign * (float(start) / actual * float(close) / float(reference) - 1) * 100
        )
        if math.isfinite(value):
            outcomes.append((row["id"], next_day, round(value, 6)))
    with get_db() as db:
        return db.executemany(
            "INSERT INTO intraday_outcomes(event_id, day, direction_pct) VALUES (?,?,?) ON CONFLICT(event_id) DO NOTHING",
            outcomes,
        ).rowcount


def t1_stats() -> dict:
    """事件方向统计，至下一交易日收盘同向变动超过 0.5% 计有效。"""
    with get_db() as db:
        n_total = db.execute(
            "SELECT COUNT(*) AS n FROM intraday_events WHERE event_type IN ('dip_buy','rally_sell','stop_exit')"
        ).fetchone()["n"]
        rows = db.execute(
            "SELECT direction_pct FROM intraday_outcomes o JOIN intraday_events e ON e.id=o.event_id"
        ).fetchall()
    hit = sum(1 for r in rows if (r["direction_pct"] or 0) > 0.5)
    return {
        "n_events": n_total,
        "n_evaluated": len(rows),
        "n_effective": hit,
        "hit_rate": round(hit / len(rows) * 100, 1) if rows else None,
    }
