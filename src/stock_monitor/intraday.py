"""做T 盘中模块：当日计划（低吸/高抛/止损价位）→ 盘中规则盯价 → 事件触发（可选 LLM 确认）→ T+1 复盘。

术语铁律：A 股个股 T+1，做T = 用已有底仓当日进出（低位买新、高位卖等量旧仓，或反向
先卖后接）。本模块只产生建议与提醒，不接券商、不下真单。

数据源探测结论（2026-09-12 实测）：
- 腾讯 minute/query 分时接口可用：逐分钟「时间 价格 累计量(手) 累计额(元)」+ 数据日期，
  累计额/累计量即精确分时 VWAP；fqkline 的 minute/m5 param 返回 bad params，不可用。
- 腾讯不可用时使用有日期的东财分时，禁止把前一交易日的收盘快照当成当日成交。
"""
import json
import logging
import math
from datetime import datetime

import httpx

from . import analyzer, monitor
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

DEFAULT_ATR_PCT = 2.5
ATR_CAP_PCT = 3.0  # 做T区间计算的 ATR 封顶：高波动股按原公式会给出当日不可触发的价位（实测 600206 ATR 7.7% → 低吸-7.7%）
EVENT_LABEL = {"dip_buy": "低吸触发", "rally_sell": "高抛触发", "stop_exit": "止损触发"}

CONFIRM_SYSTEM = (
    "你是A股做T盯盘助手。做T = 用已有底仓当日进出：低位买新、高位卖等量旧仓（或反向先卖后接）。"
    "根据当日分时与量能，判断当下执行触发的做T动作是否合适（假拉升/假破位应证伪）。"
    '只输出 JSON：{"confirmed": true, "reason": "一句话理由"}，confirmed 为 false 即证伪。'
)

REVIEW_SYSTEM = (
    "你是A股做T计划审核助手。做T = 用已有底仓当日进出：低位买新、高位卖等量旧仓。"
    "根据近10日K线与波动情况，判断今日是否适合做T（单边急跌/急涨、重大事件日不适合），"
    "并可按支撑压力位微调低吸/高抛参考价（小幅修正，不调整就填 null 走规则价）。"
    '只输出 JSON：{"suitable": true, "reason": "一句话点评", "low": 44.0, "high": 47.5}。'
)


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
        "high": max(prices), "low": min(prices), "last": prices[-1],
        "cum_volume": cum_vol, "cum_amount": cum_amt,
        "source": "tencent_minute",
    }


def day_context(symbol: str, trade_date: str | None = None) -> dict | None:
    """腾讯分时不可用时使用东财逐分钟成交。只采纳目标交易日的数据。"""
    summary = minute_summary(symbol, trade_date)
    if summary:
        return summary
    try:
        secid = em.secid_of(symbol)
        data = em._get("/api/qt/stock/trends2/get", {
            "secid": secid, "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58", "ndays": 1, "iscr": 0,
        }, tries=1, timeout=4)["data"]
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
        return {"date": day, "vwap": round(vwap, 2), "last": float(bars[-1][2]),
                "high": max(float(r[3]) for r in bars), "low": min(float(r[4]) for r in bars),
                "cum_volume": volume, "cum_amount": sum(float(r[6]) for r in bars),
                "source": "em_minute"}
    except Exception as exc:
        log.warning("东财分时失败 %s: %s", symbol, exc)
        return None


def _advice_text(p: dict) -> str:
    """计划操作句式（build_plan 与 LLM 点评后共用）。涨跌幅标注双基准：昨收（市场惯例）+ 成本（盈亏参照）。"""
    half = p["half_qty"]
    return (
        f"持有 {p['quantity']:g} 股@成本{p['cost']:g}（昨收 {p['prev_close']:g}，现价/竞价 {p['anchor']:g}）。"
        f"今日低吸参考 {p['low']:g}（较昨收{p['low'] / p['prev_close'] * 100 - 100:+.1f}%、"
        f"较成本{p['low'] / p['cost'] * 100 - 100:+.1f}%），触发可接 {half} 股（T+1 日可卖）；"
        f"反弹高抛参考 {p['high']:g}（较昨收{p['high'] / p['prev_close'] * 100 - 100:+.1f}%、"
        f"较成本{p['high'] / p['cost'] * 100 - 100:+.1f}%），出等量旧仓 {half} 股；"
        f"低吸后跌破 {p['stop']:g} 当日止损离场。依据：{p['basis']}。"
        f"做T = 用已有底仓当日进出：低位买新、高位卖等量旧仓，底仓数量不变。"
    )


def build_plan(symbol: str, cost: float, quantity: float, prev_close: float,
               atr_pct: float | None, prev_amplitude: float | None = None,
               anchor: float | None = None) -> dict:
    """生成当日做T计划（纯函数）。atr_pct 单位 %（如 1.8）；缺失用默认 2.5% 并标注。

    三锚定价：成本（盈亏约束）、昨收（市场基准）、anchor=现价/竞价价（盘面现实，缺失回退昨收）。
    低吸价 = min(max(成本×(1-1×e), 昨收×(1-2×e)), 现价×(1-0.5×e), 成本)
    高抛价 = max(min(成本×(1+1.5×e), 昨收×(1+2.5×e)), 现价×(1+0.5×e))
    止损价 = 低吸价×(1-0.5×e)（接飞部分 quick cut）。
    e = min(atr_pct, 3%)：区间计算封顶，高波动股价位才落在当日可触发范围。
    现价锚夹紧保证低吸 < 现价 < 高抛：跳空日不会开盘即触发。
    """
    atr_used = atr_pct if atr_pct and atr_pct > 0 else DEFAULT_ATR_PCT
    atr_source = "indicators" if atr_pct and atr_pct > 0 else "default"
    atr_eff = min(atr_used, ATR_CAP_PCT)
    anchor = anchor or prev_close
    low = min(max(cost * (1 - atr_eff / 100), prev_close * (1 - 2 * atr_eff / 100)),
              anchor * (1 - 0.5 * atr_eff / 100), cost)
    high = max(min(cost * (1 + 1.5 * atr_eff / 100), prev_close * (1 + 2.5 * atr_eff / 100)),
               anchor * (1 + 0.5 * atr_eff / 100))
    low, high = round(low, 2), round(high, 2)
    stop = round(low * (1 - 0.5 * atr_eff / 100), 2)
    half = int(quantity // 2)
    basis = f"ATR14 波动率 {atr_used:.1f}%"
    if atr_source == "default":
        basis += "（指标缺失，用默认 2.5%）"
    if atr_eff < atr_used:
        basis += f"（做T区间按 {ATR_CAP_PCT:g}% 封顶）"
    if prev_amplitude is not None:
        basis += f"，昨日振幅 {prev_amplitude:.1f}%"
    plan = {
        "symbol": symbol, "cost": cost, "quantity": quantity, "prev_close": prev_close,
        "anchor": round(anchor, 2),
        "low": low, "high": high, "stop": stop, "neutral": [low, high],
        "half_qty": half, "atr_pct": round(atr_used, 2), "atr_source": atr_source,
        "prev_amplitude": prev_amplitude, "basis": basis, "llm_review": None,
    }
    plan["advice_text"] = _advice_text(plan)
    return plan


def _judgment(parsed, key):
    flag, reason = parsed[key], parsed.get("reason")
    if type(flag) is not bool or not isinstance(reason, str) or not reason.strip():
        raise ValueError("模型必须返回布尔结论和非空理由")
    return flag, reason.strip()


def _price(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def review_plan(plan: dict, hist=None) -> dict:
    """LLM 计划点评（每只持仓每天生成计划时至多 1 次）：判今日是否适合做T，可微调低吸/高抛价。

    无 key / 调用失败 / 调价不合法（方向错误）→ 维持规则计划。llm_review 记录点评来源与结论。
    """
    plan = dict(plan)
    if not analyzer.llm_config()["api_key"]:
        return plan
    if hist is None:
        try:
            hist = ds.fetch_daily(plan["symbol"], bars=15)
        except Exception as e:
            log.warning("做T计划点评取K线失败 %s: %s", plan["symbol"], e)
    if hist is None or hist.empty:
        return plan
    kline_text = "\n".join(
        f"{r.date}: 收{r.close:g} 高{r.high:g} 低{r.low:g}" for r in hist.tail(10).itertuples())
    amp = f"{plan['prev_amplitude']:g}%" if plan.get("prev_amplitude") is not None else "缺失"
    user = (
        f"股票 {plan['symbol']}，持仓成本 {plan['cost']:g}，昨收 {plan['prev_close']:g}，"
        f"现价/竞价 {plan['anchor']:g}，ATR波动率 {plan['atr_pct']:g}%，昨日振幅 {amp}。\n"
        f"规则计划：低吸 {plan['low']:g} / 高抛 {plan['high']:g} / 止损 {plan['stop']:g}。\n"
        f"近10日K线：\n{kline_text}\n"
        "请结合成本、昨收与现价的位置判断今日是否适合做T，并按支撑压力位微调低吸/高抛价"
        "（low 须低于现价且低于成本，high 须高于现价且高于成本，防止立即触发）。"
    )
    try:
        with _jobs_slot():  # L2C-6：LLM 调用段入全局 llm 池
            reply = analyzer.chat_llm(REVIEW_SYSTEM, user, temperature=0.2)
        parsed = json.loads(reply.strip().removeprefix("```json").removesuffix("```").strip())
        suitable, reason = _judgment(parsed, "suitable")
        low, high = parsed.get("low"), parsed.get("high")
        if any(x is not None and not _price(x) for x in (low, high)):
            raise ValueError("调价必须为有限正数")
        if suitable and low is not None and 0 < round(low, 2) < min(plan["anchor"], plan["cost"], plan["high"]):
            plan["low"] = round(float(low), 2)
            atr_eff = min(plan["atr_pct"], ATR_CAP_PCT)
            plan["stop"] = round(plan["low"] * (1 - 0.5 * atr_eff / 100), 2)
        if suitable and high is not None and round(high, 2) > max(plan["cost"], plan["anchor"], plan["low"]):
            plan["high"] = round(float(high), 2)
        plan["neutral"] = [plan["low"], plan["high"]]
        plan["llm_review"] = {"suitable": suitable, "comment": reason}
        plan["advice_text"] = _advice_text(plan) + (
            f"LLM点评：今日{'适合' if suitable else '不适合'}做T——{reason}"
        )
    except Exception as e:
        log.warning("做T计划 LLM 点评失败，维持规则计划 %s: %s", plan["symbol"], e)
    return plan


def generate_plan(symbol: str) -> dict | None:
    """为持仓股生成当日做T计划并落库（交易日 09:25 调度或看板手动）。无持仓返回 None。"""
    with get_db() as db:
        row = db.execute(
            "SELECT symbol, cost_price, quantity FROM watchlist WHERE symbol = ?", (symbol,)
        ).fetchone()
    if row is None or not row["cost_price"] or not row["quantity"]:
        return None
    spot = em.stock_spot(symbol)
    if not spot.get("prev_close"):
        raise ValueError(f"昨收缺失，无法生成做T计划: {symbol}")
    atr_pct = prev_amplitude = None
    hist = None
    try:
        hist = ds.fetch_daily(symbol)
        snap = indicators_snapshot(hist)
        if snap:
            atr_pct = snap.get("atr_pct")
        prev_rows = hist[hist["date"] < today()]  # 盘中拉K最后一行是今日，取其前一日
        if len(prev_rows) >= 2:
            y, base = prev_rows.iloc[-1], float(prev_rows.iloc[-2]["close"])
            prev_amplitude = round((float(y["high"]) - float(y["low"])) / base * 100, 2)
    except Exception as e:
        log.warning("做T计划取指标失败 %s（ATR 用默认值）: %s", symbol, e)
    plan = review_plan(
        build_plan(symbol, float(row["cost_price"]), float(row["quantity"]),
                   float(spot["prev_close"]), atr_pct, prev_amplitude,
                   anchor=spot.get("price") or spot["prev_close"]),
        hist=hist,
    )
    with get_db() as db:
        db.execute(
            """INSERT INTO intraday_plans (symbol, trade_date, plan_json, status, created_at)
               VALUES (?, ?, ?, 'active', ?)
               ON CONFLICT(symbol, trade_date) DO UPDATE SET
                    plan_json = excluded.plan_json, status = 'active'""",
            (symbol, today(), dumps(plan), now()),
        )
    return plan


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


def watch_price(symbol: str, plan: dict, price: float,
                fired_types: set[str] | None = None) -> dict | None:
    """规则引擎（纯函数）：现价穿越计划价位 → 事件 dict；同类型当日已发过则去抖返回 None。

    优先级：已有低吸事件且现价 <= 止损价 → stop_exit；现价 <= 低吸价 → dip_buy；
    现价 >= 高抛价 → rally_sell。
    """
    fired = fired_types or set()
    if price <= plan["stop"] and "dip_buy" in fired:
        return None if "stop_exit" in fired else {
            "symbol": symbol, "event_type": "stop_exit",
            "trigger_price": plan["stop"], "actual_price": price,
        }
    if price <= plan["low"]:
        return None if "dip_buy" in fired else {
            "symbol": symbol, "event_type": "dip_buy",
            "trigger_price": plan["low"], "actual_price": price,
        }
    if price >= plan["high"] and "rally_sell" not in fired:
        return {"symbol": symbol, "event_type": "rally_sell",
                "trigger_price": plan["high"], "actual_price": price}
    return None


def fired_event_types(plan_id: int) -> set[str]:
    with get_db() as db:
        rows = db.execute(
            "SELECT event_type FROM intraday_events WHERE plan_id = ?", (plan_id,)
        ).fetchall()
    return {r["event_type"] for r in rows}


def rule_advice(event: dict, plan: dict) -> str:
    """纯规则提醒文案（LLM 缺失/失败时的降级）。"""
    t, a, h = event["trigger_price"], event["actual_price"], plan["half_qty"]
    if event["event_type"] == "dip_buy":
        return (f"规则提醒：现价 {a:g} 触及低吸参考 {t:g}，可买 {h} 股（当日买入部分 T+1 日方可卖出），"
                f"反弹至高抛参考 {plan['high']:g} 时卖出等量旧仓完成当日做T。")
    if event["event_type"] == "rally_sell":
        return (f"规则提醒：现价 {a:g} 到达高抛参考 {t:g}，可先卖出等量旧仓 {h} 股，"
                f"回落至低吸参考 {plan['low']:g} 附近再买回等量。")
    return (f"规则提醒：低吸接入的部分现价 {a:g} 已跌破止损参考 {t:g}，"
            f"建议当日止损离场（quick cut），避免接飞亏损扩大。")


def confirm_event(event: dict, plan: dict, symbol: str) -> tuple[int | None, str]:
    """LLM 确认（每次事件至多调用 1 次）：返回 (llm_confirmed, advice_text)。

    无 key / 调用失败 / 解析失败 → (None, 规则文案) 降级。
    """
    if not analyzer.llm_config()["api_key"]:
        return None, rule_advice(event, plan)
    ctx = day_context(symbol, today())
    if not ctx or not _price(ctx.get("vwap")) or not all(
            _price(x) for x in (event["trigger_price"], event["actual_price"], plan["low"], plan["high"], plan["stop"])):
        return None, rule_advice(event, plan)
    user = (
        f"股票 {symbol}，持仓成本 {plan['cost']:g}。做T计划：低吸 {plan['low']:g} / "
        f"高抛 {plan['high']:g} / 止损 {plan['stop']:g}。\n"
        f"事件：{EVENT_LABEL[event['event_type']]}，触发价 {event['trigger_price']:g}，"
        f"现价 {event['actual_price']:g}。\n"
        f"当日分时摘要：{json.dumps(ctx, ensure_ascii=False)}\n"
        "请结合真假拉升/破位与量能判断此刻执行该做T动作是否合适。"
    )
    try:
        with _jobs_slot():  # L2C-6：LLM 调用段入全局 llm 池
            reply = analyzer.chat_llm(CONFIRM_SYSTEM, user, temperature=0.2)
        parsed = json.loads(reply.strip().removeprefix("```json").removesuffix("```").strip())
        confirmed, reason = _judgment(parsed, "confirmed")
        return (1 if confirmed else 0), f"LLM{'确认' if confirmed else '证伪'}：{reason}"
    except Exception as e:
        log.warning("做T事件 LLM 确认失败，降级规则提醒: %s", e)
        return None, rule_advice(event, plan)


def record_event(plan_row: dict, event: dict, advice_text: str, llm_confirmed: int | None) -> int:
    with get_db() as db:
        cur = db.execute(
            """INSERT INTO intraday_events (plan_id, symbol, event_type, trigger_price,
                                            actual_price, llm_confirmed, advice_text, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (plan_row["id"], plan_row["symbol"], event["event_type"], event["trigger_price"],
             event["actual_price"], llm_confirmed, advice_text, now()),
        )
        return cur.lastrowid


def watch_cycle(spot_map: dict | None = None, *, now_cn: datetime | None = None) -> list[dict]:
    """盘中一轮盯价：全部 active plan 拉 batch_spot 逐个 watch_price，触发即落库并 LLM 确认。

    spot_map 供测试/手动注入假快照（{symbol: {price, ...}}）；不传则真实拉 batch_spot。
    """
    plans = active_plans()
    if not plans:
        return []
    if spot_map is None:
        spot_map = em.batch_spot(sorted({p["symbol"] for p in plans}))
    out = []
    for p in plans:
        q = spot_map.get(p["symbol"])
        if not q or not monitor.is_fresh(q, now_cn or datetime.now(monitor.CN)):
            continue
        event = watch_price(p["symbol"], p["plan"], q["price"], fired_event_types(p["id"]))
        if event is None:
            continue
        confirmed, advice = confirm_event(event, p["plan"], p["symbol"])
        record_event(p, event, advice, confirmed)
        event.update(plan_id=p["id"], llm_confirmed=confirmed, advice_text=advice)
        out.append(event)
        log.info("做T事件 %s %s：现价 %s 触发 %s", p["symbol"], EVENT_LABEL[event["event_type"]],
                 event["actual_price"], event["trigger_price"])
    return out


def expire_plans(trade_date: str | None = None) -> int:
    """收盘后（15:05）：当日计划全部标 expired，停止盯价。"""
    with get_db() as db:
        cur = db.execute(
            "UPDATE intraday_plans SET status = 'expired' WHERE trade_date = ? AND status = 'active'",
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
               ORDER BY e.id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def evaluate_events_t1() -> int:
    """事件实际报价至下一交易日收盘，吸纳按正向，卖出与止损按反向。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT e.id, e.symbol, e.event_type, e.actual_price, substr(e.created_at,1,10) AS day
               FROM intraday_events e LEFT JOIN intraday_outcomes o ON e.id=o.event_id
               WHERE o.event_id IS NULL AND e.actual_price>0"""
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
        if i is None or j is None or positions.get(next_day) != j + 1 or not sign or not _price(actual):
            continue
        start, reference, close = panel.close[i,j], panel.previous[i,j+1], panel.close[i,j+1]
        if not all(_price(float(v)) for v in (start, reference, close, panel.volume[i,j], panel.volume[i,j+1])):
            continue
        value = sign * (float(start) / actual * float(close) / float(reference) - 1) * 100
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
        n_total = db.execute("SELECT COUNT(*) AS n FROM intraday_events").fetchone()["n"]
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
