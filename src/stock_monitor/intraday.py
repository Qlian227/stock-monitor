"""做T 盘中模块：当日计划（低吸/高抛/止损价位）→ 盘中规则盯价 → 事件触发（可选 LLM 确认）→ T+1 复盘。

术语铁律：A 股个股 T+1，做T = 用已有底仓当日进出（低位买新、高位卖等量旧仓，或反向
先卖后接）。本模块只产生建议与提醒，不接券商、不下真单；做T 是建议层，不进模拟盘成交。

数据源探测结论（2026-09-12 实测）：
- 腾讯 minute/query 分时接口可用：逐分钟「时间 价格 累计量(手) 累计额(元)」+ 数据日期，
  累计额/累计量即精确分时 VWAP；fqkline 的 minute/m5 param 返回 bad params，不可用。
- em.stock_spot 盘中带 f47/f48 累计量额（盘后保留上一交易日值）。minute/query 不可用或
  非当日时，降级用 amount/(volume*100) 当粗略均价。
"""
import json
import logging

import httpx

from . import analyzer
from .datasource import em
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
        r = httpx.get(MINUTE_URL, params={"code": tc}, headers=HEADERS, timeout=15)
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
    """当日分时上下文：优先腾讯分钟线精确 VWAP，降级 em 快照 amount/volume 粗略均价。"""
    m = minute_summary(symbol, trade_date)
    if m:
        return m
    try:
        spot = em.stock_spot(symbol)
    except Exception as e:
        log.warning("分时降级快照也失败 %s: %s", symbol, e)
        return None
    if not spot.get("volume"):
        return None
    return {
        "vwap": round(spot["amount"] / (spot["volume"] * 100), 2),
        "high": spot.get("high"), "low": spot.get("low"), "last": spot.get("price"),
        "cum_volume": spot["volume"], "cum_amount": spot["amount"],
        "source": "em_fallback",
    }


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
    kline_text = "缺失" if hist is None or hist.empty else "\n".join(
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
        suitable = bool(parsed["suitable"])
        reason = str(parsed.get("reason", "")).strip() or "（无点评）"
        low, high = parsed.get("low"), parsed.get("high")
        if isinstance(low, (int, float)) and 0 < low < plan["anchor"] and low < plan["cost"] and low < plan["high"]:
            plan["low"] = round(float(low), 2)
            atr_eff = min(plan["atr_pct"], ATR_CAP_PCT)
            plan["stop"] = round(plan["low"] * (1 - 0.5 * atr_eff / 100), 2)
        if isinstance(high, (int, float)) and high > plan["cost"] and high > plan["anchor"] and high > plan["low"]:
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
    user = (
        f"股票 {symbol}，持仓成本 {plan['cost']:g}。做T计划：低吸 {plan['low']:g} / "
        f"高抛 {plan['high']:g} / 止损 {plan['stop']:g}。\n"
        f"事件：{EVENT_LABEL[event['event_type']]}，触发价 {event['trigger_price']:g}，"
        f"现价 {event['actual_price']:g}。\n"
        f"当日分时摘要：{json.dumps(ctx, ensure_ascii=False) if ctx else '缺失（降级判断）'}\n"
        "请结合真假拉升/破位与量能判断此刻执行该做T动作是否合适。"
    )
    try:
        with _jobs_slot():  # L2C-6：LLM 调用段入全局 llm 池
            reply = analyzer.chat_llm(CONFIRM_SYSTEM, user, temperature=0.2)
        parsed = json.loads(reply.strip().removeprefix("```json").removesuffix("```").strip())
        confirmed = bool(parsed["confirmed"])
        reason = str(parsed.get("reason", "")).strip() or "（无理由）"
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


def watch_cycle(spot_map: dict | None = None) -> list[dict]:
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
        if not q or not q.get("price"):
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
            """SELECT e.*, p.trade_date FROM intraday_events e
               JOIN intraday_plans p ON p.id = e.plan_id
               ORDER BY e.id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def evaluate_events_t1() -> int:
    """T+1 复盘：用事件日 K 线高/低价算「按 trigger 执行可实现的价差收益 pct」写 t1_result。

    dip_buy → (当日高 - trigger)/trigger；rally_sell / stop_exit → (trigger - 当日低)/trigger
    （stop_exit 同 rally 口径：止损卖出后价格继续走低的部分即止损避免的亏损）。
    """
    with get_db() as db:
        rows = db.execute(
            """SELECT id, symbol, event_type, trigger_price, substr(created_at, 1, 10) AS event_date
               FROM intraday_events WHERE t1_result IS NULL AND trigger_price IS NOT NULL"""
        ).fetchall()
    hist_cache: dict[str, object] = {}
    count = 0
    for r in rows:
        if r["event_date"] >= today():
            continue  # 事件当日未收盘，等 T+1
        sym = r["symbol"]
        if sym not in hist_cache:
            try:
                hist_cache[sym] = ds.fetch_daily(sym, bars=60)
            except Exception as e:
                log.warning("做T复盘取K线失败 %s: %s", sym, e)
                hist_cache[sym] = None
        hist = hist_cache[sym]
        if hist is None:
            continue
        day = hist[hist["date"] == r["event_date"]]
        if day.empty:
            continue  # K线尚未包含事件日（数据延迟），下轮再评
        trig = float(r["trigger_price"])
        if r["event_type"] == "dip_buy":
            result = (float(day.iloc[0]["high"]) - trig) / trig * 100
        else:
            result = (trig - float(day.iloc[0]["low"])) / trig * 100
        with get_db() as db:
            db.execute("UPDATE intraday_events SET t1_result = ? WHERE id = ?",
                       (round(result, 2), r["id"]))
        count += 1
    return count


def t1_stats() -> dict:
    """做T建议统计：价差 > 0.5% 记有效，命中率进复盘页。"""
    with get_db() as db:
        n_total = db.execute("SELECT COUNT(*) AS n FROM intraday_events").fetchone()["n"]
        rows = db.execute(
            "SELECT t1_result FROM intraday_events WHERE t1_result IS NOT NULL"
        ).fetchall()
    hit = sum(1 for r in rows if (r["t1_result"] or 0) > 0.5)
    return {
        "n_events": n_total,
        "n_evaluated": len(rows),
        "n_effective": hit,
        "hit_rate": round(hit / len(rows) * 100, 1) if rows else None,
    }
