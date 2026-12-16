"""市场环境上下文（MarketContext）。

决策全面性的关键：A 股个股不是孤立的，需要叠加大盘、隔夜海外、板块联动、
资金面、汇率、消息面。每个维度独立采集，单项失败降级为 None，不阻断整体。

指数5日涨幅优先复用快照，缺失走多源日K；快照走东财 push2delay；新闻走 akshare（search-api-web）。
"""
import logging
import math
from datetime import datetime, timedelta
import time
from concurrent.futures import wait
from concurrent.futures import ThreadPoolExecutor

import akshare as ak
import pandas as pd

from .. import cache
from ..config import get_settings
from . import em, history, kline, listings, local, stock

log = logging.getLogger(__name__)

CHINA_INDICES = ["上证指数", "深证成指", "创业板指", "沪深300"]
OVERSEAS_INDICES = ["恒生指数", "道琼斯", "纳斯达克", "标普500"]
TC_INDEX_SYMBOLS = {
    "上证指数": "sh000001", "深证成指": "sz399001", "创业板指": "sz399006",
    "沪深300": "sh000300", "恒生指数": "hkHSI", "道琼斯": "usDJI",
    "纳斯达克": "usIXIC", "标普500": "usINX",
}


def _index_with_trend(info: dict) -> dict:
    """趋势读取不修改共享的指数快照。"""
    info = dict(info)
    name = info["name"]
    if isinstance(info.get("pct_change_5d"), (int, float)):
        return info
    try:
        if name in CHINA_INDICES:
            from .. import trading_days
            day = local.day(info["quote_time"])
            days = [d for d in trading_days.trade_dates() if d <= day]
            if len(days) < 6 or days[-1] != day:
                return info
            def baseline():
                df = kline.fetch_kline(TC_INDEX_SYMBOLS[name], bars=8, fq="")
                prices = dict(zip(df["date"].astype(str), df["close"]))
                return float(prices[days[-6]])
            price = cache.cached(f"idx_base:{name}:{day}", 3600, baseline)
            info["pct_change_5d"] = round((info["price"] / price - 1) * 100, 2)
            return info

        def pct5():
            df = kline.fetch_kline(TC_INDEX_SYMBOLS[name], bars=7, fq="")
            closes = df["close"].tolist()
            return round((closes[-1] / closes[-6] - 1) * 100, 2) if len(closes) >= 6 else None

        info["pct_change_5d"] = cache.cached(f"idx_pct5:{name}", 300, pct5)
    except Exception as e:
        log.warning("index_trend(%s) 失败: %s", name, e)
        info["pct_change_5d"] = None
    return info


def _indices(names):
    from . import alternate
    def fetch():
        try:
            rows = em.index_snapshot(names)
        except Exception:
            rows = []
        now = datetime.now(local.CN)
        domestic = [r for r in rows if r["name"] in CHINA_INDICES and alternate.fresh(r.get("quote_time"), now)]
        if len(domestic) != len(CHINA_INDICES):
            try:
                domestic = alternate.indices()
            except ValueError:
                if not domestic:
                    raise
        return domestic + [r for r in rows if r["name"] not in CHINA_INDICES]
    return local.public_snapshot("indices", fetch, 30)


def market_overview() -> dict:
    """市场概览（看板顶部条 + LLM 上下文共用）。整表入缓存（加载慢治理）：
    构建失败走 30s 负缓存降级为空概览，不再每次请求都同步重试东财全链。"""
    ttl = min(60, get_settings().refresh_minutes * 60)

    def _build() -> dict:
        names = CHINA_INDICES + OVERSEAS_INDICES
        with ThreadPoolExecutor(max_workers=5) as pool:
            fx = pool.submit(em.forex_usdcny)
            spots = cache.cached_fallback(
                "idx_spot:all", min(ttl, 300), lambda: _indices(names), list
            )
            by_name = {r["name"]: r for r in spots if isinstance(r.get("pct_change"), (int, float))}
            rows = list(pool.map(_index_with_trend, [by_name[n] for n in names if n in by_name]))
            forex = fx.result()
        if not rows and not forex:
            raise ValueError("市场概览数据缺失")
        return {
            "china": [r for r in rows if r["name"] in CHINA_INDICES],
            "overseas": [r for r in rows if r["name"] in OVERSEAS_INDICES],
            "usdcny": forex if forex and forex.get("pct_change") is not None else None,
        }

    return cache.cached_fallback(
        "market_overview", ttl, _build, lambda: {"china": [], "overseas": [], "usdcny": None}
    )


def _pulse_news(limit: int = 20) -> list[dict] | None:
    """市场要闻/政策/宏观/国际事件（全球财经快讯，标题+摘要）。"""
    try:
        df = cache.cached("mkt_news", 600, lambda: ak.stock_info_global_em())
        news = _recent_news(df.rename(columns={"标题":"新闻标题", "摘要":"新闻内容", "链接":"新闻链接"}),
                            limit, 120)
        return [{**n, "summary": n["content"]} for n in news] if news else None
    except Exception as e:
        log.warning("market_news 失败: %s", e)
        return None


def _pulse_southbound() -> dict | None:
    """南向资金（港股通净买入，亿元）：内地资金风险偏好代理。

    北向净买入自 2024-08 交易所停止披露（接口返回 0/NaN），不再采信，改用南向。
    """
    try:
        df = cache.cached("southbound", 600, lambda: ak.stock_hsgt_fund_flow_summary_em())
        rows = df[df["资金方向"] == "南向"]
        if rows.empty:
            return None
        return {
            "date": str(rows.iloc[0]["交易日"]),
            "net_buy": round(float(rows["成交净买额"].sum()), 2),  # 亿元
        }
    except Exception as e:
        log.warning("southbound 失败: %s", e)
        return None


def _pulse_margin() -> dict | None:
    """两融余额（亿元，T-1 日级）：杠杆资金动向。"""
    try:
        df = cache.cached("margin", 3600, lambda: ak.stock_margin_account_info())
        tail = df.tail(6)
        if len(tail) < 2:
            return None
        last, prev = tail.iloc[-1], tail.iloc[0]
        return {
            "date": str(last["日期"]),
            "rzye": round(float(last["融资余额"]), 1),
            "rzye_chg_5d": round(float(last["融资余额"]) - float(prev["融资余额"]), 1),
        }
    except Exception as e:
        log.warning("margin 失败: %s", e)
        return None


def _prev_trade_day(day: str) -> str | None:
    """day 之前（不含）最近的一个交易日。"""
    from .. import trading_days

    prev = None
    for d in trading_days.trade_dates():
        if d >= day:
            break
        prev = d
    return prev


def _to_f(v) -> float | None:
    try:
        if isinstance(v, str):
            v = v.strip().rstrip("%")  # legu 活跃度带 % 后缀
        return float(v)
    except (TypeError, ValueError):
        return None


def _sentiment_breadth() -> dict | None:
    """全市场涨跌家数与活跃度（legu，盘中实时）。失败降级 None。"""
    try:
        df = cache.cached("mkt_breadth", 300, lambda: ak.stock_market_activity_legu())
        kv = {str(r["item"]).strip(): r["value"] for _, r in df.iterrows()}
        up, down = _to_f(kv.get("上涨")), _to_f(kv.get("下跌"))
        if up is None or down is None:
            return None
        return {"up": int(up), "down": int(down), "activity": _to_f(kv.get("活跃度"))}
    except Exception as e:
        log.warning("breadth 失败: %s", e)
        return None


def _sentiment_prev_zt() -> dict | None:
    """昨日涨停股今日表现：平均溢价%与翻红率%（情绪周期核心指标）。失败降级 None。"""
    try:
        from ..db import today

        day = _prev_trade_day(today())
        if day is None:
            return None
        d = day.replace("-", "")
        df = cache.cached(f"zt_prev:{d}", 1800, lambda: ak.stock_zt_pool_previous_em(date=d))
        if df is None or len(df) == 0:
            return None
        pcts = pd.to_numeric(df["涨跌幅"], errors="coerce").dropna()
        if pcts.empty:
            return None
        return {
            "date": day,
            "premium": round(float(pcts.mean()), 2),
            "red_rate": round(float((pcts > 0).mean() * 100), 1),
        }
    except Exception as e:
        log.warning("prev_zt 失败: %s", e)
        return None


def _sentiment_zhaban() -> int | None:
    """今日炸板家数（打板资金分歧度）。失败降级 None。"""
    try:
        from ..db import today

        d = today().replace("-", "")
        df = cache.cached(f"zt_zhaban:{d}", 1800, lambda: ak.stock_zt_pool_zbgc_em(date=d))
        if df is None:
            return None
        return int(len(df))
    except Exception as e:
        log.warning("zhaban 失败: %s", e)
        return None


def _pulse_sentiment() -> dict | None:
    """涨跌停情绪：涨停家数/最高连板/跌停家数 + 全市场涨跌/昨涨停溢价/炸板（市场赚钱效应）。

    基础项与三个扩展项各自独立容错降级，全空才返回 None。
    """
    base: dict = {}
    try:
        from ..db import today

        d = today().replace("-", "")
        zt = cache.cached(f"zt_pool:{d}", 3600, lambda: ak.stock_zt_pool_em(date=d))
        dt = cache.cached(f"dt_pool:{d}", 3600, lambda: ak.stock_zt_pool_dtgc_em(date=d))
        if len(zt) or len(dt):  # 全空 = 非交易日或数据未出
            base = {
                "date": today(),
                "limit_up": int(len(zt)),
                "max_lianban": int(zt["连板数"].max()) if len(zt) else 0,
                "limit_down": int(len(dt)),
            }
    except Exception as e:
        log.warning("sentiment 失败: %s", e)
    out: dict = {
        "breadth": _sentiment_breadth(),
        "prev_zt": _sentiment_prev_zt(),
        "zhaban": _sentiment_zhaban(),
        **base,
    }
    return out if any(v is not None and v != {} for v in out.values()) else None


def _pulse_board_flow() -> dict | None:
    """行业板块资金流：主力净流入/流出前5板块 + 全行业合计。"""
    try:
        rows = cache.cached_fallback("board_flow", 300, em.industry_fund_flow, lambda: None)
        if not rows:
            return None
        top = [(r["name"], r["main_net"]) for r in rows[:5]]
        bottom = [(r["name"], r["main_net"]) for r in rows[-5:]][::-1]
        return {
            "date": rows[0].get("date"), "source": "东财行业行情",
            "top": [{"name": n, "main_net": round(v / 1e8, 2)} for n, v in top],
            "bottom": [{"name": n, "main_net": round(v / 1e8, 2)} for n, v in bottom],
            "total": round(sum(r["main_net"] for r in rows) / 1e8, 2),
        }
    except Exception as e:
        log.warning("board_flow 失败: %s", e)
        return None


def _pulse_rates() -> dict | None:
    """中美 10Y 国债收益率及日变动（bp）。失败降级 None。"""
    try:
        df = cache.cached("bond_rates", 1800, lambda: ak.bond_zh_us_rate())
        tail = df.tail(2)
        if len(tail) < 1:
            return None
        out = {"date": str(tail.iloc[-1]["日期"])[:10]}
        for key, label in (("中国国债收益率10年", "cn10y"), ("美国国债收益率10年", "us10y")):
            cur = _to_f(tail.iloc[-1].get(key))
            prev = _to_f(tail.iloc[0].get(key)) if len(tail) > 1 else None
            if cur is not None:
                out[label] = round(cur, 2)
                out[f"{label}_chg_bp"] = round((cur - prev) * 100) if prev is not None else None
        return out if "cn10y" in out or "us10y" in out else None
    except Exception as e:
        log.warning("rates 失败: %s", e)
        return None


def market_pulse() -> dict:
    """市场脉动证据（证据供给升级）：要闻/南向/两融/涨跌停情绪/板块资金/利率。

    各子项独立缓存、逐项降级 None，不阻断整体。
    """

    return _optional({"news": _pulse_news, "southbound": _pulse_southbound,
                      "margin": _pulse_margin, "sentiment": _pulse_sentiment,
                      "board_flow": _pulse_board_flow, "rates": _pulse_rates}, 5)


def _optional(sources, seconds):
    pool = ThreadPoolExecutor(max_workers=len(sources))
    futures = {key: pool.submit(fn) for key, fn in sources.items()}
    ready, _ = wait(futures.values(), timeout=seconds)
    pool.shutdown(wait=False, cancel_futures=True)
    result = {}
    for key, future in futures.items():
        try:
            result[key] = future.result() if future in ready else None
        except Exception as exc:
            log.warning("%s 不可用: %s", key, exc)
            result[key] = None
    return result


def _published(value, now):
    """东财没有时区的发布时间为上海时间。仅有钟点，或当日缺发布时间时不推算。"""
    raw = str(value).strip()
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    dt = dt.replace(tzinfo=local.CN) if not dt.tzinfo else dt.astimezone(local.CN)
    if len(raw) <= 10 and dt.date() >= now.date():
        return None
    return dt if now - timedelta(days=7) <= dt <= now else None


def verified_publications(snapshot, now):
    """模型调用前按分析时刻过滤新闻，按行情交易日核验量价证据，保留原快照。"""
    target = dict(snapshot["stock"])
    pulse = dict(snapshot.get("pulse") or {})
    for group, field in ((target, "news"), (target, "board_news"), (pulse, "news")):
        rows = group.get(field) or []
        group[field] = [r for r in rows if r.get("title") and r.get("source") and _published(r.get("time"), now)] or None
    stamp = (target.get("spot") or {}).get("quote_time")
    day = (datetime.fromtimestamp(stamp, local.CN).date().isoformat() if _number(stamp)
           else (target.get("indicators") or {}).get("date"))
    if target.get("evidence_day") != day:
        target["market_cap"] = None
    target["evidence_day"] = day
    board = target.get("board_today") or {}
    if board.get("date") != day or not board.get("source"):
        target["board_today"] = None
    rows = [r for r in (target.get("fund_flow") or []) if r.get("source")
            and all(r.get(k) in (None, "", target.get("symbol")) for k in ("symbol", "code"))]
    target["fund_flow"], target["flow_summary"] = _flows(rows, {}, day)
    for field in ("margin", "southbound", "rates", "board_flow"):
        record = pulse.get(field)
        if record and (not day or not record.get("date") or str(record["date"])[:10] > day
                       or (field == "board_flow" and record["date"] != day)):
            pulse[field] = None
    mood = pulse.get("sentiment")
    if mood and (not day or mood.get("date") != day):
        pulse["sentiment"] = None

    def quoted(row, domestic=False):
        stamp = (row or {}).get("quote_time")
        if not _number(stamp) or not row.get("source") or not 0 < stamp <= now.timestamp():
            return False
        when = datetime.fromtimestamp(stamp, local.CN)
        return when.date().isoformat() == day if domestic else now - when <= timedelta(days=4)

    overview = dict(snapshot.get("market") or {})
    overview["china"] = [r for r in overview.get("china") or [] if quoted(r, domestic=True)]
    overview["overseas"] = [r for r in overview.get("overseas") or [] if quoted(r)]
    if not quoted(overview.get("usdcny")):
        overview["usdcny"] = None
    return {**snapshot, "stock": target, "pulse": pulse or None, "market": overview}


def _recent_news(df, limit, length, now=None):
    """以发布时间为准，最多保留近七天，来源及链接随证据保留。"""
    now = now or datetime.now(local.CN)
    rows = {}
    for r in df.to_dict("records"):
        dt = _published(r.get("发布时间"), now)
        title = str(r.get("新闻标题") or "").strip()
        if not dt or not title or title == "nan":
            continue
        stamp = dt.strftime("%Y-%m-%d %H:%M:%S")
        if title in rows and rows[title]["time"] >= stamp:
            continue
        url = str(r.get("新闻链接") or "")
        rows[title] = {"time": stamp, "title": title, "content": str(r.get("新闻内容") or "")[:length],
                       "source": str(r.get("文章来源") or "东财新闻"),
                       "url": url if url.startswith(("https://", "http://")) else ""}
    return sorted(rows.values(), key=lambda r: r["time"], reverse=True)[:limit] or None


def stock_news(symbol: str, limit: int | None = None) -> list[dict] | None:
    try:
        df = cache.cached(f"news:{symbol}", 600, lambda: ak.stock_news_em(symbol=symbol))
        return _recent_news(df, limit or get_settings().news_limit, 600)
    except Exception as e:
        log.warning("stock_news(%s) 失败: %s", symbol, e)
        return None


def _industry_news(industry: str, limit: int = 5) -> list[dict] | None:
    try:
        key = industry.rstrip("ⅠⅡⅢ")
        df = cache.cached(f"news:industry:{key}", 600, lambda: ak.stock_news_em(symbol=key))
        return _recent_news(df, limit, 300)
    except Exception as e:
        log.warning("industry_news(%s) 失败: %s", industry, e)
        return None


def _match_board(names: list[str], boards: dict) -> dict | None:
    """仅接受行业名精确匹配或唯一的罗马后缀变体，不用概念代替行业。"""
    for name in filter(None, names):
        if name in boards and boards[name].get("level") != "concept":
            return boards[name]
        matches = [v for k,v in boards.items() if v.get("level") != "concept"
                   and k.rstrip("ⅠⅡⅢ") == name.rstrip("ⅠⅡⅢ")]
        if len(matches) == 1:
            return matches[0]
    return None


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _flows(rows, quote, day):
    """日期断档只报观测日汇总，单日快照绝不补造分单与连续性。"""
    if not day:
        return None, None
    dates = [d for d in history.closed_days() if d <= day]
    if day not in dates:
        # 当日未入本地日历时，不能把较早的收盘日径直拼成“昨日”。
        asof = datetime.fromisoformat(day).date()
        expected = asof - timedelta(days=3 if asof.weekday() == 0 else 1)
        if dates and dates[-1] != expected.isoformat():
            dates = []
        dates.append(day)
    dates = dates[-5:]
    valid = {}
    for r in rows or []:
        d = r.get("date")
        if d not in dates or not _number(r.get("main_net")):
            continue
        if d in valid:
            return None, None
        valid[d] = r
    if day in valid and _number(quote.get("f62")):
        # 日线和快照均为元，允许浮点表示差异，不能拼接两组不同时间的数字。
        a, b = valid[day]["main_net"], quote["f62"]
        if not math.isclose(a, b, rel_tol=1e-6) or (a > 0) != (b > 0):
            return None, None
    if day not in valid and _number(quote.get("f62")):
        valid[day] = dict(date=day, main_net=quote["f62"], small_net=None, mid_net=None,
                          big_net=None, huge_net=None, source="东财行情快照 f62")
    if day not in valid:
        return None, None
    observed = sorted(valid)
    values = [valid[d]["main_net"] for d in observed]
    # 用完整日历计算连续段。窗口前端缺失不影响后两日；中间缺失和零值都会断开。
    run = previous = 0
    for d in dates:
        amount = valid.get(d, {}).get("main_net", 0)
        sign = (amount > 0) - (amount < 0)
        previous, run = run, run + sign if run * sign > 0 else sign
    summary = dict(calendar=dates, streak=run, previous_streak=previous,
                   days=len(values), inflow_days=sum(x > 0 for x in values),
                   outflow_days=sum(x < 0 for x in values), total=sum(values),
                   start=observed[0], end=day, continuous=len(values)>1 and observed == dates[-len(values):])
    return [valid[d] for d in observed], summary


def halted_symbols() -> set[str]:
    """一次读取全日停牌表，页面后台加载，避免逐股查询停牌公告。"""
    from ..db import today

    t = today()
    d = t.replace("-", "")
    df = cache.cached(f"tfp:{d}", 600, lambda: ak.stock_tfp_em(date=d))
    result = set()
    for _, r in df.iterrows():
        start = str(r.get("停牌时间"))[:10]
        end = str(r.get("预计复牌时间"))[:10]
        if len(start) == 10 and start <= t and (end in ("", "None", "NaT") or end >= t):
            result.add(str(r["代码"]).zfill(6))
    return result


def _halted_today(symbol: str) -> bool:
    try:
        return symbol in halted_symbols()
    except Exception as e:
        log.warning("halted(%s) 失败: %s", symbol, e)
        return False


def dashboard_context(symbol: str) -> dict:
    """看板只取技术指标和行业。分析所需的新闻、资金流等由 stock_context 按需获取。"""
    from ..indicators import indicators_snapshot

    def load():
        frame = stock.closed_daily(symbol, min_bars=26)
        stock.remember_closes(symbol, frame)
        return indicators_snapshot(frame)

    indicators = cache.cached_fallback(f"ind:{symbol}", 300, load, lambda: None)
    from ..instruments import market_index

    industry = (cache.peek(f"industry:{symbol}") or market_index().get(symbol, {}).get("f100")
                or (cache.peek(f"profile:{symbol}") or {}).get("industry"))
    return {"indicators": indicators, "industry": industry}


def stock_context(symbol: str) -> dict:
    """个股维度：快照、技术指标、所属板块与板块表现、资金流、新闻。

    各子项独立缓存（价格5s/指标5min/资料1h/新闻10min）+ 并行抓取，
    冷缓存约 2 秒、热缓存毫秒级。
    """

    from ..indicators import indicators_snapshot

    ctx: dict = {"symbol": symbol}

    def load_spot():
        return cache.cached(f"spot:{symbol}", 5, lambda: stock.fetch_spot(symbol))

    def load_indicators():
        return cache.cached(
            f"ind:{symbol}", 300, lambda: indicators_snapshot(stock.closed_daily(symbol, min_bars=26))
        )

    deadline = time.monotonic() + 5
    data = _optional({
        "spot": load_spot, "indicators": load_indicators,
        "profile": lambda: cache.cached(f"profile:{symbol}", 3600, lambda: em.stock_profile(symbol)),
        "boards": lambda: cache.cached_fallback("boards", 120, em.all_boards, dict),
        "market": lambda: cache.peek("listings:market") or listings.market_snapshot(),
        "fund_flow": lambda: em.fund_flow(symbol, days=5),
        "news": lambda: stock_news(symbol), "halted": lambda: _halted_today(symbol)
    }, 5)
    issues = []
    spot, profile = data["spot"] or {}, data["profile"] or {}
    stamp = spot.get("quote_time")
    day = datetime.fromtimestamp(stamp, local.CN).date().isoformat() if _number(stamp) else None
    snapshot = data["market"] or {}
    row = next((r for r in snapshot.get("rows", []) if r.get("f12")==symbol and day
                and snapshot.get("date")==day and _number(r.get("f124")) and listings.quote_day(r)==day), {})
    industry = (row.get("f100") if row.get("f100") != "-" else None) or profile.get("industry")
    if industry in ("-", "其他", ""):
        industry = None
    if row.get("f100") and profile.get("industry") and row["f100"] != profile["industry"]:
        issues.append("行业分类冲突，采用报价日东财行情行业")
    board = _match_board([industry], data["boards"] or {})
    if not day or not board or board.get("date") != day:
        issues.append("无报价日对应行业表现")
        board = None
    flows, summary = _flows(data["fund_flow"], row, day)
    # 区分缺数和冲突。被拒绝的行不进入模型；有无法核对的原始记录时不复用旧值。
    observed = data["fund_flow"] or []
    if (any(item not in (flows or []) for item in observed)
            or (_number(row.get("f62")) and
                (not flows or flows[-1]["main_net"] != row["f62"]))):
        ctx["flow_conflict"] = True
    if not summary:
        issues.append("无报价日资金流或同日主力净额冲突")
    elif not summary["continuous"]:
        issues.append("资金仅有单日或日期不连续，不推断连续流入或流出")
    if not data["news"]:
        issues.append("无可核验近七天个股新闻")
    left = deadline - time.monotonic()
    news = _optional({"board": lambda: _industry_news(industry)}, left)["board"] if industry and left > 0 else None
    ctx.update(spot=data["spot"], indicators=data["indicators"], name=spot.get("name") or row.get("f14")
               or profile.get("name") or symbol, halted=data["halted"], news=data["news"], board_news=news,
               evidence_day=day, data_issues=issues, industry=industry, board_today=board,
               concepts=[c for c in (profile.get("concept") or "").split(",") if c and c != "-"][:5],
               market_cap=row.get("f20") if _number(row.get("f20")) else None, fund_flow=flows, flow_summary=summary)
    return ctx


def full_snapshot(symbol: str) -> dict:
    """个股 + 市场环境 + 市场脉动证据的完整快照（LLM 分析输入），三路并行。"""

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        core = pool.submit(stock_context, symbol)
        extras = pool.submit(_optional, {"market": market_overview, "pulse": market_pulse}, 5.5)
        return {"stock": core.result(timeout=15), **extras.result()}
    except TimeoutError as exc:
        raise TimeoutError("核心行情获取超时") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
