"""市场环境上下文（MarketContext）。

决策全面性的关键：A 股个股不是孤立的，需要叠加大盘、隔夜海外、板块联动、
资金面、汇率、消息面。每个维度独立采集，单项失败降级为 None，不阻断整体。

指数5日涨幅走腾讯K线；快照走东财 push2delay；新闻走 akshare（search-api-web）。
"""
import logging

import akshare as ak
import pandas as pd

from .. import cache
from ..config import get_settings
from . import em, kline, stock

log = logging.getLogger(__name__)

CHINA_INDICES = ["上证指数", "深证成指", "创业板指", "沪深300"]
OVERSEAS_INDICES = ["恒生指数", "道琼斯", "纳斯达克", "标普500"]
TC_INDEX_SYMBOLS = {
    "上证指数": "sh000001", "深证成指": "sz399001", "创业板指": "sz399006",
    "沪深300": "sh000300", "恒生指数": "hkHSI", "道琼斯": "usDJI",
    "纳斯达克": "usIXIC", "标普500": "usINX",
}


def _index_with_trend(name: str, spot_ttl: float) -> dict | None:
    """单个指数：快照 + 近5日涨幅。快照失败降级 None，趋势失败降级 None 字段。"""
    try:
        info = {row["name"]: row for row in cache.cached(
            f"idx_spot:{spot_ttl}", spot_ttl, lambda: em.index_snapshot(CHINA_INDICES + OVERSEAS_INDICES)
        )}.get(name)
    except Exception as e:
        log.warning("index_snapshot(%s) 失败: %s", name, e)
        return None
    if info is None:
        return None
    try:
        def pct5():
            df = kline.fetch_kline(TC_INDEX_SYMBOLS[name], bars=7, fq="")
            closes = df["close"].tolist()
            return round((closes[-1] / closes[-6] - 1) * 100, 2) if len(closes) >= 6 else None

        info["pct_change_5d"] = cache.cached(f"idx_pct5:{name}", 300, pct5)
    except Exception as e:
        log.warning("index_trend(%s) 失败: %s", name, e)
        info["pct_change_5d"] = None
    return info


def market_overview() -> dict:
    """市场概览（看板顶部条 + LLM 上下文共用）。"""
    ttl = get_settings().refresh_minutes * 60
    china = [ _index_with_trend(n, ttl) for n in CHINA_INDICES ]
    overseas = [ _index_with_trend(n, 300) for n in OVERSEAS_INDICES ]
    return {
        "china": [x for x in china if x],
        "overseas": [x for x in overseas if x],
        "usdcny": em.forex_usdcny(),
    }


def _pulse_news(limit: int = 20) -> list[dict] | None:
    """市场要闻/政策/宏观/国际事件（全球财经快讯，标题+摘要）。"""
    try:
        df = cache.cached("mkt_news", 600, lambda: ak.stock_info_global_em())
        rows = [
            {"time": str(r["发布时间"]), "title": str(r["标题"]), "summary": str(r["摘要"])[:120]}
            for _, r in df.head(limit).iterrows()
        ]
        return rows or None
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
        rows = cache.cached("board_flow", 300, em.industry_fund_flow)
        if not rows:
            return None
        top = [(r["name"], r["main_net"]) for r in rows[:5]]
        bottom = [(r["name"], r["main_net"]) for r in rows[-5:]][::-1]
        return {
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
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as ex:
        f_news = ex.submit(_pulse_news)
        f_sb = ex.submit(_pulse_southbound)
        f_mg = ex.submit(_pulse_margin)
        f_st = ex.submit(_pulse_sentiment)
        f_bf = ex.submit(_pulse_board_flow)
        f_rates = ex.submit(_pulse_rates)
        return {
            "news": f_news.result(),
            "southbound": f_sb.result(),
            "margin": f_mg.result(),
            "sentiment": f_st.result(),
            "board_flow": f_bf.result(),
            "rates": f_rates.result(),
        }


def stock_news(symbol: str, limit: int | None = None) -> list[dict] | None:
    """个股近期新闻（标题+正文摘要，东财搜索接口，akshare 封装）。失败降级 None。

    正文截取 600 字入库：上下文展示用前 100 字，LLM 工具 get_news_detail 可取全文摘要。
    """
    try:
        limit = limit or get_settings().news_limit
        df = cache.cached(f"news:{symbol}", 600, lambda: ak.stock_news_em(symbol=symbol))
        rows = [
            {
                "time": str(row["发布时间"]),
                "title": str(row["新闻标题"]),
                "content": str(row["新闻内容"])[:600],
            }
            for _, row in df.head(limit).iterrows()
        ]
        return rows or None
    except Exception as e:
        log.warning("stock_news(%s) 失败: %s", symbol, e)
        return None


def _industry_news(industry: str, limit: int = 5) -> list[dict] | None:
    """板块级新闻（行业政策/龙头事件对板块的传导证据）。失败降级 None。

    行业名去罗马数字后缀（白酒Ⅱ→白酒）后按关键词搜索，缓存 10 分钟。
    """
    try:
        import re

        key = re.sub(r"[ⅠⅡⅢ]+$", "", industry)
        df = cache.cached(f"news:industry:{key}", 600, lambda: ak.stock_news_em(symbol=key))
        rows = [
            {"time": str(r["发布时间"]), "title": str(r["新闻标题"]), "content": str(r["新闻内容"])[:300]}
            for _, r in df.head(limit).iterrows()
        ]
        return rows or None
    except Exception as e:
        log.warning("industry_news(%s) 失败: %s", industry, e)
        return None


def _match_board(names: list[str], boards: dict) -> dict | None:
    """按候选名匹配板块：精确 → 去罗马数字后缀（白酒Ⅱ→白酒）→ 双向包含。"""
    import re

    def normalized(n):
        return re.sub(r"[ⅠⅡⅢ]+$", "", n)

    for n in filter(None, names):
        if n in boards:
            return boards[n]
    for n in filter(None, names):
        key = normalized(n)
        if key in boards:
            return boards[key]
        if len(key) >= 2:
            for bname, board in boards.items():
                if key in bname or bname in key:
                    return board
    return None


def _halted_today(symbol: str) -> bool:
    """今日是否停牌（东财停复牌公告按日拉取本地过滤，缓存 10 分钟）。失败降级 False。"""
    try:
        from ..db import today

        d = today().replace("-", "")
        df = cache.cached(f"tfp:{d}", 600, lambda: ak.stock_tfp_em(date=d))
        rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
        t = today()
        for _, r in rows.iterrows():
            start = str(r.get("停牌时间"))[:10]
            end = str(r.get("预计复牌时间"))[:10]
            if len(start) == 10 and start <= t and (end in ("", "None", "NaT") or end >= t):
                return True
        return False
    except Exception as e:
        log.warning("halted(%s) 失败: %s", symbol, e)
        return False


def stock_context(symbol: str) -> dict:
    """个股维度：快照、技术指标、所属板块与板块表现、资金流、新闻。

    各子项独立缓存（价格5s/指标5min/资料1h/新闻10min）+ 并行抓取，
    冷缓存约 2 秒、热缓存毫秒级。
    """
    from concurrent.futures import ThreadPoolExecutor

    from ..indicators import indicators_snapshot

    ctx: dict = {"symbol": symbol}

    def load_spot():
        return cache.cached(f"spot:{symbol}", 5, lambda: em.stock_spot(symbol))

    def load_indicators():
        return cache.cached(
            f"ind:{symbol}", 300, lambda: indicators_snapshot(stock.fetch_daily(symbol))
        )

    def load_profile():
        return cache.cached(f"profile:{symbol}", 3600, lambda: em.stock_profile(symbol))

    ex = ThreadPoolExecutor(max_workers=5)
    try:
        f_spot, f_ind, f_prof, f_ff, f_news, f_halt = (
            ex.submit(load_spot),
            ex.submit(load_indicators),
            ex.submit(load_profile),
            ex.submit(lambda: em.fund_flow(symbol, days=5)),
            ex.submit(stock_news, symbol),
            ex.submit(_halted_today, symbol),
        )
        # 板块联动依赖 profile 结果
        industry, concepts, board_today = None, [], None
        try:
            profile = f_prof.result()
            ctx["name"] = profile.get("name") or symbol
            industry = profile.get("industry")
            concepts = [c for c in (profile.get("concept") or "").split(",") if c][:5]
            board = cache.cached("boards", 120, em.all_boards)
            board_today = _match_board(([industry] if industry else []) + concepts, boards=board)
        except Exception as e:
            log.warning("stock_context board(%s) 失败: %s", symbol, e)

        try:
            spot = f_spot.result()
            ctx["spot"] = spot
            ctx["name"] = spot.get("name") or ctx.get("name") or symbol
        except Exception as e:
            log.warning("stock_context spot(%s) 失败: %s", symbol, e)
            ctx["spot"] = None
            ctx["name"] = ctx.get("name") or symbol

        try:
            ctx["indicators"] = f_ind.result()
        except Exception as e:
            log.warning("stock_context indicators(%s) 失败: %s", symbol, e)
            ctx["indicators"] = None

        ctx.update(industry=industry, concepts=concepts, board_today=board_today)
        # 板块新闻依赖 industry 结果，独立容错降级 None
        f_bnews = ex.submit(_industry_news, industry) if industry else None
        ctx["fund_flow"] = f_ff.result()
        ctx["news"] = f_news.result()
        try:
            ctx["board_news"] = f_bnews.result() if f_bnews else None
        except Exception as e:
            log.warning("stock_context board_news(%s) 失败: %s", symbol, e)
            ctx["board_news"] = None
        try:
            ctx["halted"] = f_halt.result()
        except Exception as e:
            log.warning("stock_context halted(%s) 失败: %s", symbol, e)
            ctx["halted"] = False
        return ctx
    finally:
        ex.shutdown(wait=False)


def full_snapshot(symbol: str) -> dict:
    """个股 + 市场环境 + 市场脉动证据的完整快照（LLM 分析输入），三路并行。"""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_stock = ex.submit(stock_context, symbol)
        f_market = ex.submit(market_overview)
        f_pulse = ex.submit(market_pulse)
        return {"stock": f_stock.result(), "market": f_market.result(), "pulse": f_pulse.result()}
