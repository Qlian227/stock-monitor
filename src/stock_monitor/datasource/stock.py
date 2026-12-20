"""A股个股数据统一门面：K线自动切源，快照/资金流走东财（快照断连时腾讯兜底）。"""
import logging
import math
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta

import pandas as pd

from .. import cache, monitor, trading_days
from . import em, kline, local

log = logging.getLogger(__name__)


def normalize_symbol(symbol: str) -> tuple[str, str]:
    """'600519' -> ('600519', 'sh')；支持带 sh/sz/bj 前缀或 6 位纯数字。"""
    s = symbol.strip().lower()
    if s[:2] in ("sh", "sz", "bj") and len(s) == 8 and s.isascii() and s[2:].isdigit():
        return s[2:], s[:2]
    if len(s) == 6 and s.isascii() and s.isdigit():
        prefix = kline._qt_symbol(s)[:2]
        return s, prefix
    raise ValueError(f"无法识别的 A 股代码: {symbol}")


def fetch_daily(symbol: str, bars: int = 140) -> pd.DataFrame:
    """前复权日 K（最近 N 根交易日，升序）。列: date/open/close/high/low/volume。"""
    code, prefix = normalize_symbol(symbol)
    return kline.fetch_kline(prefix + code, bars=bars, fq="qfq")


def closed_daily(symbol: str, *, min_bars=1) -> pd.DataFrame:
    """个股图表与指标共用最近收盘价。仅窗口未同步或非沪深个股时查单股。"""
    from ..instruments import market_index
    from . import history

    code, _ = normalize_symbol(symbol)
    snapshot = cache.peek("listings:market")
    day = history.expected_day(snapshot)
    cutoff = history.cutoff()
    covered = code.startswith(("00", "30", "60", "68"))
    quote = None
    if covered and snapshot and snapshot["date"] == day:
        row = market_index(snapshot).get(code)
        if not row:
            raise history.HistoryUnavailable("当日停牌或缺少收盘报价")
        quote = row["f2"]

    def checked(frame):
        if frame.empty or not frame["volume"].iloc[-1] > 0:
            raise history.HistoryUnavailable("最新已收盘日线缺失或停牌")
        latest = str(frame["date"].iloc[-1])[:10]
        if day and latest < day:
            raise history.HistoryUnavailable(f"个股日线滞后于最近收盘日 {day}")
        if latest == day and quote is not None:
            if not abs(quote - frame["close"].iloc[-1]) <= history.CLOSE_TOLERANCE:
                raise history.HistoryUnavailable("个股收盘报价与日线不一致")
        return frame

    if covered and day:
        try:
            window = history.window(day, bars=history.HORIZON, partial=True)
        except history.HistoryUnavailable:
            pass
        else:
            frame = checked(window.frame(code))
            # 次新、停牌后复牌都只保留实际连续尾段，不用跨缺口的单股历史补齐。
            if len(window.dates) >= min_bars or len(frame) < len(window.dates):
                return frame
            if quote is None:
                quote = frame["close"].iloc[-1]

    key = f"closed:{code}"
    version = (cutoff, day, quote)

    def load():
        frame = fetch_daily(code)
        closed = frame[frame["date"].astype(str).str[:10] <= cutoff].tail(history.HORIZON)
        return version, checked(closed)

    # 并发请求等待旧行情加载时，收盘日或快照可能已经更新。
    for _ in range(2):
        actual, frame = cache.cached(key, 300, load)
        if actual == version:
            return frame
        cache.invalidate(key)
    raise history.HistoryUnavailable("行情已更新，暂未取得同日收盘价")


def remember_closes(symbol, frame):
    """只供板块图复用页面刚取过的日 K，不替代分析、交易或全市场任务的行情。"""
    if len(frame) >= 61 and "date" in frame and "close" in frame:
        tail = frame.tail(61)
        cache.store(f"chart:{symbol}", 120, {"dates": tail["date"].astype(str).tolist(),
                                            "closes": tail["close"].tolist()})


# 单股查询不能在主源两次超时后才开始请求备用行情。两个小池独立限并发。
_primary = ThreadPoolExecutor(max_workers=4, thread_name_prefix="spot-em")
_secondary = ThreadPoolExecutor(max_workers=4, thread_name_prefix="spot-qq")


def _now():
    return datetime.now(local.CN)


def _weekday(now):
    """切源时仅用时钟做快速判断。实际分析还须核实交易日。"""
    day = now.date() - timedelta(days=int((now.hour, now.minute) < (9, 30)))
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day.isoformat()


def analysis_day(now):
    """盘前或明确休市时取最近交易日。未知工作日不能按休市处理。"""
    today = now.date().isoformat()
    if (now.hour, now.minute) >= (9, 30):
        opened = trading_days.is_trade_date(today)
        if opened is None:
            return None
        if opened:
            return today
    prior = next((d for d in reversed(trading_days.trade_dates()) if d < today), None)
    if not prior:
        return None
    # 例如周六只拿到了周四日历，无法确认周五是否开市。
    previous = _weekday(now.replace(hour=8))
    if prior < previous and trading_days.is_trade_date(previous) is not False:
        return None
    return prior


def _timestamp(symbol, row, now):
    if not isinstance(row, dict) or row.get("code") != symbol[-6:]:
        return None
    price, stamp = row.get("price"), row.get("quote_time")
    if not all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in (price, stamp)):
        return None
    if stamp > now.timestamp():
        return None
    when = datetime.fromtimestamp(stamp, local.CN)
    if when.weekday() >= 5 or (row.get("date") and row["date"] != when.date().isoformat()):
        return None
    return when


def spot_basis(symbol, row, now, day):
    """校验源时间而非请求时间。盘中沿用监控鲜度，午休和盘后必须取得对应收盘报价。"""
    when = _timestamp(symbol, row, now)
    if not when or when.date().isoformat() != day:
        return None
    if row.get("stale") or row.get("halted") or row.get("volume") == 0:
        return None
    clock, stamp = now.hour * 100 + now.minute, when.hour * 100 + when.minute
    if when.date() < now.date() or clock >= 1500:
        return "收盘报价" if stamp >= 1500 else None
    if 1130 <= clock < 1300:
        return "午间休市报价" if stamp >= 1130 else None
    return "盘中报价" if monitor.is_fresh(row, now) else None


def plan_basis(symbol, row, now):
    """做T只能用当天有交易的报价。竞价阶段与普通分析的前收日口径分开。"""
    when = _timestamp(symbol, row, now)
    if (
        not when
        or when.date() != now.date()
        or row.get("halted")
        or row.get("stale")
        or row.get("volume") == 0
    ):
        return None
    prev = row.get("prev_close")
    if type(prev) not in (int, float) or not math.isfinite(prev) or prev <= 0:
        return None
    delta = row["price"] - prev
    for name, expected, tolerance in (
        ("change", delta, 0.000001),
        ("pct_change", 100 * delta / prev, 0.005001),
    ):
        value = row.get(name)
        if value is not None and (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or abs(value - expected) > tolerance
        ):
            return None
    if (9, 25) <= (now.hour, now.minute) < (9, 30):
        return "集合竞价报价" if (when.hour, when.minute) >= (9, 25) else None
    return spot_basis(symbol, row, now, now.date().isoformat())


def fetch_spot(symbol: str, *, for_plan=False) -> dict:
    """先问东财，异常、时间不可用或 350ms 未答时补查腾讯。"""
    code, _ = normalize_symbol(symbol)
    pending = {_primary.submit(em.stock_spot, code): "东财"}
    deadline = time.monotonic() + 5
    previous = None
    try:
        backup = False
        while pending:
            timeout = max(0, deadline - time.monotonic()) if backup else .35
            done, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for task in done:
                source = pending.pop(task)
                try:
                    quote = task.result()
                except Exception as exc:
                    log.warning("%s单股报价 %s 失败: %s", source, code, type(exc).__name__)
                    continue
                now = _now()
                when = _timestamp(code, quote, now)
                if not when:
                    continue
                quote = {**quote, "source": source}
                if for_plan:
                    if basis := plan_basis(code, quote, now):
                        return {**quote, "price_basis": basis}
                    continue
                if quote.get("halted") or quote.get("volume") == 0:
                    if when.date().isoformat() == _weekday(now):
                        return {**quote, "halted": True, "stale": True}
                    continue
                if spot_basis(code, quote, now, _weekday(now)):
                    return quote
                if when.date() < now.date() and (not previous or quote["quote_time"] > previous["quote_time"]):
                    previous = quote
            if not backup:
                pending[_secondary.submit(kline.fetch_spot, code)] = "腾讯"
                backup = True
            elif not done:
                break
        if previous:
            now = _now()
            if spot_basis(code, previous, now, analysis_day(now)):
                return previous
        raise ValueError("暂时没有可核验的个股报价")
    finally:
        for task in pending:
            task.cancel()


def fetch_name(symbol: str) -> str:
    return em.stock_profile(symbol)["name"] or symbol


def fetch_fund_flow(symbol: str, days: int = 5) -> list[dict] | None:
    return em.fund_flow(symbol, days)
