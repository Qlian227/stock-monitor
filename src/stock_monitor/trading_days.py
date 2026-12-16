"""沪深交易日历。指数日 K 与当日指数时间戳确认开市，离线只读已核实日期。

日 K 尚未出现时，从集合竞价起可用指数快照的更新时间确认今天开市。
未确认的工作日不能触发自动任务，也不能当成已确认的休市日。
"""
import logging
import threading
import time
from bisect import bisect_right
from datetime import date, datetime

from .datasource.local import CN

log = logging.getLogger(__name__)

_CAL_BARS = 640
_CAL_TTL = 12 * 3600
_REFRESH_TTL = 60
_REFRESH_WINDOW = (830, 1900)
_FAIL_BACKOFF = 60
_cache: tuple[float, tuple[str, ...]] | None = None
_last_fail = 0.0
_refresh_lock = threading.Lock()


def _in_window() -> bool:
    now = datetime.now(CN)
    return _REFRESH_WINDOW[0] <= now.hour * 100 + now.minute <= _REFRESH_WINDOW[1]


def _local_dates() -> tuple[str, ...]:
    # history 也使用交易日历同步行情。closed_days 仅校验、读取本地文件，不刷新日历。
    from .datasource.history import closed_days

    return tuple(closed_days())


def _refresh_days(today: str) -> tuple[str, ...]:
    from .datasource import em, kline

    df = kline.fetch_kline("sh000001", bars=_CAL_BARS, fq="")
    days = [str(d) for d in df["date"]]
    if (len(days) < 2 or days[-1] > today or days != sorted(set(days))
            or any(date.fromisoformat(d).weekday() >= 5 for d in days)):
        raise ValueError("指数交易日缺失或日期无效")
    if days[-1] < today and date.fromisoformat(today).weekday() < 5 and _in_window():
        try:
            if em.index_update_date() == today:
                days.append(today)
        except Exception as exc:
            log.debug("指数快照交易日确认失败: %s", exc)
    return tuple(days)


def trade_dates() -> tuple[str, ...]:
    """仅返回已确认的交易日。日历冷启动失败时使用本地收盘日期，缺失则返回空。"""
    global _cache, _last_fail
    with _refresh_lock:
        now = time.monotonic()
        today = datetime.now(CN).date().isoformat()
        if _last_fail and now - _last_fail < _FAIL_BACKOFF:
            return _cache[1] if _cache else _local_dates()
        if _cache:
            ttl = _REFRESH_TTL if today not in _cache[1] and _in_window() else _CAL_TTL
            if now - _cache[0] < ttl:
                return _cache[1]
        try:
            days = _refresh_days(today)
        except Exception as exc:
            _last_fail = time.monotonic()
            log.warning("指数交易日历刷新失败，仅使用已确认日期: %s", exc)
            return _cache[1] if _cache else _local_dates()
        _cache = (now, days)
        _last_fail = 0.0
        return days


def is_trade_date(date: str) -> bool | None:
    """日期超出已知日历时返回未知。自动任务只在明确为 True 时执行。"""
    if datetime.fromisoformat(date).weekday() >= 5:
        return False
    days = trade_dates()
    if not days or not days[0] <= date <= days[-1]:
        return None
    return date in days


def next_trade_date(date: str) -> str | None:
    days = trade_dates()
    n = bisect_right(days, date)
    return days[n] if n < len(days) else None


def trade_days_between(start: str, end: str) -> int:
    """只按已核实的本地日历计算 (start, end]。持仓分析不触发联网刷新。"""
    if any(date.fromisoformat(d).isoformat() != d for d in (start, end)):
        raise ValueError("持仓日期无效")
    today = datetime.now(CN).date().isoformat()
    cache = _cache
    dates = cache[1] if cache else ()
    if not dates or not dates[0] <= start <= end <= dates[-1] <= today:
        dates = _local_dates()
    if not dates or not dates[0] <= start <= end <= dates[-1] <= today:
        raise ValueError("已核实的交易日历未覆盖持仓区间")
    return bisect_right(dates, end) - bisect_right(dates, start)
