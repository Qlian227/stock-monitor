"""A股交易日历：akshare 新浪交易日历，失败降级为"周一至周五"。"""
import logging
from datetime import datetime, timedelta
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def trade_dates() -> tuple[str, ...]:
    """全部交易日（升序，YYYY-MM-DD）。接口失败降级为工作日序列。"""
    try:
        import akshare as ak

        df = ak.tool_trade_date_hist_sina()
        return tuple(str(d) for d in df["trade_date"])
    except Exception as e:
        log.warning("交易日历获取失败，降级为工作日: %s", e)
        days = []
        d = datetime(2020, 1, 1)
        while d < datetime(2030, 1, 1):
            if d.weekday() < 5:
                days.append(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
        return tuple(days)


def is_trade_date(date: str) -> bool:
    return date in set(trade_dates())


def next_trade_date(date: str) -> str | None:
    days = trade_dates()
    for d in days:
        if d > date:
            return d
    return None


def trade_days_between(start: str, end: str) -> int:
    """(start, end] 区间内的交易日数。"""
    return sum(1 for d in trade_dates() if start < d <= end)
