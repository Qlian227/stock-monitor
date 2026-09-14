"""A股交易日历：腾讯上证指数日K推导（每个交易日必有一根指数K线），失败降级为"周一至周五"。

不用 akshare 新浪日历：其内部用 py_mini_racer 跑 JS 解密，而本机服务进程里 V8 沙箱
初始化会触发 PartitionAlloc CHECK 失败、SIGTRAP 杀死整个进程（2026-09-13 15:54 与
2026-09-14 00:01 两次崩溃报告同签名，均发生在调度线程首次拉取交易日历时；独立进程
不复现）。指数日K走既有 kline 数据源，纯 httpx。

口径：日历由已收K线推导，当天K线开盘后才出现。若缓存里没有"今天"，刷新间隔缩短到
_REFRESH_TTL，并辅以指数快照更新时间确认（集合竞价 09:15 起 f124 即为今天，此时即可
把今天补进日历）——否则盘前启动的服务整白天认不出交易日，调度任务会被静默跳过。
确认失败或窗口外按"非交易日"处理，宁可少跑一轮也不误跑。窗口约 2.5 年，覆盖 T+5
复盘与持仓天数统计；更早的历史日期查不到（返回 False），现无调用方依赖。
"""
import logging
import time
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

_CAL_BARS = 640  # 指数日K根数 ≈ 2.5 年交易日
_CAL_MIN_DAYS = 2  # 洗出荒谬响应的下限；空响应在 fetch_kline 内已抛错
_CAL_TTL = 12 * 3600  # 日历含"今天"时的缓存时长
_REFRESH_TTL = 300  # 缓存缺"今天"时的刷新间隔（08:30–19:00 才生效，避免整夜空转）
_REFRESH_WINDOW = (830, 1900)  # 缺"今天"时允许刷新的本地时间窗口 hhmm
_FAIL_BACKOFF = 300  # 刷新失败后的重试退避，避免故障期每次调用都打满网络重试
_cache: tuple[float, tuple[str, ...]] | None = None
_last_fail = 0.0


def _refresh_days(today: str) -> tuple[str, ...]:
    from .datasource import kline

    df = kline.fetch_kline("sh000001", bars=_CAL_BARS, fq="")
    days = [str(d) for d in df["date"].tolist()]
    if len(days) < _CAL_MIN_DAYS:
        raise ValueError(f"指数日K仅 {len(days)} 根")
    hm = datetime.now().hour * 100 + datetime.now().minute
    if today not in days and _REFRESH_WINDOW[0] <= hm <= _REFRESH_WINDOW[1]:
        # 当日K线尚未生成（盘前/早盘）：用指数快照更新时间确认今天是否交易日。
        # 集合竞价 09:15 起快照时间戳即为今天，确认后立即补进日历，
        # 否则 09:25 做T计划等当日任务在盘前启动的服务上会被静默跳过。
        try:
            from .datasource import em

            if em.index_update_date() == today:
                days.append(today)
        except Exception as e:
            log.debug("指数快照交易日确认失败: %s", e)
    return tuple(days)


def trade_dates() -> tuple[str, ...]:
    """交易日（升序，YYYY-MM-DD）。缓存缺"今天"时短间隔刷新；失败降级为工作日序列。"""
    global _cache, _last_fail
    now = time.monotonic()
    today = datetime.now().strftime("%Y-%m-%d")
    if _cache is not None:
        ttl = _CAL_TTL if today in _cache[1] else _REFRESH_TTL
        in_window = _REFRESH_WINDOW[0] <= datetime.now().hour * 100 + datetime.now().minute <= _REFRESH_WINDOW[1]
        if now - _cache[0] < (ttl if in_window else _CAL_TTL):
            return _cache[1]
        if now - _last_fail < _FAIL_BACKOFF:
            return _cache[1]  # 刚失败过，退避期内直接用旧值
    try:
        days = _refresh_days(today)
    except Exception as e:
        _last_fail = now
        if _cache is not None:
            log.warning("交易日历刷新失败，沿用旧缓存: %s", e)
            return _cache[1]
        log.warning("交易日历获取失败，降级为工作日: %s", e)
        days = []
        d = datetime(2020, 1, 1)
        while d < datetime(2030, 1, 1):
            if d.weekday() < 5:
                days.append(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
        return tuple(days)
    _cache = (now, days)
    _last_fail = 0.0
    return days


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
