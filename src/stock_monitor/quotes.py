"""浏览器、定时监控与预热共享自选快照。行情时间只取自数据源。"""

import logging
import math
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta

from . import cache, monitor
from .datasource import em, kline, local

log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="watch-quotes")
_feeds = ThreadPoolExecutor(max_workers=6, thread_name_prefix="watch-feed")
_lock = threading.Lock()
_running = {}


def _now():
    return datetime.now(local.CN)


def key(symbols):
    return "quotes:" + ",".join(symbols)


def _finite(value):
    if type(value) in (int, float) and -1e18 < value < 1e18 and math.isfinite(value):
        return value


def _quote(q, source, now):
    price = _finite(q.get("price"))
    if not price or price < 0:
        return None
    high, stamp = _finite(q.get("high")), _finite(q.get("quote_time"))
    if stamp and stamp > now.timestamp():
        return None
    low = _finite(q.get("low"))
    volume, amount, issue = local.turnover(q.get("volume"), q.get("amount"), low, high)
    return {
        "price": price,
        "low": low if low and 0 < low <= price else None,
        "prev_close": _finite(q.get("prev_close")),
        "volume": volume, "amount": amount, "unit_error": q.get("unit_error") or issue,
        "volume_unit": "手", "amount_unit": "元",
        "high": high if high and high >= price else None,
        "pct_change": _finite(q.get("pct_change")),
        "halted": bool(q.get("halted")),
        "name": q.get("name") if isinstance(q.get("name"), str) else None,
        "quote_time": int(stamp) if stamp and stamp > 0 else None,
        "source": source,
    }


def _stale(row, now):
    if not row.get("quote_time") or row["halted"]:
        return True
    if monitor.in_window(now):
        return not monitor.is_fresh(row, now)
    # 休市期间以最近一个工作日为参考，页面保留实际日期。盘中提醒另有严格时间校验。
    day = now.date() - timedelta(days=int((now.hour, now.minute) < (9, 30)))
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return datetime.fromtimestamp(row["quote_time"], local.CN).date() != day


def for_display(quote, *, day=None):
    """首页与研究页共用监控的时间规则。缺少时间可标作旧价，未来的报价不展示。"""
    now = _now()
    if day and day > now.date().isoformat():
        return None
    row = _quote(quote, quote.get("source"), now)
    if row:
        row["stale"] = bool(quote.get("stale")) or _stale(row, now)
        return row


def market_price(row, day):
    return for_display(
        {
            "price": row.get("f2"),
            "low": row.get("f16"), "high": row.get("f15"), "prev_close": row.get("f18"),
            "volume": row.get("f5"), "amount": row.get("f6"), "halted": row.get("halted"),
            "unit_error": row.get("unit_error"),
            "pct_change": row.get("f3"),
            "quote_time": row.get("f124"),
            "source": row.get("source", "东财"),
        },
        day=day,
    )


def _rank(row, now):
    return (
        row["halted"] or not _stale(row, now),
        row["quote_time"] or 0,
        row["halted"],
        (row["pct_change"] is not None) + (row["high"] is not None),
    )


def _batch(symbols, source):
    """按批隔离异常，局部缺行只补缺失部分，不逐股发起请求。"""
    result = {}
    for i in range(0, len(symbols), 300):
        batch = symbols[i : i + 300]
        try:
            data = em.batch_spot(batch, quick=True) if source == "东财" else kline.batch_spot(batch)
            now = _now()
            for symbol in batch:
                raw = data.get(symbol)
                if not isinstance(raw, dict) or raw.get("code", symbol) != symbol or raw.get("stale"):
                    continue
                if isinstance(raw.get("industry"), str) and raw["industry"]:
                    cache.store(f"industry:{symbol}", 3600, raw["industry"])
                if row := _quote(raw, source, now):
                    result[symbol] = row
        except Exception as exc:
            log.warning("%s批量报价不可用: %s", source, type(exc).__name__)
    return result


def _view(symbols, current, *, pending=False):
    """旧快照只用于展示。切源或变更自选集合时，不把慢源的旧价覆盖到新价上。"""
    now, rows, notify = _now(), {}, {}
    with _lock:
        for symbol in symbols:
            last_key = f"watch-last:{symbol}"
            last, row = cache.peek(last_key), current.get(symbol)
            if last and (not row or _rank(last, now) > _rank(row, now)):
                rows[symbol] = {**last, "stale": True}
            elif row:
                rows[symbol] = {**row, "stale": _stale(row, now)}
                if not pending:
                    notify[symbol] = rows[symbol]
                    cache.store(last_key, 7 * 86400, row)
    sources = {q["source"] for q in rows.values()}
    source = "多源" if len(sources) > 1 else next(iter(sources), None)
    if notify:
        try:
            monitor.evaluate(notify, source)
        except Exception:
            log.exception("站内提醒记录失败")
    return {
        "quotes": rows,
        "source": source,
        "pending": pending,
        "time": now.strftime("%m-%d %H:%M:%S") if current else None,
    }


def _needs_backup(row, now):
    if not row:
        return True
    if row["halted"]:
        return False
    # 盘中如果主源已落后一分钟，先比较另一源。即使备源也失败，仍按监控窗口判定新鲜度。
    return (
        _stale(row, now)
        or row["high"] is None
        or row["pct_change"] is None
        or monitor.in_window(now)
        and now.timestamp() - row["quote_time"] > 60
    )


def current(symbols, *, preview_key=None):
    """同一批多源报价。盯价只要本轮结果，不读常驻展示缓存、不触发其他提醒。"""
    # 东财正常时只发一次请求。首源迟迟未应答时启动腾讯，避免串行等待两次超时。
    primary = _feeds.submit(_batch, symbols, "东财")
    try:
        data = primary.result(timeout=0.35)
        now = _now()
        missing = [s for s in symbols if _needs_backup(data.get(s), now)]
    except TimeoutError:
        missing = symbols
    if missing:
        secondary = _feeds.submit(_batch, missing, "腾讯")
        ready, pending = wait((primary, secondary), return_when=FIRST_COMPLETED)
        if preview_key and pending and (early := next(iter(ready)).result()):
            cache.store(preview_key, 0, _view(symbols, early, pending=True))
        data, extra = primary.result(), secondary.result()
        now = _now()
        for symbol, other in extra.items():
            if symbol not in data or _rank(other, now) > _rank(data[symbol], now):
                data[symbol] = other
    return data


def _fetch(symbols, k):
    result = _view(symbols, current(symbols, preview_key=k))
    if not result["quotes"]:
        raise ValueError("无有效自选报价")
    return result


def snapshot(symbols: list[str]):
    """同一组自选仅一个在途请求。慢源超过 250ms 先返回已就绪行，后台继续补齐并判定提醒。"""
    symbols = sorted(set(symbols))
    if not symbols:
        return _view([], {})
    k = key(symbols)

    def refresh():
        try:
            return cache.cached_fallback(k, 12, lambda: _fetch(symbols, k), lambda: None, neg_ttl=10)
        finally:
            with _lock:
                _running.pop(k, None)

    with _lock:
        if cached := cache.peek(k):
            return cached
        if cache.failed(k):
            return None
        if k not in _running:
            _running[k] = _pool.submit(refresh)
        future = _running[k]
    try:
        initial = cache.peek_stale(k)
        return future.result(timeout=0.02 if initial and initial["pending"] else 0.25)
    except TimeoutError:
        interim = cache.peek_stale(k)
        if interim and (interim["pending"] or cache.peek(k)):
            return interim
        return _view(symbols, {}, pending=True)
