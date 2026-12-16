"""沪深收盘日线。按交易日保存原始文件，所有股票共享同一组日期及连续复权矩阵。"""
import io
import json
import logging
import threading
import time
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
from zlib import crc32

import httpx
import numpy as np
import pandas as pd

from .. import trading_days
from . import local

_DAILY_URL = "https://money-tree.eyunzhu.com/daily_kline/date/{}.csv"
HORIZON = 121  # 120 个交易日收益需要 121 个收盘点
CLOSE_TOLERANCE = .005 + 1e-10  # 允许半分以内的来源舍入差
_MIN_SYMBOLS = 4600
_INTERVAL = 15
_FIELDS = ("open", "high", "low", "close", "volume", "amount")
_ARCHIVE = "market-bars-v1.npz"
_calendar_lock = threading.Lock()
_download_lock = threading.Lock()
_build_lock = threading.Lock()
_next_request = 0.0


class HistoryUnavailable(ValueError):
    """请求区间不完整，不能发布本次研究结果。"""


class DailyNotPublished(HistoryUnavailable):
    """严格全量窗口只差末日，原始来源尚未发布该文件。"""

    def __init__(self, day):
        self.day = day
        super().__init__(f"{day} 日线尚未发布，可稍后续传")


@dataclass(frozen=True)
class _Bars:
    """数组行为股票，列为交易日。量为手、额为元，交易中断处不补价。"""
    dates: tuple[str, ...]
    symbols: tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray


@dataclass(frozen=True)
class Panel(_Bars):
    """逐日原始行情和当时已知的涨跌幅（1 表示 1%），不以后续出席情况过滤。"""
    previous: np.ndarray
    pct_change: np.ndarray


@dataclass(frozen=True)
class Window(_Bars):
    """连续复权价格锚定最后一个已收盘交易日。"""
    complete: np.ndarray

    def frame(self, symbol: str) -> pd.DataFrame:
        """返回该股连续有效的尾段。次新只显示实有样本，最新日停牌则返回空表。"""
        i = bisect_left(self.symbols, symbol)
        if i >= len(self.symbols) or self.symbols[i] != symbol:
            return pd.DataFrame(columns=("date", *_FIELDS))
        valid = np.isfinite(self.close[i])
        frame = pd.DataFrame({"date": np.asarray(self.dates)[valid],
                              **{k: getattr(self, k)[i, valid] for k in _FIELDS}})
        frame.attrs["source"] = "Money Tree 日线（昨收衔接）"
        return frame


def _calendar(path: Path, today: str) -> list[str]:
    try:
        days = json.loads(path.read_bytes())
        if _valid_calendar(days, today):
            return days
    except (OSError, ValueError, TypeError):
        pass
    return []


def _valid_calendar(days, today):
    # trading_days 的网络故障估算表中包含未来工作日，不能用于历史计算。
    try:
        return (isinstance(days, list) and bool(days) and days[-1] <= today and days == sorted(set(days))
                and all(len(d) == 10 and d[4] == d[7] == "-" and date.fromisoformat(d).weekday() < 5
                        for d in days))
    except (ValueError, TypeError):
        return False


def _refresh_calendar(path, asof, today):
    new = list(trading_days.trade_dates())
    if not _valid_calendar(new, today) or asof not in new:
        raise HistoryUnavailable("指数交易日与行情不一致")
    with _calendar_lock:
        previous = _calendar(path, today)
        if previous and previous[-1] > new[-1]:
            raise HistoryUnavailable("指数交易日早于本地日历")
        if previous and new[0] <= previous[-1]:
            # 校验整个交集，短窗口请求也不能截断已有长窗口。
            offset = bisect_left(previous, new[0])
            overlap = [d for d in new if previous[0] <= d <= previous[-1]]
            if previous[offset:] != overlap:
                raise HistoryUnavailable("指数历史交易日与本地日历冲突")
            new = previous[:offset] + new
        if len(new) < len(previous):
            raise HistoryUnavailable("指数历史交易日不足，保留现有日历")
        local.write_json(path, new[-(HORIZON + 1):])
    return new


def cutoff() -> str:
    """末根收盘日 K 允许的最晚自然日。"""
    now = datetime.now(local.CN)
    return (now.date() - timedelta(days=int(now.hour < 16))).isoformat()


def _days(folder, asof, bars, sync, partial):
    now = datetime.now(local.CN)
    today = now.date().isoformat()
    if not 1 <= bars <= HORIZON or asof > today:
        raise HistoryUnavailable("日线请求日期或长度超出范围")
    path = folder.parent / "close-dates.json"
    dates = _calendar(path, today)
    intraday = asof == today and now.hour < 16
    if intraday and now.weekday() < 5 and dates and dates[-1] != asof:
        # 今日批量行情已经确认开市，昨天（周一则取上周五）的收盘日历可直接复用。
        previous = now.date() - timedelta(days=3 if now.weekday() == 0 else 1)
        if dates[-1] == previous.isoformat():
            dates.append(asof)
    if sync and (asof not in dates or dates.index(asof) + 1 - intraday < bars):
        dates = _refresh_calendar(path, asof, today)
    if asof not in dates:
        raise HistoryUnavailable("日线交易日未同步")
    end = dates.index(asof) + 1 - intraday
    if not end or (end < bars and not partial):
        raise HistoryUnavailable("交易日不足，请先同步历史行情")
    return tuple(dates[max(0, end - bars):end])


def closed_days() -> list[str]:
    """本地交易日历中的已收盘日期。即使行情文件未补齐也可读取，缺日历时返回空列表。"""
    root = local.market_dir()
    now = datetime.now(local.CN)
    today = now.date().isoformat()
    dates = _calendar(root / "close-dates.json", today)
    if dates and dates[-1] == today and now.hour < 16:
        dates.pop()
    return dates


def expected_day(snapshot) -> str | None:
    """最近应有收盘价的交易日。当天文件尚未落盘也不能用更早的报价冒充。"""
    dates = closed_days()
    day = dates[-1] if dates else ""
    quoted = (snapshot or {}).get("date") or ""
    return quoted if day < quoted <= cutoff() else day or None


def status() -> dict:
    """仅列举本地日线文件。日期及覆盖校验在实际读取时进行。"""
    root = local.market_dir()
    dates = closed_days()
    available = {p.stem for p in (root / "market-days").glob("*.csv")}
    saved = [day for day in dates[-HORIZON:] if day in available]
    return {"total": HORIZON, "done": len(saved), "missing": HORIZON - len(saved),
            "first_day": saved[0] if saved else None, "last_day": saved[-1] if saved else None}


def _parse(content: bytes, day: str):
    """只接收日期、交易所、价格区间和覆盖数量均通过检查的日文件。"""
    try:
        table = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig",
                            usecols=["symbol", "trade_date", "open", "high", "low", "close",
                                     "pre_close", "vol", "amount", "change", "pct_chg"],
                            dtype={"symbol": str, "trade_date": str})
    except (ValueError, UnicodeError) as exc:
        raise HistoryUnavailable(f"{day} 行情文件格式异常") from exc
    if table["trade_date"].isna().any() or not table["trade_date"].eq(day.replace("-", "")).all():
        raise HistoryUnavailable(f"{day} 行情日期不符")
    table = table[table.symbol.str.fullmatch(r"(?:(?:00|30)[0-9]{4}\.SZ|(?:60|68)[0-9]{4}\.SH)", na=False)]
    if table.symbol.duplicated().any():
        raise HistoryUnavailable(f"{day} 证券代码重复")
    try:
        values = table[["open", "high", "low", "close", "vol", "amount", "pre_close"]].to_numpy(dtype=float)
        change = table.change.to_numpy(dtype=float)
        pct = table.pct_chg.to_numpy(dtype=float)
    except ValueError as exc:
        raise HistoryUnavailable(f"{day} 日线数值异常") from exc
    o, h, l, c, volume, amount, previous = values.T
    good = (np.isfinite(values[:, :5]).all(axis=1) & np.isfinite(previous)
            & (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c))
            & (volume > 0) & (previous > 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        # 千元 ÷ 手 × 10 即每股成交均价，单位或价格错位时应超出当日区间。
        average = amount * 10 / volume
        good &= np.isnan(amount) | ((amount > 0) & (average >= l - .01) & (average <= h + .01))
        good &= np.isnan(change) | (np.abs(c - previous - change) <= .01)
        good &= np.isnan(pct) | (np.abs((c / previous - 1) * 100 - pct) <= .01)
    if good.sum() < _MIN_SYMBOLS:
        raise HistoryUnavailable(f"{day} 全市场日线不完整")
    # 来源成交额以千元计且允许缺失。金额和成交量不复权。
    values = values[good]
    values[:, 5] *= 1000
    return table.symbol[good].str[:6].to_numpy(dtype=np.int32), values


def _stamp(path):
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size
    except FileNotFoundError:
        return None


def panel_signature() -> tuple:
    """最近连续日线文件的日期和签名，不读价格或联网。与 panel() 的尾段对齐。"""
    folder = local.market_dir() / "market-days"
    files = []
    for day in reversed(closed_days()):
        stamp = _stamp(folder / f"{day}.csv")
        if stamp is None:
            if files:
                break
            continue
        files.append((day, stamp))
        if len(files) == HORIZON:
            break
    return tuple(reversed(files))


@lru_cache(maxsize=1)
def _saved_days(path, archive_stamp):
    """可丢弃的跨进程数字缓存。逐日绑定源文件签名和数组校验值，禁用 pickle。"""
    if not archive_stamp:
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            saved = {}
            for name in archive.files:
                day, *stamp, checksum = name.split("_")
                data = archive[name]
                if (len(stamp) != 4 or data.dtype != np.float64 or data.ndim != 2
                        or data.shape[1] != 8 or len(data) < _MIN_SYMBOLS
                        or not data.flags.c_contiguous or crc32(data) != int(checksum)
                        or not ((data[:, 0] >= 0) & (data[:, 0] < 1_000_000)).all()):
                    return {}
                saved[day] = (tuple(map(int, stamp)), data[:, 0].astype(np.int32), data[:, 1:])
            return saved
    except (OSError, ValueError, TypeError, EOFError, BadZipFile):
        return {}


@lru_cache(maxsize=HORIZON + 1)
def _daily(path, stamp):
    # stamp 属于缓存键，替换文件后下次读取自动刷新，增量同步只解析新交易日。
    archive = path.parent.parent / _ARCHIVE
    saved = _saved_days(archive, _stamp(archive)).get(path.stem)
    if saved and saved[0] == stamp:
        return saved[1:]
    return _parse(path.read_bytes(), path.stem)


def _save_days(folder, files):
    """只在后台增量同步成功后更新。月度任务不能丢掉之前的长窗口。"""
    archive = folder.parent / _ARCHIVE
    saved = _saved_days(archive, _stamp(archive))
    changed = {p.stem: (stamp, *_daily(p, stamp)) for p, stamp in files
               if p.stem not in saved or saved[p.stem][0] != stamp}
    if not changed:
        return
    days = saved | changed
    days = {d: days[d] for d in sorted(days)[-(HORIZON + 1):]}
    try:
        with NamedTemporaryFile(dir=folder.parent, delete_on_close=False) as f:
            arrays = {}
            for day, (stamp, codes, values) in days.items():
                data = np.column_stack((codes, values))
                key = "_".join((day, *map(str, stamp), str(crc32(data))))
                arrays[key] = data
            np.savez(f, **arrays)
            f.close()
            Path(f.name).replace(archive)
    except OSError as exc:
        logging.getLogger(__name__).warning("日线数字缓存写入失败，继续使用原始文件: %s", exc)


def _download(path, previous_stamp):
    global _next_request
    import fcntl
    with _download_lock, (path.parent.parent / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _stamp(path) != previous_stamp and path.exists():
            _daily(path, _stamp(path))
            return
        delay = _next_request - time.monotonic()
        if delay > _INTERVAL:
            raise HistoryUnavailable("日线源限流，已保存完成的交易日，请稍后续传")
        if delay > 0:
            time.sleep(delay)
        _next_request = time.monotonic() + _INTERVAL
        day = path.stem
        try:
            with httpx.Client(timeout=15, follow_redirects=True) as client:
                response = client.get(_DAILY_URL.format(day.replace("-", "")))
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                _next_request = time.monotonic() + max(60, int(retry) if retry.isdigit() else 0)
                raise HistoryUnavailable("日线源限流，已保存完成的交易日，请稍后续传")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HistoryUnavailable(f"{day} 日线暂不可用，可稍后续传") from exc
        _parse(response.content, day)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as f:
            f.write(response.content)
            f.close()
            Path(f.name).replace(path)


@lru_cache(maxsize=2)
def _assemble(files):
    daily = [_daily(path, stamp) for path, stamp in files]
    # 六位交易代码直接映射到矩阵行，避免对每条行情重复排序和二分查找。
    index = np.full(1_000_000, -1, dtype=np.int32)
    for symbols, _ in daily:
        index[symbols] = 0
    codes = np.flatnonzero(index >= 0)
    index[codes] = np.arange(len(codes))
    data = np.full((7, len(codes), len(daily)), np.nan)
    for col, (symbols, values) in enumerate(daily):
        data[:, index[symbols], col] = values.T
    dates = tuple(path.stem for path, _ in files)
    symbols = tuple(f"{s:06}" for s in codes)
    close, previous = data[3], data[6]
    pct_change = np.round((close / previous - 1) * 100, 8)
    data.flags.writeable = pct_change.flags.writeable = False
    raw = Panel(dates, symbols, *data, pct_change)

    # 除权日将之前的价格乘以 当日昨收 / 上日原始收盘。缺失交易日使之前的链条失效。
    factors = np.cumprod((previous[:, 1:] / close[:, :-1])[:, ::-1], axis=1)[:, ::-1]
    adjusted = data[:4].copy()
    adjusted[:, :, :-1] *= factors
    # 以十位小数消除连乘尾差，除权日的平盘不应翻转成上涨或下跌。
    np.round(adjusted, 10, out=adjusted)
    complete = np.isfinite(adjusted[3]).all(axis=1)
    adjusted.flags.writeable = complete.flags.writeable = False
    return Window(dates, symbols, *adjusted, raw.volume, raw.amount, complete), raw


def _load(asof, bars, sync, progress, partial):
    folder = local.market_dir() / "market-days"
    if sync:
        folder.mkdir(parents=True, exist_ok=True)
    days = _days(folder, asof, bars, sync, partial)
    files, missing = [], []
    for day in reversed(days):
        path = folder / f"{day}.csv"
        stamp = _stamp(path)
        if stamp is not None:
            try:
                with _build_lock:
                    _daily(path, stamp)
            except HistoryUnavailable:
                if not sync and not (partial and files):
                    raise
            else:
                files.append((path, stamp))
                continue
        if not sync:
            if partial and files:
                break
            raise HistoryUnavailable(f"{day} 日线尚未同步")
        missing.append((path, stamp))

    if progress:
        progress(len(files), len(days))
    for path, stamp in missing:
        try:
            _download(path, stamp)
        except HistoryUnavailable as exc:
            cause = exc.__cause__
            if (not partial and len(days) == HORIZON and len(missing) == 1
                    and path.stem == asof == days[-1] and stamp is None
                    and isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 404
                    and not cause.response.history
                    and str(cause.request.url) == _DAILY_URL.format(asof.replace("-", ""))):
                raise DailyNotPublished(asof) from exc
            raise
        files.append((path, _stamp(path)))
        if progress:
            progress(len(files), len(days))
    with _build_lock:
        result = _assemble(tuple(sorted(files)))
        if sync:
            _save_days(folder, files)
        return result


def window(asof: str, bars: int = 21, *, sync=False, progress=None, partial=False) -> Window:
    """升序收盘日线。默认只读，后台显式 sync 才允许补齐日历和行情文件。

    partial 仅供个股图表或显示实际可用天数的界面；严格筛选使用完整窗口。
    """
    return _load(asof, bars, sync, progress, partial)[0]


def panel(asof: str | None = None, bars: int = HORIZON) -> Panel:
    """只读本地连续文件尾段，保留每个历史交易日实际出现的股票。"""
    day = asof or status()["last_day"]
    if not day:
        raise HistoryUnavailable("尚未同步本地日线")
    return _load(day, bars, sync=False, progress=None, partial=True)[1]


def latest_closed():
    """实时批量接口不可用时，依旧可用经核验的指数日历同步日线。"""
    end = cutoff()
    days = [d for d in trading_days.trade_dates() if d <= end]
    if not days:
        from . import listings
        day = listings.market_snapshot()["date"]
        if day > end:
            raise HistoryUnavailable("无法确认最近收盘交易日")
        return day
    return days[-1]


def catch_up():
    """供启动、唤醒和网络恢复后补缺。多个账号只允许一处执行下载。"""
    import fcntl
    from .. import cache
    root = local.market_dir()
    root.mkdir(exist_ok=True, parents=True)
    from os import utime
    path = root / ".catchup.lock"
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if lock.tell() and 0 <= time.time() - path.stat().st_mtime < 240:
            return
        if not lock.tell():
            lock.write("1")
            lock.flush()
        utime(path, None)
        day = latest_closed()
        state = status()
        if state["last_day"] == day and not state["missing"]:
            return
        window(day, HORIZON, sync=True)
        for prefix in ("research:", "retry:research:", "listings:", "study:", "ind:", "stock:facts:"):
            cache.invalidate(prefix)
    # 释放公共补齐锁后才刷新派生数据。缺失或失败不能发布为新收盘。
    from ..scheduler import after_daily_sync
    after_daily_sync()
