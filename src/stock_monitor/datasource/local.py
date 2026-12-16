"""单机行情目录与收盘缓存。每类数据只保留最近一份已核对日期的快照。"""
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from ..config import get_settings

log = logging.getLogger(__name__)
CN = ZoneInfo("Asia/Shanghai")


def write_json(path, data):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete_on_close=False) as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.close()
        Path(f.name).replace(path)


def _close_day(now):
    """工作日 09:00–16:30 不读写收盘缓存。节假日若日期不符，仍正常请求。"""
    if now.weekday() < 5 and 900 <= now.hour * 100 + now.minute < 1630:
        return None
    day = now.date() - timedelta(days=int(now.hour < 9))
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day.isoformat()


def close_path(key: str) -> Path:
    return market_dir() / f"close-{key}.json"


def at_close(key, fetch, date_of):
    day = _close_day(datetime.now(CN))
    if not day:
        return fetch()
    path = close_path(key)
    try:
        saved = json.loads(path.read_bytes())
        if date_of(saved) == day:
            return saved
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        pass
    data = fetch()
    if date_of(data) == day:
        try:
            write_json(path, data)
        except (OSError, ValueError) as exc:
            log.warning("收盘缓存写入失败 %s: %s", key, exc)
    return data


def day(stamp):
    return datetime.fromtimestamp(stamp, CN).date().isoformat()


def market_dir():
    settings = get_settings()
    return Path(settings.market_data_dir) if settings.market_data_dir else Path(settings.db_path).parent


def public_snapshot(key, load, ttl=50, *, accept=None, publish=True):
    """进程间只共享公共行情。锁内二次检查，采集失败绝不把旧数据写回实时缓存。"""
    import fcntl
    import time

    folder = market_dir()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"live-{key}.json"
    with (folder / f".{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            modified = path.stat().st_mtime
            if accept is not None or 0 <= time.time() - modified < ttl:
                value = json.loads(path.read_bytes())
                if value and (accept is None or accept(value, modified)):
                    return value
        except (OSError, ValueError):
            pass
        value = load()
        if not value:
            raise ValueError(f"{key} 快照为空")
        if not publish:
            return value
        try:
            write_json(path, value)
        except (OSError, ValueError) as exc:
            log.warning("共享快照未保存 %s: %s", key, exc)
        return value


def display_only(key):
    """仅首页展示。返回旧快照及采集时间，不进入分析、筛选、提醒的实时缓存。"""
    for prefix in ("live", "close"):
        path = market_dir() / f"{prefix}-{key}.json"
        try:
            stamp = datetime.fromtimestamp(path.stat().st_mtime, CN)
            value = json.loads(path.read_bytes())
            if not value:
                continue
            if key == "market":
                date = value["date"]
                if not value["rows"] or any(day(r["f124"]) != date for r in value["rows"]):
                    continue
            else:
                date = day(value[0]["quote_time" if key == "indices" else "f124"])
            if date <= datetime.now(CN).date().isoformat():
                return value, f"历史快照 · 行情日 {date} · {stamp:%m-%d %H:%M} 保存"
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
            pass
    return None, None


def feed_status():
    try:
        return json.loads((market_dir() / "feed-status.json").read_bytes())
    except (ValueError, OSError):
        return {}


def health(name, ok):
    # 调用者持有市场采集锁，失败保留上次成功时刻。
    data = feed_status()
    stamp = datetime.now(CN).strftime("%m-%d %H:%M:%S")
    data[name] = dict(state="成功" if ok else "失败", at=stamp,
                      success=stamp if ok else data.get(name, {}).get("success"))
    try:
        write_json(market_dir() / "feed-status.json", data)
    except OSError as exc:
        log.warning("行情源状态保存失败 %s", exc)


def turnover(volume, amount, low, high):
    """成交量统一为手，金额为元。缺量可保留金额，量额矛盾则两者均不参与计算。"""
    import math

    def positive(value):
        return value if type(value) in (float, int) and 0 < value < 1e18 and math.isfinite(value) else None

    lots, yuan, lo, hi = map(positive, (volume, amount, low, high))
    if lots and yuan and lo and hi and not lo - .02 <= yuan / (lots * 100) <= hi + .02:
        return None, None, "量额均价越界"
    return lots, yuan, None
