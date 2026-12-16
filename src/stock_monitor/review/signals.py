"""条件选股的历史触发与事后收益统计。输入是历史各交易日可见的股票并集。

不使用今天的股票名单或 ST 标签筛选过去。只比较相邻两个完整窗口，
首窗或中断后首窗仅初始化状态。同一股票的不同形态及持有区间可能重叠。
"""
import hashlib
import json
import logging
import threading
from pathlib import Path

import numpy as np

from .. import cache, research
from ..datasource import history, local

_HORIZONS = (1, 5, 20)
_BARS = 21
_LOCK = threading.Lock()
# 规则、复盘计算或日线解析发生变化后，新进程不会继续读取旧口径的统计。
_DEFINITION = hashlib.sha256(b"\0".join(
    Path(path).read_bytes() for path in (__file__, research.__file__, history.__file__)
)).hexdigest()


def _entries(panel, valid, gross):
    """按当时已知的昨收衔接价格，未来停牌和除权不会影响已有触发。"""
    events = {key: np.zeros_like(valid) for key in research.LABELS}
    previous = {key: np.zeros(len(panel.symbols), dtype=bool) for key in events}
    ready = np.zeros(len(panel.symbols), dtype=bool)
    for t in range(_BARS - 1, len(panel.dates)):
        start = t + 1 - _BARS
        active = valid[:, start:t + 1].all(axis=1)
        ratios = gross[active, start + 1:t + 1]
        prices = np.empty((len(ratios), _BARS))
        prices[:, -1] = panel.close[active, t]
        prices[:, :-1] = prices[:, -1:] / np.cumprod(ratios[:, ::-1], axis=1)[:, ::-1]
        np.round(prices, 10, out=prices)
        masks = research.patterns(prices, panel.volume[active, start:t + 1])
        for key, current in masks.items():
            events[key][active, t] = current & ready[active] & ~previous[key][active]
            previous[key][active] = current
        ready = active
    return events


def _outcomes(valid, gross, h):
    """信号日收盘至 T+h 收盘，任一中间日缺失均不能计算。基准只要求该段可用。"""
    returns = np.full_like(gross, np.nan)
    length = gross.shape[1] - h
    if length > 0:
        cumulative = np.ones_like(gross[:, :length])
        for offset in range(1, h + 1):
            cumulative *= gross[:, offset:length + offset]
        returns[:, :length] = np.where(valid[:, :length], np.round((cumulative - 1) * 100, 10), np.nan)
    counts = np.isfinite(returns).sum(axis=0)
    base = np.divide(np.nansum(returns, axis=0), counts, where=counts > 0,
                     out=np.full(len(counts), np.nan))
    return returns, base


def _metrics(values, benchmarks, pending):
    available = np.isfinite(values)
    x = values[available]
    n = len(x)
    return {"n": n, "pending": pending, "missing": len(values) - n - pending,
            "win_rate": float(np.mean(x > 0) * 100) if n else None,
            "mean": float(x.mean()) if n else None,
            "median": float(np.median(x)) if n else None,
            "excess": float((x - benchmarks[available]).mean()) if n else None,
            "p10": float(np.percentile(x, 10)) if n else None}


def _example(panel, i, t, outcomes):
    returns, status = {}, {}
    for h, (matrix, _) in outcomes.items():
        value = matrix[i, t]
        returns[str(h)] = float(value) if np.isfinite(value) else None
        status[str(h)] = ("pending" if t + h >= len(panel.dates) else
                          "ok" if np.isfinite(value) else "missing")
    return {"day": panel.dates[t], "symbol": panel.symbols[i], "returns": returns, "status": status}


def _summarize(panel, label, mask, outcomes):
    bars = len(panel.dates)
    symbols, days = np.nonzero(mask)
    daily, examples = [], []
    for t in np.unique(days)[::-1]:
        indices = np.flatnonzero(mask[:, t])
        metrics = {}
        for h, (matrix, base) in outcomes.items():
            pending = len(indices) if t + h >= bars else 0
            m = _metrics(matrix[indices, t], np.full(len(indices), base[t]), pending)
            m["benchmark"] = float(base[t]) if np.isfinite(base[t]) else None
            metrics[str(h)] = m
        daily.append({"day": panel.dates[t], "events": len(indices), "metrics": metrics})
        # 只按日期、股票代码取近期案例，不根据结果回选。
        if len(examples) < 12:
            examples.extend(_example(panel, i, t, outcomes) for i in indices[:min(2, 12 - len(examples))])

    totals = {}
    for h, (matrix, base) in outcomes.items():
        m = _metrics(matrix[symbols, days], base[days], int(np.sum(days + h >= bars)))
        means = [d["metrics"][str(h)]["mean"] for d in daily if d["metrics"][str(h)]["n"]]
        signed = np.round(means, 10)
        m.update(days=len(means), win_days=int(np.sum(signed > 0)), loss_days=int(np.sum(signed < 0)),
                 flat_days=int(np.sum(signed == 0)))
        totals[str(h)] = m
    return {"label": label, "events": len(days), "active_days": len(daily),
            "metrics": totals, "daily": daily, "examples": examples}


def study(panel: history.Panel):
    """四类形态的首次出现与事后统计。收益、胜率按百分数返回，超额按百分点返回。"""
    dates = panel.dates
    shape = (len(panel.symbols), len(dates))
    if tuple(dates) != tuple(sorted(set(dates))) or len(set(panel.symbols)) != len(panel.symbols):
        raise ValueError("历史日期必须严格递增，股票代码不能重复")
    valid = np.ones(shape, dtype=bool)
    for values in (panel.close, panel.previous, panel.volume):
        if values.shape != shape:
            raise ValueError("历史价格和成交量必须与股票、日期逐一对齐")
        valid &= np.isfinite(values) & (values > 0)
    gross = np.divide(panel.close, panel.previous, out=np.full(shape, np.nan), where=valid)
    entries = _entries(panel, valid, gross)
    outcomes = {h: _outcomes(valid, gross, h) for h in _HORIZONS}
    return {"start": dates[0] if dates else None, "end": dates[-1] if dates else None,
            "bars": len(dates), "symbols": len(panel.symbols),
            "first_signal_day": dates[_BARS] if len(dates) > _BARS else None,
            "horizons": list(_HORIZONS),
            "modes": {key: _summarize(panel, research.LABELS[key], mask, outcomes)
                      for key, mask in entries.items()}}


def _digest(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _key():
    files = history.panel_signature()
    if len(files) <= _BARS:
        return None
    return "study:" + _digest((_DEFINITION, np.__version__, _HORIZONS, _BARS, research.LABELS, files))


def _path():
    return local.market_dir() / "signal-study.json"


def _remember(key, data):
    cache.invalidate("study:")
    cache.store(key, float("inf"), data)


def current() -> tuple[str | None, dict | None]:
    """仅读已匹配当前收盘文件及算法的公开统计。没有足够连续日线时无缓存键。"""
    key = _key()
    if not key:
        return None, None
    data = cache.peek(key)
    if data is not None:
        return key, data
    try:
        payload = json.loads(_path().read_bytes())
        if payload["key"] == key and payload["sha256"] == _digest(payload["data"]) and key == _key():
            data = payload["data"]
            _remember(key, data)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return key, data


def precompute() -> dict | None:
    """盘后任务和页面首次请求共用。同一批日线只计算一次，个股名称留到展示时补充。"""
    with _LOCK:
        for _ in range(2):
            key, result = current()
            if not key or result is not None:
                return result
            panel = history.panel()
            if len(panel.dates) <= _BARS:
                raise history.HistoryUnavailable("连续有效日线不足，无法验证信号")
            result = study(panel)
            if _key() != key:
                continue
            try:
                local.write_json(_path(), {"key": key, "sha256": _digest(result), "data": result})
            except OSError as exc:
                logging.getLogger(__name__).warning("信号验证暂存于内存，写入失败: %s", exc)
            _remember(key, result)
            return result
        raise history.HistoryUnavailable("计算期间日线已更新，请稍后重试")
