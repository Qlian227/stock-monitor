"""用截止日可见的沪深收盘行情做横向比较与历史形态匹配。仅使用本地公共数据。"""

import threading
from bisect import bisect_right

import numpy as np

from . import cache
from .datasource import history

_CRITERIA = (
    "比较其他股票当时的 5 日、20 日涨幅及距近 21 根最高收盘的差距，"
    "分别相差不超过 3、6、4 个百分点。近 5 日均量与此前 5 日均量之比相差不超过 1.35 倍。"
    "按时间由早到晚，每日取标准化距离最近的 5 只，每个代码只取一次。"
)
_HORIZONS = (1, 5, 20)
_MIN_CASES, _MIN_DATES = 30, 10
_lock = threading.Lock()
_last = None


def _num(x):
    return round(float(x), 2) if np.isfinite(x) else None


def _rank(values, own):
    valid = values[np.isfinite(values)]
    if len(valid) < 30 or not np.isfinite(own):
        return None
    # 同值取中位名次，浮点尾差不改变平盘判定。
    return _num(100 * ((valid < own - 1e-8).sum() + 0.5 * (np.abs(valid - own) <= 1e-8).sum()) / len(valid))


class _Market:
    """每份面板只做一次全市场计算。中断位置由有效交易日计数屏蔽，绝不跨缺口拼接。"""

    def __init__(self, panel, end):
        self.panel, self.end = panel, end
        self.dates = panel.dates[:end]
        c, p, v = (values[:, :end] for values in (panel.close, panel.previous, panel.volume))
        self.valid = np.isfinite(c) & np.isfinite(p) & np.isfinite(v) & (c > 0) & (p > 0) & (v > 0)
        self.prices = np.cumprod(np.divide(c, p, out=np.ones(c.shape), where=self.valid), axis=1)
        missing = np.cumsum(~self.valid, axis=1)
        self.returns = {}
        for n in _HORIZONS:
            value = np.full(c.shape, np.nan)
            if end > n:
                ok = (missing[:, n:] == missing[:, :-n]) & self.valid[:, :-n]
                gain = (self.prices[:, n:] / self.prices[:, :-n] - 1) * 100
                value[:, n:] = np.where(ok, gain.round(9), np.nan)
            self.returns[n] = value
        self.gap = np.full(c.shape, np.nan)
        self.ratio = np.full(c.shape, np.nan)
        if end > 20:
            high = self.prices[:, 20:].copy()
            for offset in range(20):
                np.maximum(high, self.prices[:, offset : end - 20 + offset], out=high)
            self.gap[:, 20:] = 100 * (self.prices[:, 20:] / high - 1)
        if end >= 10:
            volumes = np.pad(np.cumsum(np.where(self.valid, v, 0.0), axis=1), ((0, 0), (1, 0)))
            sums = volumes[:, 5:] - volumes[:, :-5]
            np.divide(sums[:, 5:], sums[:, :-5], where=sums[:, :-5] > 0, out=self.ratio[:, 9:])

    def latest(self, n):
        if n in self.returns:
            return self.returns[n][:, -1]
        values = np.full(len(self.panel.symbols), np.nan)
        if self.end > n:
            ok = self.valid[:, -n - 1 :].all(axis=1)
            values[ok] = 100 * (self.prices[ok, -1] / self.prices[ok, -n - 1] - 1)
        return values


def _market(panel, end):
    global _last
    with _lock:
        if _last is None or _last.panel is not panel or _last.end != end:
            _last = _Market(panel, end)
        return _last


def _periods(m, i, peers):
    periods = []
    for n in (1, 5, 20, 60, 120):
        values = m.latest(n)
        available = values[np.isfinite(values)]
        group = values[peers & np.isfinite(values)]
        periods.append(
            {
                "days": n,
                "change": _num(values[i]),
                "market_n": len(available),
                "market": _num(available.mean()) if len(available) >= 30 else None,
                "percentile": _rank(values, values[i]),
                "industry_n": len(group),
                "industry": _num(group.mean()) if len(group) >= 3 else None,
            }
        )
    return periods


def _factors(m, i, bars, periods):
    trend = strength = volume = safety = None
    risk = {"drawdown20": None, "volatility20": None, "volume_ratio": None}
    if bars >= 61:
        price = m.prices[i]
        ma5, ma20, ma60 = (price[-n:].mean() for n in (5, 20, 60))
        comparisons = np.array([price[-1] - ma20, ma5 - ma20, ma20 - ma60, price[-1] - price[-21]])
        trend = _num(50 + 50 * np.sign(comparisons.round(10)).mean())
        ranks = [row["percentile"] for row in periods if row["days"] in (5, 20, 60)]
        if None not in ranks:
            strength = _num(np.average(ranks, weights=[1, 2, 1]))
    if bars >= 11:
        vol = m.panel.volume[i, m.end - 10 : m.end]
        direction = np.sign(m.returns[1][i, -10:])
        volume = _num(50 + 50 * np.dot(direction, vol) / vol.sum())
        risk["volume_ratio"] = _num(m.ratio[i, -1])
    if bars >= 21:
        valid = np.isfinite(m.returns[20][:, -1])
        prices = m.prices[:, -21:]
        drawdown = (prices / np.maximum.accumulate(prices, axis=1) - 1).min(axis=1) * 100
        volatility = m.returns[1][:, -20:].std(axis=1, ddof=1)
        risk.update(drawdown20=_num(drawdown[i]), volatility20=_num(volatility[i]))
        ranks = (_rank(drawdown[valid], drawdown[i]), _rank(-volatility[valid], -volatility[i]))
        if None not in ranks:
            safety = _num(np.mean(ranks))
    parts = [
        (
            "trend",
            "趋势",
            trend,
            "收盘高于 20 日均线、5 日均线高于 20 日、20 日均线高于 60 日、20 日上涨，各占 25 分，持平取半分。",
        ),
        ("strength", "相对强度", strength, "全市场 5、20、60 日涨幅百分位按 1∶2∶1 加权。"),
        ("volume", "量价配合", volume, "近 10 日上涨日成交量占比，平盘日成交量折半计入分子。"),
        ("safety", "波动与回撤", safety, "近 20 日最大回撤和日波动率分别逆向排名后取平均，越平稳得分越高。"),
    ]
    return [{"key": k, "label": label, "score": score, "note": note} for k, label, score, note in parts], risk


def _select(m, i):
    # 距离只看匹配日及之前的行情，先选样，再单独计算未来收益。
    valid = np.isfinite(m.returns[20]) & (m.ratio > 0)
    valid[i] = False
    valid[:, -1] = False
    distances = np.zeros(valid.shape)
    for matrix, tolerance in ((m.returns[5], 3), (m.returns[20], 6), (m.gap, 4)):
        delta = (matrix - matrix[i, -1]) / tolerance
        valid &= np.abs(delta) <= 1 + 1e-9
        distances += delta * delta
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.log(m.ratio / m.ratio[i, -1]) / np.log(1.35)
    valid &= np.abs(delta) <= 1 + 1e-9
    distances += delta * delta
    seen = np.zeros(len(valid), dtype=bool)
    selected = []
    for t in np.flatnonzero(valid.any(axis=0)):
        ids = np.flatnonzero(valid[:, t] & ~seen)
        chosen = ids[np.argsort(distances[ids, t], kind="stable")[:5]]
        seen[chosen] = True
        selected.extend((idx, t) for idx in chosen)
    return selected


def _similar(m, i, bars):
    selected = _select(m, i) if bars >= 21 else []
    codes = np.array([s for s, _ in selected], dtype=int)
    days = np.array([d for _, d in selected], dtype=int)
    metrics, examples = [], []
    for n in _HORIZONS:
        end = days + n
        matured = end < m.end
        matrix = m.returns[n]
        values = np.full(len(days), np.nan)
        values[matured] = matrix[codes[matured], end[matured]]
        valid = np.isfinite(values)
        count, dates = int(valid.sum()), len(np.unique(days[valid]))
        reliable = count >= _MIN_CASES and dates >= _MIN_DATES and count >= 0.8 * int(matured.sum())
        row = {
            "days": n,
            "n": count,
            "dates": dates,
            "pending": int((~matured).sum()),
            "missing": int(matured.sum()) - count,
            "reliable": reliable,
            **dict.fromkeys(("mean", "median", "win_rate", "p10", "p90", "benchmark", "excess")),
        }
        if reliable:
            x = values[valid]
            p10, median, p90 = np.percentile(x, [10, 50, 90])
            row.update(
                mean=_num(x.mean()),
                median=_num(median),
                win_rate=_num(100 * (x > 0).mean()),
                p10=_num(p10),
                p90=_num(p90),
            )
            # 逐例对齐相同进出日期，全市场基准不使用现在的成份股名单。
            count_by_day = np.isfinite(matrix).sum(axis=0)
            if np.all(count_by_day[end[valid]] >= 30):
                base = np.nansum(matrix, axis=0)[end[valid]] / count_by_day[end[valid]]
                row.update(benchmark=_num(base.mean()), excess=_num((x - base).mean()))
        metrics.append(row)
    if any(row["reliable"] for row in metrics):
        for idx, t in reversed(selected[-5:]):
            returns = {str(n): _num(m.returns[n][idx, t + n]) if t + n < m.end else None for n in _HORIZONS}
            examples.append({"symbol": m.panel.symbols[idx], "day": m.dates[t], "returns": returns})
    return {
        "criteria": _CRITERIA,
        "matches": len(days),
        "dates": len(np.unique(days)),
        "metrics": metrics,
        "examples": examples,
    }


def build(symbol, asof, market=None):
    """仅使用截至 asof 的可验证行情。公司财务与新闻不纳入价格形态评分。"""
    result = {
        "available": False,
        "symbol": symbol,
        "asof": asof,
        "bars": 0,
        "score": None,
        "components": [],
        "periods": [],
        "industry": None,
        "risk": {},
        "similar": {},
        "warnings": [],
    }
    warnings = result["warnings"]
    try:
        p = history.panel(asof)
        end = bisect_right(p.dates, asof)
        i = p.symbols.index(symbol)
        if not end or p.dates[end - 1] != asof or asof > history.cutoff():
            raise history.HistoryUnavailable("未收盘")
    except (OSError, ValueError):
        warnings.append("本地缺少该股指定收盘日的有效行情。")
        return result
    m = _market(p, end)
    if not m.valid[i, -1]:
        warnings.append("当日停牌或价格、成交量缺失。")
        return result
    gaps = np.flatnonzero(~m.valid[i])
    bars = end - int(gaps[-1]) - 1 if gaps.size else end
    snapshot = cache.peek("listings:market") if market is None else market
    quotes = {r["f12"]: r for r in snapshot["rows"]} if snapshot and snapshot.get("date") == asof else {}
    own = quotes.get(symbol)
    if own and (
        not isinstance(own.get("f2"), (float, int))
        or not abs(own["f2"] - p.close[i, end - 1]) <= history.CLOSE_TOLERANCE
    ):
        warnings.append("快照与日线收盘价不一致，暂停评分。")
        return result
    industry = (own or {}).get("f100")
    peers = np.zeros(len(p.symbols), dtype=bool)
    if industry and industry != "-":
        result["industry"] = industry
        for j, s in enumerate(p.symbols):
            peer = quotes.get(s)
            if peer and j != i and peer.get("f100") == industry and type(peer.get("f2")) in (float, int):
                peers[j] = abs(peer["f2"] - p.close[j, end - 1]) <= history.CLOSE_TOLERANCE
    else:
        warnings.append("无同日行业快照，仅比较全市场。")
    periods = _periods(m, i, peers)
    components, risk = _factors(m, i, bars, periods)
    similar = _similar(m, i, bars)
    if all(c["score"] is not None for c in components):
        result["score"] = _num(np.mean([c["score"] for c in components]))
    else:
        warnings.append("连续收盘不足 61 根或可比股票不足 30 只，暂不计算总分。")
    if not all(row["reliable"] for row in similar["metrics"]):
        warnings.append(
            "各期限需满 30 个有效案例、10 个触发日，且到期案例行情完整率至少 80%，不足时隐藏统计。"
        )
    result.update(
        available=True, bars=bars, periods=periods, components=components, risk=risk, similar=similar
    )
    return result


def describe(data):
    """提供可逐项核对的提示词证据，缺数时不生成补估值。"""
    if not data or not data.get("available"):
        return (data or {}).get("warnings", [])
    lines = [f"{data['asof']} 已收盘，连续 {data['bars']} 根日线。"]
    if data["score"] is not None:
        parts = "、".join(f"{p['label']} {p['score']}" for p in data["components"])
        lines.append(f"价格形态评分 {data['score']}/100，四项等权（{parts}），不代表胜率或财务质量。")
    for row in data["periods"]:
        if row["change"] is None:
            continue
        label = f"近 {row['days']} 日 {row['change']:+.2f}%"
        for key, name in (("market", "全市场"), ("industry", data["industry"])):
            if row[key] is not None:
                label += f"，{name}均值 {row[key]:+.2f}%（{row[key + '_n']} 只）"
        lines.append(label)
    risk = data["risk"]
    if risk["drawdown20"] is not None:
        lines.append(
            f"20 日最大收盘回撤 {risk['drawdown20']:.2f}%，日波动率 {risk['volatility20']:.2f}%，"
            f"近 5 日均量为此前 5 日的 {risk['volume_ratio']:.2f} 倍。"
        )
    for row in data["similar"]["metrics"]:
        if row["reliable"]:
            comparison = (
                f"相对同期市场平均超额 {row['excess']:+.2f} 个百分点。" if row["excess"] is not None else ""
            )
            lines.append(
                f"历史相似形态 T+{row['days']}，{row['n']} 例覆盖 {row['dates']} 天，"
                f"收益中位 {row['median']:+.2f}%，第 10 百分位 {row['p10']:+.2f}%。"
                f"{comparison}持有期可能重叠，不作为预测。"
            )
    return lines + data["warnings"]
