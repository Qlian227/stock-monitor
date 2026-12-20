"""逐日走步基线。训练只纳入在判断日前已经走完整个预测窗口的样本。"""

import math
from datetime import date

import numpy as np

from .. import evidence, styles
from ..datasource import history

WINDOWS = (1, 3, 5, 20)
RULE = "ridge-date-v1"


def direction(p, margin=0.0):
    if p is None:
        return "unclear"
    if type(p) not in (float, int) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("概率无效")
    if p == 0.5:
        return "unclear"
    return "up" if p >= 0.5 + margin else "down" if p <= 0.5 - margin else "unclear"


def _features(panel, t):
    # 所有标准化尺度事前固定。无完整回看窗的停牌、次新股不进入当日截面。
    c, prev, v = (x[:, t - 20 : t + 1] for x in (panel.close, panel.previous, panel.volume))
    valid = np.logical_and.reduce([np.isfinite(x).all(1) & (x > 0).all(1) for x in (c, prev, v)])
    ids = np.flatnonzero(valid)
    if len(ids) < 30:
        raise ValueError("市场截面不完整")
    ratio = c[ids, 1:] / prev[ids, 1:]
    ret = {n: (ratio[:, -n:].prod(1) - 1).round(10) for n in WINDOWS}
    v = v[ids]
    path = np.column_stack([np.ones(len(ids)), ratio.cumprod(1)])
    feat = [
        ret[1] / 0.03,
        ret[5] / 0.06,
        ret[20] / 0.12,
        np.log(v[:, -5:].sum(1) / v[:, -10:-5].sum(1)),
        (path[:, -1] / path.max(1) - 1) / 0.1,
        ratio.std(1) / 0.03,
        ((ratio[:, -5:] > 1).sum(1) - 2.5) / 2.5,
    ]
    matrix = np.full((len(panel.symbols), len(feat)), np.nan)
    matrix[ids] = np.clip(np.array(feat).T, -3, 3)
    # 相对当日截面平均值拟合，不把同日几千只股票当几千个独立市场时点。
    matrix[ids] -= matrix[ids].mean(0)
    return matrix, ids, ret


def future(panel, t, n):
    if t < 0 or n not in WINDOWS or t + n >= len(panel.dates):
        raise ValueError("后续窗口未完整到期")
    sl = slice(t + 1, t + n + 1)
    c, p, v = panel.close[:, sl], panel.previous[:, sl], panel.volume[:, sl]
    good = np.logical_and.reduce([np.isfinite(x).all(1) & (x > 0).all(1) for x in (c, p, v)])
    out = np.full(len(c), np.nan)
    out[good] = ((c[good] / p[good]).prod(1) - 1).round(10)
    return out


class Walk:
    """逐日保存训练期充分统计量，不跨期共享未来标签。"""

    def __init__(self, panel, calendar):
        if (
            len(panel.dates) < 21
            or tuple(calendar) != tuple(panel.dates)
            or list(calendar) != sorted(set(calendar))
            or any(date.fromisoformat(d).isoformat() != d for d in calendar)
            or panel.dates[-1] > history.cutoff()
        ):
            raise ValueError("行情与独立交易日历不一致")
        self.panel = panel
        self.features = {}
        self.by_day = {}
        self.predictions = {}

    def _frame(self, t):
        if t < 20:
            raise ValueError("回看期不足")
        if t not in self.features:
            self.features[t] = _features(self.panel, t)
        return self.features[t]

    def _train(self, t, n):
        if (t, n) not in self.by_day:
            X, ids, _ = self._frame(t)
            gain = future(self.panel, t, n)
            ok = ids[np.isfinite(gain[ids])]
            if len(ok) < max(30, 0.8 * len(ids)):
                raise ValueError("训练期数据覆盖不足")
            x = X[ok]
            y = (gain[ok] > 0).astype(float)
            x = x - x.mean(0)
            self.by_day[t, n] = (len(ok), y.mean(), x.T @ x / len(ok), x.T @ (y - y.mean()) / len(ok))
        return self.by_day[t, n]

    def predict(self, day, n):
        t = self.panel.dates.index(day)
        if n not in WINDOWS or t - n - 20 < 15:
            raise ValueError("不足十五个已到期决策日")
        if (t, n) not in self.predictions:
            start = max(20, t - n - 60)
            train = [self._train(j, n) for j in range(start, t - n)]
            count, rates, lhs, rhs = zip(*train)
            x, _, _ = self._frame(t)
            beta = np.linalg.solve(np.mean(lhs, 0) + 0.20 * np.eye(x.shape[1]), np.mean(rhs, 0))
            prior = float(np.mean(rates))
            # 日期重叠时历史频率收缩到中性，不能把窗口数当成独立观测数。
            shrunk = 0.5 + (prior - 0.5) * len(train) / (len(train) + 5 * n)
            scores = np.clip(shrunk + x @ beta, 0.05, 0.95)
            self.predictions[t, n] = (
                scores,
                dict(
                    rule=RULE,
                    first=self.panel.dates[start],
                    through=self.panel.dates[t - 1],
                    days=len(train),
                    rows=sum(count),
                    matured=round(prior, 6),
                ),
            )
        return self.predictions[t, n]

    def packet(self, case, snapshot):
        s, d, n = case["s"], case["d"], case["n"]
        i, t = self.panel.symbols.index(s), self.panel.dates.index(d)
        ind = snapshot["stock"]["indicators"]
        if (
            snapshot.get("as_of") != d
            or ind["date"] != d
            or snapshot["stock"]["symbol"] != s
            or snapshot["stock"]["spot"]["price"] != self.panel.close[i, t]
            or not math.isfinite(ind["price"])
            or abs(ind["price"] - self.panel.close[i, t]) > 0.005
            or styles.classify(snapshot["stock"], "auto", d)["selected"] != case["style"]
        ):
            raise ValueError("快照身份、价格或策略不一致")
        _, ids, ret = self._frame(t)
        index = ids.tolist().index(i)
        quant = evidence.build(s, d, {})
        if not quant["available"] or quant["asof"] != d or quant["symbol"] != s:
            raise ValueError("缺同期截面")
        metrics = {m["days"]: m for m in quant["similar"]["metrics"]}
        windows = {}
        for h in WINDOWS:
            scores, meta = self.predict(d, h)
            own = round(float(ret[h][index]) * 100, 2)
            if not np.isfinite(scores[i]) or (h != 3 and abs(own - ind[f"pct_change_{h}d"]) > 0.011):
                raise ValueError("收益口径不一致")
            hist = metrics.get(h)
            windows[str(h)] = dict(
                **meta,
                cross_section=round(float(scores[i]), 6),
                own=own,
                breadth=round(float((ret[h] > 0).mean()), 5),
                mean=round(float(ret[h].mean()) * 100, 2),
                analog=round(hist["win_rate"] / 100, 6) if hist and hist["reliable"] else None,
                analog_n=hist["n"] if hist else 0,
                analog_dates=hist["dates"] if hist else 0,
            )
        return dict(
            s=s, d=d, n=n, input=case["input"], close=float(ind["price"]), breadth_n=len(ids), windows=windows
        )


def baselines(window):
    side = "up" if window["own"] > 0 else "down" if window["own"] < 0 else "unclear"
    result = {
        "up": "up",
        "down": "down",
        "momentum": side,
        "contrarian": {"up": "down", "down": "up", "unclear": "unclear"}[side],
    }
    return {**result, **{k: direction(window[k]) for k in ("analog", "matured", "cross_section")}}
