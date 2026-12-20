"""在同日同股上检验历史行业信息的增量，排除本研究事先抽中的全部证券。

训练、选样与计分按时间顺序进行。两组共用截面和日期权重，不把股票行数视作独立试验次数。
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..forecast import baselines as baseline
from ..forecast import run
from . import design, industry
from .library import Library, encode, sha

HORIZONS = (5, 20)
REVISION = "industry-delta-1"


def without_self(x):
    """一次排序得到每个成员在剔除自身后的中位数与上涨比例，包括并列值。"""
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("同业比较数据不完整")
    order = np.argsort(x, kind="stable")
    values = x[order]
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    m = len(x) - 1

    def kth(k):
        return values[k + (rank <= k).astype(int)]

    median = (kth(m // 2) + kth((m - 1) // 2)) * 0.5
    share = ((x > 0).sum() - (x > 0).astype(int)) / m
    return median, share


def indices(symbols, members):
    pos = {s: i for i, s in enumerate(symbols)}
    groups = defaultdict(list)
    for sym, v in members.items():
        groups[v["code"]].append(pos.get(sym))
    return [
        (np.asarray([i for i in group if i is not None], dtype=int), len(group)) for group in groups.values()
    ]


def features(panel, t, groups, exclude):
    x, ids, ret = baseline._features(panel, t)
    extra = np.full((len(x), 4), np.nan)
    lookup = np.full(len(x), -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    for group, total in groups:
        loc = lookup[group]
        active = loc[loc >= 0]
        if len(active) - 1 < max(8, (total - 1) * 0.8):
            continue
        for col, (n, scale) in enumerate(((5, 0.06), (20, 0.12))):
            value = ret[n][active]
            median, share = without_self(value)
            extra[ids[active], 2 * col] = (value - median) / scale
            extra[ids[active], 2 * col + 1] = (share - 0.5) * 2
    valid = np.flatnonzero(np.isfinite(extra).all(1) & ~exclude)
    if len(valid) < 2000:
        raise ValueError("可核验行业截面过小")
    z = np.column_stack((x[valid], np.clip(extra[valid], -3, 3)))
    return valid, z - z.mean(0), x.shape[1]


def sufficient(x, y):
    center = x - x.mean(0)
    return (len(x), float(y.mean()), center.T @ center / len(x), center.T @ (y - y.mean()) / len(x))


def estimate(history, x, base_cols, n):
    if len(history) != 60:
        raise ValueError("训练期不满六十个已到期日期")
    _, rates, lhs, rhs = zip(*history)
    gram = np.mean(lhs, axis=0)
    target = np.mean(rhs, axis=0)
    intercept = 0.5 + (float(np.mean(rates)) - 0.5) * 60 / (60 + 5 * n)

    def score(dims):
        beta = np.linalg.solve(gram[:dims, :dims] + 0.2 * np.eye(dims), target[:dims])
        return np.clip(intercept + x[:, :dims] @ beta, 0.05, 0.95)

    return score(base_cols), score(x.shape[1])


def _fields(scores, y, gain):
    return dict(
        hit=int(((np.sign(scores - 0.5) == np.sign(gain)) & (scores != 0.5)).sum()),
        brier=float(np.square(scores - y).sum()),
        up=int((scores > 0.5).sum()),
    )


def group_summary(rows):
    count = sum(r["n"] for r in rows)
    if not count:
        return None

    def results(key):
        return {metric: sum(r[key][metric] for r in rows) / count for metric in ("hit", "brier", "up")}

    delta = 0
    last = ""
    wins = losses = ties = 0
    for r in rows:
        diff = r["industry"]["hit"] - r["price"]["hit"]
        delta += diff
        if r["day"] < last:
            continue
        wins += diff > 0
        losses += diff < 0
        ties += diff == 0
        last = r["end"]
    pairs = wins + losses
    p = sum(math.comb(pairs, i) for i in range(wins, pairs + 1)) / 2**pairs if pairs else None
    return dict(
        first=rows[0]["day"],
        end=rows[-1]["end"],
        rows=count,
        days=len(rows),
        price=results("price"),
        industry=results("industry"),
        delta_pp=100 * delta / count,
        wins=wins,
        losses=losses,
        ties=ties,
        p=p,
        missed=sum(r["missing"] for r in rows),
    )


def experiment(panel, lib, excluded):
    """判断日先生成概率。只将窗口在判断日前完整结束的六十个训练截面用于拟合。"""
    day_groups = {}
    exclude = np.array([s in excluded for s in panel.symbols])
    cache = {}
    snapshots = {}
    for t in range(20, len(panel.dates)):
        stamp = industry.issue(panel.dates[t])
        if stamp is None:
            continue
        if stamp not in day_groups:
            receipts, members = industry.from_archive(lib, stamp)
            snapshots[stamp] = list(receipts)
            day_groups[stamp] = indices(panel.symbols, members)
        cache[t] = features(panel, t, day_groups[stamp], exclude)
    result = {}
    for n in HORIZONS:
        windows = {}
        daily = []
        for t in range(20, len(panel.dates) - n):
            if t not in cache or any(j not in cache for j in range(t - n - 60, t - n)):
                continue
            history = []
            for j in range(t - n - 60, t - n):
                if j not in windows:
                    ids, z, _ = cache[j]
                    gains = baseline.future(panel, j, n)[ids]
                    complete = np.isfinite(gains)
                    if complete.sum() < 0.8 * len(ids):
                        raise ValueError("到期的个股覆盖不足")
                    windows[j] = sufficient(z[complete], (gains[complete] > 0).astype(float))
                history.append(windows[j])
            ids, z, b = cache[t]
            price, with_peers = estimate(history, z, b, n)
            realized = baseline.future(panel, t, n)[ids]
            ok = np.isfinite(realized)
            y = (realized[ok] > 0).astype(float)
            daily.append(
                dict(
                    day=panel.dates[t],
                    end=panel.dates[t + n],
                    through=panel.dates[t - 1],
                    n=int(ok.sum()),
                    missing=int((~ok).sum()),
                    price=_fields(price[ok], y, realized[ok]),
                    industry=_fields(with_peers[ok], y, realized[ok]),
                )
            )
        result[str(n)] = dict(summary=group_summary(daily), daily=daily)
    return dict(rule=REVISION, industry=snapshots, exclusions=sha(encode(sorted(excluded))), windows=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("--library", required=True, type=Path)
    cli.add_argument("--exclude", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    plan = run.checked(args.folder / "design.json", args.sha256)
    universe = set(args.exclude.read_text().split())
    if any(c["s"] not in universe for c in plan["rows"]):
        raise ValueError("尚未排除分析样本")
    outcome = experiment(design.load_panel(args.folder, plan), Library(args.library), universe)
    print(run.save(args.out, dict(design=args.sha256, **outcome)))
