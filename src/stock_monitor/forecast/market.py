"""全市场的无模型对照。与分析任务分开，按实际可观察的交易日计数。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasource import history
from .baselines import WINDOWS, Walk, future
from .run import save


def load_panel(paths, calendar):
    # 扩展日线只用于免费基准研究，不覆盖网页使用的近 121 个交易日缓存。
    by_date = {}
    for folder in paths:
        for p in folder.glob("????-??-??.csv"):
            if p.stem in by_date and by_date[p.stem].read_bytes() != p.read_bytes():
                raise ValueError("不同来源的当日文件有冲突")
            by_date[p.stem] = p
    days = sorted(by_date)
    if not days or days != [d for d in calendar if days[0] <= d <= days[-1]]:
        raise ValueError("日线缺失或存在非交易日")
    return history._assemble(tuple((by_date[d], history._stamp(by_date[d])) for d in days))[1]


def sweep(panel, calendar):
    walk = Walk(panel, calendar)
    results = {}
    for n in WINDOWS:
        daily = []
        for t in range(60, len(panel.dates) - n):
            day = panel.dates[t]
            # 模型先出预测，再拿此样本未来窗口的收益，训练窗口在 Walk 中独立截断。
            scores, meta = walk.predict(day, n)
            x, ids, ret = walk._frame(t)
            gain = future(panel, t, n)
            keep = np.isfinite(gain[ids])
            y = gain[ids[keep]]
            if not len(y):
                continue
            p = scores[ids[keep]]
            naive = np.sign(ret[n][keep])
            calls = np.sign(p - 0.5)
            actual = np.sign(y)
            daily.append(
                dict(
                    day=day,
                    end=panel.dates[t + n],
                    count=len(y),
                    missing=int((~keep).sum()),
                    up=int((y > 0).sum()),
                    down=int((y < 0).sum()),
                    cross=int(((calls == actual) & (calls != 0)).sum()),
                    trend=int(((naive == actual) & (naive != 0)).sum()),
                    reverse=int(((-naive == actual) & (naive != 0)).sum()),
                    brier=float(((p - (y > 0)) ** 2).sum()),
                    matured=float(((meta["matured"] - (y > 0)) ** 2).sum()),
                )
            )
        if not daily:
            continue
        keys = ["count", "missing", "up", "down", "cross", "trend", "reverse", "brier", "matured"]
        total = {k: sum(r[k] for r in daily) for k in keys}
        nobs = total["count"]
        results[str(n)] = dict(
            start=daily[0]["day"],
            last=daily[-1]["day"],
            dates=len(daily),
            rows=nobs,
            missing=total["missing"],
            rates={k: round(total[k] / nobs, 6) for k in keys[2:]},
            daily=daily,
        )
    return dict(
        bars=len(calendar), symbols=len(panel.symbols), first=calendar[0], last=calendar[-1], windows=results
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("calendar", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    dates = pd.read_csv(args.calendar).date.tolist()
    p = load_panel(args.paths, dates)
    print(save(args.output, sweep(p, p.dates)))
