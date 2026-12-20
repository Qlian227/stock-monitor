"""选样只读到判断日。按流动性截面和固定种子盲抽，每日每种策略一只。"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .. import backfill, styles
from ..datasource import history
from .run import save

ORDER = ("v1", "trend", "bottom", "momentum", "reversal")


def select(panel, indexes, days, seed, excluded, *, forward=False):
    # 避免在纳入股票时顺手检查后续价格、复牌情况或是否存在财报。
    used = set(excluded)
    for d in sorted(set(days)):
        t = panel.dates.index(d)
        if forward and d != panel.dates[-1]:
            raise ValueError("前向样本只能来自行情末日")
        if t < 59 or (not forward and t + 20 >= len(panel.dates)):
            raise ValueError("回看和结算窗口不足")
        samples = {style: [] for style in ORDER}
        amount = panel.amount[:, t]
        valid = np.flatnonzero(np.isfinite(amount) & (amount > 0))
        for i in valid[np.argsort(-amount[valid], kind="stable")]:
            s = panel.symbols[i]
            if s in used:
                continue
            frame = backfill._stock_days(s, panel, panel.dates[: t + 1], 1)
            try:
                raw = backfill.backfill_snapshot(s, frame, d, indexes)
            except ValueError:
                continue
            if raw["stock"]["indicators"]["bars"] < 60:
                continue
            style = styles.classify(raw["stock"], "auto", d)["selected"]
            if len(samples[style]) < 100:
                samples[style].append((s, raw))
            if all(len(v) == 100 for v in samples.values()):
                break
        for style, pool in samples.items():
            if not pool:
                raise ValueError(f"{d} 缺少 {styles.label(style)} 样本")
            s, raw = min(pool, key=lambda pair: hashlib.sha256((seed + d + pair[0]).encode()).digest())
            used.add(s)
            yield s, d, style, raw


def lock(folder, days, seed, excluded):
    p = history.panel()
    indexes = backfill._index_asof_cache(backfill.BACKFILL_INDICES, bars=max(250, len(p.dates) + 5))
    if set(indexes) != set(backfill.BACKFILL_INDICES):
        raise ValueError("指数日线不完整")
    for index in indexes.values():
        if tuple(index[index.date.between(p.dates[0], p.dates[-1])].date) != p.dates:
            raise ValueError("独立交易日历不一致")
    folder.mkdir(mode=0o700)
    (folder / "inputs").mkdir()
    indexes["沪深300"].to_csv(folder / "bench.csv", index=False)
    plan = dict(
        version="walk-02",
        mode="strict_tool",
        model="deepseek-flash",
        strategy="auto",
        seed=seed,
        policy="每种策略按当日成交额前一百固定抽样，已出现或指定排除的代码不再入选。"
        "策略主周期评分，超跌反弹用双方共有五日，三日另计。所有尝试保留。",
        excluded=sorted(excluded),
        rows=[],
    )
    for i, (s, d, sty, raw) in enumerate(select(p, indexes, days, seed, excluded), 1):
        blob = save(folder / "inputs" / f"{i:03d}.json", raw)
        plan["rows"].append(
            dict(id=i, s=s, d=d, style=sty, n=5 if sty == "reversal" else styles.period(sty), input=blob)
        )
    if not plan["rows"]:
        raise ValueError("样本为空")
    return save(folder / "design.json", plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--days", required=True, nargs="+")
    cli.add_argument("--seed", required=True)
    cli.add_argument("--exclude", type=Path, help="每行一个已使用或需排除的交易代码")
    args = cli.parse_args()
    print(lock(args.folder, args.days, args.seed, args.exclude.read_text().split() if args.exclude else []))
