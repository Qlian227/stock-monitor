"""独立进程取后验标签。绝不由组装快照、训练或模型执行器导入。"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .. import styles
from ..datasource import history, kline, stock
from ..review import evaluator
from .run import checked, save

TOLERANCE_PP = 0.10


def compare(base, other, horizon):
    if any(j not in base or j not in other for j in range(1, horizon + 1)):
        return "incomplete"
    if any(
        not math.isfinite(path[j]) or path[j] <= -100 for path in (base, other) for j in range(1, horizon + 1)
    ):
        return "invalid"
    if max(abs(base[j] - other[j]) for j in range(1, horizon + 1)) > TOLERANCE_PP:
        return "mismatch"
    a, b = round(base[horizon], 6), round(other[horizon], 6)
    if (a > 0, a < 0) != (b > 0, b < 0):
        return "direction_conflict"
    return "confirmed"


def settle(folder, design_hash, packet_hash):
    design = checked(folder / "design.json", design_hash)
    manifest = checked(folder / "packets.json", packet_hash)
    if manifest["design"] != design_hash:
        raise ValueError("标签清单错位")
    from .run import digest

    if digest((folder / "bench.csv").read_bytes()) != manifest["calendar"]:
        raise ValueError("日历已变化")
    panel = history.panel()
    index = pd.read_csv(folder / "bench.csv").set_index("date").close
    if tuple(index.loc[panel.dates[0] : panel.dates[-1]].index) != panel.dates:
        raise ValueError("后验日历错位")

    def label(c):
        d, s, n = c["d"], c["s"], c["n"]
        j, i = panel.dates.index(d), panel.symbols.index(s)
        dates = panel.dates[j : j + n + 1]
        pack = checked(folder / "packets" / f"{c['id']:03d}.json", manifest["hashes"][f"{c['id']:03d}.json"])
        px, gains, _ = evaluator._local_returns(panel, i, j, len(dates))
        if not px or abs(px - pack["close"]) > history.CLOSE_TOLERANCE or pack["input"] != c["input"]:
            raise ValueError("基准价不一致")
        item = dict(
            **c,
            end=dates[-1] if len(dates) > n else None,
            gain=None,
            alt=None,
            market=None,
            status="unmatured",
            provider=None,
        )
        if len(dates) <= n:
            return item
        item["market"] = round(float(100 * (index.loc[dates[-1]] / index.loc[d] - 1)), 6)
        code, prefix = stock.normalize_symbol(s)
        try:
            alt = kline.fetch_kline(prefix + code, bars=max(150, len(panel.dates) + 10), fq="qfq")
            _, ret = evaluator._external_returns(alt.set_index("date").close.to_dict(), dates)
            item["provider"] = alt.attrs["source"]
        except Exception as exc:
            item.update(status="unverified", error=type(exc).__name__)
            return item
        item["status"] = compare(gains, ret, n)
        if item["status"] == "confirmed":
            item.update(
                gain=round(gains[n], 6),
                alt=round(ret[n], 6),
                path_error=round(max(abs(gains[t] - ret[t]) for t in range(1, n + 1)), 6),
            )
        h = styles.spec(c["style"]).primary
        if n != h and h < n and compare(gains, ret, h) == "confirmed":
            item["strategy_gain"] = round(gains[h], 6)
        item["windows"] = {
            str(t): round(gains[t], 6)
            for t in (1, 3, 5, 20)
            if t <= n and compare(gains, ret, t) == "confirmed"
        }
        return item

    with ThreadPoolExecutor(2) as pool:
        labels = list(pool.map(label, design["rows"]))
    return save(folder / "labels.json", dict(design=design_hash, packets=packet_hash, labels=labels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("packets")
    args = cli.parse_args()
    print(settle(args.folder, args.sha256, args.packets))
