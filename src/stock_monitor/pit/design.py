"""在查询公告、发出模型请求、读取标签之前锁定个股、日期和取样规则。"""

import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from .. import backfill, styles
from ..datasource import history, local
from ..forecast import lock, market
from ..forecast.run import digest, save

VERSION = "point-in-time-1"
POLICY = (
    "旧普通、上轮增强、历史库、增量普通同股同日同策略。"
    "深度同时与旧独立、上轮候选、增量普通比较，基于同一旧普通快照盲评。"
    "每阶段只发一次，拒绝和方向不明始终保留。超跌反弹五日配对，三日单列。"
    "相同明确样本须净纠错，并胜过恒涨、恒跌及全部对照。覆盖、通过和证据标准不能下降。"
    "按日合并后再排除区间重叠，配对改善需要单侧符号检验支持。"
    "主检验为增量普通对旧普通及新深度对旧独立，单项阈值为0.025。"
    "其他差异仅作诊断。须在未参与调试的新股复验，且不能替代真实前向验收。"
)


def load_dates(index_dir):
    indices = {n: pd.read_csv(index_dir / f"idx-{n}.csv") for n in backfill.BACKFILL_INDICES}
    dates = history.closed_days()
    if not dates or any(
        list(table.date) != dates or not (table.close > 0).all() for table in indices.values()
    ):
        raise ValueError("日历与四份指数不一致")
    return dates, indices


def load_panel(folder, manifest):
    path = local.market_dir() / "market-days"
    days = manifest["days"]
    stamps = manifest["prices"]
    if (
        not days
        or sorted(stamps) != days
        or [x for x in history.closed_days() if days[0] <= x <= days[-1]] != days
    ):
        raise ValueError("日历缺失")
    files = []
    for d in days:
        p = path / (d + ".csv")
        if digest(p.read_bytes()) != stamps[d]:
            raise ValueError("行情已变化")
        files.append((p, history._stamp(p)))
    if digest((folder / "bench.csv").read_bytes()) != manifest["benchmark"]:
        raise ValueError("指数已变化")
    return history._assemble(tuple(files))[1]


def _named(panel, indices, cases):
    for s, d in cases:
        j = panel.dates.index(d)
        if j < 59 or j + 20 >= len(panel.dates) or s not in panel.symbols:
            raise ValueError("指定样本缺少历史")
        frame = backfill._stock_days(s, panel, panel.dates[: j + 1], 1)
        snap = backfill.backfill_snapshot(s, frame, d, indices)
        yield s, d, styles.classify(snap["stock"], "auto", d)["selected"], snap


def forward_stamp(day, at=None):
    """最迟于下一个自然日 09:15 前完成，宁可放弃周末窗口，也不依赖未知的未来交易日。"""
    cutoff = date.fromisoformat(day)
    now = at or datetime.now(local.CN)
    if (
        now.tzinfo is None
        or now.utcoffset() != timedelta(hours=8)
        or not datetime.combine(cutoff, time(16), local.CN)
        <= now
        < datetime.combine(cutoff + timedelta(days=1), time(9, 15), local.CN)
    ):
        raise ValueError("前向实验必须在收盘后、下一自然日集合竞价前封存")
    return now.isoformat()


def create(folder, index_dir, seed, days, exclude=(), *, named=(), forward=False):
    if not seed.strip() or bool(named) == bool(days) or len(set(days)) != len(days):
        raise ValueError("必须指定唯一的日期或诊断清单")
    calendar, indices = load_dates(index_dir)
    if forward and (list(days) != [calendar[-1]] or named):
        raise ValueError("前向盲测只允许最新收盘日自动选样")
    stamp = forward_stamp(days[0]) if forward else None
    folder.mkdir(mode=0o700)
    (folder / "inputs").mkdir()
    path = local.market_dir() / "market-days"
    p = market.load_panel([path], calendar)
    stamps = {day: digest((path / (day + ".csv")).read_bytes()) for day in p.dates}
    indices["沪深300"].to_csv(folder / "bench.csv", index=False)
    plan = dict(
        version=VERSION,
        mode="strict_tool",
        model="deepseek-flash",
        strategy="auto",
        seed=seed,
        diagnostic=bool(named),
        policy=POLICY,
        excluded=sorted(set(exclude)),
        days=list(p.dates),
        prices=stamps,
        benchmark=digest((folder / "bench.csv").read_bytes()),
        rows=[],
    )
    if forward:
        plan["forward"] = stamp
    cases = (
        _named(p, indices, named) if named else lock.select(p, indices, days, seed, exclude, forward=forward)
    )
    used = set(exclude)
    for i, (s, d, style, raw) in enumerate(cases, 1):
        if s in used or raw["stock"]["indicators"]["bars"] < 60:
            raise ValueError("重复代码或缺少回看数据")
        used.add(s)
        key = f"{i:03d}.json"
        packet = save(folder / "inputs" / key, raw)
        horizon = 5 if style == "reversal" else styles.period(style)
        plan["rows"].append(dict(id=i, s=s, d=d, style=style, n=horizon, input=packet))
        print(i, s, d, style, horizon, flush=True)
    if not plan["rows"]:
        raise ValueError("样本为空")
    return save(folder / "design.json", plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--indexes", type=Path, required=True)
    cli.add_argument("--exclude", type=Path)
    cli.add_argument("--seed", required=True)
    cli.add_argument("--forward", action="store_true", help="本地收盘后锁定未来待结算样本")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--diagnose", type=Path, help="仅供诊断的 [代码,日期] 数组")
    group.add_argument("--days", nargs="+")
    a = cli.parse_args()
    print(
        create(
            a.folder,
            a.indexes,
            a.seed,
            a.days or [],
            a.exclude.read_text().split() if a.exclude else [],
            named=json.loads(a.diagnose.read_bytes()) if a.diagnose else [],
            forward=a.forward,
        )
    )
