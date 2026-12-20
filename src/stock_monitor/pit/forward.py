"""前向测试只追加到期行情。原采集目录、研究快照、日期和模型回执都不改写。"""

from __future__ import annotations

import argparse
import io
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from .. import backfill
from ..datasource import history, local
from ..forecast import run
from . import design
from .library import IntegrityError


def sealed_time(plan, at):
    if (
        not plan.get("forward")
        or not isinstance(at, str)
        or design.forward_stamp(plan["days"][-1], datetime.fromisoformat(at)) != at
        or datetime.fromisoformat(at) < datetime.fromisoformat(plan["forward"])
    ):
        raise IntegrityError("前向预测封存时刻无效")
    return at


def required(plan):
    return max(r["n"] for r in plan["rows"])


def day_list(calendar, plan, limit):
    anchor = plan["days"][-1]
    if not history._valid_calendar(calendar, limit) or anchor not in calendar:
        raise ValueError("交易日历不合法或缺少判断日")
    i = calendar.index(anchor)
    if i < min(20, len(plan["days"]) - 1) or calendar[max(i - 20, 0) : i + 1] != plan["days"][-21:]:
        raise ValueError("交易日历与既有样本交集不一致")
    suffix = calendar[i + 1 : i + 1 + required(plan)]
    if len(suffix) != required(plan):
        raise ValueError("尚未到达最长结算期限，不生成部分成绩")
    return suffix


def check_indices(folder, days, raw):
    start = days[0]
    ref = pd.read_csv(folder / "bench.csv").set_index("date").close
    if start != ref.index[-1] or set(raw) != set(backfill.BACKFILL_INDICES):
        raise IntegrityError("基准日或独立指数不完整")
    for key, data in raw.items():
        series = pd.read_csv(io.BytesIO(data)).set_index("date").close
        series = series[(series.index >= start) & (series.index <= days[-1])]
        if list(series.index) != days or not all(math.isfinite(x) and x > 0 for x in series):
            raise IntegrityError("指数间交易日或收盘价冲突")
        if key == "沪深300":
            if ref.loc[start] != series.iloc[0]:
                raise IntegrityError("原有指数收盘价变化")
            extra = series.iloc[1:]
    return pd.concat([ref, extra])


def _observed(folder, plan, files):
    """源日历和独立指数只供核对，最长主周期之外的价格不进计分矩阵。"""
    cal = json.loads(files["close-dates.json"])
    days = day_list(cal, plan, history.cutoff())
    index = {name: files["idx-" + name + ".csv"] for name in backfill.BACKFILL_INDICES}
    allowed = {"close-dates.json", *("idx-" + name + ".csv" for name in index), *(d + ".csv" for d in days)}
    if set(files) != allowed:
        raise IntegrityError("到期资料清单不匹配")
    bench = check_indices(folder, [plan["days"][-1], *days], index)
    for d in days:
        history._parse(files[d + ".csv"], d)
    return days, bench


def _read(folder, plan, market, indexes):
    cal = json.loads((market / "close-dates.json").read_bytes())
    limit = history.cutoff()
    days = day_list(cal, plan, limit)
    records = {
        "close-dates.json": json.dumps(
            cal[cal.index(plan["days"][-1]) - 20 : cal.index(days[-1]) + 1]
        ).encode()
    }
    for d in days:
        records[d + ".csv"] = (market / "market-days" / (d + ".csv")).read_bytes()
    for name in backfill.BACKFILL_INDICES:
        key = "idx-" + name + ".csv"
        frame = pd.read_csv(indexes / key)
        data = frame[frame.date.between(plan["days"][-1], days[-1])]
        records[key] = data.to_csv(index=False).encode()
    _observed(folder, plan, records)
    return records


def append(folder, sealed, market, indexes):
    from . import protocol

    lock = run.checked(folder / "submissions.json", sealed)
    plan = run.checked(folder / "design.json", lock["design"])
    sealed_time(plan, lock.get("sealed_at"))
    if protocol.verify(folder, lock["design"], lock["packets"])[0] != lock:
        raise IntegrityError("前向预测变更")
    if (folder / "labels.json").exists():
        raise IntegrityError("已有结算")
    records = _read(folder, plan, market, indexes)
    directory = folder / "maturity"
    directory.mkdir(mode=0o700)
    for k, b in records.items():
        with (directory / k).open("xb") as out:
            out.write(b)
    return run.save(
        directory / "index.json", dict(sealed=sealed, files={k: run.digest(b) for k, b in records.items()})
    )


def extend(folder, plan, sealed, expected):
    directory = folder / "maturity"
    manifest = run.checked(directory / "index.json", expected)
    if manifest["sealed"] != sealed:
        raise IntegrityError("到期日线对应另一批预测")
    records = {}
    for key, stamp in manifest["files"].items():
        if Path(key).name != key or not key.endswith((".json", ".csv")):
            raise IntegrityError("无效的到期材料名称")
        data = (directory / key).read_bytes()
        if run.digest(data) != stamp:
            raise IntegrityError("后验价格或日历发生变化")
        records[key] = data
    days, index = _observed(folder, plan, records)
    root = local.market_dir() / "market-days"
    design.load_panel(folder, plan)
    paths = [root / (d + ".csv") for d in plan["days"]] + [directory / (d + ".csv") for d in days]
    panel = history._assemble(tuple((p, history._stamp(p)) for p in paths))[1]
    if tuple(index.loc[panel.dates[0] :].index) != panel.dates:
        raise IntegrityError("补充的后验日历与原日期有重叠或缺口")
    return panel, index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("sealed")
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--indexes", type=Path, required=True)
    a = parser.parse_args()
    print(append(a.folder, a.sealed, a.market, a.indexes))
