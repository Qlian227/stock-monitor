"""独立结算。只有全部版本和调用凭证已封存时才读后验，支持无网络逐日复算。"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .. import styles
from ..datasource import history, kline, stock
from ..forecast import run, settle
from ..review import evaluator
from . import design, forward, protocol


def independent(s, dates, bars):
    code, prefix = stock.normalize_symbol(s)
    try:
        source = kline.fetch_kline(prefix + code, bars=bars, fq="qfq")
        days = source.set_index("date").close.to_dict()
        return dict(
            symbol=s,
            provider=source.attrs["source"],
            fq="qfq",
            series={x: float(v) for x, v in days.items() if dates[0] <= x <= dates[-1]},
        )
    except (KeyError, ValueError, OSError) as e:
        return dict(symbol=s, error=type(e).__name__)


def compute(case, pack, panel, index, path):
    s, d, n = case["s"], case["d"], case["n"]
    if path["symbol"] != s or pack["s"] != s or pack["d"] != d or pack["input"] != case["input"]:
        raise ValueError("校验序列代码或输入错位")
    j, i = panel.dates.index(d), panel.symbols.index(s)
    dates = panel.dates[j : j + n + 1]
    if len(dates) != n + 1:
        raise ValueError("后验交易日不足")
    px, gains, _ = evaluator._local_returns(panel, i, j, n + 1)
    if not px or abs(px - pack["close"]) > history.CLOSE_TOLERANCE:
        raise ValueError("收盘基准不一致")
    item = dict(
        **case,
        end=dates[-1],
        gain=None,
        alt=None,
        market=round(float(100 * (index.loc[dates[-1]] / index.loc[d] - 1)), 6),
        provider=path.get("provider"),
        status="unverified",
        windows={},
    )
    if "error" in path:
        if set(path) != {"symbol", "error"}:
            raise ValueError("不能采用异常序列")
        return item
    series = path["series"]
    if (
        path.get("fq") != "qfq"
        or not item["provider"]
        or any(
            not d <= date <= dates[-1] or type(v) not in (float, int) or not math.isfinite(v) or v <= 0
            for date, v in series.items()
        )
    ):
        raise ValueError("外部复权序列不合规")
    _, other = evaluator._external_returns(series, dates)
    item["status"] = settle.compare(gains, other, n)
    if item["status"] == "confirmed":
        item.update(
            gain=round(gains[n], 6),
            alt=round(other[n], 6),
            path_error=round(max(abs(gains[t] - other[t]) for t in range(1, n + 1)), 6),
        )
    # 反转策略另存真实三日收益，禁止把五日预测当作三日预测打分。
    h = styles.spec(case["style"]).primary
    item["windows"] = {
        str(t): round(gains[t], 6)
        for t in (1, 3, 5, 20)
        if t <= n and settle.compare(gains, other, t) == "confirmed"
    }
    if h != n and str(h) in item["windows"]:
        item["strategy_gain"] = item["windows"][str(h)]
    return item


def _prices(folder, plan, locked, extra=None):
    if "forward" in plan:
        if not extra:
            raise ValueError("前向资料尚未完整到期")
        return forward.extend(folder, plan, locked, extra)
    if extra is not None:
        raise ValueError("历史样本不能接受后补价格")
    return load(folder, plan)


def load(folder, plan):
    panel = design.load_panel(folder, plan)
    bench = pd.read_csv(folder / "bench.csv").set_index("date").close
    if tuple(bench.loc[panel.dates[0] : panel.dates[-1]].index) != panel.dates:
        raise ValueError("后验日历错位")
    return panel, bench


def validate(folder, locked, data, rows):
    manifest = run.checked(folder / "submissions.json", locked)
    if data["sealed"] != locked or tuple(data[k] for k in ("design", "packets")) != (
        manifest["design"],
        manifest["packets"],
    ):
        raise ValueError("后验与预测未正确绑定")
    plan = run.checked(folder / "design.json", manifest["design"])
    panel, bench = _prices(folder, plan, locked, data.get("maturity"))
    if len(data["paths"]) != len(rows):
        raise ValueError("后验数量不一致")
    for (case, packet, _), entry in zip(rows, data["labels"], strict=True):
        path = data["paths"][str(case["id"])]
        if entry != compute(case, packet, panel, bench, path):
            raise ValueError("独立复算的后验标签不一致")
    return panel


def issue(folder, locked, *, copy=None, maturity=None):
    manifest = run.checked(folder / "submissions.json", locked)
    h, packets = manifest["design"], manifest["packets"]
    if (folder / "labels.json").exists():
        raise ValueError("后验已存在")
    if (folder / "question-set.json").is_file():
        from . import investigation

        question = run.digest((folder / "question-set.json").read_bytes())
        sealed = run.digest((folder / "question-lock.json").read_bytes())
        if run.checked(folder / "question-lock.json", sealed) != investigation.verify(folder, question)[0]:
            raise ValueError("须先封存对应的补查实验")
    expected, rows = protocol.verify(folder, h, packets)
    if manifest != expected:
        raise ValueError("预测在封存后有变")
    plan = run.checked(folder / "design.json", h)
    panel, bench = _prices(folder, plan, locked, maturity)
    if copy:
        source = run.checked(copy[0], copy[1])
        if source["design"] != h or source["packets"] != packets or not plan["diagnostic"]:
            raise ValueError("只有同一份诊断资料可以复用外部价格")
        paths = source["paths"]
    else:

        def get(row):
            c = row[0]
            t = panel.dates.index(c["d"])
            return str(c["id"]), independent(
                c["s"], panel.dates[t : t + c["n"] + 1], max(240, len(panel.dates) + 60)
            )

        with ThreadPoolExecutor(2) as pool:
            paths = dict(pool.map(get, rows))
    results = [compute(c, p, panel, bench, paths[str(c["id"])]) for c, p, r in rows]
    payload = dict(sealed=locked, design=h, packets=packets, labels=results, paths=paths)
    if maturity:
        payload["maturity"] = maturity
    return run.save(folder / "labels.json", payload)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("lock")
    cli.add_argument("--same-paths", nargs=2, metavar=("file", "sha256"))
    cli.add_argument("--maturity", help="前向组全部到期并核对日历后生成的 index.json 摘要")
    o = cli.parse_args()
    print(
        issue(
            o.folder,
            o.lock,
            maturity=o.maturity,
            copy=(Path(o.same_paths[0]), o.same_paths[1]) if o.same_paths else None,
        )
    )
