"""复核融资余额端点之间实际发生的路径，独立于主实验，不能回写已经给过模型的证据。"""

from __future__ import annotations

import argparse
import math
from contextlib import nullcontext
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import httpx

from ..forecast import run
from . import design, evidence, freeze, sources
from .financial import fen
from .library import Capture, IntegrityError, Library, encode

VERSION = "finance-path-2"


def turnover_fen(panel, i, j):
    """日文件单位千元，但 Panel.amount 已在 history._parse 中换成元。以原始高低价和交易手数反核。"""
    amount, volume, low, high = [
        float(col[i, j]) for col in (panel.amount, panel.volume, panel.low, panel.high)
    ]
    if (
        not all(math.isfinite(x) and x > 0 for x in (amount, volume, low, high))
        or high < low
        or not low - 0.01 <= amount / (volume * 100) <= high + 0.01
    ):
        raise ValueError("成交额与交易手数或价格范围不一致")
    return int((Decimal(str(amount)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def describe(records):
    """端点同向、日级连续和单日集中是不同问题，任何一个都不能证明交易动机。"""
    if len(records) != 6:
        raise IntegrityError("融资序列少于六个交易日")
    if sorted(set(row["day"] for row in records)) != [row["day"] for row in records] or any(
        type(r["balance_fen"]) is not int
        or r["balance_fen"] <= 0
        or type(r["purchase_fen"]) is not int
        or r["purchase_fen"] < 0
        or type(r["trade_fen"]) is not int
        or r["trade_fen"] <= 0
        or r["purchase_fen"] > r["trade_fen"]
        or type(r["return_pct"]) not in (int, float)
        or not math.isfinite(r["return_pct"])
        or r["return_pct"] <= -100
        for r in records
    ):
        raise IntegrityError("日级金额、时序或行情不符")
    diffs = [b["balance_fen"] - a["balance_fen"] for a, b in zip(records, records[1:])]
    scale = sum(abs(x) for x in diffs)
    net = sum(diffs)
    high = max(abs(x) for x in diffs)
    return dict(
        up_days=sum(x > 0 for x in diffs),
        down_days=sum(x < 0 for x in diffs),
        net_fen=net,
        absolute_fen=scale,
        largest_step_fen=high,
        largest_share=round(high / scale, 6) if scale else None,
        efficiency=round(abs(net) / scale, 6) if scale else None,
        residuals=[net - delta for delta in diffs if abs(delta) == high],
        purchase_share=round(
            sum(x["purchase_fen"] for x in records[1:]) / sum(x["trade_fen"] for x in records[1:]), 6
        ),
        return_pct=round(100 * (math.prod(1 + r["return_pct"] / 100 for r in records[1:]) - 1), 4),
    )


def observe(panel, packet, library, *, client=None, pins=None):
    pit = packet["pit"]
    if "credit" not in pit["facts"]:
        return {"missing": "无已核对端点"}
    case = dict(s=packet["s"], d=packet["d"], n=packet["n"], input=packet["input"], style=pit["style"])
    evidence.validate(pit, case)
    s, d = case["s"], case["d"]
    i = panel.symbols.index(s)
    t = panel.dates.index(d)
    days = panel.dates[t - 6 : t]
    credit = pit["facts"]["credit"]
    item = credit["value"]
    if len(days) != 6 or item["start"] != days[0] or item["through"] != days[-1]:
        raise IntegrityError("补充材料时间与端点不相符")
    original = Capture(library, receipts=pit["receipts"])
    data, ref = sources.endpoint(original, sources.CREDIT, s, d, first=days[0])
    rows = sorted(data, key=lambda r: r["DATE"])
    if (
        ref != credit["proof"][0]
        or [r["DATE"][:10] for r in rows] != list(days)
        or any(r["SCODE"] != s for r in rows)
    ):
        raise IntegrityError("原始证券明细、证券或交易日不符")
    extra = Capture(library, client, receipts=pins)
    series = []
    for pos, (stamp, row) in enumerate(zip(days, rows, strict=True)):
        stream = original if pos in (0, 5) else extra
        balance, source = evidence._balance(stream, s, stamp, row)
        if pos in (0, 5) and (
            credit["proof"][1 if pos == 0 else 2] != source
            or balance != item["start_fen" if pos == 0 else "end_fen"]
        ):
            raise IntegrityError("新增路径与已封存的余额不符")
        j = t - 6 + pos
        gain = float(panel.close[i, j] / panel.previous[i, j] - 1)
        if not math.isfinite(gain) or gain <= -1:
            raise ValueError("当日成交额或收益缺失")
        series.append(
            dict(
                day=stamp,
                balance_fen=balance,
                purchase_fen=fen(row["RZMRE"]),
                trade_fen=turnover_fen(panel, i, j),
                return_pct=round(gain * 100, 8),
                exchange=source,
            )
        )
    if len(extra.used) != 4 or len({r["exchange"] for r in series}) != 6:
        raise IntegrityError("日级来源重复")
    return dict(records=series, proof=ref, receipts=extra.used, features=describe(series))


def process(folder, plan_hash, packets, library, *, download=False, verify=None):
    if verify and download:
        raise ValueError("复核不得访问网络")
    target = folder / "credit-track.json"
    plan = freeze.validate_version(folder, plan_hash, packets)
    panel = design.load_panel(folder, plan)
    doc = run.checked(target, verify) if verify else None
    if not verify and target.exists():
        raise ValueError("增量档案已经锁定")
    frozen = run.checked(folder / "packets.json", packets)
    lib = Library(library)
    context = (
        httpx.Client(timeout=httpx.Timeout(16, connect=9), trust_env=False) if download else nullcontext()
    )
    obj = dict(version=VERSION, design=plan_hash, packets=packets, paths={})
    with context as client:
        for case in plan["rows"]:
            key = f"{case['id']:03d}.json"
            pkt = run.checked(folder / "packets" / key, frozen["hashes"][key])
            locked = doc["paths"][key] if doc else None
            if verify and locked == {"missing": "逐日核对未通过"}:
                # 缺失凭据不能用后补资料替换，其状态也列入总数。
                result = locked
            else:
                try:
                    result = observe(
                        panel, pkt, lib, client=client, pins=locked.get("receipts", {}) if verify else None
                    )
                except IntegrityError:
                    raise
                except (httpx.HTTPError, KeyError, LookupError, ValueError, TypeError, AttributeError):
                    if verify:
                        raise
                    result = {"missing": "逐日核对未通过"}
            obj["paths"][key] = result
            print(key, case["s"], result.get("missing", "完整"), flush=True)
    if verify:
        if encode(doc) != encode(obj):
            raise IntegrityError("补充资料复算不符")
        return verify
    return run.save(target, obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("design")
    parser.add_argument("packets")
    parser.add_argument("--library", type=Path, required=True)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--download", action="store_true")
    opts.add_argument("--verify")
    a = parser.parse_args()
    print(process(a.folder, a.design, a.packets, a.library, download=a.download, verify=a.verify))
