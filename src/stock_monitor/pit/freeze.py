"""隔离回放的冻结与复核。只从已存原件构建，重新取数不得改变已封存实验。"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from .. import styles
from ..forecast.baselines import Walk
from ..forecast.prepare import validate_packet
from ..forecast.run import checked, digest, save
from . import design, evidence, sources
from .library import Capture, IntegrityError, Library, encode, sha


def _reference(lib, snap):
    """上轮增强版本可见的字段仍限于已匹配标题的类别及一项现金流。"""
    v = snap["facts"].get("cash")
    cash = None
    if v and v["value"]["page"] <= 10 and v["value"]["dataset"] == "RPT_DMSK_FN_CASHFLOW":
        body = lib.source(v["proof"][0])[2]
        cash = dict(
            symbol=snap["symbol"],
            period=v["period"],
            published=v["file"]["day"],
            fen=v["value"]["fen"],
            source=v["file"]["source"],
            page=v["value"]["page"],
            dataset=v["value"]["dataset"],
            sha256=sha(body),
        )
    return dict(symbol=snap["symbol"], asof=snap["asof"], events=snap["events"], cash=cash, errors={})


def audit(lib, panel, case, snapshot):
    evidence.validate(snapshot, case)
    copy = evidence.build(
        Capture(lib, receipts=snapshot["receipts"]), panel, case, sector_proof=snapshot["sector"]
    )
    if encode(copy) != encode(snapshot):
        raise IntegrityError("从指定原件无法重建同一份证据")
    return copy


def process(folder, plan_hash, root, *, verify=None):
    plan = checked(folder / "design.json", plan_hash)
    if plan["version"] != design.VERSION or not plan["rows"]:
        raise ValueError("样本清单格式错误")
    lib = Library(root)
    panel = design.load_panel(folder, plan)
    table = pd.read_csv(folder / "bench.csv")
    calendar = table[table.date.between(panel.dates[0], panel.dates[-1])].date.tolist()
    walk = Walk(panel, calendar)
    manifest = dict(
        design=plan_hash, calendar=plan["benchmark"], revision=evidence.REVISION, hashes={}, archive={}
    )
    if verify:
        locked = checked(folder / "packets.json", verify)
    else:
        (folder / "packets").mkdir(mode=0o700)
    for case in plan["rows"]:
        key = f"{case['id']:03d}.json"
        raw = checked(folder / "inputs" / key, case["input"])
        if verify:
            h = locked["archive"][key]
            snap = audit(lib, panel, case, lib.read(h))
        else:
            snap = evidence.build(Capture(lib), panel, case)
            h = lib.seal(snap)
            if lib.read(h) != snap:
                raise IntegrityError("存储校验失败")
        manifest["archive"][key] = h
        pkt = walk.packet(case, raw)
        pkt["filings"] = _reference(lib, snap)
        pkt["pit"] = snap
        validate_packet(case, pkt)
        file = folder / "packets" / key
        if verify:
            actual = checked(file, locked["hashes"][key])
            if encode(pkt) != encode(actual):
                raise IntegrityError("行情、披露和输入不一致")
            item = digest(file.read_bytes())
        else:
            item = save(file, pkt)
        manifest["hashes"][key] = item
        print(key, case["s"], len(snap["facts"]), len(snap["gaps"]), flush=True)
    if verify:
        if locked != manifest:
            raise IntegrityError("归档清单发生变化")
        return verify
    return save(folder / "packets.json", manifest)


def validate_plan(cases):
    days = cases["days"]
    if (
        cases["version"] != design.VERSION
        or cases["mode"] != "strict_tool"
        or cases["model"] != "deepseek-flash"
        or cases["strategy"] != "auto"
        or type(cases["diagnostic"]) is not bool
        or not days
        or days != sorted(set(days))
        or sorted(cases["prices"]) != days
        or not cases["rows"]
        or not cases["seed"].strip()
        or cases["policy"] != design.POLICY
    ):
        raise IntegrityError("选样规则、交易日或版本不匹配")
    used = set(cases["excluded"])
    for i, c in enumerate(cases["rows"], 1):
        if (
            set(c) != {"s", "id", "style", "n", "d", "input"}
            or type(c["id"]) is not int
            or c["id"] != i
            or not sources.symbol_ok(c["s"])
            or c["s"] in used
            or c["d"] not in days
            or c["style"] not in design.lock.ORDER
            or type(c["n"]) is not int
            or c["n"] != (5 if c["style"] == "reversal" else styles.period(c["style"]))
        ):
            raise IntegrityError("股票、编号、策略或主周期不合规")
        used.add(c["s"])
    if "forward" in cases:
        if (
            cases["diagnostic"]
            or {r["d"] for r in cases["rows"]} != {days[-1]}
            or design.forward_stamp(days[-1], datetime.fromisoformat(cases["forward"])) != cases["forward"]
        ):
            raise IntegrityError("前向快照有未封存的未来行情")
    elif any(days.index(r["d"]) + 20 >= len(days) for r in cases["rows"]):
        raise IntegrityError("历史评测缺少完整后验日历")
    if not cases["diagnostic"]:
        allocation = [(d, k) for d in sorted({r["d"] for r in cases["rows"]}) for k in design.lock.ORDER]
        if [(r["d"], r["style"]) for r in cases["rows"]] != allocation:
            raise IntegrityError("正式配对须每日每种策略各一只")


def validate_version(folder, plan, packets):
    index = checked(folder / "packets.json", packets)
    cases = checked(folder / "design.json", plan)
    validate_plan(cases)
    universe = {f"{c['id']:03d}.json" for c in cases["rows"]}
    if (
        set(index["hashes"]) != universe
        or set(index["archive"]) != universe
        or any({f.name for f in (folder / name).glob("*.json")} != universe for name in ("packets", "inputs"))
    ):
        raise IntegrityError("存在未登记或缺失的样本")
    if (
        index["design"] != plan
        or index["revision"] != evidence.REVISION
        or index["calendar"] != cases["benchmark"]
        or cases["benchmark"] != digest((folder / "bench.csv").read_bytes())
    ):
        raise IntegrityError("库与版本不匹配")
    for case in cases["rows"]:
        key = f"{case['id']:03d}.json"
        raw = checked(folder / "inputs" / key, case["input"])
        packet = checked(folder / "packets" / key, index["hashes"][key])
        if (
            set(packet) != {"s", "d", "n", "input", "close", "breadth_n", "windows", "filings", "pit"}
            or raw["as_of"] != case["d"]
            or raw["stock"]["symbol"] != case["s"]
            or raw["stock"]["spot"]["price"] != packet["close"]
            or styles.classify(raw["stock"], "auto", case["d"])["selected"] != case["style"]
        ):
            raise IntegrityError("输入、价格或日期不匹配")
        validate_packet(case, packet)
        evidence.validate(packet["pit"], case)
        peers = packet["pit"]["facts"].get("peers")
        if peers and any(
            abs(w["median_pct"] + w["relative_pp"] - packet["windows"][n]["own"]) > 0.00511
            for n, w in peers["value"]["windows"].items()
        ):
            raise IntegrityError("同业差异与个股本期收益不一致")
        if sha(encode(packet["pit"])) != index["archive"][key]:
            raise IntegrityError("公开档案不匹配")
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("design")
    cli.add_argument("--library", required=True, type=Path)
    cli.add_argument("--verify", help="用已锁定的原件、交易日和行情全量重算，不联网")
    opt = cli.parse_args()
    print(process(opt.folder, opt.design, opt.library, verify=opt.verify))
