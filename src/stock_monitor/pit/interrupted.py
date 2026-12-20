"""停止计费后的只读核对。单独封存，缺少正式记录保留为未启动或中断，永远不产生可发布的评定。"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..forecast import metrics, run
from . import depth, freeze, investigation, labels, protocol, score
from .library import IntegrityError, encode, sha

STOPPED = ("unfinished", "not_started")
VERSION = "stopped-inspection-1"
EXPERIMENTS = (*protocol.BRANCHES, "investigate")
REQUIRED = {"ordinary", "enhanced", "library", "computed", "incremental", "independent"}


def _files(folder, design, packets, plan):
    universe = {f"{r['id']:03d}.json" for r in plan["rows"]}
    groups = {name: {} for name in EXPERIMENTS}
    versions = {}
    blobs = {}
    active = folder / "question-set.json"
    keys = {}
    if active.exists():
        sig = run.digest(active.read_bytes())
        keys = investigation.inputs(folder, sig, design, packets)
        blobs[active.name] = sig
    for name, allocation in groups.items():
        pool = set(keys) if name == "investigate" else universe
        previous = None
        for tag in (name, name + "-remaining"):
            root = folder / tag
            if not root.exists():
                continue
            meta = root / "version.json"
            details = protocol._read(meta)
            rev = run.digest(meta.read_bytes())
            if (
                not pool
                or details["design"] != design
                or details["mode"] != plan["mode"]
                or details["model"] != plan["model"]
                or details["variant"] != name
                or not details["files"]
                or name in run.WITH_PACKET
                and details["packets"] != packets
                or name == "investigate"
                and details["investigation"] != blobs.get(active.name)
                or tag != name
                and rev != previous
            ):
                raise IntegrityError("实验归属或版本不符")
            previous = versions[tag] = rev
            started = {p.name for p in (root / "started").glob("*.json")}
            finished = {p.name for p in (root / "results").iterdir()}
            records = {p.name for p in (root / "records").iterdir()}
            if (
                not finished <= started <= pool
                or allocation.keys() & started
                or records != {n for n in finished if protocol._read(root / "results" / n)["ok"] is True}
            ):
                raise IntegrityError("有多余或重复的样本、回执或记录")
            expected = set(started)
            for k in started:
                prefix = str(int(k[:-5])) + "-"
                for stage in protocol.STAGES[name]:
                    expected.update((prefix + stage + ".stage", prefix + stage + ".receipt"))
                allocation[k] = tag
            if {p.name for p in (root / "started").iterdir()} - expected:
                raise IntegrityError("有未登记的调用")
            for sub in ("started", "results", "records"):
                for file in (root / sub).iterdir():
                    blobs[str(file.relative_to(folder))] = run.digest(file.read_bytes())
    return groups, versions, keys, sha(encode(blobs))


def _pending(root, case, key, name, version):
    item = dict(
        view="not_started",
        reason="not_started",
        ok=None,
        calls=[],
        tokens=0,
        receipts=0,
        version=version,
        seconds=None,
        stage=name,
    )
    if not root:
        return item
    first = protocol._read(root / "started" / key)
    if first != dict(
        **case,
        stage=name,
        version=version,
        view="blocked",
        ok=False,
        calls=[],
        tokens=0,
        receipts=0,
        requests=[],
    ):
        raise IntegrityError("中断的起始记录异常")
    item.update(view="unfinished", reason="unfinished")
    partial = False
    seen = set()
    for k in protocol.STAGES[name]:
        prefix = root / "started" / (str(case["id"]) + "-" + k)
        path = prefix.with_suffix(".stage")
        receipt = prefix.with_suffix(".receipt")
        if not path.exists():
            if receipt.exists():
                raise IntegrityError("找不到对应的模型请求")
            partial = True
            continue
        if partial:
            raise IntegrityError("跳过了未确认的阶段")
        stage = protocol._read(path)
        request = stage.get("request")
        if set(stage) != {"request"} or not protocol._hash(request):
            raise IntegrityError("请求摘要无效")
        if request in seen:
            raise IntegrityError("同一股票重复使用请求摘要")
        seen.add(request)
        item["calls"].append(k)
        if not receipt.exists():
            partial = True
        else:
            item["receipts"] += 1
            item["tokens"] += protocol._account(
                protocol._read(receipt), request, legacy=protocol._legacy_receipts(root, name, version)
            )
    return item


def audit(folder, design, packets):
    plan = freeze.validate_version(folder, design, packets)
    if "forward" in plan or plan["diagnostic"] or (folder / "submissions.json").exists():
        raise IntegrityError("不能与正式结算、诊断和前向组混合")
    groups, versions, paths, stamp = _files(folder, design, packets, plan)
    locked = run.checked(folder / "packets.json", packets)
    totals = {k: Counter() for k in EXPERIMENTS}
    output = []
    for c in plan["rows"]:
        key = f"{c['id']:03d}.json"
        pkt = run.checked(folder / "packets" / key, locked["hashes"][key])
        items = {}
        base = None
        for name, where in groups.items():
            if name == "investigate" and key not in paths:
                continue
            role = where.get(key)
            root = folder / role if role else None
            version = versions.get(role)
            if root is None or not (root / "results" / key).exists():
                if name in REQUIRED:
                    raise IntegrityError("基础组仍有未完成样本，不产生任何正式结论")
                item = _pending(root, c, key, name, version)
            elif name != "investigate":
                item, _, src = protocol.inspect(root, c, name, version, pkt, base)
                if name == "ordinary":
                    base = src
            else:
                item, _ = protocol.requests(root, c, name, version)
                if item["ok"]:
                    record = run.checked(root / "records" / key, item["record"])
                    data = record["report"]
                    if (
                        base is None
                        or item["fingerprint"] != base.fingerprint
                        or not depth.approved(base, pkt, data, record["audit"], followup=paths[key])
                        or item["p"] != data["p"]
                        or item["view"] != data["study"]["outlook"][str(c["n"])]
                    ):
                        raise IntegrityError("逐日审核资料部分缺失")
            counts = totals[name]
            counts[item["view"]] += 1
            counts.update(calls=len(item["calls"]), receipts=item["receipts"], tokens=item["tokens"])
            items[name] = item
        output.append((c, pkt, items))
    if not any(m[k] for m in totals.values() for k in STOPPED):
        raise IntegrityError("没有缺项的组必须按正式规程结算")
    return (
        dict(
            revision=VERSION,
            design=design,
            packets=packets,
            versions=versions,
            proof=stamp,
            counts=totals,
            passed_screen=False,
        ),
        output,
    )


def seal(folder, design, packets):
    if any((folder / name).exists() for name in ("labels.json", "stopped-prices.json", "score.json")):
        raise IntegrityError("已有后验，禁止补封")
    details, _ = audit(folder, design, packets)
    return run.save(folder / "stopped.json", details)


def verify(folder, seal_hash):
    doc = run.checked(folder / "stopped.json", seal_hash)
    copy, records = audit(folder, doc["design"], doc["packets"])
    if encode(doc) != encode(copy):
        raise IntegrityError("终止后记录或程序变化")
    return doc, records


def prices(folder, seal_hash):
    file = folder / "stopped-prices.json"
    if file.exists():
        raise IntegrityError("已有价格序列")
    doc, records = verify(folder, seal_hash)
    plan = run.checked(folder / "design.json", doc["design"])
    panel, bench = labels.load(folder, plan)

    def get(line):
        c, p, _ = line
        t = panel.dates.index(c["d"])
        days = panel.dates[t : t + c["n"] + 1]
        alt = labels.independent(c["s"], days, max(240, len(panel.dates) + 60))
        return dict(path=alt, result=labels.compute(c, p, panel, bench, alt))

    with ThreadPoolExecutor(2) as pool:
        values = list(pool.map(get, records))
    return run.save(file, dict(stopped=seal_hash, records=values))


def summarize(rows):
    def done(row, key):
        return key in row["views"] and row["views"][key] not in STOPPED

    def summaries(subset):
        results = {}
        for name in (*EXPERIMENTS, *metrics.RULES):
            planned = [r for r in subset if name in r["views"]]
            work = [r for r in planned if done(r, name)]
            scores = score.summarize(work, name)
            scores.update(
                planned=len(planned), **{s: sum(r["views"][name] == s for r in planned) for s in STOPPED}
            )
            results[name] = scores
        return results

    paired = {}
    for a, b in [*score.PAIRS, ("disprove", "investigate")]:
        selection = [r for r in rows if done(r, a) and done(r, b)]
        if not selection:
            continue
        paired[a + "_" + b] = dict(
            **score.comparison(selection, a, b),
            overlap=len(selection),
            before=score.summarize(selection, a),
            after=score.summarize(selection, b),
        )

    def split(k):
        return {str(g): summaries([r for r in rows if r[k] == g]) for g in sorted({r[k] for r in rows})}

    checks = score.gate(rows, "ordinary", "incremental")
    reason = "运行已停止，未完成预先约定的全部检验，禁止发布"
    return dict(
        size=len(rows),
        dates=len({r["d"] for r in rows}),
        checks=dict(incremental=[*checks, reason], disprove=[reason]),
        overall=summaries(rows),
        paired=paired,
        groups={k: split(k) for k in ("regime", "year", "n", "style", "information", "timing")},
        labels=Counter(r["status"] for r in rows),
        truth=Counter(metrics.truth(r["gain"]) or "unrated" for r in rows),
        operations={k: score._operations([r for r in rows if k in r["outcomes"]], k) for k in EXPERIMENTS},
        probability={
            k: metrics.probability([r for r in rows if done(r, k)], k)
            for k in ("matured", "cross_section", "analog", "challenger", "disprove", "investigate")
        },
    )


def assessment(folder, seal_hash, prices_hash):
    doc, records = verify(folder, seal_hash)
    material = run.checked(folder / "stopped-prices.json", prices_hash)
    if material["stopped"] != seal_hash:
        raise IntegrityError("后验归属不符")
    plan = run.checked(folder / "design.json", doc["design"])
    panel, bench = labels.load(folder, plan)
    marks = []
    for (case, packet, _), line in zip(records, material["records"], strict=True):
        row = labels.compute(case, packet, panel, bench, line["path"])
        if encode(row) != encode(line["result"]):
            raise IntegrityError("独立路径与成绩不一致")
        marks.append(row)
    rows = score.observations(folder, records, dict(labels=marks), panel)
    return dict(
        sealed=seal_hash,
        labels=prices_hash,
        passed_screen=False,
        diagnostic=True,
        stopped=True,
        rows=rows,
        report=summarize(rows),
    ), records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    steps = parser.add_subparsers(dest="cmd", required=True)
    init = steps.add_parser("seal")
    init.add_argument("design")
    init.add_argument("packets")
    check = steps.add_parser("prices")
    check.add_argument("seal")
    grade = steps.add_parser("score")
    grade.add_argument("seal")
    grade.add_argument("prices")
    opt = parser.parse_args()
    if opt.cmd == "seal":
        print(seal(opt.folder, opt.design, opt.packets))
    elif opt.cmd == "prices":
        print(prices(opt.folder, opt.seal))
    else:
        result, _ = assessment(opt.folder, opt.seal, opt.prices)
        print(run.save(opt.folder / "stopped-score.json", result))
