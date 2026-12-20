"""封存结果、复核每份已发布报告的签名和引用，再生成成对得分。"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from . import candidate, independent
from .baselines import baselines
from .metrics import AI, RULES, _gate, compare, evaluate, performance
from .prepare import read_packet
from .run import checked, digest, inspect_record, save


def validate_submission(folder, key, case, variant, version, packet, ordinary=None):
    root = folder / variant
    started = root / "started" / key
    path = root / "results" / key
    if not started.exists():
        raise ValueError("未执行的分组不能当作已验证")
    result = json.loads((path if path.exists() else started).read_bytes())
    if any(result[k] != v for k, v in case.items()) or result["version"] != version:
        raise ValueError("样本或算法版本不符")
    if not path.exists():
        result["reason"] = "interrupted"
        receipts = list((root / "started").glob(str(case["id"]) + "-*.receipt"))
        result["receipts"] = len(receipts)
        result["tokens"] = sum(json.loads(f.read_bytes())["total_tokens"] for f in receipts)
    name = variant.removesuffix("-remaining")
    if len(result["calls"]) != len(set(result["calls"])):
        raise ValueError("检测到同一阶段重复调用")
    if not result["ok"]:
        if result["view"] != "blocked" or result.get("p") is not None:
            raise ValueError("未审核样本不可参与预测")
        return result, None
    if result["receipts"] != len(result["calls"]) or len(result["requests"]) != result["receipts"]:
        raise ValueError("缺模型回执")
    item = checked(root / "records" / key, result["record"])
    if name in ("ordinary", "enhanced"):
        if result["calls"] != ["submit_research"]:
            raise ValueError("普通研判调用次数异常")
        src = inspect_record(item, case)
        if (
            src.fingerprint != result["fingerprint"]
            or item["decision"] != result["side"]
            or src.study["ordinary"][str(case["n"])] != result["view"]
            or result["outlook"] != src.study["ordinary"]
            or item["snapshot"]["audit"]["prompt_hash"] != result["signature"]
        ):
            raise ValueError("普通研判的核验结果不一致")
        return result, src

    if ordinary is None or result["fingerprint"] != ordinary.fingerprint:
        raise ValueError("深度组使用了不同普通样本")
    report, audit = item["report"], item["audit"]
    if name == "independent":
        ok = (
            result["calls"] == ["focus", "research", "review"]
            and independent.approved(ordinary, report, audit)
            and independent.read_path(ordinary.study) == report["rows"]
        )
    else:
        ok = (
            result["calls"] == ["forecast", "research", "review"]
            and candidate.approved(ordinary, report, packet, audit)
            and result["p"] == report["estimate"]["p"]
        )
    if (
        not ok
        or result["view"] != report["study"]["outlook"][str(case["n"])]
        or result["signature"] != audit["protocol"]
    ):
        raise ValueError("独立研判校验未通过")
    return result, None


def assemble(folder, design, manifest, labels, *, ordinary_only=False):
    plan = checked(folder / "design.json", design)
    outcomes = checked(folder / "labels.json", labels)
    if outcomes["design"] != design or outcomes["packets"] != manifest:
        raise ValueError("标签与计划不匹配")
    branches = AI[:2] if ordinary_only else AI
    metadata = {}
    for name in branches:
        for suffix in ("", "-remaining"):
            v = name + suffix
            if suffix and not (folder / v).exists():
                continue
            blob = (folder / v / "version.json").read_bytes()
            meta = json.loads(blob)
            if (
                meta["variant"] != name
                or meta["design"] != design
                or meta["model"] != plan["model"]
                or meta["mode"] != plan["mode"]
                or not meta["files"]
                or name in ("challenger", "enhanced")
                and meta.get("packets") != manifest
            ):
                raise ValueError("实验清单、模式或数据版本不一致")
            metadata[v] = digest(blob)
    rows = []
    for case, label in zip(plan["rows"], outcomes["labels"], strict=True):
        if any(label[k] != v for k, v in case.items()):
            raise ValueError("标签错位")
        key = f"{case['id']:03d}.json"
        packet = read_packet(folder, case, manifest)
        win = packet["windows"][str(case["n"])]
        checked(folder / "inputs" / key, case["input"])
        results, versions = {}, {}
        src = None
        for name in branches:
            available = [v for v in (name, name + "-remaining") if (folder / v / "started" / key).exists()]
            if len(available) != 1:
                raise ValueError("样本遗漏或重复请求")
            v = available[0]
            r, record = validate_submission(folder, key, case, v, metadata[v], packet, src)
            if name == "ordinary":
                src = record
            results[name], versions[name] = r, metadata[v]
        views = {k: r["view"] for k, r in results.items()}
        views.update(baselines(win))
        probabilities = {k: win[k] for k in ("matured", "analog", "cross_section")}
        if not ordinary_only:
            probabilities["challenger"] = results["challenger"].get("p")
        breadth = packet["windows"]["5"]["breadth"]
        rows.append(
            dict(
                **label,
                views=views,
                probabilities=probabilities,
                version=versions,
                regime="普涨" if breadth >= 0.6 else "普跌" if breadth <= 0.4 else "分化",
                events=len(packet["filings"]["events"]),
                cash=bool(packet["filings"]["cash"]),
                outcomes={
                    k: {
                        f: r.get(f)
                        for f in ("reason", "side", "tokens", "seconds", "receipts", "stage", "outlook")
                    }
                    for k, r in results.items()
                },
            )
        )
    return rows


def score(rows):
    report = evaluate(rows)
    report["operations"] = {}
    for name in AI:
        stats = [r["outcomes"][name] for r in rows]
        elapsed = [x["seconds"] for x in stats if x["receipts"] and x["seconds"] is not None]
        report["operations"][name] = dict(
            receipts=sum(r["receipts"] for r in stats),
            tokens=sum(r["tokens"] for r in stats),
            median=round(median(elapsed), 2) if elapsed else None,
            reasons=dict(Counter(r["reason"] for r in stats if r["reason"])),
            actions=dict(Counter(r["side"] for r in stats if r["side"])),
        )
    return report


def record(folder, design, manifest, labels, ordinary_only=False):
    rows = assemble(folder, design, manifest, labels, ordinary_only=ordinary_only)
    if ordinary_only:
        if len({(r["s"], r["d"], r["n"]) for r in rows}) != len(rows):
            raise ValueError("复验重复样本")
        report = dict(
            overall={k: performance(rows, k) for k in (*AI[:2], *RULES)},
            paired=compare(rows, "ordinary", "enhanced"),
            checks=_gate(rows, "ordinary", "enhanced"),
            eligible=False,
        )
        return save(
            folder / "ordinary-score.json",
            dict(design=design, packets=manifest, labels=labels, rows=rows, report=report),
        )
    report = score(rows)
    variants = {k: len({r["version"][k] for r in rows}) for k in AI}
    if max(variants.values()) > 1:
        report["eligible"] = False
        report["versions"] = variants
        # 不用事后表现选择版本。每份版本组合均单列，不合并宣称改进。
        groups = {}
        for row in rows:
            group = tuple(row["version"][k] for k in AI)
            groups.setdefault(group, []).append(row)
        report["separate"] = [
            dict(ids=[r["id"] for r in group], score=score(group)) for group in groups.values()
        ]
    return save(
        folder / "score.json", dict(design=design, packets=manifest, labels=labels, rows=rows, report=report)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    for key in ("design", "manifest", "labels"):
        cli.add_argument(key)
    cli.add_argument("--ordinary-only", action="store_true")
    args = cli.parse_args()
    print(record(args.folder, args.design, args.manifest, args.labels, args.ordinary_only))
