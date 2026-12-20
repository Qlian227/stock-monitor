"""在读取后验前独立复核每个阶段，锁定全部通过、弃权和被拦截的请求。"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .. import analyzer
from .. import deep_research as core
from ..forecast import candidate, run, score
from . import depth, forward, freeze
from . import design as design_rules

STAGES = {
    "ordinary": ("submit_research",),
    "enhanced": ("submit_research",),
    "library": ("submit_research",),
    "computed": ("submit_research",),
    "incremental": ("submit_research",),
    "independent": ("focus", "research", "review"),
    "challenger": ("forecast", "research", "review"),
    "disprove": ("challenge_sources", "path_analysis", "review_falsification"),
}
NAMES = dict(
    ordinary="原普通",
    enhanced="上轮增强",
    library="只加档案",
    computed="档案与核算",
    incremental="增量解读",
    independent="原独立研判",
    challenger="上轮深度",
    disprove="深度证伪",
    up="恒涨",
    down="恒跌",
    momentum="延续",
    contrarian="反向",
    matured="到期频率",
    analog="形态相似",
    cross_section="截面基准",
)
BRANCHES = tuple(STAGES)
# 单独封存的补充试验不混入原八组的主检验。
STAGES["investigate"] = STAGES["disprove"]


def _hash(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s)


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("记录含有重复字段")
    return dict(items)


def _read(p):
    return json.loads(p.read_bytes(), object_pairs_hook=_unique)


def _account(receipt, request, *, legacy=False):
    """原有普通对照的回执仅记用量。新协议不能通过删除响应摘要伪装成原版回执。"""
    fields = {"request", "response", "prompt_tokens", "completion_tokens", "total_tokens"}
    total = receipt.get("total_tokens")
    if type(total) is not int or not 0 < total <= 100_000_000:
        raise ValueError("用量异常")
    if legacy:
        if set(receipt) != {"total_tokens"}:
            raise ValueError("原版凭据格式异常")
        return total
    if (
        set(receipt) not in (fields, fields | {"shape"})
        or not _hash(receipt["response"])
        or receipt["request"] != request
        or any(type(receipt[k]) is not int or receipt[k] < 0 for k in ("prompt_tokens", "completion_tokens"))
        or receipt["prompt_tokens"] + receipt["completion_tokens"] != total
    ):
        raise ValueError("调用凭据或用量不符")
    return total


def _shape(initial, r, branch, case, version):
    expected = dict(
        **case,
        stage=branch,
        version=version,
        view="blocked",
        ok=False,
        calls=[],
        tokens=0,
        receipts=0,
        requests=[],
    )
    if core.digest(initial) != core.digest(expected):
        raise ValueError("起始记录不匹配")
    base = set(initial) | {"seconds"}
    if (
        not base <= r.keys()
        or type(r["seconds"]) not in (float, int)
        or not math.isfinite(r["seconds"])
        or r["seconds"] < 0
        or type(r["tokens"]) is not int
        or type(r["receipts"]) is not int
        or not isinstance(r["calls"], list)
        or not isinstance(r["requests"], list)
        or not all(_hash(q) for q in r["requests"])
    ):
        raise ValueError("记录类型异常")
    if r["ok"]:
        keys = base | {"record", "signature", "fingerprint"}
        if branch not in run.DEEP:
            keys.update(("outlook", "side"))
        elif branch in ("challenger", "disprove", "investigate"):
            keys.add("p")
        if set(r) != keys or not _hash(r["fingerprint"]):
            raise ValueError("已通过的记录字段错误")
    elif set(r) - base - {"reason", "field", "rule", "diagnostic", "fingerprint"}:
        raise ValueError("被拦截的记录不能含预测或正文")


def _legacy_receipts(path, branch, version):
    if branch not in ("ordinary", "enhanced", "challenger", "independent"):
        return False
    info = run.checked(path / "version.json", version)
    return (
        info["files"]["forecast/run.py"] == "873372be2cd78b32bf35df0b76bb6ad3fcc36153cd741dddfae0774fa90368e4"
    )


def requests(path, case, branch, version):
    """拒绝重放、断点覆盖、重复阶段、漏项和无实体的计费回执。"""
    key = f"{case['id']:03d}.json"
    start = path / "started"
    initial = _read(start / key)
    r = _read(path / "results" / key)
    allowed = STAGES[branch]
    _shape(initial, r, branch, case, version)
    for row in (initial, r):
        if row["version"] != version or any(v != row[k] for k, v in case.items()):
            raise ValueError("组别或样本混用")
    calls = r["calls"]
    if (
        initial["ok"] is not False
        or initial["calls"]
        or initial["view"] != "blocked"
        or type(r["ok"]) is not bool
        or tuple(calls) != allowed[: len(calls)]
        or len(r["requests"]) != len(calls)
        or len(set(r["requests"])) != len(calls)
        or r["ok"]
        and (tuple(calls) != allowed or r["view"] not in ("up", "down", "unclear"))
    ):
        raise ValueError("调用顺序或状态异常")
    if not r["ok"] and (
        r["view"] != "blocked"
        or any(k in r for k in ("p", "outlook", "side", "record"))
        or (path / "records" / key).exists()
        or not r.get("reason")
    ):
        raise ValueError("未发布结果越过了审核")
    if r["ok"] and (not _hash(r["record"]) or "reason" in r):
        raise ValueError("已发布结果缺凭据")
    tokens = 0
    proof = {}
    for idx, name in enumerate(calls):
        q = r["requests"][idx]
        token = f"{case['id']}-{name}"
        stage = _read(start / (token + ".stage"))
        if not _hash(q) or stage != {"request": q}:
            raise ValueError("请求摘要不匹配")
        receipt = start / (token + ".receipt")
        if not receipt.exists():
            if r["ok"] or idx < len(calls) - 1:
                raise ValueError("模型回复未确认")
            continue
        data = _read(receipt)
        tokens += _account(data, q, legacy=_legacy_receipts(path, branch, version))
        proof[name] = data
    if (
        tokens != r["tokens"]
        or len(proof) != r["receipts"]
        or len(list(start.glob(str(case["id"]) + "-*.stage"))) != len(calls)
        or len(list(start.glob(str(case["id"]) + "-*.receipt"))) != len(proof)
    ):
        raise ValueError("阶段或计费凭据数量有变")
    return r, core.digest([initial, r, proof])


def inspect(path, case, branch, version, pkt, base):
    key = f"{case['id']:03d}.json"
    r, h = requests(path, case, branch, version)
    if branch in run.DEEP and base is None:
        if r["ok"] or r["calls"] or r.get("reason") != "ordinary_failed":
            raise ValueError("缺原始普通组审核结果")
    if not r["ok"]:
        return r, h, None
    if branch not in (*run.ARCHIVED, "disprove"):
        _, src = score.validate_submission(path.parent, key, case, path.name, version, pkt, base)
        return r, h, src
    record = run.checked(path / "records" / key, r["record"])
    if branch in run.ARCHIVED:
        if set(record) != {"record", "analysis", "archive"} or record["archive"] != core.digest(pkt):
            raise ValueError("档案与实验样本不匹配")
        normal = record["record"]
        src = run.inspect_record(normal, case)
        ctx = candidate.ArchiveStudy(pkt, branch, record["analysis"])
        signature = analyzer.prompt_hash(case["style"], strict_submission=True)
        raw = run.checked(path.parent / "inputs" / key, case["input"])
        _, expected = candidate.enrich(ctx, raw, "", signature)
        if (
            src.fingerprint != r["fingerprint"]
            or normal["decision"] != r["side"]
            or src.study["ordinary"][str(case["n"])] != r["view"]
            or src.study["ordinary"] != r["outlook"]
            or normal["snapshot"]["audit"]["prompt_hash"] != r["signature"]
            or expected != r["signature"]
        ):
            raise ValueError("普通档案研判身份不一致")
    else:
        if set(record) != {"report", "audit"}:
            raise ValueError("深度研判字段错误")
        data = record["report"]
        if (
            base.fingerprint != r["fingerprint"]
            or r["signature"] != depth.PROTOCOL
            or not depth.approved(base, pkt, data, record["audit"])
            or r["p"] != data["p"]
            or r["view"] != data["study"]["outlook"][str(case["n"])]
        ):
            raise ValueError("深度研判与原件、普通样本或审核不一致")
    return r, h, None


def versions(folder, plan, design, packets):
    mapping = {}
    universe = {f"{c['id']:03d}.json" for c in plan["rows"]}
    for name in BRANCHES:
        done = set()
        baseline = None
        for suffix in ("", "-remaining"):
            full = name + suffix
            root = folder / full
            if suffix and not root.exists():
                continue
            raw = (root / "version.json").read_bytes()
            info = json.loads(raw)
            if (
                info["design"] != design
                or info["variant"] != name
                or info["model"] != plan["model"]
                or info["mode"] != plan["mode"]
                or not info["files"]
                or name in run.WITH_PACKET
                and info["packets"] != packets
                or suffix
                and info != baseline
            ):
                raise ValueError("实验归属或算法锁不匹配")
            baseline = info
            keys = {p.name for p in (root / "started").glob("*.json")}
            if keys & done or keys != {p.name for p in (root / "results").glob("*.json")}:
                raise ValueError("实验记录不完整或发生重复")
            done.update(keys)
            expected_records = {key for key in keys if _read(root / "results" / key).get("ok") is True}
            if expected_records != {p.name for p in (root / "records").iterdir()}:
                raise ValueError("存在没有匹配审核记录的正文或正文丢失")
            ids = {str(int(key[:-5])) for key in keys}
            if any(
                p.name not in keys and p.name.split("-", 1)[0] not in ids
                for p in (root / "started").iterdir()
            ):
                raise ValueError("发现额外的请求编号")
            mapping[full] = run.digest(raw)
        if done != universe:
            raise ValueError("存在跳过或额外的个股")
    return mapping


def verify(folder, design, packets):
    if any((folder / f).exists() for f in ("stopped.json", "stopped-prices.json", "stopped-score.json")):
        raise ValueError("已终止的评测不可转入正式评估")
    plan = freeze.validate_version(folder, design, packets)
    if plan["mode"] != "strict_tool" or plan["model"] != "deepseek-flash":
        raise ValueError("研究模型不匹配")
    mapping = versions(folder, plan, design, packets)
    manifest = run.checked(folder / "packets.json", packets)
    report = dict(design=design, packets=packets, versions=mapping, rows={})
    if "forward" in plan and (folder / "submissions.json").is_file():
        seal_time = _read(folder / "submissions.json").get("sealed_at")
        report["sealed_at"] = forward.sealed_time(plan, seal_time)
    readings = []
    for case in plan["rows"]:
        key = f"{case['id']:03d}.json"
        run.checked(folder / "inputs" / key, case["input"])
        packet = run.checked(folder / "packets" / key, manifest["hashes"][key])
        receipts = report["rows"][key] = {}
        base = None
        row = {}
        for name in BRANCHES:
            path = next(
                folder / b for b in (name, name + "-remaining") if (folder / b / "started" / key).is_file()
            )
            item, h, src = inspect(path, case, name, mapping[path.name], packet, base)
            if name == "ordinary":
                base = src
            receipts[name] = h
            row[name] = item
        readings.append((case, packet, row))
    return report, readings


def seal(folder, design, packets):
    if (folder / "labels.json").exists():
        raise ValueError("已有后验，不得重封")
    data, _ = verify(folder, design, packets)
    plan = run.checked(folder / "design.json", design)
    if "forward" in plan:
        if (folder / "maturity").exists():
            raise ValueError("已有后验目录，不得补封前向预测")
        data["sealed_at"] = forward.sealed_time(plan, design_rules.forward_stamp(plan["days"][-1]))
    return run.save(folder / "submissions.json", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("plan")
    cli.add_argument("packets")
    opt = cli.parse_args()
    print(seal(opt.folder, opt.plan, opt.packets))
