"""全分母配对。固定收益口径、信息集、计费次数及按日合并后的方向差异。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from ..forecast import baselines, independent, metrics, run
from . import labels, protocol
from .protocol import BRANCHES

TARGETS = ("ordinary", "incremental"), ("independent", "disprove")
VERSIONS = (*BRANCHES, *metrics.RULES)
PAIRS = (
    ("ordinary", "enhanced"),
    ("enhanced", "library"),
    ("ordinary", "library"),
    ("library", "computed"),
    ("computed", "incremental"),
    ("library", "incremental"),
    ("enhanced", "incremental"),
    ("ordinary", "incremental"),
    ("independent", "challenger"),
    ("independent", "disprove"),
    ("challenger", "disprove"),
    ("ordinary", "disprove"),
    ("incremental", "disprove"),
)


def _path(folder, case, name, record, panel):
    """双条件研究只作检验。甲乙的胜负不是机制为真的证明，也不能代替方向命中率。"""
    if not record["ok"] or name not in run.DEEP:
        return
    key = f"{case['id']:03d}.json"
    root = next(folder / v for v in (name, name + "-remaining") if (folder / v / "records" / key).is_file())
    data = run.checked(root / "records" / key, record["record"])["report"]
    i = panel.symbols.index(case["s"])
    t = panel.dates.index(case["d"])
    rows = [
        tuple(float(x[i, j]) for x in (panel.close, panel.previous, panel.volume))
        for j in range(t + 1, t + case["n"] + 1)
    ]
    return independent.settle(rows, case["n"], data["activity"])


def assemble(folder, outputs, truth):
    locked = run.checked(folder / "submissions.json", outputs)
    report, inputs = protocol.verify(folder, locked["design"], locked["packets"])
    if report != locked:
        raise ValueError("提交清单被改动")
    observed = run.checked(folder / "labels.json", truth)
    panel = labels.validate(folder, outputs, observed, inputs)
    return observations(folder, inputs, observed, panel)


def observations(folder, inputs, observed, panel):
    rows = []
    for (case, packet, results), label in zip(inputs, observed["labels"], strict=True):
        win = packet["windows"][str(case["n"])]
        views = {k: r["view"] for k, r in results.items()}
        views.update(baselines.baselines(win))
        probs = {k: win[k] for k in ("matured", "analog", "cross_section")}
        probs.update({k: results[k].get("p") for k in ("challenger", "disprove")})
        breadth = packet["windows"]["5"]["breadth"]
        details = {}
        for name, r in results.items():
            item = {
                k: r.get(k)
                for k in (
                    "ok",
                    "reason",
                    "field",
                    "rule",
                    "diagnostic",
                    "side",
                    "seconds",
                    "tokens",
                    "calls",
                    "receipts",
                    "stage",
                    "outlook",
                    "signature",
                )
            }
            if name in run.DEEP and label["status"] == "confirmed":
                item["path"] = _path(folder, case, name, r, panel)
            details[name] = item
        pit = packet["pit"]
        facts = pit["facts"]
        report_day = next((v["known_at"] for v in facts.values() if v["family"] == "report"), None)
        rows.append(
            dict(
                **label,
                views=views,
                probabilities=probs,
                outcomes=details,
                breadth=breadth,
                regime="普涨" if breadth >= 0.6 else "普跌" if breadth <= 0.4 else "分化",
                year=case["d"][:4],
                version={k: r["version"] for k, r in results.items()},
                close=packet["close"],
                facts=list(facts),
                gaps=pit["gaps"],
                filing=report_day,
                timing=(
                    "仅日期"
                    if any("file" in v and not v["file"]["published"] for v in facts.values())
                    else "有展示时间"
                    if any("file" in v for v in facts.values())
                    else "未采纳公告"
                ),
                information="有财报" if report_day else "缺财报",
            )
        )
    return rows


def summarize(rows, key):
    perf = metrics.performance(rows, key)
    valid = [r for r in rows if r["gain"] is not None]
    active = [r for r in valid if r["views"][key] in metrics.CALLS]
    perf.update(
        available=sum(r["views"][key] != "blocked" for r in rows),
        abstain=sum(r["views"][key] == "unclear" for r in rows),
        rejected=sum(r["views"][key] == "blocked" for r in rows),
        up_correct=sum(r["views"][key] == "up" and r["gain"] > 0 for r in active),
        down_correct=sum(r["views"][key] == "down" and r["gain"] < 0 for r in active),
        versus_best_constant=perf["correct"] - max(perf["up_on_same_calls"], perf["down_on_same_calls"]),
    )
    return perf


def comparison(rows, old, new):
    pair = metrics.compare(rows, old, new)
    both = [
        r for r in rows if r["gain"] is not None and all(r["views"][k] in metrics.CALLS for k in (old, new))
    ]
    pair.update(
        prior_correct=sum(metrics.points(r, old) > 0 for r in both),
        after_correct=sum(metrics.points(r, new) > 0 for r in both),
        changed=sum(r["views"][old] != r["views"][new] for r in both),
        same_date_directional=Counter(str(r["views"][old]) + "_" + str(r["views"][new]) for r in rows),
    )
    return pair


def _operations(rows, key):
    items = [r["outcomes"][key] for r in rows]
    elapsed = [r["seconds"] for r in items if r["receipts"] and r["seconds"] is not None]
    return dict(
        attempts=sum(len(r["calls"]) for r in items),
        receipts=sum(r["receipts"] for r in items),
        tokens=sum(r["tokens"] for r in items),
        seconds_p50=round(median(elapsed), 2) if elapsed else None,
        stages=dict(Counter(r["stage"] for r in items if not r["ok"])),
        reasons=dict(Counter(r["reason"] for r in items if r["reason"])),
        actions=dict(Counter(r["side"] for r in items if r["side"])),
        paths=dict(Counter(r["path"] for r in items if r.get("path"))),
    )


def gate(rows, old, new):
    failures = metrics._gate(rows, old, new)
    controls = (
        ("enhanced", "library", "computed")
        if new == "incremental"
        else ("challenger", "ordinary", "enhanced", "library", "computed", "incremental")
    )
    obj = summarize(rows, new)
    for key in controls:
        if key not in BRANCHES:
            continue
        a = summarize(rows, key)
        if (
            a["net"] >= obj["net"]
            or obj["accuracy"] is None
            or a["accuracy"] is not None
            and a["accuracy"] >= obj["accuracy"]
        ):
            failures.append("未同时超过" + protocol.NAMES[key] + "的命中率和净命中")
    if obj["available"] < summarize(rows, old)["available"]:
        failures.append("全样本核验通过数减少")
    if any(r["outcomes"][new]["receipts"] != len(r["outcomes"][new]["calls"]) for r in rows):
        failures.append("有未确认的模型调用")
    return failures


def evaluate(rows):
    metrics.validate(rows)
    if len({r["s"] for r in rows}) != len(rows):
        raise ValueError("股票重复")
    for r in rows:
        for k in BRANCHES:
            if (
                r["views"][k] not in ("up", "down", "unclear", "blocked")
                or (r["views"][k] == "blocked") == r["outcomes"][k]["ok"]
            ):
                raise ValueError("审核结果与预测不一致")

    def summary(subset):
        return {k: summarize(subset, k) for k in VERSIONS}

    def split(group):
        return {str(g): summary([r for r in rows if r[group] == g]) for g in sorted({r[group] for r in rows})}

    checks = {new: gate(rows, old, new) for old, new in TARGETS}
    return dict(
        size=len(rows),
        dates=len({r["d"] for r in rows}),
        labels=dict(Counter(r["status"] for r in rows)),
        truth=dict(Counter(metrics.truth(r["gain"]) or "unrated" for r in rows)),
        sources=dict(Counter(r["provider"] or "unknown" for r in rows)),
        overall=summary(rows),
        checks=checks,
        paired={a + "_" + b: comparison(rows, a, b) for a, b in PAIRS if a in BRANCHES and b in BRANCHES},
        operations={k: _operations(rows, k) for k in BRANCHES},
        probability={
            k: metrics.probability(rows, k)
            for k in ("matured", "cross_section", "analog", "challenger", "disprove")
        },
        groups={k: split(k) for k in ("d", "regime", "year", "n", "style", "information", "timing")},
        facts=dict(Counter(k for r in rows for k in r["facts"])),
        gaps=dict(Counter(k for r in rows for k in r["gaps"])),
    )


def score(folder, lock, truth):
    manifest = run.checked(folder / "submissions.json", lock)
    plan = run.checked(folder / "design.json", manifest["design"])
    rows = assemble(folder, lock, truth)
    report = evaluate(rows)
    return run.save(
        folder / "score.json",
        dict(
            sealed=lock,
            labels=truth,
            diagnostic=plan["diagnostic"],
            passed_screen=not plan["diagnostic"] and not any(report["checks"].values()),
            report=report,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("submissions")
    cli.add_argument("labels")
    args = cli.parse_args()
    print(score(args.folder, args.submissions, args.labels))
