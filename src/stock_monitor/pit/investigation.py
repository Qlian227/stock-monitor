"""有针对性的查证。只对原方案选中融资余额的全部样本打开日级资料，原组保留不动。"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ..ai_structured import Rejected
from ..forecast import run
from . import contrast, freeze, margin_path
from .library import IntegrityError, encode

VERSION = "balance-inquiry-1"
POLICY = (
    "只选原证伪组按事前规则指定融资余额的所有样本，包含失败与缺失。"
    "第一个问题只看端点，第二步才提供逐日核对和剔除绝对变动最大日的敏感性。"
    "审核保留原有否决权，增加对新增信息和后续可检验性的审核。"
    "以对应原证伪组为对照，比较通过数、明确率、命中率、净命中、共同方向纠错、概率误差。"
    "这是诊断性补充，不能替代主试验。只在首批同时提升命中率和净命中且不损失通过数后做跨期扩展。"
)
ASK = """下一步可补查这段区间的逐日融资余额与同窗行情，届时程序会核对最大单日变化及剔除后的端点差。
现在请只依据端点与已给行情提出一个能通过这项补查部分澄清的真实疑点。只问集中程度或持续性会如何影响对一个具体矛盾的理解。不能假定任何逐日分布。"""
WEIGH = """新拿到的逐日核查结果已经列明。研究阶段请直接回应刚才的问题，辨析全段差异和去掉最大变动后差异的关系。
这是计算敏感性，不是删除交易日回测，也不证明任何交易者意图。融资发生额只作规模参照，不要重复术语或比较读数。
把可核对的限制同两种假设联系起来。权衡必须具体使用新增的逐日分布，并交代为何它改变或不能改变期末判断。
不能用余额差或同窗价格本身强推出因果。缺口只问还未给出的资料，明确要查后续或下期，不能再索要本次提供的逐日明细。"""
CONTROL = """额外检查 followup。要求问题不偷看补查结果、最终取舍实质使用逐日记录、区分剔除最大变化的敏感性与实际序列、未把余额或融资成交额当净流量，提出的后续调查必须是本次没有提供的新证据。上述任意一项不合格即否决。"""


def eligible(folder, plan, packets):
    selected = []
    for case in plan["rows"]:
        key = f"{case['id']:03d}.json"
        pkt = run.checked(folder / "packets" / key, packets["hashes"][key])
        try:
            task = contrast.strategy(pkt, True)
        except Rejected as exc:
            if str(exc) not in {"no_common_fact", "no_new_fact"}:
                raise
            continue
        if task["extra"] == "credit":
            selected.append(key)
    return selected


def specification(folder, design, packets, track):
    plan = freeze.validate_version(folder, design, packets)
    index = run.checked(folder / "packets.json", packets)
    paths = run.checked(folder / "credit-track.json", track)
    if (
        "forward" in plan
        or paths["version"] != margin_path.VERSION
        or paths["design"] != design
        or paths["packets"] != packets
        or set(paths["paths"]) != set(index["hashes"])
    ):
        raise IntegrityError("补查试验和行情或路径不匹配")
    return dict(
        revision=VERSION,
        design=design,
        packets=packets,
        track=track,
        selected=eligible(folder, plan, index),
        diagnostic=plan["diagnostic"],
        rule=POLICY,
    )


def prepare(folder, design, packets, track, library):
    spec = specification(folder, design, packets, track)
    if not spec["selected"] or ((folder / "labels.json").exists() and not spec["diagnostic"]):
        raise IntegrityError("补查样本为空或已经揭开后验")
    margin_path.process(folder, design, packets, library, verify=track)
    print("锁定补查样本", len(spec["selected"]), flush=True)
    return run.save(folder / "question-set.json", spec)


def inputs(folder, signature, design, packets, library=None):
    spec = run.checked(folder / "question-set.json", signature)
    if spec != specification(folder, design, packets, spec["track"]):
        raise IntegrityError("补查设计变化")
    if library is not None:
        margin_path.process(folder, design, packets, library, verify=spec["track"])
    doc = run.checked(folder / "credit-track.json", spec["track"])
    return {k: doc["paths"][k] for k in spec["selected"]}


def tables(packet, rows, path):
    if "missing" in path:
        raise Rejected("missing_followup")
    if contrast.strategy(packet, True)["extra"] != "credit":
        raise Rejected("ineligible")
    v = packet["pit"]["facts"]["credit"]
    rec = path["records"]
    features = margin_path.describe(rec)
    if (
        set(path) != {"records", "features", "proof", "receipts"}
        or encode(features) != encode(path["features"])
        or path["proof"] != v["proof"][0]
        or [r["day"] for r in rec] != [r[0] for r in rows[-7:-1]]
        or len(rec) != 6
        or len({r["exchange"] for r in rec}) != 6
        or set(path["receipts"].values()) != {r["exchange"] for r in rec[1:-1]}
        or [rec[0]["exchange"], rec[-1]["exchange"]] != v["proof"][1:]
        or rec[0]["balance_fen"] != v["value"]["start_fen"]
        or rec[-1]["balance_fen"] != v["value"]["end_fen"]
        or features["net_fen"] != v["value"]["change_fen"]
        or any(
            r["return_pct"] != round((row[1] / row[2] - 1) * 100, 8)
            for r, row in zip(rec, rows[-7:-1], strict=True)
        )
    ):
        raise Rejected("trace_binding")
    return dict(
        来源="doc_credit 同源补查，逐日与交易所明细核对，成交额来自同期日线。截止前一交易日，不含判断日。",
        起点="首行为起点收盘，其后各日的余额差与涨跌可同窗核对。融资发生额只列交易所公布的融资买入额，不代表净流量。",
        逐日=[
            dict(
                日期=r["day"],
                余额分=r["balance_fen"],
                **(
                    {}
                    if not i
                    else dict(
                        余额差分=r["balance_fen"] - rec[i - 1]["balance_fen"],
                        该日涨跌百分数=r["return_pct"],
                        融资发生额分=r["purchase_fen"],
                        总成交额分=r["trade_fen"],
                    )
                ),
            )
            for i, r in enumerate(rec)
        ],
        余额增加日数=features["up_days"],
        余额减少日数=features["down_days"],
        最大单日变化占各日绝对变化总和的比例=features["largest_share"],
        分别移去每个绝对变化最大日后的余额差分=features["residuals"],
        敏感性边界="只从区间余额差中扣去各并列极值的变动额，每次只扣一日，不改变任何历史价格或原始余额。",
    )


def extra_review(data):
    text = data["study"]["balance"]
    if not re.search(
        r"剔除|去掉|扣除|分布|逐日|单日|集中|分散|连续|反复|交替|抵消|同向|间断|最大变动|最大变化", text
    ):
        raise Rejected("no_path_reasoning")
    if not re.search("后续|下期|下一|未来|此后|随后|接下来|往后|后期|往期以外", data["study"]["gap"]):
        raise Rejected("repeated_gap")


def verify(folder, signature):
    from . import depth, protocol

    spec = run.checked(folder / "question-set.json", signature)
    plan = run.checked(folder / "design.json", spec["design"])
    paths = inputs(folder, signature, spec["design"], spec["packets"])
    entry = run.checked(folder / "packets.json", spec["packets"])
    groups = {}
    hashes = {}
    observations = {}
    for name in ("investigate", "investigate-remaining"):
        p = folder / name
        if name.endswith("-remaining") and not p.exists():
            continue
        value = (p / "version.json").read_bytes()
        version = run.digest(value)
        info = json.loads(value)
        if (
            info["design"] != spec["design"]
            or info["packets"] != spec["packets"]
            or info.get("investigation") != signature
            or info["variant"] != "investigate"
            or info["model"] != plan["model"]
            or info["mode"] != plan["mode"]
            or not info["files"]
            or groups
            and version not in groups.values()
        ):
            raise IntegrityError("补充实验版本不匹配")
        groups[name] = version
        keys = {f.name for f in (p / "started").glob("*.json")}
        if (
            keys & hashes.keys()
            or keys - paths.keys()
            or keys != {f.name for f in (p / "results").glob("*.json")}
        ):
            raise IntegrityError("补充样本重复或错位")
        for case in plan["rows"]:
            k = f"{case['id']:03d}.json"
            if k not in keys:
                continue
            r, h = protocol.requests(p, case, "investigate", version)
            hashes[k] = h
            observations[k] = r
            if not r["ok"]:
                continue
            original = run.ordinary_dir(folder, k)
            source = json.loads((original / "results" / k).read_bytes())
            if not source["ok"] or source["input"] != case["input"]:
                raise IntegrityError("补查没有普通组依据")
            src = run.inspect_record(run.checked(original / "records" / k, source["record"]), case)
            packet = run.checked(folder / "packets" / k, entry["hashes"][k])
            record = run.checked(p / "records" / k, r["record"])
            data = record["report"]
            if (
                set(record) != {"report", "audit"}
                or src.fingerprint != r["fingerprint"]
                or not depth.approved(src, packet, data, record["audit"], followup=paths[k])
                or r["signature"] != depth.PROTOCOL
                or r["p"] != data["p"]
                or r["view"] != data["study"]["outlook"][str(case["n"])]
            ):
                raise IntegrityError("补查报告与原始路径或审核不符")
        if {f.name for f in (p / "records").iterdir()} != {k for k in keys if observations[k]["ok"]}:
            raise IntegrityError("补查的正式报告与通过数不一致")
    if set(hashes) != set(paths):
        raise IntegrityError("补查样本有遗漏")
    return dict(study=signature, groups=groups, hashes=hashes), observations


def seal(folder, signature):
    spec = run.checked(folder / "question-set.json", signature)
    if (folder / "labels.json").exists() and not spec["diagnostic"]:
        raise IntegrityError("已经揭开后验，不得补封")
    return run.save(folder / "question-lock.json", verify(folder, signature)[0])


def assess(folder, output, main):
    from ..forecast import metrics
    from . import score

    lock = run.checked(folder / "question-lock.json", output)
    obj, records = verify(folder, lock["study"])
    if obj != lock:
        raise IntegrityError("补查记录变更")
    data = run.checked(folder / "score.json", main)
    ref = run.checked(folder / "submissions.json", data["sealed"])
    spec = run.checked(folder / "question-set.json", lock["study"])
    if spec["design"] != ref["design"] or spec["packets"] != ref["packets"]:
        raise IntegrityError("两个试验不是相同样本")
    rows = score.assemble(folder, data["sealed"], data["labels"])
    if encode(rows) != encode(data["rows"]):
        raise IntegrityError("主试验记录变更")
    selected = []
    for row in rows:
        r = records.get(f"{row['id']:03d}.json")
        if r is None:
            continue
        row["views"]["investigate"] = r["view"]
        row["probabilities"]["investigate"] = r.get("p")
        row["outcomes"]["investigate"] = dict(r, side=None)
        selected.append(row)
    keys = ("disprove", "investigate")
    measures = {k: score.summarize(selected, k) for k in keys}
    a, b = map(measures.get, keys)
    eligible = (
        not spec["diagnostic"]
        and not b["missing"]
        and a["accuracy"] is not None
        and b["accuracy"] is not None
        and b["available"] >= a["available"]
        and b["accuracy"] > a["accuracy"]
        and b["net"] > a["net"]
    )
    return dict(
        sealed=output,
        main=main,
        diagnostic=True,
        selected=spec["selected"],
        summary=measures,
        probability={k: metrics.probability(selected, k) for k in keys},
        eligible_for_expansion=eligible,
        comparisons=score.comparison(selected, *keys),
        operations={k: score._operations(selected, k) for k in keys},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    op = cli.add_subparsers(dest="cmd", required=True)
    prep = op.add_parser("prepare")
    prep.add_argument("design")
    prep.add_argument("packets")
    prep.add_argument("track")
    prep.add_argument("--library", required=True, type=Path)
    close = op.add_parser("seal")
    close.add_argument("study")
    mark = op.add_parser("score")
    mark.add_argument("lock")
    mark.add_argument("main")
    a = cli.parse_args()
    if a.cmd == "prepare":
        print(prepare(a.folder, a.design, a.packets, a.track, a.library))
    elif a.cmd == "seal":
        print(seal(a.folder, a.study))
    else:
        print(run.save(a.folder / "question-score.json", assess(a.folder, a.lock, a.main)))
