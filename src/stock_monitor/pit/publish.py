"""离线报告。仅导出复验通过的正文、事实和计分，不能将拒绝的文本重新投入展示。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .. import styles
from ..ai_structured import Rejected
from ..forecast import run
from . import (
    contrast,
    inspect,
    interrupted,
    investigation,
    margin_path,
    materials,
    protocol,
    score,
    sources,
)
from .library import Capture, IntegrityError, Library, encode, sha

SCHEMA = "paired-review-1"
DIRECTIONS = {
    "not_started": "未启动",
    "unfinished": "中途中止",
    "up": "看涨",
    "down": "看跌",
    "unclear": "方向不明",
    "blocked": "未通过",
}
GROUPS = {"trial": "诊断样本", "discovery": "首批", "confirmation": "跨期复验", "forward": "前向观察"}
TITLES = {
    "ordinary": "原普通分析",
    "enhanced": "上轮增强",
    "library": "加入档案",
    "computed": "档案和程序核算",
    "incremental": "增量解读",
    "independent": "原独立研判",
    "challenger": "上轮深度",
    "disprove": "深度证伪",
    "investigate": "逐日补查",
    "cross_section": "历史截面",
    "analog": "相似样本",
    "matured": "到期频率",
    "momentum": "趋势延续",
    "contrarian": "反向判断",
    "up": "始终看涨",
    "down": "始终看跌",
}
DIMENSIONS = {
    "support": "事实支撑",
    "scope": "适用范围",
    "contrast": "竞争解释",
    "test": "验证方案",
    "relevance": "相关性",
    "question": "问题前提",
    "balance": "取舍",
    "thesis": "假设甲",
    "alternative": "假设乙",
    "gap": "待查问题",
    "outlook": "方向",
    "quality": "分析质量",
    "coherence": "前后一致性",
}
ISSUES = {"vague": "空泛", "unsupported": "依据不足", "action": "涉及交易指令", "conflict": "与证据冲突"}
FAILURES = {
    "not_started": "未启动",
    "unfinished": "中途中止",
    "truncated": "达到模型输出上限",
    "LLMError": "模型回复未通过原协议",
    "LLMServiceError": "服务调用异常",
    "shape": "字段或提交格式异常",
    "scope": "引用范围或事实断言违规",
    "binding": "来源绑定不符",
    "unsafe": "文字、数值或操作限制",
    "insufficient": "模型未提交有效判断",
    "ordinary_failed": "缺少普通组审核结果",
    "no_new_fact": "无合格新增材料",
    "no_common_fact": "缺少合格共同资料",
    "coherence": "方向或逻辑不一致",
    "unsupported_wording": "缺乏支持的表述",
    "test": "验证问题不合格",
    "price_only_test": "补查仅重复价格检验",
    "no_external_test": "缺外部核查",
    "unverified_followup": "补查内容未通过独立复核",
    "no_path_reasoning": "没有实质解释新增路径",
    "repeated_gap": "索要已提供的信息",
    "missing_followup": "逐日资料缺失",
    "stop": "本轮因上游异常停止",
    "duplicate": "重复依据或重复内容",
    "unobserved_driver": "偷带未观测原因",
    "prose": "文字格式不合规",
    "unmatched_guidance": "预告与实际未配对",
    "focus_missing": "缺乏关键依据",
    "generic_question": "问题过于笼统",
    "premise": "缺条件前提",
    "refs": "引用异常",
    "review": "复核格式不合规",
    "source": "资料来源不匹配",
    "invalid_shape": "回复结构校验失败",
    "declined": "模型暂缓判断",
    "timeout": "请求超时",
    "probability": "概率无效",
}


def why(r):
    if r["ok"]:
        return ""
    reason = r.get("reason", "")
    diagnosis = r.get("diagnostic")
    if diagnosis in FAILURES:
        return FAILURES[diagnosis]
    parts = reason.split("_")
    if len(parts) == 3 and parts[0] in ("review", "sources"):
        return DIMENSIONS.get(parts[2], "研判") + ISSUES.get(parts[1], "未通过")
    if len(parts) == 2 and parts[0] == "novelty":
        return "信息增量" + ISSUES.get(parts[1], "未通过")
    return FAILURES.get(reason, "校验未通过")


def _stock_name(lib, snap):
    cap = Capture(lib, receipts=snap["receipts"])
    _, pairs = sources.listings(cap, snap["symbol"], snap["asof"], [])
    issuers = {p.get("issuer", "") for p in pairs if p.get("issuer")}
    return issuers.pop() if len(issuers) == 1 else ""


def _selected(packet):
    try:
        task = contrast.strategy(packet, True)
    except Rejected as e:
        if str(e) not in ("no_common_fact", "no_new_fact"):
            raise
        return []
    return task["refs"]


def _text(folder, r, branch, key):
    # 只有通过协议复算的正文才进入只读查看器，不导出思维过程、原始工具参数和内部草稿。
    if not r["ok"] or branch not in run.DEEP:
        return None
    root = next(
        folder / name
        for name in (branch, branch + "-remaining")
        if (folder / name / "records" / key).is_file()
    )
    report = run.checked(root / "records" / key, r["record"])["report"]
    return dict(
        question=report["focus"]["question"],
        **{k: report["study"][k] for k in ("balance", "thesis", "alternative", "test", "gap")},
    )


def _outcome(folder, r, name, key):
    return dict(
        view=r["view"],
        error=why(r),
        reason=r.get("reason", ""),
        tokens=r["tokens"],
        duration=r["seconds"],
        p=r.get("p"),
        calls=len(r["calls"]),
        receipts=r["receipts"],
        text=_text(folder, r, name, key),
    )


def _panel(lib, snap, packet, sig):
    doc = inspect.locate(lib, snap["symbol"], snap["asof"], sig)
    if encode(doc.snapshot) != encode(snap):
        raise IntegrityError("正文与档案不一致")
    data = inspect.details(lib, doc, deep=True)
    cards = []
    for row in data["items"]:
        file = row["file"] or {}
        materials_list = row["sources"]
        # 通用查询 URL 缺原参数，原始请求通过档案摘要定位，只给能直接定位的公告或分类表链接。
        link = file.get("source")
        if row["key"] == "peers":
            link = materials_list[0]["url"]
        cards.append(
            dict(
                id=row["key"],
                title=row["name"],
                role=row["role"],
                text=row["description"],
                date=row["known"],
                page=row["page"],
                day_only=row["date_only"],
                url=link,
                received=max(s["fetched"] for s in materials_list),
                proof=[s["receipt"] for s in materials_list],
            )
        )
    try:
        worksheet = materials.worksheet(packet)
    except Rejected as e:
        if str(e) != "no_common_fact":
            raise
        worksheet = {}
    return dict(
        name=_stock_name(lib, snap),
        ref=sig,
        cards=cards,
        blocked=len(snap["facts"]) - len(cards),
        selected=_selected(packet),
        notes=[r["差异"] for r in worksheet.get("程序核算的差异", [])],
        gaps=snap["gaps"],
        repeated_cash=bool(packet["filings"]["cash"] and "cash" in snap["facts"]),
    )


def _report(folder, fingerprint):
    obj = run.checked(folder / "score.json", fingerprint)
    rows = score.assemble(folder, obj["sealed"], obj["labels"])
    results = score.evaluate(rows)
    if (
        encode(obj["rows"]) != encode(rows)
        or encode(obj["report"]) != encode(results)
        or obj["passed_screen"] != (not obj["diagnostic"] and not any(results["checks"].values()))
    ):
        raise IntegrityError("成绩、分母或发布条件被改动")
    return obj


def export(folder, root, group, signature, *, credit=None, extra=None):
    if group not in GROUPS:
        raise ValueError("未知组别")
    future = group == "forward"
    stopped = (folder / "stopped.json").is_file()
    if stopped:
        if future or group == "trial" or extra:
            raise IntegrityError("已终止的记录不能并入正式复验")
        graded = run.checked(folder / "stopped-score.json", signature)
        outputs = graded["sealed"]
        expected, pairs = interrupted.assessment(folder, outputs, graded["labels"])
        if encode(graded) != encode(expected):
            raise IntegrityError("已终止的分母或推导不符")
        doc = index = run.checked(folder / "stopped.json", outputs)
    else:
        graded = _report(folder, signature) if not future else None
        outputs = signature if future else graded["sealed"]
        index = run.checked(folder / "submissions.json", outputs)
        doc, pairs = protocol.verify(folder, index["design"], index["packets"])
    if encode(index) != encode(doc):
        raise IntegrityError("请求清单变化")
    design = run.checked(folder / "design.json", doc["design"])
    if (
        future != ("forward" in design)
        or design["diagnostic"] != (group == "trial")
        or graded
        and not stopped
        and graded["diagnostic"] != design["diagnostic"]
    ):
        raise IntegrityError("不能混用诊断、前向和历史样本")
    rows = {} if future else {r["id"]: r for r in graded["rows"]}
    manifest = run.checked(folder / "packets.json", doc["packets"])
    lib = Library(root)
    track = {}
    if credit:
        margin_path.process(folder, doc["design"], doc["packets"], root, verify=credit)
        track = run.checked(folder / "credit-track.json", credit)["paths"]
    supplement = {}
    added = {}
    if extra:
        supplement = run.checked(folder / "question-score.json", extra)
        if (
            future
            or not credit
            or encode(investigation.assess(folder, supplement["sealed"], signature)) != encode(supplement)
        ):
            raise IntegrityError("补查结果无法重算")
        lock = run.checked(folder / "question-lock.json", supplement["sealed"])
        if run.checked(folder / "question-set.json", lock["study"])["track"] != credit:
            raise IntegrityError("补充材料和计分错位")
        _, added = investigation.verify(folder, lock["study"])
    details = []
    for case, pkt, replies in pairs:
        key = f"{case['id']:03d}.json"
        content = _panel(lib, pkt["pit"], pkt, manifest["archive"][key])
        row = rows.get(case["id"], {})
        if row and not all(row[k] == v for k, v in case.items()):
            raise IntegrityError("身份不匹配")
        if key in added:
            replies = dict(replies, investigate=added[key])
        rec = {name: _outcome(folder, r, name, key) for name, r in replies.items()}
        views = {k: {"view": v} for k, v in row.get("views", {}).items() if k not in rec}
        distribution = pkt["windows"]["5"]["breadth"]
        segment = "普涨" if distribution >= 0.6 else "普跌" if distribution <= 0.4 else "分化"
        line = dict(
            code=case["s"],
            date=case["d"],
            n=case["n"],
            style=styles.label(case["style"]),
            regime=segment,
            width=distribution,
            close=pkt["close"],
            goal=row.get("end"),
            gain=row.get("gain"),
            alt=row.get("alt"),
            market=row.get("market"),
            short=row.get("strategy_gain"),
            status=row.get("status", "pending"),
            posterior=row.get("provider"),
            all={**rec, **views},
            trail=track.get(key),
            **content,
        )
        details.append(line)
    return dict(
        version=SCHEMA,
        stopped=stopped,
        group=group,
        label=GROUPS[group],
        checked=signature,
        submitted=outputs,
        sealed_at=index.get("sealed_at"),
        rows=details,
        comparison={} if future else graded["report"]["paired"],
        summary={} if future else graded["report"]["overall"],
        gate={} if future else graded["report"]["checks"],
        extra=supplement,
    )


def _csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "-", "+", "@")):
        return "'" + value
    return value


def collect(groups):
    seen = set()
    cohorts = {}
    for cohort in groups:
        group = cohort["group"]
        if cohort.get("version") != SCHEMA or group in cohorts or not cohort["rows"]:
            raise ValueError("不能混合不同版本或重复组")
        for row in cohort["rows"]:
            if row["code"] in seen:
                raise ValueError("样本在多个时期出现，不得合计")
            seen.add(row["code"])
            if group == "forward" and (row["gain"] is not None or row["status"] != "pending"):
                raise ValueError("未到期预测不进入历史成绩")
        cohorts[group] = cohort
    return cohorts


def csv_rows(path, cohorts):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        names = list(TITLES)
        columns = (
            "组别",
            "代码",
            "公告简称",
            "判断日",
            "市场环境",
            "策略",
            "计分周期",
            "判断日收盘",
            "到期日",
            "个股涨跌%",
            "复核涨跌%",
            "沪深300涨跌%",
            "验证状态",
        )
        writer.writerow([*columns, *[TITLES[n] for n in names], "可展示证据", "快照摘要"])
        for g in cohorts.values():
            for v in g["rows"]:
                verdicts = []
                for n in names:
                    r = v["all"].get(n)
                    verdicts.append((r.get("error") or DIRECTIONS[r["view"]]) if r else "")
                writer.writerow(
                    [
                        g["label"],
                        v["code"],
                        _csv_safe(v["name"]),
                        v["date"],
                        v["regime"],
                        v["style"],
                        v["n"],
                        v["close"],
                        v["goal"],
                        v["gain"],
                        v["alt"],
                        v["market"],
                        {"confirmed": "已核对", "pending": "未到期"}.get(v["status"], "未通过"),
                        *verdicts,
                        len(v["cards"]),
                        v["ref"],
                    ]
                )


def write(bundle, html, csv_path):
    cohorts = collect(bundle)
    data = dict(groups=cohorts, titles=TITLES, directions=DIRECTIONS, primary=protocol.BRANCHES)
    template = Path(__file__).with_name("review.html").read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("页面模板不完整")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    csv_rows(csv_path, cohorts)
    with html.open("x", encoding="utf8") as out:
        out.write(template.replace("__DATA__", text))
    return sha(html.read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(required=True, dest="cmd")
    panel = sub.add_parser("export")
    panel.add_argument("folder", type=Path)
    panel.add_argument("group", choices=GROUPS)
    panel.add_argument(
        "signature", help="中止组 stopped-score.json，历史组 score.json，前向组 submissions.json 的摘要"
    )
    panel.add_argument("out", type=Path)
    panel.add_argument("--library", type=Path, required=True)
    panel.add_argument("--credit")
    panel.add_argument("--extra")
    report = sub.add_parser("write")
    report.add_argument("html", type=Path)
    report.add_argument("csv", type=Path)
    report.add_argument("--input", nargs=2, action="append", required=True, metavar=("数据文件", "摘要"))
    o = cli.parse_args()
    if o.cmd == "export":
        print(
            run.save(o.out, export(o.folder, o.library, o.group, o.signature, credit=o.credit, extra=o.extra))
        )
    else:
        print(write([run.checked(Path(f), h) for f, h in o.input], o.html, o.csv))
