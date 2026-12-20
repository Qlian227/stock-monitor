"""离线中文对照单。只读取打分结果。不会把报告、代码或请求内容上传。"""

import argparse
import csv
import json
from pathlib import Path

from ..styles import label
from .metrics import AI

VIEW = {"up": "看涨", "down": "看跌", "unclear": "不明", "blocked": "拦截"}
NAME = {
    "ordinary": "普通原版",
    "enhanced": "普通新版",
    "independent": "独立研判旧版",
    "challenger": "深度新版",
    "down": "恒看跌",
    "up": "恒看涨",
    "cross_section": "量化截面",
    "momentum": "延续",
    "contrarian": "反转",
    "analog": "相似样本",
    "matured": "历史市场比例",
}


def translate(code):
    if not code:
        return ""
    if code.startswith("review_"):
        what = {
            "question": "研究问题",
            "balance": "权衡",
            "alternative": "竞争解释",
            "thesis": "主假设",
            "quality": "研究质量",
            "gap": "补充材料",
            "outlook": "方向",
            "coherence": "一致性",
            "test": "检验方案",
        }
        _, why, field = code.split("_", 2)
        return (
            what.get(field, "复核")
            + " · "
            + {"unsupported": "依据不足", "conflict": "矛盾", "vague": "不具体", "action": "越界操作"}.get(
                why, "未通过"
            )
        )
    return {
        "ordinary_failed": "上游未通过",
        "interrupted": "实验中断",
        "NameError": "开发版复核异常",
        "refs": "引用不合规",
        "LLMError": "分析未通过",
        "unsafe": "安全校验",
        "test": "检验方案不合规",
        "coherence": "内容矛盾",
    }.get(code, "校验未通过")


def build(files, out):
    rows = []
    columns = [
        "分组",
        "代码",
        "判断日",
        "策略",
        "市场",
        "周期",
        "到期日",
        "实际涨跌%",
        "独立源涨跌%",
        "沪深300%",
        "核对公告数",
        "现金流可核",
    ]
    with (out / "逐股核对.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns + [NAME[k] for k in NAME] + ["深度原版结果", "深度新版结果"])
        for file in files:
            body = json.loads(file.read_bytes())
            first = "challenger" in body["rows"][0]["views"]
            for r in body["rows"]:
                group = "首批" if first else "跨期复验"
                version = r["version"].get("challenger")
                cohort = first and body["rows"][0]["version"]["challenger"] == version
                mixed = first and len({x["version"]["challenger"] for x in body["rows"]}) > 1
                stage = "未测试" if not first else ("开发异常" if mixed and cohort else "正式对照")
                values = {k: VIEW[v] for k, v in r["views"].items()}
                reasons = {k: translate(v["reason"]) for k, v in r["outcomes"].items()}
                row = [
                    group,
                    r["s"],
                    r["d"],
                    label(r["style"]),
                    r["regime"],
                    r["n"],
                    r["end"],
                    r["gain"],
                    r["alt"],
                    r["market"],
                    r["events"],
                    "有" if r["cash"] else "缺",
                ]
                writer.writerow(
                    row + [values.get(k, "未测") for k in NAME] + [reasons.get(k) for k in AI[2:]]
                )
                rows.append(dict(meta=row, views=values, reasons=reasons, stage=stage))
    payload = json.dumps(dict(rows=rows, names=NAME), ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    page = Path(__file__).with_name("report.html").read_text()
    (out / "预测前后对照.html").write_text(page.replace("/*DATA*/", payload), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("scores", type=Path, nargs="+")
    args = cli.parse_args()
    build(args.scores, args.output)
