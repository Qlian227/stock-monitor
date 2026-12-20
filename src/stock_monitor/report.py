"""从实际记录的决策与后续行情生成独立复盘报告和偏差切片。"""

import argparse
import html as html_mod
import logging
import math
from datetime import datetime

import pandas as pd

from . import styles
from . import cache
from .datasource import history
from .db import loads
from .review.stats import (
    HOLD_LOSS_T5,
    JUMP_T5,
    MISS_EXCESS,
    MISS_T5,
    average,
    avoid_missed,
    rate,
    sample_set,
    strategy_stats,
)

log = logging.getLogger(__name__)

# 验收标准：名称 / 判定函数 / 方向说明
ACCEPTANCE = [
    ("hit_rate_t5", "buy 决策 T+5 命中率 ≥ 55%", lambda v: v is not None and v >= 55),
    (
        "avg_excess_t5",
        "buy 平均超额收益 vs 沪深300 ≥ +0.5%",
        lambda v: v is not None and v >= 0.5,
    ),
]


def _csi300_daily() -> pd.DataFrame:
    """沪深300 日K。数据源失败降级为空表（报告照常生成，指数切片标注缺失）。"""
    frame = cache.peek_stale("csi300_hist")
    return frame if frame is not None else pd.DataFrame()


def _index_daily_pct() -> dict[str, float]:
    """相邻收盘日都有指数价格时才计算单日方向。"""
    csi = _csi300_daily()
    if csi.empty:
        return {}
    cutoff = history.cutoff()
    prices = pd.to_numeric(csi.set_index("date")["close"], errors="coerce")
    dates = sorted(
        d for d in set(prices.index).union(history.closed_days()) if d <= cutoff
    )
    prices = prices.where((prices > 0) & (prices < math.inf)).reindex(dates)
    return ((prices / prices.shift() - 1) * 100).dropna().to_dict()


def attribution_slices(
    version: str | None = None, *, index_pct: dict | None = None, samples=None
) -> list[dict]:
    """归因仅用当前模型、同模板和可靠时点的实时决策。"""
    pool = samples if samples is not None else sample_set(version=version)
    rows = [
        r
        for r in pool["rows"]
        if r["verified"]
        and r["t5_pct"] is not None
        and (not version or r["strategy_version"] == version)
    ]
    if not rows:
        return []
    idx_pct = _index_daily_pct() if index_pct is None else index_pct
    tracked = []
    for r in rows:
        day, clock = r["day"], r["created_at"][11:16]
        # 盘中还不知道当日指数收盘，不能据此归因并建议修改当时的决策。
        index = (
            idx_pct.get(day) if clock >= "15:00" or day < r["created_at"][:10] else None
        )
        try:
            item = loads(r["board"]) or {}
            board = item.get("pct_change") if item.get("date", day) == day else None
        except (ValueError, TypeError, AttributeError):
            board = None
        if type(board) not in (float, int) or not math.isfinite(board):
            board = None
        tracked.append(
            {
                "day": day,
                "symbol": r["symbol"],
                "decision": r["decision"],
                "t5": r["t5_pct"],
                "excess": r["excess_t5_pct"],
                "missed": avoid_missed(r["t5_pct"], r["excess_t5_pct"]),
                "conf": r["confidence"],
                "pos": r["suggested_position"],
                "board_pct": board,
                "idx_pct": index,
            }
        )
    buys = [x for x in tracked if x["decision"] == "buy"]

    def grp(items):
        n = len(items)
        hit = sum(1 for x in items if x["t5"] > 0)
        miss = sum(x["missed"] is True for x in items)
        jump = sum(x["t5"] >= JUMP_T5 for x in items)
        holdloss = sum(x["t5"] <= HOLD_LOSS_T5 for x in items)
        ex = [x["excess"] for x in items if x["excess"] is not None]
        return {
            "n": n,
            "days": len({x["day"] for x in items}),
            "symbols": len({x["symbol"] for x in items}),
            "hit_rate": round(hit / n * 100, 1) if n else None,
            "miss_rate": round(miss / n * 100, 1) if n else None,
            "jump_rate": round(jump / n * 100, 1) if n else None,
            "loss_rate": round(holdloss / n * 100, 1) if n else None,
            "avg_t5": round(sum(x["t5"] for x in items) / n, 2) if n else None,
            "avg_excess": round(sum(ex) / len(ex), 2) if ex else None,
            "n_excess": len(ex),
        }

    def split(items, pred):
        a, b = [], []
        for item in items:
            side = pred(item)
            if side is not None:
                (a if side else b).append(item)
        return grp(a), grp(b), len(items) - len(a) - len(b)

    slices = []

    up, down, na = split(buys, lambda b: (b["idx_pct"] > 0) if b["idx_pct"] else None)
    slices.append(
        {
            "name": "大盘环境",
            "a_label": "大盘收涨日买入",
            "a": up,
            "b_label": "大盘收跌日买入",
            "b": down,
            "na": na,
            "hint": "若收跌日买入亏损率显著更高 → 提案应加严大盘弱势时的 buy 门槛",
        }
    )

    tail, head, na = split(
        buys, lambda b: (b["board_pct"] < 0) if b["board_pct"] else None
    )
    slices.append(
        {
            "name": "板块顺逆势",
            "a_label": "板块下跌日逆势买入",
            "a": tail,
            "b_label": "板块上涨日顺势买入",
            "b": head,
            "na": na,
            "hint": "逆势买入胜率低 → 提案应提高板块共振权重",
        }
    )

    hi, lo, na = split(
        buys, lambda b: b["conf"] >= 0.7 if b["conf"] is not None else None
    )
    slices.append(
        {
            "name": "置信度校准",
            "a_label": "高置信度(≥0.7)",
            "a": hi,
            "b_label": "低置信度(<0.7)",
            "b": lo,
            "na": na,
            "hint": "只对比买入判断的后续上涨占比。样本差异不能单独证明模型失准。",
        }
    )

    pos_pairs = [(b["pos"], b["t5"]) for b in buys if b["pos"] is not None]
    corr = None
    if len(pos_pairs) >= 10:
        xs = pd.Series([p[0] for p in pos_pairs])
        ys = pd.Series([p[1] for p in pos_pairs])
        if xs.nunique() > 1 and ys.nunique() > 1:
            corr = round(float(xs.corr(ys)), 3)
    slices.append(
        {
            "name": "建议仓位相关性",
            "corr": corr,
            "n": len(pos_pairs),
            "hint": "至少 10 条样本且仓位与涨跌幅都存在差异时计算相关性，结果不代表因果关系",
        }
    )

    def decision_slice(kind_items: list, name: str, metric: str, hint: str) -> dict:
        cuts = []

        # 提案比较 a − b。a 始终是本项规则要复核的分组。
        def compare(label, pred, label_a, label_b, swap=False):
            left, right, missing = split(kind_items, pred)
            if swap:
                left, right = right, left
                label_a, label_b = label_b, label_a
            cuts.append(
                {
                    "cut": label,
                    "a_label": label_a,
                    "b_label": label_b,
                    "a": left,
                    "b": right,
                    "na": missing,
                }
            )

        compare(
            "大盘涨跌日",
            lambda x: x["idx_pct"] > 0 if x["idx_pct"] else None,
            "大盘收涨日",
            "大盘收跌日",
        )
        compare(
            "板块顺逆势",
            lambda x: x["board_pct"] < 0 if x["board_pct"] else None,
            "板块下跌日",
            "板块上涨日",
            swap=metric == "hold",
        )
        compare(
            "置信度",
            lambda x: x["conf"] >= 0.7 if x["conf"] is not None else None,
            "置信度≥0.7",
            "置信度<0.7",
            swap=metric == "avoid",
        )
        return {
            "name": name,
            "kind": metric,
            "overall": grp(kind_items),
            "cuts": cuts,
            "hint": hint,
        }

    avoids = [
        x for x in tracked if x["decision"] == "avoid" and x["missed"] is not None
    ]
    holds = [x for x in tracked if x["decision"] == "hold"]
    avoid = decision_slice(
        avoids,
        "avoid 错杀率",
        "avoid",
        f"个股 T+5 涨幅达到 {MISS_T5:g}% 或超额达到 {MISS_EXCESS:g} 个百分点时记为错失。"
        "涨幅未达门槛且缺少同期指数时，暂不计入分母。",
    )
    avoid["unresolved"] = sum(
        x["decision"] == "avoid" and x["missed"] is None for x in tracked
    )
    slices.append(avoid)
    slices.append(
        decision_slice(
            holds,
            "hold 踏空率",
            "hold",
            f"踏空 = 观望后个股 T+5 ≥+{JUMP_T5:g}%；同时报 t5≤{HOLD_LOSS_T5:g}% 的拖延亏损侧，两侧同看，"
            "防产出「hold 一刀切改 buy」的过拟合提案",
        )
    )
    buckets = []
    for label, lo_c, hi_c in (
        ("<0.5", None, 0.5),
        ("0.5~0.7", 0.5, 0.7),
        ("≥0.7", 0.7, None),
    ):
        sel = [
            x
            for x in buys
            if x["conf"] is not None
            and (lo_c is None or x["conf"] >= lo_c)
            and (hi_c is None or x["conf"] < hi_c)
        ]
        g = grp(sel)
        buckets.append({"label": label, **g})
    avg_seq = [b["avg_t5"] for b in buckets if b["n"] > 0 and b["avg_t5"] is not None]
    slices.append(
        {
            "name": "置信度-收益单调性",
            "kind": "mono",
            "buckets": buckets,
            "monotonic": (
                all(avg_seq[i] <= avg_seq[i + 1] for i in range(len(avg_seq) - 1))
                if len(avg_seq) == 3
                else None
            ),
            "hint": "仅比较买入判断，分组平均涨幅不能直接解释为预测准确率。",
        }
    )
    return slices


def collect() -> dict:
    """总体超额只在个股和指数数据同时存在的同一批样本上求均值。"""
    pool = sample_set()
    verified = {"rows": [r for r in pool["rows"] if r["verified"]]}
    stats_rows = strategy_stats(samples=verified)
    buys = [
        r
        for r in verified["rows"]
        if r["decision"] == "buy" and r["t5_pct"] is not None
    ]
    metrics = {
        "hit_rate_t5": rate(r["t5_pct"] > 0 for r in buys),
        "avg_excess_t5": average(r["excess_t5_pct"] for r in buys),
    }
    checks = [
        {"name": label, "value": metrics[key], "pass": judge(metrics[key])}
        for key, label, judge in ACCEPTANCE
    ]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "stats_rows": stats_rows,
        "checks": checks,
        "metrics": metrics,
        "slices": attribution_slices(samples=verified),
        "n_buys": len(buys),
        "n_excess": sum(r["excess_t5_pct"] is not None for r in buys),
        "n_backfill": 0,
    }


def _fmt(v, suffix="") -> str:
    return "—" if v is None else f"{v}{suffix}"


def render_html(data: dict) -> str:
    """自包含暗色自适应 HTML 报告。"""
    e = html_mod.escape
    rows_stats = "".join(
        f"<tr><td>{e(styles.label(s['strategy_version']))}</td><td>{s['n_analyses']}</td><td>{s['n_buy']}</td>"
        f"<td>{s['buy_with_t5']}</td><td>{_fmt(s['hit_rate_t5'], '%')}</td><td>{_fmt(s['avg_buy_t5'], '%')}</td>"
        f"<td>{_fmt(s['avg_excess_t5'], '%')}</td><td>{s['buy_with_excess']}</td></tr>"
        for s in data["stats_rows"]
    )
    checks = "".join(
        f"<tr><td>{e(c['name'])}</td><td>{_fmt(c['value'])}</td>"
        + (
            '<td class="muted">暂无可比样本</td></tr>'
            if c["value"] is None
            else f'<td class="{"ok" if c["pass"] else "bad"}">{"已达到" if c["pass"] else "未达到"}</td></tr>'
        )
        for c in data["checks"]
    )
    all_pass = all(c["pass"] for c in data["checks"])
    verdict = "达到两项参考标准" if all_pass else "尚未达到全部参考标准"

    if not data["n_buys"] or not data["n_excess"]:
        verdict = "缺少可用于对比的样本"
    slice_html = []
    for s in data["slices"]:
        if s.get("kind") == "mono":
            body = (
                "<table><tr><th>置信度桶</th><th>n</th><th>平均T+5</th></tr>"
                + "".join(
                    f"<tr><td>{e(b['label'])}</td><td>{b['n']}</td><td>{_fmt(b['avg_t5'], '%')}</td></tr>"
                    for b in s["buckets"]
                )
                + "</table>"
                + (
                    "<p class='muted'>三个区间的平均涨跌幅依次不下降。</p>"
                    if s.get("monotonic")
                    else "<p class='muted'>有区间缺少观测，或分组平均涨跌幅并未依次上升。</p>"
                )
            )
        elif "cuts" in s:
            # avoid 切片主指标=miss_rate（错杀率）；hold 切片主指标=jump_rate（踏空率），
            # 并加报 t5≤−5% 亏损侧占比（CB-6②：两侧同看防过拟合）
            metric, label = (
                ("miss_rate", "错杀率")
                if s["kind"] == "avoid"
                else ("jump_rate", "踏空率")
            )

            def row_for(cut, key, metric=metric):
                g = cut[key]
                loss = (
                    f"<td>{_fmt(g.get('loss_rate'), '%')}</td>"
                    if metric == "jump_rate"
                    else ""
                )
                return (
                    f"<tr><td>{e(cut['cut'])}</td><td>{e(cut[f'{key}_label'])}</td><td>{g['n']}</td>"
                    f"<td>{_fmt(g.get(metric), '%')}</td><td>{_fmt(g['avg_t5'], '%')}</td>{loss}</tr>"
                )

            body = (
                f"<p>可判断的 {e(s['kind'])} 决策 {s['overall']['n']} 条，"
                f"整体 {label} <b>{_fmt(s['overall'].get(metric), '%')}</b>"
                + (
                    f" · 亏损侧（T+5≤−5%）{_fmt(s['overall'].get('loss_rate'), '%')}"
                    if s["kind"] == "hold"
                    else ""
                )
                + (
                    f"。另有 {s['unresolved']} 条缺少同期指数，暂不计入"
                    if s.get("unresolved")
                    else ""
                )
                + "</p><table><tr><th>切维</th><th>分组</th><th>n</th>"
                f"<th>{label}</th><th>平均T+5</th>"
                + ("<th>亏损侧占比</th>" if s["kind"] == "hold" else "")
                + "</tr>"
                + "".join(row_for(c, "a") + row_for(c, "b") for c in s["cuts"])
                + "</table>"
                + "".join(
                    f"<p class='muted small'>{e(c['cut'])} 维度缺失 {c['na']} 条</p>"
                    for c in s["cuts"]
                    if c.get("na")
                )
            )
        elif s["name"] == "建议仓位相关性":
            body = f"<p>样本 {s['n']} 条，相关系数 <b>{_fmt(s['corr'])}</b></p>"
        else:

            def two(a, b, s=s):
                return (
                    f"<table><tr><th>分组</th><th>n</th><th>T+5命中率</th><th>平均T+5</th><th>平均超额</th><th>超额样本</th></tr>"
                    f"<tr><td>{e(s['a_label'])}</td><td>{a['n']}</td><td>{_fmt(a['hit_rate'], '%')}</td>"
                    f"<td>{_fmt(a['avg_t5'], '%')}</td><td>{_fmt(a['avg_excess'], '%')}</td><td>{a['n_excess']}</td></tr>"
                    f"<tr><td>{e(s['b_label'])}</td><td>{b['n']}</td><td>{_fmt(b['hit_rate'], '%')}</td>"
                    f"<td>{_fmt(b['avg_t5'], '%')}</td><td>{_fmt(b['avg_excess'], '%')}</td><td>{b['n_excess']}</td></tr></table>"
                    + (
                        f"<p class='muted'>另有 {s['na']} 条维度数据缺失未计入</p>"
                        if s.get("na")
                        else ""
                    )
                )

            body = two(s["a"], s["b"])
        slice_html.append(
            f"<div class='card'><h3>{e(s['name'])}</h3>{body}<p class='muted small'>{e(s['hint'])}</p></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>决策复盘报告</title><style>
:root {{ color-scheme: light dark; }} * {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ font-family:-apple-system,"PingFang SC",sans-serif; line-height:1.6; padding:24px; max-width:1080px; margin:0 auto; background:#fff; color:#1a1a1a; }}
@media (prefers-color-scheme: dark) {{ body {{ background:#0f1115; color:#d8dce3; }} .card {{ border-color:#2a2f3a !important; }} th {{ background:#20242e !important; }} tr:nth-child(even) td {{ background:#151922 !important; }} }}
h1 {{ font-size:1.4em; margin-bottom:4px; }} h2 {{ font-size:1.15em; margin:22px 0 10px; padding-bottom:6px; border-bottom:2px solid #8884; }} h3 {{ font-size:1em; margin-bottom:6px; }}
.meta {{ color:#888; font-size:.9em; margin-bottom:12px; }} .muted {{ color:#888; }} .small {{ font-size:.88em; }}
.card {{ border:1px solid #e2e5ea; border-radius:10px; padding:12px 16px; margin:10px 0; }}
table {{ border-collapse:collapse; width:100%; margin:8px 0; font-size:.92em; }}
th,td {{ border:1px solid #d5d9e0; padding:5px 9px; text-align:left; }} th {{ background:#eceff3; }} tr:nth-child(even) td {{ background:#fafbfc; }}
.ok {{ color:#0a7d43; font-weight:600; }} .bad {{ color:#c02626; font-weight:600; }}
</style></head><body>
<h1>决策复盘报告</h1>
<div class="meta">生成 {e(data["generated_at"])} · 已有 T+5 的买入判断 {data["n_buys"]} 条，仅含当前模型、同模板的可核实时点。按策略、股票和交易日保留首条，已剔除回填。</div>
<h2>一、决策表现</h2>
<div class="card"><b>{verdict}</b>
<table><tr><th>验收标准</th><th>实测值</th><th>判定</th></tr>{checks}</table>
<p class="muted small">命中率为买入判断后第 5 个交易日收盘上涨的比例。超额为个股同期涨幅减去沪深 300 涨幅，单位为百分点。</p></div>
<h2>二、策略版本对照</h2>
<table><tr><th>版本</th><th>决策数</th><th>buy数</th><th>已跟踪buy</th><th>T+5命中率</th><th>平均T+5</th><th>平均超额</th><th>超额样本</th></tr>{rows_stats}</table>
<h2>三、偏差归因切片</h2>
{"".join(slice_html) or '<p class="muted">暂无可归因的 buy 决策样本。</p>'}
<h2>四、说明</h2>
<p class="muted small">已剔除测试记录。超额收益按同期沪深 300 数据完整的 {data["n_excess"]} 条记录计算。大盘方向只统计决策时可知的指数收盘，不将盘中判断归入收涨或收跌组。历史回填采用当前模型，不能代替实时分析的实际表现。过往表现不代表未来结果，不构成投资建议。</p>
</body></html>"""


def generate(
    out_path: str = "docs/review-report.html", *, data: dict | None = None
) -> str:
    html = render_html(data if data is not None else collect())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info("复盘报告已生成: %s", out_path)
    return out_path


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="生成离线复盘报告")
    ap.add_argument("--out", default="docs/review-report.html")
    args = ap.parse_args()
    data = collect()
    path = generate(args.out, data=data)
    print(f"已生成报告 {path}")
    for c in data["checks"]:
        state = (
            "暂无可比样本"
            if c["value"] is None
            else "已达到"
            if c["pass"]
            else "未达到"
        )
        print(f"  {c['name']}  {_fmt(c['value'])}  {state}")


if __name__ == "__main__":
    main()
