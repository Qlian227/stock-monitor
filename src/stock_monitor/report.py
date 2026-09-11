"""离线复盘报告生成器：验收判定 + 偏差归因切片 + 模拟盘净值曲线重建。

「跑对」的判定标准（Phase 3 验收，写死在代码与报告里）：
1. buy 决策 T+5 命中率 ≥ 55%
2. buy 平均超额收益（vs 沪深300 同窗口）≥ +0.5%
3. 模拟盘区间净值 ≥ 沪深300 同期
4. 最大回撤 ≤ 15%
四项全过 = 跑对；未达标项按维度切片归因。

净值重建：equity(d) = 初始资金 + Σ已平仓 pnl(≤d) + Σ持仓浮动盈亏(@d 收盘)，
与引擎成交/平仓模型一致，是忠实重建。

用法: uv run python -m stock_monitor.report [--out docs/review-report.html]
"""
import argparse
import html as html_mod
import logging
from datetime import datetime

import pandas as pd

from . import cache
from .datasource import kline, stock
from .db import get_db, loads
from .review.stats import strategy_stats

log = logging.getLogger(__name__)

# 验收标准：名称 / 判定函数 / 方向说明
ACCEPTANCE = [
    ("hit_rate_t5", "buy 决策 T+5 命中率 ≥ 55%", lambda v: v is not None and v >= 55),
    ("avg_excess_t5", "buy 平均超额收益 vs 沪深300 ≥ +0.5%", lambda v: v is not None and v >= 0.5),
    ("net_vs_csi300", "模拟盘区间净值 ≥ 沪深300 同期", lambda v: v is not None and v >= 0),
    ("max_drawdown", "模拟盘最大回撤 ≤ 15%", lambda v: v is not None and v <= 15),
]


def _csi300_daily() -> pd.DataFrame:
    """沪深300 日K。数据源失败降级为空表（报告照常生成，净值段标注缺失）。"""
    try:
        return cache.cached("csi300_hist", 300, lambda: kline.fetch_kline("sh000300", bars=250, fq=""))
    except Exception as e:
        log.warning("报告取沪深300失败（净值段将缺失）: %s", e)
        return pd.DataFrame()


def _closes(symbol: str) -> dict[str, float]:
    """symbol 日收盘价 dict（前复权，取不到降级空）。"""
    def load():
        try:
            df = stock.fetch_daily(symbol, bars=250)
            return dict(zip(df["date"], df["close"]))
        except Exception as e:
            log.warning("报告取K线失败 %s: %s", symbol, e)
            return {}

    return cache.cached(f"report closes:{symbol}", 600, load)


def _close_asof(closes: dict[str, float], dates: list[str], d: str) -> float | None:
    """d 日收盘（停牌用 ≤d 的最近收盘）。"""
    i = dates.index(d) if d in dates else -1
    for j in range(i, -1, -1):
        if dates[j] in closes:
            return closes[dates[j]]
    return None


def equity_series() -> dict:
    """重建模拟盘逐日净值并对比沪深300。返回 {dates, equity, csi_pct, ret, csi_ret, max_dd, range}。"""
    with get_db() as db:
        initial = db.execute("SELECT initial_capital FROM sim_account WHERE id = 1").fetchone()[0]
        trades = [dict(r) for r in db.execute(
            """SELECT symbol, quantity, entry_price, entry_date, exit_date, pnl, status
               FROM sim_trades WHERE entry_date IS NOT NULL""").fetchall()]
    if not trades:
        return {"dates": [], "equity": [], "max_dd": None, "range": None}

    csi = _csi300_daily()
    all_dates = [d for d in csi["date"].tolist()]
    start = min(t["entry_date"] for t in trades)
    dates = [d for d in all_dates if d >= start]
    if not dates:
        return {"dates": [], "equity": [], "max_dd": None, "range": None}

    closes_map = {t["symbol"]: _closes(t["symbol"]) for t in trades}
    degraded = any(not c for c in closes_map.values())
    equity: list[float] = []
    for d in dates:
        total = initial
        for t in trades:
            if t["status"] == "closed" and t["exit_date"] and t["exit_date"] <= d:
                total += t["pnl"] or 0
            elif t["entry_date"] <= d and (not t["exit_date"] or t["exit_date"] > d or t["status"] == "open"):
                c = _close_asof(closes_map[t["symbol"]], all_dates, d)
                if c is not None:
                    total += (c - t["entry_price"]) * t["quantity"]
        equity.append(round(total, 2))

    csi_closes = [float(csi[csi["date"] == d]["close"].iloc[0]) for d in dates]
    csi_base = csi_closes[0] or 1.0
    csi_pct = [(c / csi_base - 1) * 100 for c in csi_closes]
    ret = (equity[-1] / initial - 1) * 100 if initial else 0.0
    peak, max_dd = equity[0], 0.0
    for v in equity:
        peak = max(peak, v)
        max_dd = max(max_dd, (peak - v) / peak * 100 if peak > 0 else 0.0)
    return {
        "dates": dates, "equity": equity, "csi_pct": csi_pct,
        "ret": round(ret, 2), "csi_ret": round(csi_pct[-1], 2),
        "net_vs_csi300": round(ret - csi_pct[-1], 2),
        "max_dd": round(max_dd, 2),
        "range": f"{dates[0]} ~ {dates[-1]}",
        "degraded": degraded,
    }


def _index_daily_pct() -> dict[str, float]:
    """沪深300 每日涨跌幅（归因切片用）。"""
    csi = _csi300_daily()
    out: dict[str, float] = {}
    prev = None
    for _, r in csi.iterrows():
        if prev is not None:
            out[str(r["date"])] = (float(r["close"]) / prev - 1) * 100
        prev = float(r["close"])
    return out


def attribution_slices(version: str | None = None) -> list[dict]:
    """偏差归因切片：大盘环境 / 板块顺逆势 / 置信度 / 风格档位 / 建议仓位相关性。

    version 指定时只统计该策略版本（迭代提案用），否则全量（复盘报告用）。
    """
    q = """SELECT a.symbol, a.decision, a.confidence, a.strategy_version, a.suggested_position,
                  a.snapshot, a.created_at, o.t5_pct, o.excess_t5_pct
           FROM analyses a JOIN decision_outcomes o ON o.analysis_id = a.id
           WHERE a.decision = 'buy' AND o.t5_pct IS NOT NULL"""
    params: tuple = ()
    if version:
        q += " AND a.strategy_version = ?"
        params = (version,)
    with get_db() as db:
        rows = db.execute(q, params).fetchall()
    idx_pct = _index_daily_pct()
    buys = []
    for r in rows:
        snap = loads(r["snapshot"]) or {}
        board = ((snap.get("stock") or {}).get("board_today") or {}).get("pct_change")
        buys.append({
            "date": r["created_at"][:10], "t5": r["t5_pct"], "excess": r["excess_t5_pct"],
            "conf": r["confidence"] or 0, "version": r["strategy_version"],
            "pos": r["suggested_position"], "board_pct": board, "idx_pct": idx_pct.get(r["created_at"][:10]),
        })
    if not buys:
        return []

    def grp(items):
        n = len(items)
        hit = sum(1 for x in items if x["t5"] > 0)
        ex = [x["excess"] for x in items if x["excess"] is not None]
        return {
            "n": n, "hit_rate": round(hit / n * 100, 1) if n else None,
            "avg_t5": round(sum(x["t5"] for x in items) / n, 2) if n else None,
            "avg_excess": round(sum(ex) / len(ex), 2) if ex else None,
        }

    def split(pred):
        a = [b for b in buys if pred(b) is True]
        b = [x for x in buys if pred(x) is False]
        return grp(a), grp(b), len(buys) - len(a) - len(b)

    slices = []

    up, down, na = split(lambda b: (b["idx_pct"] > 0) if b["idx_pct"] is not None else None)
    slices.append({"name": "大盘环境", "a_label": "大盘收涨日买入", "a": up, "b_label": "大盘收跌日买入", "b": down, "na": na,
                   "hint": "若收跌日买入亏损率显著更高 → 提案应加严大盘弱势时的 buy 门槛"})

    tail, head, na = split(lambda b: (b["board_pct"] < 0) if b["board_pct"] is not None else None)
    slices.append({"name": "板块顺逆势", "a_label": "板块下跌日逆势买入", "a": tail, "b_label": "板块上涨日顺势买入", "b": head, "na": na,
                   "hint": "逆势买入胜率低 → 提案应提高板块共振权重"})

    hi, lo, na = split(lambda b: b["conf"] >= 0.7)
    slices.append({"name": "置信度校准", "a_label": "高置信度(≥0.7)", "a": hi, "b_label": "低置信度(<0.7)", "b": lo, "na": na,
                   "hint": "高置信度若不比低置信度更准 → 置信度字段失准，提案应要求校准或改变其使用方式"})

    by_ver: dict[str, list] = {}
    for b in buys:
        by_ver.setdefault(b["version"], []).append(b)
    slices.append({"name": "风格档位", "groups": [{"label": v, **grp(items)} for v, items in sorted(by_ver.items())],
                   "hint": "某档位持续跑输 → 提案应收紧该档门槛或调整该档模板"})

    pos_pairs = [(b["pos"], b["t5"]) for b in buys if b["pos"] is not None]
    corr = None
    if len(pos_pairs) >= 10:
        xs = pd.Series([p[0] for p in pos_pairs])
        ys = pd.Series([p[1] for p in pos_pairs])
        corr = round(float(xs.corr(ys)), 3)
    slices.append({"name": "建议仓位相关性", "corr": corr, "n": len(pos_pairs),
                   "hint": "仓位系数与 T+5 收益的相关性应为正；不显著说明模型仓位建议无信息量"})
    return slices


def collect() -> dict:
    """汇总报告数据：版本统计 + 验收判定 + 归因切片 + 净值序列。"""
    stats_rows = strategy_stats()
    all_buys = [s for s in stats_rows if s["buy_with_t5"]]
    total_buys = sum(s["buy_with_t5"] for s in all_buys)
    total_hits = sum(s["buy_hit_t5"] for s in all_buys)
    total_excess = [s for s in all_buys if s["avg_excess_t5"] is not None]
    weighted_excess = (
        round(sum(s["avg_excess_t5"] * s["buy_with_t5"] for s in total_excess) / total_buys, 2)
        if total_buys and total_excess else None
    )
    eq = equity_series()
    metrics = {
        "hit_rate_t5": round(total_hits / total_buys * 100, 1) if total_buys else None,
        "avg_excess_t5": weighted_excess,
        "net_vs_csi300": eq.get("net_vs_csi300"),
        "max_drawdown": eq.get("max_dd"),
    }
    checks = [
        {"name": label, "value": metrics[key], "pass": judge(metrics[key])}
        for key, label, judge in ACCEPTANCE
    ]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "stats_rows": stats_rows, "checks": checks, "metrics": metrics,
        "slices": attribution_slices(), "equity": eq,
        "n_buys": total_buys,
    }


def _fmt(v, suffix="") -> str:
    return "—" if v is None else f"{v}{suffix}"


def render_html(data: dict) -> str:
    """自包含暗色自适应 HTML 报告。"""
    e = html_mod.escape
    rows_stats = "".join(
        f"<tr><td>{e(s['strategy_version'])}</td><td>{s['n_analyses']}</td><td>{s['n_buy']}</td>"
        f"<td>{s['buy_with_t5']}</td><td>{_fmt(s['hit_rate_t5'], '%')}</td><td>{_fmt(s['avg_buy_t5'], '%')}</td>"
        f"<td>{_fmt(s['avg_excess_t5'], '%')}</td><td>{s['n_closed']}</td>"
        f"<td>{_fmt(s['trade_win_rate'], '%')}</td><td>{_fmt(s['total_pnl'])}</td></tr>"
        for s in data["stats_rows"]
    )
    checks = "".join(
        f"<tr><td>{e(c['name'])}</td><td>{_fmt(c['value'])}</td>"
        f"<td class=\"{'ok' if c['pass'] else 'bad'}\">{'✓ 通过' if c['pass'] else '✗ 未达标'}</td></tr>"
        for c in data["checks"]
    )
    all_pass = all(c["pass"] for c in data["checks"])
    verdict = "跑对（四项验收全过）" if all_pass else "未跑对（存在未达标项，见下方归因）"

    slice_html = []
    for s in data["slices"]:
        if "groups" in s:
            g = "".join(
                f"<tr><td>{e(x['label'])}</td><td>{x['n']}</td><td>{_fmt(x['hit_rate'], '%')}</td>"
                f"<td>{_fmt(x['avg_t5'], '%')}</td><td>{_fmt(x['avg_excess'], '%')}</td></tr>"
                for x in s["groups"]
            )
            body = f"<table><tr><th>档位</th><th>n</th><th>T+5命中率</th><th>平均T+5</th><th>平均超额</th></tr>{g}</table>"
        elif s["name"] == "建议仓位相关性":
            body = f"<p>样本 {s['n']} 条，相关系数 <b>{_fmt(s['corr'])}</b></p>"
        else:
            def two(a, b):
                return (
                    f"<table><tr><th>分组</th><th>n</th><th>T+5命中率</th><th>平均T+5</th><th>平均超额</th></tr>"
                    f"<tr><td>{e(s['a_label'])}</td><td>{a['n']}</td><td>{_fmt(a['hit_rate'], '%')}</td>"
                    f"<td>{_fmt(a['avg_t5'], '%')}</td><td>{_fmt(a['avg_excess'], '%')}</td></tr>"
                    f"<tr><td>{e(s['b_label'])}</td><td>{b['n']}</td><td>{_fmt(b['hit_rate'], '%')}</td>"
                    f"<td>{_fmt(b['avg_t5'], '%')}</td><td>{_fmt(b['avg_excess'], '%')}</td></tr></table>"
                    + (f"<p class='muted'>另有 {s['na']} 条维度数据缺失未计入</p>" if s.get("na") else "")
                )
            body = two(s["a"], s["b"])
        slice_html.append(
            f"<div class='card'><h3>{e(s['name'])}</h3>{body}<p class='muted small'>{e(s['hint'])}</p></div>"
        )

    eq = data["equity"]
    eq_html = ""
    if eq.get("dates"):
        n = len(eq["dates"])
        step = max(1, n // 120)  # 采样至多120点，SVG 折线
        pts_eq, pts_csi = [], []
        eq0 = eq["equity"][0] or 1
        for i in range(0, n, step):
            x = i / max(1, n - 1) * 1000
            pts_eq.append(f"{x:.1f},{300 - (eq['equity'][i] / eq0 - 1) * 1000:.1f}")
            pts_csi.append(f"{x:.1f},{300 - eq['csi_pct'][i] / 100 * 1000 * (1 / 10):.1f}")
        eq_html = (
            f"<div class='card'><h3>模拟盘净值 vs 沪深300（区间 {e(eq['range'])}）"
            + (" <span class='bad'>（部分K线源不可用，曲线可能缺失浮动盈亏段）</span>" if eq.get("degraded") else "")
            + "</h3>"
            f"<svg viewBox='0 0 1000 320' style='width:100%;background:#8881;border-radius:8px'>"
            f"<line x1='0' y1='300' x2='1000' y2='300' stroke='#888'/>"
            f"<polyline fill='none' stroke='#4da3ff' stroke-width='2' points='{' '.join(pts_eq)}'/>"
            f"<polyline fill='none' stroke='#e5a54b' stroke-width='2' points='{' '.join(pts_csi)}'/>"
            f"</svg>"
            f"<p>区间收益 {_fmt(eq['ret'], '%')} vs 沪深300 {_fmt(eq['csi_ret'], '%')} · 最大回撤 {_fmt(eq['max_dd'], '%')}</p></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>模拟验证复盘报告</title><style>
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
<h1>模拟验证复盘报告</h1>
<div class="meta">生成 {e(data['generated_at'])} · buy 决策样本 {data['n_buys']} 条（T+5 已跟踪） · 数据源：真实行情回填与实时决策</div>
<h2>一、「跑对」验收判定</h2>
<div class="card"><b>结论：{verdict}</b>
<table><tr><th>验收标准</th><th>实测值</th><th>判定</th></tr>{checks}</table>
<p class="muted small">命中定义：buy 决策 T+5 收盘上涨占比；超额 = 个股 T+5 − 沪深300 同窗口。未达标项的归因见第三节。</p></div>
<h2>二、策略版本对照</h2>
<table><tr><th>版本</th><th>决策数</th><th>buy数</th><th>已跟踪buy</th><th>T+5命中率</th><th>平均T+5</th><th>平均超额</th><th>平仓数</th><th>胜率</th><th>总盈亏</th></tr>{rows_stats}</table>
{eq_html}
<h2>三、偏差归因切片</h2>
{''.join(slice_html) or '<p class="muted">暂无可归因的 buy 决策样本。</p>'}
<h2>四、说明</h2>
<p class="muted small">模拟盘规则：buy 次日开盘价成交、止损-8%/止盈+20%/最长20交易日/转avoid平仓；组合约束：总仓位≤80%、单票≤20%、同板块≤40%。回填模式（mock）用于链路验证，其指标反映规则决策而非 LLM 决策；LLM 版本指标见版本对照。本报告不构成投资建议。</p>
</body></html>"""


def generate(out_path: str = "docs/review-report.html") -> str:
    data = collect()
    html = render_html(data)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info("复盘报告已生成: %s", out_path)
    return out_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="生成离线复盘报告")
    ap.add_argument("--out", default="docs/review-report.html")
    args = ap.parse_args()
    path = generate(args.out)
    data = collect()
    print(f"报告: {path}")
    for c in data["checks"]:
        print(f"  {c['name']}: {c['value']} → {'通过' if c['pass'] else '未达标'}")


if __name__ == "__main__":
    main()
