"""策略自我迭代机制：硬门槛 → 偏差归因 → 提案生成（人工审核后生效）。

门槛（硬性，防单例总结与过拟合；DECISION-16/D1 拍板新口径）：
- 同策略版本决策跨度 ≥ MIN_TRADE_DAYS(20) 个交易日，
  或已跟踪满 T+5 的决策（不限 buy，买/观/避合计）≥ MIN_TRACKED_DECISIONS(50) 条；
  两者满足其一即可。废除旧 50-buy 口径（真实 buy 产出率 1%，统计上 2.4 年不可达）。
不达标时只展示统计，不产出提案；页面给出「还差多少、预计几个交易日」的进度引导
（按近期日均决策量推算，数据不足显示"—"）。

提案生成：基于归因切片起草 v(N+1) 策略草稿，每条修订注明依据的统计数字；
落 iteration_proposals 表（status=pending），在 /iterate 页人工审核：
- approve → 写入 strategy/{N+1}.md（仅新增文件，不切换默认版本）
- reject → 记录否决
系统任何情况下都不自动切换默认策略版本——迭代生效与否、何时启用新版，由人决定。

回填加速（DECISION-16）：与 B4 绑定交付（B4 未验收回填不得启用——用户 §4.6 一；
本批 B3/B4 同批，回填入口可用，绑定关系见 routes 的 BACKFILL_NEEDS_B4 注释）。
"""
import logging
import math
import re

from . import analyzer
from .db import dumps, get_db, loads, now
from .report import attribution_slices

log = logging.getLogger(__name__)

MIN_TRACKED_DECISIONS = 50   # 已跟踪满 T+5 的决策数门槛（不限 buy，买/观/避合计）
MIN_TRADE_DAYS = 20          # 版本决策跨度（交易日）门槛
ETA_RECENT_DAYS = 14         # 日均决策量推算窗口（自然日）：只看最近两周的产出节奏
SLICE_MIN_N = 10             # 切片显著性：每组样本下限（CB-6②）
SLICE_GAP_PP = 15.0          # 切片显著性：组间差下限（百分点）


def _recent_daily_rate(db, version: str) -> float | None:
    """该版本近期日均决策量（条/活跃交易日）：最近 ETA_RECENT_DAYS 个自然日内
    决策数 ÷ 有决策的日期数。窗口内无决策或日期数不足 2 → None（数据不足不推算）。"""
    row = db.execute(
        """SELECT COUNT(*) AS n, COUNT(DISTINCT substr(created_at, 1, 10)) AS d
           FROM analyses WHERE strategy_version = ?
             AND substr(created_at, 1, 10) >= date('now', ?)""",
        (version, f"-{ETA_RECENT_DAYS} days"),
    ).fetchone()
    if not row["d"] or row["d"] < 2 or not row["n"]:
        return None
    return row["n"] / row["d"]


def estimate_days(need: int, version: str | None = None) -> int | None:
    """按近期日均决策量推算攒够 need 条还需要的交易日数；数据不足返回 None。

    version=None 时按全部非 mock 版本推算（切片引导等跨版本场景）。
    """
    if need <= 0:
        return 0
    with get_db() as db:
        if version:
            rate = _recent_daily_rate(db, version)
        else:
            row = db.execute(
                """SELECT COUNT(*) AS n, COUNT(DISTINCT substr(created_at, 1, 10)) AS d
                   FROM analyses WHERE strategy_version != 'mock'
                     AND substr(created_at, 1, 10) >= date('now', ?)""",
                (f"-{ETA_RECENT_DAYS} days",),
            ).fetchone()
            rate = row["n"] / row["d"] if row["d"] and row["d"] >= 2 and row["n"] else None
    if not rate or rate <= 0:
        return None
    return math.ceil(need / rate)


def threshold_status(version: str) -> dict:
    """版本迭代门槛检查（DECISION-16/D1）：跨度 ≥20 交易日 OR 已跟踪决策 ≥50 条。

    两条路径都给出进度数字与预计剩余交易日（哪条更近一眼可见）：
    - tracked_eta：按近期日均决策量推算（estimate_days）；
    - span_eta：确定性数字（还差 20−跨度 个交易日，前提每个交易日有决策——日循环在场）。
    """
    with get_db() as db:
        tracked = db.execute(
            """SELECT COUNT(*) FROM decision_outcomes o
               JOIN analyses a ON a.id = o.analysis_id
               WHERE a.strategy_version = ? AND o.t5_pct IS NOT NULL""",
            (version,),
        ).fetchone()[0]
        tracked_buys = db.execute(
            """SELECT COUNT(*) FROM decision_outcomes o
               JOIN analyses a ON a.id = o.analysis_id
               WHERE a.strategy_version = ? AND a.decision = 'buy' AND o.t5_pct IS NOT NULL""",
            (version,),
        ).fetchone()[0]
        span = db.execute(
            """SELECT COUNT(DISTINCT substr(a.created_at, 1, 10)) FROM analyses a
               WHERE a.strategy_version = ?""",
            (version,),
        ).fetchone()[0]
        rate = _recent_daily_rate(db, version)
    need_tracked = max(0, MIN_TRACKED_DECISIONS - tracked)
    need_span = max(0, MIN_TRADE_DAYS - span)
    tracked_eta = (math.ceil(need_tracked / rate) if need_tracked and rate else
                   0 if not need_tracked else None)
    ok = tracked >= MIN_TRACKED_DECISIONS or span >= MIN_TRADE_DAYS
    etas = [e for e in (tracked_eta, need_span) if e is not None]
    return {
        "version": version, "ok": ok,
        "tracked": tracked, "tracked_buys": tracked_buys,
        "n_tracked_buys": tracked_buys,  # 兼容旧键（看板今日要点读取）
        "days_span": span,
        "tracked_eta": tracked_eta, "span_eta": need_span,
        "faster": ("done" if ok else
                   "tracked" if tracked_eta is not None and tracked_eta <= need_span else "span"),
        "eta_days": min(etas) if etas else None,
        "rule": (f"版本跨度 ≥{MIN_TRADE_DAYS} 个交易日，或已跟踪满 T+5 的决策"
                 f"（不限买/观/避）≥{MIN_TRACKED_DECISIONS} 条，满足其一即可"),
    }


def _next_version() -> str:
    """当前最大 vN + 1（忽略非 v数字 命名的风格模板）。"""
    nums = [int(m.group(1)) for p in analyzer.STRATEGY_DIR.glob("v*.md")
            if (m := re.fullmatch(r"v(\d+)", p.stem))]
    return f"v{max(nums, default=1) + 1}"


def slice_gap_note(s: dict) -> dict | None:
    """切片样本缺口（DECISION-16 页面引导）：该切片距「每组 n≥10」还差几条、缺在哪组。

    avoid/hold 切片按三刀的 a/b 组、单调性切片按三桶逐一检查；缺口取最大者。
    返回 {need, group} 或 None（样本已足）。"""
    if s.get("kind") == "mono":
        groups = [(b["label"], b["n"]) for b in s.get("buckets", [])]
    elif "cuts" in s:
        groups = [((f"{c['cut']}·{c['a_label']}"), c["a"]["n"]) for c in s.get("cuts", [])]
        groups += [((f"{c['cut']}·{c['b_label']}"), c["b"]["n"]) for c in s.get("cuts", [])]
    else:
        return None
    short = [(label, SLICE_MIN_N - n) for label, n in groups if n < SLICE_MIN_N]
    if not short:
        return None
    label, need = max(short, key=lambda x: x[1])
    return {"need": need, "group": label}


def significant_gap(ga: dict, gb: dict, metric: str) -> float | None:
    """两分组在 metric 上的差（ga−gb，百分点）；达「n≥10 且组间差≥15pp」才算显著
    （CB-6② 样本下限）。不显著返回 None。"""
    if ga["n"] < SLICE_MIN_N or gb["n"] < SLICE_MIN_N:
        return None
    va, vb = ga.get(metric), gb.get(metric)
    if va is None or vb is None:
        return None
    gap = va - vb
    return gap if gap >= SLICE_GAP_PP else None


def _build_changes(slices: list[dict]) -> list[dict]:
    """从归因切片提炼修订条目：每条含 修改说明 + 依据数字。切片样本不足(<10)不提炼。"""

    def grp_of(slice_name):
        s = next((x for x in slices if x["name"] == slice_name), None)
        return s if s else None

    changes = []

    def gap(a, b):
        if a is None or b is None:
            return 0.0
        return (a.get("hit_rate") or 0) - (b.get("hit_rate") or 0)

    mkt = grp_of("大盘环境")
    if mkt and mkt["a"]["n"] >= 10 and mkt["b"]["n"] >= 10 and gap(mkt["b"], mkt["a"]) >= 15:
        changes.append({
            "section": "决策标准-大盘维度",
            "old": "大盘弱势时个股买入决策应更保守",
            "new": "沪深300 当日收跌时，除非板块与个股主力资金双重逆势走强，否则不给 buy",
            "evidence": f"大盘收跌日买入命中率 {mkt['b']['hit_rate']}%（n={mkt['b']['n']}），"
                        f"显著低于收涨日 {mkt['a']['hit_rate']}%（n={mkt['a']['n']}）",
        })

    brd = grp_of("板块顺逆势")
    if brd and brd["a"]["n"] >= 10 and brd["b"]["n"] >= 10 and gap(brd["b"], brd["a"]) >= 15:
        changes.append({
            "section": "决策标准-板块维度",
            "old": "弱势板块中的个股逆势上涨概率低",
            "new": "所属板块当日收跌时，个股 buy 需额外两项证据（如同业主力资金排名前1/3、缩量止跌形态）",
            "evidence": f"板块下跌日逆势买入命中率 {brd['a']['hit_rate']}%（n={brd['a']['n']}），"
                        f"低于顺势 {brd['b']['hit_rate']}%（n={brd['b']['n']}）",
        })

    conf = grp_of("置信度校准")
    if conf and conf["a"]["n"] >= 10 and conf["b"]["n"] >= 10 and (conf["a"]["hit_rate"] or 0) <= (conf["b"]["hit_rate"] or 0):
        changes.append({
            "section": "输出格式-置信度",
            "old": "confidence 按 0~1 给出",
            "new": "confidence 必须与胜率对应：仅当可援引的强证据≥3项时才允许 ≥0.7，否则 ≤0.6",
            "evidence": f"高置信度(≥0.7)命中率 {conf['a']['hit_rate']}%（n={conf['a']['n']}）并未优于"
                        f"低置信度 {conf['b']['hit_rate']}%（n={conf['b']['n']}），置信度失准",
        })

    # —— DECISION-16 三切片修订模板（CB-6②：每条修订引用具体数字） ——
    avoid = grp_of("avoid 错杀率")
    if avoid:
        cut_labels = {"大盘涨跌日": ("决策标准-大盘维度(回避)",
                                "收涨日 avoid 需补充缩量止跌类证据（板块资金转正/分时企稳）方可回避",
                                "大盘收涨日 avoid 错杀率"),
                      "板块顺逆势": ("决策标准-板块维度(回避)",
                                "板块下跌日的个股回避需二次确认（板块止跌企稳 + 个股缩量），防错杀逆势抗跌股",
                                "板块下跌日 avoid 错杀率"),
                      "置信度": ("输出格式-置信度(回避)",
                                "confidence<0.7 的 avoid 降级为 hold（先观望一个交易日，T+1 复核后再定）",
                                "低置信度 avoid 错杀率")}
        for cut in avoid.get("cuts", []):
            g = cut_labels.get(cut["cut"])
            if not g:
                continue
            diff = significant_gap(cut["a"], cut["b"], "miss_rate")
            if diff is not None:
                changes.append({
                    "section": g[0],
                    "old": "回避决策沿用现行标准，无分组差异",
                    "new": g[1],
                    "evidence": (f"{g[2]} {cut['a']['miss_rate']}%（n={cut['a']['n']}）"
                                 f"显著高于{cut['b_label']} {cut['b']['miss_rate']}%（n={cut['b']['n']}），"
                                 f"组间差 {diff:.0f}pp——该分组回避过严，错杀本应回避掉的上涨"),
                })

    hold = grp_of("hold 踏空率")
    if hold:
        cut_labels = {"大盘涨跌日": ("决策标准-大盘维度(观望)",
                                "大盘收涨日不轻易 hold：个股与板块同步走强时必须给出 buy 或明确否决理由",
                                "大盘收涨日 hold 踏空率"),
                      "板块顺逆势": ("决策标准-板块维度(观望)",
                                "板块上涨日个股 hold 需附加「错失代价」评估：踏空风险高于拖延风险时改判 buy",
                                "板块上涨日 hold 踏空率"),
                      "置信度": ("输出格式-置信度(观望)",
                                "confidence≥0.7 却给 hold 需说明「等待什么证据」，无明确等待理由则升级为 buy",
                                "高置信度 hold 踏空率")}
        for cut in hold.get("cuts", []):
            g = cut_labels.get(cut["cut"])
            if not g:
                continue
            diff = significant_gap(cut["a"], cut["b"], "jump_rate")
            if diff is not None:
                # 双侧同报（CB-6②）：踏空侧触发修订，亏损侧数字写进依据防「hold 一刀切改 buy」过拟合
                changes.append({
                    "section": g[0],
                    "old": "观望为默认保守动作，不区分市况",
                    "new": g[1],
                    "evidence": (f"{g[2]} {cut['a']['jump_rate']}%（n={cut['a']['n']}）"
                                 f"显著高于{cut['b_label']} {cut['b']['jump_rate']}%（n={cut['b']['n']}），"
                                 f"组间差 {diff:.0f}pp；同期亏损侧（T+5≤−5%）占比 "
                                 f"{cut['a']['loss_rate']}%——修订仅限该分组，不做 hold 一刀切改 buy"),
                })

    mono = grp_of("置信度-收益单调性")
    if mono:
        full = [b for b in mono.get("buckets", []) if b["n"] >= SLICE_MIN_N and b["avg_t5"] is not None]
        if len(full) == 3 and not mono.get("monotonic"):
            seq = " / ".join(f"{b['avg_t5']}%（n={b['n']}）" for b in full)
            changes.append({
                "section": "输出格式-置信度(校准)",
                "old": "confidence 按 0~1 给出",
                "new": ("confidence 必须与后续收益单调对应：各置信度桶平均 T+5 须逐级递增，"
                        "连续两轮校验不单调则 confidence 仅允许用于组内排序、不得参与仓位计算"),
                "evidence": f"三桶平均 T+5 分别为 {seq}，未随置信度单调递增——置信度失准",
            })
    return changes


def generate_proposal(base_version: str = "v1") -> dict:
    """生成迭代提案草稿。门槛不达标时返回 {ok: False, reason}，不产出提案。"""
    th = threshold_status(base_version)
    if not th["ok"]:
        return {"ok": False,
                "reason": (f"样本门槛未达标：已跟踪 T+5 决策 {th['tracked']}/{MIN_TRACKED_DECISIONS}"
                           f"（不限买/观/避），版本跨度 {th['days_span']}/{MIN_TRADE_DAYS} 交易日。"
                           "继续积累，杜绝单例总结。")}

    slices = attribution_slices(version=base_version)
    changes = _build_changes(slices)
    if not changes:
        return {"ok": False, "reason": "门槛达标但归因切片未发现显著系统性偏差（各切片样本不足或差异不显著），本轮不产出提案。"}

    proposed = _next_version()
    base_text = analyzer.load_strategy(base_version)
    revision = "## 迭代修订（基于复盘统计，人工审核后生效）\n\n" + "\n".join(
        f"- **{c['section']}**：{c['old']} → {c['new']}\n  依据：{c['evidence']}" for c in changes
    )
    content = base_text.replace("## 输出格式", f"{revision}\n\n## 输出格式")
    if content == base_text:  # 模板无输出格式段则追加
        content = base_text + "\n\n" + revision

    with get_db() as db:
        cur = db.execute(
            """INSERT INTO iteration_proposals (base_version, proposed_version, trigger_stats,
                                                changes, content, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
            (base_version, proposed, dumps(th), dumps(changes), content, now()),
        )
        proposal_id = cur.lastrowid
    return {"ok": True, "id": proposal_id, "proposed_version": proposed,
            "n_changes": len(changes), "changes": changes}


def list_proposals() -> list[dict]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM iteration_proposals ORDER BY id DESC LIMIT 20"
        ).fetchall()
    out = []
    for r in rows:
        p = dict(r)
        p["trigger_stats"] = loads(p["trigger_stats"])
        p["changes"] = loads(p["changes"])
        out.append(p)
    return out


def decide(proposal_id: int, approve: bool) -> dict:
    """人工审核：approve=写策略文件（不切换默认版本）；否则记录否决。

    返回 {ok, msg}：ok=False 的「已处理过/拒绝覆盖」是未执行成功，路由据此走 err
    黄条通道（L2-7：不再冒充成功绿条）。
    """
    with get_db() as db:
        row = db.execute("SELECT * FROM iteration_proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise ValueError(f"提案不存在: {proposal_id}")
        p = dict(row)
        if p["status"] != "pending":
            return {"ok": False, "msg": f"提案已处理过（{p['status']}），无需重复操作"}
        if approve:
            path = analyzer.STRATEGY_DIR / f"{p['proposed_version']}.md"
            if path.exists():
                return {"ok": False, "msg": f"策略文件已存在，拒绝覆盖: {path.name}"}
            path.write_text(p["content"], encoding="utf-8")
        db.execute(
            "UPDATE iteration_proposals SET status = ?, decided_at = ? WHERE id = ?",
            ("approved" if approve else "rejected", now(), proposal_id),
        )
    return {"ok": True,
            "msg": f"提案 #{proposal_id} 已{'通过并写入策略文件（默认版本未变，需人工切换）' if approve else '否决'}"}
