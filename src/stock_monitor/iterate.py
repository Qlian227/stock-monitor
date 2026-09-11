"""策略自我迭代机制：硬门槛 → 偏差归因 → 提案生成（人工审核后生效）。

门槛（硬性，防单例总结与过拟合；对应任务书 Phase 4）：
- 同策略版本 ≥ MIN_TRACKED_DECISIONS(50) 条已跟踪满 T+5 的 buy 决策，
  或该版本决策跨度 ≥ MIN_TRADE_DAYS(20) 个交易日；两者满足其一即可。
不达标时只展示统计，不产出提案。

提案生成：基于归因切片起草 v(N+1) 策略草稿，每条修订注明依据的统计数字；
落 iteration_proposals 表（status=pending），在 /iterate 页人工审核：
- approve → 写入 strategy/{N+1}.md（仅新增文件，不切换默认版本）
- reject → 记录否决
系统任何情况下都不自动切换默认策略版本——迭代生效与否、何时启用新版，由人决定。
"""
import json
import logging
import re

from . import analyzer
from .db import dumps, get_db, loads, now
from .report import attribution_slices

log = logging.getLogger(__name__)

MIN_TRACKED_DECISIONS = 50   # 已跟踪满 T+5 的 buy 决策数门槛
MIN_TRADE_DAYS = 20          # 版本决策跨度（交易日）门槛


def threshold_status(version: str) -> dict:
    """版本迭代门槛检查：达标才能生成提案。"""
    with get_db() as db:
        tracked = db.execute(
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
    ok = tracked >= MIN_TRACKED_DECISIONS or span >= MIN_TRADE_DAYS
    return {
        "version": version, "ok": ok, "n_tracked_buys": tracked, "days_span": span,
        "rule": f"≥{MIN_TRACKED_DECISIONS} 条已跟踪 T+5 的 buy 决策，或版本跨度 ≥{MIN_TRADE_DAYS} 个交易日",
    }


def _next_version() -> str:
    """当前最大 vN + 1（忽略非 v数字 命名的风格模板）。"""
    nums = [int(m.group(1)) for p in analyzer.STRATEGY_DIR.glob("v*.md")
            if (m := re.fullmatch(r"v(\d+)", p.stem))]
    return f"v{max(nums, default=1) + 1}"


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

    style = grp_of("风格档位")
    for g in (style or {}).get("groups", []):
        if g["n"] >= 10 and (g["hit_rate"] or 0) < 45:
            changes.append({
                "section": f"风格档位-{g['label']}",
                "old": "沿用现行档位门槛",
                "new": f"档位「{g['label']}」粗筛门槛整体收紧一档（量比/趋势/跌幅阈值从严 20%）",
                "evidence": f"该档 buy 命中率 {g['hit_rate']}%（n={g['n']}），低于 45% 底线",
            })
    return changes


def generate_proposal(base_version: str = "v1") -> dict:
    """生成迭代提案草稿。门槛不达标时返回 {ok: False, reason}，不产出提案。"""
    th = threshold_status(base_version)
    if not th["ok"]:
        return {"ok": False,
                "reason": f"样本门槛未达标：已跟踪 T+5 的 buy 决策 {th['n_tracked_buys']}/{MIN_TRACKED_DECISIONS}，"
                          f"版本跨度 {th['days_span']}/{MIN_TRADE_DAYS} 交易日。继续积累，杜绝单例总结。"}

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


def decide(proposal_id: int, approve: bool) -> str:
    """人工审核：approve=写策略文件（不切换默认版本）；否则记录否决。"""
    with get_db() as db:
        row = db.execute("SELECT * FROM iteration_proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise ValueError(f"提案不存在: {proposal_id}")
        p = dict(row)
        if p["status"] != "pending":
            return f"提案已处理过（{p['status']}）"
        if approve:
            path = analyzer.STRATEGY_DIR / f"{p['proposed_version']}.md"
            if path.exists():
                return f"策略文件已存在，拒绝覆盖: {path.name}"
            path.write_text(p["content"], encoding="utf-8")
        db.execute(
            "UPDATE iteration_proposals SET status = ?, decided_at = ? WHERE id = ?",
            ("approved" if approve else "rejected", now(), proposal_id),
        )
    return f"提案 #{proposal_id} 已{'通过并写入策略文件（默认版本未变，需人工切换）' if approve else '否决'}"
