"""按决策记录和后续实际行情生成策略建议。人工批准后才新增策略文件，默认版本独立设置。"""

import logging
import math
import re
from datetime import date, timedelta

from . import analyzer
from .db import dumps, get_db, loads, now
from .report import attribution_slices
from .review import stats
from .review.stats import decision_limit, sample_set

log = logging.getLogger(__name__)

MIN_TRACKED_DECISIONS = 50  # 已跟踪满 T+5 的决策数门槛（不限 buy，买/观/避合计）
MIN_TRADE_DAYS = 20  # 版本决策跨度（交易日）门槛
ETA_RECENT_DAYS = 14  # 日均决策量推算窗口（自然日）：只看最近两周的产出节奏
SLICE_MIN_N = 10
SLICE_MIN_DAYS = 5
SLICE_MIN_SYMBOLS = 3
SLICE_GAP_PP = 15.0


def _mature(version, samples):
    pool = samples if samples is not None else sample_set(version=version)
    return [
        r
        for r in pool["rows"]
        if r["verified"]
        and r["t5_pct"] is not None
        and (version is None or r["strategy_version"] == version)
    ]


def _eta(need, rows):
    if need <= 0:
        return 0
    start = (
        date.fromisoformat(decision_limit()) - timedelta(days=ETA_RECENT_DAYS)
    ).isoformat()
    recent = [r for r in rows if start <= r["day"]]
    days = len({r["day"] for r in recent})
    return math.ceil(need * days / len(recent)) if days >= 2 else None


def estimate_days(need: int, version: str | None = None, *, samples=None) -> int | None:
    return _eta(need, _mature(version, samples)) if need > 0 else 0


def threshold_status(version: str, *, samples=None) -> dict:
    """同一模型与模板的有效实时判断要同时覆盖足够多的交易日和股票日样本。"""
    rows = _mature(version, samples)
    tracked = len(rows)
    span = len({r["day"] for r in rows})
    need_span = max(0, MIN_TRADE_DAYS - span)
    tracked_eta = _eta(MIN_TRACKED_DECISIONS - tracked, rows)
    ok = tracked >= MIN_TRACKED_DECISIONS and span >= MIN_TRADE_DAYS
    return {
        "version": version,
        "ok": ok,
        "tracked": tracked,
        "tracked_buys": sum(r["decision"] == "buy" for r in rows),
        "days_span": span,
        "tracked_eta": tracked_eta,
        "span_eta": need_span,
        "eta_days": max(tracked_eta, need_span) if tracked_eta is not None else None,
        "rule": f"当前模型和模板的实时 T+5 决策（不限买入、观望、回避）≥{MIN_TRACKED_DECISIONS} 条，且覆盖 ≥{MIN_TRADE_DAYS} 个交易日。同股同日仅计首次。",
    }


def _next_version() -> str:
    """当前最大 vN + 1（忽略非 v数字 命名的风格模板）。"""
    nums = [
        int(m.group(1))
        for p in analyzer.STRATEGY_DIR.glob("v*.md")
        if (m := re.fullmatch(r"v(\d+)", p.stem))
    ]
    return f"v{max(nums, default=1) + 1}"


def _shortage(group):
    return max(
        0,
        SLICE_MIN_N - group["n"],
        SLICE_MIN_DAYS - group.get("days", 0),
        SLICE_MIN_SYMBOLS - group.get("symbols", 0),
    )


def slice_gap_note(s: dict) -> dict | None:
    """同组样本、交易日和股票数必须都够。缺口为至少还需的独立样本数。"""
    if s.get("kind") == "mono":
        groups = [(g["label"], g) for g in s["buckets"]]
    else:
        groups = [
            (f"{cut['cut']}·{cut[key + '_label']}", cut[key])
            for cut in s.get("cuts", [])
            for key in ("a", "b")
        ]
    if not groups:
        return None
    label, group = max(groups, key=lambda pair: _shortage(pair[1]))
    need = _shortage(group)
    if not need:
        return None
    return {
        "need": need,
        "group": f"{label}，已有 {group['days']} 天、{group['symbols']} 只股票",
    }


def significant_gap(ga: dict, gb: dict, metric: str) -> float | None:
    """两组样本及差异达到提案门槛时，返回百分点差值。这是筛选规则，没有做显著性检验。"""
    if _shortage(ga) or _shortage(gb):
        return None
    va, vb = ga.get(metric), gb.get(metric)
    if va is None or vb is None:
        return None
    gap = round(va - vb, 1)
    return gap if gap >= SLICE_GAP_PP else None


def _build_changes(slices: list[dict]) -> list[dict]:
    """从归因切片提炼修订条目：每条含 修改说明 + 依据数字。切片样本不足(<10)不提炼。"""

    def grp_of(slice_name):
        s = next((x for x in slices if x["name"] == slice_name), None)
        return s if s else None

    changes = []

    mkt = grp_of("大盘环境")
    if mkt and significant_gap(mkt["a"], mkt["b"], "hit_rate") is not None:
        changes.append(
            {
                "section": "决策标准-大盘维度",
                "old": "大盘弱势时个股买入决策应更保守",
                "new": "沪深300 当日收跌时，除非板块与个股主力资金双重逆势走强，否则不给 buy",
                "evidence": f"大盘收跌日买入命中率 {mkt['b']['hit_rate']}%（n={mkt['b']['n']}），"
                f"低于收涨日 {mkt['a']['hit_rate']}%（n={mkt['a']['n']}）",
            }
        )

    brd = grp_of("板块顺逆势")
    if brd and significant_gap(brd["b"], brd["a"], "hit_rate") is not None:
        changes.append(
            {
                "section": "决策标准-板块维度",
                "old": "弱势板块中的个股逆势上涨概率低",
                "new": "所属板块当日收跌时，个股 buy 需额外两项证据（如同业主力资金排名前1/3、缩量止跌形态）",
                "evidence": f"板块下跌日逆势买入命中率 {brd['a']['hit_rate']}%（n={brd['a']['n']}），"
                f"低于顺势 {brd['b']['hit_rate']}%（n={brd['b']['n']}）",
            }
        )

    conf = grp_of("置信度校准")
    if conf and significant_gap(conf["b"], conf["a"], "hit_rate") is not None:
        changes.append(
            {
                "section": "输出格式-置信度",
                "old": "confidence 按 0~1 给出",
                "new": "给出高置信度买入判断时，列明支持与反对证据并复核数据完整性。",
                "evidence": f"高置信度(≥0.7)命中率 {conf['a']['hit_rate']}%（n={conf['a']['n']}）并未优于"
                f"低置信度 {conf['b']['hit_rate']}%（n={conf['b']['n']}），需复核买入判断的置信度。",
            }
        )

    # —— DECISION-16 三切片修订模板（CB-6②：每条修订引用具体数字） ——
    avoid = grp_of("avoid 错杀率")
    if avoid:
        cut_labels = {
            "大盘涨跌日": (
                "决策标准-大盘维度(回避)",
                "沪深 300 收涨时，给出回避前复核个股相对强度与资金流向，并列明仍需回避的依据。",
                "大盘收涨日 avoid 错杀率",
            ),
            "板块顺逆势": (
                "决策标准-板块维度(回避)",
                "板块下跌时，核对个股相对板块的强弱及量能，避免仅凭板块表现回避个股。",
                "板块下跌日 avoid 错杀率",
            ),
            "置信度": (
                "输出格式-置信度(回避)",
                "confidence<0.7 且给 avoid 时应列出缺失证据，以及下一交易日需要核实的条件。",
                "低置信度 avoid 错杀率",
            ),
        }
        for cut in avoid.get("cuts", []):
            g = cut_labels.get(cut["cut"])
            if not g:
                continue
            diff = significant_gap(cut["a"], cut["b"], "miss_rate")
            if diff is not None:
                changes.append(
                    {
                        "section": g[0],
                        "old": "回避决策沿用现行标准，无分组差异",
                        "new": g[1],
                        "evidence": (
                            f"{g[2]} {cut['a']['miss_rate']}%（n={cut['a']['n']}）"
                            f"高于{cut['b_label']} {cut['b']['miss_rate']}%（n={cut['b']['n']}），"
                            f"相差 {diff:g} 个百分点。"
                        ),
                    }
                )

    hold = grp_of("hold 踏空率")
    if hold:
        cut_labels = {
            "大盘涨跌日": (
                "决策标准-大盘维度(观望)",
                "沪深 300 收涨且个股与板块同步走强时，说明继续观望的理由及确认条件。",
                "大盘收涨日 hold 踏空率",
            ),
            "板块顺逆势": (
                "决策标准-板块维度(观望)",
                "板块上涨时，对照个股成交量与板块强度，同时说明继续观望可能错过的机会和规避的风险。",
                "板块上涨日 hold 踏空率",
            ),
            "置信度": (
                "输出格式-置信度(观望)",
                "confidence≥0.7 且给 hold 时应说明等待何种证据，并列出确认和失效条件",
                "高置信度 hold 踏空率",
            ),
        }
        for cut in hold.get("cuts", []):
            g = cut_labels.get(cut["cut"])
            if not g:
                continue
            diff = significant_gap(cut["a"], cut["b"], "jump_rate")
            if diff is not None:
                # 双侧同报（CB-6②）：踏空侧触发修订，亏损侧数字写进依据防「hold 一刀切改 buy」过拟合
                changes.append(
                    {
                        "section": g[0],
                        "old": "观望为默认保守动作，不区分市况",
                        "new": g[1],
                        "evidence": (
                            f"{g[2]} {cut['a']['jump_rate']}%（n={cut['a']['n']}）"
                            f"高于{cut['b_label']} {cut['b']['jump_rate']}%（n={cut['b']['n']}），"
                            f"相差 {diff:g} 个百分点。同组 T+5 下跌至少 5% 的占比为 "
                            f"{cut['a']['loss_rate']}%。"
                        ),
                    }
                )

    # 回避后下跌可能验证了决策。混合三种方向的收益分桶只作展示，不能据此判定置信度失准。
    return changes


def generate_proposal(base_version: str = "v1") -> dict:
    """生成迭代提案草稿。门槛不达标时返回 {ok: False, reason}，不产出提案。"""
    pool = sample_set(version=base_version)
    th = threshold_status(base_version, samples=pool)
    if not th["ok"]:
        return {
            "ok": False,
            "reason": (
                f"样本门槛未达标：已跟踪 T+5 决策 {th['tracked']}/{MIN_TRACKED_DECISIONS}"
                f"（不限买/观/避），有效交易日 {th['days_span']}/{MIN_TRADE_DAYS} 交易日。"
                "继续积累，杜绝单例总结。"
            ),
        }

    slices = attribution_slices(version=base_version, samples=pool)
    changes = _build_changes(slices)
    if not changes:
        return {
            "ok": False,
            "reason": "总体门槛已达标。各分组须至少 10 条，覆盖 5 个交易日、3 只股票，且对照差距达到 15 个百分点。本轮没有符合条件的提案。",
        }

    th.update(model=pool["model"], prompt_hash=pool["hashes"][base_version])
    proposed = _next_version()
    base_text = analyzer.load_strategy(base_version)
    revision = "## 迭代修订（基于复盘统计，人工审核后生效）\n\n" + "\n".join(
        f"- **{c['section']}**：{c['old']} → {c['new']}\n  依据：{c['evidence']}"
        for c in changes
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
    return {
        "ok": True,
        "id": proposal_id,
        "proposed_version": proposed,
        "n_changes": len(changes),
        "changes": changes,
    }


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
        row = db.execute(
            "SELECT * FROM iteration_proposals WHERE id = ?", (proposal_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"提案不存在: {proposal_id}")
        p = dict(row)
        if p["status"] != "pending":
            return {"ok": False, "msg": f"提案已处理过（{p['status']}），无需重复操作"}
        if approve:
            model, hashes = stats.model_identity()
            trigger = loads(p["trigger_stats"]) or {}
            if not (
                model
                and trigger.get("model") == model
                and trigger.get("prompt_hash")
                and trigger["prompt_hash"] == hashes.get(p["base_version"])
            ):
                return {
                    "ok": False,
                    "msg": "提案缺少核验信息，或当前模型和模板已变化。请重新生成提案。",
                }
            if not re.fullmatch(r"v\d+", p["proposed_version"]):
                return {"ok": False, "msg": "提案版本无效，未写入策略文件。"}
            path = analyzer.STRATEGY_DIR / f"{p['proposed_version']}.md"
            try:
                with path.open("x", encoding="utf-8") as f:
                    f.write(p["content"])
            except FileExistsError:
                return {"ok": False, "msg": f"策略文件已存在，拒绝覆盖: {path.name}"}
        db.execute(
            "UPDATE iteration_proposals SET status = ?, decided_at = ? WHERE id = ?",
            ("approved" if approve else "rejected", now(), proposal_id),
        )
    return {
        "ok": True,
        "msg": f"提案 #{proposal_id} 已{'通过并写入策略文件（默认版本未变，需人工切换）' if approve else '否决'}",
    }
