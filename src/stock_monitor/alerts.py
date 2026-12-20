"""策略命中率变化提醒。按策略主周期对比两周已跟踪的样本，限频后仅在站内显示。"""

import json
import logging
from datetime import datetime, timedelta

from . import styles
from .db import get_db, get_setting, loads, now, set_setting, today

log = logging.getLogger(__name__)

KIND_LABEL = {
    "anomaly": "异常信号",
}

# —— 异常信号阈值（DECISION-15，宁紧勿松） ——
HIT_DROP_PP = 10.0  # 信号①：命中率周环比下滑阈值（百分点）
MIN_WEEKLY_SAMPLES = 3  # 信号①：每周已到期的买入样本下限，不足静默
ALERT_COOLDOWN_DAYS = 7  # 同类异常信号重发冷却（天数）
_COOLDOWN_KEY = "anomaly_alert_at"


def record_alert(
    kind: str,
    title: str,
    text: str = "",
    symbol: str | None = None,
    dedup_key: str | None = None,
) -> bool:
    """写入一条页面提醒；dedup_key 冲突（同事件已发过）静默跳过并返回 False。

    落库失败只告警不抛（提醒属旁路能力，不影响盯价/日循环主流程）。
    """
    try:
        with get_db() as db:
            cur = db.execute(
                """INSERT OR IGNORE INTO alerts (kind, symbol, dedup_key, title, text, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (kind, symbol, dedup_key, title, text, now()),
            )
        return cur.rowcount > 0
    except Exception as e:
        log.warning("提醒写入失败（不影响主流程）: %s", e)
        return False


def today_alerts() -> list[dict]:
    """今日提醒（看板提醒区首渲染 + /intraday/events 30 秒轮询）。表缺失/异常返回空。"""
    try:
        with get_db() as db:
            rows = db.execute(
                "SELECT * FROM alerts WHERE created_at >= ? ORDER BY id DESC LIMIT 20",
                (today(),),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        log.warning("今日提醒读取失败: %s", e)
        return []


def _days_between(start: str, end: str) -> int:
    d1 = datetime.strptime(start, "%Y-%m-%d")
    d2 = datetime.strptime(end, "%Y-%m-%d")
    return (d2 - d1).days


def _cooldown_ok(kind: str, today_str: str) -> bool:
    """同类异常信号冷却判定：距上次提醒 ≥ ALERT_COOLDOWN_DAYS 天才允许再发。"""
    try:
        marked = loads(get_setting(_COOLDOWN_KEY)) or {}
    except Exception:
        marked = {}
    last = marked.get(kind)
    if not last:
        return True
    try:
        return _days_between(last, today_str) >= ALERT_COOLDOWN_DAYS
    except ValueError:
        return True


def _mark_alerted(kind: str, today_str: str) -> None:
    try:
        marked = loads(get_setting(_COOLDOWN_KEY)) or {}
    except Exception:
        marked = {}
    marked[kind] = today_str
    set_setting(_COOLDOWN_KEY, json.dumps(marked, ensure_ascii=False))


def check_hit_rate_drop(today_str: str | None = None) -> list[str]:
    """以最新已观测决策日为终点，比较两段七天的实时样本，避免周末和 T+5 延迟使提醒失效。"""
    from .review.stats import grouped, sample_set

    asof = today_str or today()
    samples = sample_set(asof=asof)
    buys = [
        r for r in samples["rows"] if r["decision"] == "buy" and r[f"t{r['period']}_pct"] is not None
    ]
    out = []
    for version, records in grouped(buys, "strategy_version"):
        for period, cohort in grouped(records, "period"):
            key = f"t{period}_pct"
            for verified, group in grouped(cohort, "verified"):
                day = max(r["day"] for r in group)
                if _days_between(day, asof) > max(21, 2 * period):
                    continue
                end = datetime.fromisoformat(day) + timedelta(days=1)
                lo, mid = ((end - timedelta(days=n)).date().isoformat() for n in (14, 7))
                prev = [r[key] > 0 for r in group if lo <= r["day"] < mid]
                current = [r[key] > 0 for r in group if mid <= r["day"]]
                if min(len(prev), len(current)) < MIN_WEEKLY_SAMPLES:
                    continue
                before, after = (
                    100 * sum(prev) / len(prev),
                    100 * sum(current) / len(current),
                )
                drop = round(before - after, 6)
                if drop >= HIT_DROP_PP:
                    label = "实时核验" if verified else "实时探索，未核验当前模型"
                    out.append(
                        f"截至 {day} 的{label}，{styles.label(version)} T+{period} 买入命中率较前七天下滑 {drop:.0f} 个百分点"
                        f"（{before:.0f}% → {after:.0f}%，样本 {len(prev)} / {len(current)} 条）"
                    )
    return out


def run_anomaly_checks() -> list[str]:
    """复盘评估完成后跑全部异常信号（DECISION-15）：触发即入提醒区，冷却期内不重发。

    返回本轮实际发出的信号描述（供日循环 results / 手动评估文案）。
    """
    tday = today()
    fired = [("hit_drop", t) for t in check_hit_rate_drop(tday)]
    out: list[str] = []
    for kind, text in fired:
        if not _cooldown_ok(kind, tday):
            continue
        record_alert(
            kind="anomaly",
            dedup_key=f"anomaly:{kind}:{tday}",
            title=KIND_LABEL["anomaly"],
            text=text,
        )
        _mark_alerted(kind, tday)
        out.append(text)
    return out
