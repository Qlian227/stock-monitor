"""按来源、决策日和策略版本复盘。只有已观测的 T+5 数值进入对应分母。"""

import json
import math
from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta

from .. import analyzer, cache, styles
from ..datasource import history
from ..db import get_db, today

# 复盘、错误清单和策略归因共享阈值。
MISS_T5 = 3.0
MISS_EXCESS = 1.5
JUMP_T5 = 5.0
HOLD_LOSS_T5 = -5.0

ERROR_KIND_LABEL = {
    "miss_avoid": "错杀回避",
    "jump_hold": "踏空观望",
    "loss_buy": "亏损买入",
}


def decision_limit(asof: str | None = None) -> str:
    """各类复盘、归因和版本门槛共用的排他日期上界。"""
    current = date.fromisoformat(today())
    end = min(date.fromisoformat(asof), current) if asof else current
    return (end + timedelta(days=1)).isoformat()


def avoid_missed(t5, excess):
    """绝对涨幅达标时已知错失。未达标又缺指数时仍无法判定。"""
    if t5 is None:
        return None
    if t5 >= MISS_T5:
        return True
    return excess >= MISS_EXCESS if excess is not None else None


def model_identity():
    """读取当前本地模型名和实际模板哈希，不请求模型。"""
    from .. import ai_quality

    strict = ai_quality.mode() == "strict_tool"
    versions = {}
    for version in analyzer.list_strategies():
        try:
            versions[version] = analyzer.prompt_hash(version, strict_submission=True) if strict else analyzer.prompt_hash(version)
        except (OSError, ValueError, analyzer.LLMError):
            continue
    return (analyzer.llm_config().get("model") or "").strip(), versions


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def index_prices():
    frame = cache.peek_stale("csi300_hist")
    if frame is None or frame.empty:
        return {}
    return {
        str(d)[:10]: float(v)
        for d, v in zip(frame.date, frame.close)
        if finite(v) and v > 0
    }


def _audit(raw):
    try:
        value = json.loads(raw) if isinstance(raw, str) else {}
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def sample_set(source="live", *, include_mock=False, version=None, asof=None):
    """保留同源、同版本、同股、同交易日的首条决策，再观察结果。不改原始记录。

    未核实身份或日历的记录只供探索。分开查询回填，不用后续重跑填补首条缺口。
    """
    source = source or "live"
    cutoff = min(asof or today(), today(), history.cutoff())
    cutoff_date = date.fromisoformat(cutoff)
    index = index_prices()
    days = sorted(d for d in set(history.closed_days()).union(index) if d <= cutoff)
    model, hashes = model_identity()
    with get_db() as db:
        raw = db.execute(
            """
            SELECT a.id,a.symbol,a.name,a.strategy_version,a.decision,a.price_at_decision,
                   a.confidence,a.suggested_position,a.source,a.created_at,a.holding_period,w.windows,
                   CASE WHEN json_valid(a.snapshot) THEN json_extract(a.snapshot,'$.strategy_context.requested') END requested,
                   o.t1_pct,o.t5_pct,o.t20_pct,o.idx_t5_pct,o.excess_t5_pct,o.base_close,
                   CASE WHEN json_valid(a.snapshot) THEN json_extract(a.snapshot,'$.audit') END AS audit,
                   CASE WHEN json_valid(a.snapshot) THEN json_extract(a.snapshot,'$.stock.board_today') END AS board
              FROM analyses a LEFT JOIN decision_outcomes o
                ON o.analysis_id=a.id AND o.symbol=a.symbol AND o.decision=a.decision
              LEFT JOIN strategy_outcomes w ON w.analysis_id=a.id AND o.analysis_id IS NOT NULL
             WHERE a.source=? AND a.created_at<? AND (? OR a.strategy_version!='mock')
               AND (? IS NULL OR a.strategy_version=?) AND a.decision IN ('buy','hold','avoid')
             ORDER BY a.created_at,a.id
        """,
            (source, decision_limit(asof), include_mock, version, version),
        ).fetchall()
    unique = {}
    skipped = 0
    for item in raw:
        r = dict(item)
        day = r["created_at"][:10]
        try:
            date.fromisoformat(day)
        except ValueError:
            skipped += 1
            continue
        audit = _audit(r.pop("audit"))
        i = bisect_right(days, day) - 1
        # 新决策可能尚未收盘，不把今天算到昨天。休市日只有前后收盘已确认才合并。
        if source == "live" and 0 <= i < len(days) - 1 and days[i] != day:
            day = days[i]
        confirmed = i >= 0 and days[i] == day
        v = r["strategy_version"]
        key = v, r["symbol"], day
        if key in unique:
            continue
        unique[key] = r
        r["day"] = day
        r["outlook"] = (
            audit.get("outlook") if isinstance(audit.get("outlook"), dict) else {}
        )
        for k in ("confidence", "suggested_position"):
            if not finite(r[k]) or not 0 <= r[k] <= 1:
                r[k] = None
        r["verified"] = bool(
            confirmed
            and source == "live"
            and v != "mock"
            and model
            and hashes.get(v)
            and audit.get("quality") == "verified"
            and audit.get("asof") == day
            and audit.get("model") == model
            and audit.get("prompt_hash") == hashes[v]
            and r["confidence"] is not None
            and finite(r["price_at_decision"])
            and r["price_at_decision"] > 0
        )
        saved = _audit(r.pop("windows"))
        r["period"] = styles.period(v, r["holding_period"])
        for n in styles.HORIZONS:
            k = f"t{n}_pct"
            # 旧记录有时早于日历起点，或其结果晚于本地已缓存日历的末日。
            # 只保留已存结果供探索，不据此推算终点、补指数或放行提案。
            complete = confirmed and i + n < len(days)
            extra = saved.get(str(n), {})
            matches = complete and extra.get("start") == day and extra.get("end") == days[i + n]
            if matches:
                r.setdefault(k, extra.get("pct"))
                if r.get(f"idx_t{n}_pct") is None:
                    r[f"idx_t{n}_pct"] = extra.get("index")
            r.setdefault(k, None)
            outside = not days or day < days[0] or days[-1] < cutoff
            mature = complete or (
                outside
                and not audit
                and (cutoff_date - date.fromisoformat(day)).days >= n
            )
            if (
                not mature
                or not finite(r[k])
                or r[k] <= -100
                or not finite(r["base_close"])
                or r["base_close"] <= 0
            ):
                r[k] = None
            for field in ("peak", "drawdown"):
                r[f"{field}_{n}"] = extra[field] if (
                    matches and finite(r[k]) and extra.get("pct") == r[k] and finite(extra.get(field))
                ) else None
            idx = r.get(f"idx_t{n}_pct")
            if not finite(idx) or idx <= -100:
                idx = None
                if complete and day in index and days[i + n] in index:
                    idx = round(100 * (index[days[i + n]] / index[day] - 1), 2)
            excess = None
            if r[k] is not None:
                if idx is not None:
                    excess = round(r[k] - idx, 2)
                elif not r["verified"] and n == 5 and finite(r["excess_t5_pct"]):
                    excess = r["excess_t5_pct"]
            r[f"idx_t{n}_pct"] = idx
            r[f"excess_t{n}_pct"] = excess
    return {
        "rows": list(unique.values()),
        "duplicates": len(raw) - len(unique) - skipped,
        "invalid": skipped,
        "source": source,
        "model": model,
        "hashes": hashes,
    }


def grouped(rows, key):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r[key]].append(r)
    return sorted(buckets.items())


def average(values):
    data = [v for v in values if v is not None]
    return round(sum(data) / len(data), 2) if data else None


def rate(values):
    data = [v for v in values if v is not None]
    return round(100 * sum(data) / len(data), 1) if data else None


def _metrics(rows):
    buys = [r for r in rows if r["decision"] == "buy" and r["t5_pct"] is not None]
    return {
        "n_analyses": len(rows),
        "n_buy": sum(r["decision"] == "buy" for r in rows),
        "n_hold": sum(r["decision"] == "hold" for r in rows),
        "n_avoid": sum(r["decision"] == "avoid" for r in rows),
        "n_tracked": sum(r["t5_pct"] is not None for r in rows),
        "n_backfill": sum(r["source"] == "backfill" for r in rows),
        "buy_with_t5": len(buys),
        "buy_with_excess": sum(r["excess_t5_pct"] is not None for r in buys),
        "buy_hit_t5": sum(r["t5_pct"] > 0 for r in buys),
        "hit_rate_t5": rate(r["t5_pct"] > 0 for r in buys),
        "avg_buy_t5": average(r["t5_pct"] for r in buys),
        "avg_excess_t5": average(r["excess_t5_pct"] for r in buys),
    }


def _rows(samples, source, include_mock):
    return (
        samples
        if samples is not None
        else sample_set(source, include_mock=include_mock)
    )["rows"]


def strategy_stats(include_mock=False, *, source="", samples=None):
    rows = _rows(samples, source, include_mock)
    return [
        dict(strategy_version=v, **_metrics(rs))
        for v, rs in grouped(rows, "strategy_version")
    ]


def last_observed_day(asof=None, *, include_mock=False, source="", samples=None):
    limit = decision_limit(asof)
    if samples is None:
        samples = sample_set(source, include_mock=include_mock, asof=asof)
    return max(
        (
            r["day"]
            for r in _rows(samples, source, include_mock)
            if r["strategy_version"] != "mock"
            and r["day"] < limit
            and r["t5_pct"] is not None
        ),
        default=None,
    )


def _week(ref):
    day = date.fromisoformat(ref or today())
    return day - timedelta(days=day.weekday()), day + timedelta(days=1)


def weekly_compare(today_str=None, include_mock=False, *, source="", samples=None):
    start, end = _week(today_str)
    rows = _rows(samples, source, include_mock)
    out = {}
    for key, delta in (("this", timedelta()), ("prev", timedelta(weeks=1))):
        lo, hi = start - delta, end - delta
        m = _metrics(
            [
                r
                for r in rows
                if r["strategy_version"] != "mock"
                and lo.isoformat() <= r["day"] < hi.isoformat()
            ]
        )
        out[key] = {
            "label": f"{lo} ~ {hi - timedelta(days=1)}",
            "n": m["n_analyses"],
            "n_buy": m["n_buy"],
            "n_hold": m["n_hold"],
            "n_avoid": m["n_avoid"],
            "buy_with_t5": m["buy_with_t5"],
            "hit_rate": m["hit_rate_t5"],
            "avg_excess": m["avg_excess_t5"],
        }
    return out


def weekly_errors(
    today_str=None, include_mock=False, limit=20, *, source="", samples=None
):
    lo, hi = _week(today_str)
    out = []
    for r in reversed(_rows(samples, source, include_mock)):
        t5, excess = r["t5_pct"], r["excess_t5_pct"]
        if (
            r["strategy_version"] == "mock"
            or t5 is None
            or not lo.isoformat() <= r["day"] < hi.isoformat()
        ):
            continue
        if r["decision"] == "avoid" and avoid_missed(t5, excess):
            kind, severity = "miss_avoid", t5 if t5 >= MISS_T5 else excess
        elif r["decision"] == "hold" and t5 >= JUMP_T5:
            kind, severity = "jump_hold", t5
        elif r["decision"] == "buy" and t5 < 0:
            kind, severity = "loss_buy", -t5
        else:
            continue
        out.append(
            dict(
                r,
                kind=kind,
                kind_label=ERROR_KIND_LABEL[kind],
                severity=round(severity, 2),
            )
        )
    out.sort(key=lambda x: x["severity"], reverse=True)
    return out[:limit]


def confidence_groups(rows):
    for label, lo, hi in (("<0.5", 0, 0.5), ("0.5~0.7", 0.5, 0.7), ("≥0.7", 0.7, 2)):
        yield (
            label,
            [
                r
                for r in rows
                if r["confidence"] is not None and lo <= r["confidence"] < hi
            ],
        )


def version_compare(include_mock=False, *, source="", samples=None):
    out = []
    for v, rs in grouped(_rows(samples, source, include_mock), "strategy_version"):
        seen = [r for r in rs if r["t5_pct"] is not None]
        buy = [r for r in seen if r["decision"] == "buy"]
        hold = [r for r in seen if r["decision"] == "hold"]
        missed = [
            avoid_missed(r["t5_pct"], r["excess_t5_pct"])
            for r in seen
            if r["decision"] == "avoid"
        ]
        buckets = [
            {"label": l, "n": len(g), "avg_t5": average(r["t5_pct"] for r in g)}
            for l, g in confidence_groups(buy)
        ]
        full = [b["avg_t5"] for b in buckets if b["n"]]
        out.append(
            {
                "version": v,
                "tracked": len(seen),
                "miss_n": sum(m is not None for m in missed),
                "miss_rate": rate(missed),
                "jump_n": len(hold),
                "jump_rate": rate(r["t5_pct"] >= JUMP_T5 for r in hold),
                "hold_loss_rate": rate(r["t5_pct"] <= HOLD_LOSS_T5 for r in hold),
                "buy_n": len(buy),
                "buy_hit_rate": rate(r["t5_pct"] > 0 for r in buy),
                "avg_excess": average(r["excess_t5_pct"] for r in buy),
                "conf_buckets": buckets,
                "conf_monotonic": full == sorted(full) if len(full) == 3 else None,
            }
        )
    return out


def period_stats(samples):
    """按实际策略、核验来源、主周期拆分。按同股同日首条去重后再看方向与收益。"""
    groups = defaultdict(list)
    for r in samples["rows"]:
        if r["strategy_version"] == "mock":
            continue
        pool = "实时核验" if r["verified"] else ("历史回填" if r["source"] == "backfill" else "探索")
        groups[pool, r["strategy_version"], r["period"]].append(r)
    result = []
    for (pool, version, primary), group in sorted(groups.items()):
        for n in (primary, *(i for i in styles.spec(version).windows if i != primary)):
            key = f"t{n}_pct"
            seen = [r for r in group if r[key] is not None]
            buys = [r for r in seen if r["decision"] == "buy"]
            excess = [r[f"excess_t{n}_pct"] for r in buys if r[f"excess_t{n}_pct"] is not None]
            drawdowns = [r[f"drawdown_{n}"] for r in buys if r[f"drawdown_{n}"] is not None]
            result.append(dict(
                version=version, pool=pool, n=n, primary=primary, main=n == primary, count=len(group),
                auto=sum(r["requested"] == "auto" for r in group), seen=len(seen), buys=len(buys),
                up=sum(r[key] > 0 for r in buys), mean=average(r[key] for r in buys),
                excess=average(excess), paired=len(excess), worst=min(drawdowns, default=None),
                peak=average(r[f"peak_{n}"] for r in buys), risk_n=len(drawdowns),
            ))
    return result
