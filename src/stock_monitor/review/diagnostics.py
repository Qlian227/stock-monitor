"""实时验证与探索样本各自统计，判断涨跌与交易动作分开计分。"""

from itertools import combinations
from statistics import median

from . import stats
from .. import styles


def _performance(rows, n):
    key = f"t{n}_pct"
    seen = [r for r in rows if r[key] is not None]
    values = [r[key] for r in seen]
    paired = [r[f"excess_t{n}_pct"] for r in seen if r[f"excess_t{n}_pct"] is not None]
    return {
        "horizon": n,
        "n": len(seen),
        "total": len(rows),
        "days": len({r["day"] for r in seen}),
        "mean": stats.average(values),
        "median": round(median(values), 2) if values else None,
        "worst": min(values, default=None),
        "loss5": stats.rate(x <= -5 for x in values),
        "index_n": len(paired),
        "avg_excess": stats.average(paired),
        "outperform": stats.rate(x > 0 for x in paired),
    }


def _same_day(rows):
    """每日分别计算买入、回避组的平均涨幅。仅双方均有观察值时参与，按日等权。"""
    spreads = []
    for _, group in stats.grouped(rows, "day"):
        means = {k: stats.average(r["t5_pct"] for r in g) for k, g in stats.grouped(group, "decision")}
        if means.get("buy") is not None and means.get("avoid") is not None:
            spreads.append(means["buy"] - means["avoid"])
    return {
        "days": len(spreads),
        "spread": stats.average(spreads),
        "positive": stats.rate(x > 0 for x in spreads),
    }


def _outlook(rows, n):
    directions = {"up": [], "down": [], "unclear": []}
    for r in rows:
        action = r["outlook"].get(str(n))
        if isinstance(action, str) and action in directions:
            directions[action].append(r[f"t{n}_pct"])
    up = [x for x in directions["up"] if x is not None]
    down = [x for x in directions["down"] if x is not None]
    count = sum(map(len, directions.values()))
    return {
        "horizon": n,
        "missing": len(rows) - count,
        "unclear": len(directions["unclear"]),
        "pending": count - len(directions["unclear"]) - len(up) - len(down),
        "n_up": len(up),
        "n_down": len(down),
        "up_hit": stats.rate(x > 0 for x in up),
        "down_hit": stats.rate(x < 0 for x in down),
    }


def _paired_versions(verified):
    """只比较同股同日、同一到期结果，排除一方未表态和收益不一致的记录。"""
    groups = {
        version: {(r["day"], r["symbol"]): r for r in rows if r["t5_pct"] is not None}
        for version, rows in stats.grouped(verified, "strategy_version")
    }
    for a, b in combinations(groups, 2):
        common = groups[a].keys() & groups[b].keys()
        if not common:
            continue
        seen = both = hits_a = hits_b = 0
        for key in common:
            left, right = groups[a][key], groups[b][key]
            if left["t5_pct"] != right["t5_pct"]:
                continue
            seen += 1
            x, y = left["outlook"].get("5"), right["outlook"].get("5")
            if x not in ("up", "down") or y not in ("up", "down"):
                continue
            both += 1
            change = left["t5_pct"]
            direction = "up" if change > 0 else "down" if change < 0 else None
            hits_a += x == direction
            hits_b += y == direction
        if seen:
            yield {
                "a": a,
                "b": b,
                "compared": seen,
                "both_explicit": both,
                "a_hits": hits_a,
                "b_hits": hits_b,
            }


def summary(source="live", *, samples=None):
    data = samples if samples is not None else stats.sample_set(source)
    rows = [r for r in data["rows"] if r["strategy_version"] != "mock"]
    verified = [r for r in rows if r["verified"]]
    exploratory = [r for r in rows if not r["verified"]]
    out = {
        "source": data["source"],
        "model": data["model"],
        "duplicates": data["duplicates"],
        "invalid": data["invalid"],
        "verified": len(verified),
        "exploratory": len(exploratory),
        "total": len(rows),
        "horizons": [],
        "confidence": [],
        "same_day": [],
        "pairs": list(_paired_versions(verified)),
        "outlook": [],
    }
    for label, group in (
        ("实时核验", verified),
        ("历史回填" if data["source"] == "backfill" else "探索", exploratory),
    ):
        for version, records in stats.grouped(group, "strategy_version"):
            meta = {"version": version, "pool": label}
            out["same_day"].append(dict(**meta, **_same_day(records)))
            for n in (1, 5, 20):
                if label == "实时核验":
                    out["outlook"].append(dict(**meta, **_outlook(records, n)))
            for action, action_rows in stats.grouped(records, "decision"):
                for n in styles.spec(version).windows:
                    out["horizons"].append(dict(**meta, decision=action, **_performance(action_rows, n)))
                seen = [r for r in action_rows if r["t5_pct"] is not None]
                for title, g in stats.confidence_groups(seen):
                    if not g:
                        continue
                    values = [r["t5_pct"] for r in g]
                    out["confidence"].append(
                        dict(
                            **meta,
                            decision=action,
                            bucket=title,
                            n=len(g),
                            up=stats.rate(x > 0 for x in values),
                            down=stats.rate(x < 0 for x in values),
                            jump=stats.rate(x >= 5 for x in values),
                            loss=stats.rate(x <= -5 for x in values),
                            avg_t5=stats.average(values),
                        )
                    )
    return out
