"""只对封存过的配对样本打分。未发布、方向不明和未到期各自保留。"""

import math
from collections import Counter, defaultdict
from statistics import mean

AI = ("ordinary", "enhanced", "independent", "challenger")
RULES = ("up", "down", "momentum", "contrarian", "matured", "analog", "cross_section")
CALLS = {"up", "down"}
VERSIONS = (*AI, *RULES)


def truth(gain):
    if gain is None:
        return None
    if type(gain) not in (int, float) or not math.isfinite(gain) or gain <= -100:
        raise ValueError("后验收益无效")
    return "up" if gain > 0 else "down" if gain < 0 else "flat"


def points(row, key):
    side = row["views"][key]
    if side not in CALLS:
        return 0
    return 1 if truth(row["gain"]) == side else -1


def validate(rows):
    seen = set()
    if not rows:
        raise ValueError("缺样本")
    for row in rows:
        pair = row["s"], row["d"], row["style"], row["n"]
        if pair in seen or not row.get("input"):
            raise ValueError("重复样本或缺少输入校验")
        seen.add(pair)
        if (truth(row["gain"]) is not None) != (row["status"] == "confirmed"):
            raise ValueError("后验标签未独立核对")
        for key in VERSIONS:
            if row["views"][key] not in (*CALLS, "unclear", "blocked"):
                raise ValueError("方向异常")
        for key, p in row["probabilities"].items():
            if p is not None and (
                row["views"][key] == "blocked" or type(p) not in (float, int) or not 0 <= p <= 1
            ):
                raise ValueError("概率异常")


def pct(num, den):
    return round(num / den * 100, 3) if den else None


def performance(rows, key):
    valid = [r for r in rows if r["gain"] is not None]
    count = Counter(points(r, key) for r in valid)
    views = Counter(r["views"][key] for r in valid)
    hit, miss = count[1], count[-1]
    n = len(valid)
    return dict(
        attempts=len(rows),
        n=n,
        missing=len(rows) - n,
        correct=hit,
        wrong=miss,
        blocked=views["blocked"],
        unclear=views["unclear"],
        up=views["up"],
        down=views["down"],
        coverage=pct(hit + miss, n),
        accuracy=pct(hit, hit + miss),
        net=hit - miss,
        net_per_100=pct(hit - miss, n),
        correct_per_100=pct(hit, n),
        down_on_same_calls=sum(r["gain"] < 0 for r in valid if r["views"][key] in CALLS),
        up_on_same_calls=sum(r["gain"] > 0 for r in valid if r["views"][key] in CALLS),
    )


def probability(rows, key):
    valid = [r for r in rows if r["gain"] is not None]
    pairs = [(r["probabilities"].get(key), int(r["gain"] > 0)) for r in valid]
    raw = [(p, y) for p, y in pairs if p is not None]
    up = [p for p, y in raw if y]
    down = [p for p, y in raw if not y]

    def mse(pairs):
        return round(mean(((0.5 if p is None else p) - y) ** 2 for p, y in pairs), 6) if pairs else None

    auc = mean(float(a > b) + 0.5 * (a == b) for a in up for b in down) if up and down else None
    return dict(
        available=len(raw),
        missing=len(valid) - len(raw),
        brier=mse(raw),
        brier_all=mse(pairs),
        auc=round(auc, 6) if auc is not None else None,
    )


def independent_windows(rows, base, new):
    # 按日期合并同日决策，只取前一个持有窗口结束后才开始的日期。单侧符号检验作保守筛查。
    daily = defaultdict(list)
    for row in rows:
        daily[row["d"]].append(row)
    last = ""
    changes = {}
    for d, group in sorted(daily.items()):
        if d < last:
            continue
        changes[d] = sum(points(r, new) - points(r, base) for r in group)
        last = max(r["end"] for r in group)
    pos = sum(x > 0 for x in changes.values())
    neg = sum(x < 0 for x in changes.values())
    n = pos + neg
    p = sum(math.comb(n, k) for k in range(pos, n + 1)) / 2**n if n else None
    return dict(deltas=changes, wins=pos, losses=neg, tied=len(changes) - n, sign_p=p)


def compare(rows, base, new):
    valid = [r for r in rows if r["gain"] is not None]
    changes = Counter((points(r, base), points(r, new)) for r in valid)
    days = defaultdict(int)
    for r in valid:
        days[r["d"]] += points(r, new) - points(r, base)
    return dict(
        n=len(valid),
        both=sum(n for (i, j), n in changes.items() if i and j),
        fixed=changes[-1, 1],
        spoiled=changes[1, -1],
        gained_hits=changes[0, 1],
        gained_errors=changes[0, -1],
        lost_hits=changes[1, 0],
        lost_errors=changes[-1, 0],
        net_delta=sum(days.values()),
        by_date=dict(days),
        non_overlap=independent_windows(valid, base, new),
    )


def _gate(rows, old, new):
    a, b = performance(rows, old), performance(rows, new)
    checks = compare(rows, old, new)
    failures = []
    if a["missing"] or b["missing"]:
        failures.append("后验不完整")
    if a["accuracy"] is None or b["accuracy"] is None or b["accuracy"] <= a["accuracy"]:
        failures.append("明确方向准确率未证实提高")
    if b["blocked"] > a["blocked"] or b["correct"] + b["wrong"] < a["correct"] + a["wrong"]:
        failures.append("通过数或覆盖数下降")
    if b["net"] <= a["net"]:
        failures.append("全样本净命中未提高")
    if b["correct"] <= max(b["up_on_same_calls"], b["down_on_same_calls"]):
        failures.append("在完全相同的明确判断样本中未战胜单向基准")
    if checks["fixed"] <= checks["spoiled"]:
        failures.append("共同明确样本未净纠错")
    p = checks["non_overlap"]["sign_p"]
    if p is None or p >= 0.025:
        failures.append("非重叠时段的配对改善证据不足")
    for rule in RULES + (("enhanced",) if new == "challenger" else ()):
        benchmark = performance(rows, rule)
        if (
            benchmark["net"] >= b["net"]
            or b["accuracy"] is None
            or (benchmark["accuracy"] is not None and benchmark["accuracy"] >= b["accuracy"])
        ):
            failures.append("未同时超过 " + rule + " 的命中率和净命中")
    return failures


def evaluate(rows):
    validate(rows)

    def summary(cohort):
        return {k: performance(cohort, k) for k in VERSIONS}

    def split(field):
        return {str(k): summary([r for r in rows if r[field] == k]) for k in sorted({r[field] for r in rows})}

    checks = {
        "ordinary": _gate(rows, "ordinary", "enhanced"),
        "depth": _gate(rows, "independent", "challenger"),
    }
    if len({r["version"]["challenger"] for r in rows}) > 1:
        checks["depth"].append("混合开发版本只作诊断")
    pairs = [("ordinary", "enhanced"), ("independent", "challenger"), ("enhanced", "challenger")]
    return dict(
        overall=summary(rows),
        labels=dict(Counter(truth(r["gain"]) for r in rows)),
        groups={k: split(k) for k in ("style", "n", "d", "regime")},
        paired={a + "_" + b: compare(rows, a, b) for a, b in pairs},
        probability={k: probability(rows, k) for k in ("challenger", "matured", "analog", "cross_section")},
        checks=checks,
        eligible=not any(checks.values()),
    )
