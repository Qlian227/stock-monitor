"""沪深 A 股快照筛选。先核对每只股票的条件，再分风格排名和分页。"""
import logging
import math
from collections import Counter
from itertools import islice, zip_longest

from .datasource import listings

log = logging.getLogger(__name__)

# 三种风格共用同一时点的价格、资金、风险标记。缺失的必要字段不能按零处理。
STYLE_SPECS = {
    "momentum": {
        "requires": ("turnover",),
        "label": "题材动量", "rank": "volume_ratio", "desc": True,
        "rule": "当日涨幅 3% 至 9.5% · 量比 ≥ 2 · 换手率 3% 至 30%",
        "order": "量比从高到低",
        "match": lambda c: 3 <= c["pct_change"] <= 9.5 and c["volume_ratio"] >= 2
                          and 3 <= (c["turnover"] or 0) <= 30,
    },
    "trend": {
        "requires": ("pct_60d", "pe"),
        "label": "白马趋势", "rank": "pct_60d", "desc": True,
        "rule": "60 日涨幅 ≥ 10% · 当日涨幅 0% 至 6% · 量比 0.8 至 3 · 市盈率大于 0 且 ≤ 80",
        "order": "60 日涨幅从高到低",
        "match": lambda c: (c["pct_60d"] or 0) >= 10 and 0 <= c["pct_change"] <= 6
                          and 0.8 <= c["volume_ratio"] <= 3 and 0 < (c["pe"] or 0) <= 80,
    },
    "reversal": {
        "requires": ("pct_5d",),
        "label": "超跌反弹", "rank": "pct_5d", "desc": False,
        "rule": "5 日涨跌幅 ≤ −12% · 当日涨跌幅 ≥ 0% · 量比 ≥ 1.2",
        "order": "5 日跌幅从深到浅",
        "match": lambda c: (c["pct_5d"] or 0) <= -12 and c["pct_change"] >= 0
                          and c["volume_ratio"] >= 1.2,
    },
}


def _number(v):
    return v if type(v) in (int, float) and math.isfinite(v) else None


def normalize(row):
    """统一行情字段、过滤无有效报价的证券，供扫描和观察名单共用。"""
    symbol, name = row.get("f12"), row.get("f14")
    price, change = _number(row.get("f2")), _number(row.get("f3"))
    if (not isinstance(symbol, str) or len(symbol) != 6 or not symbol.isascii() or not symbol.isdigit()
            or not isinstance(name, str) or not name or price is None or price <= 0 or change is None):
        return None
    return {
        "symbol": symbol, "name": name, "price": price, "pct_change": change,
        "industry": str(row.get("f100") or ""), "main_net": _number(row.get("f62")),
        "pct_5d": _number(row.get("f109")), "pct_60d": _number(row.get("f24")),
        "pe": _number(row.get("f115")), "turnover": _number(row.get("f8")),
        "volume_ratio": _number(row.get("f10")), "restricted": "ST" in name.upper() or "退" in name,
    }


def base_ok(candidate):
    return not candidate["restricted"] and candidate["price"] >= 3


def _rank(rows, field, descending, limit=None):
    ordered = sorted((r for r in rows if _number(r.get(field)) is not None),
                     key=lambda r: r[field], reverse=bool(descending))
    return ordered if limit is None else ordered[:limit]


def _round_robin(groups):
    """按组轮转，同一证券只计一次。"""
    seen = set()
    for batch in zip_longest(*groups):
        for item in batch:
            if item is not None and item["symbol"] not in seen:
                seen.add(item["symbol"])
                yield item


def _classify(rows):
    groups = {key: [] for key in STYLE_SPECS}
    risks = {"warning": [], "surge": [], "outflow": [], "fall": []}
    labels = dict(main_net="主力净流入", volume_ratio="量比", turnover="换手率",
                  pct_60d="60 日涨跌", pe="市盈率", pct_5d="5 日涨跌")
    reasons = {key: Counter() for key in groups}
    evaluable = Counter()
    watch = []
    total = 0
    for row in rows:
        c = normalize(row)
        if c is None:
            continue
        total += 1
        change, net, week = c["pct_change"], c["main_net"], c["pct_5d"]
        # 仅凭涨幅不能确定涨停或能否成交，净流出也不代表卖出动机。
        if c["restricted"]:
            risk, reason = "warning", "名称含 ST 或退市标记"
        elif change >= 9.8:
            risk, reason = "surge", "当日涨幅达到 9.8%，留意价格波动"
        elif change >= 3 and net is not None and net <= -5e7:
            risk, reason = "outflow", f"当日涨幅 ≥ 3%，主力净流出 {-net / 1e8:.2f} 亿"
        elif week is not None and week <= -12 and change <= -3:
            risk, reason = "fall", f"5 日 {week:+.2f}%，当日继续下跌"
        else:
            risk, reason = None, None

        c["risk"] = reason
        if risk:
            risks[risk].append(c)
        matched = False
        for style, spec in STYLE_SPECS.items():
            missing = [labels[k] for k in ("main_net", "volume_ratio", *spec["requires"]) if c[k] is None]
            if missing:
                reasons[style].update(missing)
                continue
            evaluable[style] += 1
            if base_ok(c) and net > 0 and change >= 0 and spec["match"](c):
                groups[style].append(c)
                matched = True
        if not matched and base_ok(c) and net is not None and net > 0 and 2 <= change <= 9.5:
            watch.append(c)

    # 每类风险各取一只再轮转，避免涨幅榜淹没跌幅和资金背离信号。
    for group in risks.values():
        group.sort(key=lambda c: -abs(c["pct_change"]))
    styles = []
    for key, matches in groups.items():
        spec = STYLE_SPECS[key]
        styles.append({
            "style": key, "label": spec["label"], "order": spec["order"], "rule": spec["rule"],
            "evaluable": evaluable[key], "missing": total - evaluable[key],
            "missing_fields": dict(reasons[key]), "hits": len(matches) if evaluable[key] else None,
            "candidates": _rank(matches, spec["rank"], spec["desc"]),
        })
    return {
        "available": bool(evaluable), "pool_size": total, "styles": styles,
        "matched": len({c["symbol"] for rows in groups.values() for c in rows}) if evaluable else None,
        "watch_pool": _rank(watch, "pct_change", True, 10), "watch_count": len(watch),
        "risk_pool": list(islice(_round_robin(risks.values()), 12)),
        "risk_count": sum(map(len, risks.values())),
    }


def market_scan(snapshot=None) -> dict:
    """只读取一份完整报价。板块入口由展示层独立加载。"""
    if snapshot is None:
        snapshot = listings.market_snapshot()
    return {
        **_classify(snapshot["rows"]), "source": snapshot.get("source", "来源未标注"), "quote_date": snapshot["date"],
        "directory_size": snapshot["requested"], "fetched": snapshot["fetched"],
    }


def candidate_pages(scan, style, query, page, size=15):
    """各风格只发一页，无需再次请求即可切换。筛选和翻页不会修改缓存。"""
    keyword = query.casefold()
    styles = []
    for st in scan["styles"]:
        rows = st["candidates"]
        if keyword:
            rows = [c for c in rows if any(keyword in c[k].casefold() for k in ("symbol", "name", "industry"))]
        styles.append({**st, "candidates": rows, "count": len(rows)})
    if not style:
        style = next((s["style"] for s in styles if s["count"]), "momentum")
    for st in styles:
        pages = max(1, (st["count"] + size - 1) // size)
        current = min(page, pages) if st["style"] == style else 1
        start = (current - 1) * size
        st.update(candidates=st["candidates"][start:start + size], page=current, pages=pages, start=start)
    active_page = next(st["page"] for st in styles if st["style"] == style)
    return {**scan, "styles": styles, "active": style, "page": active_page}


def analyze_top(n: int = 5) -> dict:
    """按每个风格的默认顺序轮转，重复命中优先使用先选中的风格。"""
    from . import analyzer, jobs

    groups = [
        [dict(c, strategy=st["style"], style_label=st["label"]) for c in st["candidates"][:n]]
        for st in market_scan()["styles"]
    ]
    picks = list(islice(_round_robin(groups), n))

    results = {"analyzed": 0, "errors": 0, "decisions": []}
    failures: list[dict] = []
    jobs.report(total=len(picks), done=0, failed=0, current_label="", failures=failures)
    for c in picks:
        symbol = c["symbol"]
        label = c["name"] or symbol
        jobs.report(current_label=label)
        # 避免与批量分析、单股分析或日循环重复调用。
        if not jobs.try_acquire_symbol(symbol, "LLM精选"):
            results["errors"] += 1
            failures.append({"symbol": symbol, "name": label,
                             "reason": f"该股正由「{jobs.symbol_owner(symbol)}」分析，本轮跳过"})
            jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
            continue
        try:
            record = analyzer.analyze(symbol, strategy_version=c["strategy"])
            if record["decision"] == "pending":
                results["partial"] = results.get("partial", 0) + 1
                jobs.report(partial=results["partial"])
                continue
            results["decisions"].append(
                {"symbol": symbol, "name": record["name"], "decision": record["decision"],
                 "confidence": record["confidence"], "analysis_id": record["id"], "style": c["style_label"]}
            )
            results["analyzed"] += 1
        except Exception as e:
            log.exception("扫描精选失败 %s: %s", symbol, e)
            results["errors"] += 1
            failures.append({"symbol": symbol, "name": label,
                             "reason": jobs.classify_error(str(e))})
        finally:
            jobs.release_symbol(symbol, "LLM精选")
        jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
    return results
