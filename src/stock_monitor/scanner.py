"""市场扫描：分风格粗筛 + 全市场三档分类（适合买候选 / 观望 / 回避）。

三种获利模式分档筛选（不同风格不同门槛与策略模板，strategy/ 目录同名模板）：
- 题材动量 momentum：当日强势放量 + 主力流入 + 板块共振（涨幅 3~9.5% · 量比≥2 · 主力净流入>0）
- 白马趋势 trend：60日趋势向上 + 当日温和放量 + 可估值（60日≥+10% · 涨幅 0~6% · 量比 0.8~3 · 市盈率为正）
- 超跌反弹 reversal：短期深跌 + 当日止跌放量（5日≤-12% · 当日≥0 · 量比≥1.2）

三档分类（对全市场给分层结论，每档带证据链）：
- 回避池：硬伤信号（ST/退市、涨停封死买不进、放量出货嫌疑、深跌未止跌）
- 观望池：当日活跃但不满足任何风格门槛
- 适合买候选池：三风格命中者，待 LLM 逐只精选确认后才可入模拟盘

字段勘误（2026-09-11 实证 clist 返回核对）：f8=换手率(%)、f10=量比。
旧版把 f8 当量比用（「量比≥1.5」实际执行为「换手率≥1.5%」），本版已修正。
"""
import logging

from .datasource import em

log = logging.getLogger(__name__)

# 沪深A股（主板+创业板+科创板+深市中小板）
ALL_A_FS = "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
FIELDS = "f2,f3,f8,f10,f12,f14,f24,f62,f100,f109,f115"

# 风格档位定义：门槛 + 排序字段 + 配套策略模板
STYLE_SPECS: dict[str, dict] = {
    "momentum": {
        "label": "题材动量",
        "strategy": "momentum",
        "fid": "f3", "po": 1,  # 按当日涨幅降序
        "rule": "涨幅3~9.5% · 量比≥2 · 主力净流入>0 · 现价≥3元 · 换手3~30% · 非ST/退",
        "match": lambda c: 3.0 <= c["pct_change"] <= 9.5 and (c["volume_ratio"] or 0) >= 2.0
                          and (c["main_net"] or 0) > 0 and 3.0 <= c["turnover"] <= 30.0,
        "sort_key": lambda c: -(c["volume_ratio"] or 0),
    },
    "trend": {
        "label": "白马趋势",
        "strategy": "trend",
        "fid": "f24", "po": 1,  # 按60日涨幅降序
        "rule": "60日涨幅≥10% · 当日涨幅0~6% · 量比0.8~3（温和） · 主力净流入>0 · 市盈率0~80 · 现价≥3元 · 非ST/退",
        "match": lambda c: (c["pct_60d"] or 0) >= 10.0 and 0.0 <= c["pct_change"] <= 6.0
                          and 0.8 <= (c["volume_ratio"] or 0) <= 3.0 and (c["main_net"] or 0) > 0
                          and 0.0 < (c["pe"] or 999) <= 80.0,
        "sort_key": lambda c: -(c["pct_60d"] or 0),
    },
    "reversal": {
        "label": "超跌反弹",
        "strategy": "reversal",
        "fid": "f109", "po": 0,  # 按5日涨幅升序（最跌在前）
        "rule": "5日跌幅≤-12% · 当日止跌(≥0%) · 量比≥1.2（放量） · 主力净流入>0 · 现价≥3元 · 非ST/退",
        "match": lambda c: (c["pct_5d"] or 0) <= -12.0 and c["pct_change"] >= 0.0
                          and (c["volume_ratio"] or 0) >= 1.2 and (c["main_net"] or 0) > 0,
        "sort_key": lambda c: (c["pct_5d"] or 0),
    },
}


def _fetch_sorted(fid: str, po: int, pages: int = 2) -> tuple[list[dict], int]:
    """按指定字段排序拉全市场行情页（每页100）。返回 (行列表, 全市场总数)。"""
    rows: list[dict] = []
    total = 0
    for pn in range(1, pages + 1):
        data = em._get(
            "/api/qt/clist/get",
            {
                "pn": pn, "pz": 100, "po": po, "np": 1, "fltt": 2, "invt": 2,
                "fid": fid, "fs": ALL_A_FS, "fields": FIELDS,
            },
        ).get("data") or {}
        total = data.get("total", 0)
        diff = data.get("diff") or []
        if isinstance(diff, dict):
            diff = list(diff.values())
        if not diff:
            break
        rows.extend(diff)
    return rows, total


def _normalize(row: dict) -> dict | None:
    """clist 行 → 标准候选 dict。停牌/无报价返回 None。"""
    name = str(row.get("f14") or "")
    price, pct = row.get("f2"), row.get("f3")
    if not all(isinstance(v, (int, float)) for v in (price, pct)):
        return None

    def num(v):
        return v if isinstance(v, (int, float)) else None

    return {
        "symbol": str(row.get("f12")),
        "name": name,
        "price": price,
        "pct_change": pct,
        "turnover": num(row.get("f8")),          # 换手率 %
        "volume_ratio": num(row.get("f10")),     # 量比（新股/停牌复牌可能缺失）
        "pct_60d": num(row.get("f24")),
        "pct_5d": num(row.get("f109")),
        "main_net": num(row.get("f62")),
        "pe": num(row.get("f115")),
        "industry": row.get("f100"),
    }


def _base_ok(c: dict) -> bool:
    """通用排除：ST/退市、低价仙股。"""
    if "ST" in c["name"].upper() or "退" in c["name"]:
        return False
    return c["price"] >= 3.0


def _attach_board(c: dict, boards: dict) -> None:
    """补板块共振证据（板块当日表现）到候选 reasons。"""
    industry = c.get("industry")
    board = boards.get(industry) if industry else None
    if board and isinstance(board.get("pct_change"), (int, float)):
        c["reasons"].append(
            f"板块「{board['name']}」今日 {board['pct_change']:+.2f}%（{board['up_count']}涨/{board['down_count']}跌）"
        )


def _style_reasons(style: str, c: dict) -> list[str]:
    """按风格生成入选证据链（具体数字）。"""
    if style == "momentum":
        r = [f"今日 {c['pct_change']:+.2f}%", f"量比 {c['volume_ratio']:.2f} 放量"]
    elif style == "trend":
        r = [f"60日 {c['pct_60d']:+.1f}% 趋势向上", f"今日 {c['pct_change']:+.2f}% 温和（量比 {c['volume_ratio']:.2f}）"]
    else:
        r = [f"5日 {c['pct_5d']:+.1f}% 深跌后今日 {c['pct_change']:+.2f}% 止跌", f"量比 {c['volume_ratio']:.2f} 放量"]
    if isinstance(c["main_net"], (int, float)):
        r.append(f"主力净流入 {c['main_net'] / 1e8:+.2f}亿")
    return r


def _style_pool(style: str, limit: int, boards: dict) -> list[dict]:
    """单风格候选池（缓存5分钟）。"""
    from . import cache

    spec = STYLE_SPECS[style]

    def build():
        rows, _ = _fetch_sorted(spec["fid"], spec["po"])
        out = []
        for row in rows:
            c = _normalize(row)
            if c is None or not _base_ok(c):
                continue
            if not spec["match"](c):
                continue
            out.append(c)
        out.sort(key=spec["sort_key"])
        return out

    candidates = cache.cached(f"scan:style:{style}", 300, build)[:limit]
    for c in candidates:
        c["style"] = style
        c["style_label"] = spec["label"]
        c["reasons"] = _style_reasons(style, c)
        _attach_board(c, boards)
    return candidates


def _avoid_pool(boards: dict, limit: int = 12) -> list[dict]:
    """回避池：从涨幅榜+跌幅深榜中抓硬伤信号（证据链说话）。"""

    from . import cache

    def build():
        rows, _ = _fetch_sorted("f3", 1, pages=1)  # 涨幅榜首页
        out = []
        for row in rows:
            c = _normalize(row)
            if c is None:
                continue
            reasons = []
            if "ST" in c["name"].upper() or "退" in c["name"]:
                reasons = ["ST/退市风险股"]
            elif c["pct_change"] >= 9.8:
                reasons = [f"涨停封死 {c['pct_change']:+.2f}%（买不进，次日溢价不确定）"]
            elif c["pct_change"] >= 3.0 and isinstance(c["main_net"], (int, float)) and c["main_net"] <= -5e7:
                reasons = [f"涨 {c['pct_change']:+.2f}% 但主力净流出 {c['main_net'] / 1e8:+.2f}亿（放量出货嫌疑）"]
            elif (c["pct_5d"] or 0) <= -12.0 and c["pct_change"] <= -3.0:
                reasons = [f"5日 {c['pct_5d']:+.1f}% 深跌且今日续跌 {c['pct_change']:+.2f}%（未见止跌信号）"]
            if reasons:
                c["reasons"] = reasons
                out.append(c)
        return out

    pool = cache.cached("scan:avoid", 300, build)[:limit]
    for c in pool:
        _attach_board(c, boards)
    return pool


def _watch_pool(buy_symbols: set, boards: dict, limit: int = 10) -> list[dict]:
    """观望池：当日活跃（2~9.5%）+ 主力流入，但未命中任何风格门槛。"""

    from . import cache

    def build():
        rows, _ = _fetch_sorted("f3", 1, pages=1)
        out = []
        for row in rows:
            c = _normalize(row)
            if c is None or not _base_ok(c):
                continue
            if not (2.0 <= c["pct_change"] <= 9.5):
                continue
            if not (isinstance(c["main_net"], (int, float)) and c["main_net"] > 0):
                continue
            hit = any(spec["match"](c) for spec in STYLE_SPECS.values())
            if hit:
                continue
            c["reasons"] = [
                f"今日 {c['pct_change']:+.2f}% 活跃、主力净流入 {c['main_net'] / 1e8:+.2f}亿",
                "但未达任何风格门槛（量比/趋势/超跌条件缺一），列入观望",
            ]
            out.append(c)
        return out

    pool = [c for c in cache.cached("scan:watch", 300, build) if c["symbol"] not in buy_symbols][:limit]
    for c in pool:
        _attach_board(c, boards)
    return pool


def market_scan(limit_per_style: int = 15) -> dict:
    """全市场三档分类扫描主入口。返回 {pool_size, styles, buy_pool, watch_pool, avoid_pool}。"""
    from . import cache

    boards = cache.cached("boards", 120, em.all_boards)
    styles = []
    for style, spec in STYLE_SPECS.items():
        styles.append({
            "style": style,
            "label": spec["label"],
            "rule": spec["rule"],
            "strategy": spec["strategy"],
            "candidates": _style_pool(style, limit_per_style, boards),
        })
    buy_symbols = {c["symbol"] for st in styles for c in st["candidates"]}
    _, total = _fetch_sorted("f3", 1, pages=1)
    return {
        "pool_size": total,
        "styles": styles,
        "buy_pool": [c for st in styles for c in st["candidates"]],
        "watch_pool": _watch_pool(buy_symbols, boards),
        "avoid_pool": _avoid_pool(boards),
        "rule": "分风格三档：题材动量/白马趋势/超跌反弹，各自门槛见各档说明（适合买=候选，需LLM精选确认）",
    }


def analyze_top(n: int = 5) -> dict:
    """对三风格候选轮转取前 n 只跑 LLM 精选（各用各的风格策略模板）；buy 信号进模拟盘。

    DECISION-12：逐只进度经 jobs.report 上报（第几只/当前谁/失败清单人话分类），
    前端任务条实时可见；不在任务线程中调用时上报自动跳过。
    """
    from . import analyzer, jobs
    from .paper import engine

    scan = market_scan()
    pools = {st["style"]: list(st["candidates"]) for st in scan["styles"]}
    picks: list[dict] = []
    for i in range(n):
        for style, cands in pools.items():
            if i < len(cands):
                c = dict(cands[i])
                c["strategy"] = STYLE_SPECS[style]["strategy"]
                picks.append(c)
    picks = picks[:n]

    results = {"analyzed": 0, "errors": 0, "decisions": []}
    failures: list[dict] = []
    jobs.report(total=len(picks), done=0, failed=0, current_label="", failures=failures)
    for c in picks:
        symbol = c["symbol"]
        label = c["name"] or symbol
        jobs.report(current_label=label)
        # 同股互斥（L2C-1）：精选逐只也登记，与批量/单股/日循环双向防同股双跑；占用则跳过
        if not jobs.try_acquire_symbol(symbol, "LLM精选"):
            results["errors"] += 1
            failures.append({"symbol": symbol, "name": label,
                             "reason": f"该股正由「{jobs.symbol_owner(symbol)}」分析，本轮跳过"})
            jobs.report(done=results["analyzed"], failed=results["errors"], failures=failures)
            continue
        try:
            record = analyzer.analyze(symbol, strategy_version=c["strategy"])
            trade_id = engine.handle_decision(record)
            if trade_id:
                from .db import get_db

                with get_db() as db:
                    db.execute("UPDATE analyses SET trade_id = ? WHERE id = ?", (trade_id, record["id"]))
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
