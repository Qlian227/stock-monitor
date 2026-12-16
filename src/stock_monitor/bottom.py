"""抄底观察名单：全市场深跌股的「粘性名单」（状态机），供左侧分批抄底决策。

与 scanner.reversal（超跌反弹，要求当日已止跌）互补：本名单提前盯住仍在阴跌的深跌股，
并在它出现企稳迹象后继续跟踪——**进池后不因转涨而出池**，自动出池只认显式条件
（近20日跌幅收窄至 -8% 以内 = 涨离击球区），出池留档、重新深跌可复活。

扫描和心跳共用同一份已收盘日线。全市场任务按交易日补缺，页面只读本地窗口。
仅跟踪形态及后续表现，不连接券商。
"""
import logging
from datetime import datetime

import numpy as np

from . import cache
from .datasource import history, local
from .db import dumps, get_db, loads, now

log = logging.getLogger(__name__)

# 进池门槛（用户口径：近期大跌 + 很少涨；「连续跌」不再作为进池硬条件——
# 否则刚出现止跌信号的股票永远进不了名单，状态机在最需要盯的时刻失明。
# 连续未涨天数降级为状态推导：≥3=阴跌中，<3=已现止跌）
_EPS = 1e-9  # 严格百分比边界上的浮点尾差
DROP20_MAX = -15.0
UP10_MAX = 4
CONSEC_MIN = 3  # 状态分界：连续未涨达到该天数算「阴跌中」，否则「已现止跌」
MIN_BARS = 26  # 指标口径下限（indicators_snapshot 要求），次新股直接跳过
# 自动出池条件：近20日跌幅收窄到 -8% 以内＝跌势修复、涨离击球区（粘性名单唯一自动出池条件）
EXIT_DROP20 = -8.0
EXIT_REASON = "涨离击球区（近20日跌幅收窄至 -8% 以内）"

STATUS_LABEL = {"falling": "阴跌中", "stabilizing": "已现止跌", "recovered": "收复MA20", "exited": "已出池"}
# 页面排序：刚出现企稳信号的最可操作排最前，已收复MA20 接近出池排最后
STATUS_ORDER = {"stabilizing": 0, "falling": 1, "recovered": 2}
FULL_SCAN_KEY = "bottom_full_scan_at"  # settings 表 key：最近一次全市场扫描完成时间


def cache_ttl() -> int:
    """交易时段及收盘文件发布窗口采用短缓存，计算时无需额外请求交易日历。"""
    now_cn = datetime.now(local.CN)
    hm = now_cn.hour * 100 + now_cn.minute
    return 300 if now_cn.weekday() < 5 and 900 <= hm <= 1700 else 3600


def _is_20cm(symbol: str) -> bool:
    return symbol.startswith(("30", "68"))


def kline_stats(symbol: str, df) -> dict | None:
    """日K DataFrame → 抄底观察统计。K 线不足 MIN_BARS 根（次新）返回 None。

    口径：连跌=连续收盘未上涨（close<=prev_close，平盘计跌，断在上涨）——阴跌股常见
    十字星/平盘日，按严格 pct<0 会把「跌-平-跌」的连跌清零，漏掉最想抓的形态。
    跌停按收盘跌幅 ≤ -9.8%（创业板/科创板 -19.8%）近似。
    """
    if df is None or len(df) < MIN_BARS:
        return None
    return _stats(symbol, df["close"].tolist(), df["volume"].tolist())


def _stats(symbol, c, vols):
    """单股分析和批量入库共用指标口径。"""
    n = len(c)

    consec = 0
    for i in range(n - 1, 0, -1):
        if c[i] <= c[i - 1]:
            consec += 1
        else:
            break
    up10 = sum(1 for i in range(n - 10, n) if c[i] > c[i - 1])
    zt_th = 19.8 if _is_20cm(symbol) else 9.8
    zt20 = sum(1 for i in range(n - 20, n) if (c[i] / c[i - 1] - 1) * 100 <= -zt_th + _EPS)

    vol_note = "量能数据缺失"
    if len(vols) >= 6 and sum(vols[-6:-1]) > 0:
        ratio = vols[-1] / (sum(vols[-6:-1]) / 5)
        # 只描述量能不描述涨跌方向：名单里有已止跌股，当日上涨时「阴跌/下跌」会与事实矛盾
        verdict = "明显缩量" if ratio < 0.7 else "明显放量" if ratio >= 1.5 else "量能持平"
        vol_note = f"{verdict}（今日量为5日均量{ratio:.2f}倍）"

    return {
        "consec_down": consec,
        "up_days_10": up10,
        "drop_5d": (c[-1] / c[-6] - 1) * 100,
        "drop_20d": (c[-1] / c[-21] - 1) * 100,
        "drawdown_80d": (c[-1] / max(c[-min(n, 80):]) - 1) * 100,
        "bias_ma20": (c[-1] / (sum(c[-20:]) / 20) - 1) * 100,
        "zt_20d": zt20,
        "vol_note": vol_note,
    }


def _record(symbol: str, df) -> dict | None:
    """df → 落库展示统计：kline_stats + 现价/今日涨跌（由K线末两根推导，两条路径口径一致）。"""
    st = kline_stats(symbol, df)
    if st is None:
        return None
    c = df["close"].tolist()
    return {**st, "price": c[-1], "pct_change": (c[-1] / c[-2] - 1) * 100,
            "quote_day": str(df["date"].iloc[-1])}


def status_for(rec: dict) -> str:
    """最新统计 → 名单状态。出池优先级最高，其次收复MA20，再次已现止跌。"""
    if rec["drop_20d"] > EXIT_DROP20 + _EPS:
        return "exited"
    if rec["bias_ma20"] >= -_EPS:
        return "recovered"
    if rec["consec_down"] < CONSEC_MIN:
        return "stabilizing"
    return "falling"


def entry_ok(rec: dict) -> bool:
    """进池门槛：深跌区（近20日≤-15%）+ 上涨稀少（10日内涨≤4）。

    不设「连续未涨≥3」——那正是旧版状态机断裂的根源（刚出现止跌信号的股票永远进不来）；
    是否已止跌交给 status_for 推导：连跌≥3 进来就是「阴跌中」，<3 进来就是「已现止跌」，
    两种都是名单要盯的对象。
    """
    return (rec["drop_20d"] <= DROP20_MAX + _EPS) & (rec["up_days_10"] <= UP10_MAX)


def _save_stats(db, symbol: str, name: str, status: str, rec: dict, seen: str, *,
                fresh: bool, industry: str | None = None) -> None:
    """写回一名成员的最新状态与统计。fresh=True 表示新观察周期入池（重置 first_seen、清出池原因）。"""
    if fresh:
        db.execute(
            """INSERT INTO bottom_watchlist
                   (symbol, name, status, industry, first_seen, last_seen, exit_reason, stats, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
               ON CONFLICT(symbol) DO UPDATE SET
                   name = excluded.name, status = excluded.status, industry = excluded.industry,
                   first_seen = excluded.first_seen, last_seen = excluded.last_seen,
                   exit_reason = NULL, stats = excluded.stats, updated_at = excluded.updated_at""",
            (symbol, name, status, industry or "", seen, seen, dumps(rec), now()),
        )
    elif industry:
        db.execute(
            """UPDATE bottom_watchlist SET name = ?, status = ?, industry = ?, last_seen = ?,
                   exit_reason = ?, stats = ?, updated_at = ? WHERE symbol = ?""",
            (name, status, industry, seen, EXIT_REASON if status == "exited" else None,
             dumps(rec), now(), symbol),
        )
    else:
        db.execute(
            """UPDATE bottom_watchlist SET name = ?, status = ?, last_seen = ?,
                   exit_reason = ?, stats = ?, updated_at = ? WHERE symbol = ?""",
            (name, status, seen, EXIT_REASON if status == "exited" else None,
             dumps(rec), now(), symbol),
        )


def _apply_window(window, universe, *, full=False, same_day=False):
    """整批计算门槛，仅对在池与本次新入池成员生成统计。所有变更在同一事务内。"""
    if len(window.dates) < MIN_BARS:
        raise history.HistoryUnavailable(f"已收盘日线不足 {MIN_BARS} 根")
    day = window.dates[-1]
    symbols = window.symbols
    prices = window.close[:, -80:]
    valid = np.isfinite(prices[:, -MIN_BARS:]).all(axis=1)
    valid &= np.fromiter((s in universe for s in symbols), dtype=bool)
    if same_day:
        quoted = np.fromiter((universe[s]["price"] if s in universe else np.nan for s in symbols), float)
        aligned = np.abs(quoted - prices[:, -1]) <= history.CLOSE_TOLERANCE
        if full and np.count_nonzero(aligned) < .85 * len(universe):
            raise history.HistoryUnavailable("全市场收盘价与日线重叠不足，已保留原观察名单")
        valid &= aligned
    if full and not valid.any():
        raise history.HistoryUnavailable("本次没有有效日线，已保留原观察名单")
    eligible = entry_ok({
        "drop_20d": (prices[:, -1] / prices[:, -21] - 1) * 100,
        "up_days_10": (prices[:, -10:] > prices[:, -11:-1]).sum(axis=1),
    })
    seen = now()
    done = int(np.count_nonzero(valid))
    counts = {"transitions": 0, "exited": 0, "quote_day": day}
    if full:
        counts.update(universe=len(universe), kline_ok=done, kline_failed=len(universe)-done, entered=0)
    else:
        counts.update(members=len(universe), refreshed=done, failed=len(universe)-done)

    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        stored = {r["symbol"]: r for r in db.execute(
            "SELECT symbol, name, industry, status, stats FROM bottom_watchlist")}
        active = {s for s, row in stored.items() if row["status"] != "exited"}
        target = np.fromiter((s in active for s in symbols), dtype=bool)
        if full:
            target |= eligible
        for i in np.flatnonzero(valid & target):
            symbol = symbols[i]
            info = universe[symbol]
            c = prices[i, np.isfinite(prices[i])].tolist()
            rec = _stats(symbol, c, window.volume[i, -6:].tolist())
            rec.update(price=c[-1], pct_change=(c[-1] / c[-2] - 1) * 100, quote_day=day)
            new = status_for(rec)
            fresh = symbol not in active
            if symbol in stored:
                previous = stored[symbol]
                prior = _load_stats(previous["stats"])
                if (prior.get("quote_day") or "") > day:
                    raise history.HistoryUnavailable("观察名单已有更新的收盘日，取消本次更新")
                if (not fresh and previous["status"] == new and prior == rec and previous["name"] == info["name"]
                        and (not info.get("industry") or info["industry"] == previous["industry"])):
                    continue
            _save_stats(db, symbol, info["name"], new, rec, seen,
                        fresh=fresh, industry=info.get("industry"))
            if fresh:
                counts["entered"] += 1
            elif stored[symbol]["status"] != new:
                counts["transitions"] += 1
                if new == "exited":
                    counts["exited"] += 1
        if full:
            db.execute("""INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                          ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                       (FULL_SCAN_KEY, seen, seen))
    return counts


def _load_stats(value):
    try:
        result = loads(value)
        return result if isinstance(result, dict) else {}
    except (TypeError, ValueError):
        return {}


def _local_window():
    day = history.expected_day(cache.peek("listings:market"))
    if not day:
        return None
    try:
        return history.window(day, bars=history.HORIZON, partial=True)
    except history.HistoryUnavailable:
        return None


def _snapshot_prices(day):
    snapshot = cache.peek("listings:market")
    if snapshot and snapshot.get("date") == day:
        return {r["f12"]: r["f2"] for r in snapshot["rows"]}
    return {}


def _closed_daily(symbol):
    from .datasource import stock

    return stock.closed_daily(symbol, min_bars=MIN_BARS).tail(80)


def refresh_members() -> dict:
    """只更新已有成员。初次同步未完成或行情缺失时，保留原数据，无逐股网络查询。"""
    with get_db() as db:
        members = {r["symbol"]: dict(r) for r in db.execute(
            "SELECT symbol, name FROM bottom_watchlist WHERE status != 'exited'")}
    empty = {"members": len(members), "refreshed": 0, "failed": len(members), "transitions": 0, "exited": 0}
    if not members:
        return empty
    window = _local_window()
    if window is None:
        return empty
    quotes = _snapshot_prices(window.dates[-1])
    if quotes:
        for symbol, member in members.items():
            member["price"] = quotes.get(symbol, np.nan)
    try:
        return _apply_window(window, members, same_day=bool(quotes))
    except history.HistoryUnavailable as exc:
        log.warning("观察名单保留上次收盘结果: %s", exc)
        return empty


def full_scan(progress=None) -> dict:
    """按交易日增量同步，基于与行情快照核对过的收盘价批量扫描。"""
    from .datasource import listings
    from .scanner import base_ok, normalize

    snapshot = listings.market_snapshot()
    if (history.expected_day(snapshot) or "") > snapshot["date"]:
        raise history.HistoryUnavailable("全市场快照滞后于本地收盘日，已保留原观察名单")
    window = history.window(snapshot["date"], bars=history.HORIZON, sync=True, progress=progress)
    universe = {}
    for row in snapshot["rows"]:
        candidate = normalize(row)
        if candidate and base_ok(candidate):
            universe[candidate["symbol"]] = candidate
    counts = _apply_window(window, universe, full=True, same_day=window.dates[-1] == snapshot["date"])
    cache.invalidate("bottom:watch")
    log.info("抄底全市场扫描完成: %s", counts)
    return counts


def watch_add(symbol: str, name: str) -> tuple[bool, str]:
    """手动点名加入观察：拉最新日K定状态。只需在深跌区（近20日跌幅≤-8%），不受进池三门槛限制。

    已出池股重新加入＝开启新观察周期。
    """
    df = _closed_daily(symbol)
    rec = _record(symbol, df)
    if rec is None:
        return False, f"{symbol} 日K不足 {MIN_BARS} 根（次新股或数据缺失），无法评估"
    new = status_for(rec)
    if new == "exited":
        return False, f"{name} 近20日跌幅 {rec['drop_20d']:+.1f}%，不在深跌区（需 ≤ {EXIT_DROP20:.0f}% 才进观察）"
    seen = now()
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT status, stats FROM bottom_watchlist WHERE symbol = ?", (symbol,)).fetchone()
        if row and (_load_stats(row["stats"]).get("quote_day") or "") > rec["quote_day"]:
            return False, "观察名单已有更新的收盘日，已保留当前记录"
        fresh = row is None or row["status"] == "exited"
        _save_stats(db, symbol, name, new, rec, seen, fresh=fresh)
    cache.invalidate("bottom:watch")
    verb = "已加入观察" if fresh else "观察已更新"
    return True, f"{name} {verb}（状态：{STATUS_LABEL[new]}）"


# watch_rows 摊平 stats 时的兜底默认值：一行脏数据不应炸整页（正常写入路径总是全键）
_ROW_DEFAULTS = {"quote_day": None, "price": None, "pct_change": 0.0, "drop_5d": 0.0, "drop_20d": 0.0,
                 "consec_down": 0, "up_days_10": 0, "bias_ma20": 0.0, "drawdown_80d": 0.0,
                 "zt_20d": 0, "vol_note": "—"}


def watch_rows(statuses: list[str] | None = None) -> list[dict]:
    """页面渲染行：stats JSON 摊平，按 状态优先级 + 20日跌幅（最深在前）排序。

    statuses=None（默认）返回全部在池成员（status != 'exited'）；也可传白名单状态子集
    （DECISION-7 分组懒加载 /bottom/group 用，含 'exited' 查已出池留档）。
    """
    if statuses:
        sql = f"SELECT symbol, name, status, industry, first_seen, last_seen, stats \
                FROM bottom_watchlist WHERE status IN ({','.join('?' * len(statuses))})"
        params = tuple(statuses)
    else:
        sql = "SELECT symbol, name, status, industry, first_seen, last_seen, stats \
               FROM bottom_watchlist WHERE status != 'exited'"
        params = ()
    with get_db() as db:
        rows = [dict(r) for r in db.execute(sql, params).fetchall()]
    out = []
    for r in rows:
        st = _load_stats(r.pop("stats"))
        out.append({**_ROW_DEFAULTS, **r, **st})
    out.sort(key=lambda r: (STATUS_ORDER.get(r["status"], 9), r.get("drop_20d") or 0.0))
    return out


def exited_count() -> int:
    with get_db() as db:
        return db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist WHERE status = 'exited'").fetchone()["n"]


# ---- 板块信息：名单行业标注（全市场扫描 f100 落库）+ 行业板块近期走势弹窗 ----

def board_map() -> dict[str, dict]:
    """板块名→{code, pct_today}，与页面同一 TTL 缓存；拉取失败返回 {}（页面降级为只显行业名）。"""
    from .datasource import board

    try:
        return cache.cached("bottom:boards", cache_ttl(), board.industry_boards)
    except Exception as e:
        log.warning("行业板块清单拉取失败: %s", e)
        return {}


def _composite_trend(code: str) -> dict:
    """板块等权走势：市值前 10 大成分股日K合成（起点=100，61 根 → 近60日）。

    采用成分股前复权日K合成。日期错位/停牌/次新的候选剔除，至少 3 只才合成；
    与官方板块指数口径有偏差，只作方向参考。
    """
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    from .datasource import board, stock as ds

    cands = board.board_constituents(code, n=12)
    # 行业成分股查询已经生成批量快照时，优先直接取同一日期的收盘矩阵。
    window = _local_window() if cache.peek("listings:market") else None
    cutoff = history.cutoff()

    def _fetch(item: dict) -> dict | None:
        try:
            recent = cache.peek(f"chart:{item['code']}")
            if recent and recent["dates"][-1][:10] <= cutoff:
                return recent
            df = ds.fetch_daily(item["code"], bars=80)
            closed = df[df["date"].astype(str).str[:10] <= cutoff]
            return {"dates": closed["date"].astype(str).tolist(), "closes": closed["close"].tolist()}
        except Exception:
            return None

    if window is not None and len(window.dates) >= 61:
        series = []
        quotes = _snapshot_prices(window.dates[-1])
        for item in cands:
            df = window.frame(item["code"])
            if len(df) >= 61 and (not quotes or abs(quotes.get(item["code"], np.nan) - df.close.iloc[-1])
                                  <= history.CLOSE_TOLERANCE):
                series.append({"dates": df.date.tolist(), "closes": df.close.tolist()})
    else:
        with ThreadPoolExecutor(max_workers=6) as ex:
            series = [s for s in ex.map(_fetch, cands) if s is not None]
    # 参考日历取多数派（最有代表性）：不能取第一个——市值最大的股若停牌错位，会把全部正常股误剔
    counts = Counter(tuple(s["dates"][-61:]) for s in series if len(s["dates"]) >= 61)
    if not counts:
        raise ValueError(f"板块 {code} 无足量成分股K线")
    ref_dates = list(counts.most_common(1)[0][0])
    picked = []
    for s in series:
        if len(s["dates"]) < 61 or s["dates"][-61:] != ref_dates:
            continue  # 停牌/日期错位剔除
        base = s["closes"][-61:]
        picked.append([c / base[0] for c in base])
        if len(picked) >= 10:
            break
    if len(picked) < 3:
        raise ValueError(f"板块 {code} 可合成成分股不足 3 只")

    idx = [100.0 * sum(p[t] for p in picked) / len(picked) for t in range(61)]

    def chg(n: int) -> float:
        return round((idx[-1] / idx[-1 - n] - 1) * 100, 2)

    return {
        "last_date": ref_dates[-1], "members": len(picked),
        "chg_5d": chg(5), "chg_20d": chg(20), "chg_60d": chg(60),
        "recent": [
            {"date": ref_dates[i], "close": round(idx[i], 2),
             "pct": round((idx[i] / idx[i - 1] - 1) * 100, 2)}
            for i in range(51, 61)
        ],
    }


def sector_info(symbol: str) -> dict:
    """板块走势弹窗数据：板块概要 + 等权合成 5/20/60 日涨跌 + 最近 10 个交易日明细 + 个股对照。

    始终返回 dict；ok=False 时带 error 说明（股不在名单 / 无行业标注 / 板块行情缺失）。
    """
    with get_db() as db:
        row = db.execute(
            "SELECT symbol, name, industry, stats FROM bottom_watchlist WHERE symbol = ?", (symbol,)
        ).fetchone()
    if row is None:
        return {"ok": False, "error": "该股不在观察名单（先运行全市场扫描或手动加入观察）"}
    industry = row["industry"] or ""
    if not industry:
        return {"ok": False, "error": "该股暂无行业标注，重跑一次全市场扫描可补齐"}
    b = board_map().get(industry)
    if b is None:
        return {"ok": False, "error": f"未找到板块「{industry}」对应行情"}
    try:
        trend = cache.cached(f"bottom:sector:{b['code']}", cache_ttl(), lambda: _composite_trend(b["code"]))
    except Exception as e:
        log.warning("板块走势合成失败 %s(%s): %s", industry, b["code"], e)
        return {"ok": False, "error": "板块走势数据拉取失败，稍后再试"}
    try:
        stats = loads(row["stats"]) or {}
    except Exception:
        stats = {}  # 单行脏数据不炸路由，对照行缺失前端显示 —
    return {
        "ok": True, "symbol": row["symbol"], "stock_name": row["name"],
        "stock_drop_20d": stats.get("drop_20d"),
        "board": industry, "code": b["code"], "pct_today": b.get("pct_today"),
        "last_date": trend["last_date"], "members": trend["members"],
        "chg_5d": trend["chg_5d"],
        "chg_20d": trend["chg_20d"], "chg_60d": trend["chg_60d"], "recent": trend["recent"],
    }


def analyze_evidence(symbol: str) -> list[str] | None:
    """分析前用最新 K 线重算证据（页面缓存最长 1 小时，旧值会与实时指标段矛盾）。

    失败返回 None，调用方降级为不注入（LLM 仍可用技术指标段分析）。
    """
    try:
        df = _closed_daily(symbol)
    except Exception as e:
        log.warning("抄底证据重算失败 %s: %s", symbol, e)
        return None
    st = kline_stats(symbol, df)
    if st is None:
        return None
    lines = [
        f"收盘数据截至 {str(df['date'].iloc[-1])[:10]}",
        f"近20个交易日累计跌幅 {st['drop_20d']:+.1f}%",
        f"连续 {st['consec_down']} 日未涨（平盘计跌）",
        f"近10个交易日仅 {st['up_days_10']} 日上涨",
        f"较MA20乖离 {st['bias_ma20']:+.1f}%",
        f"距近{min(len(df), 80)}日最高收盘回撤 {st['drawdown_80d']:+.1f}%",
        st["vol_note"],
    ]
    if st["zt_20d"] > 0:
        lines.append(f"近20日 {st['zt_20d']} 次收盘跌停（{'20cm' if _is_20cm(symbol) else '10cm'}涨跌幅限制）")
    return lines


def latest_analyses(symbols: list[str]) -> dict[str, dict]:
    """观察名单各股最近一次抄底评估（strategy_version='bottom'），供页面徽章。"""
    if not symbols:
        return {}
    ph = ",".join("?" * len(symbols))
    with get_db() as db:
        rows = db.execute(
            f"""SELECT symbol, id, decision, confidence, created_at FROM analyses
                WHERE strategy_version = 'bottom' AND symbol IN ({ph})
                  AND id IN (SELECT MAX(id) FROM analyses WHERE strategy_version = 'bottom' GROUP BY symbol)""",
            symbols,
        ).fetchall()
    return {r["symbol"]: dict(r) for r in rows}


def today_records(limit: int = 20) -> list[dict]:
    """今日抄底评估记录（仅本策略，不混入其他版本结论）。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT id, symbol, name, decision, confidence, summary, created_at
               FROM analyses WHERE strategy_version = 'bottom'
                 AND created_at >= date('now','localtime') ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
