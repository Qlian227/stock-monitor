"""抄底观察名单：全市场深跌股的「粘性名单」（状态机），供左侧分批抄底决策。

与 scanner.reversal（超跌反弹，要求当日已止跌）互补：本名单提前盯住仍在阴跌的深跌股，
并在它出现企稳迹象后继续跟踪——**进池后不因转涨而出池**，自动出池只认显式条件
（近20日跌幅收窄至 -8% 以内 = 涨离击球区），出池留档、重新深跌可复活。

旧版「clist 双源榜位粗筛 + 140 只富化」的每日快照已删除。2026-09-13 全市场审计实证其
两个结构性缺陷（本版即为此修复）：
① 覆盖漏洞：弱市下榜位饥饿漏选九成合格股（297 只合格仅显示 24，杰瑞股份 60日榜
   第 684 名根本轮不到拉K线）；预筛字段（5日/60日）也看不见「先涨后阴跌」型。
② 状态机断裂：入池必要条件「连续未涨≥3」与买入必要条件「初步止跌迹象」互斥，股票
   刚出现最该看的企稳信号就被踢出名单，出池后无任何跟踪（被超跌反弹档接住的比例
   实测 0/112），分析按钮随之失效。

数据链路：
- 全市场完美扫描（后台任务，约 3~6 分钟）：clist 全清单 → 逐只腾讯日K（带重试）→
  kline_stats → 状态机落库。零预筛盲区；调度器每交易日 17:00 自动跑，页面可手动触发。
- 页面加载心跳：对在池成员逐只拉最新日K流转状态（TTL 见 cache_ttl），让
  「阴跌中 → 已现止跌 → 收复MA20 → 出池」的迁移当天可见。

边界：只产生建议与提醒，不接券商、不下真单；评估结论不进模拟盘，由复盘 T+5 跟踪验证。
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from . import cache
from .db import dumps, get_db, loads, now, set_setting

log = logging.getLogger(__name__)

# 进池门槛（用户口径：近期大跌 + 很少涨；「连续跌」不再作为进池硬条件——
# 否则刚出现止跌信号的股票永远进不了名单，状态机在最需要盯的时刻失明。
# 连续未涨天数降级为状态推导：≥3=阴跌中，<3=已现止跌）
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
    """盘中 5 分钟；收盘后/休市日池子不变，拉长到 1 小时，减少对行情源的无效请求。"""
    from datetime import datetime

    from .trading_days import is_trade_date

    n = datetime.now()
    hm = n.hour * 100 + n.minute
    if n.weekday() >= 5 or not is_trade_date(n.strftime("%Y-%m-%d")):
        return 3600
    return 300 if 915 <= hm <= 1505 else 3600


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
    c = df["close"].tolist()
    n = len(c)

    consec = 0
    for i in range(n - 1, 0, -1):
        if c[i] <= c[i - 1]:
            consec += 1
        else:
            break
    up10 = sum(1 for i in range(n - 10, n) if c[i] > c[i - 1])
    zt_th = 19.8 if _is_20cm(symbol) else 9.8
    zt20 = sum(1 for i in range(n - 20, n) if (c[i] / c[i - 1] - 1) * 100 <= -zt_th)

    vols = df["volume"].tolist()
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
    return {**st, "price": c[-1], "pct_change": (c[-1] / c[-2] - 1) * 100}


def status_for(rec: dict) -> str:
    """最新统计 → 名单状态。出池优先级最高，其次收复MA20，再次已现止跌。"""
    if rec["drop_20d"] > EXIT_DROP20:
        return "exited"
    if rec["bias_ma20"] >= 0:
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
    return rec["drop_20d"] <= DROP20_MAX and rec["up_days_10"] <= UP10_MAX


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


def _apply_stats(db, symbol: str, name: str, rec: dict, seen: str, *,
                 industry: str | None = None) -> str:
    """单股状态机落库。返回 'offpool'（未进池）/ 'stayed_exited'（出池股未复活）/
    'entered'（新进池或复活）/ 在池成员的新状态。"""
    new = status_for(rec)
    row = db.execute("SELECT status FROM bottom_watchlist WHERE symbol = ?", (symbol,)).fetchone()
    if row is None or row["status"] == "exited":
        if not entry_ok(rec):
            return "stayed_exited" if row else "offpool"
        _save_stats(db, symbol, name, new, rec, seen, fresh=True, industry=industry)
        return "entered"
    _save_stats(db, symbol, name, new, rec, seen, fresh=False, industry=industry)
    return new


def _fetch_daily_retry(symbol: str, tries: int = 2, backoff: float = 0.4):
    """带重试的单股日K拉取。kline.py 已有双域名+整轮重试，这里再加任务级兜底。"""
    from .datasource import stock as ds

    last: Exception | None = None
    for attempt in range(tries):
        try:
            return ds.fetch_daily(symbol, bars=80)
        except Exception as e:
            last = e
            time.sleep(backoff * (attempt + 1))
    log.debug("日K拉取失败 %s: %s", symbol, last)
    return None


def refresh_members() -> dict:
    """页面心跳：在池成员逐只拉最新日K并流转状态（粘性名单的核心——迁移当天可见）。

    拉取失败的成员保留旧状态，不炸整轮。不进新股票（进池只走全市场扫描/手动加入）。
    """
    with get_db() as db:
        members = [dict(r) for r in
                   db.execute("SELECT symbol, name, status FROM bottom_watchlist WHERE status != 'exited'").fetchall()]
    if not members:
        return {"members": 0, "refreshed": 0, "failed": 0, "transitions": 0, "exited": 0}

    recs: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for m, df in zip(members, ex.map(lambda m: _fetch_daily_retry(m["symbol"]), members)):
            rec = _record(m["symbol"], df) if df is not None else None
            if rec is not None:
                recs[m["symbol"]] = rec

    counts = {"members": len(members), "refreshed": len(recs), "failed": len(members) - len(recs),
              "transitions": 0, "exited": 0}
    seen = now()
    with get_db() as db:
        for m in members:
            rec = recs.get(m["symbol"])
            if rec is None:
                continue  # 拉取失败保留旧状态
            new = _apply_stats(db, m["symbol"], m["name"], rec, seen)
            if new != m["status"]:
                counts["transitions"] += 1
                if new == "exited":
                    counts["exited"] += 1
    return counts


def full_scan() -> dict:
    """全市场完美扫描：全清单逐只日K → 状态机（进池/流转/出池/复活），零预筛盲区。

    供后台任务调用（约 3~6 分钟）；中途重启只丢任务进度，已落库部分有效。
    """
    from .scanner import _base_ok, _fetch_sorted, _normalize

    try:
        rows, total = _fetch_sorted("f3", 1, pages=60)
    except Exception as e:
        log.warning("抄底全市场扫描：清单拉取失败（%s），重试一轮", e)
        time.sleep(1.0)
        rows, total = _fetch_sorted("f3", 1, pages=60)  # 60页×100=6000 ≥ 全市场，中途失败整轮重拉
    universe: dict[str, dict] = {}
    for r in rows:
        c = _normalize(r)
        if c is None or not _base_ok(c):
            continue
        universe[c["symbol"]] = c
    log.info("抄底全市场扫描：清单 %d/%d 只，开始逐只拉日K", len(universe), total)

    recs: dict[str, dict] = {}
    no_stats: set[str] = set()  # K线拉到但不足 MIN_BARS（次新/退市清算），重试无意义
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sym, df in zip(sorted(universe), ex.map(lambda s: _fetch_daily_retry(s), sorted(universe))):
            rec = _record(sym, df) if df is not None else None
            if rec is not None:
                recs[sym] = rec
            elif df is not None:
                no_stats.add(sym)
    retry = [s for s in universe if s not in recs and s not in no_stats]
    if retry:
        log.info("抄底全市场扫描：第一轮失败 %d 只，重试", len(retry))
        with ThreadPoolExecutor(max_workers=2) as ex:
            for sym, df in zip(retry, ex.map(lambda s: _fetch_daily_retry(s, tries=3, backoff=0.8), retry)):
                rec = _record(sym, df) if df is not None else None
                if rec is not None:
                    recs[sym] = rec
    failed = [s for s in universe if s not in recs]
    log.info("抄底全市场扫描：K线完成 %d/%d（失败 %d），用时 %.0fs",
             len(recs), len(universe), len(failed), time.time() - t0)

    counts = {"universe": len(universe), "kline_ok": len(recs), "kline_failed": len(failed),
              "entered": 0, "transitions": 0, "exited": 0}
    seen = now()
    with get_db() as db:
        active = {r["symbol"]: r["status"] for r in
                  db.execute("SELECT symbol, status FROM bottom_watchlist WHERE status != 'exited'").fetchall()}
        for sym, rec in recs.items():
            c = universe[sym]
            res = _apply_stats(db, sym, c["name"], rec, seen, industry=c.get("industry"))
            if res == "entered":
                counts["entered"] += 1
            elif res not in ("offpool", "stayed_exited"):
                if res != active.get(sym):
                    counts["transitions"] += 1
                if res == "exited":
                    counts["exited"] += 1
    set_setting(FULL_SCAN_KEY, now())
    cache.invalidate("bottom:watch")  # 名单已变，让页面下次 GET 重新心跳，统计数字与新名单一致
    log.info("抄底全市场扫描完成: %s", counts)
    return counts


def watch_add(symbol: str, name: str) -> tuple[bool, str]:
    """手动点名加入观察：拉最新日K定状态。只需在深跌区（近20日跌幅≤-8%），不受进池三门槛限制。

    已出池股重新加入＝开启新观察周期。
    """
    from .datasource import stock as ds

    df = ds.fetch_daily(symbol, bars=80)
    rec = _record(symbol, df)
    if rec is None:
        return False, f"{symbol} 日K不足 {MIN_BARS} 根（次新股或数据缺失），无法评估"
    new = status_for(rec)
    if new == "exited":
        return False, f"{name} 近20日跌幅 {rec['drop_20d']:+.1f}%，不在深跌区（需 ≤ {EXIT_DROP20:.0f}% 才进观察）"
    seen = now()
    with get_db() as db:
        row = db.execute("SELECT status FROM bottom_watchlist WHERE symbol = ?", (symbol,)).fetchone()
        fresh = row is None or row["status"] == "exited"
        _save_stats(db, symbol, name, new, rec, seen, fresh=fresh)
    cache.invalidate("bottom:watch")
    verb = "已加入观察" if fresh else "观察已更新"
    return True, f"{name} {verb}（状态：{STATUS_LABEL[new]}）"


# watch_rows 摊平 stats 时的兜底默认值：一行脏数据不应炸整页（正常写入路径总是全键）
_ROW_DEFAULTS = {"price": None, "pct_change": 0.0, "drop_5d": 0.0, "drop_20d": 0.0,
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
        st = loads(r.pop("stats")) or {}
        out.append({**_ROW_DEFAULTS, **r, **st})
    out.sort(key=lambda r: (STATUS_ORDER.get(r["status"], 9), r.get("drop_20d") or 0.0))
    return out


def exited_count() -> int:
    with get_db() as db:
        return db.execute("SELECT COUNT(*) AS n FROM bottom_watchlist WHERE status = 'exited'").fetchone()["n"]


# ---- 板块信息：名单行业标注（全市场扫描 clist f100 落库）+ 行业板块近期走势弹窗 ----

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

    官方板块指数K线源（push2his）在本网络整段不可达（见 datasource/board.py docstring），
    改用腾讯成分股日K合成。日期错位/停牌/次新的候选剔除，至少 3 只才合成；
    与官方板块指数口径有偏差，只作方向参考。
    """
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    from .datasource import board, stock as ds

    cands = board.board_constituents(code, n=12)

    def _fetch(item: dict) -> dict | None:
        try:
            df = ds.fetch_daily(item["code"], bars=80)
            return {"dates": [str(d) for d in df["date"].tolist()],
                    "closes": df["close"].tolist()}
        except Exception:
            return None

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
    from .datasource import stock as ds

    try:
        df = ds.fetch_daily(symbol, bars=80)
    except Exception as e:
        log.warning("抄底证据重算失败 %s: %s", symbol, e)
        return None
    st = kline_stats(symbol, df)
    if st is None:
        return None
    lines = [
        f"近20个交易日累计跌幅 {st['drop_20d']:+.1f}%",
        f"连续 {st['consec_down']} 日未涨（平盘计跌）",
        f"近10个交易日仅 {st['up_days_10']} 日上涨",
        f"较MA20乖离 {st['bias_ma20']:+.1f}%",
        f"距近80日最高收盘回撤 {st['drawdown_80d']:+.1f}%",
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
