"""页面内提醒中心（DECISION-15/B2；D3 拍板=仅页面内提醒，不建外部推送通道）。

确认清单原案的新文件 notify.py（webhook 配置+外推）随 D3 拍板调整：外部通道不做，
存储+轮询接口+异常信号判定合一为本模块，提醒统一进看板顶部「提醒区」渲染
（做T触发沿用 intraday_events 表，持仓警报/异常信号入本模块的 alerts 表）。

三类提醒与防刷屏（用户红线：误报刷屏零容忍）：
- 持仓警报（kind=stop_near/stop_exit）：止损盯价产生（paper.engine.check_stops），
  临近每持仓每日至多 1 条（dedup_key 含日期）、平仓每笔至多 1 条（dedup_key 含 trade id）；
- 异常信号（kind=anomaly）：复盘评估完成后检查，同信号 7 天冷却期不重发
  （settings 键 anomaly_alert_at 存 {kind: 最近提醒日期}），数据不足静默：
  ① 命中率下滑：策略版本 buy T+5 命中率较前一周下滑 ≥10pp（口径同复盘页 hit_rate_t5；
    每周 buy+T+5 样本 <3 条静默——v1 现状 buy 极少，常态静默，v2 试跑 buy 增多后才有意义）；
  ② 连续跑输：模拟盘净值连续 5 个交易日跑输沪深300（净值快照由日循环尾部写入
    equity_curve；快照不足 6 天静默、快照日期与指数日K未对齐静默防误报）。
"""
import json
import logging
from datetime import datetime, timedelta

from .db import get_db, get_setting, loads, now, set_setting, today

log = logging.getLogger(__name__)

KIND_LABEL = {
    "stop_near": "持仓警报·临近止损",
    "stop_exit": "持仓警报·已止损平仓",
    "anomaly": "异常信号",
}

# —— 异常信号阈值（DECISION-15，宁紧勿松） ——
HIT_DROP_PP = 10.0        # 信号①：命中率周环比下滑阈值（百分点）
MIN_WEEKLY_SAMPLES = 3    # 信号①：每周 buy+T+5 样本下限，不足静默
UNDERPERF_DAYS = 5        # 信号②：净值连续跑输沪深300 的交易日数
ALERT_COOLDOWN_DAYS = 7   # 同类异常信号重发冷却（天数）
_COOLDOWN_KEY = "anomaly_alert_at"


def record_alert(kind: str, title: str, text: str = "", symbol: str | None = None,
                 dedup_key: str | None = None) -> bool:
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


def record_equity_snapshot(equity: float | None = None) -> bool:
    """记录当日净值快照（日循环尾部调用，供「连续跑输沪深300」判定）。

    equity 缺省取模拟盘总权益（现金+持仓市值）。同日重复执行覆盖（补跑/手动再跑
    以最后一次为准），幂等。
    """
    if equity is None:
        from .paper import engine

        equity = engine.account_summary().get("equity") or 0.0
    try:
        with get_db() as db:
            db.execute(
                """INSERT INTO equity_curve (date, equity, created_at) VALUES (?, ?, ?)
                   ON CONFLICT(date) DO UPDATE SET equity = excluded.equity,
                                                    created_at = excluded.created_at""",
                (today(), round(float(equity), 2), now()),
            )
        return True
    except Exception as e:
        log.warning("净值快照写入失败（不影响主流程）: %s", e)
        return False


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
    """信号①：策略版本 buy T+5 命中率较前一周下滑 ≥ HIT_DROP_PP 个百分点。

    口径同复盘页 hit_rate_t5（buy 且 t5_pct>0 占比）；本周=最近 7 天、前一周=再前 7 天
    （按 analyses.created_at）。任一周样本 < MIN_WEEKLY_SAMPLES 静默；mock 版本剔除
    （口径同 DECISION-1）。返回触发信号的人话描述列表。
    """
    tday = today_str or today()
    base = datetime.strptime(tday, "%Y-%m-%d")

    def d_ago(n: int) -> str:
        return (base - timedelta(days=n)).strftime("%Y-%m-%d")

    out: list[str] = []
    with get_db() as db:
        versions = [r["strategy_version"] for r in db.execute(
            "SELECT DISTINCT strategy_version FROM analyses WHERE strategy_version != 'mock'"
        ).fetchall()]

        def week_hit(version: str, lo: str, hi: str | None) -> tuple[int, float | None]:
            sql = ("""SELECT COUNT(*) AS n, AVG(o.t5_pct > 0) AS hit
                      FROM analyses a JOIN decision_outcomes o ON o.analysis_id = a.id
                      WHERE a.strategy_version = ? AND a.decision = 'buy'
                        AND o.t5_pct IS NOT NULL AND substr(a.created_at, 1, 10) >= ?""")
            args: list = [version, lo]
            if hi is not None:
                sql += " AND substr(a.created_at, 1, 10) < ?"
                args.append(hi)
            row = db.execute(sql, args).fetchone()
            return (row["n"] or 0), row["hit"]

        for v in versions:
            n_prev, hit_prev = week_hit(v, d_ago(13), d_ago(6))
            n_now, hit_now = week_hit(v, d_ago(6), None)
            if n_prev < MIN_WEEKLY_SAMPLES or n_now < MIN_WEEKLY_SAMPLES:
                continue  # 数据不足静默（宁缺毋滥：不拿 2 条样本吓用户）
            drop_pp = (hit_prev - hit_now) * 100
            if drop_pp >= HIT_DROP_PP:
                out.append(f"策略 {v} buy 命中率较前一周下滑 {drop_pp:.0f} 个百分点"
                           f"（{hit_prev * 100:.0f}% → {hit_now * 100:.0f}%，"
                           f"样本 前 {n_prev} / 本 {n_now} 条）")
    return out


def check_underperform() -> list[str]:
    """信号②：模拟盘净值连续 UNDERPERF_DAYS 个交易日跑输沪深300。

    净值快照（equity_curve）由日循环尾部写入；快照不足 6 个（跑输天数+1 个起点）静默；
    快照日期必须与指数日K最后若干根完全对齐（缺跑/日历异常/当日K未出即静默防误报）。
    """
    try:
        with get_db() as db:
            rows = [dict(r) for r in db.execute(
                "SELECT date, equity FROM equity_curve ORDER BY date DESC LIMIT ?",
                (UNDERPERF_DAYS + 1,),
            ).fetchall()]
        if len(rows) < UNDERPERF_DAYS + 1:
            return []  # 快照不足：上线初期常态静默
        rows.reverse()  # 升序：rows[0] 为起点
        from .datasource import kline

        idx = kline.fetch_kline("sh000300", bars=140, fq="")
        dates = [r["date"] for r in rows]
        idx = idx[idx["date"].isin(dates)].reset_index(drop=True)
        if len(idx) != len(rows) or list(idx["date"]) != dates:
            return []  # 快照与指数日K未对齐：静默防误报
        for i in range(1, len(rows)):
            if not rows[i - 1]["equity"]:
                return []
            r_eq = rows[i]["equity"] / rows[i - 1]["equity"] - 1
            r_idx = float(idx["close"].iloc[i]) / float(idx["close"].iloc[i - 1]) - 1
            if r_eq >= r_idx:
                return []  # 有一天没跑输即不成立（连续口径）
        return [f"模拟盘净值连续 {UNDERPERF_DAYS} 个交易日跑输沪深300"
                f"（{'、'.join(dates[1:])}），策略可能不适应当前行情"]
    except Exception as e:
        log.warning("净值跑输检查失败（静默跳过）: %s", e)
        return []


def run_anomaly_checks() -> list[str]:
    """复盘评估完成后跑全部异常信号（DECISION-15）：触发即入提醒区，冷却期内不重发。

    返回本轮实际发出的信号描述（供日循环 results / 手动评估文案）。
    """
    tday = today()
    fired = ([("hit_drop", t) for t in check_hit_rate_drop(tday)]
             + [("underperf", t) for t in check_underperform()])
    out: list[str] = []
    for kind, text in fired:
        if not _cooldown_ok(kind, tday):
            continue
        record_alert(kind="anomaly", dedup_key=f"anomaly:{kind}:{tday}",
                     title=KIND_LABEL["anomaly"], text=text)
        _mark_alerted(kind, tday)
        out.append(text)
    return out
