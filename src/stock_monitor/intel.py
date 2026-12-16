"""公告、财务与个人订阅。所有版本和费用授权限当前账户；不向公共缓存写自选或持仓。"""

import logging
import re
from datetime import datetime, timedelta

from . import db, intel_facts, jobs, monitor, portfolio
from .datasource import disclosure
from .portfolio import stamp

log = logging.getLogger(__name__)
SYMBOL = r"(?:00|30|60|68)[0-9]{4}"
STAGES = {
    "watch": "首次观察",
    "confirmed": "条件复核通过",
    "invalid": "失效",
    "expired": "过期",
    "notice": "新公告",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS intel_drivers(
 id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, recorded TEXT NOT NULL, day TEXT NOT NULL,
 label TEXT NOT NULL, amount REAL NOT NULL, unit TEXT NOT NULL, source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS intel_driver_by_symbol ON intel_drivers(symbol,recorded);
CREATE TABLE IF NOT EXISTS intel_documents (
 id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, doc TEXT NOT NULL, first_seen TEXT NOT NULL,
 visible TEXT NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS intel_lookup ON intel_documents(symbol,visible,doc);
CREATE INDEX IF NOT EXISTS intel_versions ON intel_documents(doc,id);
CREATE TABLE IF NOT EXISTS intel_checks(
 symbol TEXT NOT NULL, checked_at TEXT NOT NULL, source TEXT NOT NULL, PRIMARY KEY(symbol,checked_at)
);
CREATE TABLE IF NOT EXISTS intel_queue(
 symbol TEXT PRIMARY KEY, requested TEXT NOT NULL, last_try TEXT DEFAULT '', last_ok TEXT DEFAULT '',
 quality_at TEXT DEFAULT '', status TEXT DEFAULT '', priority INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS intel_inbox (
 id INTEGER PRIMARY KEY, event_id TEXT UNIQUE, symbol TEXT NOT NULL, industry TEXT, kind TEXT,
 stage TEXT NOT NULL, risk INTEGER NOT NULL, created TEXT NOT NULL, data TEXT NOT NULL,
 muted TEXT NOT NULL DEFAULT '', seen INTEGER DEFAULT 0, verdict TEXT DEFAULT '', note TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS intel_cooling ON intel_inbox(symbol,kind,stage,created);
CREATE INDEX IF NOT EXISTS intel_group ON intel_inbox(industry,stage,created);
CREATE TABLE IF NOT EXISTS intel_runs(
 event_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, started TEXT NOT NULL, state TEXT NOT NULL,
 analysis_id INTEGER, UNIQUE(symbol,started)
);
"""
DEFAULT = dict(
    scope="held",
    symbols=[],
    industries=[],
    stages=[s for s in STAGES if s != "expired"],
    cooldown=30,
    cap=2,
    daily=0,
    enabled_at="",
    paid_at="",
)


def now_cn():
    return datetime.now(monitor.CN)


def policy():
    return {**DEFAULT, **(db.loads(db.get_setting("intel_policy")) or {})}


def configure(settings):
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT value FROM settings WHERE key='intel_policy'").fetchone()
        updated = {**DEFAULT, **(db.loads(row["value"]) if row else {}), **settings}
        when = stamp(now_cn())
        if settings.keys() & {"scope", "symbols", "industries", "stages"}:
            updated["enabled_at"] = when
        if updated["scope"] == "off":
            updated.update(daily=0, paid_at="")
        elif "daily" in settings:
            updated["paid_at"] = when if settings["daily"] else ""
        conn.execute(
            """INSERT INTO settings(key,value,updated_at) VALUES('intel_policy',?,?)
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at""",
            (db.dumps(updated), when),
        )


def _documents(symbol=None, asof=None, facts=False):
    asof = asof or stamp(now_cn())
    query = "SELECT * FROM intel_documents WHERE visible<=? AND (doc LIKE 'facts:%')=?"
    args = [asof, int(facts)]
    if symbol:
        query += " AND symbol=?"
        args.append(symbol)
    with db.get_db() as conn:
        rows = conn.execute(query + " ORDER BY id DESC", args)
        docs = {}
        for row in rows:
            if row["doc"] not in docs:
                docs[row["doc"]] = dict(
                    db.loads(row["data"]), first_seen=row["first_seen"], visible=row["visible"]
                )
    return sorted(
        docs.values(), key=lambda d: (d.get("day", ""), d.get("published", ""), d["visible"]), reverse=True
    )


def timeline(symbol=None, asof=None):
    return [r for r in _documents(symbol, asof) if r["kind"] != "其他公告"]


def coverage():
    with db.get_db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM intel_checks ORDER BY checked_at DESC")]


def record(symbol, documents, source, asof, facts=None):
    """正文后补时另存新版本，失败不覆盖旧版本，也不借更早发布日期回写历史。"""
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if source:
            conn.execute("INSERT OR IGNORE INTO intel_checks VALUES(?,?,?)", (symbol, asof, source))
        for item in documents + ([facts] if facts else []):
            key = "facts:" + symbol if item is facts else item["key"]
            if (
                item.get("symbol", symbol) != symbol
                or item.get("published", "") > asof
                or item.get("day", "") > asof[:10]
            ):
                continue
            old = conn.execute(
                "SELECT * FROM intel_documents WHERE doc=? ORDER BY id DESC LIMIT 1", (key,)
            ).fetchone()
            if old:
                if old["visible"] > asof:
                    continue
                prev = db.loads(old["data"])
                if item is not facts:
                    item = {**prev, **{k: v for k, v in item.items() if v or k not in prev}}
                    if prev["url"].startswith("https://static.cninfo.com.cn/"):
                        item["url"] = prev["url"]
                if item == prev:
                    continue
            conn.execute(
                "INSERT INTO intel_documents(symbol,doc,first_seen,visible,data) VALUES(?,?,?,?,?)",
                (symbol, key, old["first_seen"] if old else asof, asof, db.dumps(item)),
            )


def evidence(symbol, asof=None):
    cutoff = asof or stamp(now_cn())
    oldest = (datetime.fromisoformat(cutoff).date() - timedelta(days=90)).isoformat()
    docs = [r for r in _documents(symbol, cutoff) if r["day"] >= oldest]
    values = _documents(symbol, cutoff, facts=True)
    facts = values[0] if values else {}
    with db.get_db() as conn:
        checked = conn.execute(
            "SELECT * FROM intel_checks WHERE symbol=? AND checked_at<=? ORDER BY checked_at DESC LIMIT 1",
            (symbol, cutoff),
        ).fetchone()
    end = datetime.fromisoformat(cutoff)
    counts = {}
    for n in (1, 3, 7):
        since = stamp(end - timedelta(days=n))
        counts[n] = (
            sum(since <= r["published"] <= cutoff for r in docs if r["published"])
            if checked and (not docs or any(d["published"] for d in docs))
            else None
        )
    return dict(docs=docs, facts=facts, counts=counts, checked=dict(checked) if checked else None, cutoff=cutoff)


def context(symbol):
    data = evidence(symbol)
    lines = []
    if data["checked"]:
        lines.append(
            f"截至 {data['cutoff']}（最近核对 {data['checked']['checked_at']}），公告样本按已知发布时间统计，近 24 小时、3 日、7 日各 "
            + "、".join(("未知" if n is None else str(n) for n in data["counts"].values()))
            + " 篇，缺发布时间的不计。"
        )
        for r in [r for r in data["docs"] if r["kind"] != "其他公告"][:4]:
            text = f"{r['day']} {r['kind']} · {r['title']}（首次采到 {r['first_seen']}）"
            details = r.get("details", {})
            lines.append(
                text
                + " ".join(
                    details[k] for k in ("amount_quote", "shares_quote", "period", "warning") if k in details
                )
            )
    facts = data["facts"]
    if facts:
        lines.append("东财财报与交易资料，采到时间 " + facts["visible"])
        lines.extend(facts["lines"] + facts["warnings"])
        driver = intel_facts.chain(facts["industry"])
        lines.append(f"待核对而非既成事实：{driver['up']}；{driver['down']}。缺项：" + "、".join(facts["missing"]))
    for r in indicators(symbol, data["cutoff"])[:4]:
        lines.append(f"个人补录，待独立核对 · {r['day']} {r['label']} {r['amount']:g} {r['unit']}")
    return lines


def _refresh(symbol, quality):
    try:
        known = {r["key"] for r in _documents(symbol) if r.get("body_checked")}
        rows, source = disclosure.fetch(symbol, known)
    except Exception as exc:
        rows, source = [], ""
        log.info("公告暂缺 %s", type(exc).__name__)
    now = stamp(now_cn())
    if source:
        record(symbol, rows, source, now)
    facts = None
    if quality:
        try:
            result = intel_facts.fetch(symbol)
            if result["lines"]:
                facts = result
                record(symbol, [], "", stamp(now_cn()), facts)
        except Exception as exc:
            log.info("财务暂缺 %s", type(exc).__name__)
    status = f"{source} · 近 90 天样本 {len(rows)} 篇" if source else "公告暂缺，保留历史资料"
    if quality:
        status += " · " + ("公司资料已核对" if facts else "公司资料暂缺")
    with db.get_db() as conn:
        conn.execute(
            """UPDATE intel_queue SET status=?, last_ok=CASE WHEN ? THEN ? ELSE last_ok END,
                     quality_at=CASE WHEN ? THEN ? ELSE quality_at END WHERE symbol=?""",
            (status, bool(source), now, bool(facts), now, symbol),
        )
    return status


def _release(symbol, claim, message):
    with db.get_db() as conn:
        conn.execute(
            """UPDATE intel_queue SET status=?,last_try='',priority=max(priority,1)
                         WHERE symbol=? AND last_try=? AND status='核对中'""",
            (message, symbol, claim),
        )


def _run_refresh(symbol, quality, claim):
    try:
        return _refresh(symbol, quality)
    finally:
        # 成功时 _refresh 已将状态改为核对结果。异常或任务中止则立即释放。
        _release(symbol, claim, "任务中断，可重试")


def schedule(symbols, manual=False, *, feedback=None):
    """每账户至多四个已提交或待提交的任务。事务内先占位，再提交给任务池。"""

    def finish(n, message):
        if feedback is not None:
            feedback.append(message)
        return n

    now = now_cn()
    claim = stamp(now)
    requested = [s for s in symbols if re.fullmatch(SYMBOL, s)]
    if manual and len(requested) != 1:
        return finish(0, "请指定一只沪深股票")
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute("SELECT symbol,last_try FROM intel_queue WHERE status='核对中'").fetchall()
        active = set()
        for r in pending:
            if r["last_try"] > stamp(now - timedelta(minutes=8)) or jobs.find_running("证据核对:" + r["symbol"]):
                active.add(r["symbol"])
            else:
                conn.execute(
                    """UPDATE intel_queue SET status='上次任务中断，可重试',last_try='',priority=max(priority,1)
                                WHERE symbol=?""",
                    (r["symbol"],),
                )
        if manual:
            symbol = requested[0]
            if symbol in active or jobs.find_running("证据核对:" + symbol):
                return finish(0, "该股正在核对或排队，请等待完成")
            last = conn.execute("SELECT last_try FROM intel_queue WHERE symbol=?", (symbol,)).fetchone()
            if last and last[0] > stamp(now - timedelta(minutes=3)):
                until = datetime.fromisoformat(last[0]) + timedelta(minutes=3)
                return finish(0, f"手动核对冷却中，可于 {until:%H:%M:%S} 重试")
            if len(active) >= 4:
                return finish(0, "已有 4 个核对任务，待任务完成后再试")
        conn.executemany(
            """INSERT INTO intel_queue(symbol,requested,priority) VALUES(?,?,?)
           ON CONFLICT(symbol) DO UPDATE SET requested=excluded.requested,priority=max(priority,excluded.priority)""",
            [(s, claim, symbols[s]) for s in requested],
        )
        if manual:
            rows = conn.execute("SELECT * FROM intel_queue WHERE symbol=?", (requested[0],)).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM intel_queue WHERE requested>=? AND last_try<=? AND status!='核对中'
                AND (priority>0 OR status='') ORDER BY priority DESC,last_try ASC,symbol LIMIT ?""",
                (
                    stamp(now - timedelta(hours=2)),
                    stamp(now - timedelta(minutes=30)),
                    max(0, min(2, 4 - len(active))),
                ),
            ).fetchall()
        for row in rows:
            conn.execute(
                "UPDATE intel_queue SET last_try=?,status='核对中',priority=0 WHERE symbol=?",
                (claim, row["symbol"]),
            )
    accepted = 0
    for row in rows:
        symbol = row["symbol"]
        quality = manual or row["quality_at"] < stamp(now - timedelta(hours=12))
        try:
            task = jobs.submit(
                "证据核对:" + symbol, lambda s=symbol, q=quality: _run_refresh(s, q, claim), resources=("intel",)
            )
        except Exception as exc:
            log.warning("证据任务未提交 %s", type(exc).__name__)
            task = None
        if task:
            accepted += 1
        else:
            _release(symbol, claim, "未成功提交，可重试")
    return finish(accepted, "已提交公开资料核对，完成后刷新查看" if accepted else "未成功提交，请稍后重试")


def subscribed(cfg, symbol, industry, watch):
    scope = cfg["scope"]
    return (
        scope == "all"
        or scope == "watch"
        and symbol in watch
        or scope == "held"
        and watch.get(symbol, {}).get("held")
        or scope == "custom"
        and (symbol in cfg["symbols"] or industry in cfg["industries"])
    )


def ingest(events, watch, cfg, now):
    """持仓实质风险优先，切源重建的同类盘中风险短时合并。终态仅关闭已经跟踪的轮次。"""
    created = stamp(now)
    day = created[:10]
    sent = []
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for e in sorted(events, key=lambda x: (not x.get("risk"), x.get("stage") != "confirmed")):
            s, industry, stage = e["symbol"], e.get("industry") or "", e["stage"]
            if not re.fullmatch(SYMBOL, s) or stage not in STAGES or e["asof"] > created or e["day"] != day:
                continue
            if conn.execute("SELECT 1 FROM intel_inbox WHERE event_id=?", (e["event_id"],)).fetchone():
                continue
            episode = e.get("episode")
            terminal = episode and stage in {"invalid", "expired"}
            opted = stage in cfg["stages"] and subscribed(cfg, s, industry, watch)
            muted = ""
            if terminal:
                # 终态描述原轮次结束，不代表发生新的持仓风险。未跟踪过该轮就只留在公共历史里。
                starts = conn.execute(
                    """SELECT muted FROM intel_inbox WHERE symbol=? AND kind=?
                    AND event_id IN (?,?)""",
                    (s, e["kind"], episode + ":watch", episode + ":confirmed"),
                ).fetchall()
                if not starts:
                    continue
                if not opted or not any(not r["muted"] for r in starts):
                    muted = "仅归档"
                e = dict(e, risk=False)
            risk = bool(e.get("risk"))
            held = watch.get(s, {}).get("held")
            if not terminal and not (held and risk) and not opted:
                continue
            if episode and stage in {"watch", "confirmed"}:
                if e.get("expires_at") and e["expires_at"] <= created:
                    continue
                if conn.execute(
                    "SELECT 1 FROM intel_inbox WHERE event_id IN (?,?)",
                    (episode + ":invalid", episode + ":expired"),
                ).fetchone():
                    continue
            if stage in {"watch", "confirmed"} and (not risk or episode):
                minutes = min(cfg["cooldown"], 5) if risk else cfg["cooldown"]
                since = stamp(now - timedelta(minutes=minutes))
                prior = conn.execute(
                    """SELECT id FROM intel_inbox WHERE symbol=? AND kind=? AND stage=?
                    AND created>? AND muted='' AND risk=? ORDER BY id DESC LIMIT 1""",
                    (s, e["kind"], stage, since, risk),
                ).fetchone()
                if prior:
                    muted = "风险冷却合并" if risk else "冷却合并"
                    if risk:
                        e = dict(e, merged_into=prior["id"])
                elif not risk and industry:
                    reps = {
                        r[0]
                        for r in conn.execute(
                            """SELECT DISTINCT symbol FROM intel_inbox WHERE
                        industry=? AND stage=? AND created>=? AND risk=0 AND muted=''""",
                            (industry, stage, day),
                        )
                    }
                    if len(reps) >= cfg["cap"] and s not in reps:
                        muted = "同行合并"
            refs = conn.execute(
                """SELECT max(id) FROM intel_documents WHERE symbol=? AND visible<=?
                                 GROUP BY doc ORDER BY max(id) DESC LIMIT 90""",
                (s, created),
            ).fetchall()
            drivers = conn.execute(
                """SELECT * FROM intel_drivers WHERE symbol=? AND recorded<=?
                                 ORDER BY id DESC LIMIT 5""",
                (s, created),
            ).fetchall()
            snap = dict(e, drivers=[dict(r) for r in drivers], refs=[r[0] for r in refs], observed=created)
            conn.execute(
                """INSERT INTO intel_inbox(event_id,symbol,industry,kind,stage,risk,created,data,muted)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (e["event_id"], s, industry, e["kind"], stage, risk, created, db.dumps(snap), muted),
            )
            if not muted:
                sent.append(snap)
    return sent


def snapshots():
    from . import radar, tape

    values = []
    for getter in (radar.latest, tape.latest):
        try:
            values.append(getter() or {})
        except Exception as exc:
            log.info("雷达资料缺失 %s", type(exc).__name__)
            values.append({})
    return values


def _eligible(event, cfg, watch, now):
    """持仓风险可以保留站内记录，但不能因此获得费用授权。"""
    return (
        cfg["daily"] > 0
        and cfg["paid_at"]
        and cfg["scope"] != "off"
        and event["stage"] in {"confirmed", "notice"}
        and event["stage"] in cfg["stages"]
        and subscribed(cfg, event["symbol"], event.get("industry"), watch)
        and event["observed"] > max(cfg["paid_at"], cfg["enabled_at"])
        and stamp(now - timedelta(minutes=30)) <= event["observed"] <= stamp(now)
        and event["day"] == stamp(now)[:10]
    )


def _active(event, now, daily, live):
    """复核实时源中的本轮状态。某阶段未订阅、未入个人收件箱也不得据此推断仍有效。"""
    key, s, day = event["event_id"], event["symbol"], now.date().isoformat()
    if event["stage"] == "notice":
        return any(
            "notice:" + doc["key"] == key and doc["day"] == day and doc["first_seen"] == event["asof"]
            for doc in timeline(s, stamp(now))
        )

    def present(report):
        return any(
            r["event_id"] == key
            and r["symbol"] == s
            and r["day"] == day
            and r["stage"] == "confirmed"
            and r["source"] == event["source"]
            and r["asof"] <= stamp(now)
            and (not r.get("expires_at") or r["expires_at"] > stamp(now))
            for r in report.get("events", [])
        )

    if key.startswith("close:"):
        return (
            now.hour >= 15
            and daily.get("state") == "ready"
            and daily.get("day") == day
            and key == f"close:{day}:{s}"
            and present(daily)
        )
    q = live.get("market", {}).get(s, {})
    return (
        event.get("episode")
        and key == event["episode"] + ":confirmed"
        and live.get("state") in {"warming", "ready"}
        and live.get("day") == day
        and live.get("source") == event["source"] == q.get("source")
        and monitor.is_fresh(q, now)
        and now.timestamp() - q["quote_time"] <= 100
        and event.get("expires_at", "") > stamp(now)
        and present(live)
    )


def can_continue(symbol, key):
    """分析子进程在每轮实际模型请求前验证预留名额、授权及原始事件。"""
    with db.get_db() as conn:
        row = conn.execute(
            """SELECT i.data FROM intel_runs r JOIN intel_inbox i ON r.event_id=i.event_id
                     WHERE r.symbol=? AND i.symbol=? AND r.event_id=? AND r.state='核对中' AND i.muted=''""",
            (symbol, symbol, key),
        ).fetchone()
    if not row:
        return False
    event = db.loads(row["data"])
    daily, live = snapshots() if event["stage"] != "notice" else ({}, {})
    clock = now_cn()
    return bool(_active(event, clock, daily, live) and _eligible(event, policy(), portfolio.watchlist(), clock))


def _auto(event):
    """费用授权在拿到模型池以后再次读取。每股每天最多一次，失败也占预算。"""
    from . import analyzer

    symbol, key = event["symbol"], event["event_id"]
    if not analyzer.llm_config()["api_key"] or not jobs.try_acquire_symbol(symbol, "证据跟踪"):
        return "未配置模型或同股分析中"
    try:
        if not _eligible(event, policy(), portfolio.watchlist(), now_cn()):
            return "未授权或事件过期"
        daily, live = snapshots() if event["stage"] != "notice" else ({}, {})
        clock = now_cn()
        now = stamp(clock)
        if not _active(event, clock, daily, live):
            return "来源已失效或证据过期"
        with db.get_db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cfg = policy()
            if not _eligible(event, cfg, portfolio.watchlist(), now_cn()):
                return "未授权或事件过期"
            row = conn.execute(
                """SELECT i.data FROM intel_inbox i JOIN intel_queue q ON q.symbol=i.symbol
                 WHERE i.event_id=? AND i.symbol=? AND i.muted='' AND q.status!='核对中' AND q.last_ok BETWEEN ? AND ?""",
                (key, symbol, stamp(clock - timedelta(minutes=30)), now),
            ).fetchone()
            if not row or db.loads(row["data"]) != event:
                return "缺少本账户已核对事件"
            used = conn.execute("SELECT symbol FROM intel_runs WHERE started>=?", (now[:10],)).fetchall()
            if len(used) >= cfg["daily"] or any(r["symbol"] == symbol for r in used):
                return "已达本日上限"
            if conn.execute(
                """SELECT 1 FROM analyses WHERE symbol=? AND source='live' AND strategy_version!='mock'
                            AND created_at>=?""",
                (symbol, event["observed"]),
            ).fetchone():
                return "已有更新的人工研究"
            if (
                event.get("episode")
                and conn.execute(
                    "SELECT 1 FROM intel_inbox WHERE event_id IN (?,?)",
                    (event["episode"] + ":invalid", event["episode"] + ":expired"),
                ).fetchone()
            ):
                return "该轮异动已结束"
            if not conn.execute(
                "INSERT OR IGNORE INTO intel_runs VALUES(?,?,?,'核对中',NULL)", (key, symbol, now)
            ).rowcount:
                return "已研究"
        status, aid = "失败或中断", None
        try:
            result = analyzer.analyze(
                symbol, intel_event=key, extra_evidence=[f"{event['asof']} {event['label']}，{event['reason']}"]
            )
            status, aid = "已完成", result["id"]
            return f"{symbol} 研究已完成"
        finally:
            with db.get_db() as conn:
                conn.execute("UPDATE intel_runs SET state=?,analysis_id=? WHERE event_id=?", (status, aid, key))
    finally:
        jobs.release_symbol(symbol, "证据跟踪")


def _pending(now, cfg, daily, live):
    if not cfg["daily"] or not cfg["paid_at"] or cfg["scope"] == "off":
        return
    with db.get_db() as conn:
        if (
            conn.execute("SELECT COUNT(*) FROM intel_runs WHERE started>=?", (stamp(now)[:10],)).fetchone()[0]
            >= cfg["daily"]
        ):
            return
        rows = conn.execute(
            """SELECT i.data FROM intel_inbox i JOIN intel_queue q ON q.symbol=i.symbol
            WHERE i.created>? AND i.muted='' AND i.stage IN ('confirmed','notice')
            AND q.last_ok>=? AND q.status!='核对中' AND i.symbol NOT IN (SELECT symbol FROM intel_runs WHERE started>=?)
            ORDER BY i.risk DESC,i.id DESC LIMIT 20""",
            (
                max(cfg["paid_at"], cfg["enabled_at"], stamp(now - timedelta(minutes=30))),
                stamp(now - timedelta(minutes=30)),
                stamp(now)[:10],
            ),
        )
        watch = portfolio.watchlist()
        for row in rows:
            event = db.loads(row["data"])
            if not _eligible(event, cfg, watch, now) or not _active(event, now, daily, live):
                continue
            if conn.execute(
                """SELECT 1 FROM analyses WHERE symbol=? AND source='live' AND strategy_version!='mock'
                      AND created_at>=?""",
                (event["symbol"], event["observed"]),
            ).fetchone():
                continue
            jobs.submit("证据自动研究", lambda e=event: _auto(e), resources=("llm",))
            break


def tick():
    """每账户调度。行情只从本地读取，公告与财务仅限个人关注或精选事件，模型默认关闭。"""
    now = now_cn()
    today = now.date().isoformat()
    watch, plans, cfg = portfolio.watchlist(), portfolio.plans(), policy()
    daily, live = snapshots()
    events = portfolio.check(watch, plans, daily, live, now)
    if daily.get("day") == today and daily.get("state") == "ready" and now.hour >= 15:
        events.extend(daily.get("events", []))
    if live.get("day") == today and live.get("state") in {"warming", "ready"}:
        events.extend(
            e for e in live.get("events", []) if not e.get("expires_at") or e["expires_at"] >= stamp(now)
        )
    if now.weekday() < 5 and 9 <= now.hour <= 16:
        from . import tape

        try:
            events.extend(
                e
                for e in tape.events(limit=2500)
                if e["day"] == today
                and e["stage"] in {"invalid", "expired"}
                and e.get("observed_at", e["asof"]) >= stamp(now - timedelta(minutes=10))
            )
        except Exception as exc:
            log.info("盘中阶段暂缺 %s", type(exc).__name__)
    quotes = daily.get("quotes") or {}
    with db.get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM intel_documents WHERE first_seen>=? AND visible<=?
            AND id IN (SELECT max(id) FROM intel_documents WHERE first_seen>=? GROUP BY doc)""",
            (stamp(now - timedelta(days=1)), stamp(now), stamp(now - timedelta(days=1))),
        ).fetchall()
    for row in rows:
        item = db.loads(row["data"])
        if (
            not item.get("kind")
            or item["kind"] == "其他公告"
            or item["day"] < (now.date() - timedelta(days=1)).isoformat()
        ):
            continue
        s = row["symbol"]
        plan = plans.get(s, {})
        if plan.get("result") or plan.get("created", "") > row["first_seen"]:
            plan = {}
        events.append(
            dict(
                symbol=s,
                event_id="notice:" + row["doc"],
                industry=quotes.get(s, {}).get("industry", ""),
                kind="disclosure",
                label=item["kind"],
                reason=item["title"] + (" · 核对是否影响原判断：" + plan["thesis"] if plan else ""),
                plan=plan,
                source=item["url"],
                risk=item["risk"],
                day=today,
                asof=row["first_seen"],
                stage="notice",
                name=watch.get(s, {}).get("name", ""),
            )
        )
    # 解禁、减持及合同日期需核对上下文，仅提醒用户复核，不推断事项已发生。
    for s, r in watch.items():
        if not r["held"]:
            continue
        for item in timeline(s, stamp(now)):
            for day in item.get("details", {}).get("dates", []):
                if day not in (today, (now.date() + timedelta(days=1)).isoformat()):
                    continue
                events.append(
                    dict(
                        symbol=s,
                        event_id=f"due:{item['key']}:{day}:{today}",
                        industry=quotes.get(s, {}).get("industry", ""),
                        kind="notice_due",
                        label="公告日期临近",
                        reason=f"{item['title']} · {item['details']['period']}，请复核原文日期含义",
                        source="公告日期摘录",
                        risk=True,
                        day=today,
                        asof=stamp(now),
                        stage="watch",
                        name=r["name"],
                    )
                )
    sent = ingest(events, watch, cfg, now)
    if 6 <= now.hour <= 23:
        targets = {
            s: 1
            for s, r in watch.items()
            if r["held"] or subscribed(cfg, s, quotes.get(s, {}).get("industry"), watch)
        }
        if cfg["scope"] == "custom":
            targets.update(dict.fromkeys(cfg["symbols"], 1))
        targets.update({e["symbol"]: 3 for e in sent if e["stage"] in {"watch", "confirmed"}})
        for s, r in watch.items():
            if r["held"]:
                targets[s] = 4
        # 未订阅全市场时仍抽查已确认的代表样本，不对所有证券发起请求。
        if cfg["scope"] != "off":
            candidates = [e["symbol"] for e in events if e.get("stage") == "confirmed"]
            for s in candidates[:2]:
                targets.setdefault(s, 1)
        schedule(targets)
        _pending(now, cfg, daily, live)
    return len(sent)


def versions():
    """回放按 visible 截断，再按 key 取该时刻的最后一版。"""
    with db.get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM intel_documents WHERE doc NOT LIKE 'facts:%'
                                AND visible<=? ORDER BY visible,id""",
            (stamp(now_cn()),),
        )
        return [
            dict(item, first_seen=r["first_seen"], visible=r["visible"])
            for r in rows
            if (item := db.loads(r["data"]))["kind"] != "其他公告"
        ]


def indicators(symbol, asof=None):
    """私人补录的可核对来源按记录时间追加，绝不自动访问外部网址。"""
    with db.get_db() as conn:
        rows = conn.execute(
            """SELECT * FROM intel_drivers WHERE symbol=? AND recorded<=?
              ORDER BY recorded DESC,id DESC LIMIT 30""",
            (symbol, asof or stamp(now_cn())),
        )
        return [dict(row) for row in rows]


def frozen(conn, event):
    rows = []
    for ref in event.get("refs", []):
        record = conn.execute(
            "SELECT * FROM intel_documents WHERE id=? AND symbol=?", (ref, event["symbol"])
        ).fetchone()
        if record:
            rows.append(dict(db.loads(record["data"]), visible=record["visible"]))
    return rows


def explain(event, material, sector):
    """用时间先后区分当时可见的证据与事后补录。无法由价格直接识别原因。"""
    at = event.get("observed_at") or event["asof"]
    start = stamp(datetime.fromisoformat(at) - timedelta(days=7))
    documents = [
        d for d in material.get("docs", []) if d["kind"] != "其他公告" and start[:10] <= d["day"] <= at[:10]
    ]
    available = [d for d in documents if d["visible"] <= at]
    parts = []
    if available:
        parts.append("该时点已有重点公告可查，先看" + "、".join(dict.fromkeys(d["kind"] for d in available[:3])))
    elif documents:
        parts.append("相关披露在系统中收录或补充得较晚，不能回填为当时已知的依据")
    else:
        parts.append("近一周缺少可交叉核对的重点公告，原因待核实")
    if event.get("sector_median") is not None:
        parts.append(f"同期行业中位涨跌 {event['sector_median']:+.2f}%")
    elif sector and sector.get("n", 0) >= 10:
        parts.append(f"最近收盘行业状态为{sector['state']}，需再核对盘中扩散")
    if event.get("risk") or any(d["risk"] for d in available):
        parts.append("优先复查风险披露和原计划失效条件")
    else:
        parts.append("继续核对公告履行情况和同行是否跟随")
    return "。".join(parts) + "。"
