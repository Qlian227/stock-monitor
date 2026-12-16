"""公共盘中采集。文件锁合并同一分钟请求，单事务保存端点、阶段和最近快照。

只保留最新全量分钟横截面及最近 32 个交易日五分钟端点。时间序列与用户库隔离。
"""
import fcntl
import json
import logging
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta

from . import tape_rules as rules, trading_days
from .datasource import listings, local

log = logging.getLogger(__name__)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS current(key TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS points(
 day TEXT, slot INTEGER, source TEXT, code TEXT, stamp INTEGER,
 price REAL, vwap REAL, amount REAL, volume REAL, delta REAL, lots REAL, ratio REAL,
 PRIMARY KEY(slot,source,day,code)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stages(id TEXT PRIMARY KEY, day TEXT, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS stage_day ON stages(day);
CREATE TABLE IF NOT EXISTS volume_hits(
 day TEXT, symbol TEXT, label TEXT, seen TEXT, data TEXT NOT NULL,
 PRIMARY KEY(day,symbol,label)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS volume_time ON volume_hits(day,seen DESC);
"""


def _now():
    return datetime.now(local.CN)


def _path():
    return local.market_dir() / "public-tape.sqlite3"


def _connect(write=False):
    path = _path()
    db = sqlite3.connect(path if write else path.resolve().as_uri() + "?mode=ro",
                         timeout=3 if write else .5, uri=not write)
    db.row_factory = sqlite3.Row
    if write:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_SCHEMA)
    return db


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _get(db, key):
    row = db.execute("SELECT data FROM current WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}


def _put(db, key, value):
    db.execute("INSERT OR REPLACE INTO current VALUES (?,?)", (key, _json(value)))


def _empty():
    return dict(day=None, asof=None, source=None, state="empty", message="尚无盘中采样",
                coverage=0, baseline_days=0, requested=0, missing={}, ages={}, last_success=None)


def _status(db, now):
    result = _get(db, "status") or _empty()
    if result["state"] in ("ready", "warming"):
        age = (now.replace(tzinfo=None) - datetime.fromisoformat(result["asof"])).total_seconds()
        if not 0 <= age <= 105 or rules.session(now.hour * 60 + now.minute) != result["session"]:
            result.update(state="stale", message="休市或采样过期，暂停实时判定")
    return result


def health():
    if not _path().is_file():
        return _empty()
    try:
        with closing(_connect()) as db:
            return _status(db, _now())
    except (sqlite3.Error, ValueError):
        return dict(_empty(), state="error", message="公共采集状态不可读")


def latest_snapshot():
    if _path().is_file():
        try:
            with closing(_connect()) as db:
                return _get(db, "snapshot") or None
        except (sqlite3.Error, ValueError):
            log.warning("公共行情快照读取失败")
    return None


def latest():
    if not _path().is_file():
        return dict(_empty(), events=[], market={})
    try:
        with closing(_connect()) as db:
            db.execute("BEGIN")
            now = _now()
            result = _status(db, now)
            active = []
            if result.get("basis_only"):
                return dict(result, market={}, events=[])
            market = _get(db, "market")
            if result["state"] in ("ready", "warming"):
                stamp = now.strftime(rules.FMT)
                market = {k: q for k, q in market.items() if 0 <= now.timestamp() - q["quote_time"] <= 100}
                if not market:
                    result.update(state="stale", message="有效报价均已过期，暂停判定")
                active = [e for e in _get(db, "active").values() if e["symbol"] in market
                          and e["source"] == result["source"] and e["day"] == result["day"]
                          and e["expires_at"] > stamp]
            return dict(result, events=active, market=market)
    except (sqlite3.Error, ValueError):
        return dict(_empty(), state="error", message="盘中数据不可读", events=[], market={})


def events(limit=200):
    """时间倒序，历史阶段仅供复盘。每次触发保留当时依据，不以后续行情覆盖。"""
    if not _path().is_file():
        return []
    try:
        with closing(_connect()) as db:
            return [json.loads(row[0]) for row in db.execute(
                "SELECT data FROM stages ORDER BY rowid DESC LIMIT ?", (max(0, int(limit)),))]
    except (sqlite3.Error, ValueError):
        return []


def first_events(episodes):
    """精确回取每轮首次证据。输入可能跨多个行业，查询按主键分批。"""
    if not _path().is_file():
        return []
    keys = list(dict.fromkeys(e + ":watch" for e in episodes if isinstance(e, str) and e))
    found = {}
    try:
        with closing(_connect()) as db:
            for i in range(0, len(keys), 400):
                batch = keys[i:i+400]
                placeholders = ",".join("?" for _ in batch)
                for row in db.execute(f"SELECT id,data FROM stages WHERE id IN ({placeholders})", batch):
                    found[row["id"]] = json.loads(row["data"])
    except (sqlite3.Error, ValueError):
        return []
    return [found[k] for k in keys if k in found]


def history(symbol, day):
    """只读五分钟端点。delta、lots 为空的行禁止当成完整区间。"""
    if not _path().is_file():
        return []
    with closing(_connect()) as db:
        return [dict(r) for r in db.execute("SELECT * FROM points WHERE code=? AND day=? ORDER BY slot",
                                            (symbol, day))]


def _segments(db, market, day, source, slot, now, barrier):
    if slot % 5 and slot != 897:
        return {}
    previous, prior, samples = {}, {}, defaultdict(list)
    prev_slot = 897 if slot == 900 else slot - 5
    if slot not in (565, 570, 780, 897) and prev_slot >= barrier:
        previous = {r["code"]: r for r in db.execute(
            "SELECT * FROM points WHERE slot=? AND source=? AND day=?", (prev_slot, source, day))}
        prior = {r["code"]: r["ratio"] for r in db.execute(
            "SELECT code,ratio FROM points WHERE slot=? AND source=? AND day=? AND ratio IS NOT NULL",
            (prev_slot - 5, source, day))}
    for row in db.execute("""SELECT code,amount,delta,lots FROM points WHERE slot=? AND source=?
            AND day<? AND delta>0 AND amount>=delta ORDER BY day DESC""", (slot, source, day)):
        if len(samples[row["code"]]) < 20:
            samples[row["code"]].append(row)
    pending, issues = [], Counter()
    target = now.replace(second=0, microsecond=0).timestamp()
    for code, q in market.items():
        if q.get("repeated"):
            issues["源时间未更新"] += 1
            continue
        if not q["amount"] or (slot != 900 and abs(target - q["quote_time"]) > 45):
            issues["缺额或端点偏离"] += 1
            continue
        old = previous.get(code) if slot == 900 or q["continuous_since"] <= prev_slot else None
        ratios = [prior[code], old["ratio"]] if code in prior and old and old["ratio"] is not None else []
        rules.segment(q, old, slot, samples[code], ratios)
        if q["interval_issue"]:
            issues[q["interval_issue"]] += 1
        if q["interval_issue"] in ("零成交或累计回退", "区间均价越界"):
            if q["interval_issue"] != "零成交或累计回退" or old and old["amount"] > q["amount"]:
                q["daily_ratio"] = None
            continue
        pending.append((day, slot, source, code, q["quote_time"], q["price"], q["vwap"],
                        q["amount"], q["volume"], q["delta_amount"], q["delta_volume"], q["ratio"]))
    db.executemany("INSERT INTO points VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", pending)
    return dict(interval_issues=dict(issues), endpoints=len(pending),
                baseline_days=max((q.get("sample_count", 0) for q in market.values()), default=0),
                comparable=sum(q.get("ratio") is not None for q in market.values()),
                baseline_at=now.strftime(rules.FMT))


def _record(db, event, stage, reason, stamp):
    data = dict(event, event_id=event["episode"] + ":" + stage, stage=stage,
                reason=reason, observed_at=stamp)
    db.execute("INSERT INTO stages VALUES (?,?,?)", (data["event_id"], data["day"], _json(data)))
    return data


def _expire(db, now, reason):
    """在持有采集锁的事务内写入终态。失败和休市无需等到下一次成功采集。"""
    stamp = now.strftime(rules.FMT)
    active = _get(db, "active")
    for event in active.values():
        _record(db, event, "expired", reason, stamp)
    if active:
        _put(db, "active", {})
    return len(active)


def _transition(db, market, day, source, now, slot):
    stamp = now.strftime(rules.FMT)
    active = _get(db, "active")
    previous = _get(db, "status")
    broken = previous.get("state") == "error" or previous.get("session") != rules.session(slot)
    changed = dedup = 0
    for key, event in list(active.items()):
        if (broken or event["day"] != day or event["expires_at"] <= stamp or event["source"] != source
                or not market.get(event["symbol"], {}).get("amount")):
            _record(db, active.pop(key), "expired", "跨日、时段结束、切源或连续采样中断", stamp)
            changed += 1
    comparable = [q["ratio"] for q in market.values() if q.get("ratio") is not None]
    broad = len(comparable) >= 10 and sum(r >= 3 for r in comparable) >= .3 * len(comparable)
    for code, q in market.items():
        if q.get("repeated") or q.get("low_liquidity"):
            continue
        for kind, match in rules.signals(q, slot, broad).items():
            key = code + ":" + kind
            old = active.get(key)
            if kind == "revive" and old and q.get("volume_ratio") and q["vwap"] and q["sector_median"] is not None:
                match = q["price"] > q["vwap"] and q["pct_change"] > q["sector_median"]
            if match is None or (not match and not old):
                continue
            if old and old["asof"] >= q["asof"]:
                continue
            if not match:
                _record(db, {**active.pop(key), **q}, "invalid", "复查未维持原条件", stamp)
                changed += 1
                continue
            stage = "confirmed" if old and not broad else "watch"
            end = now.replace(hour=11, minute=31, second=0) if slot <= 690 else now.replace(hour=15, minute=1, second=0)
            if kind == "auction":
                end = now + timedelta(minutes=4) if slot == 565 else end
            expires = min(end, now + timedelta(seconds=110 if kind == "heavy_amount" else 370))
            if old and (old["stage"] == "confirmed" or stage == "watch"):
                old["expires_at"] = expires.strftime(rules.FMT)
                dedup += 1
                continue
            episode = old["episode"] if old else f"{rules.VERSION}:{day}:{code}:{kind}:{source}:{q['quote_time']}:{slot}"
            risk = kind == "fade" or (kind == "heavy_amount" and q.get("pct_5d", 0) >= 20)
            reason = f"累计额为前20日全天中位数的 {q['daily_ratio']:.2f} 倍，{q['heat']}"
            if kind != "heavy_amount":
                unit = "量" if kind in ("stall", "fade", "revive") else "额"
                ratio = q["volume_ratio"] if unit == "量" else q["ratio"]
                reason = f"同段成交{unit} {ratio:.2f} 倍，累计额 {q['cum_ratio']:.2f} 倍"
            if broad:
                reason += "，全市场同步放大，暂缓确认"
            if stage == "confirmed":
                reason += "，复查仍满足"
            event = dict(q, day=day, kind=kind, label=rules.LABELS[kind], episode=episode,
                         first_seen=old["first_seen"] if old else stamp, expires_at=expires.strftime(rules.FMT),
                         risk=risk, version=rules.VERSION, ratio=q.get("ratio"), cum_ratio=q.get("cum_ratio"))
            active[key] = _record(db, event, stage, reason, stamp)
            changed += 1
    _put(db, "active", active)
    return dict(changes=changed, deduplicated=dedup, active=len(active), broad=broad)


def _check_cumulative(db, market, day, source, info, minute):
    """同源累计值按交易日校验。中间缺量、缺额、短暂换源也不能抹掉上次有效值。"""
    saved = _get(db, "cumulative")
    if saved.get("day") != day:
        saved = {"day": day, "sources": {}}
    values = saved["sources"].setdefault(source, {})
    rejected = 0
    for code, q in list(market.items()):
        stamp, amount, volume, price = (q[k] for k in ("quote_time", "amount", "volume", "price"))
        prior = values.get(code)
        if prior:
            last, cash, lots, previous_price = prior
            same_time = last == stamp
            if (stamp < last or same_time and (price != previous_price or amount != cash or volume != lots)
                    or cash and amount and amount < cash or lots and volume and volume < lots):
                market.pop(code)
                rejected += 1
                continue
            if same_time:
                q["repeated"] = True
            amount, volume = amount or cash, volume or lots
        values[code] = [stamp, amount, volume, None if minute == 897 else price]
        q["continuous_since"] = minute
    if rejected:
        info["rejected"]["乱序或累计回退"] = rejected
        info["coverage"] = len(market)
        info["missing"] = {k: sum(q[k] is None for q in market.values()) for k in info["missing"]}
    if len(market) - info["missing"]["amount"] >= .8 * info["requested"]:
        _put(db, "cumulative", saved)


def _publish(db, snapshot, now, days):
    day, stamp = now.date().isoformat(), now.strftime(rules.FMT)
    source, minute = snapshot["source"], now.hour * 60 + now.minute
    market, rows, info = rules.normalize(snapshot, now)
    previous = _get(db, "status")
    _check_cumulative(db, market, day, source, info, minute)
    if len(market) != len(rows):
        rows = [r for r in rows if r["f12"] in market]
    if not market or len(market) - info["missing"]["amount"] < .8 * info["requested"]:
        return dict({**_empty(), **info}, day=day, asof=stamp, state="error",
                    last_success=previous.get("last_success"), message="有效覆盖不足或缺成交额，暂停判定")
    info["complete"] = rules.complete_count(market)
    if info["complete"] >= .8 * info["requested"]:
        _put(db, "preferred", dict(day=day, source=source))
    if previous.get("day") != day and len(days) >= 32:
        db.execute("DELETE FROM points WHERE day<?", (days[-32],))
        db.execute("DELETE FROM stages WHERE day<?", (days[-32],))
        db.execute("DELETE FROM volume_hits WHERE day<?", (days[-32],))
    if minute == 897:
        # 竞价中的价格和虚拟撮合值不作为交易证据。只保留同日同源的实际累计量额与原始时间。
        db.executemany("INSERT INTO points(day,slot,source,code,stamp,amount,volume) VALUES (?,?,?,?,?,?,?)",
                       ((day, minute, source, code, q["quote_time"], q["amount"], q["volume"])
                        for code, q in market.items()))
        count = _expire(db, now, "连续竞价结束")
        _put(db, "market", {})
        _put(db, "snapshot", {})
        return dict({**_empty(), **info}, day=day, asof=stamp, last_success=stamp,
                    basis_only=True, barrier=minute, endpoints=len(market), changes=count, active=0,
                    state="warming", message="收盘竞价仅记录已成交累计量额，等待 15:00 撮合结果")
    barrier = minute
    last = {}
    if previous.get("source") == source and previous.get("day") == day and previous["state"] != "error":
        barrier = previous.get("barrier", 0)
        last = _get(db, "market")
        for code, q in market.items():
            old = last.get(code)
            if old and old["amount"] and q["amount"]:
                q["continuous_since"] = old.get("continuous_since", minute)
        if previous.get("session") == info["session"]:
            for k in ("baseline_days", "baseline_at", "comparable", "interval_issues", "endpoints"):
                if k in previous:
                    info[k] = previous[k]
    rules.enrich(market, rules.daily_context(days))
    for q in market.values():
        q["industry_day"] = info["industry_day"]
        if info["industry_day"] != day:
            q["sector_median"] = None
    info.update(barrier=barrier)
    info.update(_segments(db, market, day, source, minute, now, barrier))
    info.update(_transition(db, market, day, source, now, minute))
    if (previous.get("session") != info["session"]
            or last and (now.replace(tzinfo=None) - datetime.fromisoformat(previous["asof"])).total_seconds() > 105):
        last = {}
    info.update(_volume_scan(db, market, last, day, stamp, minute))
    _put(db, "market", market)
    _put(db, "snapshot", dict(snapshot, sampled_at=stamp, rows=rows))
    daily = sum(q["daily_ratio"] is not None and not q.get("low_liquidity") for q in market.values())
    ready = daily and info.get("comparable")
    message = "按各股有效样本判定" if ready else "同时间有效样本积累中，仅复核可比的累计高成交额"
    if not daily:
        message = "尚无符合条件的连续日线，保留采样并暂停判定"
    elif minute in (565, 897, 900) and not ready:
        message = "集合竞价单独采样，等待可比的同段记录"
    return dict({**_empty(), **info}, day=day, asof=stamp, last_success=stamp,
                state="ready" if ready else "warming", daily_coverage=daily, message=message)


def tick(*, now=None, fetch=None):
    """UTC+8 每分钟至多一次。失败记录也参与去重，下一分钟允许重试。"""
    try:
        return _run(now, fetch)
    except (OSError, sqlite3.Error):
        log.exception("公共采集目录或数据库不可用")
        return dict(_empty(), state="error", message="采集存储不可用，暂停判定")


def _preferred(db, day, days, status):
    """只沿用当日或上一个已确认交易日的合格采集源，与页面来源无关。"""
    saved = _get(db, "preferred")
    if not saved and status.get("state") in ("ready", "warming"):
        # 兼容尚未持久化首选来源的早期采集记录。
        if status.get("requested") and rules.complete_count(_get(db, "market")) >= .8 * status["requested"]:
            saved = status
    if saved.get("day") in (day, *days[-1:]) and saved.get("source") in ("东财", "腾讯", "新浪"):
        return saved["source"]
    return None


def _run(now, fetch):
    clock = (lambda: now) if now is not None else _now
    start = clock()
    minute = start.hour * 60 + start.minute
    day = start.date().isoformat()
    closed = start.weekday() >= 5 or not rules.session(minute)
    if closed and not health().get("active"):
        return dict(_empty(), message="非采集时段")
    folder = local.market_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".tape.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(health(), message="本轮采集中")
        with closing(_connect(True)) as db:
            stamp = start.strftime(rules.FMT)
            old = _get(db, "status")
            latest_attempt = _get(db, "attempt").get("minute", "")
            if max((old.get("asof") or "")[:16], latest_attempt) >= stamp[:16]:
                return dict(_status(db, start), message="重复或乱序采样已跳过")
            if closed:
                with db:
                    count = _expire(db, start, "时段结束")
                    _put(db, "status", dict(old, active=0, changes=count))
                return dict(_empty(), message="非采集时段")
            # 网络请求前提交本分钟占位，进程中途退出也不会被其他账户反复重拉。
            with db:
                _put(db, "attempt", dict(minute=stamp[:16]))
            try:
                calendar = trading_days.trade_dates()
                if day not in calendar:
                    result = dict(_empty(), day=day, asof=stamp, last_success=old.get("last_success"),
                                  message="交易日尚未确认或休市")
                    with db:
                        _expire(db, start, result["message"])
                        _put(db, "status", result)
                    return result
                days = calendar[:calendar.index(day)]
                preferred = _preferred(db, day, days, old)
                snapshot = fetch() if fetch else listings.sampling_snapshot(start, clock, preferred=preferred)
                actual = clock()
                if actual.strftime(rules.FMT)[:16] != stamp[:16]:
                    raise ValueError("采集跨分钟")
                with db:
                    result = _publish(db, snapshot, actual, days)
                    if result["state"] == "error":
                        _expire(db, actual, result["message"])
                    _put(db, "status", result)
            except Exception as exc:
                log.warning("盘中采集失败 %s", type(exc).__name__, exc_info=True)
                result = dict(_empty(), state="error", message="采集失败，暂停判定",
                              day=day, asof=stamp, last_success=old.get("last_success"))
                with db:
                    _expire(db, clock(), result["message"])
                    _put(db, "status", result)
    if minute == 900 and result["state"] in ("ready", "warming"):
        try:
            from . import radar
            radar.capture_members(latest_snapshot())
        except Exception:
            log.exception("保存收盘行业成分失败")
    return result


def _volume_row(q, day):
    vr, yday = q["daily_volume_ratio"], q["vs_yesterday"]
    sector = q.get("industry") if q.get("industry_day") == day else ""
    return dict(day=day, symbol=q["symbol"], name=q["name"], sector=sector or "", pct=q["pct_change"],
                close=q["price"], vr=vr, ar=q["daily_ratio"], vs_yesterday=yday, yday=yday,
                volume=q["volume"], amount=q["amount"]/1e8, labels=q["volume_labels"],
                risk=q["volume_risk"], liquidity=q["liquidity"], tier=q["liquidity"],
                low_liquidity=q["low_liquidity"], source=q["source"], industry_day=q.get("industry_day"),
                first_seen=q.get("volume_first"), asof=q["asof"], base=q["volume_base_20"],
                yesterday_volume=q["yesterday_volume"], research_only=True,
                reason=f"累计量已达前20日全天中位量 {vr:.2f} 倍，较昨日全天 {yday:.2f} 倍")


def _volume_scan(db, market, last, day, stamp, minute):
    """单独存储每日首次越线，不进入阶段提醒、订阅或自动研究队列。"""
    hits, pool, pending = 0, 0, []
    first_by_code = dict(db.execute("SELECT symbol,MIN(seen) FROM volume_hits WHERE day=? GROUP BY symbol", (day,)))
    for symbol, q in market.items():
        rules.cumulative_volume(q, minute)
        if q["volume_issue"]:
            continue
        pool += 1
        labels = q["volume_labels"]
        if not labels:
            continue
        old = last.get(symbol, {})
        shared = (old.get("industry_day") == day == q["industry_day"]
                  and old.get("industry") == q["industry"])
        previous = old.get("volume_labels", [])
        if q.get("repeated") and not previous:
            q["volume_labels"] = []
            continue
        hits += 1
        q["volume_first"] = first_by_code.get(symbol, stamp)
        if q["daily_volume_ratio"] >= 2:
            # 必须同一交易时段、行业与来源。先较昨翻倍、之后才到双倍时不能倒填先后。
            q["double_seen"] = (old.get("double_seen") if shared else None) or stamp
        if q.get("repeated") or labels == previous:
            continue
        row = _volume_row(q, day)
        for label in labels:
            if label not in previous:
                pending.append((day, symbol, label, stamp, _json(dict(row, label=label, first_seen=stamp))))
    db.executemany("INSERT OR IGNORE INTO volume_hits VALUES(?,?,?,?,?)", pending)
    return dict(volume_pool=pool, volume_matches=hits)


def volume_history(day, symbol=None, limit=200):
    """历史按股票、日期先过滤再截取。旧库未采集量能时不反推首次命中时间。"""
    if not _path().is_file():
        return []
    sql = "SELECT data FROM volume_hits WHERE day=?"
    params = [day]
    if symbol:
        sql += " AND symbol=?"
        params.append(symbol)
    sql += " ORDER BY seen DESC, symbol, label LIMIT ?"
    params.append(max(0, int(limit)))
    try:
        with closing(_connect()) as db:
            return [json.loads(r[0]) for r in db.execute(sql, params)]
    except (sqlite3.Error, ValueError):
        return []


def volume_market(feed):
    """二次校验调用方传入的横截面，禁止休市、过期或错源的缓存参与实时排序。"""
    day = feed.get("day")
    now = _now()
    minute = now.hour * 60 + now.minute
    if (feed.get("state") not in ("ready", "warming") or feed.get("basis_only")
            or day != now.date().isoformat() or not rules.session(minute) or minute in (565, 897)):
        return {}
    try:
        asof = datetime.fromisoformat(feed["asof"]).replace(tzinfo=local.CN)
    except (ValueError, TypeError, KeyError):
        return {}
    if (not 0 <= (now - asof).total_seconds() <= 105
            or rules.session(asof.hour*60 + asof.minute) != rules.session(minute)):
        return {}
    result = {}
    for code, q in feed.get("market", {}).items():
        stamp = q.get("quote_time")
        if (q.get("daily_volume_ratio") is None or q.get("source") != feed.get("source")
                or not isinstance(stamp, int) or not 0 <= now.timestamp() - stamp <= 100):
            continue
        observed = datetime.fromtimestamp(stamp, local.CN)
        if rules.session(observed.hour * 60 + observed.minute) == rules.session(minute):
            result[code] = q
    return result


def volume_live(feed=None):
    feed = latest() if feed is None else feed
    market = volume_market(feed)
    rows = [_volume_row(q, feed["day"]) for q in market.values() if q.get("volume_labels")]
    rows.sort(key=lambda r: (-r["vr"], -r["yday"], r["symbol"]))
    counts = Counter(label for row in rows for label in row["labels"])
    status = {k: feed.get(k) for k in ("day", "asof", "source", "coverage", "industry_day", "state", "message")}
    if not market and status["state"] in ("ready", "warming"):
        status.update(state="empty", message="尚无可判定的实时累计量，等待有效行情与此前21日连续日线")
    elif market:
        status["message"] = "仅统计已成交量，不以盘中低量推断全天缩量"
    return dict(status, rows=rows, pool=len(market), counts={k: counts[k] for k in rules.VOLUME_LABELS})
