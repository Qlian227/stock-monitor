"""雷达页面。GET 读取本地证据，昂贵的历史统计按输入签名单飞。"""

from collections import Counter
from datetime import datetime, timedelta
from statistics import median
from typing import Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import cache, portfolio, radar, streaks, tape, tape_rules
from ..config import get_settings
from ..datasource.history import HistoryUnavailable
from ..datasource.local import CN
from ..db import get_db
from ..review import radar as replay
from . import live
from .routes import templates

router = APIRouter(prefix="/radar")
LABELS = {"watch": "初现", "confirmed": "已确认", "invalid": "已失效", "expired": "已过期"}
TITLES = {"": "异动雷达", "close": "收盘异动", "rotation": "行业轮动", "replay": "异动验证"}


HISTORY = {"history", "invalid", "expired"}


def _local_stamp(raw):
    if not raw:
        return ""
    try:
        value = datetime.fromisoformat(raw)
        if value.tzinfo:
            value = value.astimezone(CN)
        return value.strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ""


def _observed(now):
    """真实阶段与本账户收件箱分开计数，不将回放模拟当成已发送提醒。"""
    archive = tape.events(limit=1001)
    recent = archive[:1000]
    confirmed_lags = []
    symbols = set()
    expiry = Counter()
    buckets = {}
    delays = []
    for event in recent:
        episode = event.get("episode") or event["event_id"]
        stages = buckets.setdefault(episode, set())
        if event.get("symbol") and event["stage"] in {"watch", "confirmed"}:
            symbols.add(event["symbol"])
        if event["stage"] == "expired" and "expired" not in stages:
            reason = event.get("reason") or ""
            if reason == "时段结束":
                expiry["end"] += 1
            elif "时段结束" not in reason and any(
                k in reason for k in ("采集失败", "采样中断", "覆盖不足", "切源", "乱序", "缺成交额")
            ):
                expiry["technical"] += 1
            else:
                expiry["unknown"] += 1
        if event["stage"] == "confirmed" and "confirmed" not in stages:
            seen = event.get("first_seen")
            observed = event.get("observed_at")
            for raw, values in ((seen, delays), (event.get("asof"), confirmed_lags)):
                start, stop = _local_stamp(raw), _local_stamp(observed)
                if start and stop and start <= stop:
                    values.append(
                        (datetime.fromisoformat(stop) - datetime.fromisoformat(start)).total_seconds()
                    )
        stages.add(event["stage"])
    with get_db() as db:
        since = (now - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        inbox = db.execute(
            """SELECT COUNT(*) AS total,
                     COUNT(CASE WHEN muted='' THEN 1 END) AS delivered,
                     COUNT(CASE WHEN verdict!='' THEN 1 END) AS reviewed,
                     COUNT(CASE WHEN verdict='有帮助' THEN 1 END) AS helpful
                     FROM intel_inbox WHERE created>=?""",
            (since,),
        ).fetchone()
    counts = Counter(stage for stages in buckets.values() for stage in stages)
    return {
        "n": len(recent),
        "episodes": len(buckets),
        "truncated": len(archive) > 1000,
        "without_watch": sum("watch" not in stages for stages in buckets.values()),
        "symbols": len(symbols),
        "technical": expiry["technical"],
        "session_end": expiry["end"],
        "unknown": expiry["unknown"],
        "source_n": len(confirmed_lags),
        "source_delay": median(confirmed_lags) if confirmed_lags else None,
        "confirmed": counts["confirmed"],
        "invalid": counts["invalid"],
        "expired": counts["expired"],
        "delay": median(delays) if delays else None,
        "personal": dict(inbox),
    }


def _study(key):
    from .. import intel

    p, f = radar.load(key)
    return replay.study(p, f, timeline=intel.versions(), coverage=intel.coverage())


def _alerts(feed, held, stage, q, all_rows, kind, focus="", *, counts=None):
    events = tape.events(limit=1000) if stage in HISTORY else feed.get("events", [])
    if focus and stage not in HISTORY:
        events = [
            e
            for e in events
            if e["kind"] == "heavy_amount"
            and abs(e["pct_change"]) <= 2
            and (focus != "fresh" or e.get("heat") == "近期新热")
        ]
    if stage in LABELS:
        events = [e for e in events if e["stage"] == stage]
    if stage not in HISTORY:
        events = sorted(
            events,
            key=lambda e: (
                e["symbol"] not in held,
                not e.get("risk"),
                e.get("stage") != "confirmed",
                e.get("first_seen") or "",
            ),
        )
    selected, groups = [], Counter()
    matched = 0
    for e in events:
        if kind and kind != e["kind"]:
            continue
        if q and q not in (e["symbol"] + e["name"] + (e.get("industry") or "") + e["label"]):
            continue
        matched += 1
        group = e.get("industry") or e["symbol"]
        if not (all_rows or q or focus or stage in HISTORY or e.get("risk") or e["symbol"] in held):
            if groups[group] >= 2:
                continue
            groups[group] += 1
        selected.append(e)
    if counts is not None:
        counts.update(matched=matched, merged=matched - len(selected))
    return selected


def _params(request, **changes):
    params = dict(request.query_params)
    params.pop("page", None)
    params.pop("notice", None)
    params.update(changes)
    return "?" + urlencode({k: v for k, v in params.items() if v})


@router.post("/sample")
def sample():
    result = tape.tick()
    return RedirectResponse("/radar?" + urlencode({"notice": result.get("message") or "已检查采样状态"}), 303)


@router.get("", response_class=HTMLResponse)
@router.get("/close", response_class=HTMLResponse)
@router.get("/rotation", response_class=HTMLResponse)
@router.get("/replay", response_class=HTMLResponse)
def page(
    request: Request,
    q: str = Query("", max_length=50),
    rule: str = Query("", max_length=30),
    industry: str = Query("", max_length=40),
    page: int = Query(1, ge=1, le=10000),
    stage: str = Query("", max_length=20),
    kind: str = Query("", max_length=30),
    focus: Literal["", "quiet", "fresh"] = "",
    all_rows: bool = False,
    watching: bool = False,
    h: Literal["1", "5", "20"] = "5",
    sort: Literal["change", "cash", "volume", "breadth", "share", "hot", "weak"] = "volume",
    mode: Literal["close", "live"] = "close",
    notice: str = Query("", max_length=180),
):
    view = request.url.path.rsplit("/", 1)[-1]
    if view == "radar":
        view = ""
    q = q.strip()
    if view == "close" and q.isascii() and q.isdigit() and len(q) == 6 and not (
        rule or industry or watching or all_rows
    ):
        # 精确查股先解释量能和落选原因。通过“含无异动”仍可回看原 14 类口径。
        return RedirectResponse("/radar/volume?" + urlencode({
            "q": q, "day": request.query_params.get("day", "")[:11]
        }), 303, headers={"Cache-Control": "private, no-store"})
    now = datetime.now(CN)
    data = {
        "view": view,
        "title": TITLES[view],
        "q": q,
        "rule": rule,
        "industry": industry,
        "stage": stage,
        "all_rows": all_rows,
        "watching": watching,
        "sort": sort,
        "h": int(h),
        "mode": mode,
        "notice": notice,
        "labels": LABELS,
        "kinds": tape_rules.LABELS,
        "kind": kind,
        "rules": radar.RULES | radar.EXTRA,
        "url": lambda **kw: _params(request, **kw),
        "now": now,
        "report": {},
        "pending": False,
    }
    key = radar.signature()
    if len(key[1]) >= 22:
        token = f"radar:web:{hash(key)}:{now:%Y%m%d%H}"
        report, state = live.read(token, lambda: cache.cached(token, 180, radar.latest))
        data.update(pending=state == "loading", report=report or {}, failed=state == "failed")
    else:
        report = radar.latest()
        data.update(report=report)
    watch = portfolio.watchlist()
    held = {s for s, stock in watch.items() if stock["held"]}
    data.update(held=held, watch=watch)
    items = []
    if view == "replay":
        data.update(observed=_observed(now))
    if not view:
        from .. import intel

        feed = tape.latest()
        items = _alerts(feed, held, stage, q, all_rows, kind, focus, counts=data)
        data.update(historical=stage in HISTORY, current_symbols=len({e["symbol"] for e in feed["events"]}))
        heavy = [e for e in feed["events"] if e["kind"] == "heavy_amount"]
        quiet = [e for e in heavy if abs(e["pct_change"]) <= 2]
        data.update(
            focus=focus,
            heavy=len(heavy),
            quiet=len(quiet),
            fresh=sum(e.get("heat") == "近期新热" for e in quiet),
        )
        plans = portfolio.plans()
        risks = portfolio.check(watch, plans, report or {}, feed, now, persist=False)
        data.update(feed=feed, news=intel.timeline()[:4], plans=plans, risks=risks)
    if report and report.get("day"):
        sectors = report["sectors"]
        if view == "replay":
            token = f"radar:replay:{hash(key)}:{get_settings().db_path}"
            study, state = live.read(token, lambda: cache.cached(token, 120, lambda: _study(key)))
            data.update(study=study, pending=state == "loading", failed=state == "failed")
        elif view == "rotation":
            data.update(archive_time=_local_stamp((report["market"].get("source") or {}).get("archived_at")))
            if mode == "live":
                feed = tape.latest()
                snapshot = radar.live_rotation(feed, report)
                sectors = snapshot.pop("sectors")
                data.update(feed=feed, **snapshot)
            if q:
                sectors = [r for r in sectors if q in r["industry"]]
            if sort in ("share", "breadth", "hot", "weak"):
                field = {"share": "ratio", "hot": "hot_pct", "weak": "breadth"}.get(sort, sort)
                sectors = sorted(
                    sectors, key=lambda r: (r["n"] < 10, r[field] * (1 if sort == "weak" else -1))
                )
            items = sectors
        elif view == "close":
            if q and not q.isdigit():
                from .. import volume
                from .volume_routes import _read

                day = report["day"]
                summary, status = _read("daily", (key, day, now.date().isoformat()), lambda: volume.snapshot(day))
                data.update(pending=status == "loading", volume_matches=[
                    r for group in ("rows", "low_rows") for r in (summary or {}).get(group, [])
                    if q in r["name"] and (not watching or r["symbol"] in watch)
                ][:5])
            sector_by_name = {r["industry"]: r for r in sectors}
            data.update(chosen=sector_by_name.get(industry))
            for r in report["rows"]:
                if (not all_rows and not r["labels"]) or (rule and rule not in r["labels"]):
                    continue
                if (watching and r["symbol"] not in watch) or (industry and r["sector"] != industry):
                    continue
                if q and q not in r["symbol"] + r["name"] + r["sector"]:
                    continue
                items.append(r)
            if sort in ("change", "cash", "weak"):
                items.sort(key=lambda r: r["amount" if sort == "cash" else "pct"], reverse=sort != "weak")
        else:
            data.update(
                held_events=[e for e in report["events"] if e["symbol"] in held],
                candidates=[e for e in report["events"] if e["stage"] == "watch" and e["symbol"] not in held][
                    :5
                ],
            )
    size = 24
    data.update(
        rows=items[(page - 1) * size : page * size],
        total=len(items),
        page=page,
        pages=(len(items) + size - 1) // size,
    )
    return templates.TemplateResponse(
        request, "radar.html", data, headers={"Cache-Control": "private, no-store"}
    )


@router.get("/streaks", response_class=HTMLResponse)
def streak_board(
    request: Request,
    kind: Literal["up", "down", "limit_up", "limit_down"] = "up",
    days: int = Query(3, ge=2, le=streaks.MAX_DAYS),
    q: str = Query("", max_length=36),
    page: int = Query(1, ge=1),
):
    q = q.strip()

    def url(target=kind, number=1):
        return "/radar/streaks?" + urlencode({"kind": target, "days": days, "q": q, "page": number})

    data = {
        "kind": kind,
        "days": days,
        "q": q,
        "url": url,
        "labels": streaks.LABELS,
        "maximum": streaks.MAX_DAYS,
    }
    try:
        data.update(streaks.report(kind, days, q, page))
    except HistoryUnavailable as exc:
        data["unavailable"] = str(exc)
    return templates.TemplateResponse(
        request, "streaks.html", data, headers={"Cache-Control": "private, no-store"}
    )
