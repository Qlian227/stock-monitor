"""全市场量能。只缓存公共矩阵结果，所有账户筛选和证据都在请求内完成。"""

import logging
import re
from collections import Counter, OrderedDict
from datetime import datetime
from threading import Lock
from typing import Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from .. import cache, portfolio, radar, tape, tape_rules, volume, volume_evidence
from ..datasource.local import CN
from . import live
from .routes import templates

router = APIRouter()
log = logging.getLogger(__name__)
MODES = {
    "daily": "收盘量能",
    "live": "盘中越线",
    "tracking": "后续跟踪",
    "sectors": "行业扩散",
    "replay": "历史验证",
}
SORTS = {
    "volume": "量倍数降序",
    "yesterday": "较昨量降序",
    "small": "量倍数升序",
    "amount": "成交额降序",
    "change": "涨幅优先",
    "weak": "跌幅优先",
}
PUBLIC = {kind: OrderedDict() for kind in ("daily", "sectors", "replay", "diagnosis")}
_LOCK = Lock()
SIZE = 24


def _read(kind, signature, fn):
    key = f"volume:web:{kind}:{hash(signature)}:"

    def populate():
        value = fn()
        with _LOCK:
            keys = PUBLIC[kind]
            keys[key] = None
            keys.move_to_end(key)
            while len(keys) > (24 if kind == "diagnosis" else 2):
                cache.invalidate(keys.popitem(last=False)[0])
            cache.store(key, 90, value)
        return value

    return live.read(key, populate)


def _url(**kw):
    return "/radar/volume?" + urlencode({k: v for k, v in kw.items() if v})


_TIERS = (
    ("2倍量", "3倍量", "5倍量", "10倍量"),
    ("累计2倍量", "累计3倍量", "累计5倍量", "累计10倍量"),
    ("20日天量", "60日天量", "120日天量"),
    ("20日地量", "60日地量", "120日地量"),
    ("连续2日高量", "持续高量"),
    ("连续3日缩量", "连续5日缩量"),
    ("连续3日极缩", "连续5日极缩"),
    ("0.5倍量", "0.3倍量"),
)


def _compact(labels, selected):
    """列表省掉被高档包含的标签，保留选中条件。原始行和计数不变。"""
    hidden = set()
    for group in _TIERS:
        matches = [label for label in group if label in labels]
        hidden.update(matches[:-1])
    hidden.discard(selected)
    return [label for label in labels if label not in hidden]


def _paginate(data, rows):
    pages = (len(rows) + SIZE - 1) // SIZE
    page = min(data["page"], max(pages, 1))
    data.update(page=page, pages=pages, total=len(rows), rows=rows[(page - 1) * SIZE : page * SIZE])


def _stocks(data, rows):
    q, mode = data["q"], data["mode"]
    watch = data["watch"]
    data["industries"] = sorted({r["sector"] for r in rows if r.get("sector")})
    if data["industry"] and data["industry"] not in data["industries"]:
        data["industries"].append(data["industry"])
    candidates = []
    for row in rows:
        if data["watching"] and row["symbol"] not in watch:
            continue
        if (
            q
            and q.casefold()
            not in (row["symbol"] + (row.get("name") or "") + (row.get("sector") or "")).casefold()
        ):
            continue
        if data["industry"] and row.get("sector") != data["industry"]:
            continue
        if data["risk"] != "all" and bool(row.get("risk") or row.get("negative")) != (data["risk"] == "risk"):
            continue
        if (
            mode == "live"
            and data["pool"] != "all"
            and bool(row.get("low_liquidity")) != (data["pool"] == "low")
        ):
            continue
        candidates.append(row)

    def tags(row):
        if mode == "tracking":
            return row["initial"]
        return [row["label"]] if row.get("label") else row["labels"]

    data["counts"] = Counter(tag for row in candidates for tag in tags(row))
    rule = data["rule"]
    if rule:
        candidates = [r for r in candidates if rule in tags(r)]
    sort = data["sort"]
    field = {"change": "pct", "weak": "pct", "amount": "amount", "yesterday": "yday"}.get(sort, "vr")
    if not (mode == "live" and data["archive"] and sort == "recent"):
        direction = 1 if sort in ("small", "weak") else -1
        candidates.sort(key=lambda r: (r.get(field) is None, direction * (r.get(field) or 0), r["symbol"]))
    _paginate(data, candidates)


def _intraday(data, feed):
    day, symbol = data["selected"], data["symbol"]
    current = day == feed.get("day")
    report = tape.volume_live(feed) if current else {}
    active = report.get("state") in ("ready", "warming")
    archive = data["archive"] or not active
    data.update(
        archive=archive, active=active, report=report, rules=dict.fromkeys(tape_rules.VOLUME_LABELS, "")
    )
    if archive:
        rows = tape.volume_history(day, symbol or None, limit=50000)
        data["sorts"] = {"recent": "最近首次越线", **SORTS}
        if "sort" not in data["request"].query_params:
            data["sort"] = "recent"
    else:
        if data["sort"] == "recent":
            data["sort"] = "volume"
        rows = report["rows"]
        if symbol:
            data["quote"] = tape.volume_market(feed).get(symbol)
            data["issue"] = feed.get("market", {}).get(symbol, {}).get("volume_issue")
    data["low"] = sum(bool(r.get("low_liquidity")) for r in rows)
    data["observations"] = len(rows)
    _stocks(data, rows)


def _load(data):
    mode, day, symbol = data["mode"], data["day"], data["symbol"]
    key = radar.signature()
    all_days = [item[0] for item in key[1]]
    dates = all_days[21:]
    today = datetime.now(CN).date().isoformat()
    data["daily_dates"] = dates
    if mode == "daily" and symbol:
        dates = all_days
    feed = None
    if mode == "live" or (mode == "sectors" and data["intraday"]):
        feed = tape.latest()
        dates = sorted(set(dates + [today] + ([feed["day"]] if feed.get("day") else [])))
    selected = day or ((feed.get("day") if feed else "") or (dates[-1] if dates else ""))
    data.update(dates=dates, selected=selected)
    if not selected:
        data["error"] = f"连续日线 {len(key[1])} / 22 日，等待收盘同步。"
        return
    if selected not in dates or selected > today:
        data["error"] = "所选日期不在可用窗口内，请选择已同步的交易日。"
        return
    if mode == "live":
        _intraday(data, feed)
        return
    token = (key, selected, today)
    if mode == "sectors":
        from .. import volume_sectors

        if data["intraday"]:
            if selected != feed.get("day"):
                data["error"] = "盘中行业只展示当前有效快照，历史请看收盘行业。"
                return
            report, state = volume_sectors.live(feed), "ready"
        else:
            report, state = _read("sectors", token, lambda: volume_sectors.snapshot(selected))
    elif mode == "replay":
        from ..review import volume as replay

        report, state = _read("replay", token, lambda: replay.report(selected))
    elif selected not in data["daily_dates"]:
        # 个股仍能看见可用的早期日线和缺少样本的原因。
        report, state = {"day": selected, "state": "short", "rows": [], "low_rows": []}, "ready"
    else:
        report, state = _read("daily", token, lambda: volume.snapshot(selected))

    data.update(
        pending=state == "loading",
        failed=state == "failed" or (state == "ready" and not report),
        report=report or {},
    )
    if not report:
        return
    if (report.get("day") or report.get("last") or selected) != selected:
        data["error"] = "本地日线正在更新，请重新选择日期。"
        return
    if mode == "sectors":
        sectors = report.get("sectors", [])
        _paginate(data, [s for s in sectors if data["q"] in s["industry"]])
    elif mode == "replay":
        _paginate(data, [r for r in report.get("rows", []) if data["q"] in r["label"]])
    else:
        if mode == "daily" and not symbol and data["q"]:
            matches = [
                row["symbol"]
                for group in ("rows", "low_rows")
                for row in report.get(group, [])
                if row.get("name") == data["q"]
            ]
            if len(matches) == 1:
                symbol = data["symbol"] = matches[0]
        if mode == "daily" and symbol:
            diagnosis, status = _read("diagnosis", (token, symbol), lambda: volume.diagnose(symbol, selected))
            data.update(pending=status == "loading", failed=status == "failed", diagnosis=diagnosis)
            if diagnosis and diagnosis.get("day") == selected:
                history = [r for r in diagnosis.get("history", []) if r["day"] <= selected]
                data.update(history=history, peak=max([r.get("vr") or 0 for r in history[:30]] + [2]))
                try:
                    data["proof"] = volume_evidence.for_symbol(symbol, selected)
                except Exception:
                    log.exception("账户量能证据不可读")
            elif diagnosis:
                data["error"] = "个股诊断日期不一致，请重试。"
                return
        field = "tracking" if mode == "tracking" else "low_rows" if data["pool"] == "low" else "rows"
        _stocks(data, report.get(field, []))


@router.get("/radar/volume", response_class=HTMLResponse)
def page(
    request: Request,
    q: str = Query("", max_length=50),
    mode: Literal["daily", "tracking", "live", "sectors", "replay"] = "daily",
    day: str = Query("", max_length=10, pattern=r"^(?:[0-9]{4}-[0-9]{2}-[0-9]{2})?$"),
    rule: str = Query("", max_length=30),
    risk: Literal["all", "risk", "normal"] = "all",
    industry: str = Query("", max_length=40),
    watching: bool = False,
    pool: Literal["main", "low", "all"] = "main",
    sort: Literal["volume", "amount", "change", "weak", "yesterday", "small", "recent"] = "volume",
    page: int = Query(1, ge=1, le=10000),
    h: Literal["1", "5", "10", "20"] = "5",
    archive: bool = False,
    intraday: bool = False,
):
    q = q.strip()
    if sort == "recent" and mode != "live":
        sort = "volume"
    if mode == "live" and "pool" not in request.query_params:
        pool = "all"
    if (mode != "live" and pool == "all") or mode == "tracking":
        pool = "main"
    params = {
        "q": q,
        "mode": mode,
        "day": day,
        "rule": rule,
        "risk": risk,
        "industry": industry,
        "watching": watching,
        "pool": pool,
        "sort": sort,
        "h": h,
        "archive": archive,
        "intraday": intraday,
    }
    data = dict(
        **params,
        request=request,
        modes=MODES,
        page=page,
        sorts=SORTS,
        rules=volume.RULES,
        symbol=q if re.fullmatch("[0-9]{6}", q) else "",
        link=_url,
        compact=_compact,
        report={},
        dates=[],
        daily_dates=[],
        rows=[],
    )
    data["url"] = lambda **changes: _url(**(params | changes))
    try:
        data["watch"] = portfolio.watchlist()
        _load(data)
        if data["mode"] == "live":
            params.update(archive=data["archive"], sort=data["sort"])
    except Exception:
        log.exception("读取量能快照失败")
        data["failed"] = True
    return templates.TemplateResponse(
        request, "volume.html", data, headers={"Cache-Control": "private, no-store"}
    )
