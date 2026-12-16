"""个人证据站。GET 仅读本地数据；资料更新与模型授权分离。"""

import re
from typing import Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from .. import analyzer, db, instruments, intel, intel_facts, portfolio
from .routes import templates

router = APIRouter(prefix="/intel")
SCOPES = {
    "held": "仅持仓",
    "watch": "全部自选",
    "custom": "指定代码或行业",
    "all": "全市场",
    "off": "暂停普通订阅",
}


def redirect(symbol="", message="", anchor=""):
    return RedirectResponse(
        "/intel?" + urlencode(dict(symbol=symbol, msg=message)) + ("#" + anchor if anchor else ""), 303
    )


def _priority(conn, live):
    """旧版终态也可能保留 risk=1。只有当前有效的一轮可以进入持仓优先复核。"""
    now = portfolio.stamp(intel.now_cn())
    active = {
        e["episode"]
        for e in live.get("events", [])
        if (
            live.get("state") in {"ready", "warming"}
            and e.get("episode")
            and e.get("risk")
            and e.get("day") == now[:10]
            and e.get("stage") in {"watch", "confirmed"}
            and e.get("source") == live.get("source")
            and e.get("expires_at", "") > now
        )
    }
    selected = []
    handled = set()
    for row in conn.execute(
        """SELECT i.data,i.seen FROM intel_inbox i JOIN watchlist w ON w.symbol=i.symbol
            WHERE i.risk=1 AND w.quantity>0 AND w.cost_price>0
            AND (i.muted='' OR (i.muted='风险冷却合并' AND EXISTS(
                SELECT 1 FROM intel_inbox origin WHERE origin.id=json_extract(i.data,'$.merged_into')
                AND origin.seen=0 AND origin.symbol=i.symbol)))
            AND (i.created>=? OR (i.seen=0 AND json_extract(i.data,'$.episode') IS NULL))
            ORDER BY i.id DESC""",
        (now[:10],),
    ):
        e = db.loads(row["data"])
        ep = e.get("episode")
        if ep:
            if ep in handled:
                continue
            handled.add(ep)
            if ep not in active or e["stage"] in {"expired", "invalid"}:
                continue
            if conn.execute(
                "SELECT 1 FROM intel_inbox WHERE event_id IN (?,?)", (ep + ":expired", ep + ":invalid")
            ).fetchone():
                continue
        if not row["seen"]:
            selected.append(e)
            if len(selected) == 4:
                break
    return selected


def _history(symbol, view, before):
    conditions, args = ["id < ?"], [before or 2**63 - 1]
    if symbol:
        conditions.append("symbol=?")
        args.append(symbol)
    conditions.append(
        {
            "unread": "seen=0 AND muted=''",
            "risk": "risk=1 AND (stage NOT IN ('invalid','expired') OR json_extract(data,'$.episode') IS NULL)",
            "ended": "stage IN ('invalid','expired') AND json_extract(data,'$.episode') IS NOT NULL",
            "merged": "muted!=''",
            "review": "verdict!=''",
        }.get(view, "muted=''")
    )
    with db.get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM intel_inbox WHERE " + " AND ".join(conditions) + " ORDER BY id DESC LIMIT 31", args
        ).fetchall()
        items = [dict(r, event=db.loads(r["data"])) for r in rows[:30]]
        for item in items:
            item["frozen"] = intel.frozen(conn, item["event"])
            if item["event"].get("episode") and item["stage"] in {"invalid", "expired"}:
                item["risk"] = False
        counts = dict(
            conn.execute("""SELECT count(*) AS total,coalesce(sum(muted!=''),0) AS merged,
            coalesce(sum(muted='' AND seen=0),0) AS unread, coalesce(sum(verdict!=''),0) AS reviewed,
            coalesce(sum(verdict='有帮助'),0) AS helpful FROM intel_inbox""").fetchone()
        )
    return items, items[-1]["id"] if len(rows) > 30 else 0, counts


@router.get("")
def page(
    request: Request,
    symbol: str = Query("", pattern=r"^(?:(?:00|30|60|68)[0-9]{4})?$"),
    view: str = "",
    before: int = Query(0, ge=0, le=2**63 - 1),
    msg: str = Query("", max_length=100),
):
    daily, live = intel.snapshots()
    watch, plans, cfg = portfolio.watchlist(), portfolio.plans(), intel.policy()
    groups, basis = portfolio.exposure(watch, plans, daily)
    history, older, counts = _history(symbol, view, before)
    material = intel.evidence(symbol) if symbol else {}
    facts = material.get("facts", {})
    quote = (live.get("market") or {}).get(symbol, {}) if live.get("state") in {"warming", "ready"} else {}
    close = (daily.get("quotes") or {}).get(symbol, {})
    industry = quote.get("industry") or close.get("industry") or facts.get("industry") or ""
    sector = next((x for x in daily.get("sectors", []) if x["industry"] == industry), {})
    observations = [e for r in (live, daily) for e in r.get("events", []) if e["symbol"] == symbol][:6]
    reading = intel.explain(observations[0], material, sector) if observations else ""
    for doc in material.get("docs", []):
        doc["relative"] = intel_facts.relative(doc, facts)
    with db.get_db() as conn:
        queue = conn.execute("SELECT * FROM intel_queue WHERE symbol=?", (symbol,)).fetchone()
        latest = conn.execute("SELECT coalesce(max(id),0) FROM intel_inbox WHERE muted=''").fetchone()[0]
        priority = _priority(conn, live)
        recent = conn.execute("SELECT * FROM intel_queue ORDER BY last_try DESC LIMIT 8").fetchall()
        versions = conn.execute(
            "SELECT * FROM intel_plan WHERE symbol=? ORDER BY id DESC LIMIT 30", (symbol,)
        ).fetchall()
        runs = conn.execute("SELECT * FROM intel_runs ORDER BY started DESC LIMIT 10").fetchall()
    return templates.TemplateResponse(
        request=request,
        name="intel.html",
        context=dict(
            symbol=symbol,
            name=instruments.name(symbol) if symbol else "",
            msg=msg,
            view=view,
            groups=groups,
            basis=basis,
            watch=watch,
            plans=plans,
            plan=plans.get(symbol, {}),
            versions=versions,
            cfg=cfg,
            history=history,
            counts=counts,
            older=older,
            material=material,
            facts=facts,
            scopes=SCOPES,
            stages=intel.STAGES,
            sector=sector,
            industry=industry,
            driver=intel_facts.chain(industry),
            queue=queue,
            latest=latest,
            priority=priority,
            recent=recent,
            runs=runs,
            drivers=intel.indicators(symbol) if symbol else [],
            day=daily.get("day"),
            llm_ok=bool(analyzer.llm_config()["api_key"]),
            observations=observations,
            reading=reading,
        ),
    )


@router.post("/refresh")
def refresh(symbol: str = Form(..., pattern="^" + intel.SYMBOL + "$")):
    feedback = []
    intel.schedule({symbol: 9}, manual=True, feedback=feedback)
    return redirect(symbol, feedback[0])


@router.post("/subscribe")
def subscribe(
    scope: str = Form(...),
    symbols: str = Form("", max_length=400),
    industries: str = Form("", max_length=250),
    stages: list[str] = Form([]),
    cooldown: int = Form(ge=0, le=1440),
    cap: int = Form(ge=1, le=20),
):
    codes = list(dict.fromkeys(filter(None, re.split(r"[，,\s]+", symbols))))
    sectors = list(dict.fromkeys(filter(None, re.split(r"[，,\s]+", industries))))
    if (
        scope not in SCOPES
        or not set(stages) <= intel.STAGES.keys()
        or any(not re.fullmatch(intel.SYMBOL, s) for s in codes)
        or scope == "custom"
        and not (codes or sectors)
    ):
        raise HTTPException(422, "请核对订阅范围、代码与阶段")
    intel.configure(
        dict(scope=scope, symbols=codes, industries=sectors, stages=stages, cooldown=cooldown, cap=cap)
    )
    return redirect(message="订阅已保存")


@router.post("/auto")
def auto(daily: int = Form(ge=0, le=3), consent: str = Form("")):
    if daily and intel.policy()["scope"] == "off":
        raise HTTPException(422, "请先恢复订阅再授权")
    if daily and (consent != "authorize" or not analyzer.llm_config()["api_key"]):
        raise HTTPException(422, "请先配置模型并明确授权费用")
    intel.configure({"daily": daily})
    return redirect(message="已更新自动研究限额" if daily else "自动研究已关闭")


@router.post("/plan")
def plan(
    symbol: str = Form(..., pattern="^" + intel.SYMBOL + "$"),
    thesis: str = Form(..., max_length=400),
    theme: str = Form("", max_length=25),
    expected: str = Form("", max_length=300),
    due: str = Form(""),
    invalid_if: str = Form(..., max_length=300),
    floor: str = Form(""),
    basis: str = Form("close"),
):
    try:
        portfolio.save(
            symbol,
            thesis.strip(),
            theme.strip(),
            expected.strip(),
            due,
            invalid_if.strip(),
            float(floor) if floor else None,
            basis,
        )
    except ValueError:
        raise HTTPException(422, "请核对持仓、日期、失效条件和价位")
    return redirect(symbol, "持仓计划已登记", "plan")


@router.post("/review")
def review(
    symbol: str = Form(""),
    target: Literal["event", "plan"] = Form(...),
    id: int = Form(gt=0, lt=2**63),
    result: str = Form(...),
    note: str = Form("", max_length=400),
):
    with db.get_db() as conn:
        if target == "event" and result in {"已读", "有帮助", "误报", "待验证"}:
            if result == "已读":
                conn.execute("UPDATE intel_inbox SET seen=1 WHERE id=?", (id,))
            else:
                conn.execute("UPDATE intel_inbox SET seen=1,verdict=?,note=? WHERE id=?", (result, note, id))
        elif target == "plan" and result in {"兑现", "未兑现", "失效"}:
            conn.execute(
                "UPDATE intel_plan SET result=?,note=?,reviewed=? WHERE id=? AND active=1 AND result=''",
                (result, note, portfolio.stamp(intel.now_cn()), id),
            )
        else:
            raise HTTPException(422, "无效复核类型")
    return redirect(symbol, "复核已记录", "plan" if target == "plan" else "inbox")


@router.post("/driver")
def driver(
    symbol: str = Form(..., pattern="^" + intel.SYMBOL + "$"),
    day: str = Form(...),
    label: str = Form(..., max_length=30),
    unit: str = Form(..., max_length=12),
    amount: float = Form(...),
    source: str = Form(..., max_length=600),
):
    from datetime import date
    from urllib.parse import urlsplit

    now = intel.now_cn()
    try:
        url = urlsplit(source)
        when = date.fromisoformat(day)
        if (
            when > now.date()
            or not label.strip()
            or not unit.strip()
            or not intel_facts.number(amount)
            or url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
        ):
            raise ValueError()
    except ValueError:
        raise HTTPException(422, "请核对来源、数值与日期")
    with db.get_db() as conn:
        conn.execute(
            """INSERT INTO intel_drivers(symbol,recorded,day,label,amount,unit,source)
                        VALUES(?,?,?,?,?,?,?)""",
            (symbol, portfolio.stamp(now), when.isoformat(), label, amount, unit, source),
        )
    return redirect(symbol, "已记录行业指标", "drivers")


@router.get("/status")
def status(symbol: str = Query("", pattern=r"^(?:(?:00|30|60|68)[0-9]{4})?$")):
    with db.get_db() as conn:
        latest = conn.execute("SELECT coalesce(max(id),0) FROM intel_inbox WHERE muted=''").fetchone()[0]
        row = conn.execute("SELECT status,last_try FROM intel_queue WHERE symbol=?", (symbol,)).fetchone()
    return dict(latest=latest, status=row["status"] if row else "", last_try=row["last_try"] if row else "")
