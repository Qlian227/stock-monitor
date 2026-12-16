"""账户内的模型质量记录和独立、单次授权的字段修复。"""

import hashlib
import json
import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Form, Path, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from .. import analyzer, jobs
from ..config import get_settings
from .routes import templates
from .system_routes import SHARED_MODEL_URLS

URL = "/ai/quality"
router = APIRouter(prefix=URL)
HEADERS = {"Cache-Control": "private, no-store", "Referrer-Policy": "same-origin"}
Key = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]
MODES = {"off": "兼容模式", "json_object": "JSON 对象", "json_schema": "JSON Schema", "strict_tool": "严格工具提交（Beta）"}
STATUS = {"verified": "通过核验", "partial": "资金待核", "draft": "暂存草稿", "failed": "未通过"}
REPAIRS = {"running": "修复中", "repaired": "已修复 · 只读", "failed": "修复未通过", "cancelled": "已取消"}
FIELDS = {"confidence": "模型置信度", "change_reason": "结论变化依据"}
FEEDBACK = {
    "consent": "授权无效或已失效。请重新查看资料并明确确认费用。",
    "blocked": "当前记录无法修复，请核对状态与模型设置。",
    "busy": "该股票已有分析或修复任务，请等待完成。",
    "unavailable": "未能提交任务，请核对任务栏和本条记录后再操作。",
    "cancelled": "修复任务已取消。已发给模型的请求仍可能计费。",
    "error": "修复任务未完成。请核对下方状态，系统不会自动重发。",
}
SIZE = 24
_LOCK = threading.Lock()
# 单进程一次性表单凭据。只保留摘要，令牌绝不放入 URL 或公共缓存。
_tickets: OrderedDict[str, tuple[float, bytes]] = OrderedDict()


def _identity(key):
    cfg = analyzer.llm_config()
    scope = [str(get_settings().db_path), key, cfg["base_url"], cfg["model"], cfg["api_key"]]
    return hashlib.sha256(json.dumps(scope).encode()).digest()


def _ticket(key):
    token = secrets.token_urlsafe(32)
    identity = _identity(key)
    with _LOCK:
        if len(_tickets) >= 1024:
            _tickets.popitem(last=False)
        _tickets[token] = (time.monotonic() + 900, identity)
    return token


def _redirect(key, **params):
    suffix = "?" + urlencode(params) if params else ""
    return RedirectResponse(f"{URL}/{key}{suffix}", 303, headers=HEADERS)


def _allowed():
    cfg = analyzer.llm_config()
    return bool(cfg.get("api_key")) and (
        not get_settings().shared_mode or analyzer.normalize_base_url(cfg["base_url"]) in SHARED_MODEL_URLS
    )


def _explain(reason):
    # 显示错误类型，绝不根据字段名推测原始值。
    from ..ai_quality import FLOW_FIELDS

    text = reason
    for key, label in FLOW_FIELDS.items():
        text = text.replace(f"证据校验失败，{key} 的", f"证据校验失败，{label}的")
    text = text.replace("请用 change_reason 解释前后判断与证据变化", "需用原有证据解释变化")
    text = text.replace("模型 JSON 结构不合规 confidence", "模型置信度格式不合规")
    text = text.replace("confidence ", "模型置信度").replace("confidence", "模型置信度")
    return text.replace("change_reason", "结论变化依据").replace("；", "。")


def _page(request, template, *, status_code=200, **kwargs):
    return templates.TemplateResponse(
        request,
        template,
        {
            "statuses": STATUS,
            "repairs": REPAIRS,
            "fields": FIELDS,
            "modes": MODES,
            "explain": _explain,
            **kwargs,
        },
        headers=HEADERS,
        status_code=status_code,
    )


@router.get("", response_class=HTMLResponse)
def dashboard(
    request: Request,
    q: str = Query("", pattern=r"^(?:[0-9]{6})?$"),
    model: str = Query("", max_length=128),
    days: int = Query(30, ge=1, le=90),
    page: int = Query(1, ge=1, le=10000),
):
    from .. import ai_quality

    filters = {"days": days, "model": model.strip(), "symbol": q}
    stats = ai_quality.stats(**filters)
    by_model = ai_quality.stats(days=days, symbol=q)["by_model"] if model else stats["by_model"]
    pages = max(1, (stats["total"] + SIZE - 1) // SIZE)
    page = min(page, pages)
    rows = ai_quality.recent(limit=SIZE, offset=(page - 1) * SIZE, **filters)
    return _page(
        request,
        "ai_quality.html",
        rows=rows,
        stats=stats,
        q=q,
        days=days,
        model=model.strip(),
        page=page,
        pages=pages,
        by_model=by_model,
        mode=ai_quality.mode(),
        query=urlencode({"days": days, "model": model.strip(), "q": q}),
    )


@router.post("/mode")
def set_mode(mode: Annotated[Literal["off", "json_object", "json_schema", "strict_tool"], Form()]):
    from .. import ai_quality

    ai_quality.set_mode(mode)
    return RedirectResponse("/settings?output_saved=1#ai-output", 303, headers=HEADERS)


@router.get("/{key}", response_class=HTMLResponse)
def detail(
    request: Request, key: Key, notice: str = Query("", max_length=20), job: str = Query("", max_length=8)
):
    from .. import ai_quality

    record = ai_quality.detail(key)
    if not record:
        return _page(request, "ai_detail.html", record=None, status_code=404)
    name = "ai-repair:" + key
    running = jobs.find_running(name)
    feedback = FEEDBACK.get(notice)
    if job and not running and re.fullmatch("[a-f0-9]{8}", job):
        task = jobs.get(job)
        if task and task["name"] == name:
            feedback = FEEDBACK.get(task["status"])
    from .diagnostic import view

    analysis = analyzer.get_analysis(record["analysis_id"]) if record["analysis_id"] else None
    if analysis and analysis["symbol"] != record["symbol"]:
        analysis = None
        record["analysis_id"] = None
    ready = not running and record.get("can_repair") and _allowed()
    return _page(
        request,
        "ai_detail.html",
        record=record,
        diag=view(analysis, record),
        running=running,
        feedback=feedback,
        token=_ticket(key) if ready else "",
    )


@router.post("/{key}/repair")
def repair(key: Key, consent: str = Form(""), token: str = Form("")):
    from .. import ai_quality

    with _LOCK:
        ticket = _tickets.pop(token, None)
    if consent != "once" or not ticket or ticket[0] < time.monotonic() or ticket[1] != _identity(key):
        return _redirect(key, notice="consent")
    item = ai_quality.detail(key)
    if not item or not item.get("can_repair") or not _allowed():
        return _redirect(key, notice="blocked")
    symbol = item["symbol"]
    if jobs.symbol_owner(symbol) or jobs.find_running("analyze:" + symbol):
        return _redirect(key, notice="busy")

    def task():
        jobs.stage("复核原记录及修复授权", None)
        if ticket[0] < time.monotonic() or ticket[1] != _identity(key) or not _allowed():
            raise ValueError("字段修复未完成，授权已失效")
        try:
            return ai_quality.repair(key, confirmed=True)
        except ValueError:
            raise ValueError("字段修复未完成，请查看质量记录") from None

    try:
        job_id = jobs.submit("ai-repair:" + key, task, resources=("llm",))
    except RuntimeError:
        return _redirect(key, notice="unavailable")
    return _redirect(key, job=job_id) if job_id else _redirect(key, notice="busy")
