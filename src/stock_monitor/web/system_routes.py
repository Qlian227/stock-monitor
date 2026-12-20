"""本地服务设置。行情同步和模型配置各自独立，打开设置页不调用任何外部服务。"""

import logging
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from .. import analyzer, cache, instruments, jobs, quotes, styles
from ..config import get_settings
from ..datasource import history, listings, local
from datetime import datetime
from ..db import get_db, now
from ..scheduler import sync_market
from .routes import _redirect, _watchlist_names, templates

SHARED_MODEL_URLS = {
    analyzer.GO_BASE,
    "https://open.bigmodel.cn/api/paas/v4",
    "https://api.openai.com/v1",
    "https://api.deepseek.com",
    "https://api.deepseek.com/v1",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
}

router = APIRouter(prefix="/settings")
log = logging.getLogger(__name__)


def _sources():
    status = history.status()
    watch = sorted(_watchlist_names())
    market = cache.peek_stale("listings:market") or {}
    boards = cache.peek_stale("listings:boards") or []
    snapshot = cache.peek_stale(quotes.key(watch)) or {}
    names = len(instruments.directory())
    rows = snapshot.get("quotes", {})
    board_day = listings.quote_day(boards[0]) if boards and boards[0].get("f124") else None
    return {
        "history": status,
        "directory": names,
        "boards": len(boards),
        "board_day": board_day,
        "markets": len(market.get("rows", [])),
        "market_source": market.get("source", "东财") if market else "待获取",
        "board_source": boards[0].get("source", "东财") if boards else "待获取",
        "shared": get_settings().shared_mode,
        "feeds": local.feed_status(),
        "saved": {k: datetime.fromtimestamp(p.stat().st_mtime, local.CN).strftime("%m-%d %H:%M:%S")
                  for k in ("indices", "market", "boards")
                  if (p := local.market_dir() / f"live-{k}.json").is_file()},
        "market_day": market.get("date"),
        "market_time": market.get("fetched"),
        "watch": len(watch),
        "priced": len(rows),
        "old": sum(bool(row.get("stale")) for row in rows.values()),
        "quote_source": snapshot.get("source"),
        "quoted": snapshot.get("time"),
        "syncing": bool(jobs.find_running("日线同步") or jobs.find_running("抄底全市场扫描")),
        "scheduler": get_settings().scheduler_enabled,
    }


@router.get("", response_class=HTMLResponse)
def settings_page(request: Request, err: str | None = None, msg: str | None = None):
    from .. import ai_quality

    cfg = analyzer.llm_config()
    key = cfg["api_key"] or ""
    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "output_mode": ai_quality.mode(),
            "output_saved": request.query_params.get("output_saved") == "1",
            "base_url": cfg["base_url"],
            "model": cfg["model"],
            "timeout": cfg["timeout"],
            "masked_key": "••••••" + (key[-4:] if len(key) > 8 else ""),
            "configured": bool(key),
            "versions": analyzer.choices(),
            "default_version": analyzer.default_version(),
            "err": err,
            "msg": msg,
            "sources": _sources(),
        },
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/sources", response_class=HTMLResponse)
def sources(request: Request):
    return templates.TemplateResponse(request, "_sources.html", {"sources": _sources()})


@router.post("/history")
def sync_history():
    if (
        jobs.find_running("抄底全市场扫描")
        or jobs.submit("日线同步", lambda: sync_market(scan=False), resources=("quote",)) is None
    ):
        return _redirect("/settings", err="已有日线同步或全市场扫描任务正在运行")
    return _redirect("/settings", msg="已提交日线同步，只补缺失或无效的交易日")


@router.post("/default-version")
def settings_default_version(version: str = Form(...)):
    version = version.strip()
    if version not in analyzer.choices():
        return _redirect("/settings", err=f"策略模板不存在，切换被拒绝: {version}")
    prev = analyzer.default_version()
    if version == prev:
        return _redirect("/settings", msg=f"默认策略版本已是 {styles.label(version)}，无需切换")
    analyzer.set_default_version(version)
    return _redirect("/settings", msg=f"默认策略版本已切换：{styles.label(prev)} → {styles.label(version)}（人工操作，已记入服务日志）")


@router.post("/{action}")
def model_settings(
    action: Literal["save", "test"],
    base_url: str = Form(""),
    model: str = Form(""),
    api_key: str = Form(""),
    llm_timeout: str = Form(""),
):
    current = analyzer.llm_config()
    testing = action == "test"
    url = analyzer.normalize_base_url(base_url.strip() or (current["base_url"] if testing else ""))
    model = model.strip() or (current["model"] if testing else "")
    key = api_key.strip()
    if get_settings().shared_mode and url not in SHARED_MODEL_URLS:
        return _redirect("/settings", err="共享版仅支持智谱、OpenAI、DeepSeek、OpenCode Go 和阿里云百炼官方 HTTPS 地址")

    try:
        addr = urlsplit(url)
        if (
            addr.scheme not in ("http", "https")
            or not addr.hostname
            or addr.username
            or addr.password
            or addr.query
            or addr.fragment
            or any(c.isspace() for c in url)
        ):
            raise ValueError
        old = urlsplit(current["base_url"])
        if (
            (addr.scheme, addr.hostname, addr.port) != (old.scheme, old.hostname, old.port)
            and current["api_key"]
            and not key
        ):
            return _redirect("/settings", err="服务地址已改变，请为新地址填写 API Key，原密钥不会转发")
    except ValueError:
        return _redirect("/settings", err="Base URL 必须是有效的 HTTP 或 HTTPS 服务地址")
    if not model:
        return _redirect("/settings", err="请填写模型名称")
    try:
        timeout = int(llm_timeout.strip() or current["timeout"])
        if not 5 <= timeout <= 600:
            raise ValueError
    except ValueError:
        return _redirect("/settings", err="超时秒数须为 5~600 的整数")
    if testing:
        cfg = {"base_url": url, "model": model, "api_key": key or current["api_key"], "timeout": timeout}
        try:
            reply = analyzer.chat_llm("你是连通性测试助手。", '请只回复 JSON: {"ok": true}', cfg=cfg)
            if not reply or not reply.strip():
                raise ValueError("模型回复为空")
        except Exception as exc:
            log.warning("LLM 连接测试失败: %s", type(exc).__name__)
            return _redirect("/settings", err="连接失败，请检查 Base URL、模型名与 API Key")
    updates = {"llm_base_url": url, "llm_model": model, "llm_timeout": str(timeout)}
    if key:
        updates["llm_api_key"] = key
    with get_db() as db:
        db.executemany(
            """INSERT INTO settings (key,value,updated_at) VALUES (?,?,?)
                          ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
            [(k, v, now()) for k, v in updates.items()],
        )
    return _redirect("/settings", msg=f"连接成功，模型 {model} 已保存并生效" if testing else "已保存")
