"""市场研究与机会发现。"""

import logging
import re
from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import cache, research
from ..datasource import listings
from . import live
from .routes import _watchlist_names, templates

log = logging.getLogger(__name__)
router = APIRouter()
_BOARD_CODE_RE = re.compile(r"^BK[0-9]{4,6}$")


@router.get("/research", response_class=HTMLResponse)
def research_page(request: Request):
    return templates.TemplateResponse(request, "research.html", {"watching": sorted(_watchlist_names())})


@router.get("/research/directions")
def research_directions(compact: bool = False):
    if not compact:
        # 同时加载成分股报价，避免等板块报价返回后再开始。
        live.read("listings:market", listings.market_snapshot)
    try:
        return JSONResponse({"rows": research.directions(compact=compact)})
    except Exception as exc:
        log.warning("板块强度暂不可用: %s", str(exc)[:150])
        return JSONResponse({"error": "暂时无法获取板块行情"}, status_code=503)


@router.get("/research/leaders/{code}")
def research_leaders(code: str):
    if not _BOARD_CODE_RE.fullmatch(code):
        return JSONResponse({"error": "无效板块代码"}, status_code=400)
    try:
        return JSONResponse(research.leaders(code))
    except Exception as exc:
        log.warning("查询板块成分股失败: %s", str(exc)[:150])
        return JSONResponse({"error": "暂时无法取得这个板块的沪深成分股"}, status_code=503)


@router.get("/opportunities", response_class=HTMLResponse)
def opportunities_page(request: Request):
    month = research.current_month()
    mode = request.query_params.get("mode", "swing")
    first = None
    if (
        month
        and mode in research.LABELS
        and len(request.query_params.multi_items()) <= 1
        and set(request.query_params) <= {"mode"}
    ):
        first = research.screen(month, mode=mode)
    return templates.TemplateResponse(
        request,
        "opportunities.html",
        {
            "watching": sorted(_watchlist_names()),
            "labels": research.LABELS,
            "first": first,
        },
    )


def ensure_month(*, sync=False):
    """首页静默预热只读本地文件。真正打开选股页才允许补齐缺日。"""
    key = "research:month"
    ready = research.current_month()
    if ready is not None:
        return ready, "ready"

    def progress(done, total):
        cache.store("research:progress", 900, {"done": done, "total": total})

    def load():
        if sync:
            progress(0, 21)
            return research.monthly_series(progress)
        return research.monthly_series(None, sync=False)

    def populate():
        return cache.cached(key, 600, load)

    if sync:
        return live.read(key, populate)
    if not cache.peek("listings:market") and not listings.has_saved_market():
        return None, "loading"
    # 独立的失败退避。缺少本地文件时不能让选股页也跟着等待重试。
    return live.read("research:preload", lambda: cache.cached("research:preload", 1, populate))


@router.get("/opportunities/screen")
def screen(
    mode: Literal["swing", "shrink", "stable", "breakout"] = "swing",
    rise: int = Query(20, ge=5, le=100),
    drop: int = Query(10, ge=5, le=80),
    sort: Literal["drop", "rise", "from_peak", "rebound", "volume", "gain"] | None = None,
    q: str = Query("", max_length=64),
    page: int = Query(1, ge=1),
    still: bool = False,
    board: str = "",
    watching: bool = False,
):
    if board and not _BOARD_CODE_RE.fullmatch(board):
        return JSONResponse({"error": "无效板块代码"}, status_code=400)
    if sort == "gain" and mode != "breakout":
        return JSONResponse({"error": "突破幅度仅用于放量突破"}, status_code=422)
    month, state = ensure_month(sync=True)
    if state == "failed":
        problem = (
            "暂时无法核实市场快照，请检查网络。"
            if cache.failed("listings:market")
            else "收盘日线尚未齐全或未通过校验。"
        )
        return JSONResponse({"error": problem + "请在 30 秒后重试。"}, status_code=503)
    if state == "loading":
        return JSONResponse(cache.peek("research:progress") or {"done": 0, "total": 21}, status_code=202)
    selected, allowed = None, None
    if board:
        try:
            selected = next(iter(research.directions(code=board)), None)
            if not selected:
                return JSONResponse({"error": "找不到这个板块，请重新选择"}, status_code=404)
            members = research.leaders(board)
            if members["day"] != selected["day"] or selected["day"] < month.dates[-1]:
                raise ValueError("成分股与板块日期不一致")
            allowed = {r["symbol"] for r in members["rows"]}
        except Exception as exc:
            log.warning("板块范围查询失败 %s: %s", board, str(exc)[:150])
            return JSONResponse(
                {"error": "暂时无法核对板块成分股，请稍后重试或切换到全部沪深 A 股"}, status_code=503
            )
    if watching:
        watchlist = set(_watchlist_names())
        allowed = watchlist if allowed is None else allowed & watchlist
    data = research.screen(month, mode, rise, drop, q, still, sort, page, allowed=allowed)
    return JSONResponse({**data, "board": selected})
