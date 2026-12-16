"""只验证本地已收盘的历史信号，查看、切换规则和期限都不下载行情。"""

from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from .. import instruments
from ..review import signals
from . import live
from .routes import templates

router = APIRouter()


def study():
    key, data = signals.current()
    if key is None:
        return None, "short"
    if data is not None:
        return data, "ready"
    return live.read(key, signals.precompute)


@router.get("/review/signals", response_class=HTMLResponse)
def validation(
    request: Request,
    mode: Literal["swing", "shrink", "stable", "breakout"] = "swing",
    h: Literal["1", "5", "20"] = "5",
):
    data, state = study()
    context = {"state": state, "data": data, "mode": mode, "h": h}
    if data:
        selected = data["modes"][mode]
        days = selected["daily"]
        samples = [row for row in reversed(days) if row["metrics"][h]["n"]]
        size = max([1.0, *(abs(day["metrics"][h]["mean"]) for day in samples)])
        examples = [dict(row, name=instruments.name(row["symbol"])) for row in selected["examples"]]
        context.update(
            selected=selected,
            days=days,
            result=selected["metrics"][h],
            examples=examples,
            samples=samples,
            scale=size,
        )
    return templates.TemplateResponse(request, "signals.html", context)
