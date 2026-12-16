"""自选监控设置与站内触发记录。"""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import alerts, cache, intraday, monitor
from ..config import get_settings
from ..datasource import market
from . import live

router = APIRouter(prefix="/monitor")
PAGE_SIZE = 20


class RuleEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    values: dict[str, Annotated[float, Field(gt=0, le=1_000_000, allow_inf_nan=False)]]
    enabled: bool = True

    @model_validator(mode="after")
    def check_thresholds(self):
        v = self.values
        if v.keys() - monitor.TITLES.keys():
            raise ValueError("未知提醒类型")
        if "below" in v and "above" in v and v["below"] >= v["above"]:
            raise ValueError("价格下限必须低于上限")
        if v.get("drawdown", 0) >= 100 or v.get("fall", 0) > 100:
            raise ValueError("回撤需小于 100%，跌幅不能超过 100%")
        return self


class ReadEvents(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: int = Field(gt=0, le=2**63 - 1)
    through: bool = False


@router.get("/state")
def state():
    return {
        **monitor.summary(limit=PAGE_SIZE, with_rules=True),
        "scheduler": get_settings().scheduler_enabled,
        "max_age": monitor.MAX_AGE,
        "page_size": PAGE_SIZE,
        "in_window": monitor.in_window(),
        "t_events": intraday.today_events(),
        "alerts": alerts.today_alerts(),
    }


@router.put("/rules/{symbol}")
def save_rules(symbol: Annotated[str, Path(pattern="^[0-9]{6}$")], rules: RuleEdit):
    if not monitor.save(symbol, rules.values, rules.enabled):
        raise HTTPException(404, "请先加入自选")
    return state()


@router.get("/events")
def events(before: int = Query(gt=0, le=2**63 - 1)):
    return {"events": monitor.history(before, PAGE_SIZE)}


@router.post("/events/read")
def read_events(request: ReadEvents):
    monitor.mark_read(request.id, request.through)
    return state()


@router.get("/context")
def context():
    """只返回技术面、板块和停牌信息。报价和分析徽章使用已有 /quotes。"""
    from .routes import _boards, _watchlist_rows

    _, board_state = _boards()
    _, halt_state = live.read("page:halted", lambda: cache.cached("page:halted", 600, market.halted_symbols))
    rows, loading = _watchlist_rows()
    loading = loading or "loading" in (board_state, halt_state)
    fields = ("tech", "tech_cls", "tech_title", "saved_date", "pending", "industry", "halted")
    result = {}
    for row in rows:
        board = row.get("board_today") or {}
        result[row["symbol"]] = {
            **{key: row.get(key) for key in fields},
            "volume_ratio": (row.get("indicators") or {}).get("volume_ratio"),
            "board": board.get("name"),
            "board_pct": board.get("pct_change"),
        }
    return {"loading": loading, "rows": result}
