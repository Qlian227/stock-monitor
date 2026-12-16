"""抄底页需要的行业报价和市值排序，复用统一行情快照。"""
from . import listings


def industry_boards() -> dict[str, dict]:
    return {r["f14"]: {"code": r["f12"], "pct_today": r["f3"]}
            for r in listings.board_quotes() if r["level"] != "concept"}


def board_constituents(code: str, n: int = 12) -> list[dict]:
    return [{"code": r["f12"], "name": r["f14"]} for r in listings.constituents(code, "f20", n)]
