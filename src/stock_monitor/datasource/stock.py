"""A股个股数据统一门面：K线走腾讯，快照/资金流走东财 push2delay。"""
import pandas as pd

from . import em, kline


def normalize_symbol(symbol: str) -> tuple[str, str]:
    """'600519' -> ('600519', 'sh')；支持带 sh/sz/bj 前缀或 6 位纯数字。"""
    s = symbol.strip().lower()
    if s[:2] in ("sh", "sz", "bj") and len(s) == 8:
        return s[2:], s[:2]
    if len(s) == 6 and s.isdigit():
        prefix = "sh" if s[0] in "69" else ("bj" if s[0] in "48" else "sz")
        return s, prefix
    raise ValueError(f"无法识别的 A 股代码: {symbol}")


def fetch_daily(symbol: str, bars: int = 140) -> pd.DataFrame:
    """前复权日 K（最近 N 根交易日，升序）。列: date/open/close/high/low/volume。"""
    return kline.fetch_kline(f"sh{symbol}" if normalize_symbol(symbol)[1] == "sh" else f"sz{symbol}", bars=bars, fq="qfq")


def fetch_spot(symbol: str) -> dict:
    return em.stock_spot(symbol)


def fetch_name(symbol: str) -> str:
    return em.stock_profile(symbol)["name"] or symbol


def fetch_fund_flow(symbol: str, days: int = 5) -> list[dict] | None:
    return em.fund_flow(symbol, days)
