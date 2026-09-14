"""行业板块行情数据源：板块清单与成分股清单走 push2delay clist。

板块名与全市场扫描 clist f100 落库的 industry 同源同分类、名字精确一致
（2026-09-14 实测：抄底名单 67 个去重行业 100% 命中全部 496 个行业板块）。

板块日K官方接口（push2his）在本网络整段不可达（2026-09-14 凌晨实测 https/http
均连接重置，push2/push2delay 的 kline 端点恒返回空 klines），板块走势由 bottom.py
用成分股日K（腾讯源，本网络稳定）等权合成，见 bottom._composite_trend。
"""
import logging
import time

import httpx

from .em import HEADERS

log = logging.getLogger(__name__)

_LIST_URL = "https://push2delay.eastmoney.com/api/qt/clist/get"


def _get_json(url: str, params: dict, tries: int = 2) -> dict:
    last: Exception | None = None
    for i in range(tries):
        try:
            r = httpx.get(url, params=params, headers=HEADERS, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            if i < tries - 1:
                time.sleep(0.8)
    raise ValueError(f"东财板块接口失败: {url}（{last}）")


def _diff_rows(data: dict) -> list[dict]:
    diff = data.get("diff")
    if isinstance(diff, list):
        return diff
    return list((diff or {}).values())


def industry_boards() -> dict[str, dict]:
    """全部东财行业板块 {板块名: {code, pct_today}}，分页拉全（单页上限 100）。

    pct_today 为当日涨跌幅（fltt=2 已还原百分数），休市日为最近交易日值。
    """
    out: dict[str, dict] = {}
    pn = 1
    while True:
        data = _get_json(_LIST_URL, {
            "pn": pn, "pz": 100, "po": 1, "np": 1, "fltt": 2, "invt": 2,
            "fid": "f3", "fs": "m:90+t:2", "fields": "f12,f14,f3",
        })["data"]
        for b in _diff_rows(data):
            out[str(b["f14"])] = {"code": str(b["f12"]), "pct_today": b.get("f3")}
        total = data.get("total") or 0
        rows = _diff_rows(data)
        if not rows or pn * 100 >= total:
            break
        pn += 1
    return out


def board_constituents(code: str, n: int = 12) -> list[dict]:
    """板块市值前 n 只成分股 [{code, name}]（按总市值 f20 降序）。

    供 bottom._composite_trend 合成板块等权走势；code 形如 'BK1036'。
    """
    data = _get_json(_LIST_URL, {
        "pn": 1, "pz": n, "po": 1, "np": 1, "fltt": 2, "invt": 2,
        "fid": "f20", "fs": f"b:{code}", "fields": "f12,f14",
    })["data"]
    rows = _diff_rows(data)
    return [{"code": str(r["f12"]), "name": str(r.get("f14") or r["f12"])} for r in rows[:n]]
