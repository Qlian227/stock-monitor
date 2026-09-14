"""历史K线数据源：腾讯行情接口（web.ifzq.gtimg.cn）。

本网络环境下东财 push2/push2his 网关不可达，腾讯接口覆盖全部 K 线需求：
A股（支持前复权）、指数、港股、美股指数。

返回 DataFrame 列：date/open/close/high/low/volume（按日期升序），
volume 单位为手（A股）。A股 amount 腾讯基础K线不提供，指标计算只用 volume。
"""
import logging
import time

import httpx
import pandas as pd

log = logging.getLogger(__name__)

KLINE_URLS = (
    "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get",
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


def fetch_kline(tc_symbol: str, bars: int = 140, fq: str = "qfq") -> pd.DataFrame:
    """按腾讯代码拉最近 N 根日K。fq 仅对 A股/港股有效，指数与美股传空。

    主域名偶发整站 501/拒绝连接（实测突发限频失败率约 20%），proxy 域名同构兜底；
    双域名整轮失败后稍候再试一轮（2026-09-13 实测：两轮重试后最终失败 <0.1%）。
    """
    param = f"{tc_symbol},day,,,{bars},{fq}"
    payload, last_err = None, None
    for attempt in range(2):
        for url in KLINE_URLS:
            try:
                r = httpx.get(url, params={"param": param}, headers=HEADERS, timeout=15)
                r.raise_for_status()
                payload = r.json()["data"][tc_symbol]
                break
            except Exception as e:
                last_err = e
        if payload is not None:
            break
        if attempt == 0:
            time.sleep(0.6)
    if payload is None:
        raise ValueError(f"腾讯K线所有域名均失败: {tc_symbol}（{last_err}）")
    rows = payload.get(f"{fq}day") or payload.get("day") or []
    if not rows:
        raise ValueError(f"腾讯K线返回为空: {tc_symbol}")
    # 行格式: [date, open, close, high, low, volume, ...]
    records = [
        {
            "date": str(row[0]),
            "open": float(row[1]),
            "close": float(row[2]),
            "high": float(row[3]),
            "low": float(row[4]),
            "volume": float(row[5]),
        }
        for row in rows
    ]
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)
