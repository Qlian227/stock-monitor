"""Public, keyless close scan. Run from repository root with PYTHONPATH=src."""
import json
import time
from datetime import datetime, date
from pathlib import Path

import httpx

from stock_monitor.datasource import history, local

CALENDAR = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000001,day,,,10,"
DIRECTORY = "https://www.cninfo.com.cn/new/data/szse_stock.json"


def download(url):
    response = httpx.get(url, timeout=25, follow_redirects=True,
                         headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response


def daily(day):
    raw = download(history._DAILY_URL.format(day.replace("-", ""))).content
    codes, rows = history._parse(raw, day)
    print(day, len(codes), flush=True)
    return {f"{code:06}": row for code, row in zip(codes, rows)}


def scan(now):
    bars = download(CALENDAR).json()["data"]["sh000001"]["day"]
    dates = [date.fromisoformat(b[0]) for b in bars]
    if dates != sorted(set(dates)) or dates[-1] > now.date():
        raise ValueError("指数日期异常")
    days = [d.isoformat() for d in dates if d < now.date() or now.hour >= 16]
    if len(days) < 2 or (now.date() - date.fromisoformat(days[-1])).days > 12:
        raise ValueError("缺少近期交易日")
    if now.weekday() < 5 and now.hour >= 16 and days[-1] != now.date().isoformat():
        raise ValueError("当日指数尚未更新或休市，保留上次发布")
    day, prev = days[-1], days[-2]
    current = daily(day)
    time.sleep(history._INTERVAL)
    prior = daily(prev)
    try:
        names = {r["code"]: r["zwjc"] for r in download(DIRECTORY).json()["stockList"]
                 if r.get("category") in ("A股", "CDR")}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        names = {}
    counts = [0] * 7
    rows = []
    for code, (_, _, _, close, vol, amount, base) in current.items():
        pct = round(float(close / base - 1) * 100, 2)
        counts[0 if pct <= -7 else 1 if pct <= -3 else 2 if pct < 0 else
               3 if pct == 0 else 4 if pct < 3 else 5 if pct < 7 else 6] += 1
        if code in prior and amount >= 1e8 and prior[code][5] >= 1e8:
            rows.append([code, names.get(code) or "", close, pct,
                         round(vol / prior[code][4], 4), round(amount / 1e8, 2)])
    if len(rows) < 30:
        raise ValueError("可比样本不足")
    groups = {}
    for label, index, sign in [("放量",4,1),("缩量",4,-1),("涨幅",3,1),("跌幅",3,-1),("成交额",5,1)]:
        eligible = [r for r in rows if label == "成交额" or sign*(r[index]-(index == 4)) > 0]
        groups[label] = sorted(eligible, key=lambda r: -sign*r[index])[:30]
    return dict(day=day, prev=prev, counts=counts, size=len(rows), groups=groups,
                updated=now.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    data = scan(datetime.now(local.CN))
    out = Path("_site")
    out.mkdir(exist_ok=True)
    template = Path(__file__).with_name("index.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("/*DATA*/", payload))
