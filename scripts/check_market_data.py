"""检查当前服务实际使用的取数路径。不读自选/持仓，不触发 LLM。"""

import os
from datetime import datetime
from tempfile import TemporaryDirectory
from time import perf_counter

from stock_monitor import scanner
from stock_monitor.datasource import em, kline, local, market, stock


def main():
    errors = []

    def check(name, fetch):
        start = perf_counter()
        try:
            summary = fetch()
        except Exception as exc:
            summary = f"不可用（{type(exc).__name__}）"
            errors.append(name)
        print(f"{name:<10} {perf_counter() - start:5.2f}s  {summary}", flush=True)

    def quotes():
        symbols = ["600519", "000858", "300750", "562590"]
        try:
            rows = em.batch_spot(symbols, quick=True)
            source = "东财"
        except Exception:
            rows = kline.batch_spot(symbols)
            source = "腾讯"
        n = sum(bool(r.get("price")) for r in rows.values())
        if n != len(symbols):
            errors.append("部分报价")
        return f"{source} {n}/{len(symbols)}"

    def spot(code):
        quote = stock.fetch_spot(code)
        now = datetime.now(local.CN)
        basis = stock.spot_basis(code, quote, now, stock.analysis_day(now))
        if not basis:
            raise ValueError("价格或交易日不符")
        stamp = datetime.fromtimestamp(quote["quote_time"], local.CN)
        return f"{quote['source']} {basis} {stamp:%Y-%m-%d %H:%M:%S}"

    def daily(code):
        frame = stock.fetch_daily(code)
        return f"{frame.attrs['source']} {len(frame)} 根，截至 {frame.date.iloc[-1]}"

    def indices():
        result = market.market_overview()
        rows = result["china"] + result["overseas"]
        trends = sum(r.get("pct_change_5d") is not None for r in rows)
        if len(rows) < 8 or trends != len(rows):
            errors.append("部分指数")
        return f"{len(rows)} 个指数，{trends} 个有五日涨幅"

    def scan():
        result = scanner.market_scan()
        return f"{result['quote_date']} 有效报价 {result['pool_size']} 只，沪深目录 {result['directory_size']} 个"

    def count(items):
        if not items:
            raise ValueError("未取到数据")
        return f"{len(items)} 条"

    check("批量报价", quotes)
    for code in ("600519", "562590"):
        check(code + " 报价", lambda: spot(code))
        check(code + " 日K", lambda: daily(code))
    check("指数概览", indices)
    check("个股资金流", lambda: count(em.fund_flow("600519")))
    check("板块行情", lambda: count(em.all_boards()))
    check("二级行业资金流", lambda: count(em.industry_fund_flow()))
    check("沪深市场扫描", scan)
    check("银行板块成分股", lambda: count(em.board_constituents("BK0475", limit=100)))
    if errors:
        raise SystemExit("请检查 " + "、".join(errors))


if __name__ == "__main__":
    # 独立进程用临时目录，实测外部源时不会命中用户的收盘文件。
    with TemporaryDirectory() as folder:
        os.environ["DB_PATH"] = os.path.join(folder, "probe.db")
        main()
