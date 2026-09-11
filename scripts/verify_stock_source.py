"""个股数据源真实数据验证。

用法: uv run python scripts/verify_stock_source.py [symbol]
"""
import sys

import akshare as ak

from stock_monitor.datasource import stock
from stock_monitor.indicators import indicators_snapshot

symbol = sys.argv[1] if len(sys.argv) > 1 else "600519"

print(f"=== 1. 日K ({symbol})")
df = stock.fetch_daily(symbol)
print(df.tail(3).to_string())
print(f"行数: {len(df)}")

print(f"\n=== 2. 指标快照 ({symbol})")
snap = indicators_snapshot(df)
for k, v in snap.items():
    print(f"  {k}: {v}")

print(f"\n=== 3. 实时快照 ({symbol})")
print(" ", stock.fetch_spot(symbol))

print(f"\n=== 4. 名称: {stock.fetch_name(symbol)}")

print(f"\n=== 5. 资金流近3日")
for row in (stock.fetch_fund_flow(symbol, days=3) or [])[-3:]:
    print(" ", row)

print("\n=== 6. 个股新闻 top3 (akshare stock_news_em)")
try:
    news = ak.stock_news_em(symbol=symbol)
    print("  columns:", list(news.columns))
    for _, row in news.head(3).iterrows():
        print(" ", row.get("发布时间", ""), row.get("新闻标题", ""))
except Exception as e:
    print(f"  新闻接口失败（可降级）: {type(e).__name__}: {e}")

print("\n=== 7. 交易日历 (akshare tool_trade_date_hist_sina)")
try:
    cal = ak.tool_trade_date_hist_sina()
    days = [str(d) for d in cal["trade_date"]]
    print(f"  总交易日: {len(days)}, 最近3个: {days[-3:]}")
except Exception as e:
    print(f"  交易日历失败（可降级）: {type(e).__name__}: {e}")
