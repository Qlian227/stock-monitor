"""用收盘归档逐日前推检查策略匹配及事后路径。只读，不写决策，不调用模型。"""
import argparse
import csv
from pathlib import Path

from . import backfill, styles
from .datasource import history
from .review import evaluator


def replay(panel, index, symbols):
    for symbol in symbols:
        i = panel.symbols.index(symbol)
        frame = backfill._stock_days(symbol, panel, panel.dates, 1)
        for j in range(59, len(panel.dates) - 1):
            day = panel.dates[j]
            try:
                snap = backfill.backfill_snapshot(symbol, frame.iloc[:j + 1], day, {})
            except ValueError:
                continue
            # 先在截断数据上锁定策略，再读取未来路径，只计已到期的连续窗口。
            ctx = styles.classify(snap["stock"], "auto", day)
            key = ctx["selected"]
            style = styles.spec(key)
            dates = panel.dates[j:j + max(style.windows) + 1]
            _, path, _ = evaluator._local_returns(panel, i, j, len(dates))
            rows = evaluator.observe(path, dates, index, style.windows)
            for n in style.windows:
                result = rows.get(str(n))
                reference = result.get("index") if result else None
                yield {
                    "symbol": symbol, "date": day, "state": ctx["state"], "style": style.title,
                    "check": " / ".join(styles.label(c["version"]) + "·" + c["status"] for c in ctx["checks"]),
                    "horizon": n, "primary": int(n == style.primary),
                    "status": "已到期" if result else "未到期" if len(dates) <= n else "缺行情",
                    "end": result["end"] if result else "", "pct": result["pct"] if result else None,
                    "peak": result["peak"] if result else None, "drawdown": result["drawdown"] if result else None,
                    "index": reference, "excess": round(result["pct"] - reference, 2) if reference is not None else None,
                }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--symbols", required=True, help="六位代码，逗号分隔")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    panel = history.panel()
    index = evaluator._prices(evaluator.index_history(), history.cutoff())
    symbols = list(dict.fromkeys(args.symbols.split(",")))
    if set(symbols).difference(panel.symbols):
        cli.error("有代码不在本地日线中")
    rows = list(replay(panel, index, symbols))
    if not rows:
        cli.error("连续日线不足")
    with args.output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"完成 {sum(r['primary'] for r in rows)} 次逐日匹配，包含 {len(rows)} 个观察窗口")


if __name__ == "__main__":
    main()
