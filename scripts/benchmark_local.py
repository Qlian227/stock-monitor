"""只读公开收盘快照和日线。测量本地计算，不包含网络、模板或浏览器耗时。"""

import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from stock_monitor import cache, instruments, research, scanner
from stock_monitor.config import get_settings
from stock_monitor.datasource import history
from stock_monitor.review import signals


def measure(fn, rounds=51):
    times = []
    for _ in range(rounds):
        start = perf_counter()
        value = fn()
        times.append((perf_counter() - start) * 1000)
    ordered = sorted(times)
    return value, {
        "轮次": rounds,
        "中位毫秒": round(median(ordered), 3),
        "P95毫秒": round(ordered[ceil(0.95 * rounds) - 1], 3),
    }


def run(folder):
    snapshot = json.loads((folder / "close-market.json").read_bytes())
    cache.store("listings:market", 300, snapshot)
    panel, cold = measure(history.panel, 1)
    _, warm = measure(history.panel)
    monthly = research.monthly_series(None, sync=False)
    result, screen = measure(lambda: research.screen(monthly))
    scan, classify = measure(lambda: scanner.market_scan(snapshot))
    instruments.search("gzmt", {})
    terms = ["600519", "白酒", "gzmt", "银行", "新能源"]
    _, search = measure(lambda: [instruments.search(q, {}) for q in terms])
    study, recalculate = measure(lambda: signals.study(panel), 1)
    return {
        "快照日期": snapshot["date"],
        "市场覆盖": len(snapshot["rows"]),
        "日线范围": [panel.dates[0], panel.dates[-1]],
        "交易日": len(panel.dates),
        "近月有效股票": result["coverage"],
        "近月各形态命中": result["counts"],
        "风格扫描去重": scan["matched"],
        "历史首次触发": {mode: v["events"] for mode, v in study["modes"].items()},
        "全市场日线首次读取毫秒": cold["中位毫秒"],
        "全市场日线热读": warm,
        "近月先涨后跌筛选及首30条": screen,
        "全市场三风格重新分类": classify,
        "五词一组的搜索": search,
        "全量重算历史信号毫秒": recalculate["中位毫秒"],
    }


if __name__ == "__main__":
    try:
        report = run(Path(get_settings().db_path).parent)
    except (OSError, ValueError, KeyError, history.HistoryUnavailable) as error:
        raise SystemExit(f"本地收盘快照或连续日线不可用，请先同步数据。{error}") from None
    print(json.dumps(report, ensure_ascii=False, indent=2))
