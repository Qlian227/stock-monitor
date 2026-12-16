"""复盘夹具，显式注入独立的交易日历和模型身份。"""

import json

import pandas as pd

from stock_monitor.review import stats


def local_review(monkeypatch):
    days = pd.bdate_range("2026-01-05", "2026-12-11").strftime("%Y-%m-%d").tolist()
    monkeypatch.setattr(stats, "model_identity", lambda: ("test-a", {"v1": "hash-v1", "v2": "hash-v2"}))
    monkeypatch.setattr(stats, "index_prices", dict)
    monkeypatch.setattr(stats, "today", lambda: days[-1])
    monkeypatch.setattr(stats.history, "closed_days", lambda: days)
    monkeypatch.setattr(stats.history, "cutoff", lambda: days[-1])
    return days


def snapshot(day, version="v1", stock=None):
    return json.dumps(
        {
            "audit": {
                "model": "test-a",
                "asof": day[:10],
                "quality": "verified",
                "prompt_hash": f"hash-{version}",
            },
            "stock": stock or {},
        }
    )
