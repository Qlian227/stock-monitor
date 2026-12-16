"""用户可核对最近分析的输入质量。旧工具的状态未知，不按返回字符串猜测成败。"""

import json
from collections import Counter

from ..db import get_db


def summary(source):
    with get_db() as db:
        rows = db.execute(
            """SELECT snapshot FROM analyses
            WHERE source=? AND strategy_version!='mock' ORDER BY created_at DESC,id DESC LIMIT 100""",
            (source,),
        ).fetchall()
    counts, tools, errors = Counter(), Counter(), Counter()
    for row in rows:
        try:
            snap = json.loads(row["snapshot"])
            if not isinstance(snap, dict):
                continue
        except (ValueError, TypeError):
            continue
        s = snap.get("stock")
        if not isinstance(s, dict):
            continue
        counts["readable"] += 1
        for k in ("indicators", "board_today", "fund_flow", "news"):
            counts[k] += bool(s.get(k))
        audit = snap.get("audit") or {}
        counts["model"] += isinstance(audit, dict) and bool(audit.get("model") and audit.get("prompt_hash"))
        trace = snap.get("tool_calls")
        for t in trace if isinstance(trace, list) else ():
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                continue
            if type(t.get("ok")) is not bool:
                counts["unknown"] += 1
                continue
            tools[t["name"]] += 1
            errors[t["name"]] += not t["ok"]
    return dict(total=len(rows), counts=counts, tools=tools, errors=errors)
