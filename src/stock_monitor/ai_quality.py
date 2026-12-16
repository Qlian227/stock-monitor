"""本账户实时分析诊断与独立、单次的只读资料修复。"""

import hashlib
import json
import math
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from . import db, jobs

SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_quality (
    seq INTEGER PRIMARY KEY,
    key TEXT UNIQUE NOT NULL, symbol TEXT NOT NULL,
    model TEXT NOT NULL, strategy_version TEXT NOT NULL,
    status TEXT NOT NULL, reason TEXT NOT NULL,
    normalized TEXT NOT NULL, analysis_id INTEGER,
    created_at TEXT NOT NULL, expires_at TEXT,
    fields TEXT NOT NULL, research TEXT, draft TEXT,
    repair_status TEXT NOT NULL DEFAULT '', repair_reason TEXT NOT NULL DEFAULT '',
    repair_at TEXT, repair_calls INTEGER NOT NULL DEFAULT 0, patch TEXT, diagnostics TEXT
);
CREATE INDEX IF NOT EXISTS idx_ai_quality_time ON ai_quality(created_at);
CREATE INDEX IF NOT EXISTS idx_ai_quality_symbol ON ai_quality(symbol,seq);
CREATE INDEX IF NOT EXISTS idx_ai_quality_expire ON ai_quality(expires_at)
    WHERE research IS NOT NULL AND repair_status!='repaired';
CREATE INDEX IF NOT EXISTS idx_ai_quality_running ON ai_quality(repair_at) WHERE repair_status='running';
"""
_MODES = ("off", "json_object", "json_schema", "strict_tool")
_STATUS = ("verified", "partial", "draft", "failed")
_FIELDS = {"confidence": "置信度", "change_reason": "结论变化依据"}
_LABELS = {
    "price": "报价（元）",
    "board_pct": "行业涨跌幅（%）",
    "rsi14": "14日相对强弱指标",
    "volume_ratio": "量比",
    "high_20d": "20日最高价（元）",
    "low_20d": "20日最低价（元）",
    "pct_change_1d": "当日涨跌幅（%）",
    "pct_change_5d": "5日涨跌幅（%）",
    "atr14": "14日平均真实波幅",
    "main_net_yuan": "当日主力净额（元）",
    **{f"ma{n}": f"{n}日均价（元）" for n in (5, 10, 20, 60)},
}


def mode():
    value = db.get_setting("ai_response_format")
    if value in _MODES:
        return value
    # 只有实际验证过的服务与模型组合默认使用原生 JSON。显式设置总是优先。
    from .analyzer import normalize_base_url
    cfg = _config()
    if (cfg.get("model") == "deepseek-flash"
            and normalize_base_url(cfg.get("base_url") or "") == "https://api.deepseek.com"):
        return "json_object"
    return "off"


def set_mode(value):
    if value not in _MODES:
        raise ValueError("不支持的结构化输出模式")
    db.set_setting("ai_response_format", value)


def endpoint_hash(cfg):
    from .analyzer import normalize_base_url

    return hashlib.sha256(normalize_base_url(cfg["base_url"]).encode()).hexdigest()


def _shift(timestamp, **delta):
    return (datetime.fromisoformat(timestamp) + timedelta(**delta)).isoformat(" ")


def _clean(conn, stamp):
    # 只读页面在无过期项时不升级为写事务。
    cutoff = _shift(stamp, days=-90)
    stale = _shift(stamp, hours=-1)
    if conn.execute("SELECT 1 FROM ai_quality WHERE created_at<=? LIMIT 1", (cutoff,)).fetchone():
        conn.execute("DELETE FROM ai_quality WHERE created_at<=?", (cutoff,))
    if conn.execute(
        """SELECT 1 FROM ai_quality WHERE research IS NOT NULL
                        AND repair_status!='repaired' AND expires_at<=? LIMIT 1""",
        (stamp,),
    ).fetchone():
        conn.execute(
            """UPDATE ai_quality SET draft=NULL,research=NULL
                        WHERE research IS NOT NULL AND repair_status!='repaired' AND expires_at<=?""",
            (stamp,),
        )
    if conn.execute(
        "SELECT 1 FROM ai_quality WHERE repair_status='running' AND repair_at<=? LIMIT 1", (stale,)
    ).fetchone():
        conn.execute(
            """UPDATE ai_quality SET repair_status='failed', draft=NULL, repair_reason='任务中断，计费未知，不重发'
                        WHERE repair_status='running' AND repair_at<=?""",
            (stale,),
        )


_TYPES = "missing null number boolean string object array"
_ENUMS = {
    "stage": "prepare request parse validate flow complete",
    "response_format": " ".join(_MODES),
    "finish_reason": "stop length content_filter tool_calls refusal missing other",
    "confidence_type": _TYPES,
    "change_type": _TYPES,
    "confidence_status": "missing empty valid out_of_range decimal_string percent_string invalid",
    "change_status": "not_required missing empty wrong_type vague contradiction unverified valid",
    "previous_decision": "buy hold avoid insufficient",
    "current_decision": "buy hold avoid insufficient",
}
FLOW_FIELDS = {
    "summary": "综合结论",
    "risks": "风险",
    "reasons": "依据",
    "counterevidence": "反向证据",
    "change_reason": "变化原因",
}
CONFIDENCE = {
    "missing": "置信度缺失",
    "empty": "置信度为空",
    "out_of_range": "置信度越界",
    "decimal_string": "置信度为小数字符串",
    "percent_string": "置信度为百分数字符串",
    "invalid": "置信度格式错误",
}
CHANGE = {
    "missing": "缺少变化依据",
    "empty": "变化依据为空",
    "wrong_type": "变化依据类型错误",
    "vague": "变化依据过于笼统",
    "contradiction": "变化依据与判断矛盾",
    "unverified": "变化依据无法核对",
}


def flow_details(items):
    if not items or not isinstance(items, list):
        return []
    from .flow_checks import CLAIMS, REASONS

    results = []
    for item in items[:30]:
        if not isinstance(item, dict):
            continue
        field, claim, code = (item.get(k) for k in ("field", "claim", "code"))
        if (
            all(isinstance(v, str) for v in (field, claim, code))
            and field in FLOW_FIELDS
            and claim in CLAIMS
            and code in REASONS
        ):
            clean = {"field": field, "claim": claim, "code": code, "reason": REASONS[code]}
            days = item.get("days")
            if type(days) is int and 1 <= days <= 99:
                clean["days"] = days
            for key in ("end_date", "conflict_date"):
                end = item.get(key)
                if isinstance(end, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end):
                    try:
                        datetime.fromisoformat(end)
                        clean[key] = end
                    except ValueError:
                        pass
            for key in ("actual_amount", "reported_amount"):
                value = item.get(key)
                if type(value) in (int, float) and abs(value) <= 1e15:
                    clean[key] = value
            results.append(clean)
    return results


def clean_diagnostics(raw):
    """诊断长期可见。只取固定枚举、有界数字与可重新生成的原因，拒收模型原句。"""
    if not raw or not isinstance(raw, dict):
        return {}
    from .decision import Decision

    data = {k: raw[k] for k, opts in _ENUMS.items() if raw.get(k) in opts.split()}
    for k in (
        "elapsed_ms",
        "calls",
        "submissions",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "tool_calls",
        "tool_errors",
    ):
        value = raw.get(k)
        if type(value) is int and 0 <= value <= 10**10:
            data[k] = value
    v = raw.get("confidence_value")
    if type(v) in (int, float) and abs(v) <= 100 and data.get("confidence_type") == "number":
        data["confidence_value"] = v
    if type(raw.get("changed")) is bool:
        data["changed"] = raw["changed"]
    if re.fullmatch("[0-9a-f]{16}", str(raw.get("prompt_hash"))):
        data["prompt_hash"] = str(raw["prompt_hash"])
    missing = raw.get("missing_fields")
    if isinstance(missing, list):
        data["missing_fields"] = [k for k in (*Decision.model_fields, "watch") if k in missing]
    if raw.get("fact_details"):
        from .ai_facts import clean_details

        data["fact_details"] = clean_details(raw["fact_details"])
    if raw.get("flow_details"):
        data["flow_details"] = flow_details(raw["flow_details"])
    return data


def record(
    symbol,
    *,
    model,
    strategy_version,
    status,
    reason="",
    draft=None,
    analysis_id=None,
    normalized=None,
    diagnostics=None,
):
    if status not in _STATUS:
        raise ValueError("未知校验状态")
    key, stamp = uuid.uuid4().hex, db.now()
    fields, research, expires = [], None, None
    secret = _config().get("api_key") or ""
    if secret and secret in str(reason):
        reason = "错误详情已隐藏"
    if secret and secret in str(model):
        model = "未识别"
    diagnostic = clean_diagnostics(diagnostics)
    if secret and secret in diagnostic.get("prompt_hash", ""):
        del diagnostic["prompt_hash"]
    if status == "draft":
        draft = _private(draft, symbol, model, strategy_version)
        fields = draft["fields"]
        research = _research(draft)
        expires = _shift(stamp, hours=24)
    else:
        draft = None
    with db.get_db() as conn:
        _clean(conn, stamp)
        if draft:
            draft["latest_id"] = _latest(conn, symbol)
        conn.execute(
            """INSERT INTO ai_quality
            (key,symbol,model,strategy_version,status,reason,normalized,analysis_id,created_at,
             expires_at,fields,research,draft,diagnostics) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                key,
                symbol,
                _safe(model, 128),
                _safe(strategy_version, 64),
                status,
                _safe(reason),
                db.dumps(["confidence"] if "confidence" in (normalized or []) else []),
                analysis_id,
                stamp,
                expires,
                db.dumps(fields),
                db.dumps(research),
                db.dumps(draft),
                db.dumps(diagnostic) if diagnostic else None,
            ),
        )
    return key


_SECRET = re.compile(
    r"(?i)https?://|bearer\b|sk-[\w-]{5,}|api[ _-]?key|authorization|traceback|"
    r"password|secret|(?:prompt|token|cookie|工具参数)\s*[:=]|[\r\n{}]"
)


def _safe(value, limit=240):
    text = str(value or "")
    return "内容已隐藏" if _SECRET.search(text) else text[:limit]


def _contains_key(item, secret):
    if isinstance(item, dict):
        return any(_contains_key(v, secret) for v in item.values())
    if isinstance(item, list):
        return any(_contains_key(v, secret) for v in item)
    return isinstance(item, str) and (item == secret or (len(secret) >= 4 and secret in item))


def _anchors(values):
    return {k: v for k, v in values.items() if k in _LABELS and type(v) in (int, float) and math.isfinite(v)}


def _private(raw, symbol, model, version):
    from .decision import Decision

    if not raw or (raw["symbol"], raw["model"], raw["version"]) != (symbol, model, version):
        raise ValueError("原分析信息不匹配")
    fields = raw["fields"]
    if not fields or not set(fields) <= _FIELDS.keys() or len(set(fields)) != len(fields):
        raise ValueError("不支持的修复字段")
    draft = {
        k: raw[k]
        for k in (
            "symbol",
            "model",
            "version",
            "prompt_hash",
            "endpoint_hash",
            "asof",
            "quote_time",
            "fields",
        )
    }
    draft["normalizations"] = ["confidence"] if "confidence" in raw.get("normalizations", []) else []
    draft["values"] = {
        k: v
        for k, v in raw["values"].items()
        if k in _LABELS and type(v) in (float, int) and math.isfinite(v)
    }
    draft["decision"] = {
        k: v for k, v in raw["decision"].items() if k in Decision.model_fields and k not in fields
    }
    previous = raw.get("previous")
    draft["previous"] = (
        {k: previous.get(k) for k in ("id", "decision", "price_at_decision", "created_at")}
        if previous
        else None
    )
    if previous and isinstance(previous.get("anchors"), dict):
        draft["previous"]["anchors"] = _anchors(previous["anchors"])
    ctx = raw["context"]
    allowed = {
        "holding": ("cost", "qty", "entry_date"),
        "flow_summary": ("streak", "previous_streak", "calendar", "end"),
        "breadth": ("up", "down"),
    }
    context = {k: ctx.get(k) for k in ("limit_up", "fundamental")}
    for k, keys in allowed.items():
        obj = ctx.get(k)
        context[k] = {f: obj[f] for f in keys if f in obj} if isinstance(obj, dict) else None
    context["fund_flow"] = [
        {
            key: row[key]
            for key in ("date", "main_net", "small_net", "mid_net", "big_net", "huge_net")
            if key in row
            and (
                type(row[key]) in (int, float)
                or (key == "date" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row[key])))
            )
        }
        for row in (ctx.get("fund_flow") or [])[-5:]
        if isinstance(row, dict)
    ]
    board = ctx.get("board_today")
    if (
        isinstance(board, dict)
        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(board.get("date")))
        and type(board.get("main_net")) in (int, float)
    ):
        context["board_today"] = {"date": board["date"], "main_net": board["main_net"]}
    summary = context.get("flow_summary")
    if summary:
        for key in ("calendar", "end"):
            dates = summary.get(key) if key == "calendar" else [summary.get(key)]
            if not isinstance(dates, list) or not all(
                re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(d)) for d in dates
            ):
                summary.pop(key, None)
    if "flow_sources" in ctx:
        from . import flow_sources

        context["flow_sources"] = flow_sources.catalog({**ctx, "evidence_day": draft["asof"]})
    if ctx.get("fact_catalog"):
        from .ai_facts import clean_catalog

        context["fact_catalog"] = clean_catalog(ctx["fact_catalog"])
    if "plan" in raw:
        from . import ai_contract, ai_plan
        cls = ai_plan._Incomplete if "confidence" in fields else ai_plan.Plan
        draft["plan"] = ai_contract._validate(cls, raw["plan"]).model_dump(exclude=set(fields))
    draft["context"] = context
    encoded = json.dumps(draft, ensure_ascii=False, allow_nan=False)
    secret = _config().get("api_key")
    if (
        len(encoded) > 16000
        or _SECRET.search(encoded.replace("{", "").replace("}", ""))
        or (secret and _contains_key(draft, secret))
    ):
        raise ValueError("临时资料无法安全留存")
    return draft


def _research(draft):
    values = draft["values"]
    return {
        "price": values.get("price"),
        "quote_time": draft["quote_time"],
        "asof": draft["asof"],
        "anchors": [f"{_LABELS[k]} {values[k]}" for k in draft["decision"]["anchors"] if k in values],
        "missing": [_FIELDS[k] for k in draft["fields"]],
    }


def _latest(conn, symbol):
    return conn.execute(
        """SELECT max(id) FROM analyses WHERE symbol=? AND source='live'
                           AND strategy_version!='mock'""",
        (symbol,),
    ).fetchone()[0]


def _blocked(conn, row, stamp, cfg, *, finishing=False):
    from .analyzer import prompt_hash

    if row["status"] != "draft":
        return "无待修复资料"
    if row["repair_calls"] and not finishing:
        return "已经提交过单次修复，不会再次请求"
    if not row["draft"] or row["expires_at"] <= stamp:
        return "临时资料已过期"
    if not cfg or not cfg.get("api_key", "").strip():
        return "请先配置模型密钥"
    draft = db.loads(row["draft"])
    if cfg["model"] != row["model"] or endpoint_hash(cfg) != draft["endpoint_hash"]:
        return "模型或服务地址已变更"
    version, symbol = row["strategy_version"], row["symbol"]
    try:
        if not re.fullmatch(r"[\w-]+", version):
            return "原策略已变更"
        signature = prompt_hash(version, strict_submission=True) if draft.get("strict_submission") else prompt_hash(version)
        if signature != draft["prompt_hash"]:
            return "原策略已变更"
    except Exception:
        return "原策略已不可用"
    if conn.execute(
        "SELECT 1 FROM ai_quality WHERE symbol=? AND seq>? LIMIT 1", (symbol, row["seq"])
    ).fetchone():
        return "已有更新的分析记录"
    previous = conn.execute(
        """SELECT id, symbol, decision, created_at, price_at_decision, snapshot FROM analyses
        WHERE symbol=? AND strategy_version=? AND source='live' AND strategy_version!='mock'
        AND decision IN ('buy','hold','avoid') ORDER BY created_at DESC,id DESC LIMIT 1""",
        (symbol, version),
    ).fetchone()
    if previous:
        from .ai_changes import previous_record

        previous = previous_record(previous)
        if "anchors" not in (draft["previous"] or {}):
            previous.pop("anchors", None)
        elif "anchors" in previous:
            previous["anchors"] = _anchors(previous["anchors"])
    if previous != draft["previous"]:
        return "上次判断已变更"
    if _latest(conn, symbol) != draft.get("latest_id"):
        return "已有更新的正式记录"
    holding = conn.execute(
        "SELECT cost_price,quantity,entry_date FROM watchlist WHERE symbol=?", (symbol,)
    ).fetchone()
    current = None
    if holding and holding[0] and holding[1]:
        current = {"cost": holding[0], "qty": holding[1], "entry_date": holding[2] or ""}
    if current != draft["context"]["holding"]:
        return "持仓资料已变更"
    return ""


def _public(conn, row, stamp, cfg):
    result = dict(row)
    result["blocked"] = _blocked(conn, row, stamp, cfg)
    result["can_repair"] = not result["blocked"]
    del result["seq"], result["draft"]
    result["diagnostics"] = clean_diagnostics(db.loads(result.get("diagnostics")))
    for field in ("normalized", "fields", "research", "patch"):
        result[field] = db.loads(result[field]) if result[field] else {}
    return result


def _filter(stamp, days, model, symbol):
    where, params = ["created_at>?"], [_shift(stamp, days=-max(1, min(int(days), 90)))]
    if model:
        where.append("model=?")
        params.append(model)
    if symbol:
        where.append("symbol=?")
        params.append(symbol)
    return " AND ".join(where), params


def _config():
    from .analyzer import llm_config

    try:
        return llm_config()
    except (TypeError, ValueError):
        return {}


def recent(symbol="", limit=30, *, days=90, model="", offset=0):
    stamp = db.now()
    where, params = _filter(stamp, days, model, symbol)
    with db.get_db() as conn:
        _clean(conn, stamp)
        rows = conn.execute(
            f"SELECT * FROM ai_quality WHERE {where} ORDER BY seq DESC LIMIT ? OFFSET ?",
            (*params, min(max(int(limit), 0), 500), max(int(offset), 0)),
        ).fetchall()
        cfg = _config() if any(r["draft"] for r in rows) else {}
        return [_public(conn, r, stamp, cfg) for r in rows]


def detail(key):
    stamp = db.now()
    with db.get_db() as conn:
        _clean(conn, stamp)
        row = conn.execute("SELECT * FROM ai_quality WHERE key=?", (key,)).fetchone()
        return _public(conn, row, stamp, _config() if row["draft"] else {}) if row else None


def for_analysis(analysis_id, symbol):
    with db.get_db() as conn:
        row = conn.execute(
            """SELECT key FROM ai_quality WHERE analysis_id=? AND symbol=?
            AND created_at>? ORDER BY seq DESC LIMIT 1""",
            (analysis_id, symbol, _shift(db.now(), days=-90)),
        ).fetchone()
        return detail(row[0]) if row else None


def _rates(counts):
    for key, numerator in (
        ("success_rate", "verified"),
        ("format_error_rate", "format_errors"),
        ("evidence_error_rate", "evidence_errors"),
    ):
        counts[key] = counts[numerator] / counts["total"] if counts["total"] else None
    return counts


def previous_price_issue(reason):
    return (
        re.fullmatch(
            r"证据校验失败，(?:reasons|risks|summary|counterevidence|change_reason) 的报价、均线数值或高低关系与行情不符",
            reason or "",
        )
        is not None
    )


def causes(diag, reason=""):
    if diag.get("current_decision") == "insufficient":
        return ["资料不足，模型暂不判断"]
    reasons = [CONFIDENCE.get(diag.get("confidence_status")), CHANGE.get(diag.get("change_status"))]
    reasons += [item["reason"] for item in diag.get("flow_details", [])]
    if diag.get("fact_details"):
        from .ai_facts import CATEGORIES

        reasons += ["事实核验 · " + CATEGORIES[item["category"]] for item in diag["fact_details"]]
    elif previous_price_issue(reason):
        reasons.append("报价或均线不符（未留明细）")
    reasons.append(
        {
            "length": "输出被截断",
            "refusal": "模型拒答",
            "content_filter": "输出被过滤",
            "missing": "结束状态缺失",
            "other": "异常结束",
        }.get(diag.get("finish_reason"))
    )
    return list(dict.fromkeys(filter(None, reasons)))


def stats(days=30, model="", symbol=""):
    """只对初次分析分类。按明确的字段缺口和本地校验诊断归因，不将服务异常归为证据错误。"""
    stamp = db.now()
    where, params = _filter(stamp, days, model, symbol)
    with db.get_db() as conn:
        _clean(conn, stamp)
        groups = conn.execute(
            f"""SELECT model,count(*) total, sum(status='verified') verified,
            sum(status='partial') partial, sum(status='draft') draft, sum(status='failed') failed,
            sum(normalized!='[]') normalized, sum(repair_calls) repair_calls,
            sum((status='draft' AND instr(fields,'"confidence"')>0)
                OR (status='failed' AND (
                    reason LIKE '%JSON 结构不合规%' OR reason LIKE '%回复中未找到 JSON%'
                    OR reason LIKE '模型未返回文本决策%' OR reason LIKE '证据校验失败，confidence%'
                    OR reason LIKE 'confidence %' OR
                    (coalesce(json_extract(diagnostics,'$.current_decision'),'')!='insufficient'
                    AND coalesce(json_extract(diagnostics,'$.confidence_status'),'valid')!='valid')))) format_errors,
            sum(status='partial' OR (status='draft' AND instr(fields,'"change_reason"')>0)
                OR (status='failed' AND (
                    reason LIKE '%未说明结论变化的依据%' OR reason LIKE '%未核实的资金说法%'
                    OR reason LIKE '证据校验失败，缺少%' OR reason LIKE '证据校验失败，引用的数值%'
                    OR reason LIKE '证据校验失败，正文未引用%' OR reason LIKE '证据校验失败，失效价%'
                    OR reason LIKE '证据校验失败，非买入%' OR reason LIKE '证据校验失败，空仓%'
                    OR reason LIKE '证据校验失败，买入%' OR reason LIKE '证据校验失败，入场条件%'
                    OR reason LIKE '证据不足，趋势买入缺少可核验财务资料%'
                    OR reason LIKE '证据校验失败，% 的报价、均线数值或高低关系与行情不符'
                    OR coalesce(json_array_length(diagnostics,'$.fact_details'),0)>0
                    OR coalesce(json_array_length(diagnostics,'$.flow_details'),0)>0
                    OR coalesce(json_extract(diagnostics,'$.change_status'),'not_required')
                        IN ('missing','empty','wrong_type','vague','contradiction')))) evidence_errors,
            sum(repair_status='repaired') repaired, sum(repair_status='failed') repair_failed,
            sum(repair_status='cancelled') repair_cancelled, sum(repair_status='running') repair_running
            FROM ai_quality WHERE {where} GROUP BY model ORDER BY total DESC, model""",
            params,
        )
        keys = [d[0] for d in groups.description if d[0] != "model"]
        by_model = [_rates(dict(row)) for row in groups]
        reasons = defaultdict(Counter)
        totals_by_reason = Counter()
        for m, raw, status, reason in conn.execute(
            f"""SELECT model,diagnostics,status,reason FROM ai_quality
                WHERE {where} AND status!='verified'""",
            params,
        ):
            items = causes(clean_diagnostics(db.loads(raw)), reason)
            if status == "partial" and not items:
                items = ["资金表述待核（未留细分原因）"]
            reasons[m].update(items)
            totals_by_reason.update(items)
        for group in by_model:
            group["top_reasons"] = reasons[group["model"]].most_common(4)
    totals = _rates({k: sum(r[k] for r in by_model) for k in keys})
    return {**totals, "by_model": by_model, "top_reasons": totals_by_reason.most_common(6)}


def _reserve(key):
    """发送前最后一次检查和持久占位。崩溃也不会对同一资料再次请求。"""
    from .ai_contract import repair_prompt

    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM ai_quality WHERE key=?", (key,)).fetchone()
        if not row:
            raise ValueError("原记录不存在")
        cfg, stamp = _config(), db.now()
        blocked = _blocked(conn, row, stamp, cfg)
        if blocked:
            raise ValueError(blocked)
        draft = db.loads(row["draft"])
        system, user = repair_prompt(draft)
        if jobs.in_job():
            jobs.stage("单次补全缺口，可能计费", cfg["timeout"])
        jobs.check_cancel()
        conn.execute(
            """UPDATE ai_quality SET repair_status='running',repair_calls=1,repair_at=?
                        WHERE key=?""",
            (stamp, key),
        )
    return draft, {**cfg, "single_attempt": True}, system, user


def _finish(key, status, reason, patch=None):
    with db.get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        stamp = db.now()
        row = conn.execute("SELECT * FROM ai_quality WHERE key=?", (key,)).fetchone()
        if not row or row["repair_status"] != "running":
            raise ValueError("修复任务已失效，不保存补丁")
        if patch is not None:
            blocked = _blocked(conn, row, stamp, _config(), finishing=True)
            if blocked:
                status, reason, patch = "failed", blocked + "，未保存补丁", None
        conn.execute(
            """UPDATE ai_quality SET repair_status=?,repair_reason=?,repair_at=?,patch=?,
                        draft=NULL,research=CASE WHEN expires_at<=? AND ?!='repaired' THEN NULL ELSE research END
                        WHERE key=?""",
            (status, reason, stamp, db.dumps(patch), stamp, status, key),
        )
    return status, reason


def repair(key, *, confirmed=False):
    from . import ai_contract, analyzer

    if confirmed is not True:
        raise ValueError("请明确确认本次可能计费的模型请求")
    jobs.check_cancel()
    item = detail(key)
    if not item or not item["can_repair"]:
        raise ValueError(item["blocked"] if item else "原记录不存在")
    owner, symbol = "AI 字段修复", item["symbol"]
    if not jobs.try_acquire_symbol(symbol, owner):
        raise ValueError("该股票已有任务在运行")
    try:
        draft, cfg, system, user = _reserve(key)
        message = "模型请求失败，计费状态未知，不会重发"
        try:
            text = analyzer.chat_llm(system, user, cfg=cfg, temperature=0)
            jobs.check_cancel()
            message = "补丁未通过原始证据和字段复核，未保存补丁"
            if not isinstance(text, str) or len(text) > 4096:
                raise ValueError
            patch = ai_contract.revalidate(draft, text)
            if set(patch) != set(draft["fields"]) or _safe(patch.get("change_reason"), 300) == "内容已隐藏":
                raise ValueError
            if cfg["api_key"] in str(patch.get("change_reason", "")):
                raise ValueError
            if jobs.in_job():
                jobs.begin_save()
            else:
                jobs.check_cancel()
        except jobs.Cancelled:
            _finish(key, "cancelled", "请求已发出，取消后不保存补丁，可能计费")
            raise
        except Exception:
            try:
                jobs.check_cancel()
            except jobs.Cancelled:
                _finish(key, "cancelled", "请求已发出，取消后不保存补丁，可能计费")
                raise
            _finish(key, "failed", message)
            raise ValueError(message) from None
        status, reason = _finish(key, "repaired", "已复核，仅保留原时点研究资料", patch)
        if status != "repaired":
            raise ValueError(reason)
        return reason
    finally:
        jobs.release_symbol(symbol, owner)
