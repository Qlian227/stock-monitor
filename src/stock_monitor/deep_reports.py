"""单条已保存分析的附属研究。独立占位、复核、发布，不写入正式判断或质量记录。"""

import json
import logging
import os
import time
import uuid

from . import ai_diagnostics, ai_quality, analyzer, jobs
from . import deep_research as research
from .db import get_db, now

log = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS deep_reports (
    analysis_id INTEGER PRIMARY KEY,
    source_hash TEXT NOT NULL,
    ticket TEXT NOT NULL,
    status TEXT NOT NULL,
    updated REAL NOT NULL,
    model TEXT NOT NULL,
    usage TEXT NOT NULL,
    reason TEXT,
    published TEXT,
    report TEXT,
    checksum TEXT
);
CREATE TABLE IF NOT EXISTS deep_attempts (
    ticket TEXT PRIMARY KEY, analysis_id INTEGER NOT NULL, status TEXT NOT NULL,
    stage TEXT NOT NULL, mode TEXT NOT NULL, updated REAL NOT NULL, usage TEXT NOT NULL,
    reason TEXT, field TEXT, rule TEXT, audit TEXT NOT NULL DEFAULT '{}', worker_pid INTEGER
);
CREATE INDEX IF NOT EXISTS deep_attempts_by_analysis ON deep_attempts(analysis_id,updated);
"""
STAGES = {"focus": "选证", "research": "撰写与本地校验", "review": "语义复核"}
RULES = {
    "scope": "所述指标不在引用范围内",
    "value": "含由程序负责呈现的数字、比较或资金方向",
    "action": "含交易操作或受限指令用语",
    "assertion": "未核实的事实断言",
    "format": "文字格式或长度不合规",
    "direction": "正文预期与选定的检验方向相反",
}
ACTIVE = ("focus", "research", "review")
EXPIRE = 600
REASONS = {
    "source": "原记录或证据已变化，无法确认本次引用。",
    "unsafe": "正文含有受限的数字、事实表述或操作指令。",
    "unsupported_wording": "正文将指标位置、方向或未经核实的事实写成了确定表述。",
    "coherence": "标题与两种解释及检验条件无法一一对应。",
    "shape": "模型提交结构不合规。",
    "scope": "文字中提到的指标缺少相应引用。",
    "premise": "推断没有明确标为假设。",
    "refs": "引用缺失或超出了当次证据目录。",
    "duplicate": "同一段引用重复或解释重复。",
    "prose": "正文包含未核实的数字、格式或长度不合规。",
    "test": "缺少可检验的条件。",
    "review": "复核响应不完整。",
    "insufficient": "模型认为现有资料不足。",
    "configuration": "当前模型设置不支持所选的严格提交方式。",
    "service": "模型请求未完成或回复不可用，费用以服务商为准。",
    "interrupted": "任务中断，无法确认计费状态。",
}
REFUSALS = {
    "unsupported": "证据不足以支持该表述",
    "conflict": "与证据口径或方向冲突",
    "vague": "解释区分度或可验证性不足",
    "action": "包含操作建议",
}
for code, label in REFUSALS.items():
    for field, title in {
        "question": "核心问题",
        **research.SECTIONS,
        "quality": "整体论证",
        "coherence": "标题、解释与检验的一致性",
    }.items():
        REASONS[f"review_{code}_{field}"] = title + "未通过复核，" + label + "。"


def _name(ident):
    return f"AI 深度研判 #{ident}"


def _load(conn, ident):
    row = conn.execute("SELECT * FROM analyses WHERE id=?", (ident,)).fetchone()
    if not row:
        return None
    try:
        record = dict(row)
        record["snapshot"] = json.loads(row["snapshot"])
        return research.source(record)
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        AttributeError,
        OverflowError,
        analyzer.LLMError,
        research.Rejected,
    ):
        return None


def _row(conn, ident):
    return conn.execute(
        "SELECT * FROM deep_reports WHERE analysis_id=?", (ident,)
    ).fetchone()


def _status(row):
    if row and row["status"] in ACTIVE and time.time() - row["updated"] > EXPIRE:
        return "interrupted"
    return row["status"] if row else "new"


def _eligible(row, prior):
    return (not row and not prior) or (
        row and _status(row) in ("failed", "interrupted") and prior == row["ticket"]
    )


def _claim(ident, prior, model, mode=""):
    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        src = _load(conn, ident)
        if not src or not _eligible(_row(conn, ident), prior):
            return None
        previous = _row(conn, ident)
        if previous:
            # 首次更新旧记录前只保留能够证实的最后一次状态，不猜测旧调用历史。
            conn.execute(
                """INSERT OR IGNORE INTO deep_attempts
                (ticket,analysis_id,status,stage,mode,updated,usage,reason)
                VALUES(?,?,?,'','',?,?,?)""",
                (
                    previous["ticket"],
                    ident,
                    _status(previous),
                    previous["updated"],
                    previous["usage"],
                    previous["reason"],
                ),
            )
            if _status(previous) == "interrupted":
                conn.execute(
                    "UPDATE deep_attempts SET status='interrupted',reason='interrupted' WHERE ticket=?",
                    (previous["ticket"],),
                )
        token = uuid.uuid4().hex
        conn.execute(
            """INSERT INTO deep_attempts
           (ticket,analysis_id,status,stage,mode,updated,usage,worker_pid) VALUES(?,?,'running','focus',?,?,'{}',?)""",
            (token, ident, mode, time.time(), os.getpid()),
        )
        conn.execute(
            """INSERT OR REPLACE INTO deep_reports
            (analysis_id,source_hash,ticket,status,updated,model,usage)
            VALUES(?,?,?,'focus',?,?,'{}')""",
            (ident, src.fingerprint, token, time.time(), model),
        )
        return src, token


def recover_interrupted():
    """仅回收超时或原进程已退出的记录。另一个存活的服务可能正在共用此库。"""
    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("""SELECT r.*,a.worker_pid FROM deep_reports r
            LEFT JOIN deep_attempts a ON a.ticket=r.ticket
            WHERE r.status IN ('focus','research','review')""").fetchall()
        for row in rows:
            if _status(row) != "interrupted":
                pid = row["worker_pid"]
                if not pid or pid <= 0:
                    continue
                try:
                    os.kill(pid, 0)
                    continue
                except ProcessLookupError:
                    pass
                except (PermissionError, OverflowError):
                    continue
            conn.execute(
                "UPDATE deep_reports SET status='interrupted',reason='interrupted' WHERE ticket=?",
                (row["ticket"],),
            )
            conn.execute(
                "UPDATE deep_attempts SET status='interrupted',reason='interrupted' WHERE ticket=?",
                (row["ticket"],),
            )


def _approved(data, audit, src):
    return (
        isinstance(audit, dict)
        and audit.get("protocol") == research.PROTOCOL
        and "experiment" in data
        and audit.get("experiment") == data["experiment"]
        and audit.get("quote_hash") == research.digest(src.quote)
        and audit.get("reviewed") == research.reviewed_digest(src, data)
        and audit.get("anchor") in data["refs"]
        and (
            not src.quote
            or (
                src.claims[audit["anchor"]].keys[0] == "price"
                and data["experiment"]["signal"] in ("price_up", "price_down")
            )
        )
        and audit.get("checks") == dict.fromkeys(research.CHECKS, "ok")
        and audit.get("refs") == data.get("refs")
    )


def _unpublished(note):
    if jobs.in_job():
        raise analyzer.LLMError("深度研判未发布，正式判断未改变")
    return note


def _run(ident, prior):
    cfg = analyzer.llm_config()
    cfg["mode"] = ai_quality.mode()
    if not cfg.get("api_key"):
        return _unpublished("请先配置模型")
    model = ai_diagnostics.model_name(cfg)
    work = _claim(ident, prior, model, cfg["mode"])
    if not work:
        return _unpublished("该记录已处理或不满足证据条件，未发起新请求")
    src, token = work
    usage = {"calls": 0}
    audit = {}

    stage = "focus"
    field = rule = ""

    def progress(phase):
        nonlocal stage
        stage = phase
        if jobs.in_job():
            jobs.stage(
                {
                    "focus": "筛选共同证据",
                    "research": "比较竞争解释",
                    "review": "独立核对研判引用",
                }[phase],
                None,
            )
        if phase != "focus":
            with get_db() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = _row(conn, ident)
                if not row or row["ticket"] != token or _status(row) not in ACTIVE:
                    raise research.Rejected("interrupted")
                n = conn.execute(
                    """UPDATE deep_reports SET status=?,updated=?,usage=?
                    WHERE analysis_id=? AND ticket=?""",
                    (phase, time.time(), json.dumps(usage), ident, token),
                ).rowcount
                tracked = conn.execute(
                    "UPDATE deep_attempts SET stage=?,usage=?,updated=?,audit=? WHERE ticket=? AND status='running'",
                    (stage, json.dumps(usage), time.time(), json.dumps(audit), token),
                ).rowcount
                if not tracked or not n or _load(conn, ident) != src:
                    raise research.Rejected("source")

    reason = None
    data = None
    try:
        data = research.generate(cfg, src, usage, progress, audit=audit)
    except research.Rejected as exc:
        reason = str(exc) if str(exc) in REASONS else "service"
        field = exc.field if exc.field in research.SECTIONS else ""
        rule = exc.rule if exc.rule in RULES else ""
    except Exception as exc:  # noqa: BLE001 - 隔离外部回复，保留原判断
        log.warning("深度研判未完成 #%d %s", ident, type(exc).__name__)
        reason = "service"

    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current = _row(conn, ident)
        if not current or current["ticket"] != token:
            return _unpublished("任务已失效，未发布")
        if _status(current) not in ACTIVE:
            reason = "interrupted"
        elif _load(conn, ident) != src:
            reason = "source"
        elif not reason and (
            not data or not _approved(data, audit, src) or stage != "review"
        ):
            reason = "review"
        if reason:
            data = None
        status = (
            "ready"
            if data
            else ("interrupted" if reason == "interrupted" else "failed")
        )
        cursor = conn.execute(
            """UPDATE deep_reports SET status=?,updated=?,reason=?,usage=?,published=?,report=?,checksum=?
            WHERE analysis_id=? AND ticket=?""",
            (
                status,
                time.time(),
                reason,
                json.dumps(usage),
                now() if data else None,
                json.dumps(data, ensure_ascii=False) if data else None,
                research.digest([src.fingerprint, data]) if data else None,
                ident,
                token,
            ),
        )
        if not cursor.rowcount:
            return _unpublished("任务已失效，未发布")
        tracked = conn.execute(
            """UPDATE deep_attempts SET status=?,stage=?,updated=?,usage=?,reason=?,field=?,rule=?,audit=?
           WHERE ticket=? AND analysis_id=? AND status='running'""",
            (
                status,
                stage,
                time.time(),
                json.dumps(usage),
                reason,
                field,
                rule,
                json.dumps(audit),
                token,
                ident,
            ),
        ).rowcount
        if not tracked:
            raise analyzer.LLMError("深度研判未发布，正式判断未改变")
    if data:
        return f"#{ident} 深度研判已生成"
    return _unpublished(f"#{ident} 深度研判未发布，原判断不变。" + REASONS[reason])


def submit(ident, prior=""):
    if not analyzer.llm_config().get("api_key"):
        return None
    with get_db() as conn:
        if not _load(conn, ident) or not _eligible(_row(conn, ident), prior):
            return None
    return jobs.submit(_name(ident), lambda: _run(ident, prior), resources=("llm",))


def panel(ident):
    """读取时也要重算引用。无法核实时整份隐藏，不能改用最新行情。"""
    if not ident:
        return None
    try:
        with get_db() as conn:
            conn.execute("BEGIN")
            src = _load(conn, ident)
            if not src:
                return None
            row = _row(conn, ident)
            attempt = (
                conn.execute(
                    "SELECT * FROM deep_attempts WHERE ticket=?", (row["ticket"],)
                ).fetchone()
                if row
                else None
            )
            count = conn.execute(
                "SELECT count(*) FROM deep_attempts WHERE analysis_id=?", (ident,)
            ).fetchone()[0]
        status = _status(row)
        task = jobs.find_running(_name(ident))
        result = {
            "id": ident,
            "quoted": src.quoted,
            "facts": research.verified_facts(src),
            "quote_baseline": src.quote,
            "status": status,
            "attempt_count": count,
            "stage": STAGES.get(attempt["stage"], "") if attempt else "",
            "usage": json.loads(row["usage"]) if row else {},
            "configured": bool(analyzer.llm_config().get("api_key")),
        }
        if status == "ready":
            if row["source_hash"] != src.fingerprint:
                raise research.Rejected("source")
            draft = json.loads(row["report"])
            if row["checksum"] != research.digest([src.fingerprint, draft]):
                raise research.Rejected("source")
            if ("experiment" in draft or attempt) and (
                not attempt
                or attempt["status"] != "ready"
                or attempt["stage"] != "review"
                or attempt["analysis_id"] != ident
                or not _approved(draft, json.loads(attempt["audit"]), src)
            ):
                raise research.Rejected("review")
            research.validate(draft, src.claims)
            output = research.display(draft)
            sections = [
                {"title": title, "text": output[k]}
                for k, title in research.SECTIONS.items()
            ]
            evidence = [src.claims[k].text for k in draft["refs"]]
            result.update(
                timing=research.time_rule(src) if "experiment" in draft else "",
                question=draft["question"],
                sections=sections,
                count=len(evidence),
                evidence=evidence,
                model=row["model"],
                published=row["published"],
                usage=json.loads(row["usage"]),
            )
        elif task or status in ACTIVE:
            result.update(status=status if status in ACTIVE else "queued", pending=True)
        elif status in ("failed", "interrupted"):
            key = "interrupted" if status == "interrupted" else row["reason"]
            if attempt and row["source_hash"] == src.fingerprint:
                audit = json.loads(attempt["audit"])
                if ids := audit.get("refs"):
                    result["evidence"] = research._basis(ids, src.claims)
                checks = audit.get("checks", {})
                result["vetoes"] = [
                    REASONS[f"review_{checks[k]}_{k}"]
                    for k in research.CHECKS
                    if checks.get(k) in REFUSALS
                ]
            result.update(
                diagnostic=" · ".join(
                    filter(
                        None,
                        (
                            research.SECTIONS.get(attempt["field"]),
                            RULES.get(attempt["rule"]),
                        ),
                    )
                )
                if attempt
                else "",
                reason=REASONS.get(key, REASONS["service"]),
                ticket=row["ticket"],
            )
        return result
    except Exception as exc:  # noqa: BLE001 - 隔离外部回复，保留原判断
        log.warning("深度研判读取失败 #%d %s", ident, type(exc).__name__)
        return {"status": "invalid", "id": ident}
