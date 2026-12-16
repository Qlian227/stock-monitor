"""单条已保存分析的附属研究。独立占位、复核、发布，不写入正式判断或质量记录。"""

import json
import logging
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
"""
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


def _claim(ident, prior, model):
    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        src = _load(conn, ident)
        if not src or not _eligible(_row(conn, ident), prior):
            return None
        token = uuid.uuid4().hex
        conn.execute(
            """INSERT OR REPLACE INTO deep_reports
            (analysis_id,source_hash,ticket,status,updated,model,usage)
            VALUES(?,?,?,'focus',?,?,'{}')""",
            (ident, src.fingerprint, token, time.time(), model),
        )
        return src, token


def _run(ident, prior):
    cfg = analyzer.llm_config()
    cfg["mode"] = ai_quality.mode()
    if not cfg.get("api_key"):
        return "请先配置模型"
    model = ai_diagnostics.model_name(cfg)
    work = _claim(ident, prior, model)
    if not work:
        return "该记录已处理或不满足证据条件，未发起新请求"
    src, token = work
    usage = {"calls": 0}

    def progress(phase):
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
                n = conn.execute(
                    """UPDATE deep_reports SET status=?,updated=?,usage=?
                    WHERE analysis_id=? AND ticket=?""",
                    (phase, time.time(), json.dumps(usage), ident, token),
                ).rowcount
                if not n or _load(conn, ident) != src:
                    raise research.Rejected("source")

    reason = None
    data = None
    try:
        data = research.generate(cfg, src, usage, progress)
    except research.Rejected as exc:
        reason = str(exc) if str(exc) in REASONS else "service"
    except Exception as exc:  # noqa: BLE001 - 隔离外部回复，保留原判断
        log.warning("深度研判未完成 #%d %s", ident, type(exc).__name__)
        reason = "service"

    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if _load(conn, ident) != src:
            reason = "source"
        if reason:
            data = None
        cursor = conn.execute(
            """UPDATE deep_reports SET status=?,updated=?,reason=?,usage=?,published=?,report=?,checksum=?
            WHERE analysis_id=? AND ticket=?""",
            (
                "ready" if data else "failed",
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
            return "任务已失效，未发布"
    if not data and jobs.in_job():
        raise analyzer.LLMError("深度研判未发布，正式判断未改变")
    return (
        f"#{ident} 深度研判已生成"
        if data
        else f"#{ident} 深度研判未发布，原判断不变。" + REASONS[reason]
    )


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
        status = _status(row)
        task = jobs.find_running(_name(ident))
        result = {
            "id": ident,
            "quoted": src.quoted,
            "status": status,
            "configured": bool(analyzer.llm_config().get("api_key")),
        }
        if status == "ready":
            if row["source_hash"] != src.fingerprint:
                raise research.Rejected("source")
            draft = json.loads(row["report"])
            if row["checksum"] != research.digest([src.fingerprint, draft]):
                raise research.Rejected("source")
            research.validate(draft, src.claims)
            output = research.display(draft)
            sections = [
                {"title": title, "text": output[k]}
                for k, title in research.SECTIONS.items()
            ]
            evidence = [src.claims[k].text for k in draft["refs"]]
            result.update(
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
            result.update(
                reason=REASONS.get(key, REASONS["service"]), ticket=row["ticket"]
            )
        return result
    except Exception as exc:  # noqa: BLE001 - 隔离外部回复，保留原判断
        log.warning("深度研判读取失败 #%d %s", ident, type(exc).__name__)
        return {"status": "invalid", "id": ident}
