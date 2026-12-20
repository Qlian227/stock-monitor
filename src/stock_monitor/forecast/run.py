"""隔离回放。显式指定清单指纹及实验分支，不写分析、持仓或复盘表。"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

from .. import ai_quality, analyzer, db, deep_research, styles
from ..ai_structured import Rejected
from . import independent
from .budget import Budget, BudgetError

ARCHIVED = ("library", "computed", "incremental")
DEEP = ("independent", "challenger", "disprove", "investigate")
WITH_PACKET = ("enhanced", "challenger", "disprove", "investigate", *ARCHIVED)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if not expected or digest(data) != expected:
        raise ValueError("原始资料校验失败")
    return json.loads(data)


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    with path.open("xb") as out:
        out.write(data)
    return digest(data)


def inspect_record(record, case):
    src = deep_research._source(record, replay=True)
    if (
        not src.study
        or src.day != case["d"]
        or src.study["symbol"] != case["s"]
        or src.study["version"] != case["style"]
        or src.study["period"] != case["n"]
        or len(independent.read_path(src.study)) != 21
    ):
        raise Rejected("source")
    return src


def ordinary_dir(folder, key):
    candidates = [
        folder / v for v in ("ordinary", "ordinary-remaining") if (folder / v / "started" / key).is_file()
    ]
    if len(candidates) != 1:
        raise ValueError("找不到唯一的普通组输入")
    return candidates[0]


def perform(folder, case, variant, result, key, packets, out, *, followup=None):
    raw = checked(folder / "inputs" / key, case["input"])
    if (
        raw["as_of"] != case["d"]
        or raw["stock"]["symbol"] != case["s"]
        or styles.classify(raw["stock"], "auto", case["d"])["selected"] != case["style"]
    ):
        raise Rejected("identity")
    if variant not in DEEP:
        item = None
        if variant == "ordinary":
            record = analyzer.analyze_snapshot(raw, "auto")
        elif variant in ARCHIVED:
            from ..pit import materials
            from .candidate import ArchiveStudy
            from .prepare import read_packet

            payload = read_packet(folder, case, packets)
            study = None if variant == "library" else materials.worksheet(payload)
            context = ArchiveStudy(payload, variant, study)
            record = analyzer._analyze_snapshot(raw, "auto", experiment=context)
            item = {"record": record, "analysis": study, "archive": deep_research.digest(payload)}
        elif variant == "enhanced":
            from .candidate import ordinary

            record = ordinary(folder, case, raw, packets)
        else:
            raise ValueError("未知组别")
        record.update(id=case["id"], created_at=case["d"] + " 15:15:00", source="backfill")
        src = inspect_record(record, case)
        result.update(
            record=save(out / "records" / key, item or record),
            side=record["decision"],
            view=src.study["ordinary"][str(case["n"])],
            fingerprint=src.fingerprint,
            outlook=src.study["ordinary"],
            signature=record["snapshot"]["audit"]["prompt_hash"],
        )
    else:
        # 各深度组固定读取同一版普通分析，仅核对引用，不向模型透露普通方向。
        base_dir = ordinary_dir(folder, key)
        base = json.loads((base_dir / "results" / key).read_bytes())
        if not base["ok"] or base["input"] != case["input"]:
            raise Rejected("ordinary_failed")
        record = checked(base_dir / "records" / key, base["record"])
        src = inspect_record(record, case)
        if src.fingerprint != base["fingerprint"]:
            raise Rejected("source")
        result.update(fingerprint=src.fingerprint)
        cfg = dict(analyzer.llm_config(), mode="strict_tool")
        audit, usage = {}, {"calls": 0}

        def progress(stage):
            result["stage"] = stage

        if variant == "independent":
            report = independent.generate(cfg, src, usage, progress, audit)
            if not independent.approved(src, report, audit):
                raise Rejected("review")
        elif variant in ("disprove", "investigate"):
            from ..pit import depth
            from .prepare import read_packet

            packet = read_packet(folder, case, packets)
            if (variant == "investigate") != (followup is not None):
                raise Rejected("missing_followup")
            report = depth.generate(cfg, src, packet, usage, progress, audit, followup=followup)
            if not depth.approved(src, packet, report, audit, followup=followup):
                raise Rejected("review")
            result["p"] = report["p"]
        else:
            from .candidate import study

            report = study(folder, case, cfg, src, usage, progress, audit, packets)
            result["p"] = report["estimate"]["p"]
        result.update(
            record=save(out / "records" / key, {"report": report, "audit": audit}),
            view=report["study"]["outlook"][str(case["n"])],
            signature=audit["protocol"],
        )
    if result["view"] not in ("up", "down", "unclear"):
        raise Rejected("outlook")
    result["ok"] = True


def load_settings(path):
    # 只读取模型、地址、凭据和模式。永不复制原库，不打印配置，不允许配置变更目的地址。
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        conf = dict(
            con.execute(
                "SELECT key,value FROM settings WHERE key IN "
                "('llm_api_key','llm_model','llm_base_url','ai_response_format')"
            )
        )
    if (
        conf.get("llm_base_url", "").rstrip("/") != "https://api.deepseek.com"
        or conf.get("llm_model") != "deepseek-flash"
        or not conf.get("llm_api_key")
        or conf.get("ai_response_format") != "strict_tool"
    ):
        raise ValueError("只允许官方服务严格模式")
    os.environ.update({k.upper(): v for k, v in conf.items() if k.startswith("llm_")})


def diagnostic(exc):
    # 只持久化本地定义的类别。严禁把返回正文、内部推理或服务商错误原文带入研究报告。
    if isinstance(exc, analyzer.LLMServiceError):
        if m := re.match(r"接口返回 ([1-5][0-9]{2})，", str(exc)):
            return "http_" + m[1]
        if "连接失败" in str(exc):
            return "connection"
        if "响应结构异常" in str(exc):
            return "bad_envelope"
    kinds = (
        ("包含重复字段", "duplicate_key"),
        ("包含非有限数值", "nonfinite"),
        ("结构化提交格式异常", "invalid_call"),
        ("工具调用编号重复", "duplicate_tool"),
        ("缺少结构化提交", "missing_call"),
        ("提交次数超过一次", "extra_call"),
        ("模型暂不判断", "declined"),
        ("语法错误或多个对象", "invalid_json"),
        ("模型 JSON 结构", "invalid_shape"),
        ("证据校验失败", "contract"),
        ("达到长度限制", "truncated"),
        ("服务商过滤", "filtered"),
        ("模型拒绝回答", "refused"),
        ("超时", "timeout"),
    )
    return next(
        (kind for msg, kind in kinds if msg in str(exc)),
        "provider" if isinstance(exc, analyzer.LLMServiceError) else "rejected",
    )


def response_shape(reply):
    choices = reply.get("choices")
    if type(choices) is not list or len(choices) != 1 or not isinstance(choices[0], dict):
        return {"unexpected_choices": True}
    choice = choices[0]
    message = choice.get("message")
    if type(message) is not dict:
        return {"unexpected_message": True}
    tools = message.get("tool_calls")
    finish = choice.get("finish_reason")
    return {
        "tool_count": len(tools) if type(tools) is list else 0,
        "text": message.get("content") not in (None, ""),
        "finish": finish if finish in ("stop", "length", "content_filter", "tool_calls") else "other",
    }


_process_lock = threading.Lock()


@contextmanager
def _isolate(path):
    # 命令行回放使用进程级配置与传输代理。并发只在同一轮的样本间开启。
    if not _process_lock.acquire(blocking=False):
        raise ValueError("同一进程内不可并行运行两个评测")
    settings = {"DB_PATH": str(path), "SCHEDULER_ENABLED": "false"}
    before = {k: os.environ.get(k) for k in (*settings, "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")}
    try:
        os.environ.update(settings)
        analyzer.get_settings.cache_clear()
        if Path(analyzer.get_settings().db_path).resolve() != path or path.exists():
            raise ValueError("未隔离数据库")
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        analyzer.get_settings.cache_clear()
        _process_lock.release()


def run(
    folder,
    design_hash,
    variant,
    workers,
    packets=None,
    untouched=False,
    *,
    investigation=None,
    library=None,
    budget: Budget | None = None,
    settings_from=None,
):
    if (
        variant not in ("ordinary", "enhanced", *ARCHIVED, *DEEP)
        or type(workers) is not int
        or not 1 <= workers <= 6
    ):
        raise ValueError("实验分支或并发度不合法")
    # 历史资料复验会先通过 market_dir 读取缓存配置。必须在任何此类操作前锁定全新的数据库。
    folder = folder.resolve()
    if any((folder / f).exists() for f in ("stopped.json", "stopped-prices.json", "stopped-score.json")):
        raise ValueError("评测已终止封存，禁止补跑或续费")
    out = folder / (variant + "-remaining" if untouched else variant)
    path = out / "isolated.sqlite"
    with _isolate(path):
        return _execute(
            folder,
            design_hash,
            variant,
            workers,
            packets,
            untouched,
            investigation,
            library,
            out,
            path,
            budget,
            settings_from,
        )


def _execute(
    folder,
    design_hash,
    variant,
    workers,
    packets,
    untouched,
    investigation,
    library,
    out,
    path,
    budget,
    settings_from,
):
    plan = checked(folder / "design.json", design_hash)
    if not plan.get("diagnostic") and any(
        (folder / f).exists() for f in ("labels.json", "score.json", "submissions.json")
    ):
        raise ValueError("正式实验已封存或读取后验，禁止追加模型请求")
    if "forward" in plan:
        from ..pit.design import forward_stamp

        if any((folder / name).exists() for name in ("submissions.json", "maturity", "labels.json")):
            raise ValueError("前向实验已封存或到期")
        forward_stamp(plan["days"][-1])
    if variant in (*ARCHIVED, "disprove") or "forward" in plan:
        from ..pit.freeze import validate_version

        validate_version(folder, design_hash, packets)
    if variant in WITH_PACKET:
        index = checked(folder / "packets.json", packets)
        if index["design"] != design_hash:
            raise ValueError("基准与设计不符")
    remaining = plan["rows"]
    followups = {}
    if variant == "investigate":
        from ..pit.investigation import inputs

        if not investigation or not library or ((folder / "labels.json").exists() and not plan["diagnostic"]):
            raise ValueError("补查须在结算前指定原件和独立方案")
        followups = inputs(folder, investigation, design_hash, packets, library)
        remaining = [c for c in remaining if f"{c['id']:03d}.json" in followups]
    elif investigation or library:
        raise ValueError("补查参数不可用于原试验")
    if not remaining:
        raise ValueError("空样本清单")
    ids = set()
    identities = set()
    for case in remaining:
        key = case["s"], case["d"], case["style"], case["n"]
        if key in identities or type(case["id"]) is not int or case["id"] in ids:
            raise ValueError("清单包含重复的样本或编号")
        identities.add(key)
        ids.add(case["id"])
        checked(folder / "inputs" / f"{case['id']:03d}.json", case["input"])
    if variant in DEEP:
        for i in ids:
            key = f"{i:03d}.json"
            if not (ordinary_dir(folder, key) / "results" / key).is_file():
                raise ValueError("先完成普通组，禁止使用不完整的历史证据")
    if untouched:
        previous = folder / variant
        original = json.loads((previous / "version.json").read_bytes())
        if (
            original["design"] != design_hash
            or original.get("packets") != packets
            or original.get("investigation") != investigation
        ):
            raise ValueError("实验设计变化")
        remaining = [r for r in remaining if not (previous / "started" / f"{r['id']:03d}.json").exists()]
        if not remaining:
            raise ValueError("所有样本已经启动")
    if not isinstance(budget, Budget):
        raise BudgetError("未指定独立的共享账本，不调用模型")
    maximum = len(remaining) * (3 if variant in DEEP else 1)
    print(
        f"本组 {len(remaining)} 个样本，至多 {maximum} 次请求，单次输出不超过 {budget.limits.output} token",
        flush=True,
    )
    budget.preflight(maximum)
    if untouched and original.get("budget") != budget.manifest:
        raise BudgetError("不能为同组未启动的样本更换预算")
    if settings_from:
        load_settings(settings_from)
        analyzer.get_settings.cache_clear()
    out.mkdir(mode=0o700)
    for d in ("records", "results", "started"):
        (out / d).mkdir()
    # 命令仅能使用单独的新数据库，杜绝误用服务设置或调用定时任务。
    if Path(analyzer.get_settings().db_path).resolve() != path or path.exists():
        raise ValueError("未隔离数据库")
    db.init_db()
    ai_quality.set_mode("strict_tool")
    cfg = analyzer.llm_config()
    if (
        not cfg["api_key"]
        or cfg["model"] != plan["model"]
        or cfg["model"] != "deepseek-flash"
        or cfg["base_url"].rstrip("/") != "https://api.deepseek.com"
        or plan["mode"] != ai_quality.mode()
    ):
        raise ValueError("服务配置与设计不符")
    root = Path(__file__).resolve().parents[1]
    files = {
        str(f.relative_to(root)): digest(f.read_bytes())
        for f in sorted(root.rglob("*"))
        if f.suffix in (".py", ".md") or f.name == "capco.json"
    }
    if untouched and original.get("files") != files:
        raise ValueError("程序已变化，不能把不同版本的运行并在一起")
    version = save(
        out / "version.json",
        dict(
            design=design_hash,
            files=files,
            variant=variant,
            model=cfg["model"],
            mode=ai_quality.mode(),
            budget=budget.manifest,
            packets=packets,
            **({"investigation": investigation} if investigation else {}),
        ),
    )
    original, local, stop = analyzer._post_chat, threading.local(), threading.Event()
    abort = threading.Event()

    def post(conf, payload):
        r = local.result
        name = payload["tools"][0]["function"]["name"]
        if not conf.get("single_attempt") or name in r["calls"] or abort.is_set():
            raise Rejected("stop")
        if conf["api_key"] and conf["api_key"] in json.dumps(payload, ensure_ascii=False):
            raise Rejected("unsafe")
        payload = budget.capped(payload)
        signature = deep_research.digest(payload)
        try:
            reservation = budget.reserve(r, variant, name, payload, signature)
            r["stage"] = name
            r["calls"].append(name)
            r["requests"].append(signature)
            save(out / "started" / (str(r["id"]) + "-" + name + ".stage"), dict(request=signature))
            reply = original(conf, payload)
            usage = reply.get("usage")
            budget.settle(reservation, usage)
            save(
                out / "started" / (str(r["id"]) + "-" + name + ".receipt"),
                {
                    "request": signature,
                    "response": deep_research.digest(reply),
                    "shape": response_shape(reply),
                    **{k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                },
            )
            r["receipts"] += 1
            r["tokens"] += usage["total_tokens"]
        except Exception:
            stop.set()
            abort.set()
            # 网络中断、回执异常等均不能释放预占或自动重试。其他组也不再领取新请求。
            budget.stop()
            raise
        if response_shape(reply).get("finish") == "length":
            stop.set()
            abort.set()
            budget.stop()
        return reply

    def one(case):
        if stop.is_set():
            return
        start = time.monotonic()
        key = f"{case['id']:03d}.json"
        r = local.result = dict(
            **case,
            stage=variant,
            version=version,
            view="blocked",
            ok=False,
            calls=[],
            tokens=0,
            receipts=0,
            requests=[],
        )
        save(out / "started" / key, r)
        try:
            if stop.is_set():
                raise Rejected("stop")
            perform(folder, case, variant, r, key, packets, out, followup=followups.get(key))
        except Exception as exc:
            r.update(view="blocked", ok=False)
            r.pop("p", None)
            r["reason"] = str(exc)[:100] if isinstance(exc, Rejected) else type(exc).__name__
            if isinstance(exc, BudgetError):
                print(f"预算停止请求，{exc}", flush=True)
            if isinstance(exc, Rejected):
                r.update(field=exc.field, rule=exc.rule)
            if isinstance(exc, analyzer.LLMError):
                r["diagnostic"] = diagnostic(exc)
            if isinstance(exc, analyzer.LLMServiceError):
                # 保留已完成取证的个股。传输异常已在请求边界冻结账本。
                # 鉴权、额度、协议错误或未知来源错误则禁止继续发出任何阶段。
                stop.set()
                problem = r.get("diagnostic", "")
                if problem not in ("timeout", "connection", "bad_envelope") and not problem.startswith(
                    "http_5"
                ):
                    abort.set()
            elif not isinstance(exc, (Rejected, analyzer.LLMError)):
                stop.set()
                abort.set()
        r["seconds"] = round(time.monotonic() - start, 2)
        save(out / "results" / key, r)
        print(variant, key, r["ok"], r.get("reason", ""), r["tokens"], r["seconds"], flush=True)

    analyzer._post_chat = post
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, remaining))
    finally:
        analyzer._post_chat = original
    if stop.is_set():
        raise RuntimeError("本组已停止，失败和在途用量保留，请检查共享账本")


def main(argv=None):
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("variant", choices=["ordinary", "enhanced", *ARCHIVED, *DEEP])
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--packets")
    cli.add_argument("--untouched", action="store_true")
    cli.add_argument("--settings-from", type=Path, help="仅读本机配置，不复制服务数据库")
    cli.add_argument("--investigation", help="补查方案摘要")
    cli.add_argument("--library", type=Path, help="补查须独立复算逐日资料")
    funding = cli.add_mutually_exclusive_group(required=True)
    funding.add_argument("--budget", type=Path, help="事先创建的共享研究预算账本。缺失时禁止请求")
    funding.add_argument("--preview", action="store_true", help="只按清单计算请求上限，不读凭据，不计费")
    args = cli.parse_args(argv)
    if args.preview:
        plan = checked(args.folder / "design.json", args.sha256)
        count = len(plan["rows"])
        stages = 3 if args.variant in DEEP else 1
        print(
            f"只读预览，按全量 {count} 只、每只最多 {stages} 次，合计至多 {count * stages} 次请求。"
            "不会读取模型配置、发起请求或续跑。"
        )
        return
    budget = Budget(args.budget)
    run(
        args.folder.resolve(),
        args.sha256,
        args.variant,
        args.workers,
        args.packets,
        args.untouched,
        investigation=args.investigation,
        library=args.library,
        budget=budget,
        settings_from=args.settings_from,
    )


if __name__ == "__main__":
    main()
