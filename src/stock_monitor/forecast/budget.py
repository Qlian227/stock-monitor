"""仅供离线研究命令。先显式创建总预算，再让多组实验共用同一份持久账本。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4


class BudgetError(ValueError):
    """预算不足、账本状态或服务商回执异常。不能重发。"""


@dataclass(frozen=True)
class Limits:
    requests: int
    tokens: int
    output: int

    def __post_init__(self):
        if any(type(v) is not int or not 0 < v <= 10**12 for v in asdict(self).values()) or self.output > min(
            self.tokens, 393216
        ):
            raise BudgetError("请显式设置正整数请求数、总 token 和单次输出上限，输出不能超过总额或模型限制")


@contextmanager
def _txn(path):
    # 绝不依赖 SQLite 默认的自动建库。路径拼错、预算被移走时必须拒绝。
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=10)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def create(path: Path, limits: Limits):
    path = path.resolve()
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with _txn(path) as db:
        db.execute(
            "CREATE TABLE limits(id TEXT PRIMARY KEY,requests INTEGER,tokens INTEGER,output INTEGER,stop INTEGER)"
        )
        db.execute(
            "INSERT INTO limits VALUES(?,?,?,?,0)",
            (uuid4().hex, limits.requests, limits.tokens, limits.output),
        )
        db.execute("""CREATE TABLE calls(
            id TEXT PRIMARY KEY, request TEXT NOT NULL, reserve INTEGER NOT NULL, cap INTEGER NOT NULL,
            started TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished TEXT,
            prompt INTEGER, completion INTEGER, hit INTEGER, miss INTEGER, reasoning INTEGER)""")
    return Budget(path)


def _limits(db):
    rows = db.execute("SELECT id,requests,tokens,output,stop FROM limits").fetchall()
    if len(rows) != 1:
        raise BudgetError("无唯一有效的预算配置")
    handle, requests, tokens, output, stop = rows[0]
    return handle, Limits(requests, tokens, output), stop


def _stats(db):
    calls, used, held, pending = db.execute("""
        SELECT count(*),coalesce(sum(prompt+completion),0),
            coalesce(sum(CASE WHEN finished IS NULL THEN reserve ELSE 0 END),0),
            count(*)-count(finished) FROM calls
    """).fetchone()
    return dict(calls=calls, confirmed=used, held=held, pending=pending)


def _usage(usage):
    if not isinstance(usage, dict):
        raise BudgetError("缺少回执，保留预占并停止")
    prompt, completion, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if (
        any(type(v) is not int or not 0 <= v <= 10**8 for v in (prompt, completion, total))
        or not total
        or prompt + completion != total
    ):
        raise BudgetError("用量不完整，保留预占并停止")
    hit, miss = (usage.get(k) for k in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"))
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if (
        any(
            v is not None and (type(v) is not int or not 0 <= v <= upper)
            for v, upper in ((hit, prompt), (miss, prompt), (reasoning, completion))
        )
        or hit is not None
        and miss is not None
        and hit + miss != prompt
    ):
        raise BudgetError("回执内的缓存或推理用量不匹配")
    return prompt, completion, hit, miss, reasoning


class Budget:
    def __init__(self, path: Path):
        self.path = path.resolve(strict=True)
        with _txn(self.path) as db:
            self.id, self.limits, _ = _limits(db)

    @property
    def manifest(self):
        return dict(id=self.id, **asdict(self.limits))

    def status(self):
        with _txn(self.path) as db:
            identity, limits, stop = _limits(db)
            if (identity, limits) != (self.id, self.limits):
                raise BudgetError("账本已被替换")
            return dict(**self.manifest, **_stats(db), stopped=bool(stop))

    def _check(self, db, calls, reserve):
        handle, limits, stop = _limits(db)
        if stop or (handle, limits) != (self.id, self.limits):
            raise BudgetError("账本已停止或被替换")
        stats = _stats(db)
        if stats["calls"] + calls > limits.requests:
            raise BudgetError("请求数超出剩余预算")
        if stats["confirmed"] + stats["held"] + reserve > limits.tokens:
            raise BudgetError("总 token 预占超出剩余预算")

    def preflight(self, requests):
        # 先检查分支最大请求数；逐次请求还会在同一个事务中核对输入和在途用量。
        with _txn(self.path) as db:
            self._check(db, requests, self.limits.output)

    def capped(self, payload):
        limit = payload.get("max_tokens", self.limits.output)
        if type(limit) is not int or limit <= 0:
            raise BudgetError("单次输出限制无效")
        return dict(payload, max_tokens=min(limit, self.limits.output))

    def reserve(self, case, variant, name, payload, digest):
        actual = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        if digest != actual:
            raise BudgetError("请求摘要不匹配")
        if self.capped(payload) != payload:
            raise BudgetError("缺少单次输出限制")
        # 把完整请求（含工具、约束和角色）的每个 UTF-8 字节按一个 token 预留，再为服务端模板留余量。
        # 这是本地保守估算，服务商的最终分词与价格才是账单依据。
        size = (
            len(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())
            + 1024
            + payload["max_tokens"]
        )
        identity = [case["s"], case["d"], case["style"], case["n"], variant, name]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        with _txn(self.path) as db:
            self._check(db, 1, size)
            try:
                db.execute(
                    "INSERT INTO calls(id,request,reserve,cap) VALUES(?,?,?,?)",
                    (key, digest, size, payload["max_tokens"]),
                )
            except sqlite3.IntegrityError as e:
                raise BudgetError("同一样本和阶段已经登记，禁止重复调用") from e
        return key

    def stop(self):
        with _txn(self.path) as db:
            db.execute("UPDATE limits SET stop=1 WHERE id=?", (self.id,))

    def settle(self, key, usage):
        try:
            row = _usage(usage)
        except BudgetError:
            self.stop()
            raise
        with _txn(self.path) as db:
            if _limits(db)[:2] != (self.id, self.limits):
                raise BudgetError("账本已被替换")
            record = db.execute(
                "SELECT reserve,cap FROM calls WHERE id=? AND finished IS NULL", (key,)
            ).fetchone()
            if not record:
                raise BudgetError("请求未预占或回执已结算")
            db.execute(
                """UPDATE calls SET finished=CURRENT_TIMESTAMP,prompt=?,completion=?,hit=?,miss=?,
                       reasoning=? WHERE id=?""",
                (*row, key),
            )
            overrun = sum(row[:2]) > record[0] or row[1] > record[1]
            if overrun:
                db.execute("UPDATE limits SET stop=1")
        if overrun:
            raise BudgetError("服务商回执超出预留，停止该账本所有新请求")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("init", "status", "stop"))
    cli.add_argument("path", type=Path)
    for name in ("requests", "tokens", "output"):
        cli.add_argument("--" + name, type=int)
    args = cli.parse_args()
    values = args.requests, args.tokens, args.output
    if args.operation == "init":
        ledger = create(args.path, Limits(*values))
    else:
        if any(v is not None for v in values):
            cli.error("已有预算不允许改写额度")
        ledger = Budget(args.path)
        if args.operation == "stop":
            ledger.stop()
    print(json.dumps(ledger.status(), ensure_ascii=False))


if __name__ == "__main__":
    main()
