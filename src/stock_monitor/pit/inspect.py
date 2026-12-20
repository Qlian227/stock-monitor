"""只读查阅已锁定资料。按证券和日期精确定位，不拼接后补数据。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import contrast, evidence, industry, materials, sources
from .library import IntegrityError, Library, encode, sha


@dataclass(frozen=True)
class Document:
    digest: str
    snapshot: dict


def locate(lib, symbol, asof, digest=None):
    if not sources.symbol_ok(symbol) or sources.day(asof).isoformat() != asof:
        raise ValueError("代码或日期不合规")
    with closing(lib._con()) as db:
        keys = [
            r[0] for r in db.execute("SELECT digest FROM snapshots WHERE symbol=? AND asof=?", (symbol, asof))
        ]
    if not keys:
        raise LookupError("该股在指定日期没有封存资料，不借用其他日期")
    if digest is None and len(keys) != 1:
        raise ValueError("该股当日有不同版本，须按快照摘要指定")
    if digest is not None and digest not in keys:
        raise IntegrityError("指定摘要与证券、日期不匹配")
    h = digest or keys[0]
    snap = lib.read(h)
    case = dict(s=symbol, d=asof, **{k: snap[k] for k in ("n", "style", "input")})
    evidence.validate(snap, case)
    for ident, receipt in snap["receipts"].items():
        spec, stamp, _ = lib.source(receipt)
        if sha(encode(spec)) != ident or not datetime.fromisoformat(stamp).tzinfo:
            raise IntegrityError("原始资料请求索引或时间戳错位")
    if snap["sector"]:
        stamp = industry.issue(asof)
        for item, ref in zip(industry.ISSUES[stamp]["documents"], snap["sector"], strict=True):
            if item["digest"] != sha(lib.source(ref, industry._request(stamp, item))[2]):
                raise IntegrityError("行业表复核失败")
    return Document(h, snap)


def item_name(k):
    names = {
        "profit": "归母净利润",
        "cash": "经营活动现金流",
        "core": "扣非归母",
        "revenue": "收入",
        "guidance": "公司业绩预告",
        "peers": "当期同业",
        "reaction": "披露窗口",
        "credit": "融资余额",
        "explanation": "发行人解释",
    }
    if k in names:
        return names[k]
    if re.fullmatch("notice[123]", k):
        return "公告标题 " + k[-1]
    if re.fullmatch("clause[123]", k):
        return "公告条款 " + k[-1]
    raise IntegrityError("未知证据类型")


def details(lib, document, *, deep=False):
    snap = document.snapshot
    packet = dict(pit=snap, d=snap["asof"], s=snap["symbol"], n=snap["n"], input=snap["input"])
    book = materials.cards(packet, deep=deep)
    rows = []
    for key, description in book.items():
        item = snap["facts"][key]
        if not contrast.readable(item):
            continue
        sources = []
        for ref in item["proof"]:
            spec, stamp, body = lib.source(ref)
            sources.append(dict(receipt=ref, fetched=stamp, url=spec["url"], digest=sha(body)))
        record = item.get("file")
        page = item["value"].get("page")
        rows.append(
            dict(
                key=key,
                name=item_name(key),
                role=item["role"],
                known=item["known_at"],
                period=item.get("period"),
                description=description,
                sources=sources,
                page=page,
                file=record,
                date_only=bool(record and not record["published"]),
            )
        )
    return dict(
        symbol=snap["symbol"],
        asof=snap["asof"],
        digest=document.digest,
        style=snap["style"],
        horizon=snap["n"],
        gaps=snap["gaps"],
        items=rows,
    )


def check(lib):
    with closing(lib._con()) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or db.execute("PRAGMA foreign_key_check").fetchall()
        ):
            raise IntegrityError("资料库或引用完整性校验失败")
        for h, payload in db.execute("SELECT sha,payload FROM objects"):
            if sha(payload) != h:
                raise IntegrityError("资料库存在摘要不匹配的原件")
        for receipt, q, raw, stamp, k in db.execute(
            "SELECT receipt, request_key,request,captured_at,sha FROM captures"
        ):
            spec = json.loads(raw)
            if (
                sha(encode(spec)) != q
                or sha(encode([spec, stamp, k])) != receipt
                or not datetime.fromisoformat(stamp).tzinfo
            ):
                raise IntegrityError("原始请求记录无效")
        snapshots = db.execute(
            "SELECT symbol,asof,digest FROM snapshots ORDER BY symbol,asof,digest"
        ).fetchall()
        n = db.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
        count = db.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        archived = db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
    fields = Counter()
    filtered = Counter()
    by_date = 0
    for s, d, k in snapshots:
        snap = locate(lib, s, d, k).snapshot
        for key, v in snap["facts"].items():
            fields[key] += 1
            if not contrast.readable(v):
                filtered[key] += 1
            by_date += bool("file" in v and not v["file"]["published"])
    if archived != sum(fields.values()):
        raise IntegrityError("原件与证据条数不符")
    return dict(
        objects=n,
        captures=count,
        stocks=len({r[0] for r in snapshots}),
        snapshots=len(snapshots),
        identity=sha(encode(snapshots)),
        archived=archived,
        by_date=by_date,
        fields=dict(fields),
        filtered=dict(filtered),
        displayed=archived - sum(filtered.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--check", action="store_true", help="复核原件、快照、索引、来源和可见日")
    cli.add_argument("--symbol")
    cli.add_argument("--asof")
    cli.add_argument("--digest")
    cli.add_argument("--deep", action="store_true", help="也展示仅用于深度研判的可用材料")
    opt = cli.parse_args()
    archive = Library(opt.library)
    if opt.check:
        content = check(archive)
    else:
        if not opt.symbol or not opt.asof:
            cli.error("请给出股票代码和准确判断日")
        content = details(archive, locate(archive, opt.symbol, opt.asof, opt.digest), deep=opt.deep)
    print(json.dumps(content, ensure_ascii=False, indent=2))
