"""中上协历史口径。只采用判断日前已公布的批次，代码表与行业表逐股互校。"""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from .library import IntegrityError, Library, encode, sha
from .reader import decode
from .sources import symbol_ok

ISSUES = json.loads(Path(__file__).with_name("capco.json").read_bytes())
OFFICIAL = "https://www.capco.org.cn/#/services/articleDetails?parentId=147&categoryId=127&expanded=116&articleUrl=zsxfb/hyfl/hyfljg/"


def issue(day):
    eligible = [
        stamp for stamp in ISSUES if 0 < (date.fromisoformat(day) - date.fromisoformat(stamp)).days <= 210
    ]
    return max(eligible, default=None)


def _trim(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def parse(code_pages, sector_pages):
    """任一版多义、重复、代码不符则丢弃该证券。行业名称不从当前行情回填。"""
    first, second = defaultdict(list), defaultdict(list)
    for no, page in enumerate(code_pages, 1):
        for row in re.split(r"(?m)^\s*(?=\d{6}(?!\d))", page):
            match = re.match(
                r"(\d{6})(?!\d)(.{1,100}?)\s+([A-S])\s+.+?(?<!\d)(\d{2})(?!\d)\s*([^\d]{1,52})",
                row.strip(),
                re.S,
            )
            if match and symbol_ok(match[1]):
                name = _trim(match[5])
                if re.fullmatch(r"[\u4e00-\u9fff、,及()]+", name):
                    first[match[1]].append((match[4], name, no))
    for no, page in enumerate(sector_pages, 1):
        number = None
        for line in page.splitlines():
            code = re.search(r"(?<!\d)(\d{6})(?!\d)", line)
            if not code:
                continue
            head = line[: code.start()]
            match = re.findall(r"(?<!\d)(\d{2})(?!\d)", head)
            if match:
                number = match[0] if len(match) == 1 else None
            if number and symbol_ok(code[1]):
                second[code[1]].append((number, no))
    agreed = {}
    for s, a in first.items():
        b = second.get(s, [])
        if len(a) == 1 and len(b) == 1 and a[0][0] == b[0][0]:
            agreed[s] = dict(code=a[0][0], name=a[0][1], pages=[a[0][2], b[0][1]])
    counts = Counter((r["code"], r["name"]) for r in agreed.values())
    # 行业只按两张表一致的数字代码分组。文字若存在不同解析，只保留无歧义的全名。
    groups = Counter(r["code"] for r in agreed.values())
    return {s: v for s, v in agreed.items() if counts[v["code"], v["name"]] * 2 > groups[v["code"]]}


def _request(stamp, document):
    if not re.fullmatch(
        r"https://sp\.capco\.org\.cn:82/file/[0-9]{6}/[0-9a-zA-Z_./-]+\.pdf", document["url"]
    ):
        raise ValueError("行业原件来源异常")
    return dict(method="GET", url=document["url"], args={}, notice=stamp, article=ISSUES[stamp]["article"])


def ingest(lib, stamp, *, files=None):
    for ix, doc in enumerate(ISSUES[stamp]["documents"]):
        spec = _request(stamp, doc)
        found = lib.latest(spec)
        if found:
            data = lib.source(found, spec)[2]
        elif files is not None:
            data = files[ix].read_bytes()
        else:
            with httpx.stream("GET", doc["url"], timeout=45, follow_redirects=False) as res:
                res.raise_for_status()
                data = bytearray()
                for chunk in res.iter_bytes(65536):
                    data.extend(chunk)
                    if len(data) > 10_000_000:
                        raise ValueError("行业原件异常")
                data = bytes(data)
        if sha(data) != doc["digest"]:
            raise IntegrityError("行业原件有变，须重新核对发布批次")
        if not found:
            lib.add(spec, data)


@lru_cache(maxsize=8)
def _groups(stamp, root, receipts):
    lib = Library(root)
    pages = []
    for key, doc in zip(receipts, ISSUES[stamp]["documents"], strict=True):
        body = lib.source(key, _request(stamp, doc))[2]
        if sha(body) != doc["digest"]:
            raise IntegrityError("原始行业名单变化")
        pages.append(decode(body, pages=300))
    members = parse(*pages)
    if len(members) < 4400 or len({m["code"] for m in members.values()}) < 55:
        raise IntegrityError("行业表比对覆盖不足")
    return members


def from_archive(lib, stamp, pinned=None):
    docs = ISSUES[stamp]["documents"]
    receipts = tuple(pinned) if pinned is not None else tuple(lib.latest(_request(stamp, d)) for d in docs)
    if len(receipts) != 2 or not all(receipts):
        raise IntegrityError("缺少指定行业原件")
    return receipts, _groups(stamp, lib.root, receipts)


def relative(panel, s, d, members):
    if s not in members:
        return None
    group = members[s]
    codes = {c for c, v in members.items() if v["code"] == group["code"] and c != s}
    t = panel.dates.index(d)
    idx = [i for i, c in enumerate(panel.symbols) if c in codes]
    if len(idx) < 8 or t < 20:
        return None
    ids = np.array(idx + [panel.symbols.index(s)])
    frame = panel.close[ids, t - 19 : t + 1] / panel.previous[ids, t - 19 : t + 1]
    complete = np.isfinite(frame).all(1) & (frame > 0).all(1)
    if not complete[-1] or complete.sum() - 1 < max(8, len(codes) * 0.8):
        return None
    rows = frame[complete]
    windows = {}
    for n in (5, 20):
        path = np.round(rows[:, -n:].prod(1) - 1, 10)
        median = float(np.median(path[:-1]))
        windows[str(n)] = dict(
            median_pct=round(median * 100, 4),
            up_share=round(float((path[:-1] > 0).mean()), 4),
            relative_pp=round(float(path[-1] - median) * 100, 4),
        )
    used = [panel.symbols[int(i)] for i in ids[complete][:-1]]
    return dict(**group, count=len(used), total=len(codes), peers_sha=sha(encode(used)), windows=windows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("library", type=Path)
    cli.add_argument("issues", nargs="+", choices=sorted(ISSUES))
    args = cli.parse_args()
    store = Library(args.library, create=True)
    for stamp in args.issues:
        ingest(store, stamp)
        print(stamp, len(from_archive(store, stamp)[1]))
