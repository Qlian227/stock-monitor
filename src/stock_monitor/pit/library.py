"""公开资料归档。原始响应按摘要只追加，抓取时间和对外公告日期分别记录。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from ..datasource import disclosure as feed
from ..datasource.local import CN
from ..forecast.archive import CASH

SH = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
SZ = "https://www.szse.cn/api/report/ShowReport"
PDF = r"https://static\.cninfo\.com\.cn/finalpage/([0-9]{4}-[0-9]{2}-[0-9]{2})/[0-9]+\.[Pp][Dd][Ff]"
MIRROR = r"https://pdf\.dfcfw\.com/pdf/H2_AN[0-9]{12,24}_1\.pdf"
ENDPOINTS = {
    "GET": {feed.LIST, feed.BODY, CASH, SH, SZ},
    "POST": {feed.CNINFO + "information/topSearch/query", feed.CNINFO + "hisAnnouncement/query"},
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS objects(
 sha TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS captures(
 receipt TEXT PRIMARY KEY, request_key TEXT NOT NULL, request TEXT NOT NULL,
 captured_at TEXT NOT NULL, sha TEXT NOT NULL REFERENCES objects(sha));
CREATE INDEX IF NOT EXISTS by_request ON captures(request_key,captured_at);
CREATE TABLE IF NOT EXISTS snapshots(
 digest TEXT PRIMARY KEY REFERENCES objects(sha),
 symbol TEXT NOT NULL, asof TEXT NOT NULL, revision TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS asof_history ON snapshots(symbol,asof,revision);
CREATE TABLE IF NOT EXISTS evidence(
 digest TEXT NOT NULL REFERENCES snapshots(digest), fact_key TEXT NOT NULL, known_at TEXT NOT NULL,
 period TEXT, family TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(digest,fact_key));
"""


class IntegrityError(ValueError):
    """原件不可信时中止，不能伪装成资料缺失。"""


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def now():
    return datetime.now(CN).isoformat(timespec="microseconds")


def _put(con, body):
    key = sha(body)
    con.execute("INSERT OR IGNORE INTO objects VALUES(?,?)", (key, body))
    if con.execute("SELECT payload FROM objects WHERE sha=?", (key,)).fetchone()[0] != body:
        raise IntegrityError("已归档的原件发生变化")
    return key


class Library:
    """独立于服务数据库。一个档案可被多次设计复用，每个设计锁住具体原件。"""

    def __init__(self, root, *, create=False):
        self.root = Path(root).resolve()
        self.file = self.root / "archive.sqlite3"
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with closing(self._con("rwc")) as db:
                db.executescript(SCHEMA)
            self.file.chmod(0o600)
        if not self.file.is_file():
            raise FileNotFoundError("尚未建立历史资料库")

    def _con(self, mode="ro"):
        con = sqlite3.connect(self.file.as_uri() + "?mode=" + mode, uri=True, timeout=30)
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def add(self, spec, body):
        if not body or len(body) > 24_000_000:
            raise ValueError("原件为空或过大")
        q = encode(spec)
        with closing(self._con("rw")) as db, db:
            stamp = now()
            key = _put(db, body)
            receipt = sha(encode([spec, stamp, key]))
            # 并发采集相同原件时，精确到微秒仍可能重合。只允许所有内容完全一致的幂等写入。
            record = (receipt, sha(q), q.decode(), stamp, key)
            db.execute("INSERT INTO captures VALUES(?,?,?,?,?) ON CONFLICT(receipt) DO NOTHING", record)
            if (
                db.execute(
                    "SELECT receipt,request_key,request,captured_at,sha FROM captures WHERE receipt=?",
                    (receipt,),
                ).fetchone()
                != record
            ):
                raise IntegrityError("归档凭据冲突")
        return receipt

    def source(self, receipt, expected=None):
        with closing(self._con()) as db:
            row = db.execute(
                """SELECT request,captured_at,sha,payload,request_key FROM captures
                    JOIN objects USING(sha) WHERE receipt=?""",
                (receipt,),
            ).fetchone()
        if not row:
            raise IntegrityError("归档原件缺失")
        req, stamp, key, body, rid = row
        spec = json.loads(req)
        if (
            sha(body) != key
            or rid != sha(encode(spec))
            or sha(encode([spec, stamp, key])) != receipt
            or expected is not None
            and encode(expected) != encode(spec)
        ):
            raise IntegrityError("归档原件、时间或请求摘要不符")
        return spec, stamp, body

    def latest(self, spec):
        with closing(self._con()) as db:
            candidates = db.execute(
                "SELECT receipt,captured_at FROM captures WHERE request_key=? ORDER BY captured_at DESC LIMIT 2",
                (sha(encode(spec)),),
            ).fetchall()
        if len(candidates) > 1 and candidates[0][1] == candidates[1][1]:
            raise IntegrityError("同一时刻存在不同原件，须按具体凭据核实")
        return candidates[0][0] if candidates else None

    def seal(self, snapshot):
        """保存原件引用和可查询的事实索引。模型只读已锁定的快照，不从索引拼接新旧版本。"""
        s, d = snapshot["symbol"], snapshot["asof"]
        payload = encode(snapshot)
        index = [
            (k, v["known_at"], v.get("period"), v["family"], encode(v).decode())
            for k, v in snapshot["facts"].items()
        ]
        with closing(self._con("rw")) as db, db:
            h = _put(db, payload)
            db.execute(
                "INSERT OR IGNORE INTO snapshots VALUES(?,?,?,?,?)", (h, s, d, snapshot["revision"], now())
            )
            db.executemany("INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?)", [(h, *x) for x in index])
        return h

    def read(self, key):
        with closing(self._con()) as db:
            row = db.execute(
                """SELECT payload,symbol,asof,revision FROM snapshots
                      JOIN objects ON sha=digest WHERE digest=?""",
                (key,),
            ).fetchone()
            if not row or sha(row[0]) != key:
                raise IntegrityError("资料快照缺失或发生变化")
            snap = json.loads(row[0])
            indexed = db.execute(
                "SELECT fact_key,known_at,period,family,payload FROM evidence WHERE digest=? ORDER BY fact_key",
                (key,),
            ).fetchall()
        if row[1:] != (snap["symbol"], snap["asof"], snap["revision"]) or indexed != sorted(
            (k, v["known_at"], v.get("period"), v["family"], encode(v).decode())
            for k, v in snap["facts"].items()
        ):
            raise IntegrityError("资料索引错位")
        return snap


# 控制公开接口请求间隔，模型接口完全独立，不在此处调用。
_guard = threading.Lock()
_next = {}


def _pace(host):
    with _guard:
        t = time.monotonic()
        start = max(t, _next.get(host, t))
        _next[host] = start + (0.7 if host.endswith("sse.com.cn") else 0.38)
    if start > t:
        time.sleep(start - t)


class Capture:
    """固定公共端点，无重定向，无模型配置或授权头。回放模式不会联网或采纳后补数据。"""

    def __init__(self, library, client=None, *, receipts=None, refresh=False):
        self.library = library
        self.client = client
        self.pinned = receipts
        self.used = {}
        self.refresh = refresh
        self.last = None

    def get(self, url, *, params=None, headers=None):
        return self._fetch("GET", url, params or {}, headers)

    def post(self, url, *, data):
        return self._fetch("POST", url, data, None)

    def _fetch(self, method, url, args, headers):
        if url not in ENDPOINTS[method] and not (
            method == "GET" and (re.fullmatch(PDF, url) or re.fullmatch(MIRROR, url))
        ):
            raise IntegrityError("数据源未登记")
        if any(
            re.search(r"key|secret|token|password|auth", k, re.I) and k not in ("keyWord", "TABKEY")
            for k in args
        ):
            raise IntegrityError("拒绝归档凭据")
        spec = dict(method=method, url=url, args=args)
        rid = sha(encode(spec))
        receipt = self.used.get(rid)
        if not receipt:
            if self.pinned is not None:
                receipt = self.pinned.get(rid)
            elif not self.refresh:
                receipt = self.library.latest(spec)
        if receipt:
            _, _, data = self.library.source(receipt, spec)
        elif self.pinned is not None or self.client is None:
            raise LookupError("锁定时未取到此原件")
        else:
            kw = {"params": args} if method == "GET" else {"data": args}
            _pace(urlsplit(url).hostname)
            with self.client.stream(method, url, **kw, headers=headers or {}, follow_redirects=False) as resp:
                resp.raise_for_status()
                data = bytearray()
                for block in resp.iter_bytes(65536):
                    data.extend(block)
                    if len(data) > 24_000_000:
                        raise ValueError("原件过大")
            data = bytes(data)
            if re.fullmatch(PDF, url) or re.fullmatch(MIRROR, url):
                if not data.startswith(b"%PDF-"):
                    raise ValueError("原件非PDF")
            elif url == SZ:
                if not data.startswith(b"PK"):
                    raise ValueError("明细非表格")
            else:
                json.loads(data)
            receipt = self.library.add(spec, data)
        self.used[rid] = self.last = receipt
        response = httpx.Response(200, content=data, request=httpx.Request(method, url))
        response.extensions["receipt"] = receipt
        return response
