import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Route

SCRIPT = Path(__file__).resolve()
SOURCE = SCRIPT.parents[1] / "src"
CORE = SOURCE / "stock_monitor"
ROOT = Path.home() / ".stock-share"
log = logging.getLogger("stockshare")
DATA = ROOT / "data"
DB = ROOT / "accounts.json"


def accounts():
    return json.loads(DB.read_text()) if DB.exists() else {}


def manage(action, name):
    if not re.fullmatch("[a-z][a-z0-9_]{1,22}", name):
        sys.exit("invalid account")
    users = accounts()
    if action == "add" and name in users:
        sys.exit("用户名已存在")
    if action != "add" and name not in users:
        sys.exit("用户不存在")
    if action == "disable":
        users[name] = ""
    else:
        password = secrets.token_urlsafe(21)
        users[name] = hashlib.sha256(password.encode()).hexdigest()
        print(name, password)
    temp = DB.with_suffix(".new")
    temp.write_text(json.dumps(users))
    temp.replace(DB)


def link_strategies(folder, builtins):
    # v2、v3 等个人迭代产物不能出现在其他账号下。
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.md"):
        if old.is_symlink() and old.readlink().parent == builtins and not old.exists():
            old.unlink()
    for p in builtins.glob("*.md"):
        if re.fullmatch(r"v\d+", p.stem) and p.stem != "v1":
            continue
        target = folder / p.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(p)


def worker(name):
    if not re.fullmatch("[a-z][a-z0-9_]{1,22}", name) or not accounts().get(name):
        sys.exit("inactive account")
    os.environ.update(
        SHARED_MODE="true",
        MARKET_DATA_DIR=str(SOURCE.parent / "data"),
        DB_PATH=str(DATA / f"{name}.db"),
        SCHEDULER_ENABLED="false",
        LLM_API_KEY="",
    )
    from stock_monitor import analyzer
    from stock_monitor.config import get_settings
    from stock_monitor.main import app

    cfg = get_settings()
    if (
        Path(analyzer.__file__).parent != CORE
        or not cfg.shared_mode
        or cfg.scheduler_enabled
        or Path(cfg.db_path) != DATA / f"{name}.db"
        or cfg.llm_api_key
    ):
        sys.exit("shared worker isolation check failed")
    folder = ROOT / "strategies" / name
    link_strategies(folder, analyzer.STRATEGY_DIR)
    analyzer.STRATEGY_DIR = folder

    from apscheduler.schedulers.background import BackgroundScheduler

    from stock_monitor import jobs, scheduler

    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    tasks = BackgroundScheduler(timezone="Asia/Shanghai")
    tasks.add_job(
        scheduler.monitor_tick, "interval", seconds=15, max_instances=1, coalesce=True
    )
    if name == "yzy":
        tasks.add_job(
            lambda: jobs.submit(
                "日线同步",
                lambda: scheduler.sync_market(scan=False),
                resources=("quote",),
            ),
            "cron",
            day_of_week="mon-fri",
            hour=17,
            minute=5,
            misfire_grace_time=21600,
        )
    scheduler.install_v3_jobs(tasks)
    tasks.start()
    uvicorn.run(
        app,
        uds=str(ROOT / f"{name}.sock"),
        proxy_headers=False,
        access_log=False,
        log_level="warning",
    )


children = {}
sessions = {}
locks = {}
writing = {}


def revision():
    # Jinja 和静态资源直接从源目录读取。内置策略的内容由符号链接实时更新。
    return tuple(
        sorted(
            (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in CORE.rglob("*.py")
        )
    ) + tuple(sorted(p.name for p in (CORE / "strategy").glob("*.md")))


async def preflight():
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        str(SCRIPT),
        "check",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout=25)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    if proc.returncode:
        log.error("新版加载检查失败，暂缓重载 %s", err.decode(errors="replace")[-500:])
        return False
    return True


async def reload_idle(name):
    async with locks.setdefault(name, asyncio.Lock()):
        proc = children.get(name)
        if not proc or proc.poll() is not None:
            return True
        if name in writing:
            return False
        transport = httpx.AsyncHTTPTransport(uds=str(ROOT / f"{name}.sock"))
        async with httpx.AsyncClient(transport=transport, timeout=3) as client:
            status = await client.get("http://stock.internal/jobs/status")
            if status.raise_for_status().json()["running"]:
                return False
        proc.terminate()
        await asyncio.to_thread(proc.wait, timeout=15)
    if accounts().get(name):
        await backend(name)
        log.warning("已加载最新核心 %s pid=%s", name, children[name].pid)
    return True


async def watch_core(current):
    pending = set()
    while True:
        await asyncio.sleep(3)
        try:
            candidate = revision()
            if candidate != current:
                await asyncio.sleep(4)
                if candidate != revision():
                    continue
                if not await preflight():
                    await asyncio.sleep(15)
                    continue
                if candidate != revision():
                    continue
                current = candidate
                pending = set(children)
            for name in sorted(pending):
                try:
                    if await reload_idle(name):
                        pending.discard(name)
                except Exception:
                    log.exception("稍后重试重载 %s", name)
        except Exception:
            log.exception("核心变更检查失败")


async def backend(name):
    async with locks.setdefault(name, asyncio.Lock()):
        sock = ROOT / f"{name}.sock"
        if name not in children or children[name].poll() is not None:
            sock.unlink(missing_ok=True)
            children[name] = subprocess.Popen(
                [sys.executable, "-B", str(SCRIPT), "worker", name]
            )
    for _ in range(160):
        if sock.exists():
            try:
                reader, writer = await asyncio.open_unix_connection(str(sock))
                writer.close()
                await writer.wait_closed()
                return str(sock)
            except OSError:
                pass
        await asyncio.sleep(0.05)
    raise RuntimeError("startup")


@asynccontextmanager
async def lifespan(app):
    async def warm():
        for n, active in accounts().items():
            if active:
                try:
                    await backend(n)
                except Exception:
                    pass

    watcher = asyncio.create_task(watch_core(revision()))
    startup = asyncio.create_task(warm())
    yield
    startup.cancel()
    watcher.cancel()
    await asyncio.gather(startup, watcher, return_exceptions=True)
    for p in children.values():
        if p.poll() is None:
            p.terminate()
    for p in children.values():
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()


login = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>登录 · 行情工作台</title><style>body{background:#101f37;color:#182a46;font:16px system-ui;margin:0;display:grid;min-height:100vh;place-items:center}form{background:white;width:min(340px,76vw);padding:32px;border-radius:18px}input,button{display:block;margin:10px 0 20px;width:100%;box-sizing:border-box;padding:12px;border:1px solid #cdd8e8;border-radius:7px;font-size:16px}button{background:#225edd;color:white;cursor:pointer}small{color:#66768c}p{color:#ba3838}</style><form method=post action=/login><h2>行情工作台</h2><small>个人账户 · 邀请登录</small><p>MSG</p>账号<input autocomplete=username name=name required>密码<input autocomplete=current-password type=password name=password required><button>登录</button><small>自选、持仓和 AI 配置仅对本人展示。</small></form></html>"""


async def handler(r):
    host = r.headers["host"]
    local = host in ("127.0.0.1:18372", "localhost:18372")
    origin = ("http://" if local else "https://") + host
    if not local and not any(
        f.is_file() and host == f.read_text().strip()
        for f in (ROOT / "host", ROOT / "host-backup")
    ):
        return PlainTextResponse("Wrong host", 403)
    path = r.url.path
    if r.method == "POST" and r.headers.get("origin") != origin:
        return PlainTextResponse("Origin rejected", 403)
    key = "stocklocal" if local else "__Host-stock"
    token = r.cookies.get(key, "")
    users = accounts()
    now = time.time()
    if path == "/login" and r.method == "POST":
        f = await r.form()
        name = f.get("name", "")
        secret = hashlib.sha256(str(f.get("password", "")).encode()).hexdigest()
        if not isinstance(name, str) or not hmac.compare_digest(
            users.get(name, ""), secret
        ):
            await asyncio.sleep(0.6)
            return HTMLResponse(login.replace("MSG", "账号或密码错误"), 401)
        for t, v in list(sessions.items()):
            if v[2] < now:
                sessions.pop(t, None)
        if len(sessions) > 256:
            sessions.pop(next(iter(sessions)))
        token = secrets.token_urlsafe(32)
        sessions[token] = (name, secret, now + 43200)
        res = RedirectResponse("/", 303)
        res.set_cookie(
            key, token, secure=not local, httponly=True, samesite="lax", max_age=43200
        )
        return res
    if path == "/logout" and r.method == "POST":
        sessions.pop(token, None)
        res = RedirectResponse("/", 303)
        res.delete_cookie(key, secure=not local)
        return res
    name, secret, expiry = sessions.get(token, ("", "", 0))
    if expiry < now or users.get(name) != secret:
        return HTMLResponse(
            login.replace("MSG", ""), 200 if path in ("/", "/login") else 401
        )
    if path.startswith(("/docs", "/redoc", "/openapi.json")):
        return PlainTextResponse("Disabled", 403)
    if int(r.headers.get("content-length", "0")) > 65536:
        return PlainTextResponse("Too large", 413)
    body = await r.body()
    if len(body) > 65536:
        return PlainTextResponse("Too large", 413)
    if r.method == "POST":
        writing[name] = writing.get(name, 0) + 1
    try:
        sock = await backend(name)
        async with httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=sock, retries=3), timeout=90
        ) as client:
            headers = {
                "host": "stock.internal",
                "content-type": r.headers.get("content-type", ""),
                "accept": r.headers.get("accept", "*/*"),
                "accept-encoding": "identity",
            }
            url = httpx.URL("http://stock.internal").copy_with(
                path=path, query=r.url.query.encode()
            )
            reply = await client.request(r.method, url, headers=headers, content=body)
    except (httpx.HTTPError, RuntimeError):
        return PlainTextResponse("启动中，请刷新页面", 503)
    finally:
        if r.method == "POST":
            writing[name] -= 1
            if not writing[name]:
                del writing[name]
    content = reply.content
    if b"</header>" in content and b'class="mast"' in content:
        content = content.replace(
            b"</header>",
            f'</header><form method="post" action="/logout" style="text-align:right;padding:4px 5%;font-size:13px">{name}　<button class="btn">退出登录</button></form>'.encode(),
            1,
        )
    return Response(
        content,
        reply.status_code,
        headers={
            k: v
            for k, v in reply.headers.items()
            if k in ("content-type", "location", "retry-after")
        },
    )


app = Starlette(
    routes=[Route("/{p:path}", handler, methods=["GET", "POST"])], lifespan=lifespan
)
from starlette.middleware.base import BaseHTTPMiddleware


async def protect(request, call_next):
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store, private",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
            "X-Robots-Tag": "noindex",
        }
    )
    return response


app.add_middleware(BaseHTTPMiddleware, dispatch=protect)
if __name__ == "__main__":
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    os.chdir(ROOT)
    sys.path.insert(0, str(SOURCE))
    if len(sys.argv) == 1:
        uvicorn.run(
            app, host="127.0.0.1", port=18372, proxy_headers=False, access_log=False
        )
    elif sys.argv[1] == "check":
        os.environ.update(
            SHARED_MODE="true",
            SCHEDULER_ENABLED="false",
            LLM_API_KEY="",
            DB_PATH=":memory:",
        )
        for path in CORE.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        from stock_monitor import analyzer
        from stock_monitor.config import get_settings
        from stock_monitor.main import app

        if Path(analyzer.__file__).parent != CORE or not get_settings().shared_mode:
            sys.exit("shared source mismatch")
    elif sys.argv[1] == "worker":
        worker(sys.argv[2])
    elif sys.argv[1] in ("add", "reset", "disable"):
        manage(*sys.argv[1:])
