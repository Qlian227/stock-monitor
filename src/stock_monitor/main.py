"""服务入口: uv run uvicorn stock_monitor.main:app --port 8301"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.gzip import GZipMiddleware

from .db import init_db
from .scheduler import start_scheduler
from .web.routes import router
from .web.ai_routes import router as ai_router
from .web.radar_routes import router as radar_router
from .web.volume_routes import router as volume_router
from .web.intel_routes import router as intel_router
from .web.home import router as home_router
from .web.system_routes import router as system_router
from .web.signal_routes import router as signal_router
from .web.stock_routes import router as stock_router
from .web.monitor_routes import router as monitor_router
from .web.opportunity_routes import router as opportunity_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    from .deep_reports import recover_interrupted

    recover_interrupted()
    # DECISION-10 冷启动优化：启动即后台预热自选股上下文缓存（走 _warm_async 起守护
    # 线程，不阻塞服务就绪——同步预热会让 uvicorn 迟迟不开 serve；统一入口保证与请求
    # 路径的预热单飞互斥）；后续按 refresh 节奏由调度器 warm 任务续暖。
    from .web.routes import _warm_async

    _warm_async(None)
    # 启动时各预取一次沪深与板块快照，扫描和研究页按需共用。
    from .datasource import listings
    from .web import live

    from .web.opportunity_routes import ensure_month

    def prime_market():
        listings.market_snapshot()
        ensure_month()

    live.read("listings:market", prime_market)
    live.read("listings:boards", listings.board_quotes)
    if listings.has_saved_market():
        ensure_month()
    from .config import get_settings
    from .datasource.history import catch_up
    from apscheduler.schedulers.background import BackgroundScheduler
    from datetime import datetime

    sched = start_scheduler()
    repair = None
    if sched or get_settings().shared_mode:
        repair = BackgroundScheduler(timezone="Asia/Shanghai")
        repair.add_job(catch_up, "interval", minutes=5, next_run_time=datetime.now().astimezone(),
                       max_instances=1, coalesce=True, misfire_grace_time=None)
        repair.start()
    # DECISION-14（B1 错过补跑）：调度器在场时挂后台补跑检查——今日交易日、已过 15:20
    # 且 daily_cycle_at 非今日（今日日循环缺失）则经 jobs.submit 稳定名补跑。走守护
    # 线程判定（含交易日历拉取），不阻塞服务就绪（CB-4①：服务秒起）；调度器关闭
    # （SCHEDULER_ENABLED=false）时不补跑——无定时在场即无"错过定时"可言。
    if sched:
        from .scheduler import start_catchup

        start_catchup()
    yield
    if repair:
        repair.shutdown(wait=False)
    if sched:
        sched.shutdown()


class LocalWrites:
    """拒绝其他网页跨来源提交的修改、模型调用和持仓操作。本机命令行仍可直接访问。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            headers = Headers(scope=scope)
            origin = headers.get("origin")
            same = f"{scope['scheme']}://{headers.get('host', '')}"
            if (origin and origin != same) or headers.get("sec-fetch-site") == "cross-site":
                await PlainTextResponse("请从本站发起操作", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = FastAPI(title="A股监控与LLM决策服务", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=4)
app.add_middleware(LocalWrites)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "web" / "static"), name="static")
app.include_router(router)
app.include_router(ai_router)
app.include_router(home_router)
app.include_router(system_router)
app.include_router(signal_router)
app.include_router(stock_router)
app.include_router(monitor_router)
app.include_router(opportunity_router)
app.include_router(radar_router)
app.include_router(volume_router)
app.include_router(intel_router)
