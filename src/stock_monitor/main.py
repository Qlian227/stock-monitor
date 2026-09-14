"""服务入口: uv run uvicorn stock_monitor.main:app --port 8301"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import init_db
from .scheduler import start_scheduler
from .web.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # DECISION-10 冷启动优化：启动即后台预热自选股上下文缓存（走 _warm_async 起守护
    # 线程，不阻塞服务就绪——同步预热会让 uvicorn 迟迟不开 serve；统一入口保证与请求
    # 路径的预热单飞互斥）；后续按 refresh 节奏由调度器 warm 任务续暖。
    from .web.routes import _warm_async

    _warm_async(None)
    sched = start_scheduler()
    yield
    if sched:
        sched.shutdown()


app = FastAPI(title="A股监控与LLM决策服务", lifespan=lifespan)
app.include_router(router)
