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
    sched = start_scheduler()
    yield
    if sched:
        sched.shutdown()


app = FastAPI(title="A股监控与LLM决策服务", lifespan=lifespan)
app.include_router(router)
