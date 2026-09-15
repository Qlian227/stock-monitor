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
    # DECISION-14（B1 错过补跑）：调度器在场时挂后台补跑检查——今日交易日、已过 15:20
    # 且 daily_cycle_at 非今日（今日日循环缺失）则经 jobs.submit 稳定名补跑。走守护
    # 线程判定（含交易日历拉取），不阻塞服务就绪（CB-4①：服务秒起）；调度器关闭
    # （SCHEDULER_ENABLED=false）时不补跑——无定时在场即无"错过定时"可言。
    if sched:
        from .scheduler import start_catchup

        start_catchup()
    yield
    if sched:
        sched.shutdown()


app = FastAPI(title="A股监控与LLM决策服务", lifespan=lifespan)
app.include_router(router)
