"""全局配置，全部可通过 .env 覆盖。"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM（OpenAI 兼容协议：GLM / DeepSeek / OpenAI 均可）
    llm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    llm_api_key: str = ""
    llm_model: str = "glm-4-flash"
    llm_timeout: int = 180  # 思考型模型（如 glm-5.3-flash）长 prompt 下可能超过 60s

    # 模拟盘
    initial_capital: float = 1_000_000
    position_size: float = 100_000
    stop_loss: float = -0.08
    take_profit: float = 0.20
    max_hold_days: int = 20
    # ATR 自适应止损（成交时按 2.5×ATR 波动率定止损线，夹在 [4%, 15%]；旧行无值回退 stop_loss）
    stop_loss_atr_mult: float = 2.5
    stop_loss_floor: float = 0.04
    stop_loss_cap: float = 0.15

    # 组合约束（占总权益比例）
    max_single_pct: float = 0.20   # 单票市值上限
    max_sector_pct: float = 0.40   # 同行业板块持仓上限
    max_total_pct: float = 0.80    # 总仓位上限

    # 监控
    refresh_minutes: int = 5
    news_limit: int = 10
    scheduler_enabled: bool = True
    db_path: str = "data/stock.db"

    # 任务并发池（DECISION-13）：单进程内存信号量；LLM 类任务（单股/批量/精选/日循环/
    # 抄底评估）共用 llm 池，行情/K 线大户（抄底全市场扫描、日循环内的批量评估）用 quote 池。
    llm_pool_size: int = 2
    quote_pool_size: int = 2

    # LLM 单次调用成本估算（DECISION-11 确认弹窗「约 X~Y 元（估算）」，单位：元/次）。
    # 依据 glm-5.3-flash 实测 <0.02 元/次（风险6：正式定价以 docs.bigmodel.cn 为准，仅估算展示用）。
    llm_cost_est_min: float = 0.01
    llm_cost_est_max: float = 0.02


@lru_cache
def get_settings() -> Settings:
    return Settings()
