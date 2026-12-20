"""SQLite 存储层。单文件、每次操作独立连接，天然线程安全。

表：
- watchlist          自选股
- analyses           LLM 决策记录（含策略版本与市场快照；source 列区分 live/backfill，DECISION-16）
- decision_outcomes  决策 T+N 结果跟踪
- bottom_watchlist   抄底观察名单（粘性状态机：阴跌中/已现止跌/收复MA20/已出池）
- job_runs           批量/日循环类任务的结果存档（进度+失败清单，页面晚开可补看；只记结果不用于恢复）
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    symbol     TEXT PRIMARY KEY,
    name       TEXT NOT NULL DEFAULT '',
    cost_price REAL,                          -- 真实持仓成本（留空=无持仓）
    quantity   REAL,                          -- 持仓数量（股）
    entry_date TEXT,                          -- 买入日期
    added_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol             TEXT NOT NULL,
    name               TEXT NOT NULL DEFAULT '',
    decision           TEXT NOT NULL,          -- buy / hold / avoid / pending（仅研究资料）
    confidence         REAL,
    reasons            TEXT,                   -- JSON list
    risks              TEXT,                   -- JSON list
    summary            TEXT,
    price_at_decision  REAL,
    strategy_version   TEXT NOT NULL,
    snapshot           TEXT,                   -- JSON 市场环境快照（含工具调用轨迹）
    suggested_position REAL,                   -- 建议仓位系数 0~1（相对基准单笔仓位）
    holding_period     TEXT,                   -- short(≤5日) / mid(≤20日)
    invalidation       TEXT,                   -- 判断失效条件
    holder_action      TEXT,                   -- 有持仓时的应对动作：exit / reduce / hold
    entry_trigger      TEXT,                   -- 买入触发条件与价位（仅 buy 需要）
    source             TEXT NOT NULL DEFAULT 'live',  -- 记录来源：live=实时 / backfill=历史回填（DECISION-16，门槛匹配不受影响）
    created_at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decision_outcomes (
    analysis_id   INTEGER PRIMARY KEY,
    symbol        TEXT NOT NULL,
    decision      TEXT NOT NULL,
    base_close    REAL NOT NULL,
    t1_pct        REAL,
    t5_pct        REAL,
    t20_pct       REAL,
    idx_t5_pct    REAL,                        -- 沪深300 同期 T+5
    excess_t5_pct REAL,
    updated_at    TEXT
);
CREATE TABLE IF NOT EXISTS strategy_outcomes (
    analysis_id    INTEGER PRIMARY KEY REFERENCES analyses(id) ON DELETE CASCADE,
    windows        TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,              -- llm_base_url / llm_api_key / llm_model
    value      TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS intraday_plans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol     TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    plan_json  TEXT NOT NULL,              -- 低吸价/高抛价/止损价/中性区/依据文本
    status     TEXT NOT NULL DEFAULT 'active',  -- active / expired
    created_at TEXT NOT NULL,
    UNIQUE(symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS t_auto_reviews (
    symbol TEXT NOT NULL, trade_date TEXT NOT NULL, minute INTEGER NOT NULL,
    PRIMARY KEY(symbol,trade_date,minute)
);
CREATE TABLE IF NOT EXISTS t_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, trade_date TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('buy','sell')), qty INTEGER NOT NULL, total REAL NOT NULL,
    price1 REAL NOT NULL, fee1 REAL NOT NULL, estimate2 REAL NOT NULL, opened TEXT NOT NULL,
    floor REAL NOT NULL, cap REAL NOT NULL, revision TEXT NOT NULL,
    price2 REAL, fee2 REAL, closed TEXT, net REAL, improvement REAL
);
CREATE INDEX IF NOT EXISTS idx_t_rounds ON t_rounds(symbol,trade_date,id);
CREATE TABLE IF NOT EXISTS intraday_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id       INTEGER NOT NULL,
    symbol        TEXT NOT NULL,
    event_type    TEXT NOT NULL,           -- dip_buy / rally_sell / stop_exit
    trigger_price REAL,
    actual_price  REAL,
    llm_confirmed INTEGER,                 -- 1 确认 / 0 证伪 / NULL 规则提醒
    advice_text   TEXT,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS intraday_outcomes (
    event_id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    direction_pct REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bottom_watchlist (
    symbol      TEXT PRIMARY KEY,
    name        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL,             -- falling 阴跌中 / stabilizing 已现止跌 / recovered 收复MA20 / exited 已出池
    industry    TEXT NOT NULL DEFAULT '',
    first_seen  TEXT NOT NULL,             -- 本段观察周期的入池时间（重新入池会重置）
    last_seen   TEXT NOT NULL,             -- 最近一次扫描确认时间
    exit_reason TEXT,                      -- 仅 exited 非空：涨离击球区
    stats       TEXT,                      -- JSON：kline_stats + price/pct_change 展示字段
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,             -- 任务稳定名（如 批量分析 / 收盘日循环）
    status      TEXT NOT NULL,             -- done / error
    total       INTEGER NOT NULL DEFAULT 0,   -- 计划逐只数
    done        INTEGER NOT NULL DEFAULT 0,   -- 成功数
    failed      INTEGER NOT NULL DEFAULT 0,   -- 失败数（含同股跳过）
    partial     INTEGER NOT NULL DEFAULT 0,
    failures    TEXT,                      -- JSON [{symbol, name, reason}]（reason 为人话分类）
    result      TEXT,                      -- 任务结果汇总文本
    error_kind  TEXT,                      -- status=error 时的人话分类（DECISION-12）
    started_at  TEXT,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS iteration_proposals (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    base_version     TEXT NOT NULL,
    proposed_version TEXT NOT NULL,
    trigger_stats    TEXT NOT NULL,           -- JSON: 门槛与归因依据数字
    changes          TEXT NOT NULL,           -- JSON: [{section, old, new, evidence}]
    content          TEXT NOT NULL,           -- 提案全文（proposed_version.md 内容）
    status           TEXT NOT NULL DEFAULT 'pending',  -- pending / approved / rejected
    decided_at       TEXT,
    created_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,              -- 策略异常提醒
    symbol     TEXT,                       -- 个股警报关联代码（异常信号为空）
    dedup_key  TEXT UNIQUE,                -- 去重键：同事件不重复发（防刷屏，用户红线）
    title      TEXT NOT NULL,              -- 一行摘要（提醒区徽章旁标题）
    text       TEXT,                       -- 明细人话文案
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_symbol_created ON analyses(symbol, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_version_created ON analyses(strategy_version, created_at);
"""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


@contextmanager
def get_db():
    settings = get_settings()
    conn = sqlite3.connect(settings.db_path, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """初始化当前单机存储。"""
    from .ai_quality import SCHEMA as quality_schema, _clean
    from .deep_reports import SCHEMA as deep_schema
    from .monitor import SCHEMA as monitor_schema
    from .intel import SCHEMA as intel_schema
    from .portfolio import SCHEMA as portfolio_schema

    path = Path(get_settings().db_path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600)
    # SQLite 在创建 WAL 与共享内存文件时沿用数据库权限。三者都可能含有个人配置。
    for file in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        try:
            mode = file.stat().st_mode
            if mode & 0o077:
                file.chmod(mode & 0o600)
        except FileNotFoundError:
            pass

    with get_db() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA + monitor_schema + intel_schema + portfolio_schema + quality_schema + deep_schema)
        # 同一个账户可能被多个服务进程同时打开，在写锁内重新检查旧表。
        db.execute("BEGIN IMMEDIATE")
        if "diagnostics" not in {r[1] for r in db.execute("PRAGMA table_info(ai_quality)")}:
            db.execute("ALTER TABLE ai_quality ADD COLUMN diagnostics TEXT")
        if "partial" not in {r[1] for r in db.execute("PRAGMA table_info(job_runs)")}:
            db.execute("ALTER TABLE job_runs ADD COLUMN partial INTEGER NOT NULL DEFAULT 0")
        _clean(db, now())


def get_setting(key: str) -> str | None:
    with get_db() as db:
        row = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def set_setting(key: str, value: str | None) -> None:
    with get_db() as db:
        db.execute(
            """INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
            (key, value, now()),
        )


def dumps(obj) -> str | None:
    return None if obj is None else json.dumps(obj, ensure_ascii=False)


def loads(text: str | None):
    return None if not text else json.loads(text)
