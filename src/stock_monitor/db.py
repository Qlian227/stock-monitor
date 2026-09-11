"""SQLite 存储层。单文件、每次操作独立连接，天然线程安全。

表：
- watchlist          自选股
- analyses           LLM 决策记录（含策略版本与市场快照）
- sim_account        虚拟账户（单行）
- sim_trades         模拟成交/持仓
- decision_outcomes  决策 T+N 结果跟踪
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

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
    decision           TEXT NOT NULL,          -- buy / hold / avoid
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
    trade_id           INTEGER,
    created_at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sim_account (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    cash            REAL NOT NULL,
    initial_capital REAL NOT NULL,
    updated_at      TEXT
);
CREATE TABLE IF NOT EXISTS sim_trades (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id      INTEGER,
    symbol           TEXT NOT NULL,
    name             TEXT NOT NULL DEFAULT '',
    quantity         INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL,            -- pending_entry / open / closed
    entry_price      REAL,
    entry_date       TEXT,
    last_price       REAL,
    exit_price       REAL,
    exit_date        TEXT,
    exit_reason      TEXT,                     -- llm_avoid / stop_loss / take_profit / max_hold
    pnl              REAL,
    target_amount    REAL NOT NULL,
    stop_pct         REAL,                    -- ATR 自适应止损比例（正数；NULL 回退全局 stop_loss）
    strategy_version TEXT NOT NULL DEFAULT '',
    industry         TEXT NOT NULL DEFAULT '', -- 组合约束：同板块上限用
    created_at       TEXT NOT NULL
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
CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,              -- llm_base_url / llm_api_key / llm_model
    value      TEXT,
    updated_at TEXT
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
"""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


@contextmanager
def get_db():
    settings = get_settings()
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as db:
        db.executescript(SCHEMA)
        # 存量库轻量迁移：新增列（新库已含在 SCHEMA，此处补旧库）
        migrations = [
            ("analyses", "suggested_position", "REAL"),
            ("analyses", "holding_period", "TEXT"),
            ("analyses", "invalidation", "TEXT"),
            ("analyses", "holder_action", "TEXT"),
            ("analyses", "entry_trigger", "TEXT"),
            ("watchlist", "cost_price", "REAL"),
            ("watchlist", "quantity", "REAL"),
            ("watchlist", "entry_date", "TEXT"),
            ("sim_trades", "industry", "TEXT NOT NULL DEFAULT ''"),
            ("sim_trades", "stop_pct", "REAL"),
        ]
        for table, column, decl in migrations:
            cols = [r["name"] for r in db.execute(f"PRAGMA table_info({table})").fetchall()]
            if column not in cols:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        # 虚拟账户单行，初始化一次
        row = db.execute("SELECT id FROM sim_account WHERE id = 1").fetchone()
        if row is None:
            settings = get_settings()
            db.execute(
                "INSERT INTO sim_account (id, cash, initial_capital, updated_at) VALUES (1, ?, ?, ?)",
                (settings.initial_capital, settings.initial_capital, now()),
            )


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
