"""SQLite 存储层。单文件、每次操作独立连接，天然线程安全。

表：
- watchlist          自选股
- analyses           LLM 决策记录（含策略版本与市场快照；source 列区分 live/backfill，DECISION-16）
- sim_account        虚拟账户（DECISION-17/D5 起多账户：name 唯一，'default'=正式账户，
                     试跑账户按策略版本命名如 'v2'，与 default 资金互相独立）
- sim_trades         模拟成交/持仓（account 列归属账户，默认 'default' 兼容旧数据）
- decision_outcomes  决策 T+N 结果跟踪
- bottom_watchlist   抄底观察名单（粘性状态机：阴跌中/已现止跌/收复MA20/已出池）
- job_runs           批量/日循环类任务的结果存档（进度+失败清单，页面晚开可补看；只记结果不用于恢复）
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
    source             TEXT NOT NULL DEFAULT 'live',  -- 记录来源：live=实时 / backfill=历史回填（DECISION-16，门槛匹配不受影响）
    created_at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sim_account (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE,     -- 'default'=正式账户 / 试跑账户按版本命名（如 'v2'，DECISION-17/D5）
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
    exit_reason      TEXT,                     -- llm_avoid / stop_loss / take_profit / max_hold / intraday_stop
    pnl              REAL,
    target_amount    REAL NOT NULL,
    stop_pct         REAL,                    -- ATR 自适应止损比例（正数；NULL 回退全局 stop_loss）
    strategy_version TEXT NOT NULL DEFAULT '',
    industry         TEXT NOT NULL DEFAULT '', -- 组合约束：同板块上限用
    account          TEXT NOT NULL DEFAULT 'default',  -- 归属账户（DECISION-17；旧数据回填 'default'）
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
CREATE TABLE IF NOT EXISTS intraday_plans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol     TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    plan_json  TEXT NOT NULL,              -- 低吸价/高抛价/止损价/中性区/依据文本
    status     TEXT NOT NULL DEFAULT 'active',  -- active / expired
    created_at TEXT NOT NULL,
    UNIQUE(symbol, trade_date)
);
CREATE TABLE IF NOT EXISTS intraday_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id       INTEGER NOT NULL,
    symbol        TEXT NOT NULL,
    event_type    TEXT NOT NULL,           -- dip_buy / rally_sell / stop_exit
    trigger_price REAL,
    actual_price  REAL,
    llm_confirmed INTEGER,                 -- 1 确认 / 0 证伪 / NULL 规则提醒
    advice_text   TEXT,
    t1_result     REAL,                    -- T+1 复盘：可实现的价差收益 pct
    created_at    TEXT NOT NULL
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
    kind       TEXT NOT NULL,              -- stop_near / stop_exit / anomaly（DECISION-15）
    symbol     TEXT,                       -- 个股警报关联代码（异常信号为空）
    dedup_key  TEXT UNIQUE,                -- 去重键：同事件不重复发（防刷屏，用户红线）
    title      TEXT NOT NULL,              -- 一行摘要（提醒区徽章旁标题）
    text       TEXT,                       -- 明细人话文案
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS equity_curve (
    date       TEXT PRIMARY KEY,           -- 交易日 YYYY-MM-DD（日循环尾部快照，DECISION-15）
    equity     REAL NOT NULL,              -- 模拟盘总权益（现金+持仓市值），供连续跑输判定
    created_at TEXT NOT NULL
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


def _migrate_sim_account_multi(db) -> None:
    """旧库 sim_account 多账户迁移（DECISION-17/D5 版本隔离账户）。

    旧表带 CHECK (id = 1) 单行约束，SQLite 无法 ALTER 去约束——走「建新表→拷贝→改名」
    重建（SQLite 官方推荐的 11 步精简版，本表无外键/触发器/索引依赖，两步安全）。
    唯一既有行落为 name='default'（正式账户），id 保留 1，旧查询语义等价。
    新库 SCHEMA 已含 name 列，本函数直接跳过。
    """
    cols = [r["name"] for r in db.execute("PRAGMA table_info(sim_account)").fetchall()]
    if "name" in cols:
        return
    db.executescript("""
        CREATE TABLE sim_account_migrated (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT NOT NULL UNIQUE,
            cash            REAL NOT NULL,
            initial_capital REAL NOT NULL,
            updated_at      TEXT
        );
        INSERT INTO sim_account_migrated (id, name, cash, initial_capital, updated_at)
            SELECT id, 'default', cash, initial_capital, updated_at FROM sim_account;
        DROP TABLE sim_account;
        ALTER TABLE sim_account_migrated RENAME TO sim_account;
    """)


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
            ("analyses", "source", "TEXT NOT NULL DEFAULT 'live'"),  # DECISION-16 回填标注
            ("watchlist", "cost_price", "REAL"),
            ("watchlist", "quantity", "REAL"),
            ("watchlist", "entry_date", "TEXT"),
            ("sim_trades", "industry", "TEXT NOT NULL DEFAULT ''"),
            ("sim_trades", "stop_pct", "REAL"),
            ("sim_trades", "account", "TEXT NOT NULL DEFAULT 'default'"),  # DECISION-17 账户归属
        ]
        for table, column, decl in migrations:
            cols = [r["name"] for r in db.execute(f"PRAGMA table_info({table})").fetchall()]
            if column not in cols:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        # DECISION-17：sim_account 旧库重建（去单行 CHECK 约束 + 补 name 列）
        _migrate_sim_account_multi(db)
        # 正式账户（default）缺则初始化一次；试跑账户（vN）在首次试跑时懒创建
        row = db.execute("SELECT id FROM sim_account WHERE name = 'default'").fetchone()
        if row is None:
            settings = get_settings()
            db.execute(
                "INSERT INTO sim_account (name, cash, initial_capital, updated_at) VALUES ('default', ?, ?, ?)",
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
