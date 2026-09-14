"""模拟盘引擎：LLM 决策 → 虚拟资金交易 → 日终结算。

规则：
- buy 信号 → 登记待成交单（pending_entry），以**下一交易日开盘价**成交（避免用决策时点
  价格作弊）；按 A 股整手（100股）取整。目标金额 = 基准仓位 × LLM 建议仓位系数。
- 组合约束（买入前检查，超限压缩目标金额，不足基准两成放弃）：
  总仓位 ≤ 权益 max_total_pct；单票 ≤ 权益 max_single_pct；同行业 ≤ 权益 max_sector_pct。
- 平仓先到先平：LLM 对该股转 avoid / 止损 -8% / 止盈 +20% / 持仓满 max_hold 个交易日。
  平仓价统一取最新可得收盘价（盘中为最新价），是模拟盘的简化假设。
- 收盘后结算：用真实收盘价更新持仓、执行成交与平仓、更新现金。
"""
import logging
import math

from .. import trading_days
from ..config import get_settings
from ..db import dumps, get_db, loads, now, today

log = logging.getLogger(__name__)


def get_account() -> dict:
    with get_db() as db:
        row = db.execute("SELECT * FROM sim_account WHERE id = 1").fetchone()
        return dict(row) if row else {}


def _cash(db) -> float:
    """事务内读现金：结算中多次变动必须走同一连接。"""
    return db.execute("SELECT cash FROM sim_account WHERE id = 1").fetchone()[0]


def _set_cash(db, cash: float) -> None:
    db.execute("UPDATE sim_account SET cash = ?, updated_at = ? WHERE id = 1", (cash, now()))


def _exposure(db, industry: str | None = None) -> float:
    """风险敞口：待成交单按目标金额、持仓按市值（最新价，缺省入场价）。"""
    total = 0.0
    for row in db.execute(
        """SELECT symbol, industry, quantity, last_price, entry_price, target_amount, status
           FROM sim_trades WHERE status IN ('pending_entry', 'open')"""
    ):
        if industry and (row["industry"] or "") != industry:
            continue
        if row["status"] == "pending_entry":
            total += row["target_amount"] or 0
        else:
            price = row["last_price"] or row["entry_price"] or 0
            total += (row["quantity"] or 0) * price
    return total


def _equity(db) -> float:
    """总权益 = 现金 + 已成交持仓市值。待成交单资金仍在现金内，不重复计。"""
    total = _cash(db)
    for row in db.execute(
        "SELECT quantity, last_price, entry_price FROM sim_trades WHERE status = 'open'"
    ):
        price = row["last_price"] or row["entry_price"] or 0
        total += (row["quantity"] or 0) * price
    return total


def _industry_of(analysis: dict) -> str:
    industry = analysis.get("industry")
    if not industry:
        industry = ((analysis.get("snapshot") or {}).get("stock") or {}).get("industry")
    return industry or ""


def handle_decision(analysis: dict, decision_time: str | None = None) -> int | None:
    """决策落库后调用：buy 登记待成交单，avoid 平掉已有持仓。返回 trade_id 或 None。

    decision_time: 回填模式指定决策时间（默认当前时间）。
    """
    settings = get_settings()
    symbol, decision = analysis["symbol"], analysis["decision"]
    ts = decision_time or now()
    with get_db() as db:
        if decision == "buy":
            active = db.execute(
                "SELECT id FROM sim_trades WHERE symbol = ? AND status IN ('pending_entry', 'open')",
                (symbol,),
            ).fetchone()
            if active:
                log.info("模拟盘: %s 已有活跃持仓，跳过重复买入", symbol)
                return None
            try:
                suggested = float(analysis.get("suggested_position") or 1.0)
            except (TypeError, ValueError):
                suggested = 1.0
            target = settings.position_size * min(max(suggested, 0.1), 1.0)
            industry = _industry_of(analysis)

            # 组合约束：总仓位 / 单票 / 同板块，超限压缩目标金额
            equity = _equity(db)
            if equity > 0:
                room_total = equity * settings.max_total_pct - _exposure(db)
                room_single = equity * settings.max_single_pct
                room_sector = (equity * settings.max_sector_pct - _exposure(db, industry=industry)) if industry else equity
                target = min(target, room_total, room_single, room_sector)
            if target < settings.position_size * 0.2:
                log.info("模拟盘: %s 组合约束后目标金额 %.0f 过小（总/单/板块上限），放弃买入",
                         symbol, target)
                return None
            if _cash(db) < target:
                log.info("模拟盘: 现金不足（%.0f < %.0f），放弃买入 %s",
                         _cash(db), target, symbol)
                return None
            cur = db.execute(
                """INSERT INTO sim_trades (analysis_id, symbol, name, status, target_amount,
                                          strategy_version, industry, created_at)
                   VALUES (?, ?, ?, 'pending_entry', ?, ?, ?, ?)""",
                (analysis["id"], symbol, analysis.get("name") or symbol,
                 target, analysis.get("strategy_version") or "", industry, ts),
            )
            return cur.lastrowid

        if decision == "avoid":
            rows = db.execute(
                "SELECT * FROM sim_trades WHERE symbol = ? AND status = 'open'", (symbol,)
            ).fetchall()
            for row in rows:
                trade = dict(row)
                bar = _latest_bar(symbol, as_of=ts[:10])
                if bar is None:
                    log.warning("模拟盘: avoid 平仓取价失败 %s，下次结算重试", symbol)
                    continue
                _close_position(db, trade, exit_reason="llm_avoid", exit_price=bar["close"],
                                exit_date=bar["date"])
            return None
    return None


def _close_position(db, trade: dict, exit_reason: str, exit_price: float, exit_date: str | None = None) -> None:
    pnl = (exit_price - trade["entry_price"]) * trade["quantity"]
    db.execute(
        """UPDATE sim_trades SET status = 'closed', exit_price = ?, exit_date = ?,
                               exit_reason = ?, pnl = ?, last_price = ? WHERE id = ?""",
        (exit_price, exit_date or today(), exit_reason, round(pnl, 2), exit_price, trade["id"]),
    )
    _set_cash(db, _cash(db) + trade["quantity"] * exit_price)


def _latest_bar(symbol: str, as_of: str | None = None):
    """最新日K（dict）或 None；as_of 指定时取该日期前最后一根（回填模式）。"""
    from ..datasource import stock

    try:
        df = stock.fetch_daily(symbol, bars=60)
        if as_of:
            df = df[df["date"] <= as_of]
        if len(df) == 0:
            return None
        return df.iloc[-1].to_dict()
    except Exception as e:
        log.warning("模拟盘结算取K线失败 %s: %s", symbol, e)
        return None


def _atr_stop_pct(symbol: str, as_of: str | None = None) -> float | None:
    """ATR 自适应止损比例：clamp(2.5 × ATR波动率%, 4%, 15%)。取数失败返回 None（回退全局止损）。

    as_of 指定时只用该日期前的 K 线（回填模式防前视）。
    """
    try:
        from ..datasource import stock
        from ..indicators import indicators_snapshot

        df = stock.fetch_daily(symbol, bars=60)
        if as_of:
            df = df[df["date"] <= as_of]
        ind = indicators_snapshot(df) or {}
        atr_pct = ind.get("atr_pct")
        if not atr_pct:
            return None
        s = get_settings()
        return round(min(max(s.stop_loss_atr_mult * atr_pct / 100, s.stop_loss_floor), s.stop_loss_cap), 4)
    except Exception as e:
        log.warning("ATR 止损计算失败 %s: %s", symbol, e)
        return None


def settle(date: str | None = None) -> dict:
    """日终结算：成交待入场单 → 更新持仓并检查平仓。返回统计摘要。"""
    date = date or today()
    settings = get_settings()
    summary = {"filled": 0, "closed": 0, "skipped": 0}

    with get_db() as db:
        pending = db.execute("SELECT * FROM sim_trades WHERE status = 'pending_entry'").fetchall()
        for row in pending:
            trade = dict(row)
            # 严格次日成交：当日登记的单不用当日开盘价成交
            if trade["created_at"][:10] >= date:
                summary["skipped"] += 1
                continue
            bar = _latest_bar(trade["symbol"], as_of=date)
            if bar is None or bar["date"] < date:
                summary["skipped"] += 1  # 当日未开盘/停牌/无数据，下次再试
                continue
            lot_price = bar["open"] * 100  # A股一手=100股
            cash = _cash(db)
            qty = math.floor(settings.position_size / lot_price) * 100
            if qty == 0 and cash >= lot_price:
                qty = 100  # 高价股固定仓位不足一手：现金够就买一手
            while qty > 0 and qty * bar["open"] > cash:
                qty -= 100
            if qty <= 0:
                db.execute("UPDATE sim_trades SET status = 'cancelled' WHERE id = ?", (trade["id"],))
                log.info("模拟盘: %s 现金不足一手，取消", trade["symbol"])
                continue
            cost = qty * bar["open"]
            stop_pct = _atr_stop_pct(trade["symbol"], as_of=date)  # 成交时锁定 ATR 自适应止损线
            db.execute(
                """UPDATE sim_trades SET status = 'open', quantity = ?, entry_price = ?,
                                       entry_date = ?, last_price = ?, stop_pct = ? WHERE id = ?""",
                (qty, bar["open"], bar["date"], bar["close"], stop_pct, trade["id"]),
            )
            _set_cash(db, _cash(db) - cost)
            summary["filled"] += 1

        opened = db.execute("SELECT * FROM sim_trades WHERE status = 'open'").fetchall()
        for row in opened:
            trade = dict(row)
            bar = _latest_bar(trade["symbol"], as_of=date)
            if bar is None or bar["date"] < trade["entry_date"]:
                summary["skipped"] += 1
                continue
            db.execute("UPDATE sim_trades SET last_price = ? WHERE id = ?", (bar["close"], trade["id"]))
            pnl_pct = bar["close"] / trade["entry_price"] - 1
            held = trading_days.trade_days_between(trade["entry_date"], date)
            # 止损线：本行 ATR 自适应值优先，旧行无值回退全局 -8%
            stop_thr = -trade["stop_pct"] if trade["stop_pct"] is not None else settings.stop_loss
            if pnl_pct <= stop_thr:
                _close_position(db, trade, "stop_loss", bar["close"], exit_date=bar["date"])
                summary["closed"] += 1
            elif pnl_pct >= settings.take_profit:
                _close_position(db, trade, "take_profit", bar["close"], exit_date=bar["date"])
                summary["closed"] += 1
            elif held >= settings.max_hold_days:
                _close_position(db, trade, "max_hold", bar["close"], exit_date=bar["date"])
                summary["closed"] += 1
    return summary


def positions(include_mock: bool = False) -> list[dict]:
    """当前持仓/待成交。默认剔除 mock 测试交易（DECISION-1），include_mock=True 查看。"""
    with get_db() as db:
        cond = "" if include_mock else " AND strategy_version != 'mock'"
        rows = db.execute(
            "SELECT * FROM sim_trades WHERE status IN ('pending_entry', 'open')"
            f"{cond} ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def trades(limit: int = 50, include_mock: bool = False) -> list[dict]:
    """成交流水。默认剔除 mock 测试交易（DECISION-1），include_mock=True 查看。"""
    with get_db() as db:
        cond = "" if include_mock else " WHERE strategy_version != 'mock'"
        rows = db.execute(
            f"SELECT * FROM sim_trades{cond} ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        result = []
        for r in rows:
            t = dict(r)
            t["reasons"] = None  # 占位保持结构一致
            result.append(t)
        return result


def account_summary(include_mock: bool = False) -> dict:
    """账户总览：现金、持仓市值（按最新价）、总权益、总盈亏。

    默认剔除 mock 测试交易（DECISION-1）：mock 的已实现盈亏已随账户重置移出现金，
    不再进入 KPI；总盈亏 = 总权益 - 初始资金，只反映真实交易（现金含真实交易已实现
    盈亏、市值含浮动盈亏，恒自洽）。mock_trades / mock_pnl 供页面标注测试数据规模。
    realized_pnl / open_cost 供对账行：现金 = 初始资金 + 已实现盈亏 - 持仓占用。
    """
    account = get_account()
    market_value = 0.0
    realized_pnl = 0.0
    open_cost = 0.0
    with get_db() as db:
        for row in db.execute(
            "SELECT quantity, last_price, entry_price, strategy_version FROM sim_trades WHERE status = 'open'"
        ):
            if row["strategy_version"] == "mock" and not include_mock:
                continue
            price = row["last_price"] or row["entry_price"]
            market_value += (row["quantity"] or 0) * (price or 0)
            if not include_mock:
                open_cost += (row["quantity"] or 0) * (row["entry_price"] or 0)
        mock_row = db.execute(
            "SELECT COUNT(*) AS n, SUM(pnl) AS s FROM sim_trades "
            "WHERE strategy_version = 'mock' AND status = 'closed'"
        ).fetchone()
        if not include_mock:
            real_row = db.execute(
                "SELECT SUM(pnl) AS s FROM sim_trades "
                "WHERE strategy_version != 'mock' AND status = 'closed'"
            ).fetchone()
            realized_pnl = real_row["s"] or 0.0
    equity = account["cash"] + market_value
    return {
        "cash": round(account["cash"], 2),
        "market_value": round(market_value, 2),
        "equity": round(equity, 2),
        "total_pnl": round(equity - account["initial_capital"], 2),
        "total_pnl_pct": round((equity / account["initial_capital"] - 1) * 100, 2),
        "initial_capital": account["initial_capital"],
        "realized_pnl": round(realized_pnl, 2),
        "open_cost": round(open_cost, 2),
        "mock_trades": mock_row["n"] or 0,
        "mock_pnl": round(mock_row["s"] or 0.0, 2),
    }
