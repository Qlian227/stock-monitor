"""模拟盘引擎：LLM 决策 → 虚拟资金交易 → 日终结算。

规则：
- buy 信号 → 登记待成交单（pending_entry），以**下一交易日开盘价**成交（避免用决策时点
  价格作弊）；按 A 股整手（100股）取整。目标金额 = 基准仓位 × LLM 建议仓位系数。
- 组合约束（买入前检查，超限压缩目标金额，不足基准两成放弃）：
  总仓位 ≤ 权益 max_total_pct；单票 ≤ 权益 max_single_pct；同行业 ≤ 权益 max_sector_pct。
  全部按账户独立计算（DECISION-17/D5 版本隔离账户）。
- 平仓先到先平：LLM 对该股转 avoid / 止损 -8% / 止盈 +20% / 持仓满 max_hold 个交易日。
  平仓价统一取最新可得收盘价（盘中为最新价），是模拟盘的简化假设。
- 收盘后结算：用真实收盘价更新持仓、执行成交与平仓、更新现金。
- 盘中止损（DECISION-15/D6 拍板）：止损盯价循环里现价穿越止损价 → 即时虚拟平仓
  （intraday_stop_exit，只动虚拟资金）；日终 settle 只扫 open 持仓，与盘中平仓天然幂等。

账户维度（DECISION-17/D5 拍板=版本隔离账户）：v1 正式链路走 'default' 账户，行为与
改造前完全一致；试跑决策走 account='vN'——v1/v2 各一个模拟账户并行对赌，账户间资金
独立、持仓独立、组合约束独立计算，v2 试跑不会再平掉 v1 的仓（CB-7③ 版本混跑污染）。
settle/check_stops 缺省 account=None 处理全部账户（试跑账户同样成交/止损/到期，
对赌口径真实）；单账户语义的查询（get_account/positions/trades/account_summary）
缺省 'default'。
"""
import logging
import math

from .. import trading_days
from ..config import get_settings
from ..db import dumps, get_db, loads, now, today

log = logging.getLogger(__name__)

# 距止损价 ≤1.5% 视为「临近」（DECISION-15 持仓警报阈值；相对止损价的距离，
# 与 stop_pct 大小无关）。穿越判定在 check_stops：现价 ≤ 止损价（边界与 settle 一致）。
STOP_NEAR_RATIO = 0.015
# 正式账户名（DECISION-17）：现有真实链路全部走它，语义=改造前
DEFAULT_ACCOUNT = "default"


def list_accounts() -> list[dict]:
    """全部账户（paper 页账户切换）。无账户（极端）返回空表。"""
    with get_db() as db:
        rows = db.execute(
            """SELECT a.name, a.cash, a.initial_capital,
                      (SELECT COUNT(*) FROM sim_trades t
                       WHERE t.account = a.name AND t.status IN ('pending_entry', 'open')) AS n_positions
               FROM sim_account a ORDER BY (a.name = 'default') DESC, a.name"""
        ).fetchall()
        return [dict(r) for r in rows]


def get_account(name: str = DEFAULT_ACCOUNT) -> dict:
    with get_db() as db:
        row = db.execute("SELECT * FROM sim_account WHERE name = ?", (name,)).fetchone()
        return dict(row) if row else {}


def ensure_account(name: str) -> dict:
    """取账户，不存在则懒创建（初始资金同 default，DECISION-17：资金互相独立的起点一致）。

    试跑账户（vN）首次试跑时创建；default 由 init_db 保证存在。
    """
    with get_db() as db:
        row = db.execute("SELECT * FROM sim_account WHERE name = ?", (name,)).fetchone()
        if row:
            return dict(row)
        base = db.execute(
            "SELECT initial_capital FROM sim_account WHERE name = ?", (DEFAULT_ACCOUNT,)
        ).fetchone()
        capital = base["initial_capital"] if base else get_settings().initial_capital
        db.execute(
            "INSERT INTO sim_account (name, cash, initial_capital, updated_at) VALUES (?, ?, ?, ?)",
            (name, capital, capital, now()),
        )
    # 注意在事务提交后再读（get_account 另起连接，事务内读不到未提交行）
    log.info("模拟盘: 新建账户 %s（初始资金 %.0f，与 %s 账户独立核算）", name, capital, DEFAULT_ACCOUNT)
    return get_account(name)


def _cash(db, account: str) -> float:
    """事务内读现金：结算中多次变动必须走同一连接。"""
    return db.execute("SELECT cash FROM sim_account WHERE name = ?", (account,)).fetchone()[0]


def _set_cash(db, cash: float, account: str) -> None:
    db.execute("UPDATE sim_account SET cash = ?, updated_at = ? WHERE name = ?",
               (cash, now(), account))


def _exposure(db, account: str, industry: str | None = None) -> float:
    """风险敞口（账户内）：待成交单按目标金额、持仓按市值（最新价，缺省入场价）。"""
    total = 0.0
    for row in db.execute(
        """SELECT symbol, industry, quantity, last_price, entry_price, target_amount, status
           FROM sim_trades WHERE account = ? AND status IN ('pending_entry', 'open')""",
        (account,),
    ):
        if industry and (row["industry"] or "") != industry:
            continue
        if row["status"] == "pending_entry":
            total += row["target_amount"] or 0
        else:
            price = row["last_price"] or row["entry_price"] or 0
            total += (row["quantity"] or 0) * price
    return total


def _equity(db, account: str) -> float:
    """总权益（账户内）= 现金 + 已成交持仓市值。待成交单资金仍在现金内，不重复计。"""
    total = _cash(db, account)
    for row in db.execute(
        "SELECT quantity, last_price, entry_price FROM sim_trades WHERE account = ? AND status = 'open'",
        (account,),
    ):
        price = row["last_price"] or row["entry_price"] or 0
        total += (row["quantity"] or 0) * price
    return total


def _industry_of(analysis: dict) -> str:
    industry = analysis.get("industry")
    if not industry:
        industry = ((analysis.get("snapshot") or {}).get("stock") or {}).get("industry")
    return industry or ""


def handle_decision(analysis: dict, decision_time: str | None = None,
                    account: str = DEFAULT_ACCOUNT) -> int | None:
    """决策落库后调用：buy 登记待成交单，avoid 平掉**本账户**已有持仓。返回 trade_id 或 None。

    decision_time: 回填模式指定决策时间（默认当前时间）。
    account: 归属账户（DECISION-17）；默认 'default'（现有链路行为不变），
    试跑传 account='vN'——同股活跃单检查与组合约束均在账户内独立计算。
    账户不存在时懒创建（ensure_account），防调用方漏建导致结算读现金失败。
    """
    settings = get_settings()
    symbol, decision = analysis["symbol"], analysis["decision"]
    ts = decision_time or now()
    if decision in ("buy", "avoid"):
        ensure_account(account)
    with get_db() as db:
        if decision == "buy":
            active = db.execute(
                "SELECT id FROM sim_trades WHERE symbol = ? AND account = ? AND status IN ('pending_entry', 'open')",
                (symbol, account),
            ).fetchone()
            if active:
                log.info("模拟盘[%s]: %s 已有活跃持仓，跳过重复买入", account, symbol)
                return None
            try:
                suggested = float(analysis.get("suggested_position") or 1.0)
            except (TypeError, ValueError):
                suggested = 1.0
            target = settings.position_size * min(max(suggested, 0.1), 1.0)
            industry = _industry_of(analysis)

            # 组合约束（账户内）：总仓位 / 单票 / 同板块，超限压缩目标金额
            equity = _equity(db, account)
            if equity > 0:
                room_total = equity * settings.max_total_pct - _exposure(db, account)
                room_single = equity * settings.max_single_pct
                room_sector = (equity * settings.max_sector_pct - _exposure(db, account, industry=industry)) if industry else equity
                target = min(target, room_total, room_single, room_sector)
            if target < settings.position_size * 0.2:
                log.info("模拟盘[%s]: %s 组合约束后目标金额 %.0f 过小（总/单/板块上限），放弃买入",
                         account, symbol, target)
                return None
            if _cash(db, account) < target:
                log.info("模拟盘[%s]: 现金不足（%.0f < %.0f），放弃买入 %s",
                         account, _cash(db, account), target, symbol)
                return None
            cur = db.execute(
                """INSERT INTO sim_trades (analysis_id, symbol, name, status, target_amount,
                                          strategy_version, industry, account, created_at)
                   VALUES (?, ?, ?, 'pending_entry', ?, ?, ?, ?, ?)""",
                (analysis["id"], symbol, analysis.get("name") or symbol,
                 target, analysis.get("strategy_version") or "", industry, account, ts),
            )
            return cur.lastrowid

        if decision == "avoid":
            # 只平本账户该股持仓（CB-7③ 深坑修复：v2 试跑 avoid 不再平掉 v1/default 的仓）
            rows = db.execute(
                "SELECT * FROM sim_trades WHERE symbol = ? AND account = ? AND status = 'open'",
                (symbol, account),
            ).fetchall()
            for row in rows:
                trade = dict(row)
                bar = _latest_bar(symbol, as_of=ts[:10])
                if bar is None:
                    log.warning("模拟盘[%s]: avoid 平仓取价失败 %s，下次结算重试", account, symbol)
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
    _set_cash(db, _cash(db, trade["account"]) + trade["quantity"] * exit_price, trade["account"])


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


def settle(date: str | None = None, account: str | None = None) -> dict:
    """日终结算：成交待入场单 → 更新持仓并检查平仓。返回统计摘要。

    account=None（缺省）结算**全部账户**（DECISION-17：试跑账户同样成交/止损/到期，
    对赌口径真实；default 账户行为与改造前一致）；传账户名只结算该账户。
    """
    date = date or today()
    settings = get_settings()
    summary = {"filled": 0, "closed": 0, "skipped": 0}
    accounts = ([account] if account
                else [r["name"] for r in _all_account_names()])
    for acc in accounts:
        _settle_account(date, acc, settings, summary)
    return summary


def _all_account_names() -> list[dict]:
    with get_db() as db:
        return [dict(r) for r in db.execute("SELECT name FROM sim_account").fetchall()]


def _settle_account(date: str, account: str, settings, summary: dict) -> None:
    """单账户结算（settle 的账户维实现；summary 跨账户累加）。"""
    with get_db() as db:
        if not db.execute("SELECT 1 FROM sim_account WHERE name = ?", (account,)).fetchone():
            return
        pending = db.execute(
            "SELECT * FROM sim_trades WHERE account = ? AND status = 'pending_entry'", (account,)
        ).fetchall()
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
            cash = _cash(db, account)
            qty = math.floor(settings.position_size / lot_price) * 100
            if qty == 0 and cash >= lot_price:
                qty = 100  # 高价股固定仓位不足一手：现金够就买一手
            while qty > 0 and qty * bar["open"] > cash:
                qty -= 100
            if qty <= 0:
                db.execute("UPDATE sim_trades SET status = 'cancelled' WHERE id = ?", (trade["id"],))
                log.info("模拟盘[%s]: %s 现金不足一手，取消", account, trade["symbol"])
                continue
            cost = qty * bar["open"]
            stop_pct = _atr_stop_pct(trade["symbol"], as_of=date)  # 成交时锁定 ATR 自适应止损线
            db.execute(
                """UPDATE sim_trades SET status = 'open', quantity = ?, entry_price = ?,
                                       entry_date = ?, last_price = ?, stop_pct = ? WHERE id = ?""",
                (qty, bar["open"], bar["date"], bar["close"], stop_pct, trade["id"]),
            )
            _set_cash(db, _cash(db, account) - cost, account)
            summary["filled"] += 1

        opened = db.execute(
            "SELECT * FROM sim_trades WHERE account = ? AND status = 'open'", (account,)
        ).fetchall()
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


def stop_price_of(trade: dict) -> float | None:
    """持仓止损价 = entry × (1 − stop_pct)（DECISION-15 盘中盯价用）。

    stop_pct 为成交时锁定的 ATR 自适应值（正数）；旧行无值回退全局 stop_loss（负数，
    取反为比例）。entry 缺失（尚未成交的 pending 单不会进盯价，防御容错）返回 None。
    """
    entry = trade.get("entry_price")
    if not entry:
        return None
    pct = trade.get("stop_pct")
    if pct is None:
        pct = -get_settings().stop_loss
    return entry * (1 - pct)


def intraday_stop_exit(symbol: str, price: float, exit_time: str | None = None,
                       account: str = DEFAULT_ACCOUNT) -> dict | None:
    """盘中即时虚拟平仓（DECISION-15/D6 拍板）：现价穿越止损价时按触发时市价平仓。

    - 只处理**本账户** status='open' 的该股持仓（同股多笔全平）；无 open 持仓返回 None——
      与日终 settle 幂等：settle 只扫 open（_settle_account），盘中已平的不会被再处理，
      当日重复触发（第二次调用）同样查不到 open 直接返回 None。
    - exit_reason='intraday_stop'（复盘统计按 reason 无白名单归组、口径兼容）、
      exit_date=当日、pnl 按触发时市价计算（gap 下跌按真实可成交价，不假设按止损价成交）、
      现金即时结算。只动虚拟资金（硬约束）。
    返回 {symbol, closed, exit_price, pnl} 或 None。
    """
    ts = exit_time or now()
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM sim_trades WHERE symbol = ? AND account = ? AND status = 'open'",
            (symbol, account),
        ).fetchall()
        if not rows:
            return None
        closed, pnl_sum = 0, 0.0
        for row in rows:
            trade = dict(row)
            pnl_sum += (price - trade["entry_price"]) * trade["quantity"]
            _close_position(db, trade, exit_reason="intraday_stop", exit_price=price,
                            exit_date=ts[:10])
            closed += 1
    log.info("模拟盘[%s]: %s 盘中止损平仓 %d 笔 @%s（虚拟资金，日终结算自动跳过）",
             account, symbol, closed, price)
    return {"symbol": symbol, "closed": closed, "exit_price": price, "pnl": round(pnl_sum, 2)}


def check_stops(spot_map: dict | None = None, account: str | None = None) -> list[dict]:
    """盘中一轮持仓止损盯价（DECISION-15）：open 持仓 × 最新价 → 临近提醒 / 穿越平仓。

    - 现价 ≤ 止损价（边界与日终 settle 的 pnl_pct ≤ −stop_thr 一致，含等于）→
      intraday_stop_exit 即时虚拟平仓 + 「已止损平仓」持仓警报；
    - 距止损价 ≤ STOP_NEAR_RATIO（1.5%）→ 「临近止损」持仓警报；
      每持仓每日至多 1 条（alerts.dedup_key 含日期去重，防刷屏）。
    account=None（缺省）盯全部账户（DECISION-17：试跑账户同样止损，对赌口径真实）。
    spot_map 供测试/手动注入假快照（{symbol: {price, ...}}）；不传则真实拉 batch_spot。
    返回本轮动作列表 [{symbol, action, price}]。
    """
    from .. import alerts

    with get_db() as db:
        cond = "" if account is None else " AND account = ?"
        params = () if account is None else (account,)
        rows = db.execute(f"SELECT * FROM sim_trades WHERE status = 'open'{cond}", params).fetchall()
    open_trades = [dict(r) for r in rows]
    if not open_trades:
        return []
    if spot_map is None:
        from ..datasource import em

        spot_map = em.batch_spot(sorted({t["symbol"] for t in open_trades}))
    out = []
    for t in open_trades:
        q = spot_map.get(t["symbol"]) or {}
        price = q.get("price")
        stop = stop_price_of(t)
        if not price or not stop:
            continue  # 停牌/无报价/entry 缺失：本轮跳过，下轮再看
        if price <= stop:  # 穿越止损价（≤ 边界与 settle 一致）
            r = intraday_stop_exit(t["symbol"], price, account=t["account"])
            if r:
                # L4D-2：非 default 账户（试跑）时警报文案带账户标注——双账户同股持仓时
                # 用户分不清警报说的是谁的仓；default 正式账户不加标注（常态简洁）。
                acct_tag = ("" if t["account"] == DEFAULT_ACCOUNT
                            else f"（试跑账户 {t['account']}）")
                alerts.record_alert(
                    kind="stop_exit", symbol=t["symbol"],
                    dedup_key=f"stop_exit:{t['id']}",
                    title=f"{alerts.KIND_LABEL['stop_exit']} {t['symbol']}{acct_tag}",
                    text=(f"现价 {price:g} 跌破止损价 {stop:g}，模拟盘{acct_tag}已按 {price:g} "
                          f"盘中即时平仓（盈亏 {r['pnl']:+g} 元，虚拟资金）；"
                          f"日终结算将自动跳过该持仓。"),
                )
                out.append({"symbol": t["symbol"], "action": "stop_exit", "price": price})
            continue
        if price / stop - 1 <= STOP_NEAR_RATIO:  # 临近止损（未破）
            acct_tag = ("" if t["account"] == DEFAULT_ACCOUNT
                        else f"（试跑账户 {t['account']}）")  # L4D-2：同上，试跑账户标注
            alerts.record_alert(
                kind="stop_near", symbol=t["symbol"],
                dedup_key=f"stop_near:{t['id']}:{today()}",
                title=f"{alerts.KIND_LABEL['stop_near']} {t['symbol']}{acct_tag}",
                text=(f"现价 {price:g} 距止损价 {stop:g} 不足 1.5%，关注是否破位；"
                      f"跌破将触发盘中即时虚拟平仓（每只每日最多提醒 1 次）{acct_tag}。"),
            )
            out.append({"symbol": t["symbol"], "action": "stop_near", "price": price})
    return out


def positions(include_mock: bool = False, account: str = DEFAULT_ACCOUNT) -> list[dict]:
    """当前持仓/待成交（账户内）。默认剔除 mock 测试交易（DECISION-1），include_mock=True 查看。"""
    with get_db() as db:
        cond = "" if include_mock else " AND strategy_version != 'mock'"
        rows = db.execute(
            "SELECT * FROM sim_trades WHERE account = ? AND status IN ('pending_entry', 'open')"
            f"{cond} ORDER BY created_at DESC",
            (account,),
        ).fetchall()
        return [dict(r) for r in rows]


def trades(limit: int = 50, include_mock: bool = False, account: str = DEFAULT_ACCOUNT) -> list[dict]:
    """成交流水（账户内）。默认剔除 mock 测试交易（DECISION-1），include_mock=True 查看。"""
    with get_db() as db:
        cond = " WHERE account = ?" + ("" if include_mock else " AND strategy_version != 'mock'")
        rows = db.execute(
            f"SELECT * FROM sim_trades{cond} ORDER BY created_at DESC LIMIT ?",
            (account, limit),
        ).fetchall()
        result = []
        for r in rows:
            t = dict(r)
            t["reasons"] = None  # 占位保持结构一致
            result.append(t)
        return result


def account_summary(include_mock: bool = False, account: str = DEFAULT_ACCOUNT) -> dict:
    """账户总览（单账户独立核算，DECISION-17）：现金、持仓市值（按最新价）、总权益、总盈亏。

    默认剔除 mock 测试交易（DECISION-1）：mock 的已实现盈亏已随账户重置移出现金，
    不再进入 KPI；总盈亏 = 总权益 - 初始资金，只反映真实交易（现金含真实交易已实现
    盈亏、市值含浮动盈亏，恒自洽）。mock_trades / mock_pnl 供页面标注测试数据规模。
    realized_pnl / open_cost 供对账行：现金 = 初始资金 + 已实现盈亏 - 持仓占用。
    试跑账户（vN）与本账户资金互不相通——现金/持仓/盈亏均为账户内数字。
    """
    acc = get_account(account)
    if not acc:
        return {"cash": 0.0, "market_value": 0.0, "equity": 0.0, "total_pnl": 0.0,
                "total_pnl_pct": 0.0, "initial_capital": 0.0, "realized_pnl": 0.0,
                "open_cost": 0.0, "mock_trades": 0, "mock_pnl": 0.0, "name": account}
    market_value = 0.0
    realized_pnl = 0.0
    open_cost = 0.0
    with get_db() as db:
        for row in db.execute(
            "SELECT quantity, last_price, entry_price, strategy_version FROM sim_trades "
            "WHERE account = ? AND status = 'open'", (account,)
        ):
            if row["strategy_version"] == "mock" and not include_mock:
                continue
            price = row["last_price"] or row["entry_price"]
            market_value += (row["quantity"] or 0) * (price or 0)
            if not include_mock:
                open_cost += (row["quantity"] or 0) * (row["entry_price"] or 0)
        mock_row = db.execute(
            "SELECT COUNT(*) AS n, SUM(pnl) AS s FROM sim_trades "
            "WHERE account = ? AND strategy_version = 'mock' AND status = 'closed'", (account,)
        ).fetchone()
        if not include_mock:
            real_row = db.execute(
                "SELECT SUM(pnl) AS s FROM sim_trades "
                "WHERE account = ? AND strategy_version != 'mock' AND status = 'closed'", (account,)
            ).fetchone()
            realized_pnl = real_row["s"] or 0.0
    equity = acc["cash"] + market_value
    return {
        "name": acc["name"],
        "cash": round(acc["cash"], 2),
        "market_value": round(market_value, 2),
        "equity": round(equity, 2),
        "total_pnl": round(equity - acc["initial_capital"], 2),
        "total_pnl_pct": round((equity / acc["initial_capital"] - 1) * 100, 2) if acc["initial_capital"] else 0.0,
        "initial_capital": acc["initial_capital"],
        "realized_pnl": round(realized_pnl, 2),
        "open_cost": round(open_cost, 2),
        "mock_trades": mock_row["n"] or 0,
        "mock_pnl": round(mock_row["s"] or 0.0, 2),
    }
