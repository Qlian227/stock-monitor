"""LLM 决策工具箱（function calling）：给模型的「手脚」。

只读查询工具（模型分析时按需调用补证据，而不是被动接受一次性灌注的上下文）：
- get_kline_detail        更长窗口K线明细与区间统计
- get_peer_comparison     同行业个股当日对比
- get_board_fund_flow     指定（默认所属）行业板块的资金流与排名
- get_news_detail         指定序号个股新闻的正文摘要
- get_lhb_info            近10日龙虎榜上榜记录（游资/机构行为）
- get_fundamental_snapshot 最近4期财务摘要关键指标
- get_earnings_forecast   最近报告期业绩预告
- get_valuation_percentile PE-TTM 与近3年估值分位（本地推算）
- get_supply_shock        解禁/高管增减持/大宗交易折溢价
- get_holder_stats        股东户数与增减（筹码集中度）
- get_margin_balance      个股两融余额及变化
- get_commodity_trend     商品期货主力近20日趋势

工具执行结果以紧凑中文文本返回给模型，并记录调用轨迹（symbol/name/args/result 摘要）
存入决策快照，保证每次决策的证据可溯源。
"""
import json
import logging

from . import cache

log = logging.getLogger(__name__)

# 单个工具结果回给模型的文本上限（防止超长 K 线/新闻刷爆上下文）
RESULT_LIMIT = 1500


def _ak_in_subprocess(expr: str, timeout: float = 60) -> str:
    """在独立子进程里执行一条返回 DataFrame 的 akshare 表达式，JSON 序列化传回。

    动机：akshare 部分接口（如 futures_main_sina）内部用 py_mini_racer 跑 V8 解密，
    而本机服务进程里 V8 沙箱初始化会触发 PartitionAlloc CHECK 失败、SIGTRAP 杀死
    整个进程（2026-09-13/14 两次崩溃报告同签名，见 trading_days.py docstring）。
    子进程隔离后最坏只丢这一次工具数据，服务本身不受影响。
    """
    import subprocess
    import sys

    snippet = (
        "import akshare as ak, pandas as pd, sys\n"
        f"df = {expr}\n"
        "df.to_json(sys.stdout, orient='records', force_ascii=False)\n"
    )
    r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        raise ValueError(f"akshare 子进程失败 rc={r.returncode}: {r.stderr.strip()[-200:]}")
    return r.stdout

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_kline_detail",
            "description": "查询目标个股更长周期的日K线明细与区间统计（默认已提供20日窗口，需要看60/120/250日趋势时调用）",
            "parameters": {
                "type": "object",
                "properties": {
                    "window": {"type": "integer", "enum": [60, 120, 250], "description": "回看的交易日窗口"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peer_comparison",
            "description": "查询目标个股同行业板块的成分股当日表现对比（涨跌幅前列+主力资金），判断个股在行业内的相对强弱",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_board_fund_flow",
            "description": "查询指定行业板块的主力资金净流入、当日涨跌幅与在全行业的资金排名（不传 board_name 则查目标个股所属行业）",
            "parameters": {
                "type": "object",
                "properties": {
                    "board_name": {"type": "string", "description": "行业板块名称，如「白酒」「半导体」，留空查所属行业"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_news_detail",
            "description": "查看【个股新闻】列表中指定序号新闻的正文摘要（上下文只展示标题和摘要开头，甄别利好利空实质时调用）",
            "parameters": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer", "description": "新闻序号，从 1 开始"},
                },
                "required": ["index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lhb_info",
            "description": "查询目标个股近10日龙虎榜上榜记录（席位解读/净买额），判断游资接力还是机构行为。T-1 日级数据",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fundamental_snapshot",
            "description": "查询目标个股最近4期财务摘要（营收/归母净利及同比、ROE、经营现金流、毛利率），基本面论据必须援引这些数字",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_earnings_forecast",
            "description": "查询目标个股最近报告期业绩预告（预告类型/变动幅度/公告日）。预减/首亏/下修是重大利空信号",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_valuation_percentile",
            "description": "查询目标个股 PE-TTM 与近3年估值分位（本地推算）。高估值分位显著压制买入价值",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supply_shock",
            "description": "查询目标个股供给冲击：未来90日限售解禁、近180日高管增减持、近30日大宗交易折溢价。供给压制是中期利空",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_holder_stats",
            "description": "查询目标个股最新股东户数与增减比例（户数下降=筹码集中）。T-1 披露",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_margin_balance",
            "description": "查询目标个股最近两期融资余额及变化（杠杆资金动向）。沪市/深市两融标的，T-1 数据",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_commodity_trend",
            "description": "查询商品期货主力近20日趋势与价格位置：铜/铝/原油/黄金/豆粕。商品价格是资源/加工股的直接驱动",
            "parameters": {
                "type": "object",
                "properties": {
                    "commodity": {"type": "string", "enum": ["铜", "铝", "原油", "黄金", "豆粕"],
                                   "description": "商品品种"},
                },
                "required": ["commodity"],
            },
        },
    },
]


def execute_tool(name: str, args: dict, snapshot: dict) -> str:
    """执行工具调用，返回给模型的紧凑中文文本。异常时返回错误说明（不中断决策）。"""
    symbol = snapshot["stock"]["symbol"]
    try:
        if name == "get_kline_detail":
            return _kline_detail(symbol, int(args.get("window") or 120))
        if name == "get_peer_comparison":
            return _peer_comparison(snapshot)
        if name == "get_board_fund_flow":
            return _board_fund_flow(str(args.get("board_name") or ""), snapshot)
        if name == "get_news_detail":
            return _news_detail(int(args.get("index") or 0), snapshot)
        if name == "get_lhb_info":
            return _lhb_info(symbol)
        if name == "get_fundamental_snapshot":
            return _fundamental_snapshot(symbol)
        if name == "get_earnings_forecast":
            return _earnings_forecast(symbol)
        if name == "get_valuation_percentile":
            return _valuation_percentile(symbol)
        if name == "get_supply_shock":
            return _supply_shock(symbol)
        if name == "get_holder_stats":
            return _holder_stats(symbol)
        if name == "get_margin_balance":
            return _margin_balance(symbol)
        if name == "get_commodity_trend":
            return _commodity_trend(str(args.get("commodity") or ""))
        return f"未知工具: {name}"
    except Exception as e:
        log.warning("工具 %s(%s) 执行失败: %s", name, args, e)
        return f"工具执行失败: {e}"


def _kline_detail(symbol: str, window: int) -> str:
    from .datasource import stock
    from .indicators import indicators_snapshot

    df = stock.fetch_daily(symbol, bars=window)
    ind = indicators_snapshot(df) or {}
    closes = df["close"].tolist()
    lines = []
    for i in range(max(1, len(closes) - 15), len(closes)):
        d = df["date"].iloc[i][5:]
        pct = (closes[i] / closes[i - 1] - 1) * 100
        lines.append(f"{d} 收{closes[i]:g}({pct:+.1f}%)")
    bars_txt = "；".join(lines)
    return (
        f"【{symbol} 近{window}日统计】区间涨幅 {(closes[-1] / closes[0] - 1) * 100:+.1f}%，"
        f"最高 {max(closes):g} / 最低 {min(closes):g}，现价距区间高点 {(closes[-1] / max(closes) - 1) * 100:+.1f}%；"
        f"MA5 {ind.get('ma5')} / MA10 {ind.get('ma10')} / MA20 {ind.get('ma20')} / MA60 {ind.get('ma60')}，"
        f"RSI14 {ind.get('rsi14')}，量比 {ind.get('volume_ratio')}。近15日收盘：{bars_txt}"
    )[:RESULT_LIMIT]


def _board_of(snapshot: dict) -> dict | None:
    """目标个股所属板块信息（快照 board_today 优先，回退 profile 重查）。"""
    from .datasource import em
    from .datasource.market import _match_board

    industry = snapshot["stock"].get("industry")
    if not industry:
        profile = cache.cached(f"profile:{snapshot['stock']['symbol']}", 3600, lambda: em.stock_profile(snapshot["stock"]["symbol"]))
        industry = profile.get("industry")
    if not industry:
        return None
    return _match_board([industry], cache.cached("boards", 120, em.all_boards))


def _peer_comparison(snapshot: dict) -> str:
    from .datasource import em

    board = _board_of(snapshot)
    if not board or not board.get("code"):
        return "未找到所属行业板块，无法对比"
    rows = cache.cached(f"peers:{board['code']}", 300, lambda: em.board_constituents(board["code"], limit=100))
    symbol = snapshot["stock"]["symbol"]
    target = next((r for r in rows if r["symbol"] == symbol), None)
    rank = next((i + 1 for i, r in enumerate(rows) if r["symbol"] == symbol), None)
    peers = "；".join(
        f"{r['name']} {r['pct_change']:+.1f}% 主力{_fmt_yi(r['main_net'])}"
        for r in rows[:8]
    )
    mine = f"目标股当日 {target['pct_change']:+.1f}%（行业第 {rank}/{len(rows)} 名）" if target and rank else "目标股不在板块前列"
    return f"行业「{board['name']}」今日 {board.get('pct_change', 0):+.2f}%。涨幅前8：{peers}。{mine}"[:RESULT_LIMIT]


def _board_fund_flow(board_name: str, snapshot: dict) -> str:
    from .datasource import em

    if not board_name:
        board = _board_of(snapshot)
        board_name = board["name"] if board else ""
        if not board_name:
            return "未找到所属行业板块，无法查询资金流"
    rows = cache.cached("board_flow_full", 300, em.industry_fund_flow)
    hit = next((r for r in rows if r["name"] == board_name), None)
    if hit is None:  # 宽松匹配（去Ⅱ/行业后缀、双向包含）
        stripped = board_name.rstrip("ⅡⅢ").removesuffix("行业")
        hit = next(
            (r for r in rows
             if stripped and (stripped in r["name"] or r["name"].removesuffix("行业") in stripped)),
            None,
        )
    if hit is None:
        names = "、".join(r["name"] for r in rows[:10])
        return (
            f"板块「{board_name}」不在行业资金流列表中（列表为东财行业板块命名，如：{names}…）。"
            f"请从列表中选最贴近的行业名重试"
        )[:RESULT_LIMIT]
    rank = rows.index(hit) + 1
    return (
        f"行业「{hit['name']}」主力净流入 {hit['main_net'] / 1e8:+.2f}亿（占成交 {hit['main_pct']}%），"
        f"当日 {hit['pct_change']:+.2f}%，资金排名 {rank}/{len(rows)}，领涨股 {hit['leader']}。"
        f"全行业合计 {sum(r['main_net'] for r in rows) / 1e8:+.2f}亿"
    )[:RESULT_LIMIT]


def _news_detail(index: int, snapshot: dict) -> str:
    news = snapshot["stock"].get("news") or []
    if not (1 <= index <= len(news)):
        return f"新闻序号越界（1~{len(news)}）"
    n = news[index - 1]
    return f"[{n['time'][:16]}] {n['title']}\n{n.get('content') or '（无正文）'}"[:RESULT_LIMIT]


def _lhb_info(symbol: str) -> str:
    """近10日龙虎榜上榜记录。全市场按日期范围拉一次缓存后本地过滤，避免逐股请求。"""
    import akshare as ak
    import pandas as pd

    from . import trading_days
    from .db import today

    days = [d for d in trading_days.trade_dates() if d <= today()][-10:]
    if not days:
        return "无交易日历数据"
    start, end = days[0].replace("-", ""), days[-1].replace("-", "")
    df = cache.cached(
        f"lhb:{start}:{end}", 600,
        lambda: ak.stock_lhb_detail_em(start_date=start, end_date=end),
    )
    rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
    if rows.empty:
        return "近10日未上榜"
    lines = []
    for _, r in rows.head(5).iterrows():
        net = pd.to_numeric(r.get("龙虎榜净买额"), errors="coerce")
        net_yi = f"{net / 1e8:+.2f}亿" if pd.notna(net) else "缺"
        lines.append(f"{str(r['上榜日'])[:10]} 净买额{net_yi}（{r['解读']}）")
    return f"【{symbol} 近10日龙虎榜】共 {len(rows)} 次上榜：" + "；".join(lines)


_FUND_METRICS = [
    ("营业总收入", "营收", "amt"),
    ("归母净利润", "归母净利", "amt"),
    ("经营现金流量净额", "经营现金流", "amt"),
    ("营业总收入增长率", "营收同比", "spct"),
    ("归属母公司净利润增长率", "净利同比", "spct"),
    ("净资产收益率(ROE)", "ROE", "pct"),
    ("毛利率", "毛利率", "pct"),
]


def _fundamental_snapshot(symbol: str) -> str:
    """最近 4 期财务摘要关键指标（akshare 宽表：指标在行、报告期在列且降序；金额单位元）。"""
    import akshare as ak
    import pandas as pd

    df = cache.cached(f"fundamental:{symbol}", 3600, lambda: ak.stock_financial_abstract(symbol=symbol))
    periods = [c for c in df.columns if c not in ("选项", "指标")][:4]
    if not periods:
        return "无财务摘要数据"
    rows: dict = {}
    for _, r in df.iterrows():  # 常用指标组优先（同名指标取首次出现）
        rows.setdefault(str(r["指标"]), r)
    lines = []
    for metric, label, kind in _FUND_METRICS:
        r = rows.get(metric)
        if r is None:
            continue
        cells = []
        for p in periods:
            v = pd.to_numeric(r.get(p), errors="coerce")
            if pd.isna(v):
                cells.append("—")
            elif kind == "amt":
                cells.append(f"{v / 1e8:.1f}亿")
            elif kind == "spct":
                cells.append(f"{v:+.1f}%")
            else:
                cells.append(f"{v:.1f}%")
        lines.append(f"{label}（新→旧 {' / '.join(periods)}）：{' / '.join(cells)}")
    return (f"【{symbol} 财务摘要】（报告期降序，金额折亿，同比为累计口径）\n" + "\n".join(lines))[:RESULT_LIMIT]


def _recent_quarter_ends(n: int = 4) -> list[str]:
    """最近 n 个已过季度末（YYYYMMDD，降序）。"""
    from datetime import date

    today = date.today().strftime("%Y%m%d")
    y = int(today[:4])
    ends = [f"{yy}{md}" for yy in (y, y - 1) for md in ("1231", "0930", "0630", "0331")]
    return [d for d in sorted(ends, reverse=True) if d <= today][:n]


def _earnings_forecast(symbol: str) -> str:
    """最近报告期业绩预告（全市场按报告期缓存 6h 后本地过滤，无记录说明无预告）。"""
    import akshare as ak
    import pandas as pd

    for d in _recent_quarter_ends(4):
        try:
            df = cache.cached(f"yjyg:{d}", 21600, lambda d=d: ak.stock_yjyg_em(date=d))
        except Exception as e:
            log.warning("yjyg(%s) 失败: %s", d, e)
            continue
        if df is None or len(df) == 0:
            continue
        rows = df[df["股票代码"].astype(str).str.zfill(6) == symbol]
        if rows.empty:
            continue
        out = []
        for _, r in rows.head(3).iterrows():
            amp = pd.to_numeric(r.get("业绩变动幅度"), errors="coerce")
            amp_s = f"{amp:+.1f}%" if pd.notna(amp) else "—"
            out.append(
                f"「{r.get('预告类型')}」{str(r.get('预测指标') or '')[:14]} 变动幅度{amp_s}"
                f"（公告日 {str(r.get('公告日期'))[:10]}）"
            )
        return f"【{symbol} 业绩预告（报告期 {d[:4]}-{d[4:6]}-{d[6:]}）】" + "；".join(out)
    return "最近几个报告期无业绩预告"


def _ttm_ladder_from_cumulative(periods: list[str], cumul: list[float]) -> list[tuple[str, float]]:
    """纯函数：报告期（YYYYMMDD 升序）累计归母净利 → [(报告期末, TTM净利合计)] 阶梯。

    季度单期 = 本期累计 - 上一期累计（同年内连续季度）；Q1 单期 = 本期累计。
    TTM = 连续 4 个季度单期合计；序列缺口或不足 4 期的位置不出阶梯。
    """
    def _next_quarter(p1: str, p2: str) -> bool:
        return (int(p2[:4]) - int(p1[:4])) * 4 + (int(p2[4:6]) - int(p1[4:6])) // 3 == 1

    singles: list[tuple[str, float | None]] = []
    for i, (p, c) in enumerate(zip(periods, cumul)):
        if p[4:6] == "03":
            singles.append((p, c))
        elif i > 0 and periods[i - 1][:4] == p[:4] and _next_quarter(periods[i - 1], p):
            singles.append((p, c - cumul[i - 1]))
        else:
            singles.append((p, None))  # Q1 以外的首期或序列缺口
    ladder = []
    for i in range(3, len(singles)):
        window = singles[i - 3: i + 1]
        if any(v is None for _, v in window):
            continue
        if all(_next_quarter(window[j][0], window[j + 1][0]) for j in range(3)):
            ladder.append((window[-1][0], sum(v for _, v in window)))
    return ladder


def _pe_percentile(closes: list, dates: list[str], ps_ladder: list[tuple[str, float]]) -> tuple[float, float] | None:
    """纯函数：收盘序列 + 每股TTM净利阶梯（(YYYY-MM-DD, 每股TTM)）→ (当前PE, 近3年分位%)。

    每日 PE = close / 截至 d 已披露的最新报告期每股 TTM（按报告期末近似对齐，略超前于实际公告日）。
    """
    import bisect

    if not ps_ladder or len(closes) < 60:
        return None
    ladder_dates = [p for p, _ in ps_ladder]
    pe = []
    for c, d in zip(closes, dates):
        i = bisect.bisect_right(ladder_dates, d) - 1
        if i < 0 or c is None:
            continue
        ps = ps_ladder[i][1]
        if ps and ps > 0:
            pe.append(c / ps)
    if len(pe) < 60:
        return None
    window = pe[-750:]
    now = window[-1]
    return now, round(sum(1 for x in window if x <= now) / len(window) * 100, 1)


def _supply_shock(symbol: str) -> str:
    """供给冲击三件套：解禁队列 / 高管增减持 / 大宗交易折溢价。三项独立降级。"""
    from datetime import datetime, timedelta

    import akshare as ak
    import pandas as pd

    from .db import today

    t = today()
    segs = []

    # ① 限售解禁（未来 90 日）
    try:
        df = cache.cached(f"restricted:{symbol}", 21600, lambda: ak.stock_restricted_release_queue_em(symbol=symbol))
        if df is None or len(df) == 0:
            segs.append("解禁：无待解禁（无解禁队列）")
        else:
            end90 = (datetime.strptime(t, "%Y-%m-%d") + timedelta(days=90)).strftime("%Y-%m-%d")
            rows = df[
                (pd.to_datetime(df["解禁时间"], errors="coerce") >= t)
                & (pd.to_datetime(df["解禁时间"], errors="coerce") <= end90)
            ]
            if len(rows):
                qty = pd.to_numeric(rows["实际解禁数量"], errors="coerce").sum()
                ratio = pd.to_numeric(rows["占总市值比例"], errors="coerce").max()  # 接口为小数（0.413=41.3%）
                days = "、".join(str(d)[:10] for d in rows["解禁时间"].head(3))
                segs.append(
                    f"解禁：未来90日 {qty / 1e8:.2f} 亿股（占总市值最高 {ratio * 100:.1f}%），解禁日 {days}"
                )
            else:
                segs.append("解禁：未来90日无解禁")
    except Exception as e:
        log.warning("restricted(%s) 失败: %s", symbol, e)

    # ② 高管增减持（近 180 日公告，全市场大表日缓存后本地过滤）
    try:
        df = cache.cached("ggcg:all", 21600, lambda: ak.stock_ggcg_em(symbol="全部"))
        rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
        cut = (datetime.strptime(t, "%Y-%m-%d") - timedelta(days=180)).strftime("%Y-%m-%d")
        rows = rows[pd.to_datetime(rows["公告日"], errors="coerce") >= cut]
        if len(rows):
            inc = pd.to_numeric(rows.loc[rows["持股变动信息-增减"] == "增持", "持股变动信息-变动数量"], errors="coerce").sum()
            dec = pd.to_numeric(rows.loc[rows["持股变动信息-增减"] == "减持", "持股变动信息-变动数量"], errors="coerce").sum()
            segs.append(
                f"高管增减持：近180日 增持 {inc:.1f} 万股 / 减持 {dec:.1f} 万股（净 {(inc - dec):+.1f} 万股，{len(rows)} 笔）"
            )
        else:
            segs.append("高管增减持：近180日无记录")
    except Exception as e:
        log.warning("ggcg(%s) 失败: %s", symbol, e)

    # ③ 大宗交易（近 30 日，折溢价用腾讯K线收盘价自算）
    try:
        start = (datetime.strptime(t, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y%m%d")
        df = cache.cached(
            f"dzjy:{start}", 21600, lambda: ak.stock_dzjy_mrmx(start_date=start, end_date=t.replace("-", ""))
        )
        rows = df[df["证券代码"].astype(str).str.zfill(6) == symbol]
        if len(rows):
            amt = pd.to_numeric(rows["成交额"], errors="coerce").sum()
            prem = _block_premium_avg(symbol, rows)
            prem_s = f"，平均折溢价 {prem:+.1f}%" if prem is not None else ""
            segs.append(f"大宗交易：近30日 {len(rows)} 笔、成交额 {amt / 1e8:.2f} 亿{prem_s}")
        else:
            segs.append("大宗交易：近30日无记录")
    except Exception as e:
        log.warning("dzjy(%s) 失败: %s", symbol, e)

    if not segs:
        return "供给冲击数据全部缺失"
    return f"【{symbol} 供给冲击】" + "；".join(segs) + "。（解禁/减持是供给压制，大宗折价是承接弱信号）"


def _block_premium_avg(symbol: str, rows) -> float | None:
    """大宗成交价相对当日收盘的折溢价均值（%）。K线缺失的日期跳过，样本不足返回 None。"""
    import pandas as pd

    from .datasource import stock

    try:
        k = stock.fetch_daily(symbol, bars=60)
        closes = {str(d): c for d, c in zip(k["date"], k["close"])}
    except Exception:
        return None
    prem, n = 0.0, 0
    for _, r in rows.iterrows():
        c = closes.get(str(r["交易日期"])[:10])
        px = pd.to_numeric(r.get("成交价"), errors="coerce")
        if c and pd.notna(px) and c > 0:
            prem += (px / c - 1) * 100
            n += 1
    return round(prem / n, 1) if n else None


def _holder_stats(symbol: str) -> str:
    """股东户数最新一期（筹码集中/分散信号）。接口参数为季度末日期，从最近季度末回退找有数期。"""
    import akshare as ak

    for qe in _recent_quarter_ends(6):
        try:
            df = cache.cached(f"gdhs:{qe}", 21600, lambda qe=qe: ak.stock_zh_a_gdhs(symbol=qe))
        except Exception as e:
            log.warning("gdhs(%s) 失败: %s", qe, e)
            continue
        if df is None or len(df) == 0:
            continue
        rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
        if rows.empty:
            continue
        r = rows.iloc[0]
        return (
            f"【{symbol} 股东户数】截至 {str(r['股东户数统计截止日-本次'])[:10]}：本次 {int(r['股东户数-本次'])} 户，"
            f"较上次 {int(r['股东户数-上次'])} 户 变动 {r['股东户数-增减比例']:+.1f}%"
            f"（户数下降=筹码集中，上升=分散；户均持股 {r.get('户均持股数量', '—')} 股）。数据为 T-1 披露"
        )
    return "最近几个季度无股东户数数据"


def _margin_balance(symbol: str) -> str:
    """个股两融（沪市 sse / 深市 szse，T-1 披露沿交易日回退）。最近两期融资余额及变化。

    全市场明细按「交易所+日期」整表缓存后本地过滤（严禁逐股请求，缓存键不含 symbol）。
    """
    import akshare as ak
    import pandas as pd

    from . import trading_days
    from .db import today

    exchange = "szse" if symbol[0] in "03" else "sse"
    code_col = "证券代码" if exchange == "szse" else "标的证券代码"

    def _fetch(dd: str):
        if exchange == "sse":
            return cache.cached(f"margin_sse:{dd}", 3600, lambda: ak.stock_margin_detail_sse(date=dd))
        return cache.cached(f"margin_szse:{dd}", 3600, lambda: ak.stock_margin_detail_szse(date=dd))

    days = [d for d in trading_days.trade_dates() if d <= today()][-6:]
    balances: list[tuple[str, float]] = []
    for d in reversed(days):  # 从最近往回，取到两期即止
        dd = d.replace("-", "")
        try:
            df = _fetch(dd)
        except Exception as e:
            log.warning("margin(%s %s) 失败: %s", exchange, dd, e)
            continue
        if df is None or len(df) == 0:
            continue
        rows = df[df[code_col].astype(str).str.zfill(6) == symbol]
        if rows.empty:
            continue
        v = pd.to_numeric(rows.iloc[0]["融资余额"], errors="coerce")
        if pd.notna(v):
            balances.append((d, float(v)))
        if len(balances) >= 2:
            break
    if not balances:
        return "非两融标的或数据缺失"
    (d0, v0), older = balances[0], balances[1] if len(balances) > 1 else None
    chg = f"，较 {older[0]} {(v0 - older[1]) / 1e8:+.2f} 亿" if older else ""
    return f"【{symbol} 融资余额】{d0} {v0 / 1e8:.2f} 亿{chg}（杠杆资金动向，T-1 数据）"


_COMMODITY_MAP = {"铜": "CU0", "铝": "AL0", "原油": "SC0", "黄金": "AU0", "豆粕": "M0"}


def _commodity_trend(commodity: str) -> str:
    """商品期货主力近 20 日趋势与价格位置（有色/能源/贵金属/农业股的直接驱动）。"""
    from datetime import datetime, timedelta

    import akshare as ak
    import pandas as pd

    from .db import today

    code = _COMMODITY_MAP.get(commodity.strip(), commodity.strip().upper())
    end = today().replace("-", "")
    start = (datetime.strptime(today(), "%Y-%m-%d") - timedelta(days=45)).strftime("%Y%m%d")

    def _fetch():
        import io

        import pandas as pd

        # futures_main_sina 内部走 py_mini_racer(V8)，必须子进程隔离（见 _ak_in_subprocess）
        out = _ak_in_subprocess(
            f"ak.futures_main_sina(symbol={code!r}, start_date={start!r}, end_date={end!r})")
        return pd.read_json(io.StringIO(out))

    try:
        df = cache.cached(f"futures:{code}:{start}", 3600, _fetch)
    except Exception as e:
        return f"品种「{commodity}」（{code}）行情不可得: {e}"
    if df is None or len(df) < 2:
        return f"品种「{commodity}」（{code}）无数据"
    tail = df.tail(20)
    closes = pd.to_numeric(tail["收盘价"], errors="coerce").dropna()
    if len(closes) < 2:
        return f"品种「{commodity}」（{code}）数据异常"
    chg20 = closes.iloc[-1] / closes.iloc[0] - 1
    hi, lo = closes.max(), closes.min()
    pos = (closes.iloc[-1] - lo) / (hi - lo) * 100 if hi > lo else 50.0
    return (
        f"【{commodity}（{code} 主力）】近20日 {chg20 * 100:+.1f}%，最新 {closes.iloc[-1]:g}，"
        f"处于20日区间 {pos:.0f}% 分位（高=趋势强）。商品价格是资源/加工股的直接成本或营收驱动"
    )


def _valuation_percentile(symbol: str) -> str:
    """PE-TTM 与近 3 年分位：腾讯K线 × 东财总股本 × 财务摘要滚动 TTM 本地推算（修正版算法：
    每个历史日期用当时已披露的滚动四季净利，而非当前 TTM 套全序列——后者会退化为价格分位）。"""
    import akshare as ak
    import pandas as pd

    from .datasource import em

    try:
        df = cache.cached(f"fundamental:{symbol}", 3600, lambda: ak.stock_financial_abstract(symbol=symbol))
        row = next((r for _, r in df.iterrows() if str(r["指标"]) == "归母净利润"), None)
        if row is None:
            return "财务摘要无归母净利润，估值分位不可算"
        pairs = [
            (c, pd.to_numeric(row.get(c), errors="coerce"))
            for c in df.columns if c not in ("选项", "指标")
        ]
        pairs = sorted(((c, float(v)) for c, v in pairs if pd.notna(v)))[-16:]  # 升序取最近 4 年（原表列降序）
    except Exception as e:
        return f"财务摘要获取失败: {e}"
    ladder = _ttm_ladder_from_cumulative([c for c, _ in pairs], [v for _, v in pairs])
    if len(ladder) < 4:
        return "上市未满一年，估值分位不可算"
    try:
        shares = cache.cached(f"spot:{symbol}", 5, lambda: em.stock_spot(symbol)).get("total_shares")
    except Exception:
        shares = None
    if not shares:
        return "总股本不可得，估值分位不可算"
    ps_ladder = [(f"{p[:4]}-{p[4:6]}-{p[6:]}", ttm / shares) for p, ttm in ladder]
    if ps_ladder[-1][1] <= 0:
        return "PE-TTM<0（最近四季归母净利为负），不给买入锚"
    try:
        from .datasource import kline
        from .datasource.stock import normalize_symbol

        code, prefix = normalize_symbol(symbol)
        k = kline.fetch_kline(f"{prefix}{code}", bars=750, fq="")  # 不复权：与现价×当前股本口径一致
    except Exception as e:
        return f"K线获取失败: {e}"
    res = _pe_percentile(k["close"].tolist(), [str(d) for d in k["date"].tolist()], ps_ladder)
    if res is None:
        return "K线或净利数据不足，估值分位不可算"
    pe_now, pct = res
    return (
        f"【{symbol} 估值】PE-TTM {pe_now:.1f}，近3年分位 {pct:.0f}%（滚动四季净利推算，报告期末近似对齐；"
        f"PE<0 时为亏损，不给买入锚）"
    )


def _fmt_yi(v) -> str:
    return f"{v / 1e8:+.2f}亿" if isinstance(v, (int, float)) else "缺"


def run_tool_loop(snapshot: dict, post_fn, messages: list, max_rounds: int = 6):
    """工具循环驱动（analyzer 调用）：post_fn(messages, tools) 返回助手消息 dict。

    返回 (最终文本, 调用轨迹)。上限 6 轮（观测峰值 4 轮 + 2 轮自纠余量），
    超过轮次强制收尾（不带 tools 再问一次）。
    post_fn 抛 ToolsUnsupportedError 时由调用方降级单轮。
    """
    trace = []
    tools = TOOL_SPECS
    for _ in range(max_rounds):
        msg = post_fn(messages, tools)
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or "", trace
        messages.append(msg)
        for tc in calls:
            fn = tc["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(fn["name"], args, snapshot)
            trace.append({"name": fn["name"], "args": args, "result": result[:200]})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
    # 轮次用尽：收掉工具，要求直接给结论
    messages.append({"role": "user", "content": "（工具调用次数已达上限，请基于已有信息直接输出最终 JSON 结论）"})
    msg = post_fn(messages, None)
    return msg.get("content") or "", trace


class ToolsUnsupportedError(Exception):
    """服务商不支持 tools 参数（400），调用方应降级为单轮模式。"""
