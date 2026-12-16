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
- get_supply_shock        解禁/股东增减持/大宗交易折溢价
- get_holder_stats        股东户数与增减（筹码集中度）
- get_margin_balance      个股两融余额及变化
- get_commodity_trend     商品期货主力近20日趋势

工具执行结果以紧凑中文文本返回给模型，并记录调用轨迹（symbol/name/args/result 摘要）
存入决策快照，保证每次决策的证据可溯源。
"""
import json
import logging
import math
import time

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
            "description": "查询目标个股供给冲击：未来90日限售解禁、近180日股东增减持、近30日大宗交易折溢价。供给压制是中期利空",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_holder_stats",
            "description": "查询目标个股最新股东户数与增减比例（户数下降=筹码集中）。以统计截止日为准",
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
            return _valuation_percentile(symbol, snapshot["stock"])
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
        return f"工具执行失败，来源不可用（{type(e).__name__}）"


def _kline_detail(symbol: str, window: int) -> str:
    from .datasource import history, stock
    from .indicators import indicators_snapshot

    df = (stock.closed_daily(symbol, min_bars=window) if window <= history.HORIZON
          else stock.fetch_daily(symbol, bars=window+1))
    df = df[df["date"].astype(str).str[:10] <= history.cutoff()].tail(window)
    if len(df)<2:
        return "已收盘日线缺失"
    ind = indicators_snapshot(df) or {}
    closes = df["close"].tolist()
    lines = []
    for i in range(max(1, len(closes) - 15), len(closes)):
        d = df["date"].iloc[i][5:]
        pct = (closes[i] / closes[i - 1] - 1) * 100
        lines.append(f"{d} 收{closes[i]:g}({pct:+.1f}%)")
    bars_txt = "；".join(lines)
    return (
        f"【{symbol} 近{window}日统计】日线 {df.date.iloc[0]} 至 {df.date.iloc[-1]} 共{len(df)}条，区间涨幅 {(closes[-1] / closes[0] - 1) * 100:+.1f}%，"
        f"最高 {max(closes):g} / 最低 {min(closes):g}，现价距区间高点 {(closes[-1] / max(closes) - 1) * 100:+.1f}%；"
        f"MA5 {ind.get('ma5')} / MA10 {ind.get('ma10')} / MA20 {ind.get('ma20')} / MA60 {ind.get('ma60')}，"
        f"RSI14 {ind.get('rsi14')}，量比 {ind.get('volume_ratio')}。近15日收盘：{bars_txt}"
    )[:RESULT_LIMIT]


def _peer_comparison(snapshot: dict) -> str:
    from .datasource import listings

    target = snapshot["stock"]
    board = target.get("board_today")
    day = target.get("evidence_day")
    market = cache.peek("listings:market") or {}
    if not day or not board or market.get("date") != day or board.get("date") != day:
        return "同日行业行情缺失"
    rows = [dict(symbol=r["f12"], name=r["f14"], pct_change=r["f3"], main_net=r.get("f62"))
            for r in market["rows"] if r.get("f100") == target.get("industry") and listings.quote_day(r) == day]
    rows.sort(key=lambda r: -r["pct_change"])
    rank = next((i+1 for i,r in enumerate(rows) if r["symbol"] == target["symbol"]), None)
    if not rank:
        return "行业样本中目标股票缺失，无法核实排名"
    peers = "；".join(f"{r['name']} {r['pct_change']:+.1f}% 主力{_fmt_yi(r['main_net'])}" for r in rows[:8])
    return (f"东财 {day or ''} 行业「{board['name']}」{board['pct_change']:+.2f}%。"
            f"涨幅前8：{peers}。目标股在可用样本中行业第 {rank}/{len(rows)} 名")[:RESULT_LIMIT]


def _board_fund_flow(board_name: str, snapshot: dict) -> str:
    from .datasource.market import _match_board, _number

    day = snapshot["stock"].get("evidence_day")
    boards = cache.peek("boards") or {}
    hit = _match_board([board_name], boards) if board_name else snapshot["stock"].get("board_today")
    if not day or not hit or hit.get("date") != day or not _number(hit.get("main_net")):
        return "同日行业资金缺失，禁止相似名称代替"
    peers = sorted((b for b in boards.values() if b.get("date") == day and b.get("level") == hit.get("level")
                    and _number(b.get("main_net"))), key=lambda b: -b["main_net"])
    rank = next((i+1 for i,b in enumerate(peers) if b.get("code") == hit["code"]), None)
    suffix = f"，同级可用行业资金排名 {rank}/{len(peers)}" if rank else ""
    return f"东财 {day} 行业「{hit['name']}」主力净额 {_fmt_yi(hit['main_net'])}，涨跌 {hit['pct_change']:+.2f}%{suffix}"


def _news_detail(index: int, snapshot: dict) -> str:
    news = snapshot["stock"].get("news") or []
    if not (1 <= index <= len(news)):
        return f"新闻序号越界（1~{len(news)}）"
    n = news[index - 1]
    return f"[{n['time'][:16]}] {n['source'] if n.get('source') else '东财新闻'} {n.get('url') or ''} {n['title']}\n{n.get('content') or '（无正文）'}"[:RESULT_LIMIT]


def _lhb_info(symbol: str) -> str:
    """近10日龙虎榜上榜记录，按代码和交易日查询。"""
    import pandas as pd

    from . import trading_days
    from .db import today

    days = [d for d in trading_days.trade_dates() if d <= today()][-10:]
    if not days:
        return "无交易日历数据"
    start, end = days[0].replace("-", ""), days[-1].replace("-", "")
    df = cache.cached(
        f"lhb:{symbol}:{start}:{end}", 600,
        lambda: _report(symbol, "RPT_DAILYBILLBOARD_DETAILSNEW", {
            "SECURITY_CODE": "代码", "TRADE_DATE": "上榜日", "EXPLAIN": "解读",
            "BILLBOARD_NET_AMT": "龙虎榜净买额"},
            f"(TRADE_DATE>='{days[0]}')(TRADE_DATE<='{days[-1]}')", "TRADE_DATE"),
    )
    rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
    rows = rows[rows["上榜日"].astype(str).str[:10].isin(days)]
    if rows.empty:
        return f"东财近10日未上榜（可查交易日 {days[0]} 至 {days[-1]}）"
    lines = []
    for _, r in rows.head(5).iterrows():
        net = pd.to_numeric(r.get("龙虎榜净买额"), errors="coerce")
        net_yi = f"{net / 1e8:+.2f}亿" if pd.notna(net) else "缺"
        lines.append(f"{str(r['上榜日'])[:10]} 净买额{net_yi}（{r['解读']}）")
    return f"【{symbol} 东财近10日龙虎榜 {days[0]} 至 {days[-1]}】共 {len(rows)} 次上榜：" + "；".join(lines)


_FUND_METRICS = [
    ("营业总收入", "营收", "amt"),
    ("归母净利润", "归母净利", "amt"),
    ("经营现金流量净额", "经营现金流", "amt"),
    ("营业总收入增长率", "营收同比", "spct"),
    ("归属母公司净利润增长率", "净利同比", "spct"),
    ("净资产收益率(ROE)", "ROE", "pct"),
    ("毛利率", "毛利率", "pct"),
]


def financials(symbol: str) -> dict | None:
    """最近 4 期财务摘要关键指标（akshare 宽表：指标在行、报告期在列且降序；金额单位元）。"""
    import akshare as ak
    import pandas as pd

    df = cache.cached(f"fundamental:{symbol}", 3600, lambda: ak.stock_financial_abstract(symbol=symbol))
    periods = sorted(set(df.columns) & set(_recent_quarter_ends(8)), reverse=True)[:4]
    if not periods:
        return None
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
        lines.append({"name": label, "values": cells})
    return {"periods": [str(v) for v in periods], "rows": lines} if lines else None


def _fundamental_snapshot(symbol: str) -> str:
    data = financials(symbol)
    if not data:
        return "无财务摘要数据"
    periods = " / ".join(data["periods"])
    lines = [f"{r['name']}（新→旧 {periods}）：{' / '.join(r['values'])}" for r in data["rows"]]
    return (f"【{symbol} 财务摘要 · AKShare】（报告期降序，金额折亿，同比为累计口径）\n" + "\n".join(lines))[:RESULT_LIMIT]


def _recent_quarter_ends(n: int = 4) -> list[str]:
    """最近 n 个已过季度末（YYYYMMDD，降序）。"""
    from . import db

    today = db.today().replace("-", "")
    y = int(today[:4])
    ends = [f"{yy}{md}" for yy in range(y, y - n // 4 - 2, -1) for md in ("1231", "0930", "0630", "0331")]
    return [d for d in sorted(ends, reverse=True) if d <= today][:n]


def _earnings_forecast(symbol: str) -> str:
    """只保留近期已公告、未被正式财报覆盖的预告。"""
    from .db import today
    import pandas as pd

    df = cache.cached(f"yjyg:{symbol}", 21600, lambda: _quarter_data(symbol,
        "RPT_PUBLIC_OP_NEWPREDICT", {"SECURITY_CODE": "股票代码", "REPORT_DATE": "报告期",
        "NOTICE_DATE": "公告日期", "PREDICT_FINANCE": "预测指标", "PREDICT_TYPE": "预告类型",
        "INCREASE_JZ": "业绩变动幅度"}, "REPORT_DATE", 4))
    rows = df[df["股票代码"].astype(str).str.zfill(6) == symbol]
    now = pd.Timestamp(today())
    report = pd.to_datetime(rows["报告期"], errors="coerce")
    notice = pd.to_datetime(rows["公告日期"], errors="coerce")
    latest = cache.peek(f"fundamental:{symbol}")
    published = max((str(c) for c in latest.columns if str(c).isdigit()), default="") if latest is not None else ""
    rows = rows[notice.between(now-pd.Timedelta(days=45), now, inclusive="left") &
                report.between(now-pd.Timedelta(days=45), now+pd.Timedelta(days=92)) &
                (report.dt.strftime("%Y%m%d") > published)].sort_values(["报告期","公告日期"], ascending=False)
    if not rows.empty:
        d = str(rows.iloc[0]["报告期"])[:10].replace("-", "")
        rows = rows[(rows["报告期"] == rows.iloc[0]["报告期"]) & (rows["公告日期"] == rows.iloc[0]["公告日期"])]
        out = []
        for _, r in rows.head(3).iterrows():
            amp = pd.to_numeric(r.get("业绩变动幅度"), errors="coerce")
            amp_s = f"{amp:+.1f}%" if pd.notna(amp) else "—"
            out.append(
                f"「{r.get('预告类型')}」{str(r.get('预测指标') or '')[:14]} 变动幅度{amp_s}"
                f"（公告日 {str(r.get('公告日期'))[:10]}）"
            )
        return f"【{symbol} 东财业绩预告，仅为当时预期，非已实现业绩（报告期 {d[:4]}-{d[4:6]}-{d[6:]}）】" + "；".join(out)
    return "近期无业绩预告可用，旧预告不得代替实际财报"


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


def _report(symbol, report, fields, condition, order):
    """单股小表。源端过滤，缺字段或截断均按不可用处理。"""
    import httpx
    import pandas as pd

    if not (symbol.isascii() and symbol.isdigit() and len(symbol) == 6):
        raise ValueError("股票代码无效")
    response = httpx.get("https://datacenter-web.eastmoney.com/api/data/v1/get", params={
        "reportName": report, "source": "WEB", "client": "WEB",
        "columns": ",".join(fields), "sortColumns": order, "sortTypes": "-1",
        "filter": f'(SECURITY_CODE="{symbol}")' + condition,
        "pageSize": 500, "pageNumber": 1,
    }, timeout=4)
    response.raise_for_status()
    payload = response.json()
    result = payload.get("result")
    if result is None and payload.get("message") == "返回数据为空":
        rows = []
    elif payload.get("success") and result and result["count"] == len(result["data"]):
        rows = result["data"]
    else:
        raise ValueError("单股数据不完整")
    if any(row.get("SECURITY_CODE") != symbol or not fields.keys() <= row.keys() for row in rows):
        raise ValueError("单股字段不匹配")
    return pd.DataFrame(rows, columns=list(fields)).rename(columns=fields)


def _holder_changes(symbol, cut):
    return _report(symbol, "RPT_SHARE_HOLDER_INCREASE", {
        "SECURITY_CODE": "代码", "NOTICE_DATE": "公告日", "DIRECTION": "持股变动信息-增减",
        "CHANGE_NUM": "持股变动信息-变动数量"}, f"(NOTICE_DATE>='{cut}')", "NOTICE_DATE")


def _blocks(symbol, start, end):
    return _report(symbol, "RPT_DATA_BLOCKTRADE", {
        "SECURITY_CODE": "证券代码", "TRADE_DATE": "交易日期", "DEAL_PRICE": "成交价", "DEAL_AMT": "成交额"},
        f"(TRADE_DATE>='{start}')(TRADE_DATE<='{end}')", "TRADE_DATE")


def _quarter_data(symbol, report, fields, date_field, n):
    ends = _recent_quarter_ends(n)
    dates = [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in ends]
    if report == "RPT_PUBLIC_OP_NEWPREDICT":
        import pandas as pd
        from .db import today

        quarter = pd.Timestamp(today()).to_period("Q").end_time.date().isoformat()
        dates = sorted(set([quarter, *dates]), reverse=True)
    condition = f"({date_field}>='{dates[-1]}')({date_field}<='{dates[0]}')"
    rows = _report(symbol, report, fields, condition, date_field)
    return rows[rows[fields[date_field]].astype(str).str[:10].isin(dates)]


def _supply_shock(symbol: str) -> str:
    """供给冲击三件套：解禁队列 / 股东增减持 / 大宗交易折溢价。三项独立降级。"""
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

    # 股东公告按股票和公告日过滤，禁止全市场历史翻页。
    try:
        cut = (datetime.strptime(t, "%Y-%m-%d") - timedelta(days=180)).strftime("%Y-%m-%d")
        df = cache.cached(f"ggcg:{symbol}:{cut}", 21600, lambda: _holder_changes(symbol, cut))
        rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
        rows = rows[pd.to_datetime(rows["公告日"], errors="coerce").between(cut, t, inclusive="left")]
        if len(rows):
            inc = pd.to_numeric(rows.loc[rows["持股变动信息-增减"] == "增持", "持股变动信息-变动数量"], errors="coerce").sum()
            dec = pd.to_numeric(rows.loc[rows["持股变动信息-增减"] == "减持", "持股变动信息-变动数量"], errors="coerce").sum()
            segs.append(
                f"股东增减持：近180日 增持 {inc:.1f} 万股 / 减持 {dec:.1f} 万股（净 {(inc - dec):+.1f} 万股，{len(rows)} 笔）"
            )
        else:
            segs.append("股东增减持：近180日无记录")
    except Exception as e:
        log.warning("ggcg(%s) 失败: %s", symbol, e)

    # ③ 大宗交易（近 30 日，折溢价用腾讯K线收盘价自算）
    try:
        start = (datetime.strptime(t, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
        df = cache.cached(
            f"dzjy:{symbol}:{start}", 21600, lambda: _blocks(symbol, start, t)
        )
        rows = df[df["证券代码"].astype(str).str.zfill(6) == symbol]
        rows = rows[pd.to_datetime(rows["交易日期"], errors="coerce").between(start, t)]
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
    return f"【{symbol} 东财供给冲击，截至 {t}】" + "；".join(segs) + "。（解禁/减持是供给压制，大宗折价是承接弱信号）"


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
    """最近六个季度的最新一期股东户数。"""
    df = cache.cached(f"gdhs:{symbol}", 21600, lambda: _quarter_data(symbol,
        "RPT_HOLDERNUM_DET", {"SECURITY_CODE": "代码", "END_DATE": "股东户数统计截止日-本次",
        "HOLDER_NUM": "股东户数-本次", "PRE_HOLDER_NUM": "股东户数-上次",
        "HOLDER_NUM_RATIO": "股东户数-增减比例", "AVG_HOLD_NUM": "户均持股数量"}, "END_DATE", 6))
    rows = df[df["代码"].astype(str).str.zfill(6) == symbol]
    ends = _recent_quarter_ends(6)
    rows = rows[rows["股东户数统计截止日-本次"].astype(str).str[:10].str.replace("-", "").isin(ends)]
    if not rows.empty:
        r = rows.iloc[0]
        return (
            f"【{symbol} 股东户数】截至 {str(r['股东户数统计截止日-本次'])[:10]}：本次 {int(r['股东户数-本次'])} 户，"
            f"较上次 {int(r['股东户数-上次'])} 户 变动 {r['股东户数-增减比例']:+.1f}%"
            f"（户数下降=筹码集中，上升=分散；户均持股 {r.get('户均持股数量', '—')} 股）。东财季度统计"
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
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=3)
    recent = {d: pool.submit(_fetch, d.replace("-", "")) for d in days[-3:]}
    pool.shutdown(wait=False)
    for d in reversed(days):
        dd = d.replace("-", "")
        try:
            df = recent[d].result() if d in recent else _fetch(dd)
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
    return f"【{symbol} 融资余额】{d0} {v0 / 1e8:.2f} 亿{chg}（交易所披露）"


_COMMODITY_MAP = {"铜": "CU0", "铝": "AL0", "原油": "SC0", "黄金": "AU0", "豆粕": "M0"}


def _commodity_trend(commodity: str) -> str:
    """商品期货主力近 20 日趋势与价格位置（有色/能源/贵金属/农业股的直接驱动）。"""
    from datetime import datetime, timedelta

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
            f"ak.futures_main_sina(symbol={code!r}, start_date={start!r}, end_date={end!r})", timeout=7)
        return pd.read_json(io.StringIO(out))

    try:
        df = cache.cached(f"futures:{code}:{start}", 3600, _fetch)
    except Exception as e:
        return f"品种「{commodity}」（{code}）行情不可得（{type(e).__name__}）"
    if df is None or len(df) < 2:
        return f"品种「{commodity}」（{code}）无数据"
    df = df.assign(日期=pd.to_datetime(df["日期"], errors="coerce"))
    tail = df[df["日期"]<=today()].sort_values("日期").tail(20)
    if tail.empty:
        return "商品行情无有效日期"
    closes = pd.to_numeric(tail["收盘价"], errors="coerce").dropna()
    if len(closes) < 2:
        return f"品种「{commodity}」（{code}）数据异常"
    chg20 = closes.iloc[-1] / closes.iloc[0] - 1
    hi, lo = closes.max(), closes.min()
    pos = (closes.iloc[-1] - lo) / (hi - lo) * 100 if hi > lo else 50.0
    return (
        f"【{commodity}（{code} 主力）新浪截至 {tail.日期.iloc[-1].date()}】近20日 {chg20 * 100:+.1f}%，最新 {closes.iloc[-1]:g}，"
        f"处于20日区间 {pos:.0f}% 分位（高=趋势强）。商品价格是资源/加工股的直接成本或营收驱动"
    )


def _valuation_percentile(symbol: str, context: dict) -> str:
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
        valid_periods = set(_recent_quarter_ends(20))
        pairs = [
            (c, pd.to_numeric(row.get(c), errors="coerce"))
            for c in df.columns if c in valid_periods
        ]
        pairs = sorted(((c, float(v)) for c, v in pairs if pd.notna(v)))[-16:]  # 升序取最近 4 年（原表列降序）
    except Exception as e:
        return f"财务摘要获取失败（{type(e).__name__}）"
    ladder = _ttm_ladder_from_cumulative([c for c, _ in pairs], [v for _, v in pairs])
    if len(ladder) < 4:
        return "上市未满一年，估值分位不可算"
    if ladder[-1][1] <= 0:
        return "PE-TTM<0（最近四季归母净利为负），不给买入锚"
    def load_shares():
        from datetime import datetime
        from .datasource import local

        quote = context.get("spot") or {}
        if not quote.get("total_shares"):
            quote = em.stock_spot(symbol)
        if quote.get("code") != symbol:
            return None
        if day and datetime.fromtimestamp(quote["quote_time"], local.CN).date().isoformat() != day:
            return None
        return quote.get("total_shares")

    day = context.get("evidence_day")
    try:
        shares = cache.cached(f"shares:{symbol}:{day}", 1800, load_shares)
    except Exception:
        shares = None
    if not isinstance(shares, (int,float)) or not math.isfinite(shares) or shares<=0:
        cap = context.get("market_cap")
        if context.get("evidence_day") and isinstance(cap, (int,float)) and math.isfinite(cap) and cap>0:
            return (f"【{symbol} 东财 {context['evidence_day']}】总市值 / 截至 {ladder[-1][0]} 滚动净利，"
                    f"估算 PE-TTM {cap/ladder[-1][1]:.1f}。股本缺少，未计算历史分位")
        return "总股本及同日总市值不可得，估值分位不可算"
    ps_ladder = [(f"{p[:4]}-{p[4:6]}-{p[6:]}", ttm / shares) for p, ttm in ladder]
    try:
        from .datasource import kline
        from .datasource.stock import normalize_symbol

        code, prefix = normalize_symbol(symbol)
        k = kline.fetch_kline(f"{prefix}{code}", bars=750, fq="")  # 不复权：与现价×当前股本口径一致
    except Exception as e:
        return f"K线获取失败（{type(e).__name__}）"
    res = _pe_percentile(k["close"].tolist(), [str(d) for d in k["date"].tolist()], ps_ladder)
    if res is None:
        return "K线或净利数据不足，估值分位不可算"
    pe_now, pct = res
    return (
        f"【{symbol} 估值】PE-TTM {pe_now:.1f}，截至 {k['date'].iloc[-1]} 样本分位 {pct:.0f}%（腾讯K线与东财股本，按当前股本与报告期末近似，非历史披露日；"
        f"PE<0 时为亏损，不给买入锚）"
    )


def _fmt_yi(v) -> str:
    return f"{v / 1e8:+.2f}亿" if isinstance(v, (int, float)) else "缺"


_PARAMETERS = {spec["function"]["name"]:spec["function"]["parameters"] for spec in TOOL_SPECS}
MAX_TOOL_CALLS = 6


def _valid_args(name, args):
    spec = _PARAMETERS.get(name)
    if not spec or not isinstance(args, dict) or not set(spec.get("required", [])) <= args.keys():
        return False
    for key, value in args.items():
        prop = spec["properties"].get(key)
        if not prop or ("enum" in prop and value not in prop["enum"]):
            return False
        if prop["type"] == "integer" and (type(value) is not int or value < 1):
            return False
        if prop["type"] == "string" and (not isinstance(value, str) or len(value)>40):
            return False
    return True


def _usable(result):
    return bool(result) and not any(word in result for word in (
        "执行失败","获取失败","查询超时","未知工具","越界","未找到","缺失","无数据","无交易日历",
        "无股东户数","无财务摘要","无业绩预告","不可算","不可得","数据异常","不在行业资金流","无有效",
    ))


def run_tool_loop(snapshot: dict, post_fn, messages: list, max_rounds: int = 3, *, research_only=False):
    """全轮共享六次查询和九秒数据等待预算。逐条回复协议 ID，记录模型真正看到的文本。"""
    from concurrent.futures import ThreadPoolExecutor, wait
    from .analysis_worker import stage
    from . import ai_diagnostics, ai_facts, decision, research_evidence

    trace, memo, seconds = [], {}, 9.0
    for number in range(1, min(3, max_rounds) + 1):
        stage(f"AI 研判 · 第 {number} 轮")
        msg = post_fn(messages, TOOL_SPECS)
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or "", trace
        messages.append(msg)
        stage("并行核实资料")
        started = time.monotonic()
        pool = ThreadPoolExecutor(max_workers=4)
        pending, requests = {}, []
        for tc in calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, ValueError):
                args = None
            key = (name, json.dumps(args, sort_keys=True))
            error = None
            if not _valid_args(name, args):
                error = "未知工具或参数越界，未查询"
            elif key not in memo and key not in pending:
                if len(memo) + len(pending) >= MAX_TOOL_CALLS:
                    error = "查询预算已用尽，资料缺失"
                else:
                    pending[key] = pool.submit(execute_tool, name, args, snapshot)
            requests.append((tc, key, args, error))
        ready, _ = wait(pending.values(), timeout=max(0, seconds))
        pool.shutdown(wait=False, cancel_futures=True)
        seconds -= time.monotonic() - started
        for key, future in pending.items():
            try:
                result = future.result() if future in ready else "查询超时，资料缺失，请勿推断"
                memo[key] = (result or "资料缺失")[:RESULT_LIMIT]
            except Exception:
                memo[key] = "工具执行失败，资料缺失"
        for tc, key, args, error in requests:
            result = error or memo[key]
            trace.append(dict(name=key[0], args=args or {}, result=result, ok=not error and _usable(result)))
            messages.append({"role":"tool", "tool_call_id":tc["id"], "content":result})
        ai_diagnostics.tool_stats(trace)
        if not research_only and snapshot.get("stock") and requests:
            verified=ai_facts.with_tools(snapshot,trace)
            refs={key:value for key,value in verified["flow_sources"].items()
                  if key.startswith(("operating_","lhb_")) and value!=(snapshot["stock"].get("flow_sources") or {}).get(key)}
            if refs:
                # 原始工具结果仍留在 trace。仅给同一轮后续模型响应附上已核实的可选 ID。
                messages[-1]["content"] += "\n" + research_evidence.prompt(dict(
                    research_evidence.flow_claim(key, row) for key, row in refs.items()))
        if not pending or len(memo)>=MAX_TOOL_CALLS or seconds<=0:
            break
    if research_only:
        # 已达资料预算。由调用方冻结证据目录并独立提交一次。
        return "", trace
    messages.append({"role":"user", "content":"查询已结束。缺失与失败的资料均不得推断，请仅据可核实信息输出最终 JSON。" + decision.FINAL_CHECK})
    stage("AI 汇总结论")
    msg = post_fn(messages, None)
    return msg.get("content") or "", trace


class ToolsUnsupportedError(Exception):
    """服务商不支持 tools 参数（400），调用方应降级为单轮模式。"""
