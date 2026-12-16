"""按可见时间采集财务与产业证据。源缺列或部分不可用时独立降级。"""

import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import httpx

from .datasource.local import CN

REPORTS = {
    "业绩": (
        "RPT_LICO_FN_CPD",
        "REPORTDATE",
        "TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,XSMLL,YSTZ,PUBLISHNAME,NOTICE_DATE",
        8,
    ),
    "现金流": ("RPT_DMSK_FN_CASHFLOW", "REPORT_DATE", "NETCASH_OPERATE,NOTICE_DATE", 3),
    "资产": (
        "RPT_DMSK_FN_BALANCE",
        "REPORT_DATE",
        "ACCOUNTS_RECE,INVENTORY,ACCOUNTS_RECE_RATIO,INVENTORY_RATIO,DEBT_ASSET_RATIO,NOTICE_DATE",
        3,
    ),
    "估值": ("RPT_VALUEANALYSIS_DET", "TRADE_DATE", "PE_TTM,PB_MRQ,FREE_SHARES_A", 250),
    "融资": ("RPTA_WEB_RZRQ_GGMX", "DATE", "RZYE,RZJME5D,RZYEZB", 2),
    "龙虎榜": ("RPT_DAILYBILLBOARD_DETAILSNEW", "TRADE_DATE", "BILLBOARD_NET_AMT,EXPLAIN", 3),
    "股东": ("RPT_HOLDERNUM_DET", "END_DATE", "HOLDER_NUM,HOLDER_NUM_RATIO,HOLD_NOTICE_DATE", 2),
}


def _rows(symbol, key, today):
    report, order, columns, limit = REPORTS[key]
    code = "SCODE" if key == "融资" else "SECURITY_CODE"
    r = httpx.get(
        "https://datacenter-web.eastmoney.com/api/data/v1/get",
        params={
            "reportName": report,
            "source": "WEB",
            "client": "WEB",
            "columns": f"{code},{order},{columns}",
            "filter": f'({code}="{symbol}")',
            "sortColumns": order,
            "sortTypes": "-1",
            "pageSize": limit,
            "pageNumber": 1,
        },
        timeout=6,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("code") == 9201 and key == "龙虎榜":
        return []
    result = []
    for row in data["result"]["data"]:
        day = datetime.fromisoformat(row[order]).date().isoformat()
        if row[code] != symbol or day > today:
            continue
        disclosure = "HOLD_NOTICE_DATE" if key == "股东" else "NOTICE_DATE"
        if disclosure in columns and (not row.get(disclosure) or row[disclosure][:10] > today):
            continue
        result.append(dict(row, day=day))
    return result


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def _format(v, unit="亿"):
    if not number(v):
        return "缺"
    if unit == "亿":
        return f"{v / 1e8:.3f}亿"
    return f"{v:.2f}{unit}"


def summarize(tables, today):
    facts, warnings = [], []
    reports = tables.get("业绩") or []
    industry, annual, free = "", None, None
    if reports:
        r = reports[0]
        day = r["day"]
        industry = r.get("PUBLISHNAME") or ""
        annual = next((x for x in reports if x["day"].endswith("12-31")), None)
        profit = r.get("PARENT_NETPROFIT")
        facts.append(
            f"{day} 累计营收 {_format(r.get('TOTAL_OPERATE_INCOME'))}，同比 {_format(r.get('YSTZ'), '%')}，"
            f"归母净利 {_format(profit)}，毛利率 {_format(r.get('XSMLL'), '%')}（{r['NOTICE_DATE'][:10]} 披露）"
        )
        if number(profit) and profit < 0:
            warnings.append("累计归母净利润为负，不能用负市盈率推断便宜")
        for key in ("现金流", "资产"):
            row = next((x for x in tables.get(key, []) if x["day"] == day), None)
            if not row:
                warnings.append(f"缺 {day} 同期{key}，不跨期比较")
            elif key == "现金流":
                net = row.get("NETCASH_OPERATE")
                facts.append(f"{day} 累计经营现金净额 {_format(net)}")
                if number(net) and number(profit) and profit > 0 > net:
                    warnings.append("归母盈利但经营现金净流出，核查回款与季节性")
            else:
                facts.append(
                    f"{day} 应收账款 {_format(row.get('ACCOUNTS_RECE'))}，存货 {_format(row.get('INVENTORY'))}，"
                    f"资产负债率 {_format(row.get('DEBT_ASSET_RATIO'), '%')}"
                )
                for label, field in (("应收账款", "ACCOUNTS_RECE_RATIO"), ("存货", "INVENTORY_RATIO")):
                    if number(row.get(field)) and number(r.get("YSTZ")) and row[field] > r["YSTZ"] + 10:
                        warnings.append(f"{label}同比 {row[field]:.1f}%，高于营收增速逾 10 个百分点，核查周转")
    if vals := tables.get("估值"):
        v = vals[0]
        free = v.get("FREE_SHARES_A")
        pe = v.get("PE_TTM")
        text = f"{v['day']} 滚动市盈率 {_format(pe, '倍')}，市净率 {_format(v.get('PB_MRQ'), '倍')}"
        series = [x["PE_TTM"] for x in vals if number(x.get("PE_TTM")) and x["PE_TTM"] > 0]
        if len(series) >= 60 and number(pe) and pe > 0:
            pct = sum(x <= pe for x in series) / len(series) * 100
            text += f"，近 {len(vals)} 条中 {len(series)} 个正值的 {pct:.1f}% 分位"
            if pct >= 90:
                warnings.append("市盈率处于近期正值样本高位，核查盈利兑现")
        facts.append(text)
    if margin := tables.get("融资"):
        m = margin[0]
        facts.append(f"{m['day']} 融资余额 {_format(m.get('RZYE'))}，近 5 日融资净买 {_format(m.get('RZJME5D'))}")
    if holders := tables.get("股东"):
        h = holders[0]
        facts.append(
            f"{h['day']} 股东 {h.get('HOLDER_NUM') or '缺'} 户，较上次 {_format(h.get('HOLDER_NUM_RATIO'), '%')}"
        )
    if board := tables.get("龙虎榜"):
        b = board[0]
        facts.append(f"{b['day']} 最近一条龙虎榜净买 {_format(b.get('BILLBOARD_NET_AMT'))}，同日多榜不相加")
    return dict(
        lines=facts,
        warnings=warnings,
        industry=industry,
        day=today,
        missing=[k for k in REPORTS if not tables.get(k)],
        annual=annual and annual.get("TOTAL_OPERATE_INCOME"),
        annual_day=annual and annual["day"],
        free=free,
        free_day=vals and vals[0]["day"],
    )


CHAINS = [
    ("电网|电气|电缆", "铜", "上游铜价影响线缆成本，核对锁价条款", "下游电网招标、中标金额和交付回款"),
    ("铜|有色|金属矿", "铜", "矿企看产量与实现售价，冶炼看加工费", "电网和汽车订单、库存消化"),
    ("黄金|贵金属", "黄金", "矿山看品位与单位成本", "珠宝销售量和套保损益"),
    ("铝", "铝", "电力和氧化铝成本", "下游型材订单与加工费"),
    ("养殖|饲料", "豆粕", "豆粕涨价可能抬高成本", "出栏价、销量和生物资产减值"),
    ("油气|石油|油服", "原油", "上游看产量与实现油价", "下游炼化看加工价差和库存"),
    ("航空|化纤|塑料|化学", "原油", "油价影响燃料或原料支出", "产品提价、运价和终端需求"),
    ("零售|餐饮|旅游|酒店", "", "租金、采购及促销成本", "客流、同店收入和毛利率"),
    ("半导体|电子|芯片", "", "设备交期、晶圆成本和产能利用率", "终端出货、库存周转与订单"),
    ("汽车|电池|光伏", "铜", "金属成本和采购锁价", "装机或销量、售价与库存周转"),
    ("银行|证券|保险", "", "资金成本和利率变化", "信贷需求、资产质量与交易活跃度"),
]


def chain(industry):
    for pattern, commodity, up, down in CHAINS:
        if re.search(pattern, industry):
            return dict(up=up, down=down, commodity=commodity)
    return dict(up="核对主要投入成本、供应商交付", down="核对在手订单、销售回款与存货", commodity="")


def fetch(symbol, industry=""):
    if not re.fullmatch("(?:00|30|60|68)[0-9]{4}", symbol):
        raise ValueError("证券代码无效")
    today = datetime.now(CN).date().isoformat()
    tables = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {key: pool.submit(_rows, symbol, key, today) for key in REPORTS}
        for key, future in tasks.items():
            try:
                tables[key] = future.result()
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                continue
    value = summarize(tables, today)
    value["industry"] = value["industry"] or industry
    try:
        lines, missing = etf(value["industry"])
        value["lines"].extend(lines)
        value["missing"].extend(missing)
    except Exception:
        value["missing"].append("行业 ETF")
    if commodity := chain(value["industry"])["commodity"]:
        from .llmtools import _commodity_trend

        try:
            observation = _commodity_trend(commodity)
            if observation.startswith("【"):
                value["lines"].append(observation)
            else:
                value["missing"].append(commodity + "期货")
        except Exception:
            value["missing"].append(commodity + "期货")
    return value


def relative(row, facts):
    result = []
    for field, base, day, label in (
        ("amount", "annual", "annual_day", "年营收"),
        ("shares", "free", "free_day", "流通 A 股"),
    ):
        value = row.get("details", {}).get(field)
        if number(value) and number(facts.get(base)) and facts[base] > 0:
            result.append(
                f"摘录值约占 {facts[day]} {label}的 {value / facts[base] * 100:.2f}%（仅规模比较，核对原文范围）"
            )
    return result


# 代表产品仅用于横向观察，不能假定单股一定在其持仓中。
ETF = [
    ("半导体|电子元件", "512480", "半导体"),
    ("证券", "512880", "证券"),
    ("银行", "512800", "银行"),
    ("军工|航空装备", "512660", "军工"),
    ("光伏", "515790", "光伏"),
    ("汽车|电池", "515030", "新能源车"),
    ("白酒|酿酒", "512690", "酒"),
    ("有色|金属|铜|铝", "512400", "有色"),
    ("煤炭", "515220", "煤炭"),
    ("医疗", "512170", "医疗"),
    ("医药|制药", "512010", "医药"),
    ("钢铁", "515210", "钢铁"),
    ("传媒", "512980", "传媒"),
    ("房地产", "512200", "房地产"),
    ("零售|食品|餐饮|消费", "510150", "消费"),
]


def _scale(day):
    from . import cache

    def fetch_table():
        response = httpx.get(
            "https://query.sse.com.cn/commonQuery.do",
            params={
                "isPagination": "true",
                "pageHelp.pageSize": 10000,
                "pageHelp.pageNo": 1,
                "pageHelp.beginPage": 1,
                "pageHelp.cacheSize": 1,
                "pageHelp.endPage": 1,
                "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
                "STAT_DATE": day,
            },
            headers={"Referer": "https://www.sse.com.cn/", "User-Agent": "Mozilla/5.0"},
            timeout=4,
        )
        response.raise_for_status()
        return {
            r["SEC_CODE"]: float(r["TOT_VOL"])
            for r in response.json()["result"]
            if r.get("STAT_DATE") == day and r.get("TOT_VOL")
        }

    return cache.cached("sse:scale:" + day, 3600, fetch_table)


def _closes(code, cutoff):
    from . import cache
    from .datasource.kline import fetch_kline

    bars = cache.cached(f"intel:etf:{code}:{cutoff}", 1800, lambda: fetch_kline("sh" + code, bars=15, fq=""))
    return {str(r.date): float(r.close) for r in bars.itertuples() if str(r.date) <= cutoff and float(r.close) > 0}


def etf(industry):
    target = next(((code, label) for pattern, code, label in ETF if re.search(pattern, industry)), None)
    if not target:
        return [], ["行业 ETF 映射"]
    code, label = target
    now = datetime.now(CN)
    cutoff = (now.date() - timedelta(days=int(now.hour < 16))).isoformat()
    prices, base = _closes(code, cutoff), _closes("510300", cutoff)
    dates = sorted(base)[-6:]
    if len(dates) != 6 or not set(dates) <= prices.keys() or max(prices) != dates[-1]:
        return [], ["ETF 同期价格"]
    start, end = dates[0], dates[-1]
    ret = (prices[end] / prices[start] - 1) * 100
    gap = ret - (base[end] / base[start] - 1) * 100
    lines = [
        f"{start} 至 {end} · {label}参考 ETF {code} 近 5 日未复权涨跌 {ret:+.2f}%，较 510300 {gap:+.2f} 个百分点"
    ]
    try:
        prev, current = _scale(start)[code], _scale(end)[code]
        if prev > 0 and current > 0 and number(prev) and number(current):
            lines.append(f"上交所 {code} 同期份额变化 {(current / prev - 1) * 100:+.2f}%，不能直接解释为个股流入")
            return lines, []
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        pass
    return lines, ["ETF 份额"]
