"""数据源可用性探测脚本：确认每个接口在本网络的真实返回结构。

用法: uv run python scripts/probe_sources.py
"""
import json

import httpx

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
KLINE_FIELDS = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"


def probe(name: str, url: str, keys: list[str] | None = None):
    try:
        r = httpx.get(url, headers={"User-Agent": UA}, timeout=10)
        ok = r.status_code == 200
        head = r.text[:120].replace("\n", " ")
        extra = ""
        if ok and keys:
            data = r.json()
            for k in keys:
                extra += f" | {k}={json.dumps(data.get(k), ensure_ascii=False)[:100]}"
        print(f"[{r.status_code}] {name}: {head}{extra}")
        return r
    except Exception as e:
        print(f"[ERR] {name}: {type(e).__name__}: {e}")
        return None


def main():
    em = "https://push2delay.eastmoney.com"
    # 1) A股日K（茅台）
    probe("A股日K", f"{em}/api/qt/stock/kline/get?secid=1.600519&fields1=f1,f2,f3&fields2={KLINE_FIELDS}&klt=101&fqt=1&lmt=5&end=20500101", ["data"])
    # 2) 沪深300 指数日K
    probe("沪深300日K", f"{em}/api/qt/stock/kline/get?secid=1.000300&fields1=f1,f2,f3&fields2={KLINE_FIELDS}&klt=101&fqt=0&lmt=3&end=20500101", ["data"])
    # 3) 美股/港股指数日K
    for secid, label in [("100.DJIA", "道琼斯"), ("100.NDX", "纳斯达克100"), ("100.SPX", "标普500"), ("100.HSI", "恒生指数")]:
        probe(f"{label}日K", f"{em}/api/qt/stock/kline/get?secid={secid}&fields1=f1,f2,f3&fields2={KLINE_FIELDS}&klt=101&fqt=0&lmt=3&end=20500101", ["data"])
    # 4) A股实时快照（延时行情）
    probe("A股快照", f"{em}/api/qt/stock/get?secid=1.600519&fields=f43,f44,f45,f46,f47,f48,f57,f58,f60,f107,f162,f168,f169,f170,f171", ["data"])
    # 5) 指数实时快照（大盘概览条用）
    probe("指数快照", f"{em}/api/qt/ulist.np/get?secids=1.000001,0.399001,0.399006,1.000300&fields=f2,f3,f4,f12,f14", ["data"])
    # 6) 港股/美股指数快照
    probe("海外指数快照", f"{em}/api/qt/ulist.np/get?secids=100.HSI,100.DJIA,100.NDX,100.SPX&fields=f2,f3,f4,f12,f14", ["data"])
    # 7) 个股资金流（push2ex / datacenter-web）
    probe("资金流push2ex", "https://push2ex.eastmoney.com/getStockFenShi?pagesize=1", [])
    probe(
        "资金流datacenter",
        "https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_DAILYBILLBOARD_DETAILS&columns=ALL&pageSize=1",
        ["result"],
    )
    probe(
        "个股资金流hist",
        "https://push2delay.eastmoney.com/api/qt/stock/fflow/kline/get?secid=1.600519&fields1=f1,f2,f3,f7&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65&klt=101&lmt=3&end=20500101",
        ["data"],
    )
    # 8) 个股新闻搜索
    probe(
        "个股新闻",
        "https://search-api-web.eastmoney.com/search/jsonp?param=%7B%22uid%22%3A%22%22%2C%22keyword%22%3A%22600519%22%2C%22type%22%3A%5B%22cmsArticleWebOld%22%5D%2C%22client%22%3A%22web%22%2C%22clientType%22%3A%22web%22%2C%22clientVersion%22%3A%22curr%22%2C%22param%22%3A%7B%22cmsArticleWebOld%22%3A%7B%22searchScope%22%3A%22default%22%2C%22sort%22%3A%22default%22%2C%22pageIndex%22%3A1%2C%22pageSize%22%3A3%2C%22preTag%22%3A%22%22%2C%22postTag%22%3A%22%22%7D%7D%7D&_=1",
        [],
    )
    # 9) 汇率 USDCNH
    probe("USDCNH日K", f"{em}/api/qt/stock/kline/get?secid=133.USDCNH&fields1=f1,f2,f3&fields2={KLINE_FIELDS}&klt=101&fqt=0&lmt=3&end=20500101", ["data"])
    # 10) 行业板块（push2delay 板块列表）
    probe(
        "行业板块列表",
        f"{em}/api/qt/clist/get?pn=1&pz=5&po=1&np=1&fltt=2&invt=2&fid=f3&fs=m:90+t:2&fields=f3,f12,f14,f104,f105,f128,f140,f141,f207",
        ["data"],
    )
    # 11) 个股所属板块
    probe(
        "个股所属板块",
        f"{em}/api/qt/stock/get?secid=1.600519&fields=f57,f58,f127,f128,f129,f130,f133,f169,f170",
        ["data"],
    )
    # 12) 行业板块资金流排名（证据供给升级，与扫描同网关）
    probe(
        "行业板块资金流",
        f"{em}/api/qt/clist/get?pn=1&pz=5&po=1&np=1&fltt=2&invt=2&fid=f62&fs=m:90+t:2&fields=f12,f14,f3,f62,f184,f204",
        ["data"],
    )
    # 13) 板块成分股（LLM 工具 get_peer_comparison 用）
    probe(
        "板块成分股",
        f"{em}/api/qt/clist/get?pn=1&pz=5&po=1&np=1&fltt=2&invt=2&fid=f3&fs=b:BK0477&fields=f2,f3,f12,f14,f62",
        ["data"],
    )


def probe_akshare():
    """akshare 封装的数据源（2026-09-10 实测结论见 docs/phase0-确认清单.html）。"""
    import akshare as ak

    try:
        df = ak.stock_info_global_em()
        print(f"[OK] 全球财经快讯(市场要闻): {len(df)} 条, 列={list(df.columns)}")
    except Exception as e:
        print(f"[ERR] 全球财经快讯: {e}")
    try:
        df = ak.stock_news_em(symbol="600519")
        has_content = "新闻内容" in df.columns
        print(f"[OK] 个股新闻: {len(df)} 条, 含正文列={has_content}")
    except Exception as e:
        print(f"[ERR] 个股新闻: {e}")
    try:
        df = ak.stock_hsgt_fund_flow_summary_em()
        nb = df[df["资金方向"] == "北向"]["成交净买额"].sum()
        sb = df[df["资金方向"] == "南向"]["成交净买额"].sum()
        print(f"[OK] 南向资金: 净买入 {sb:.2f} 亿（北向净买入={nb}，2024-08 起已停止披露，弃用）")
    except Exception as e:
        print(f"[ERR] 南向资金: {e}")
    try:
        df = ak.stock_margin_account_info()
        print(f"[OK] 两融余额: 最新 {df.iloc[-1]['日期']} 融资余额 {df.iloc[-1]['融资余额']:.0f} 亿")
    except Exception as e:
        print(f"[ERR] 两融余额: {e}")
    try:
        from datetime import datetime
        d = datetime.now().strftime("%Y%m%d")
        zt = ak.stock_zt_pool_em(date=d)
        print(f"[OK] 涨停股池: {len(zt)} 家, 最高连板 {zt['连板数'].max()}")
    except Exception as e:
        print(f"[ERR] 涨停股池: {e}")


if __name__ == "__main__":
    main()
    probe_akshare()
