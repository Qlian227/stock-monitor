"""同一行情快照上的研究视角。只分配研究任务，不生成或替换买卖判断。"""
import math
from typing import NamedTuple


class Style(NamedTuple):
    title: str
    focus: str
    windows: tuple[int, ...]
    primary: int


STYLES = {
    "auto": Style("自动匹配", "逐股识别行情，选主策略并从其他角度核对反证", (), 0),
    "momentum": Style("短线动量", "放量走强后，题材、板块和资金能否支撑延续", (1, 3, 5), 5),
    "reversal": Style("超跌反弹", "急跌后是否出现承接，防范短暂反抽后再跌", (1, 3, 5), 3),
    "bottom": Style("抄底观察", "持续深跌的原因、止跌迹象和修复期间的回撤", (10, 20, 60), 20),
    "trend": Style("中线趋势", "均线和中期涨势是否有基本面支撑，警惕趋势衰竭", (20, 60), 20),
    "v1": Style("综合研判", "震荡或信号分歧时，综合量价、行业、市场与风险", (1, 5, 20), 5),
}
HORIZONS = tuple(sorted({n for spec in STYLES.values() for n in spec.windows}))
REVISION = "regime-1"
GUIDANCE = """各策略共用一份快照。按主策略研究，主动用其他视角查找反证，区分短线和中期。
形态只决定研究重点，不代表已入选任何候选池，不推定资金、财务或催化存在。未匹配时检验前提能否成立。
考虑最强的不同解释，核实后选入风险和反证。只能引用证据目录，不能用匹配结果代替证据，不添加字段。
观察周期用于复盘，60日仅作延伸观察，不改变计划期限或既定的方向预测字段。"""


def spec(version):
    if not isinstance(version, str):
        return STYLES["v1"]._replace(title="未知策略")
    if version in STYLES:
        return STYLES[version]
    title = "测试样本" if version == "mock" else (
        f"综合研判·第{version[1:]}版" if version.startswith("v") and version[1:].isdigit() else "其他策略"
    )
    return STYLES["v1"]._replace(title=title)


def label(version):
    return spec(version).title


def period(version, holding=None):
    style = spec(version)
    if style.windows == (1, 5, 20) and holding == "mid":
        return 20
    return style.primary


def window_text(version):
    return " / ".join(f"T+{n}" for n in spec(version).windows)


# 入口幂等按请求模式，历史归因和上次同策略比较按实际模板。旧记录保留原版本。
REQUEST_SQL = """COALESCE(CASE WHEN json_valid(snapshot) THEN
    json_extract(snapshot,'$.strategy_context.requested') END, strategy_version)"""


def entry_sql(version):
    # 已完成的旧版综合分析仍显示并阻止当天重复扣费，不能冒充新自动样本。
    if version != "auto":
        return "strategy_version"
    return """CASE WHEN json_valid(snapshot) THEN COALESCE(
        json_extract(snapshot,'$.strategy_context.requested'),
        CASE WHEN strategy_version='v1' THEN 'auto' ELSE strategy_version END
        ) ELSE strategy_version END"""


def _read(row, key):
    value = row.get(key)
    return value if type(value) in (int, float) and math.isfinite(value) else None


def classify(stock, requested, day):
    """只读已验证的报价和指标。盘中不把前日量比当成本日放量。"""
    ind, spot = stock.get("indicators") or {}, stock.get("spot") or {}
    closed = ind.get("date")
    intraday = bool(closed and day and closed < day)
    d1, d5, d20, ups, ma5, ma20, ma60, vol, close = (
        _read(ind, key) for key in (
            "pct_change_1d", "pct_change_5d", "pct_change_20d", "up_days_10",
            "ma5", "ma20", "ma60", "volume_ratio", "price",
        )
    )
    price = _read(spot, "price") if intraday else close
    if intraday:
        d1, vol = _read(spot, "pct_change"), None
        prev = _read(spot, "prev_close")
        if not prev or not close or abs(prev - close) > 0.005:
            price = None  # 除权或前收存疑，不跨口径比较均线
    checks = {}

    def add(key, ready, matches, pressure, detail, question):
        status = ("缺数据" if not ready else "符合" if matches else "有压力" if pressure else "未确认")
        checks[key] = {"version": key, "status": status, "detail": detail, "question": question}

    def fmt(value, suffix=""):
        return "缺" if value is None else f"{value:g}{suffix}"

    valid = bool(closed and day and closed <= day and price and price > 0)
    falling = valid and d1 is not None and d1 < 0
    short = valid and d1 is not None and d5 is not None
    # 分时只用已核验的即时涨跌与前一日结构，收盘后再要求完整量能。
    rebound = short and d5 <= -8 and d1 > 0 and (intraday or vol is not None and vol >= 1.2)
    bottom = valid and d20 is not None and ups is not None and d20 <= -15 and ups <= 4
    volume_ok = vol is not None and (vol >= 1.2 or d1 is not None and d1 >= 5 and vol >= 1)
    surge = short and d1 >= 3 and d5 > 0 and (intraday or volume_ok)
    structure = valid and all(x and x > 0 for x in (ma5, ma20, ma60)) and d20 is not None
    trend = structure and price >= ma20 > ma60 and ma5 >= ma20 and d20 >= 3
    daily = f"报价涨跌 {fmt(d1, '%')}" if intraday else f"当日 {fmt(d1, '%')}"
    volume = "当日量能待收盘确认" if intraday else f"量比 {fmt(vol)}"
    add("momentum", short and (intraday or vol is not None), surge, falling or short and d5 < 0,
        f"{daily}，近5日 {fmt(d5, '%')}，{volume}", "量价配合能否延续，板块是否跟上")
    add("reversal", short and (intraday or vol is not None), rebound, short and d5 <= -8 and falling,
        f"近5日 {fmt(d5, '%')}，{daily}，{volume}", "回升是否有承接，还是下跌中继")
    add("bottom", valid and d20 is not None and ups is not None, bottom, falling and d20 is not None and d20 < 0,
        f"近20日 {fmt(d20, '%')}，近10日上涨 {fmt(ups)} 天", "深跌是否源自基本面，是否仍在探底")
    add("trend", structure, trend, structure and (price < ma20 or ma20 < ma60),
        f"现价 {fmt(price)}，5 / 20 / 60 日均价 {fmt(ma5)} / {fmt(ma20)} / {fmt(ma60)}，近20日 {fmt(d20, '%')}",
        "短线强弱与中期结构是否一致，财务能否支持")
    if rebound:
        chosen, state = "reversal", "急跌后回升"
    elif bottom:
        chosen, state = "bottom", "持续深跌" if falling else "深跌后观察修复"
    elif short and d5 <= -8:
        chosen, state = "reversal", "急跌后尚待确认反弹"
    elif surge:
        chosen, state = "momentum", "盘中走强" if intraday else ("放量走强" if vol >= 1.2 else "强势拉升，量能待核")
    elif trend:
        chosen, state = "trend", "中期上行"
    elif not short or d20 is None or not ma20:
        chosen, state = "v1", "行情结构资料不足"
    elif price < ma20 and d20 < 0:
        chosen, state = "v1", "弱势下行，先核对下跌风险"
    else:
        chosen, state = "v1", "震荡或多空分歧"
    effective = chosen if requested == "auto" else requested
    aligned = spec(effective).windows == (1, 5, 20) or checks[effective]["status"] == "符合"
    return {
        "revision": REVISION, "requested": requested, "selected": effective, "matched": chosen,
        "state": state, "aligned": aligned, "day": day, "closed": closed, "intraday": intraday,
        "checks": list(checks.values()),
    }


def prompt(ctx):
    v = ctx["selected"]
    rows = [GUIDANCE, f"主策略为{label(v)}。{spec(v).focus}。{window_text(v)}。",
            f"行情状态为{ctx['state']}，优先研究{label(ctx['matched'])}。"
            f"报价日 {ctx['day']}，近多日指标仅截至 {ctx['closed'] or '缺失'}。"]
    if not ctx["aligned"]:
        rows.append("指定策略的量价条件尚未匹配，不能假设已成立。")
    for check in ctx["checks"]:
        rows.append(f"{label(check['version'])} · {check['status']} · {check['detail']}。{check['question']}？")
    return "\n".join(rows)
