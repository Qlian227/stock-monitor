"""LLM 决策模块：快照 → 策略模板 prompt → OpenAI 兼容接口 → 结构化决策。

策略模板版本化存放在 strategy/ 目录（目录名即版本号），决策记录带版本号，
供复盘阶段做新旧版本胜率对比，支撑策略迭代。
"""
import json
import logging
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, ValidationError

from .config import get_settings
from .datasource.market import full_snapshot
from .db import dumps, get_db, loads, now, today

log = logging.getLogger(__name__)

STRATEGY_DIR = Path(__file__).parent / "strategy"

# 默认策略版本的 settings 键（DECISION-17）：仅设置页人工切换入口写入，
# 系统任何路径不得自动切换（任务书 B.7 安全红线）；切换动作显式记日志（可审计）。
DEFAULT_VERSION_KEY = "default_strategy_version"


def default_version() -> str:
    """当前默认策略版本：读 settings 键，未设置/模板文件已不存在时回退 'v1'。

    读取方：analyzer.analyze（默认版本分析）、scheduler 行级幂等口径、看板门槛行
    （L2B-4：不再硬编码 v1）。唯一写入方：settings 页切换接口（set_default_version）。
    """
    from .db import get_setting

    v = get_setting(DEFAULT_VERSION_KEY)
    if v and (STRATEGY_DIR / f"{v}.md").exists():
        return v
    return "v1"


def set_default_version(version: str) -> None:
    """人工切换默认策略版本（唯一写入路径，settings 页调用）。显式记录日志供红队审计：
    全仓 grep 本键写入点应只有此处——无任何定时/迭代/分析路径会调用它。"""
    from .db import set_setting

    set_setting(DEFAULT_VERSION_KEY, version)
    log.info("默认策略版本已人工切换 → %s（设置页人工操作；系统不会自动切换默认版本）", version)


class LLMError(Exception):
    pass


class Decision(BaseModel):
    decision: str = Field(pattern="^(buy|hold|avoid)$")
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = []
    risks: list[str] = []
    summary: str = ""
    # 决策扩展字段（决策框架升级）：旧模板/旧记录不填走默认，向后兼容
    suggested_position: float = Field(default=1.0, ge=0, le=1)  # 建议仓位系数（相对基准单笔仓位）
    holding_period: str = Field(default="mid", pattern="^(short|mid)$")  # short≤5日 / mid≤20日
    invalidation: str = ""  # 判断失效条件（如跌破某支撑/板块资金转向）
    holder_action: str = Field(default="", pattern="^(|exit|reduce|hold)$")  # 有持仓时的应对动作
    entry_trigger: str = ""  # 买入触发条件与价位（仅 buy 需要）


def list_strategies() -> list[str]:
    return sorted(p.stem for p in STRATEGY_DIR.glob("*.md"))


def load_strategy(version: str) -> str:
    path = STRATEGY_DIR / f"{version}.md"
    if not path.exists():
        raise LLMError(f"策略模板不存在: {version}")
    return path.read_text(encoding="utf-8")


def format_context(snapshot: dict) -> str:
    """把快照 dict 格式化为 LLM 可读的紧凑中文文本。缺失项标注缺失。"""
    s, m = snapshot["stock"], snapshot["market"]
    lines: list[str] = []

    spot = s.get("spot")
    if spot:
        halted_mark = "（今日停牌，行情为停牌前快照）" if s.get("halted") else ""
        lines.append(
            f"【个股】{spot['name']}（{spot['code']}）现价 {spot['price']}，"
            f"今日 {spot['pct_change']:+.2f}%（开 {spot['open']} 高 {spot['high']} 低 {spot['low']}，昨收 {spot['prev_close']}）"
            + halted_mark
        )
    else:
        lines.append(f"【个股】{s['symbol']}（实时行情缺失）")

    ind = s.get("indicators")
    if ind:
        cross_cn = {"golden": "刚发生MACD金叉", "dead": "刚发生MACD死叉", None: "无新交叉"}.get(ind["macd_cross"], "无新交叉")
        lines.append(
            f"【技术指标】（{ind['date']}）MA5 {ind['ma5']} / MA10 {ind['ma10']} / MA20 {ind['ma20']} / MA60 {ind['ma60']}，"
            f"均线多头排列={'是' if ind['ma_bullish'] else '否'}；MACD DIF {ind['macd_dif']} DEA {ind['macd_dea']} 柱 {ind['macd_hist']}（{cross_cn}）；"
            f"RSI14 {ind['rsi14']}；量比 {ind['volume_ratio']}；20日区间 {ind['low_20d']}~{ind['high_20d']}；近1日 {ind['pct_change_1d']:+.2f}%，近5日 {ind['pct_change_5d']:+.2f}%"
        )
        # 统计增强（提示词 E）：波动率锚 / 筹码结构 / 量能历史参照，逐项降级
        extra = []
        if ind.get("atr14") is not None:
            act = f"（波动率 {ind['atr_pct']:.1f}%）" if ind.get("atr_pct") is not None else ""
            extra.append(f"ATR14 {ind['atr14']}{act}")
        if ind.get("chip_dev") is not None:
            seg = f"现价较120日平均成本 {ind['chip_dev']:+.1f}%"
            if ind.get("overhead_pct") is not None:
                seg += f"（上方套牢量 {ind['overhead_pct']:.0f}%）"
            extra.append(seg)
        if ind.get("vol_percentile") is not None:
            extra.append(f"量能处近一年 {ind['vol_percentile']:.0f} 分位")
        if extra:
            lines[-1] += "；" + "、".join(extra)
    else:
        lines.append("【技术指标】缺失")

    if s.get("board_today"):
        b = s["board_today"]
        lines.append(
            f"【板块】所属 {s.get('industry')}，板块「{b['name']}」今日 {b['pct_change']:+.2f}%（{b['up_count']}涨/{b['down_count']}跌）"
        )
    elif s.get("industry"):
        lines.append(f"【板块】所属 {s.get('industry')}（板块当日行情缺失）")
    else:
        lines.append("【板块】缺失")

    flow = s.get("fund_flow")
    if flow:
        f = flow[-1]
        lines.append(
            f"【资金】{f['date']} 主力净流入 {f['main_net'] / 1e8:+.2f}亿"
            f"（超大单 {f['huge_net'] / 1e8:+.2f}亿，大单 {f['big_net'] / 1e8:+.2f}亿，中单 {f['mid_net'] / 1e8:+.2f}亿）"
        )
    else:
        lines.append("【资金】缺失")

    # 扫描模块补充的规则证据（如抄底观察池的连跌/跌幅统计）；快照落库后详情页可回放溯源
    ev = s.get("extra_evidence")
    if ev:
        lines.append("【补充证据】（来自规则扫描，供本策略参考）\n" + "\n".join(f"  - {e}" for e in ev))

    # 真实持仓（仅决策输入信息）：持有者与空仓者对同一证据的行动含义不同
    holding = s.get("holding")
    if holding:
        try:
            from .trading_days import trade_days_between

            price = (s.get("spot") or {}).get("price") or (s.get("indicators") or {}).get("price")
            pnl_pct = (price / holding["cost"] - 1) * 100 if price and holding.get("cost") else None
            as_of = (s.get("indicators") or {}).get("date") or today()
            days = trade_days_between(holding["entry_date"], as_of) if holding.get("entry_date") else None
            parts = [f"成本 {holding['cost']:g} 元", f"数量 {holding['qty']:g} 股"]
            if pnl_pct is not None:
                parts.append(f"浮动盈亏 {pnl_pct:+.1f}%（相对现价）")
            if days is not None:
                parts.append(f"已持有 {days} 个交易日（{holding['entry_date']} 至 {as_of}）")
            lines.append(f"【真实持仓】{' / '.join(parts)}（仅供行动建议，禁止影响 decision 与 confidence）")
        except Exception:
            pass  # 计算失败不输出该段，不阻断
    else:
        lines.append("【真实持仓】无")

    cn = [
        f"{i['name']} {i['price']}（{i['pct_change']:+.2f}%，5日 {_fmt_pct(i.get('pct_change_5d'))}）"
        for i in m.get("china", [])
    ]
    lines.append("【大盘】" + "；".join(cn) if cn else "【大盘】缺失")

    ov = [
        f"{i['name']} {i['price']}（{i['pct_change']:+.2f}%，5日 {_fmt_pct(i.get('pct_change_5d'))}）"
        for i in m.get("overseas", [])
    ]
    lines.append("【隔夜海外】" + "；".join(ov) if ov else "【隔夜海外】缺失")

    fx = m.get("usdcny")
    lines.append(f"【汇率】{fx['name']} {fx['price']}（{fx['pct_change']:+.2f}%）" if fx else "【汇率】缺失")

    rt = (snapshot.get("pulse") or {}).get("rates")
    if rt:
        cn = f"中10Y {rt['cn10y']}%" if rt.get("cn10y") is not None else "中10Y 缺"
        cn_bp = f"（日变动 {rt['cn10y_chg_bp']:+.0f} bp）" if rt.get("cn10y_chg_bp") is not None else ""
        us = f"美10Y {rt['us10y']}%" if rt.get("us10y") is not None else "美10Y 缺"
        us_bp = f"（日变动 {rt['us10y_chg_bp']:+.0f} bp）" if rt.get("us10y_chg_bp") is not None else ""
        lines.append(f"【利率】{cn}{cn_bp} / {us}{us_bp}（美债利率急升压制成长股估值）")
    else:
        lines.append("【利率】缺失")

    # 市场脉动证据（证据供给升级）：要闻/南向/两融/情绪/板块资金，逐项降级
    pulse = snapshot.get("pulse") or {}
    if pulse.get("news"):
        items = "\n".join(
            f"  {i + 1}. [{n['time'][5:16]}] {n['title']}——{n['summary'][:60]}"
            for i, n in enumerate(pulse["news"][:15])
        )
        lines.append(f"【市场要闻】（宏观/政策/国际事件，甄别对A股的实际影响）\n{items}")
    else:
        lines.append("【市场要闻】缺失")

    sb = pulse.get("southbound")
    lines.append(
        f"【南向资金】{sb['date']} 港股通净买入 {sb['net_buy']:+.2f}亿（内地资金风险偏好代理；北向净买入已停止披露）"
        if sb else "【南向资金】缺失"
    )

    mg = pulse.get("margin")
    lines.append(
        f"【两融】{mg['date']} 融资余额 {mg['rzye']}亿（5日变动 {mg['rzye_chg_5d']:+.1f}亿）"
        if mg else "【两融】缺失"
    )

    st = pulse.get("sentiment")
    if st and any(v is not None and v != {} for v in st.values()):
        parts = []
        if st.get("limit_up") is not None or st.get("limit_down") is not None:
            parts.append(
                f"{st.get('date', '')} 涨停 {st.get('limit_up', 0)} 家（最高 {st.get('max_lianban', 0)} 连板），"
                f"跌停 {st.get('limit_down', 0)} 家"
            )
        b = st.get("breadth")
        if b:
            act = f"（活跃度 {b['activity']:g}%）" if b.get("activity") is not None else ""
            parts.append(f"全市场 涨{b['up']}家/跌{b['down']}家{act}")
        pz = st.get("prev_zt")
        if pz:
            parts.append(f"昨日涨停今日平均溢价 {pz['premium']:+.1f}%（翻红率 {pz['red_rate']:.0f}%）")
        if st.get("zhaban") is not None:
            parts.append(f"今日炸板 {st['zhaban']} 家")
        lines.append("【涨跌停情绪】" + ("；".join(parts) if parts else "数据未出"))
    else:
        lines.append("【涨跌停情绪】缺失")

    bf = pulse.get("board_flow")
    if bf:
        top = "，".join(f"{b['name']} {b['main_net']:+.2f}亿" for b in bf["top"][:3])
        bot = "，".join(f"{b['name']} {b['main_net']:+.2f}亿" for b in bf["bottom"][:3])
        lines.append(f"【行业板块资金】全行业主力合计 {bf['total']:+.2f}亿；流入前三 {top}；流出前三 {bot}")
    else:
        lines.append("【行业板块资金】缺失")

    news = s.get("news")
    if news:
        items = "\n".join(
            f"  {i + 1}. [{n['time'][:10]}] {n['title']}——{(n.get('content') or '')[:100]}"
            for i, n in enumerate(news)
        )
        lines.append(f"【个股新闻】（需甄别正文实质可用 get_news_detail 工具）\n{items}")
    else:
        lines.append("【个股新闻】缺失")

    bn = s.get("board_news")
    if bn:
        items = "\n".join(
            f"  {i + 1}. [{n['time'][5:16]}] {n['title']}——{(n.get('content') or '')[:60]}"
            for i, n in enumerate(bn)
        )
        lines.append(f"【板块新闻】（所属行业事件：政策/龙头动态对板块的传导）\n{items}")
    else:
        lines.append("【板块新闻】缺失")
    return "\n".join(lines)


def _fmt_pct(v) -> str:
    return f"{v:+.2f}%" if v is not None else "缺"


def parse_decision(text: str) -> Decision:
    """从 LLM 回复中稳健提取 JSON（容忍代码块围栏与前后杂文本）。"""
    text = text.strip()
    if "```" in text:
        for seg in text.split("```"):
            seg = seg.removeprefix("json").strip()
            if seg.startswith("{"):
                text = seg
                break
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise LLMError(f"回复中未找到 JSON: {text[:200]}")
    try:
        return Decision.model_validate_json(text[start : end + 1])
    except ValidationError as e:
        raise LLMError(f"JSON 结构不合规: {e}") from e


def llm_config() -> dict:
    """LLM 有效配置：Web 设置页（settings 表）优先，.env 兜底。"""
    from .db import get_setting

    settings = get_settings()
    timeout_raw = get_setting("llm_timeout") or settings.llm_timeout
    return {
        "base_url": get_setting("llm_base_url") or settings.llm_base_url,
        "api_key": get_setting("llm_api_key") or settings.llm_api_key,
        "model": get_setting("llm_model") or settings.llm_model,
        "timeout": int(timeout_raw),
    }


def normalize_base_url(url: str) -> str:
    """归一化 Base URL：容忍粘贴完整接口地址（自动去掉 /chat/completions 后缀和末尾斜杠）。"""
    url = url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url


def chat_llm(system: str, user: str, cfg: dict | None = None, temperature: float = 0.3) -> str:
    cfg = dict(cfg or llm_config())
    cfg["base_url"] = normalize_base_url(cfg["base_url"])
    if not cfg["api_key"]:
        raise LLMError("未配置 LLM API Key，请到「设置」页填写")
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    return _post_chat(cfg, payload)["choices"][0]["message"]["content"]


def _post_chat(cfg: dict, payload: dict) -> dict:
    """单次 chat/completions 调用：429/5xx 瞬时错误重试 3 次，4xx 透传具体错误。"""
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            r = httpx.post(
                url,
                headers={"Authorization": f"Bearer {cfg['api_key']}"},
                json=payload,
                timeout=cfg["timeout"],
            )
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = LLMError(f"接口返回 {r.status_code}: {r.text[:200]}")
                log.warning("LLM 瞬时错误(%s)，第 %d 次重试", r.status_code, attempt + 1)
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                # 透传服务商的具体错误（模型不存在/欠费/key无效等都在响应体里）
                raise LLMError(f"接口返回 {r.status_code}: {r.text[:300]}")
            return r.json()
        except httpx.HTTPError as e:
            raise LLMError(f"LLM 接口调用失败: {e}") from e
    raise last_err or LLMError("LLM 调用失败")


def chat_llm_agentic(system: str, user: str, snapshot: dict, cfg: dict | None = None) -> tuple[str, list]:
    """带工具循环的 LLM 调用：模型可按需调工具补证据后再下结论。

    返回 (最终文本, 工具调用轨迹)。服务商不支持 tools 参数（400）时降级单轮 chat_llm。
    """
    from . import llmtools

    cfg = dict(cfg or llm_config())
    cfg["base_url"] = normalize_base_url(cfg["base_url"])
    if not cfg["api_key"]:
        raise LLMError("未配置 LLM API Key，请到「设置」页填写")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    def post_fn(msgs, tools):
        payload = {"model": cfg["model"], "messages": msgs, "temperature": 0.3}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            resp = _post_chat(cfg, payload)
        except LLMError as e:
            if tools and "接口返回 400" in str(e):
                raise llmtools.ToolsUnsupportedError(str(e))
            raise
        try:
            return resp["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"响应结构异常: {str(resp)[:200]}") from e

    try:
        return llmtools.run_tool_loop(snapshot, post_fn, messages)
    except llmtools.ToolsUnsupportedError as e:
        log.warning("服务商不支持 tools 参数，降级为单轮调用: %s", e)
        return chat_llm(system, user, cfg), []


def analyze_snapshot(snapshot: dict, strategy_version: str = "v1") -> dict:
    """对给定快照执行 LLM 分析（回填模式复用：snapshot 可来自历史数据）。

    走工具循环：模型可调用查询工具补充证据，调用轨迹记入快照 tool_calls 字段。
    """
    template = load_strategy(strategy_version)
    context = format_context(snapshot)
    user_prompt = template.replace("{context}", context)
    symbol = snapshot["stock"]["symbol"]

    system = "你是严谨的 A 股投资分析师。可调用提供的查询工具补充证据，最终只输出合规 JSON。"
    content, tool_trace = chat_llm_agentic(system, user_prompt, snapshot)
    decision = parse_decision(content)
    price = (snapshot["stock"].get("spot") or {}).get("price")
    if price is None and snapshot["stock"].get("indicators"):
        price = snapshot["stock"]["indicators"]["price"]
    snapshot["tool_calls"] = tool_trace  # 证据溯源：本条决策用过哪些工具、拿到什么
    return {
        "symbol": symbol,
        "name": snapshot["stock"].get("name") or symbol,
        "decision": decision.decision,
        "confidence": decision.confidence,
        "reasons": decision.reasons,
        "risks": decision.risks,
        "summary": decision.summary,
        "price_at_decision": price,
        "strategy_version": strategy_version,
        "suggested_position": decision.suggested_position,
        "holding_period": decision.holding_period,
        "invalidation": decision.invalidation,
        "holder_action": decision.holder_action,
        "entry_trigger": decision.entry_trigger,
        "industry": snapshot["stock"].get("industry") or "",
        "snapshot": snapshot,
    }


def analyze(symbol: str, strategy_version: str | None = None,
            extra_evidence: list[str] | None = None) -> dict:
    """实时分析并落库。返回含 analysis id 的完整记录。

    strategy_version：None（缺省）= 当前默认版本（settings 键 default_strategy_version，
    人工切换，DECISION-17；不随签名默认值写死 v1——CB-7②）。显式传参的调用方
    （抄底 bottom / 精选风格模板 / 试跑 vN）不受影响。
    extra_evidence：扫描模块的规则证据行（如抄底观察池），注入 LLM 上下文并随快照落库。
    """
    strategy_version = strategy_version or default_version()
    snapshot = full_snapshot(symbol)
    if extra_evidence:
        snapshot["stock"]["extra_evidence"] = extra_evidence
    # 真实持仓（若 watchlist 录入）注入快照：持有者视角的行动建议输入
    with get_db() as db:
        row = db.execute(
            "SELECT cost_price, quantity, entry_date FROM watchlist WHERE symbol = ?", (symbol,)
        ).fetchone()
    if row and row["cost_price"] and row["quantity"]:
        snapshot["stock"]["holding"] = {
            "cost": float(row["cost_price"]),
            "qty": float(row["quantity"]),
            "entry_date": row["entry_date"] or "",
        }
    record = analyze_snapshot(snapshot, strategy_version)
    with get_db() as db:
        cur = db.execute(
            """INSERT INTO analyses (symbol, name, decision, confidence, reasons, risks, summary,
                                     price_at_decision, strategy_version, snapshot,
                                     suggested_position, holding_period, invalidation,
                                     holder_action, entry_trigger, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["symbol"], record["name"], record["decision"], record["confidence"],
                dumps(record["reasons"]), dumps(record["risks"]), record["summary"],
                record["price_at_decision"], record["strategy_version"], dumps(record["snapshot"]),
                record["suggested_position"], record["holding_period"], record["invalidation"],
                record["holder_action"], record["entry_trigger"], now(),
            ),
        )
        record["id"] = cur.lastrowid
    return record


def get_analysis(analysis_id: int) -> dict | None:
    with get_db() as db:
        row = db.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["reasons"] = loads(record["reasons"])
        record["risks"] = loads(record["risks"])
        record["snapshot"] = loads(record["snapshot"])
        return record
