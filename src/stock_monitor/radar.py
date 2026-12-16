"""沪深日线异动。只用截止该交易日的行情，名单和复盘共用同一套信号。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import cache, research
from .datasource import history, listings, local
from .review import signals

FLOOR = 50_000_000
RULES = {
    "首日放量": "昨日不足 2 倍，今日达到 2 倍",
    "首日缩量": "昨日超过 0.5 倍，今日降至 0.5 倍或以下",
    "较昨日翻倍且放量": "首日放量，成交量至少为昨日两倍",
    "较昨日减半且缩量": "首日缩量，成交量至多为昨日一半",
    "放量未突破且涨跌小": "首日放量，未突破前 20 日最高收盘，涨跌不超过 ±2%",
    "放量冲高回落": "首日放量，最高涨至少 3%，收在日内区间下 30%",
    "放量收强": "首日放量，当日上涨且收在日内区间上 25%",
    "缩量靠近前高": "首日缩量，距前 20 日最高收盘在 −5% 至 0% 之间",
    "缩后再放": "此前 5 日曾缩至 0.5 倍或以下，今日上穿 1.5 倍且上涨",
    "原放量突破": "原条件选股首次触发，收盘创新高且量达前 5 日均量的 1.5 倍",
    "原缩量回调": "复用原条件选股默认缩量回调，连续触发只记首日",
    "日线成交额观察": "额达 2 倍，涨跌在 ±2% 内，前 5 日未达 2 倍且累计涨跌在 ±5% 内",
}
EXTRA = {
    "放量破位": "首日放量且收盘跌破前 20 日最低收盘",
    "新高量减": "收盘突破前 20 日高点，量低于昨日及前 20 日中位量",
}
_lock = Lock()
_DEFINITION = hashlib.sha256(
    b"".join(Path(m).read_bytes() for m in (__file__, history.__file__, research.__file__, signals.__file__))
).hexdigest()


def lag(a, n=1):
    result = np.full(a.shape, np.nan)
    result[:, n:] = a[:, :-n]
    return result


def rolling(a, n, fn):
    """按股票分块，避免一次性复制数千万个中位数输入。"""
    result = np.full(a.shape, np.nan)
    if a.shape[1] >= n:
        for start in range(0, len(a), 256):
            chunk = sliding_window_view(a[start : start + 256], n, axis=1)
            result[start : start + 256, n - 1 :] = fn(chunk, axis=2)
    return result


def features(p: history.Panel):
    vol, amount = p.volume, p.amount
    gross = p.close / p.previous
    valid = np.isfinite(gross + vol) & (gross > 0) & (vol > 0)
    full = valid & np.isfinite(amount) & (amount > 0)
    cash = lag(rolling(amount, 20, np.median))
    vr = vol / lag(rolling(vol, 20, np.median))
    ar = amount / cash
    pool = (
        (rolling(full, 22, np.min) == 1)
        & (cash >= FLOOR)
        & (p.high > p.low)
        & (rolling(abs(p.previous / lag(p.close) - 1), 21, np.max) < 0.05)
    )
    # 累积坐标在断档处保持不变。所有形态另要求完整回看窗口。
    index = np.cumprod(np.where(valid, gross, 1.0), axis=1)
    gap = 100 * (index / lag(rolling(index, 20, np.max)) - 1)
    pos = np.divide(p.close - p.low, p.high - p.low, out=np.full_like(gross, np.nan), where=p.high > p.low)
    prior = 100 * (lag(index) / lag(index, 6) - 1)
    up = pool & (vr >= 2) & (lag(vr) < 2)
    dry = pool & (vr <= 0.5) & (lag(vr) > 0.5)
    old = signals._entries(p, valid, gross)
    pct = p.pct_change
    masks = {
        "首日放量": up,
        "首日缩量": dry,
        "较昨日翻倍且放量": up & (vol >= 2 * lag(vol)),
        "较昨日减半且缩量": dry & (vol <= 0.5 * lag(vol)),
        "放量未突破且涨跌小": up & (abs(pct) <= 2) & (gap <= 1e-8),
        "放量冲高回落": up & (p.high >= 1.03 * p.previous - 1e-9) & (pos <= 0.30 + 1e-9),
        "放量收强": up & (pct > 0) & (pos >= 0.75 - 1e-9),
        "缩量靠近前高": dry & (gap >= -5 - 1e-8) & (gap <= 1e-8),
        "缩后再放": pool & (lag(rolling(vr, 5, np.min)) <= 0.5) & (vr >= 1.5) & (lag(vr) < 1.5) & (pct > 0),
        "原放量突破": pool & old["breakout"],
        "原缩量回调": pool & old["shrink"],
        "日线成交额观察": pool
        & (ar >= 2)
        & (abs(pct) <= 2)
        & (abs(prior) <= 5 + 1e-8)
        & (lag(rolling(ar, 5, np.max)) < 2),
    }
    low = index < lag(rolling(index, 20, np.min)) - 1e-10
    extra = {"放量破位": up & low, "新高量减": pool & (gap > 1e-8) & (vr < 1) & (vol < lag(vol))}
    return {
        "index": index,
        "low": low,
        "extra": extra,
        "gross": gross,
        "pool": pool,
        "vr": vr,
        "ar": ar,
        "gap": gap,
        "pos": pos,
        "prior": prior,
        "cash": cash,
        "masks": masks,
        "target": masks["原放量突破"],
        "valid": valid,
    }


def member_path(day):
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError("日期无效")
    return local.market_dir() / "radar-members" / (day + ".json")


def _members(snapshot):
    """记录来源时间与原始价格，后续仍要与同日日线收盘核对。"""
    day = snapshot["date"]
    if snapshot.get("industry_day", day) != day:
        return {}
    requested = snapshot.get("requested") or len(snapshot["rows"])
    if len(snapshot["rows"]) < 0.9 * requested:
        return {}
    result = {}
    for row in snapshot["rows"]:
        try:
            symbol, price = row["f12"], float(row["f2"])
            sector = row.get("f100")
            stamp = datetime.fromtimestamp(row["f124"], local.CN)
            if (
                not re.fullmatch(r"(?:00|30|60|68)[0-9]{4}", symbol)
                or stamp.date().isoformat() != day
                or stamp.hour < 15
                or not math.isfinite(price)
                or price <= 0
                or not research.eligible(row)
                or not isinstance(sector, str)
                or sector.strip() in ("", "-")
            ):
                continue
            if symbol in result:
                return {}
            cap = row.get("f20")
            if not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
                cap = None
            result[symbol] = [row["f14"], sector.strip(), price, stamp.isoformat(), cap]
        except (KeyError, TypeError, AttributeError, OSError, ValueError, OverflowError):
            continue
    return result if len(result) >= 0.8 * requested else {}


def capture_members(snapshot):
    """原子保存每日首次合格目录。多个账户只竞争同一公共文件，不含自选与持仓。"""
    import fcntl

    path = member_path(snapshot["date"])
    if path.exists() or snapshot["date"] > datetime.now(local.CN).date().isoformat():
        return False
    rows = _members(snapshot)
    if not rows:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return False
        local.write_json(
            path,
            {
                "date": snapshot["date"],
                "source": snapshot.get("source") or "东财",
                "sampled_at": snapshot.get("sampled_at") or snapshot.get("fetched"),
                "archived_at": datetime.now(local.CN).isoformat(),
                "rows": rows,
            },
        )
    return True


def archive_close():
    """为未开启分钟采集的用户保留已核验的收盘快照。不会请求网络。"""
    try:
        days = history.closed_days()
        if days and not member_path(days[-1]).exists():
            snapshot = listings.last_close()
            if snapshot:
                capture_members(snapshot)
    except (OSError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).warning("未归档行业成分 %s", exc)


def members(p, t):
    day = p.dates[t]
    try:
        path = member_path(day)
        if path.exists():
            archive = json.loads(path.read_bytes())
        elif day == p.dates[-1] and (snap := listings.last_close()) and snap["date"] == day:
            archive = {
                "date": day,
                "rows": _members(snap),
                "sampled_at": snap.get("fetched"),
                "source": snap.get("source") or "东财",
                "archived_at": None,
            }
        else:
            return {}, {}
        if archive["date"] != day:
            return {}, {}
        rows = archive.pop("rows")
        matched, caps = {}, {}
        for i, symbol in enumerate(p.symbols):
            if symbol in rows:
                name, sector, price, stamp, *size = rows[symbol]
                observed = datetime.fromisoformat(stamp).astimezone(local.CN)
                if (
                    observed.date().isoformat() == day
                    and observed.hour >= 15
                    and abs(price - p.close[i, t]) <= history.CLOSE_TOLERANCE
                ):
                    matched[i] = (name, sector)
                    if size and size[0]:
                        caps[i] = size[0]
        if not rows or len(matched) < 0.9 * len(rows):
            return {}, {}
        # 只分当日横截面，市值缺失不借用其他交易日。
        if len(caps) >= 0.8 * len(matched):
            ranked = sorted(caps, key=caps.get)
            n = len(caps) // 5
            if n:
                archive["size"] = {
                    "n": n,
                    "small": float(p.pct_change[ranked[:n], t].mean()),
                    "large": float(p.pct_change[ranked[-n:], t].mean()),
                }
        return matched, archive
    except (KeyError, TypeError, ValueError, OSError, AttributeError):
        return {}, {}


def signature():
    files = history.panel_signature()
    return (
        str(local.market_dir()),
        files,
        tuple(history._stamp(member_path(day)) for day, _ in files),
        history._stamp(local.close_path("market")),
    )


@lru_cache(maxsize=1)
def _load(root, files):
    if len(files) < 22:
        raise history.HistoryUnavailable(f"连续收盘日线 {len(files)} / 22 日，等待日线同步")
    panel = history.panel()
    return panel, features(panel)


def load(key):
    with _lock:
        return _load(*key[:2])


def regime(breadth):
    return "待核实" if breadth is None else "普涨" if breadth > 65 else "普跌" if breadth < 35 else "分化"


def daily(p, f, t=-1):
    t %= len(p.dates)
    if t < 21:
        raise history.HistoryUnavailable("至少需要 22 个连续交易日")
    catalog, source = members(p, t)
    active = np.flatnonzero(f["pool"][:, t])
    if len(set(active) & catalog.keys()) < 0.8 * len(active):
        catalog, source = {}, {}
    indices = [int(i) for i in active if not catalog or i in catalog]
    pct = p.pct_change[:, t]
    med = float(np.median(pct[indices])) if indices else None
    breadth = float(100 * (pct[indices] > 0).mean()) if indices else None
    rows = []
    counts = dict.fromkeys(RULES | EXTRA, 0)
    average = {}
    for n in (5, 20, 60):
        if t + 1 >= n:
            window = slice(t + 1 - n, t + 1)
            complete = f["valid"][:, window].all(axis=1)
            above = f["index"][:, t] > f["index"][:, window].mean(axis=1) + 1e-10
            average[n] = np.where(complete, above.astype(float), np.nan)
    masks = f["masks"] | f["extra"]
    for i in indices:
        labels = [k for k, v in masks.items() if v[i, t]]
        for k in labels:
            counts[k] += 1
        name, sector = catalog.get(i, ("", ""))
        trend = {n: bool(a[i]) if np.isfinite(a[i]) else None for n, a in average.items()}
        rows.append(
            {
                "new_high": bool(f["gap"][i, t] > 1e-8),
                "new_low": bool(f["low"][i, t]),
                "trend": trend,
                "strong_yesterday": bool(f["masks"]["放量收强"][i, t - 1]),
                "symbol": p.symbols[i],
                "name": name,
                "sector": sector,
                "labels": labels,
                "pct": float(pct[i]),
                "vr": float(f["vr"][i, t]),
                "prev": float(f["vr"][i, t - 1]),
                "ar": float(f["ar"][i, t]),
                "delta": float(100 * (p.volume[i, t] / p.volume[i, t - 1] - 1)),
                "amount": float(p.amount[i, t] / 1e8),
                "gap": float(f["gap"][i, t]),
                "pos": float(100 * f["pos"][i, t]),
                "prior": float(f["prior"][i, t]),
                "close": float(p.close[i, t]),
                "low": float(p.low[i, t]),
                "high": float(p.high[i, t]),
            }
        )
    rows.sort(key=lambda r: (-abs(math.log(r["vr"])), r["symbol"]))
    return {
        "day": p.dates[t],
        "rows": rows,
        "counts": counts,
        "raw": len(active),
        "source": source,
        "pool": len(rows),
        "breadth": breadth,
        "median": med,
        "regime": regime(breadth),
        "hits": sum(bool(r["labels"]) for r in rows),
    }


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def _relative(series):
    base = series[:-1].mean()
    return float(series[-1] / base) if base > 0 else None


def sectors(p, t, rows, *, live=False):
    """固定同批证券及全池分母。盘中只比较成交份额，不按时间线性外推。"""
    by_symbol = {r["symbol"]: r for r in rows if r["sector"]}
    indices = [i for i, s in enumerate(p.symbols) if s in by_symbol]
    if not indices:
        return []
    stocks = [by_symbol[p.symbols[i]] for i in indices]
    end = t % len(p.dates) + int(live)
    if end < 5:
        return []
    amounts = np.column_stack((p.amount[indices, end - 5 : end], [r["amount"] * 1e8 for r in stocks]))
    denominator = amounts.sum(axis=0)
    groups = {}
    for j, row in enumerate(stocks):
        groups.setdefault(row["sector"], []).append(j)
    breadth = 100 * sum(r["pct"] > 0 for r in stocks) / len(stocks)
    results = []
    for name, ids in groups.items():
        cash = amounts[ids]
        total = cash.sum(axis=0)
        top = int(cash[:, -1].argmax())
        share = total / denominator
        ratio, rest = _relative(share), _relative((total - cash[top]) / denominator)
        members_today = [stocks[j] for j in ids]
        pct = np.array([r["pct"] for r in members_today])
        hot = sum((("累计倍额" if live else "首日放量") in r["labels"]) for r in members_today)
        cold = sum(("首日缩量" in r["labels"]) for r in members_today)
        n, up = len(ids), int((pct > 0).sum())
        width = 100 * up / n
        median = float(np.median(pct))
        timing = _timing(members_today) if live else {}
        state = "观察"
        if n < 10:
            state = "小样本"
        elif ratio >= 1.2 and rest < 1:
            state = "头部集中"
        elif width < 35 and median < 0:
            state = "普遍走弱"
        elif hot >= 3 and width > breadth and median > 0 and rest >= 1 and ratio >= 1:
            state = "扩散" if not live or timing["sequence"] else timing["timing"]
        elif hot >= 3:
            state = "活跃分化"
        common = [r for r in members_today if r.get("prior_pct") is not None]
        if live and any(r["reference_only"] for r in members_today):
            state = "旧成分对照"
        trend = {}
        if not live:
            for window in (5, 20, 60):
                available = [
                    r["trend"].get(window) for r in members_today if r["trend"].get(window) is not None
                ]
                trend[window] = 100 * sum(available) / len(available) if available else None
        strong = [r["pct"] for r in members_today if r.get("strong_yesterday")]
        leaders = sorted(members_today, key=lambda r: -r["pct"]) if live else []
        results.append(
            {
                **timing,
                "common": len(common),
                "previous_up": sum(r["prior_pct"] > 0 for r in common),
                "current_up": sum(r["pct"] > 0 for r in common),
                "leaders": leaders[:2] + leaders[max(2, n - 2) :],
                "trend": trend,
                "strong": mean_or_none(strong),
                "strong_n": len(strong),
                "highs": sum(r.get("new_high", False) for r in members_today),
                "lows": sum(r.get("new_low", False) for r in members_today),
                "industry": name,
                "n": n,
                "up": up,
                "hot": hot,
                "cold": cold,
                "breadth": width,
                "versus": width - breadth,
                "median": median,
                "ratio": ratio,
                "share": float(share[-1] * 100),
                "ex_top": rest,
                "top": members_today[top]["symbol"],
                "concentration": float(100 * cash[top, -1] / total[-1]),
                "state": state,
                "risk": state in ("头部集中", "普遍走弱"),
                "daily_shares": (100 * share).tolist(),
                "hot_pct": 100 * hot / n,
            }
        )
    return sorted(results, key=lambda s: (s["n"] < 10, s["state"] != "扩散", -s["ratio"], s["industry"]))


def intraday(p, tape, *, prior_rows=()):
    """盘中只看当日累计额相对前 20 个全天。日历断档时不显示倍数。"""
    if tape["state"] not in ("ready", "warming") or not tape.get("market"):
        return []
    day = tape["day"]
    industry_day = tape.get("industry_day", day)
    reference = {r["symbol"]: r for r in prior_rows if r.get("sector")}
    if industry_day != day and (industry_day != p.dates[-1] or not reference):
        return []
    if p.dates[-1] >= day or not history.closed_days() or p.dates[-1] != history.closed_days()[-1]:
        return []
    cash = np.median(p.amount[:, -20:], axis=1)
    rows = []
    for i, symbol in enumerate(p.symbols):
        quote = tape["market"].get(symbol)
        if (
            not quote
            or not quote.get("industry")
            or quote["industry"] == "-"
            or not research.eligible({"f14": quote.get("name")})
            or not cash[i] >= FLOOR
            or quote.get("daily_ratio") is None
            or quote.get("pct_change") is None
            or not (quote.get("amount") or 0) > 0
            or not str(quote.get("asof")).startswith(day)
        ):
            continue
        previous = reference.get(symbol)
        shared = previous and previous["sector"] == quote["industry"]
        if industry_day != day and not shared:
            continue
        ratio = quote["amount"] / cash[i]
        rows.append(
            {
                "symbol": symbol,
                "sector": quote["industry"],
                "name": quote["name"],
                "prior_pct": previous["pct"] if shared else None,
                "reference_only": industry_day != day,
                "amount": quote["amount"] / 1e8,
                "pct": quote["pct_change"],
                "ar": ratio,
                "labels": ["累计倍额"] if ratio >= 2 else [],
            }
        )
    return rows


def _daily_event(row, day):
    labels = row["labels"]
    risk = "放量冲高回落" in labels or "放量破位" in labels or ("首日放量" in labels and row["pct"] < -3)
    primary = "放量冲高回落" if "放量冲高回落" in labels else labels[0]
    confirmed = "原放量突破" in labels or "放量收强" in labels
    return {
        "symbol": row["symbol"],
        "name": row["name"],
        "industry": row["sector"],
        "day": day,
        "asof": day + " 15:00:00",
        "price": row["close"],
        "pct_change": row["pct"],
        "kind": f"close_{list(RULES | EXTRA).index(primary) + 1}",
        "label": "、".join(labels),
        "source": "收盘日线",
        "event_id": f"close:{day}:{row['symbol']}",
        "risk": risk,
        "stage": "invalid" if risk else "confirmed" if confirmed else "watch",
        "reason": f"收盘量为前 20 日中位量的 {row['vr']:.2f} 倍，距前高 {row['gap']:+.2f}%",
    }


def _report(key):
    p, f = load(key)
    market = daily(p, f)
    rows = market.pop("rows")
    day = market.pop("day")
    catalog, _ = members(p, -1)
    quotes = {
        s: {
            "price": float(p.close[i, -1]),
            "pct_change": float(p.pct_change[i, -1]),
            "name": catalog.get(i, ("", ""))[0],
            "industry": catalog.get(i, ("", ""))[1],
        }
        for i, s in enumerate(p.symbols)
        if np.isfinite(p.close[i, -1])
    }
    rotation = sectors(p, -1, rows)
    previous_states(p, f, rotation)
    return {
        "day": day,
        "asof": day + " 15:00:00",
        "market": market,
        "quotes": quotes,
        "rows": rows,
        "sectors": rotation,
        "events": [_daily_event(r, day) for r in rows if r["labels"]],
    }


def _fingerprint(key):
    return hashlib.sha256(repr((_DEFINITION, key)).encode()).hexdigest()


def _snapshot(key, *, persist=False):
    """共享进程直接读取同签名公共结果，无需每个账户重复组装全市场矩阵。"""
    path = local.market_dir() / "radar-daily.json"
    fingerprint = _fingerprint(key)
    try:
        saved = json.loads(path.read_bytes())
        if saved["signature"] == fingerprint and saved["report"]["day"] == key[1][-1][0]:
            return saved["report"]
    except (ValueError, OSError, KeyError, TypeError):
        pass
    report = _report(key)
    if persist and key == signature():
        try:
            local.write_json(path, {"signature": fingerprint, "report": report})
        except OSError:
            logging.getLogger(__name__).warning("公共雷达摘要未保存，使用内存结果")
    return report


def latest():
    """只读，本地文件替换或日期改变后重算。过期日期仍可查看，但没有实时事件。"""
    empty = {"day": "", "asof": "", "market": {}, "quotes": {}, "rows": [], "sectors": [], "events": []}
    try:
        key = signature()
        if len(key[1]) < 22:
            return dict(empty, state="empty", message=f"连续日线 {len(key[1])} / 22 日，等待同步")
        report = cache.cached(f"radar:day:{hash(key)}", 300, lambda: _snapshot(key))
        now = datetime.now(local.CN)
        closed = history.closed_days()
        calendar = history._calendar(local.close_path("dates"), now.date().isoformat())
        # 缺少最新日历时宁可降级。日线 asof 是收盘时点，非首次采集时间。
        uncertain = not calendar or any(
            date.fromordinal(n).weekday() < 5
            for n in range(
                date.fromisoformat(calendar[-1]).toordinal() + 1, now.date().toordinal() + int(now.hour >= 16)
            )
        )
        if uncertain or not closed or report["day"] != closed[-1]:
            return dict(report, state="stale", message="历史日线 · 新收盘日或休市状态待核实", events=[])
        return dict(report, state="ready", message="已收盘")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logging.getLogger(__name__).warning("日线雷达不可用 %s", exc)
        return dict(empty, state="error", message="日线未通过校验，请检查同步状态")


def refresh_daily():
    import fcntl

    archive_close()
    key = signature()
    if len(key[1]) >= 22:
        # 仅定时任务写文件。跨账户启动时由一个进程生成，其余进程复用。
        try:
            with (local.market_dir() / ".radar.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                name = f"radar:day:{hash(key)}"
                path = local.market_dir() / "radar-daily.json"
                if not path.exists() or cache.peek(name) is None:
                    cache.store(name, 300, _snapshot(key, persist=True))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logging.getLogger(__name__).warning("收盘快照暂不可写 %s", exc)
    # 日线和订阅彼此独立，扩展卡片失败不阻塞旧版收盘报告。
    if len(key[1]) >= 22:
        try:
            from . import volume

            volume.refresh_daily()
        except Exception:
            logging.getLogger(__name__).exception("独立量能摘要暂不可用")
    return latest()


def previous_states(p, f, current):
    """只沿连续有档的收盘日追溯，遇到缺口即停。"""
    for s in current:
        s.update(streak=1, since=p.dates[-1], trail=[], change="首个样本")
    for t in range(len(p.dates) - 2, max(20, len(p.dates) - 7), -1):
        if not member_path(p.dates[t]).exists():
            break
        sample = daily(p, f, t)
        if not sample["source"]:
            break
        past = {s["industry"]: s for s in sectors(p, t, sample["rows"])}
        for s in current:
            old = past.get(s["industry"])
            if not old or len(s["trail"]) != len(p.dates) - 2 - t:
                continue
            s["trail"].append((p.dates[t], old["state"], old["breadth"], old["ratio"]))
            if s["state"] == old["state"] and s["streak"] == len(p.dates) - 1 - t:
                s.update(streak=s["streak"] + 1, since=p.dates[t])
            if t == len(p.dates) - 2:
                s["change"] = (
                    "延续"
                    if s["state"] == old["state"]
                    else "退潮"
                    if old["state"] == "扩散"
                    else "转强"
                    if s["state"] == "扩散"
                    else "变化"
                )
    for s in current:
        if s["change"] == "转强" and any(x[1] == "扩散" for x in s["trail"][1:]):
            s["change"] = "重新活跃"


def _attach_timing(rows, feed, watches, now):
    """跟踪当前尚有效轮次的首次落盘时刻。报价源内的秒差不代表先后。"""
    from .tape_rules import session

    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    day = stamp[:10]
    if (
        feed.get("day") != day
        or feed.get("industry_day") != day
        or feed.get("state") not in ("warming", "ready")
    ):
        return
    live = {
        e["episode"]: e
        for e in feed.get("events", [])
        if e.get("episode")
        and e.get("kind") == "heavy_amount"
        and e.get("stage") in ("watch", "confirmed")
        and e.get("day") == day
        and e.get("industry_day") == day
        and e.get("source") == feed["source"]
        and (e.get("expires_at") or "") > stamp
    }
    current_session = session(now.hour * 60 + now.minute)
    if not current_session:
        return
    eligible = {r["symbol"]: r for r in rows if "累计倍额" in r["labels"] and not r["reference_only"]}
    for event in watches:
        active = live.get(event.get("episode"))
        row = eligible.get(event.get("symbol"))
        if not active or not row:
            continue
        first = event.get("observed_at") or ""
        if (
            event.get("stage") != "watch"
            or event.get("kind") != "heavy_amount"
            or event.get("day") != day
            or event.get("industry_day") != day
            or event.get("source") != feed["source"]
            or event.get("industry") != row["sector"]
            or active.get("industry") != row["sector"]
            or active["symbol"] != row["symbol"]
            or event.get("first_seen") != first
            or active.get("first_seen") != first
            or not first.startswith(day + " ")
            or first > feed["asof"]
        ):
            continue
        try:
            when = datetime.fromisoformat(first)
        except ValueError:
            continue
        if session(when.hour * 60 + when.minute) != current_session:
            continue
        row["onset"] = first


def _timing(stocks):
    observed = sorted((r for r in stocks if r.get("onset")), key=lambda r: (r["onset"], r["symbol"]))
    batches = {}
    for r in observed:
        batches.setdefault(r["onset"][:16], []).append(r)
    count = len(observed)
    if any(r["reference_only"] for r in stocks):
        return {"timing": "旧成分对照", "sequence": False}
    if not observed:
        return {"timing": "缺有效首采记录", "sequence": False}
    first, last = observed[0]["onset"], observed[-1]["onset"]
    duration = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds()
    spread = count >= 3 and len(batches) >= 2
    return {
        "timing": "先后异动"
        if spread
        else "同批活跃"
        if count >= 3
        else "个股初现"
        if count == 1
        else "等待扩散",
        "sequence": spread,
        "timed": count,
        "batches": len(batches),
        "first_seen": first,
        "last_seen": last,
        "elapsed": int(duration),
        "first_batch": batches[first[:16]],
        "last_batch": batches[last[:16]] if len(batches) > 1 else [],
    }


def live_rotation(feed, report=None):
    """页面、持仓共用的盘中判定。旧行业只有描述性对照，非实时行情直接返回空。"""
    from . import tape, tape_rules

    empty = {"sectors": [], "common_n": 0, "prior_up": 0, "current_up": 0}
    if feed.get("state") not in {"warming", "ready"} or not feed.get("market") or not feed.get("asof"):
        return empty
    now = tape._now()
    try:
        sampled = datetime.fromisoformat(feed["asof"])
        age = (now.replace(tzinfo=None) - sampled).total_seconds()
        slot = tape_rules.session(now.hour * 60 + now.minute)
        if (
            not 0 <= age <= 105
            or feed.get("day") != now.date().isoformat()
            or not slot
            or tape_rules.session(sampled.hour * 60 + sampled.minute) != slot
            or not feed.get("industry_day")
            or not feed.get("source")
        ):
            return empty
        usable = {
            s: q
            for s, q in feed["market"].items()
            if q.get("source") == feed["source"]
            and q.get("quote_time")
            and 0 <= now.timestamp() - q["quote_time"] <= 100
        }
        if len(usable) < 0.8 * (feed.get("requested") or len(feed["market"])):
            return empty
        local_feed = dict(feed, market=usable)
        p = history.panel(bars=20)
        if len(p.dates) < 20:
            return empty
        rows = intraday(p, local_feed, prior_rows=(report or {}).get("rows", []))
        if feed["industry_day"] == feed["day"] and rows:
            # 行业资料缺失时不能让仅剩的一小组样本充当“全池”。
            normal = sum(q.get("daily_ratio") is not None for q in usable.values())
            if len(rows) < 0.8 * normal:
                return empty
            episodes = [
                e["episode"]
                for e in feed.get("events", [])
                if e.get("kind") == "heavy_amount" and e.get("episode")
            ]
            if episodes:
                _attach_timing(rows, local_feed, tape.first_events(episodes), now)
        rotation = sectors(p, -1, rows, live=True)
        common = [r for r in rows if r["prior_pct"] is not None]
        return {
            "sectors": rotation,
            "common_n": len(common),
            "prior_up": sum(r["prior_pct"] > 0 for r in common),
            "current_up": sum(r["pct"] > 0 for r in common),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.getLogger(__name__).warning("盘中行业证据不足 %s", exc)
        return empty
