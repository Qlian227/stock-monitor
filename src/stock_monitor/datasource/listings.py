"""沪深 A 股及板块快照。代码目录和行情分开缓存，排名共用同一批数据。"""
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

from .. import cache
from . import alternate, em, history, local

log = logging.getLogger(__name__)
_STOCK = re.compile(r"(?:00|30|60|68)[0-9]{4}")
_BOARD = re.compile(r"BK[0-9]{4,6}")
_FIELDS = "f2,f3,f5,f6,f8,f10,f12,f13,f14,f15,f16,f17,f18,f20,f24,f62,f100,f109,f110,f115,f124"
_CATALOG = Path(__file__).with_name("board_codes.json")
_DIRECTORY_TTL = 6 * 3600
_members_lock = threading.Lock()


def _check_codes(codes):
    if not isinstance(codes, list) or not all(_STOCK.fullmatch(c) for c in codes):
        raise ValueError("沪深代码格式错误")
    if len(set(codes)) < 4800 or not all(any(c.startswith(p) for c in codes) for p in ("00", "30", "60", "68")):
        raise ValueError("巨潮沪深股票目录不完整")
    return sorted(set(codes))


def directory_path():
    return local.market_dir() / "cninfo-stocks.json"


def save_directory(records):
    """一个已验证的目录同时服务批量报价和离线查找。"""
    stocks = {r["code"]: (r.get("zwjc") or "", (r.get("pinyin") or "").lower())
              for r in records if r.get("category") in ("A股", "CDR") and _STOCK.fullmatch(r["code"])}
    codes = _check_codes(list(stocks))
    try:
        local.write_json(directory_path(), {"window": int(time.time() // _DIRECTORY_TTL), "stocks": stocks})
    except OSError as exc:
        log.warning("股票目录写入失败: %s", exc)
    return codes


def _cninfo():
    try:
        saved = json.loads(directory_path().read_bytes())
        if saved["window"] == int(time.time() // _DIRECTORY_TTL):
            return _check_codes(list(saved["stocks"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    response = em._client.get("https://www.cninfo.com.cn/new/data/szse_stock.json",
                              headers={**em.HEADERS, "Referer": "https://www.cninfo.com.cn/"}, timeout=6)
    response.raise_for_status()
    return save_directory(response.json()["stockList"])


def _batch(secids, fields):
    """每批最多 550 只，编码后的 URL 小于 8 KiB。任何一批失败都不发布残缺的排名。"""
    def load(chunk):
        data = em._get("/api/qt/ulist.np/get", {
            "secids": ",".join(chunk), "fields": fields, "fltt": 2, "invt": 2,
        }, tries=1, timeout=3).get("data") or {}
        diff = data.get("diff") or []
        if isinstance(diff, dict):
            diff = diff.values()
        wanted = set(chunk)
        found = {f"{r['f13']}.{r['f12']}": r for r in diff}
        if not found or not found.keys() <= wanted or len(found) < .98 * len(wanted):
            raise ValueError(f"行情批次缺失或代码不符 {len(found)}/{len(wanted)}")
        return list(found.values())

    chunks = [secids[i:i+550] for i in range(0, len(secids), 550)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [r for group in pool.map(load, chunks) for r in group]


def quote_day(row):
    return datetime.fromtimestamp(row["f124"], local.CN).date().isoformat()


def _priced(row):
    return (isinstance(row.get("f2"), (int, float)) and row["f2"] > 0
            and isinstance(row.get("f3"), (int, float)))


def stock_directory():
    return cache.cached("directory:cninfo", _DIRECTORY_TTL - time.time() % _DIRECTORY_TTL, _cninfo)


def _east_market(codes):
    # 目录包括部分已退市/未上市证券。按沪市指数交易日排除停牌、旧报价和空价格。
    rows = _batch(["1.000001"] + [em.secid_of(c) for c in codes], _FIELDS)
    index = next((r for r in rows if r["f13"] == 1 and r["f12"] == "000001"), None)
    if not index or not index.get("f124"):
        raise ValueError("缺少上证指数交易日")
    day = quote_day(index)
    now = datetime.now(local.CN)
    if not alternate.fresh(index["f124"], now):
        raise ValueError("上证指数时间不在有效窗口")
    valid = [r for r in rows if r is not index and r.get("f5") != 0 and _priced(r) and alternate.fresh(r.get("f124"), now)
             and quote_day(r) == day]
    if len(valid) < .90 * len(codes):
        raise ValueError(f"沪深行情覆盖不足 {len(valid)}/{len(codes)}")
    for row in valid:
        row.update(source="东财", volume_unit="手", amount_unit="元",
                   halted=row.get("f5") == 0)
        row["f5"], row["f6"], row["unit_error"] = local.turnover(
            row.get("f5"), row.get("f6"), row.get("f16"), row.get("f15"))
    return {"rows": valid, "date": day, "requested": len(codes),
            "fetched": datetime.now(local.CN).strftime("%m-%d %H:%M:%S")}


def _load_market(*, preferred=None, sampling_clock=None):
    started = int((sampling_clock() if sampling_clock else datetime.now(local.CN)).timestamp())
    try:
        codes = stock_directory()
    except Exception:
        saved = json.loads(directory_path().read_bytes())
        codes = _check_codes(list(saved["stocks"]))
    partial = None
    providers = ("东财", "腾讯", "新浪") if len(codes) >= 4800 else ("东财",)
    if sampling_clock and preferred in providers:
        providers = (preferred, *(name for name in providers if name != preferred))
    for name in providers:
        if sampling_clock:
            sampling_clock()  # 剩余来源无需在下一分钟继续争锁
        try:
            result = _east_market(codes) if name == "东财" else alternate.market(codes, name)
            result["source"] = name
            result["batch_started"] = started
            rows = result.get("rows", [])
            if sampling_clock:
                from .. import tape_rules

                market, _, info = tape_rules.normalize(result, sampling_clock())
                size = info["requested"]
                if not market or tape_rules.complete_count(market) < .8 * size:
                    if market and len(market) - info["missing"]["amount"] >= .8 * size:
                        partial = partial or result
                    local.health(name, False)
                    log.warning("%s盘中量额或价格覆盖不足，尝试其他来源", name)
                    continue
                local.health(name, True)
                return result
            now = datetime.now(local.CN)
            minute = now.hour * 60 + now.minute
            active = 570 <= minute <= 690 or 780 <= minute <= 896
            if len(codes) >= 4800 and rows and active:
                # 样式依赖字段可缺。盘中若金额或时钟大面积缺失，优先换整批来源。
                usable = sum(bool(r.get("f6")) and 0 <= now.timestamp() - r["f124"] <= 100 for r in rows)
                if usable < .8 * len(codes):
                    partial = partial or result
                    local.health(name, False)
                    log.warning("%s即时成交额覆盖不足 %s/%s", name, usable, len(codes))
                    continue
            local.health(name, True)
            return result
        except Exception as exc:
            local.health(name, False)
            log.warning("%s沪深快照不可用 %s", name, type(exc).__name__)
            if len(codes) < 4800:
                raise
    if partial:
        # 仍允许旧功能逐字段检查。盘中采集层独立拒绝过期行及大面积缺额。
        return partial
    raise ValueError("所有来源均未通过沪深行情校验")


def has_saved_market() -> bool:
    return local.close_path("market").is_file()


def last_close():
    """仅供收盘形态核对证券目录。绝不写入实时行情缓存或用于报价。"""
    days = history.closed_days()
    if not days:
        return None
    try:
        data = json.loads(local.close_path("market").read_bytes())
        rows = data["rows"]
        if (data["date"] != days[-1] or not rows
                or not .90 * data["requested"] <= len(rows) <= data["requested"]
                or len({r["f12"] for r in rows}) != len(rows)
                or any(not _priced(r) or quote_day(r) != days[-1] for r in rows)):
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError):
        return None


def sampling_snapshot(start, clock, preferred=None):
    """只复用本分钟启动且同一时段的合格批次。与页面共用文件锁，绕过页面内存缓存及容错旧值。"""
    from .. import tape_rules

    begin = start.replace(second=0, microsecond=0).timestamp()

    def current():
        now = clock()
        if not begin <= now.timestamp() < begin + 60:
            raise TimeoutError("等待行情锁时跨分钟")
        return now

    def accept(value, modified):
        now = current()
        if not begin <= modified <= now.timestamp() + 1:
            return False
        try:
            if preferred and value.get("source") != preferred:
                return False
            if not begin <= value["batch_started"] <= now.timestamp():
                return False
            market, _, info = tape_rules.normalize(value, now)
            return bool(market) and tape_rules.complete_count(market) >= .8 * info["requested"]
        except (ValueError, KeyError, TypeError, AttributeError):
            return False

    def load():
        current()
        return _load_market(preferred=preferred, sampling_clock=current)

    # 采集结果单独入公共时序库，不用备用行情刷新页面缓存的有效期。
    return local.public_snapshot("market", load, accept=accept, publish=False)


def market_snapshot():
    def load():
        try:
            return local.public_snapshot("market", lambda: local.at_close(
                "market", _load_market, lambda m: m["date"] if m["rows"] else None))
        except Exception as exc:
            log.warning("沪深批量快照获取失败: %s", str(exc)[:180])
            raise

    data = cache.snapshot("listings:market",30,load,grace=10)
    if not data:
        raise ValueError("没有完整沪深快照")
    return data


def _report(page, code=None):
    params = {"reportName": "RPT_F10_CORETHEME_BOARDTYPE",
              "columns": "SECURITY_CODE,NEW_BOARD_CODE" if code else "NEW_BOARD_CODE,BOARD_TYPE,BOARD_LEVEL",
              "sortColumns": "SECURITY_CODE,NEW_BOARD_CODE", "sortTypes": "1,1",
              "pageSize": 10000, "pageNumber": page}
    if code:
        if not _BOARD.fullmatch(code):
            raise ValueError("板块代码格式无效")
        params["filter"] = f'(NEW_BOARD_CODE="{code}")'
    resp = em._client.get("https://datacenter-web.eastmoney.com/api/data/v1/get",
                          params=params, headers=em.HEADERS, timeout=8 if not code else 5)
    resp.raise_for_status()
    return resp.json()["result"]


def _fetch_members(code):
    result = _report(1, code)
    if not result or result["pages"] != 1 or result["count"] != len(result["data"]):
        raise ValueError(f"成分股目录不完整 {code}")
    rows = result["data"]
    symbols = [r["SECURITY_CODE"] for r in rows]
    if (any(r["NEW_BOARD_CODE"] != code for r in rows) or len(set(symbols)) != len(rows)
            or not all(isinstance(s, str) and re.fullmatch("[0-9]{6}", s) for s in symbols)):
        raise ValueError(f"成分股代码或所属板块不符 {code}")
    codes = sorted(s for s in symbols if _STOCK.fullmatch(s))
    if not codes:
        raise ValueError(f"板块没有沪深成分股 {code}")
    return codes


def _member_index(path, day):
    try:
        saved = json.loads(path.read_bytes())
        stored = date.fromisoformat(saved["day"])
        boards = saved["boards"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if stored.isoformat() > day:
        raise ValueError("成分目录日期晚于行情，请刷新")
    return boards if stored.isoformat() == day and isinstance(boards, dict) else {}


def _members(code):
    """东财目录没有历史生效日。仅复用板块与股票行情同日时查询的当前名单。"""
    board = next((b for b in board_quotes() if b["f12"] == code), None)
    day = market_snapshot()["date"]
    if not board or quote_day(board) != day:
        raise ValueError(f"板块与市场行情日期不一致 {code}")
    path = local.market_dir() / "board-members.json"

    def load():
        saved = _member_index(path, day).get(code)
        if isinstance(saved, dict):
            codes = saved.get("codes")
            if (isinstance(codes, list) and codes and len(codes) == saved.get("count")
                    and all(isinstance(s, str) and _STOCK.fullmatch(s) for s in codes)
                    and len(set(codes)) == len(codes)):
                return day, codes
        codes = _fetch_members(code)
        # 每个板块只下载一次，写回时合并其他并发查询。单个目录只留一个交易日。
        with _members_lock:
            index = _member_index(path, day)
            index[code] = {"count": len(codes), "codes": codes}
            try:
                local.write_json(path, {"day": day, "boards": index})
            except OSError as exc:
                log.warning("板块目录写入失败: %s", exc)
        return day, codes

    key = f"directory:members:{code}"
    previous = cache.peek(key)
    if previous and previous[0] != day:
        cache.invalidate(key)
    asof, codes = cache.cached(key, _DIRECTORY_TTL, load)
    if asof != day:
        raise ValueError("板块成分日期已变化，请刷新")
    return codes


def constituents(code, sort_field, limit):
    """行业按东财二级分类，概念和其他层级按目录匹配，共用同一批市场行情。"""
    snapshot = market_snapshot()
    if board_levels().get(code) == "2":
        board = next((b for b in board_quotes() if b["f12"] == code), None)
        if not board or quote_day(board) != snapshot["date"]:
            raise ValueError(f"行业与市场行情日期不一致 {code}")
        rows = [dict(r, industry_day=snapshot.get("industry_day", snapshot["date"]))
                for r in snapshot["rows"] if r.get("f100") == board["f14"]]
    else:
        wanted = set(_members(code))
        rows = [r for r in snapshot["rows"] if r["f12"] in wanted]
    eligible = [r for r in rows if _priced(r) and isinstance(r.get(sort_field), (int, float))]
    if not eligible:
        raise ValueError(f"板块无有效成分股报价 {code}")
    return sorted(eligible, key=lambda r: -r[sort_field])[:limit]


def fetch_catalog():
    """低频更新板块编号和层级，不内置名称、行情、成份股或涨跌排名。"""
    first = _report(1)
    if not 1 <= first["pages"] <= 30:
        raise ValueError("板块目录页数异常")
    rows = list(first["data"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for page in pool.map(_report, range(2, first["pages"] + 1)):
            rows.extend(page["data"])
    if len(rows) != first["count"]:
        raise ValueError("板块目录分页缺失")
    codes = {r["NEW_BOARD_CODE"]: r["BOARD_LEVEL"] or "concept" for r in rows
             if r["BOARD_TYPE"] in ("行业", None) and _BOARD.fullmatch(r["NEW_BOARD_CODE"] or "")}
    if len(codes) < 900 or list(codes.values()).count("2") < 100:
        raise ValueError("板块目录覆盖不足")
    return {"date": datetime.now(local.CN).date().isoformat(), "codes": codes}


def _catalog():
    """随包附带代码目录，过期后后台更新。不在首屏下载十余万条板块归属记录。"""
    path = local.market_dir() / "board-codes.json"
    seed = json.loads(_CATALOG.read_text(encoding="utf8"))
    try:
        current = json.loads(path.read_text(encoding="utf8"))
        if (date.fromisoformat(current["date"]) >= date.fromisoformat(seed["date"])
                and isinstance(current["codes"], dict) and len(current["codes"]) >= 900
                and all(_BOARD.fullmatch(k) and v in ("1", "2", "3", "concept")
                        for k, v in current["codes"].items())):
            seed = current
    except (OSError, ValueError, KeyError, TypeError):
        pass

    def refresh():
        try:
            catalog = fetch_catalog()
            local.write_json(path, catalog)
            cache.store("directory:boards", 86400, catalog["codes"])
        except Exception as exc:
            log.warning("更新板块代码目录失败，保留上次的编号: %s", exc)

    if (datetime.now(local.CN).date() - date.fromisoformat(seed["date"])).days >= 7:
        threading.Thread(target=refresh, name="board-catalog", daemon=True).start()
    return seed["codes"]


def board_levels():
    return cache.cached("directory:boards", 86400, _catalog)


def _load_boards():
    levels = board_levels()
    quotes = _batch(["90." + code for code in levels], "f3,f12,f13,f14,f62,f104,f105,f109,f110,f124,f184,f204")
    day = max(quote_day(r) for r in quotes if isinstance(r.get("f124"), int))
    now = datetime.now(local.CN)
    active = [dict(r, level=levels[r["f12"]]) for r in quotes
              if r.get("f14") and isinstance(r.get("f3"), (int, float))
              and alternate.fresh(r.get("f124"), now) and quote_day(r) == day]
    if len(active) < .90 * len(levels):
        raise ValueError("有效板块报价不足")
    return active


def board_quotes():
    def load():
        def collect():
            try:
                return local.at_close("boards", _load_boards, lambda rows: quote_day(rows[0]))
            except Exception as exc:
                log.warning("东财板块报价不可用 %s，尝试成分股等权", type(exc).__name__)
                return alternate.industries(market_snapshot())
        return local.public_snapshot("boards", collect)

    rows = cache.snapshot("listings:boards",30,load,grace=10)
    if not rows:
        raise ValueError("批量板块行情不可用")
    return rows
