"""对原快照中的资金断言逐项核实。无联网、无自由文本诊断。"""

import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from . import flow_sources


REASONS = {
    "lhb": "缺少相同交易日、相同股票的龙虎榜净买额",
    "south": "缺少同日南向资金净买额，不能用个股或北向数据代证",
    "market": "缺少当日全行业主力合计，不能用个股或行业榜单代证",
    "sector": "无该行业同日独立资金记录，或来源存在冲突",
    "operating": "经营现金须与同一报告期的累计经营现金净额核对",
    "subject": "主体或资金口径不匹配，不能以个股主力净额代证",
    "board": "仅能核对所属行业同日主力净额，缺少该行业或时段的独立证据",
    "calendar": "日期或交易日范围超出可核实窗口",
    "missing": "对应交易日缺少该口径净额或存在冲突",
    "direction": "净额实际方向与表述不符",
    "amount": "金额、符号或单位与原始净额不符",
    "trend": "收窄、扩大或反转与相邻日净额不符",
    "count": "指定区间的同向交易日数不符",
    "ambiguous": "未能确定资金口径、日期或累计范围",
}
_LABEL = {"main_net": "主力", "big_net": "大单", "huge_net": "超大单",
          "small_net": "小单", "mid_net": "中单", "board": "所属行业", "other": "其他主体",
          "lhb": "龙虎榜", "south": "南向资金", "market": "全行业", "sector": "榜单行业", "operating": "经营现金"}
_PERIODS = ("当日", "此前", "指定日", "逐日", "累计", "天数") + tuple(
    f"{n}日{mode}" for n in range(2, 11) for mode in ("逐日", "累计"))
_DIRECTIONS = ("净流入", "净流出", "净额")
CLAIMS = frozenset(a + b + c for a in _LABEL.values() for b in _PERIODS for c in _DIRECTIONS)


_EXTERNAL = ("board", "market", "sector", "lhb", "south")


def signed_amount(value, *, scale=100000000, unit="亿"):
    """原始值为元。与核验共用四舍五入规则，零值不赋方向，微小净额保留原值。"""
    if not _valid(value) or abs(value) > 10**16:
        return "缺"
    if value == 0:
        return "0元"
    amount = Decimal(str(value))
    shown = (amount / scale).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{shown:+f}{unit}" if shown else f"{amount:+f}元"


def _valid(value):
    return type(value) in (float, int) and math.isfinite(value)


def _iso(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class Claim:
    subject: str
    end: int
    n: int
    period: str
    sign: int
    count: int | None = None
    source: str = ""

    def problem(self, code):
        period = f"{self.n}日{self.period}" if self.period in ("逐日", "累计") and 2 <= self.n <= 10 else self.period
        label = _LABEL[self.subject] + period + _DIRECTIONS[0 if self.sign > 0 else 1 if self.sign else 2]
        return {"code": code, "claim": label, "reason": REASONS[code]}


_SUBJECT = re.compile(r"个股|本股|该股|板块|行业|北向|南向|两市|全市场|外资|散户|机构|超大单|大单|中单|小单")
_KINDS = {v: k for k, v in _LABEL.items()}
_DIRECTION = re.compile(r"净?(?:流入|流出|买入|卖出)|净额|净流量")
_CUM = re.compile(r"累[计积]|合计|总计|总额|共计|共净|净流[入出]总")
_DATE = re.compile(r"(?:(\d{4})[-年/.])?(\d{1,2})[-月/.](\d{1,2})(?:日)?(?![\d亿万元%])")
_N = r"[0-9零一二两三四五六七八九十多几]+"
_COUNT = re.compile(rf"({_N})个?(?:交易)?[日天](?!均线|均价)")
_STREAK = re.compile(r"连续|一直|接连|连着|连日|持续(?!性待)|连[续涨跌]?\d+日|均(?:为|在)?$|每天|每日|逐日|都在?$|全都|全部|均呈|不间断")
_IGNORE = re.compile(r"^如(?=资金|主力|个股|后续|未来|连续)|若(?!干)|假如|如果|一旦|能否|是否|可能|未来|后续|需关注|警惕|防范|未见|未能|未形成|未连续|未持续|没有|并非|并不|不再|尚未|无法确认|不能证明|无法证明|难以确认|缺乏|缺少|未获证实")
_MONEY = re.compile(r"([+\-]?)(\d+(?:\.\d+)?)(亿|万|千|百)?元?(?![\d.%日天])")
_UNITS = {"亿": 100000000, "万": 10000, "千": 1000, "百": 100, None: 1}
_PRIOR = re.compile(r"此前|之前|昨日|昨天|上一交易日|前一交易日|前期")
_TODAY = re.compile(r"今日|今天|当日|本日|截至目前|截至当前|当下")


def _count(s):
    if s.isdigit():
        return int(s) if len(s) < 3 else 0
    return "零一二三四五六七八九十".find(s.replace("两", "二"))


def _reported(result, money, sign):
    prefix, number, unit = money.groups()
    reported = float(Decimal(number) * _UNITS[unit])
    if prefix == "-" or (not prefix and sign < 0):
        reported = -reported
    if abs(reported) <= 1e15:
        result["reported_amount"] = reported


def _money_matches(match, actual, sign):
    prefix, text, unit = match.groups()
    if (prefix == "-" and actual >= 0) or (prefix == "+" and actual <= 0):
        return False
    if not prefix and not sign and actual < 0:
        return False
    try:
        amount = Decimal(text)
        converted = abs(Decimal(str(actual))) / _UNITS[unit]
        return converted.quantize(amount, rounding=ROUND_HALF_UP) == amount
    except InvalidOperation:
        return False


def _subject(prefix, previous):
    tokens = list(_SUBJECT.finditer(prefix))
    if not tokens:
        return "main_net" if "主力" in prefix or not previous else previous.subject
    token = tokens[-1][0]
    if token in ("个股", "本股", "该股"):
        return "main_net"
    if token in ("板块", "行业"):
        return "board"
    if token in _KINDS:
        if len(tokens) > 1 and tokens[-2][0] in ("板块", "行业", "北向", "南向"):
            return "other"
        return _KINDS[token]
    return "other"


class Evidence:
    def __init__(self, stock):
        summary = stock.get("flow_summary") or {}
        rows = stock.get("fund_flow") or []
        self.symbol = stock.get("symbol")
        self.sources = flow_sources.catalog(stock)
        self.industry = flow_sources.base_name(stock.get("industry") or (stock.get("board_today") or {}).get("name"))
        self.stock_name = flow_sources.canonical(stock.get("name"))
        self.rows = {}
        for row in rows:
            d = row.get("date")
            if not _iso(d):
                continue
            foreign = any(row.get(k) not in (None, "", stock.get("symbol")) for k in ("symbol", "code"))
            self.rows[d] = {} if d in self.rows or foreign else row
        end = stock.get("evidence_day") or summary.get("end") or max(self.rows, default="")
        dates = summary.get("calendar") or []
        # 旧快照仅在原采集器明确记录完整连续窗口时恢复该窗口。
        if (not dates and summary.get("continuous") is True and len(self.rows) == summary.get("days")
                and summary.get("start") == min(self.rows, default="")):
            dates = sorted(self.rows)
        if not dates:
            dates = [end]
        self.days = dates if (all(_iso(d) for d in dates) and dates == sorted(set(dates))
                              and dates[-1] == end and len(dates) <= 5) else []

    def values(self, claim):
        start = claim.end - claim.n + 1
        if claim.n < 1 or start < 0 or claim.end >= len(self.days):
            return []
        return [self.rows.get(d, {}).get(claim.subject) for d in self.days[start:claim.end + 1]]

    def _verify(self, claim, money, text):
        if claim.subject == "other":
            return "subject"
        if claim.subject in _EXTERNAL:
            source = self.sources.get(claim.source)
            if (not self.days or claim.n != 1 or not source
                    or (claim.subject != "lhb" and (claim.end != len(self.days)-1 or source["day"] != self.days[-1]))):
                return claim.subject
            values = [source["value"]]
        else:
            values = self.values(claim)
        if not values:
            return "calendar"
        if not all(map(_valid, values)):
            return "missing"
        total = sum(values)
        if claim.count is not None:
            if money or not claim.sign:
                return "ambiguous"
            return None if sum(v * claim.sign > 0 for v in values) == claim.count else "count"
        compared = [total] if claim.period == "累计" else values
        if claim.sign and any(v * claim.sign <= 0 for v in compared):
            return "direction"
        if "日均" in text:
            amounts = [total / len(values)]
        else:
            amounts = values if re.search("每日|每天|逐日|均为?净", text) else [total]
        if money and any(not _money_matches(money, x, claim.sign) for x in amounts):
            return "amount"
        movement = re.search(r"收窄|缩小|减少|减弱|放缓|扩大|增大|增加|加剧|加速|转为|转向|反转|扭转", text)
        if movement and not re.search(r"未|没有|尚无|不代表|等待|有望|可能|信号", text):
            if claim.subject in _EXTERNAL:
                return claim.subject
            pair = self.values(Claim(claim.subject, claim.end, 2, "逐日", claim.sign))
            if len(pair) < 2 or not all(map(_valid, pair)):
                return "missing"
            a, b = pair
            if movement[0] in ("转为", "转向", "反转", "扭转"):
                if a * b >= 0:
                    return "trend"
            elif a * b <= 0 or (abs(b) >= abs(a) if movement[0] in (
                    "收窄", "缩小", "减少", "减弱", "放缓") else abs(b) <= abs(a)):
                return "trend"
        return None

    def _diagnosis(self, claim, code, money, dates, text):
        """只返回已识别的日历键、金额和枚举。数字无法确定口径时省略。"""
        result = claim.problem(code)
        if 1 <= claim.n <= 99:
            result["days"] = claim.n
        if 0 <= claim.end < len(self.days):
            result["end_date"] = self.days[claim.end]
        elif dates:
            year, month, day = dates[-1].groups()
            if year:
                explicit = f"{year}-{int(month):02}-{int(day):02}"
                if _iso(explicit):
                    result["end_date"] = explicit
        if money:
            _reported(result, money, claim.sign)
        if code not in ("direction", "amount", "trend"):
            return result
        values = [self.sources[claim.source]["value"]] if claim.source else self.values(claim)
        actual = sum(values)
        if code == "direction" and claim.period == "逐日":
            # 合计可能与逐日断言同向，展示第一条冲突的原始日数据。
            offset = next(i for i, v in enumerate(values) if v * claim.sign <= 0)
            actual = values[offset]
            result["conflict_date"] = self.days[claim.end - claim.n + 1 + offset]
        elif code == "amount" and "日均" in text:
            actual /= len(values)
        elif code == "amount" and re.search("每日|每天|逐日|均为?净", text):
            offset = next(i for i, v in enumerate(values) if not _money_matches(money, v, claim.sign))
            actual = values[offset]
            result["conflict_date"] = self.days[claim.end - claim.n + 1 + offset]
        if _valid(actual) and abs(actual) <= 1e15:
            result["actual_amount"] = actual
        return result

    def _index(self, token):
        if not self.days:
            return -1
        year, month, day = token.groups()
        hits = [i for i, d in enumerate(self.days)
                if (not year or d[:4] == year) and d[5:] == f"{int(month):02}-{int(day):02}"]
        return hits[0] if len(hits) == 1 else -1

    def _source(self, prefix, last):
        """按明确的文字主体分派，未见证据也不能依金额切换主体。"""
        mentions = list(_SUBJECT.finditer(prefix))
        if re.search("其他公司|其他个股|其他股票", prefix):
            return "other", ""
        if mentions and mentions[-1][0] in ("个股", "该股", "本股"):
            return "main_net", ""
        if "龙虎榜" in prefix:
            return "lhb", ""
        if re.search("南向|港股通", prefix):
            return "south", "southbound"
        if re.search("全行业(?:中|内)", prefix):
            # 范围限定词后的主体必须能按完整行业名称独立识别。
            specific = re.split("全行业(?:中|内)", prefix)[-1]
            if not any(row["name"] and specific.startswith((row["name"], flow_sources.base_name(row["name"])))
                       for row in self.sources.values()):
                return "other", ""
            prefix = specific
        if re.search("全行业|全部行业|所有行业|各行业合计", prefix):
            return "market", "market_net"
        if re.search("全市场|外资|北向|南向|两市|机构|散户", prefix):
            return "other", ""
        if self.stock_name and self.stock_name in prefix:
            return _subject(prefix.replace(self.stock_name, "本股"), last), ""
        # 只按完整行业名匹配。省略罗马数字的名称需要唯一可确认的对应项。
        matches = {}
        for key, row in self.sources.items():
            name = row["name"]
            if not name:
                continue
            for alias in (name, flow_sources.base_name(name)):
                if not alias or alias not in prefix:
                    continue
                lead, _, tail = prefix.rpartition(alias)
                if tail and not re.match(r"板块|行业|所属行业|主力|资金|当日|今日|今天|昨日|近|连续|合计|累计|已|的|净|为|:|」|】|[0-9]", tail):
                    continue
                if lead and re.search(r"[A-Za-z\u4e00-\u9fff]$", lead) and not re.search(
                        r"所属|行业|板块|其中|当日|今日|本日|昨日|当天|今天|为|截至|日|受益于|来自|看|同步|而|与|及|但|和|是|中|的$", lead):
                    continue
                matches.setdefault(name, []).append(key)
                break
        if len(matches) > 1:
            return "other", ""
        if matches:
            keys = next(iter(matches.values()))
            if re.search("超大单|大单|小单|中单", prefix):
                return "other", ""
            if "industry_net" in keys:
                return "board", "industry_net"
            return "sector", keys[0]
        if self.industry and self.industry in prefix:
            return "board", ""
        subject = _subject(prefix, last)
        if subject == "board":
            lead = prefix[:mentions[0].start()] if mentions else ""
            if lead and not re.search(r"所属|所在|对应|本|该|同|近期|今日|当日|日|天|个股|[0-9]$", lead):
                return "other", ""
            return "board", "industry_net"
        if subject == "main_net" and not mentions:
            # 无法识别的“某行业名称 + 主力”不能回退到个股，哪怕金额恰巧相同。
            named = re.match(r"^([A-Za-z\u4e00-\u9fff]{2,16}?)(?:主力|资金)", prefix)
            if named and not re.search(
                    "今日|当日|今天|昨日|此前|明日|昨天|当下|近期|最近|连续|持续|已核实|截至|目前|当期|"
                    "累计|合计|本次|前期|之前|过去|近|显示|相比|虽然|尽管|然而|但|短期|前一|本日|同日|"
                    "与此同时|其中|受益|反观|当前|上个|交易日|前天|当时|可见|留意|观察|资金|大幅|主力",
                    named[1]):
                return "other", ""
        if last and not mentions and "主力" not in prefix:
            return last.subject, last.source
        return subject, ""

    def _operating(self, text):
        """财务报表按报告期核对，绝不使用交易日主力资金或榜单资金。"""
        direction = _DIRECTION.search(text)
        sign = 0
        if direction:
            sign = 1 if direction[0].endswith("入") else -1 if direction[0].endswith("出") else 0
        money = _amount(text, anywhere=True) or next(
            (m for m in _MONEY.finditer(text) if m[0].endswith(("亿", "元", "万"))), None)
        if not sign and re.search("为负|负值|仍负|仍为负", text):
            sign = -1
        if not sign and re.search("为正|正值|仍正|仍为正", text):
            sign = 1
        if not money and not sign and not re.search("转正|转负|连续|扩大|收窄", text):
            return None
        claim = Claim("operating", -1, 0, "累计", sign)
        options = [row for row in self.sources.values() if row["subject"] == "累计经营现金"]
        explicit = re.search(r"(\d{4})[年./-](\d{1,2})[月./-](\d{1,2})日?", text)
        period = None
        if explicit:
            year, month, day = map(int, explicit.groups())
            period = f"{year:04}-{month:02}-{day:02}"
            options = [r for r in options if r["day"] == period]
        else:
            year = re.search(r"(20\d{2})(?:年|Q)", text)
            suffix = next((v for pattern, v in (
                ("前三季|三季报|Q3", "09-30"), ("中报|半年报|上半年|Q2", "06-30"),
                ("一季报|一季度|Q1", "03-31"), ("年报|全年|Q4", "12-31")
            ) if re.search(pattern, text)), None)
            if year:
                options = [r for r in options if r["day"].startswith(year[1])]
            if suffix:
                options = [r for r in options if r["day"].endswith(suffix)]
            if year and suffix:
                period = year[1] + "-" + suffix
        problem = claim.problem("operating")
        if _iso(period):
            problem["end_date"] = period
        if money:
            _reported(problem, money, sign)
        if (len(options) != 1 or re.search(
                r"单季|(?<!前)(?:二|三|四|[234])季度(?!累计)|今日|昨日|当日|本周|连续|扩大|收窄|转正|转负|同比|环比|近\d+日", text)):
            return problem
        row = options[0]
        amount = row["value"]
        if sign and sign * amount <= 0:
            problem = claim.problem("direction")
        elif money and not _money_matches(money, amount, sign):
            problem = claim.problem("amount")
        elif not money and re.search(r"(?:净额|流出|流入)为?[+-]?\d", text):
            problem = claim.problem("ambiguous")
        else:
            return None
        problem.update(end_date=row["day"], actual_amount=amount)
        if money:
            _reported(problem, money, sign)
        return problem

    def _parse(self, text, last, reversal):
        direction = _DIRECTION.search(text)
        cumulative = _CUM.search(text)
        if not direction and not (last and cumulative and _amount(text[cumulative.end():])):
            return None
        if direction and direction[0] in ("买入", "卖出") and not re.search(
                r"(?:资金|主力|大单)(?:连续|持续)?(?:\d+日)?$", text[:direction.start()]):
            return None
        if direction:
            before, after = text[:direction.start()], text[direction.end():]
            if not direction[0].startswith("净") and not (
                last or re.search("资金|主力|大单|中单|小单|北向|南向|外资", before)
            ):
                return None
            sign = 1 if direction[0].endswith("入") else -1 if direction[0].endswith("出") else 0
        else:
            before, after = text[:cumulative.end()], text[cumulative.end():]
            sign = last.sign
        if re.search("未核实|未确认|不能确认|无法核实", before) or _IGNORE.search(before) or re.match(
                r"(?:持续性)?(?:待验证|待观察|待核实|待确认|的话|则需|尚待|并不连续|尚未获证实)", after):
            return None
        if not before and re.match(r"^(?:主要)?来自(?:个股)?主力(?:资金)?$", after):
            before = "个股主力"
        subject, source = self._source(before, last)
        codes = re.findall(r"(?<![0-9.])(?:[03689]\d{5})(?![0-9.亿元万])", before)
        if any(code != self.symbol for code in codes):
            subject, source = "other", ""
        latest = len(self.days) - 1
        day_marks = list(_DATE.finditer(before))
        end, period = latest, "当日"
        if day_marks:
            end, period = self._index(day_marks[-1]), "指定日"
        elif re.search("前天|前日|前一日之前", before):
            end, period = latest - 2, "此前"
        elif (_PRIOR.search(before) and not _TODAY.search(before)) or reversal:
            end, period = latest - 1, "此前"
        if subject == "lhb":
            if day_marks:
                year, month, day = day_marks[-1].groups()
                candidates = [k for k, v in self.sources.items() if v["subject"] == "龙虎榜"
                              and v["day"][5:] == f"{int(month):02}-{int(day):02}"
                              and (not year or v["day"][:4] == year)]
                source = candidates[0] if len(candidates) == 1 else ""
            elif not source or _TODAY.search(before) or _PRIOR.search(before):
                source = "lhb_" + self.days[end].replace("-", "") if 0 <= end < len(self.days) else ""
        tail = re.match(rf"(?:时间)?(?:已达?|达)?(?:连续|持续|连着)?(?:了|达)?(?:{_N}个?(?:交易)?[日天])?", after)[0]
        scope = _DATE.sub("", before) + tail
        spans = list(_COUNT.finditer(scope))
        streak = _STREAK.search(scope) or re.match("具有持续性|持续性强|仍在持续|持续性明显", after)
        if re.search("连续.{0,3}(?:下跌|上涨|回落|走弱|跌破|反弹)", scope):
            streak, spans = False, []
        n = _count(spans[-1][1]) if spans else 1
        if len(day_marks) > 1:
            start = self._index(day_marks[0])
            n = end - start + 1 if start >= 0 else 0
        count = None
        if (last and last.n > 1 and len(spans) == 1 and not streak and not cumulative
                and re.fullmatch(rf"(?:其中)?(?:仅有|仅|有|共)?{_N}(?:个)?(?:交易)?[日天]", before)):
            count, n, period, end = n, last.n, "天数", last.end
        elif len(spans) == 2 and not streak and not cumulative:
            count, n, period = n, _count(spans[0][1]), "天数"
        elif cumulative and not streak and not (subject in _EXTERNAL and not spans):
            period = "累计"
            if n == 1 and not spans and not day_marks and not _TODAY.search(scope):
                if last and last.subject == subject:
                    n, end = last.n, last.end
                else:
                    n = 0
        elif streak:
            period = "逐日"
            if not spans and len(day_marks) <= 1:
                n = 2
            if n < 2:
                n = 0
        elif n > 1:
            period = "累计"
        claim = Claim(subject, end, n, period, sign, count, source)
        money = _amount(after[len(tail):])
        if not money and direction:
            money = _amount(re.sub(r"(?:个股)?(?:主力资金|主力|资金)$", "", before), anywhere=True)
        if day_marks and ((re.search("昨日|昨天|上一交易日", before) and end != latest - 1)
                          or (re.search("今日|今天|本日", before) and end != latest)):
            return claim, self._diagnosis(claim, "ambiguous", money, day_marks, text)
        if not money and re.match(r"(?:为|约|共|达|近|逾|:)*[+-]?\d+", after[len(tail):]):
            return claim, self._diagnosis(claim, "ambiguous", None, day_marks, text)
        if not money and not sign and not cumulative and not re.search(r"扩大|收窄|缩小", text):
            return None
        comparison = text if n <= 1 or re.search("每日|每天|逐日|日均|均为?净", text) else after
        code = self._verify(claim, money, comparison)
        return claim, self._diagnosis(claim, code, money, day_marks, comparison) if code else None

    def _series(self, last, parts, index):
        """逐日列举的数字必须与前一条断言的主体、起止交易日及数目一致。"""
        dates, head = re.split("分别为?", parts[index], maxsplit=1)
        marks = list(_DATE.finditer(dates))
        if len(marks) != 2 or not last or last.subject in _EXTERNAL:
            return [Claim("other", -1, 0, "逐日", 0).problem("ambiguous")]
        first, end = map(self._index, marks)
        raw = [head]
        for part in parts[index+1:index+7]:
            if not _MONEY.fullmatch(part):
                break
            raw.append(part)
        if first < 0 or end < first or end != last.end or end-first+1 != len(raw) or len(raw) != last.n:
            return [self._diagnosis(last, "calendar", None, marks, "")]
        errors = []
        for offset, item in enumerate(raw):
            claim = Claim(last.subject, first+offset, 1, "指定日", 0)
            amount = _amount(item, anywhere=True)
            code = self._verify(claim, amount, "") if amount else "ambiguous"
            if code:
                errors.append(self._diagnosis(claim, code, amount, [], ""))
        return errors

    def _separate_claims(self, parts):
        """识别分句内的主体切换和金额后的解读。保留前置条件的作用范围。"""
        targets = "个股|本股|该股|超大单|大单|中单|小单|全行业|所属行业"
        if self.stock_name:
            targets += "|" + re.escape(self.stock_name)
        boundary = re.compile(
            rf"(?:背景下|承压下|环境下|之际)(?=(?:昨日|今日|当日|此前)?(?:{targets}))"
            rf"|(?<=[元亿万])(?:说明|表明|显示|意味着)?(?=净流[入出]|(?:{targets}).*?净流[入出])"
        )
        for part in parts:
            start = 0
            for match in boundary.finditer(part):
                first = part[start:match.end()]
                if not first or _IGNORE.search(first):
                    continue
                yield first
                start = match.end()
            yield part[start:]

    def check(self, sentence):
        text = unicodedata.normalize("NFKC", sentence).replace("−", "-")
        text = re.sub(r"\s+", "", text)
        if len(text) > 4096 or re.search(r"[0-9]{32}", text):
            return [Claim("other", 0, 1, "当日", 0).problem("ambiguous")] if _DIRECTION.search(text) else []
        text = re.sub(r"净(?:流入额|流入|额|流量)(?:连续|持续)?(?:为|是)?([正负])",
                      lambda m: ("连续" if re.search("连续|持续", m[0]) else "")
                      + ("净流入" if m[1] == "正" else "净流出"), text)
        text = re.sub(r"(?<=主力)已?连(入|出)(?=\d|[一二三四五])", r"连续净流\1", text)
        text = re.sub(r"\(([+\-]?\d+(?:\.\d+)?(?:亿元?|万元?|元))\)", r"\1", text)
        text = re.sub(r"((?:截至|截止)(?:[0-9年/月.\-日]+|昨日|今天|今日)),", r"\1", text)
        text = re.sub(r"\(((?:20\d\d)[-年/]\d\d?[-月/]\d\d?日?)\)", r"\1", text)
        text = re.sub(r"((?:20\d\d[-年/])?\d\d?[-月/]\d\d?日?),", r"\1", text)
        text = re.sub(r"(?<=\d),(?=\d{3}(?:[,亿万元.]|$))", "", text)
        text = re.sub(r"(流入|流出|买入|卖出)(?:之)?后(?=今|转|当日)", r"\1后,", text)
        # 同一报价中的分单常按“超大单 -0.13 亿元、大单 -1.60 亿元”列举。
        text = text.replace("主力净额main_net_yuan", "main_net_yuan").replace("净买额", "净额")
        text = re.sub(r"(南向资金|港股通)(?=[+-]\d)", r"\1净额", text)
        text = re.sub(r"main_net_yuan(?:为|=|:)?([+-]?\d+(?:\.\d+)?)(?![\d.元亿万])",
                      r"主力净额\1元", text)
        text = re.sub(r"(超大单|大单|中单|小单|主力资金|主力)(?=(?:为|:|=)?[+\-]?\d+(?:\.\d+)?[亿万元])",
                      r"\1净额", text)
        text = re.sub(r"(?<=[元亿万)])(?=超大单|大单|小单|中单|个股|主力)(?!主力净流[入出](?:相比|相较))", ",", text)
        text = re.sub(r"(流入|流出|买入|卖出)(?=转为|转向|转成)", r"\1后,", text)
        text = re.sub(r"(全行业(?:板块)?(?:主力)?(?:资金)?(?:合计|总计))(?=[为:=+\-0-9])", r"\1净额", text)
        text = re.sub(r"(?<=[元亿万])(?:而|与|及|并且|且|同时|和|其中|随后)(?=[A-Za-z\u4e00-\u9fff])", ",", text)
        text = re.sub(r"(?<=流[入出])(?:而|且|同时)(?=[A-Za-z\u4e00-\u9fff])", ",", text)
        text = re.sub(r"(?<=为[正负])(?:而|且|同时)", ",", text)
        for row in self.sources.values():
            name = row["name"]
            if name and name in text:
                text = re.sub(rf"({re.escape(name)}(?:板块|行业)?)(?=[+-]\d+(?:\.\d+)?[亿万元])", r"\1主力净额", text)
        problems = []
        for line in re.split(r"[。！？;!?]", text):
            last = window = None
            report = ""
            parts = re.split(r"[,、()]|但是?|然而|不过|(?:而|并且|且|同时|以及|与)(?=今|当日|主力|个股|大单|超大单|小单|中单|行业|板块|累计|净流|南向|龙虎榜|连续|港股通)", line)
            parts = list(self._separate_claims(parts))
            for i, part in enumerate(parts):
                next_part = parts[i+1] if i+1 < len(parts) else ""
                reversal = bool(part.endswith("后") and re.search("转为|转向|反转|扭转", next_part))
                if "分别" in part and ("至" in part or "到" in part) and re.search("[亿万元]", part):
                    problems.extend(self._series(last, parts, i))
                    continue
                fiscal = re.search(r"20\d{2}(?:Q[1-4]|年(?:前三季|三季报|中报|上半年|一季报|年报))", part)
                if fiscal:
                    report = fiscal[0]
                if re.search("经营(?:活动)?(?:产生的?)?现金", part):
                    if report and not re.search("20[0-9]{2}|三季报|上半年|前三季", part):
                        part = report + part
                    issue = self._operating(part)
                    if issue:
                        problems.append(issue)
                    last = None
                    continue
                # 跨主体并列仅继承前一句的主力口径。必须是紧邻个股称谓的带符号金额。
                if last and last.subject in ("board", "sector", "market", "main_net"):
                    part = re.sub(r"^(个股|本股|该股)(?=[:为]?[+-]\d+(?:\.\d+)?(?:亿|万|千|百)元?)",
                                  r"\1主力净额", part)
                context = window if window and re.match(r"^(?:合计|累计|总计)", part) else last
                result = self._parse(part, context, reversal)
                if result is not None:
                    last, problem = result
                    if last.n > 1:
                        window = last
                    if problem:
                        problems.append(problem)
        return problems


def _amount(text, anywhere=False):
    search = _MONEY.finditer(text)
    for m in search:
        if not m[0].endswith(("亿", "万", "元", "千", "百")):
            continue
        if (anywhere and m.end() == len(text)) or (not anywhere and re.fullmatch(r"[为至达约共计合总额近累计净:=()有人民币超过左右金规模式逾]*", text[:m.start()])):
            return m
    return None


def facts(stock):
    evidence = Evidence(stock)
    if not evidence.days:
        return "缺少报价日可核实的个股主力净额，无法确认连续方向。"
    day = evidence.days[-1]
    rows = [evidence.rows.get(d, {}).get("main_net") for d in evidence.days]
    if not _valid(rows[-1]):
        return "个股主力净额缺失，无法确认连续方向。"

    def run(items):
        count = 0
        for value in reversed(items):
            if not _valid(value) or value * items[-1] <= 0:
                break
            count += 1
        return count

    n = run(rows)
    text = f"{day} 个股主力净额 {signed_amount(rows[-1], scale=10000, unit='万元')}"
    if n >= 2:
        text += f"，截至该日可核实连续 {n} 日净流{'入' if rows[-1] > 0 else '出'}"
        text += f"，这 {n} 日合计 {signed_amount(sum(rows[-n:]), unit='亿元')}"
    else:
        text += "，截至该日未核实连续同向资金"
        prior = run(rows[:-1])
        if prior >= 2:
            text += f"。此前连续 {prior} 日净流{'入' if rows[-2] > 0 else '出'}"
    return text + "。"


def instructions(stock):
    return facts(stock) + (
        "个股主力只按逐日净额说明，写清截止交易日。累计净额和同向天数都不表示每天同向。"
        "行业须注明完整名称，全行业合计与所属行业分开。经营现金净额属于财报，注明报告期和累计口径。"
        "流出金额用正的绝对值，带符号的净额用负值。今日额与连续段合计分开写。"
        "缺日、零额或方向改变不能延续连续段。不得用个股代证板块或用主力代证大单、北向等其他口径。"
    )
