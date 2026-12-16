"""合成上海行情，全部在临时库验证。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from stock_monitor import quotes, scanner, scheduler, tape, tape_rules as rules
from stock_monitor.datasource import alternate, history, listings, local

CODE = "600001"
START = datetime(2026, 12, 15, 10, 0, 12, tzinfo=local.CN)
DAY = START.date().isoformat()


def feed(when=START, amount=25e6, source="腾讯", **kwargs):
    row = dict(f12=CODE, f14="示例", f100="零售", f2=10., f3=0., f15=10.1, f16=9.9,
               f18=10., f5=amount / 1000, f6=amount, f124=int(when.timestamp()))
    return dict(date=when.date().isoformat(), source=source, requested=1, fetched="10:00",
                rows=[{**row, **kwargs}])


@pytest.fixture
def replay(tmp_db, monkeypatch):
    dates = [(START - timedelta(days=i)).date().isoformat() for i in range(55, -1, -1)
             if (START - timedelta(days=i)).weekday() < 5]
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: dates)
    monkeypatch.setattr(rules, "daily_context", lambda _: {
        CODE: dict(daily_base=50e6, heat="近期新热", prior_high=11, prior_close=10, prior_dry=True)})
    monkeypatch.setattr(tape, "_now", lambda: START)

    def run(when=START, amount=25e6, **kw):
        monkeypatch.setattr(tape, "_now", lambda: when)
        return tape.tick(fetch=lambda: feed(when, amount, **kw))
    return run


def seed(run, n=20, delta=1e6):
    for day in tape.trading_days.trade_dates()[-n-1:-1]:
        then = START.replace(year=int(day[:4]), month=int(day[5:7]), day=int(day[-2:]))
        for i in range(5):
            assert run(then + timedelta(minutes=5*i), 10e6 + i*delta)["state"] == "warming"


def test_time_baseline_and_lifecycle(replay):
    seed(replay)
    replay(START, 20e6)
    now = START + timedelta(minutes=5)
    assert replay(now, 24e6)["state"] == "ready"
    e = next(e for e in tape.latest()["events"] if e["kind"] == "burst")
    assert e["stage"] == "watch" and e["ratio"] == 4 and e["cum_ratio"] == pytest.approx(24/11)
    replay(now + timedelta(minutes=5), 28e6)
    assert {x["stage"] for x in tape.events() if x["episode"] == e["episode"]} == {"watch", "confirmed"}
    replay(now + timedelta(minutes=10), 29e6)
    assert not tape.latest()["events"]
    replay(now + timedelta(minutes=15), 33e6)
    items = [x for x in tape.events() if x["kind"] == "burst"]
    assert [x["stage"] for x in items] == ["watch", "invalid", "confirmed", "watch"]
    assert len({x["event_id"] for x in items}) == 4 and items[0]["episode"] != e["episode"]
    assert len(tape.history(CODE, DAY)) == 5


def test_three_complete_intervals(replay):
    seed(replay)
    replay(START, 4e6)
    for i in (1, 2, 3):
        replay(START + timedelta(minutes=i*5), 4e6 + i*300000)
        assert bool(tape.latest()["events"]) == (i == 3)
    assert tape.events()[0]["kind"] == "dry"


@pytest.mark.parametrize(("count", "delta"), [(19, 1e6), (20, 9000)])
def test_small_or_partial_history_never_triggers(replay, count, delta):
    seed(replay, count, delta)
    replay(START, 20e6)
    replay(START + timedelta(minutes=5), 40e6)
    assert not tape.events() and tape.latest()["market"][CODE]["ratio"] is None


@pytest.mark.parametrize(("offset", "source"), [(10, "腾讯"), (5, "新浪")])
def test_gaps_and_switches(replay, offset, source):
    replay()
    replay(START + timedelta(minutes=offset), 28e6, source=source)
    assert tape.history(CODE, DAY)[-1]["delta"] is None


def test_mid_interval_switch_back(replay):
    replay()
    replay(START + timedelta(minutes=1), 26e6, source="东财")
    replay(START + timedelta(minutes=5), 29e6)
    assert tape.history(CODE, DAY)[-1]["delta"] is None


def test_stale_pause_recovery_duplicate_and_rollover(replay, monkeypatch):
    assert replay(amount=120e6, f5=None)["changes"] == 1
    assert tape.latest_snapshot()["rows"][0]["f6"] == 120e6
    assert tape.events()[0]["daily_ratio"] == 2.4 and tape.events()[0]["ratio"] is None
    assert "跳过" in tape.tick(fetch=lambda: pytest.fail("重复采样"))["message"]
    assert replay(START + timedelta(minutes=1), 130e6, f5=None)["changes"] == 1
    assert replay(START + timedelta(minutes=2), 135e6)["deduplicated"] == 1
    assert replay(START + timedelta(minutes=3), 80e6)["state"] == "error"
    assert tape.latest()["events"] == []
    assert tape.health()["last_success"] == "2026-12-15 10:02:12"
    assert replay(START + timedelta(minutes=4), 140e6)["state"] == "warming"
    assert [x["stage"] for x in tape.events()] == ["watch", "expired", "confirmed", "watch"]
    monkeypatch.setattr(tape, "_now", lambda: START + timedelta(minutes=8))
    assert tape.latest()["state"] == "stale" and not tape.latest()["events"]


@pytest.mark.parametrize("kw", [dict(f5=0), dict(f5=100), dict(halted=True), dict(f6=0),
                                dict(f124=int(START.timestamp())-101), dict(f124=int(START.timestamp())+5),
                                dict(f15=9), dict(f3=3), dict(volume_unit="股"), dict(f14="")])
def test_bad_quotes(replay, kw):
    assert replay(amount=110e6, **kw)["state"] == "error"
    assert not tape.events()


def test_dedup_workers_and_read_only(replay):
    assert tape.latest()["state"] == "empty" and not tape._path().exists()
    calls = []

    def sample(_):
        return tape.tick(fetch=lambda: calls.append(1) or feed())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(sample, range(6)))
    assert calls == [1] and len(tape.history(CODE, DAY)) == 1


@pytest.mark.parametrize(("h", "m"), [(9, 19), (11, 31), (12, 30), (14, 58), (15, 1)])
def test_closed_session_no_network(replay, h, m):
    assert tape.tick(now=START.replace(hour=h, minute=m), fetch=lambda: pytest.fail())["state"] == "empty"


def test_calendar_unconfirmed(replay, monkeypatch):
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: ())
    assert tape.tick(fetch=lambda: pytest.fail())["state"] == "empty"


def test_auction_lunch_and_close(replay, monkeypatch):
    from stock_monitor import radar
    saved = []
    monkeypatch.setattr(radar, "capture_members", saved.append)
    replay(START.replace(hour=9, minute=25), 2e6)
    replay(START.replace(hour=9, minute=30), 4e6)
    replay(START.replace(hour=11, minute=30), 22e6)
    replay(START.replace(hour=13), 23e6)
    end = START.replace(hour=14, minute=57, second=0)
    replay(end + timedelta(seconds=12), 80e6, f124=int(end.timestamp()))
    replay(START.replace(hour=15), 88e6)
    assert [x["delta"] for x in tape.history(CODE, DAY)] == [2e6, None, None, None, None, 8e6]
    assert len(saved) == 1 and not tape.events()


def test_scanner_and_quotes():
    raw = feed()
    row = raw["rows"][0]
    result = scanner.market_scan(raw)
    assert result["matched"] is None
    assert all(not s["evaluable"] and s["hits"] is None and "量比" in s["missing_fields"]
               for s in result["styles"])
    row.update(f62=100, f10=2, f8=5)
    result = scanner.market_scan(raw)
    assert [s["hits"] for s in result["styles"]] == [0, None, None]
    q = quotes._quote(dict(price=10, amount=1e6, volume=1000, prev_close=10, low=9, high=11), "东财", START)
    assert q["volume"] == 1000 and q["amount"] == 1e6 and q["prev_close"] == 10


def test_alt_keeps_amount_without_volume(monkeypatch):
    raw = dict(price=10, high=11, low=9, prev_close=10, name="示例", amount=5e6,
               quote_time=int(START.timestamp()))
    monkeypatch.setattr(alternate, "batch", lambda symbols, _: dict.fromkeys(symbols, raw))
    monkeypatch.setattr(alternate, "reference", lambda _: {})
    monkeypatch.setattr(alternate, "returns", lambda *_: None)
    monkeypatch.setattr(alternate, "fresh", lambda *_: True)
    q = alternate.market([CODE], "新浪")["rows"][0]
    assert q["f5"] is None and q["f6"] == 5e6 and q["f18"] == 10


def test_job_registration_and_only_success_sync(tmp_db, monkeypatch):
    from apscheduler.schedulers.background import BackgroundScheduler
    from stock_monitor import radar
    from stock_monitor.review import signals
    sched = BackgroundScheduler(timezone="Asia/Shanghai")
    scheduler.install_v3_jobs(sched)
    assert {j.id for j in sched.get_jobs()} == {"tape_v3", "intel_v3", "radar_start_v3"}
    calls = []
    monkeypatch.setattr(radar, "refresh_daily", lambda: calls.append("done"))
    monkeypatch.setattr(history, "latest_closed", lambda: DAY)
    monkeypatch.setattr(history, "window", lambda *_a, **_kw: 1/0)
    with pytest.raises(ZeroDivisionError):
        scheduler.sync_market(scan=False)
    assert not calls
    monkeypatch.setattr(history, "window", lambda *_a, **_kw: type("Window", (), {"dates": [DAY]}))
    monkeypatch.setattr(signals, "precompute", lambda: None)
    scheduler.sync_market(scan=False)
    assert calls == ["done"]


def test_volume_patterns_and_limit():
    q = dict(daily_ratio=1, ratio=4, cum_ratio=1.6, pct_change=1, price=10.1,
             high=10.5, low=10, prev_close=10, symbol=CODE, prior_ratios=[],
             volume_ratio=4, prior_high=11, prior_dry=True, sector_median=0,
             previous_vwap=10, previous_price=9.9, vwap=10)
    flags = rules.signals(q, 880)
    assert all(flags[k] for k in ("burst", "late", "fade", "stall", "revive"))
    assert rules.signals(q, 900)["auction"] and rules.signals(q, 900)["burst"] is None
    assert not rules.signals(dict(q, pct_change=9.9), 880)["burst"]
    assert not rules.signals(dict(q, volume_ratio=None), 880)["fade"]


def test_shared_process_restart_and_concurrency(tmp_path):
    import os
    import subprocess
    import sys

    code = """
from datetime import datetime
from stock_monitor import tape
from stock_monitor.datasource import local
now = datetime(2026,12,15,10,0,10,tzinfo=local.CN)
tape.trading_days.trade_dates=lambda: ["2026-12-15"]
def get():
    with (local.market_dir()/"counter.txt").open("a") as f:
        f.write("1")
    return dict(date="2026-12-15",source="腾讯",requested=1,rows=[
        dict(f12="600001",f14="样例",f2=10,f3=0,f5=1000,f6=1000000,f124=int(now.timestamp()))])
tape.tick(now=now,fetch=get)
"""
    env = dict(os.environ, MARKET_DATA_DIR=str(tmp_path), LLM_API_KEY="", SCHEDULER_ENABLED="false")
    def worker(i):
        subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=30,
                       env=dict(env, DB_PATH=str(tmp_path / f"user{i}.db"), SHARED_MODE=str(i>0)))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(worker, range(3)))
    worker(3)
    assert (tmp_path/"counter.txt").read_text() == "1"
    assert not list(tmp_path.glob("user*.db"))


def test_daily_baseline_and_recent_activity(monkeypatch):
    import numpy as np
    axis = np.ones((3, 25))
    amounts = axis * 60e6
    amounts[1, -2] = 121e6
    amounts[2, -1] = np.nan
    volume = axis * 50000
    volume[0, -1] *= .2
    p = history.Panel(tuple(range(25)), (CODE, "600002", "600003"),
                      *[axis*10]*4, volume, amounts, axis*10, axis*0)
    monkeypatch.setattr(history, "panel", lambda *_a, **_kw: p)
    refs = rules.daily_context(p.dates)
    assert refs[CODE]["prior_dry"] and refs[CODE]["heat"] == "近期新热"
    assert refs["600002"]["peak_5d"] > 2 and "600003" not in refs
    assert rules.daily_context(tuple(range(1,26))) == {}


def test_backup_market_industry_directory(tmp_db, monkeypatch):
    from stock_monitor.datasource import em
    import json
    records = [dict(SECURITY_CODE=f"{i:06}", NEW_BOARD_CODE=f"BK{i%100:04}",
                    BOARD_NAME=f"行业{i%100}", BOARD_LEVEL="2") for i in range(4800)]
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return dict(result=dict(pages=1, count=len(records), data=records))
    monkeypatch.setattr(em._client, "get", lambda *_a, **_kw: Response())
    day = datetime.now(local.CN).date().isoformat()
    directory = alternate._classification(day)
    assert len(directory["names"]) == 4800 and len(directory["catalog"]) == 100
    assert json.loads((tmp_db.parent/"industry-directory.json").read_bytes())["day"] == day
    assert not alternate._classification("2000-01-01")
    dummy = [dict(f100=f"行业{i}", f124=42, f3=1) for i in range(100)]
    equal_weight = alternate.industries(dict(industry_catalog=directory["catalog"], date=day, rows=dummy))
    assert len(equal_weight) == 100 and all("f62" not in r and r["industry_day"] == day for r in equal_weight)


def test_overseas_local_time_and_symbol(monkeypatch):
    from stock_monitor.datasource import em
    fields = [""]*35
    fields[2:5] = [".IXIC","110","100"]
    fields[30] = "2026-12-14 16:00:00"
    fields[32] = "10"
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return START
    class Response:
        content = ('v_usIXIC="'+'~'.join(fields)+'";v_usDJI="'+'~'.join(fields)+'";').encode()
        def raise_for_status(self):
            pass
    monkeypatch.setattr(alternate, "datetime", Clock)
    monkeypatch.setattr(alternate.kline._client, "get", lambda *_a, **_kw: Response())
    monkeypatch.setattr(em, "_index_primary", lambda _: [])
    rows = em.index_snapshot(["纳斯达克","道琼斯"])
    assert len(rows) == 1 and rows[0]["source"] == "腾讯指数"
    assert datetime.fromtimestamp(rows[0]["quote_time"], local.CN).hour == 5


def test_primary_missing_flow_still_supports_turnover(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return START
    def primary(ids, fields):
        assert {"f5","f6","f15","f16","f18"} <= set(fields.split(","))
        row = feed()["rows"][0]
        return [dict(row, f12="000001", f13=1), dict(row,f13=1)]
    monkeypatch.setattr(listings, "_batch", primary)
    monkeypatch.setattr(listings, "datetime", Clock)
    x = listings._east_market([CODE])
    assert x["rows"][0]["f5"] == 25000 and not scanner.market_scan(x)["available"]


def test_source_with_no_amount_falls_back_as_one_batch(tmp_db, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return START
    monkeypatch.setattr(listings, "datetime", Clock)
    monkeypatch.setattr(listings, "stock_directory", lambda: range(5000))
    monkeypatch.setattr(listings, "_east_market", lambda _: dict(rows=feed(f6=None)["rows"]*5000))
    monkeypatch.setattr(alternate, "market", lambda _, source: dict(rows=feed()["rows"]*5000, source=source))
    assert listings._load_market()["source"] == "腾讯"
    assert local.feed_status()["东财"]["state"] == "失败"


def test_expired_retention_and_roaming_day(replay):
    days = tape.trading_days.trade_dates()
    for day in days:
        then = datetime.fromisoformat(day).replace(hour=10, tzinfo=local.CN)
        replay(then, amount=110e6)
    assert not tape.history(CODE, days[0]) and not any(x["day"] == days[0] for x in tape.events())
    assert tape.history(CODE, days[-33]) and tape.history(CODE, DAY)[0]["delta"] is None
    assert tape.latest()["events"][0]["stage"] == "watch"


def test_failed_intermediate_batch_forces_new_endpoint(replay):
    replay()
    replay(START + timedelta(minutes=2), 28e6, halted=True)
    replay(START + timedelta(minutes=5), 30e6)
    assert tape.history(CODE, DAY)[-1]["delta"] is None


def test_unconfirmed_calendar_probe_once_across_restarted_worker(replay, monkeypatch):
    calls = []
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: calls.append(1) or ())
    for _ in range(2):
        assert tape.tick(fetch=lambda: pytest.fail())["state"] == "empty"
    assert len(calls) == 1


def _cache_batch(when, previous=None, written=None, **kw):
    import os
    from stock_monitor import cache

    batch = dict(feed(previous or when, **kw), batch_started=int(when.timestamp()))
    path = local.market_dir()/"live-market.json"
    local.write_json(path, batch)
    stamp = (written or when).timestamp()
    os.utime(path, (stamp, stamp))
    cache.store("listings:market", 30, batch)
    return batch


def test_sampling_replaces_previous_minute_even_inside_both_cache_ttls(replay, monkeypatch):
    from stock_monitor import cache

    now = START.replace(hour=14, minute=23, second=12)
    before = now - timedelta(seconds=24)
    old = _cache_batch(before.replace(second=15), before, before)
    calls = []
    monkeypatch.setattr(listings, "_load_market", lambda **kw: calls.append(1) or feed(now, 31e6))
    try:
        assert listings.market_snapshot() == old
        assert tape.tick(now=now)["state"] == "warming"
        assert tape.latest_snapshot()["rows"][0]["f6"] == 31e6 and calls == [1]
        assert listings.market_snapshot() == old
    finally:
        cache.invalidate("listings:market")


@pytest.mark.parametrize("minute", [565, 570, 780, 900])
def test_sampling_rejects_same_minute_file_from_wrong_session(minute, replay, monkeypatch):
    from stock_monitor import cache, radar

    now = START.replace(hour=minute//60, minute=minute%60, second=12)
    _cache_batch(now.replace(second=4), now - timedelta(seconds=16), now.replace(second=7))
    called = []
    monkeypatch.setattr(listings, "_load_market", lambda **kw: called.append(1) or feed(now))
    monkeypatch.setattr(radar, "capture_members", lambda _: True)
    try:
        assert tape.tick(now=now)["state"] == "warming"
        assert called == [1] and tape.latest_snapshot()["rows"][0]["f124"] == int(now.timestamp())
    finally:
        cache.invalidate("listings:market")


def test_same_minute_shared_batch_accepted_no_network(replay, monkeypatch):
    from stock_monitor import cache

    _cache_batch(START.replace(second=2), START.replace(second=4), START.replace(second=9))
    monkeypatch.setattr(listings, "_load_market", lambda **kw: pytest.fail("同一分钟已取合格批次"))
    try:
        assert tape.tick(now=START)["state"] == "warming"
        assert tape.latest_snapshot()["batch_started"] == int(START.replace(second=2).timestamp())
    finally:
        cache.invalidate("listings:market")


def test_failed_new_batch_does_not_fall_back_to_grace(replay, monkeypatch):
    from stock_monitor import cache

    replay(amount=120e6)
    _cache_batch(START, amount=120e6)
    monkeypatch.setattr(listings, "_load_market", lambda **kw: 1/0)
    try:
        assert tape.tick(now=START+timedelta(minutes=1))["state"] == "error"
        assert not tape.latest()["events"]
        assert [e["stage"] for e in tape.events()] == ["expired", "watch"]
    finally:
        cache.invalidate("listings:market")


def test_lunch_expiration_written_once_without_new_quotes(replay):
    now = START.replace(hour=11, minute=30)
    replay(now, 120e6)
    e = tape.events()[0]
    assert e["industry_day"] == DAY
    for i in (1,2):
        assert tape.tick(now=now+timedelta(minutes=i), fetch=lambda: pytest.fail())["state"] == "empty"
    assert [x["stage"] for x in tape.events()] == ["expired","watch"]
    assert tape.first_events(["unknown", e["episode"], e["episode"]]) == [e]


def test_repeat_source_stamp_never_confirms_or_reopens_after_failure(replay):
    replay(amount=120e6)
    replay(START+timedelta(seconds=48),120e6,f124=int(START.timestamp()))
    assert [e["stage"] for e in tape.events()] == ["watch"]
    replay(START+timedelta(seconds=108),130e6,halted=True)
    replay(START+timedelta(seconds=168),115e6)
    assert [e["stage"] for e in tape.events()] == ["expired","watch"]


def test_cumulative_guards_survive_source_outage_and_missing_amount(replay):
    replay(amount=120e6)
    replay(START+timedelta(minutes=1),125e6,source="新浪")
    assert replay(START+timedelta(minutes=2),115e6)["state"] == "error"
    assert replay(START+timedelta(minutes=3),130e6,f6=None)["state"] == "error"
    assert replay(START+timedelta(minutes=4),115e6)["state"] == "error"
    assert not tape.latest()["events"]
    assert len([r for r in tape.events() if r["stage"]=="watch"]) == 2


def _mock_providers(monkeypatch, now, calls, failures):
    monkeypatch.setattr(listings, "stock_directory", lambda: range(5000))

    def pull(name):
        calls.append(name)
        issue = failures.get(name, {})
        if issue is None:
            raise ValueError(name)
        return feed(now[0], 120e6 + now[0].minute * 1e6, source=name, **issue)

    monkeypatch.setattr(listings, "_east_market", lambda _: pull("东财"))
    monkeypatch.setattr(alternate, "market", lambda _, name: pull(name))


def test_sticky_source_across_restarts_and_recovering_primary(replay, monkeypatch):
    from stock_monitor import cache

    now = [START.replace(hour=14, minute=37)]
    calls, failures = [], {"东财": None}
    monkeypatch.setattr(tape, "_now", lambda: now[0])
    _mock_providers(monkeypatch, now, calls, failures)
    assert tape.tick()["source"] == "腾讯"
    assert calls == ["东财", "腾讯"]
    assert not (local.market_dir() / "live-market.json").exists()
    calls.clear()
    failures["东财"] = {"f62": 12345, "f8": 5, "f10": 2}
    now[0] += timedelta(minutes=1)
    _cache_batch(now[0], source="东财", f62=12345, f8=5, f10=2)
    try:
        assert tape.tick()["source"] == "腾讯"
        assert calls == ["腾讯"]
        assert listings.market_snapshot()["rows"][0]["f62"] == 12345
        import json
        assert json.loads((local.market_dir()/"live-market.json").read_bytes())["source"] == "东财"
        assert tape.latest()["events"][0]["stage"] == "confirmed"
        failures["东财"] = None
        now[0] += timedelta(minutes=1)
        assert tape.tick()["source"] == "腾讯"
        assert calls == ["腾讯","腾讯"]
        assert [e["stage"] for e in tape.events()] == ["confirmed","watch"]
    finally:
        cache.invalidate("listings:market")


@pytest.mark.parametrize("failure", [None, {"f5":None}, {"f6":None}, {"f18":None},
                                     {"f15":None}, {"f16":None}, {"f124":0}, {"f5":25}])
def test_unhealthy_preferred_falls_back_and_breaks_interval(replay, monkeypatch, failure):
    replay(START,110e6)
    now, calls = [START+timedelta(minutes=5)], []
    _mock_providers(monkeypatch, now, calls, {"腾讯":failure})
    assert tape.tick(now=now[0])["source"] == "东财"
    assert calls == ["腾讯", "东财"]
    assert tape.history(CODE, DAY)[-1]["delta"] is None
    assert [e["stage"] for e in tape.events()] == ["watch", "expired", "watch"]
    now[0] += timedelta(minutes=1)
    assert tape.tick(now=now[0])["source"] == "东财"
    assert calls == ["腾讯","东财","东财"]


@pytest.mark.parametrize(("gap", "expected"), [(1,"腾讯"),(2,"东财")])
def test_preference_survives_only_adjacent_trade_day(replay, monkeypatch, gap, expected):
    replay(START-timedelta(days=gap), 110e6)
    calls = []
    _mock_providers(monkeypatch, [START], calls, {})
    assert tape.tick(now=START)["source"] == expected and calls == [expected]


def test_partial_amount_fallback_not_pinned(replay, monkeypatch):
    now, calls = [START], []
    failures = {"东财":{"f5":None}, "腾讯":None, "新浪":None}
    _mock_providers(monkeypatch, now, calls, failures)
    assert tape.tick(now=START)["complete"] == 0
    assert calls == ["东财","腾讯","新浪"]
    failures["腾讯"] = {}
    now[0] += timedelta(minutes=1)
    assert tape.tick(now=now[0])["source"] == "腾讯"
    assert calls[-2:] == ["东财", "腾讯"]


def test_auction_source_minute_baseline_replay(tmp_db, monkeypatch):
    """按 12 月 15 日两次腾讯快照的覆盖数和时间范围重建，量价为隔离的合成值。"""
    from stock_monitor import radar
    start = START.replace(hour=14, minute=57, second=0)
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: [DAY])
    monkeypatch.setattr(radar, "capture_members", lambda _: True)
    # 首次 170 行时间恰为 14:57:00，其余落在 14:57:01 至 14:57:27。
    rows = [feed(start+timedelta(seconds=0 if i<170 else 1+i%27), 120e6,
                 f12=f"{600000+i:06}", indicative_volume=999, indicative_price=20)["rows"][0] for i in range(5219)]
    snap = dict(feed(), rows=rows,requested=5582)
    when = start+timedelta(seconds=29)
    monkeypatch.setattr(tape, "_now", lambda: when)
    result = tape.tick(fetch=lambda: snap)
    assert result["basis_only"] and result["endpoints"] == 5219
    assert not tape.latest()["market"] and not tape.events()
    code = rows[-1]["f12"]
    base = tape.history(code, DAY)[0]
    assert base["stamp"] == rows[-1]["f124"] and not base["delta"] and base["price"] is None
    assert base["amount"] == 120e6 and base["volume"] == 120000
    assert "跳过" in tape.tick(now=start+timedelta(seconds=54),fetch=lambda: pytest.fail())["message"]
    at_close = start+timedelta(minutes=3, seconds=15)
    closed = [dict(r,f124=int(at_close.timestamp()),f6=123e6,f5=123000) for r in rows]
    result = tape.tick(now=at_close,fetch=lambda:dict(snap,rows=closed))
    assert result["endpoints"] == 5219
    assert tape.history(code, DAY)[1]["delta"] == 3e6 and tape.history(code,DAY)[1]["lots"] == 3000


def test_auction_minute_end_and_start_keep_source_times(replay, monkeypatch):
    from stock_monitor import radar
    monkeypatch.setattr(radar,"capture_members",lambda _: True)
    begin = START.replace(hour=14, minute=57, second=59)
    end = START.replace(hour=15, minute=0, second=0)
    assert replay(begin,120e6)["endpoints"] == 1
    assert replay(end,122e6)["endpoints"] == 1
    a, b = tape.history(CODE, DAY)
    assert b["stamp"] - a["stamp"] == 121 and b["delta"] == 2e6


@pytest.mark.parametrize("source_minute", [895,896,898,899])
def test_auction_rejects_adjacent_source_minutes(replay,source_minute):
    begin = START.replace(hour=14,minute=57,second=12)
    stamp = begin.replace(minute=source_minute%60,second=55).timestamp()
    assert replay(begin, 120e6, f124=int(stamp))["state"] == "error"
    assert not tape.history(CODE,DAY)


@pytest.mark.parametrize("mode", ["stale","switched","no_base","zero","missing_volume"])
def test_close_never_synthesizes_auction_difference(replay,monkeypatch,mode):
    from stock_monitor import radar
    monkeypatch.setattr(radar,"capture_members",lambda _: True)
    when = START.replace(hour=15,minute=0)
    replay(when-timedelta(minutes=5),100e6)
    if mode != "no_base":
        replay(when-timedelta(minutes=3),110e6)
    attrs = {"stale":dict(f124=int(when.timestamp())-15), "switched":dict(source="新浪"),
             "missing_volume":dict(f5=None)}.get(mode,{})
    result = replay(when,110e6 if mode=="zero" else 120e6,**attrs)
    if mode == "stale":
        assert result["state"] == "error"
    assert all(row["delta"] is None for row in tape.history(CODE, DAY))
    assert not any(e["kind"]=="auction" for e in tape.events())
