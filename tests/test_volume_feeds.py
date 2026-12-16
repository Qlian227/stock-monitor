"""量能盘中与行业比较。全部使用临时库和合成行情。"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from stock_monitor import radar, tape, tape_rules as rules, volume_sectors as sectors
from stock_monitor.datasource import history, local

START = datetime(2026, 12, 15, 10, 1, 12, tzinfo=local.CN)
DAY = START.date().isoformat()
CODE = "600505"


def quote(when, volume, code=CODE, **changes):
    q = dict(f12=code, f14="示例", f2=10, f3=0, f5=volume, f6=volume*1000,
             f15=11, f16=9, f18=10, f124=int(when.timestamp()), f100="电力")
    return {**q, **changes}


def reference(base=30000, cash=30e6, prior=1, yesterday=30000):
    return dict(daily_base=cash, heat="近期新热", prior_high=11, prior_close=10, prior_dry=False,
                volume_base_20=base, yesterday_volume=yesterday, previous_vr=prior)


@pytest.fixture
def sample(tmp_db, monkeypatch):
    monkeypatch.setattr(tape.trading_days, "trade_dates", lambda: (DAY,))
    monkeypatch.setattr(rules, "daily_context", lambda _: {CODE: reference()})

    def run(offset, volume, *, source="腾讯", sector_day=DAY, rows=None, **changes):
        now = START + timedelta(minutes=offset)
        monkeypatch.setattr(tape, "_now", lambda: now)
        rows = rows or [quote(now, volume, **changes)]
        data = dict(source=source, date=DAY, industry_day=sector_day, rows=rows, requested=len(rows))
        tape.tick(fetch=lambda: data)
        return tape.volume_live()
    return run


def test_new_cash_qualifier_and_independent_alerts(sample):
    assert not sample(0, 49000)["rows"]
    assert sample(1, 50000)["pool"] == 1
    row = sample(2,60000)["rows"][0]
    assert row["low_liquidity"] and row["research_only"] and row["risk"]
    assert row["vr"] == row["vs_yesterday"] == 2 and row["amount"] == .6
    assert "首次倍量" in row["labels"] and "累计2倍量" in row["labels"]
    assert not tape.events() and not tape.latest()["events"]


def test_tiers_each_logged_once_across_restart_and_switch(sample):
    for minute, vol in enumerate([60000,90000,150000,300000]):
        row = sample(minute,vol)["rows"][0]
        assert f"累计{int(vol/30000)}倍量" in row["labels"]
    saved = tape.volume_history(DAY,CODE)
    assert len({r["label"] for r in saved}) == len(saved)
    assert sample(4,310000,source="东财")["rows"][0]["first_seen"] == saved[-1]["first_seen"]
    assert tape.volume_history(DAY,CODE) == saved
    assert not tape.events()


def test_already_active_and_yesterday_are_separate(sample, monkeypatch):
    monkeypatch.setattr(rules, "daily_context", lambda _: {CODE: reference(prior=3,yesterday=90000)})
    first = sample(0,100000)["rows"][0]
    assert "首次倍量" not in first["labels"] and "较昨日翻倍" not in first["labels"]
    assert "较昨日翻倍" in sample(1,185000)["rows"][0]["labels"]
    monkeypatch.setattr(rules, "daily_context", lambda _: {CODE: reference(200000,200e6, .2, 100000)})
    assert sample(2,210000)["rows"][0]["labels"] == ["较昨日翻倍"]


def test_no_morning_fake_contraction_and_no_stale_signal(sample,monkeypatch):
    monkeypatch.setattr(rules, "daily_context", lambda _: {CODE: reference(120000,120e6)})
    res = sample(0, 1000)
    assert res["pool"] == 1 and not res["rows"] and not tape.events()
    sample(1,250000)
    feed = tape.latest()
    assert feed["events"] and tape.volume_live(feed)["rows"]
    monkeypatch.setattr(tape, "_now", lambda: START + timedelta(minutes=5))
    assert not tape.volume_live(feed)["rows"]
    assert tape.volume_history(DAY,CODE)


@pytest.mark.parametrize("changes", [dict(f14="*ST测试"),dict(f14="退市测试"),dict(f5=None),dict(f18=None),
                                     dict(f15=10,f16=10),dict(f124=1),dict(f6=1e9),dict(halted=True)])
def test_no_invalid_hits(sample, changes):
    assert not sample(0,120000,**changes)["rows"] and not tape.volume_history(DAY)


def test_price_weak_volume_high_not_hidden_by_limit_move(sample):
    row = sample(0,210000,f2=9,f3=-10)["rows"][0]
    assert "放量下跌" in row["labels"] and row["risk"]


def test_history_filter_before_limit(sample,monkeypatch):
    codes = [str(600000+i) for i in range(1100)]
    monkeypatch.setattr(rules,"daily_context",lambda _:dict.fromkeys(codes,reference()))
    sample(0,0,rows=[quote(START, 60000, code) for code in codes])
    assert len(tape.volume_history(DAY,limit=2000)) == 2000
    assert tape.volume_history(DAY,codes[-1],limit=1)[0]["symbol"] == codes[-1]


def test_rolling_prior_reference_only(monkeypatch):
    dates = tuple(str(i) for i in range(25))
    values = np.full((3,25),10.0)
    volumes = np.full_like(values, 30000)
    volumes[0,-1] = 120000
    volumes[1,-21] = 0
    amounts = np.full_like(values,30e6)
    prev = values.copy()
    prev[2,-19] = 15
    panel = history.Panel(dates, (CODE,"600506","600507"),values,values,values,values,volumes,amounts,prev,values*0)
    monkeypatch.setattr(history,"panel",lambda *_a,**_kw:panel)
    refs = rules.daily_context(dates)
    assert refs[CODE]["volume_base_20"] == 30000 and refs[CODE]["previous_vr"] == 4
    assert "volume_base_20" not in refs["600506"] and "600507" not in refs
    assert not rules.daily_context(dates[1:])


def setup_sectors(monkeypatch, days=7):
    symbols = [str(600000+i) for i in range(24)]
    p = SimpleNamespace(symbols=symbols, dates=[f"2026-12-{i+1:02}" for i in range(days)],
                        pct_change=np.ones((24, days)),amount=np.full((24,days),1e8))
    vr = np.ones((24,days))
    novelty = np.zeros_like(vr,dtype=bool)
    vr[:3,3:] = 2
    vr[1:4,4:] = 3
    vr[4:6,5:] = 5
    novelty[:3,3] = novelty[3,4] = novelty[4:6,5] = True
    p.amount[:12,5] *= 3
    v = dict(vr=vr,pool=np.ones_like(novelty),masks={"首日放量":novelty})
    mapping = {j:{i:(symbols[i],"行业甲" if i<12 else "行业乙") for i in range(24)} for j in range(days)}
    monkeypatch.setattr(radar,"members",lambda p,j:(mapping.get(j,{}),dict(date=p.dates[j],source="归档")))
    return p,v,mapping


def group(p,v,t=5):
    return next(s for s in sectors.daily(p,{},v,t)["sectors"] if s["industry"] == "行业甲")


def test_sector_multiday_proof_and_fixed_denominator(monkeypatch):
    p,v,_ = setup_sectors(monkeypatch)
    r = group(p,v)
    assert (r["n"],r["hot"],r["first"],r["triple"],r["five"]) == (12,6,2,5,2)
    assert r["relative"] == 25 and r["new3"] == 6
    assert r["ratio"] == pytest.approx(1.5) and r["ex_top"] == pytest.approx(1.5)
    assert r["strong"] and r["first_batch"][0]["day"] == p.dates[3]
    assert r["followers"][0]["day"] == p.dates[4]
    p.pct_change[:12,5] = -1
    weak = group(p,v)
    assert weak["quiet"] == 6 and weak["weak"] and not weak["strong"]


def test_concentration_missing_and_small_samples(monkeypatch):
    p,v,mapping = setup_sectors(monkeypatch)
    p.amount[:12,5] = 1e8
    p.amount[0,5] = 100e8
    r = group(p,v)
    assert r["ratio"] > 1.2 and r["ex_top"] < 1 and r["state"] == "头部集中"
    mapping.pop(3)
    r = group(p,v)
    assert r["sample_days"] == 2 and r["new3"] is None and r["ratio"] is None
    assert r["prev_ratio"] > 1
    for i in range(4):
        mapping[5][i] = ("示例","行业乙")
    assert group(p,v)["state"] == "小样本"
    mapping.pop(5)
    assert not sectors.daily(p,{},v,5)["sectors"]


def test_no_future_use_and_no_retroactive_membership(monkeypatch):
    p,v,mapping = setup_sectors(monkeypatch)
    mapping[1][10] = ("曾属其他行业","行业乙")
    r = group(p,v)
    assert r["share_n"] == 11 and r["prev_n"] == 12
    p.amount[:,6] = 1e14
    v["vr"][:,6] = 45
    mapping[6].clear()
    assert group(p,v)==r
    trimmed = SimpleNamespace(symbols=p.symbols,dates=p.dates[:6],amount=p.amount[:,:6],pct_change=p.pct_change[:,:6])
    copy = dict(vr=v["vr"][:,:6],pool=v["pool"][:,:6],masks={"首日放量":v["masks"]["首日放量"][:,:6]})
    assert group(trimmed,copy,-1)==r
    monkeypatch.setattr(radar,"members",lambda p,j:(mapping[5],dict(date=p.dates[4])))
    assert not sectors.daily(p,{},v,5)["sectors"]


def test_live_diffusion_no_same_batch_or_source_mixing(sample,monkeypatch):
    codes = [str(600000+i) for i in range(24)]
    monkeypatch.setattr(rules,"daily_context",lambda _:dict.fromkeys(codes,reference(cash=50e6)))
    def run(offset,n,**kw):
        start = START+timedelta(minutes=offset)
        sample(offset,0,rows=[quote(start,70000 if i<n else 35000,code,f2=10.1,f3=1,
                                    f100="行业甲" if i<12 else "行业乙") for i,code in enumerate(codes)],**kw)
        return sectors.live()
    initial = run(0,3)
    assert initial["sectors"][0]["hot"] == 3 and not initial["sectors"][0]["strong"]
    row = run(1,4)["sectors"][0]
    assert row["strong"] and row["followers"][0]["symbol"] == codes[3]
    assert row["ratio"] is None and row["new3"] is None
    assert not run(2,5,source="东财")["sectors"][0]["strong"]
    assert not run(3,6,sector_day="2026-12-14")["sectors"]


def test_missing_sector_and_stale_feed_cannot_form_signal(sample, monkeypatch):
    codes = [str(600000+i) for i in range(12)]
    monkeypatch.setattr(rules,"daily_context",lambda _:dict.fromkeys(codes,reference()))
    sample(0,0,rows=[quote(START,65000,code) for code in codes])
    feed = tape.latest()
    assert sectors.live(feed)["sectors"]
    assert not sectors.live(dict(feed,requested=20))["sectors"]
    assert not sectors.live(dict(feed,source="东财"))["sectors"]
    assert not sectors.live(dict(feed,industry_day=None))["sectors"]
    monkeypatch.setattr(tape,"_now",lambda:START+timedelta(minutes=3))
    assert not sectors.live(feed)["sectors"]


def test_repeated_stamp_and_stale_sector_do_not_backfill_first_batch(sample):
    sample(0,65000,sector_day="2026-12-14")
    assert tape.volume_history(DAY,CODE)[0]["sector"] == ""
    sample(1,65000,sector_day="2026-12-14",f124=int(START.timestamp()))
    assert not sectors.live()["sectors"]
    sample(2,66000)
    assert tape.latest()["market"][CODE]["double_seen"] == "2026-12-15 10:03:12"
    assert tape.volume_history(DAY,CODE)[0]["sector"] == ""


def test_first_five_day_top_missing_from_prior_members(monkeypatch):
    p,v,mapping = setup_sectors(monkeypatch)
    p.amount[0,5] = 1e10
    mapping[4][0] = ("改行业", "行业乙")
    row = group(p,v)
    assert row["share_n"] == 11 and row["ratio"] is not None
    assert row["ex_top"] is None and not row["strong"]
