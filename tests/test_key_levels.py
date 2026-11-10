import json
from datetime import date

import pandas as pd

import key_levels as kl

LEVELS = {"as_of": "2026-11-08", "valid_until": "2026-11-22",
          "coins": {"BTC": {"supports": [75570, 73400], "resistances": [77600, 81900],
                            "fake_up_pct": 40, "fake_down_pct": 43}}}
TODAY = date(2026, 11, 10)


def test_daily_status_transitions():
    R = 100.0
    assert kl.daily_status([99, 99, 101], R, "resistance") == ("break_day", 1)
    assert kl.daily_status([99, 101, 102], R, "resistance") == ("break_day", 2)
    assert kl.daily_status([99, 101, 102, 103], R, "resistance") == ("confirmed", 3)
    assert kl.daily_status([99, 101, 102, 103, 104], R, "resistance") == (None, 4)
    assert kl.daily_status([99, 101, 102, 98], R, "resistance") == ("fake", 2)
    assert kl.daily_status([99, 98, 97], R, "resistance") == (None, 0)
    # support side mirrors
    assert kl.daily_status([101, 99], R, "support") == ("break_day", 1)
    assert kl.daily_status([101, 99, 100.5], R, "support") == ("fake", 1)
    # beyond for the whole window is not a new break
    assert kl.daily_status([101, 102, 103], R, "resistance") == (None, 3)


def test_confirmed_message_names_next_level():
    msgs = kl.daily_messages("BTC", LEVELS["coins"]["BTC"], [77000, 77700, 77800, 77900], held={"BTC": "LONG"})
    texts = [m for m, _ in msgs]
    assert any("CONFIRMED" in t and "81,900" in t and "you hold LONG" in t for t in texts)


def test_check_cycle_daily_once_per_day_and_intraday_dedup(monkeypatch):
    calls, sent = [], []
    def fetch(coin):
        calls.append(coin)
        return [76000, 76000, 75000]   # day 1 below 75570
    out1 = kl.check_cycle({"BTC": 75100}, alert=sent.append, levels=LEVELS, fetch=fetch, today=TODAY)
    assert len(calls) == 1 and any("day 1 of 3" in m for m in out1)
    # same day again: no re-fetch, no repeat
    out2 = kl.check_cycle({"BTC": 75100}, alert=sent.append, levels=LEVELS, fetch=fetch, today=TODAY)
    assert len(calls) == 1 and out2 == []
    # intraday cross of 73400 vs last close 75000 -> one alert, then deduped
    out3 = kl.check_cycle({"BTC": 73300}, alert=sent.append, levels=LEVELS, fetch=fetch, today=TODAY)
    assert len(out3) == 1 and "intraday" in out3[0]
    assert kl.check_cycle({"BTC": 73200}, alert=sent.append, levels=LEVELS, fetch=fetch, today=TODAY) == []
    log = pd.read_csv(kl.LOG_PATH)
    assert set(log["kind"]) == {"break_day", "intraday_cross"}


def test_expired_levels_do_nothing():
    sent = []
    out = kl.check_cycle({"BTC": 70000}, alert=sent.append, levels=LEVELS,
                         fetch=lambda c: [80000, 70000], today=date(2026, 12, 1))
    assert out == [] and sent == []


def test_refresh_announced_once_when_as_of_changes():
    sent = []
    kl.check_cycle({}, alert=sent.append, levels=LEVELS, fetch=lambda c: None, today=TODAY)
    assert sent == []   # first load just records as_of
    new = dict(LEVELS, as_of="2026-11-15", valid_until="2026-11-29")
    kl.check_cycle({}, alert=sent.append, levels=new, fetch=lambda c: None, today=date(2026, 11, 15))
    kl.check_cycle({}, alert=sent.append, levels=new, fetch=lambda c: None, today=date(2026, 11, 15))
    assert len(sent) == 1 and sent[0].startswith("KEY LEVELS refreshed")


def test_weekly_spawn_due_only_on_sunday_or_expired(monkeypatch, tmp_path):
    import subprocess
    spawned = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(kl, "_DIR", str(tmp_path))   # refresh log lands in tmp
    spawn = kl._spawn_impl
    st = {}
    lv = dict(LEVELS)
    assert not spawn(lv, st, date(2026, 11, 10))      # Tuesday, valid
    assert not spawn(lv, st, date(2026, 11, 8))       # Sunday but built today
    assert spawn(lv, st, date(2026, 11, 15))          # next Sunday
    assert not spawn(lv, st, date(2026, 11, 15))      # once per day
    assert spawn(lv, {}, date(2026, 11, 25))          # expired midweek
    assert len(spawned) == 2


def test_entry_check_caution(monkeypatch):
    monkeypatch.setattr(kl, "is_expired", lambda *a, **k: False)
    c = kl.entry_check("BTC", "LONG", 77000, levels=LEVELS)
    assert c["would_caution"] and c["r1"] == 77600
    c = kl.entry_check("BTC", "SHORT", 77000, levels=LEVELS)
    assert not c["would_caution"]          # support 75570 is 1.9% below
    c = kl.entry_check("BTC", "SHORT", 76000, levels=LEVELS)
    assert c["would_caution"]
    assert kl.entry_check("ETH", "LONG", 2000, levels=LEVELS) is None


def test_pick_levels_merges_and_orders():
    cands = [(100, 1), (101, 2), (110, 1), (90, 1), (89.5, 1), (80, 1)]
    assert kl._pick_levels(cands, 95, "resistance") == [100.667, 110.0]
    sup = kl._pick_levels(cands, 95, "support")
    assert sup[0] == 89.75 and sup[1] == 80.0


def test_real_levels_file_is_valid():
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "key_levels.json")
    lv = json.load(open(path))
    for coin, s in lv["coins"].items():
        assert s["supports"] == sorted(s["supports"], reverse=True), coin
        assert s["resistances"] == sorted(s["resistances"]), coin
        if s["supports"] and s["resistances"]:
            assert max(s["supports"]) < min(s["resistances"]), coin
