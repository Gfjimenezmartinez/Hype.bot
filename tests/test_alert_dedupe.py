"""
Telegram alert de-duplication (2026-10-20): condition alerts re-fired every
cycle -- "XPL margin below floor" ~440x, "SQUEEZE RISK on ADOPTED XMR" ~100x.
"""
import importlib

live_executor = importlib.import_module("30_live_executor")


def _capture(monkeypatch):
    sent = []
    monkeypatch.setattr(live_executor, "_load_alerts_config",
                        lambda: {"telegram_bot_token": "t", "telegram_chat_id": "c"})
    import requests
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: sent.append(json["text"]))
    return sent


def test_repeat_alert_is_muted_even_when_numbers_change(monkeypatch):
    sent = _capture(monkeypatch)
    live_executor.send_alert("SQUEEZE RISK on ADOPTED XMR (SHORT): pctile=0.94 -- review manually.")
    live_executor.send_alert("SQUEEZE RISK on ADOPTED XMR (SHORT): pctile=0.97 -- review manually.")
    assert len(sent) == 1


def test_different_alerts_still_send(monkeypatch):
    sent = _capture(monkeypatch)
    live_executor.send_alert("SQUEEZE RISK on ADOPTED XMR (SHORT): pctile=0.94")
    live_executor.send_alert("SQUEEZE RISK on ADOPTED SAND (SHORT): pctile=0.94")
    assert len(sent) == 2


def test_alert_repeats_after_cooldown(monkeypatch):
    sent = _capture(monkeypatch)
    clock = [1_000_000.0]
    monkeypatch.setattr(live_executor.time, "time", lambda: clock[0])
    live_executor.send_alert("XPL (XPL): leverage raised since entry")
    clock[0] += live_executor.ALERT_REPEAT_COOLDOWN_H * 3600 - 60
    live_executor.send_alert("XPL (XPL): leverage raised since entry")
    clock[0] += 120
    live_executor.send_alert("XPL (XPL): leverage raised since entry")
    assert len(sent) == 2


def test_corrupt_state_file_fails_open(monkeypatch):
    sent = _capture(monkeypatch)
    with open(live_executor.ALERT_DEDUPE_PATH, "w") as f:
        f.write("{not json")
    live_executor.send_alert("anything")
    assert len(sent) == 1
