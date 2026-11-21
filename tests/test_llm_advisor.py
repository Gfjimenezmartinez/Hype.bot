"""
Unit tests for llm_advisor.py's model-tier split (2026-09-14): conviction
and bear_case (the high-volume call kinds -- 2,786 real calls in <4 days)
now run on QUICK_MODEL (Haiku 4.5) instead of the previous single global
Opus-5 for everything, after a real $7.85/day cost spike traced back to
every call running on the top-tier model regardless of kind. autonomous
(2 calls total, high-stakes) keeps DEEP_MODEL. No real network/API key
needed -- anthropic.Anthropic is monkeypatched throughout.
"""
import importlib

import pytest

llm_advisor = importlib.import_module("llm_advisor")


# ============================================================
# MODEL_BY_CALL_KIND mapping itself
# ============================================================

def test_conviction_and_bear_case_use_quick_model():
    assert llm_advisor.MODEL_BY_CALL_KIND["conviction"] == llm_advisor.QUICK_MODEL
    assert llm_advisor.MODEL_BY_CALL_KIND["bear_case"] == llm_advisor.QUICK_MODEL


def test_autonomous_still_uses_deep_model():
    assert llm_advisor.MODEL_BY_CALL_KIND["autonomous"] == llm_advisor.DEEP_MODEL


def test_quick_and_deep_model_are_actually_different_tiers():
    # The whole point -- if these ever collapse to the same model the cost
    # split silently stops doing anything.
    assert llm_advisor.QUICK_MODEL != llm_advisor.DEEP_MODEL


def test_quick_model_is_cheaper_than_deep_model_in_pricing_table():
    quick_price = llm_advisor.PRICING[llm_advisor.QUICK_MODEL]
    deep_price = llm_advisor.PRICING[llm_advisor.DEEP_MODEL]
    assert quick_price["in"] < deep_price["in"]
    assert quick_price["out"] < deep_price["out"]


# ============================================================
# _call_llm -- picks the right model per kind, logs usage against
# THAT model (not a stale global)
# ============================================================

class _FakeUsage:
    def __init__(self):
        self.input_tokens = 1000
        self.output_tokens = 100
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0


class _FakeToolUseBlock:
    type = "tool_use"
    def __init__(self, data, name=None):
        self.input = data
        self.name = name


class _FakeResponse:
    # Shaped like the real API: stop_reason, and a tool_use block carrying the
    # tool's name (tool_choice is "auto" since 2026-10-23, so _call_llm only
    # accepts a block naming the tool it asked for).
    def __init__(self, data, name=None, stop_reason="tool_use"):
        self.usage = _FakeUsage()
        self.stop_reason = stop_reason
        self.content = [_FakeToolUseBlock(data, name)]


class _FakeMessages:
    def __init__(self, data):
        self._data = data
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        import re
        m = re.search(r"use the (\w+) tool", kwargs["messages"][-1]["content"])
        return _FakeResponse(self._data, m.group(1) if m else None)


class _FakeAnthropicClient:
    def __init__(self, api_key=None):
        self.messages = _FakeMessages({"assessment": "neutral", "confidence": 0.5, "reasoning": "x"})


@pytest.fixture(autouse=True)
def _redirect_usage_log(tmp_path, monkeypatch):
    # BUG FIXED 2026-09-14 (found immediately after this file was first
    # written, cross-checking real-data output): every test that calls
    # _call_llm() directly exercises _log_usage() for real, which writes
    # to USAGE_LOG_PATH -- without this, that meant the REAL
    # llm_advisor_usage_log.csv (the file the cost analysis earlier this
    # session was based on) got 10 fake rows written into it (ticker=
    # "FAKE", exact 1000/100 fabricated token counts) the moment this
    # suite ran once. autouse so no future test in this file can forget
    # it the way the first draft did.
    monkeypatch.setattr(llm_advisor, "USAGE_LOG_PATH", str(tmp_path / "usage.csv"))


@pytest.fixture
def fake_anthropic(monkeypatch):
    import anthropic
    client_holder = {}

    def _make_client(api_key=None):
        c = _FakeAnthropicClient(api_key=api_key)
        client_holder["client"] = c
        return c

    monkeypatch.setattr(anthropic, "Anthropic", _make_client)
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "fake-key-for-tests")
    return client_holder


def test_call_llm_conviction_uses_quick_model(fake_anthropic):
    llm_advisor._call_llm("BTC", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    kwargs = fake_anthropic["client"].messages.calls[0]
    assert kwargs["model"] == llm_advisor.QUICK_MODEL


def test_call_llm_bear_case_uses_quick_model(fake_anthropic):
    llm_advisor._call_llm("BTC", "LONG", {}, "bear_case", "bear_case_assessment",
                          "TASK 2: use the bear_case_assessment tool.")
    kwargs = fake_anthropic["client"].messages.calls[0]
    assert kwargs["model"] == llm_advisor.QUICK_MODEL


def test_call_llm_autonomous_uses_deep_model(fake_anthropic):
    llm_advisor._call_llm("BTC", "LONG", {}, "autonomous", "autonomous_trade_decision",
                          "TASK 3: use the autonomous_trade_decision tool.")
    kwargs = fake_anthropic["client"].messages.calls[0]
    assert kwargs["model"] == llm_advisor.DEEP_MODEL


def test_call_llm_unknown_kind_falls_back_to_deep_model(fake_anthropic):
    # Defensive default -- MODEL_BY_CALL_KIND.get(kind, DEEP_MODEL) -- an
    # unrecognized kind should fail toward the safer/stronger model, not
    # toward silently using an unvetted one.
    llm_advisor._call_llm("BTC", "LONG", {}, "some_future_kind", "conviction_assessment", "TASK ?")
    kwargs = fake_anthropic["client"].messages.calls[0]
    assert kwargs["model"] == llm_advisor.DEEP_MODEL


def test_call_llm_logs_usage_priced_against_the_actual_model_used(fake_anthropic, tmp_path, monkeypatch):
    monkeypatch.setattr(llm_advisor, "USAGE_LOG_PATH", str(tmp_path / "usage.csv"))
    llm_advisor._call_llm("BTC", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    import csv
    with open(llm_advisor.USAGE_LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model"] == llm_advisor.QUICK_MODEL
    quick_price = llm_advisor.PRICING[llm_advisor.QUICK_MODEL]
    expected_cost = (1000 * quick_price["in"] + 100 * quick_price["out"]) / 1_000_000
    assert float(rows[0]["est_cost_usd"]) == pytest.approx(expected_cost)


def test_call_llm_conviction_and_bear_case_share_one_cache_lineage(fake_anthropic):
    # Both run on the SAME model -- Anthropic's server-side prompt cache is
    # scoped per-model, so this confirms the split didn't accidentally put
    # the two highest-volume kinds on different models (which would each
    # then need its own separate cache warm-up).
    llm_advisor._call_llm("BTC", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    llm_advisor._call_llm("ETH", "SHORT", {}, "bear_case", "bear_case_assessment",
                          "TASK 2: use the bear_case_assessment tool.")
    models_used = {c["model"] for c in fake_anthropic["client"].messages.calls}
    assert models_used == {llm_advisor.QUICK_MODEL}


# ============================================================
# Fail-open: no API key never even reaches anthropic.Anthropic
# ============================================================

def test_conviction_adjustment_no_api_key_is_noop_without_calling_anthropic(monkeypatch):
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "")
    calls = []
    monkeypatch.setattr(llm_advisor, "_call_llm", lambda *a, **k: calls.append(1))
    result = llm_advisor.get_llm_conviction_adjustment("BTC", "LONG", {})
    assert result == {"active": False, "conviction_mult": 1.0, "reasoning": ""}
    assert calls == []


# ============================================================
# _extract_verdict -- decision-history groundwork (2026-09-14, after the
# user pointed at TradingAgents/AutoHedge/Vibe-Trading, all of which keep
# some form of past-decision memory). Not the feedback loop itself, just
# the logging this needs to exist before any of that is possible.
# ============================================================

def test_extract_verdict_conviction():
    v, r = llm_advisor._extract_verdict(
        "conviction", {"assessment": "support", "confidence": 0.8, "reasoning": "strong momentum"})
    assert v == "support"
    assert r == "strong momentum"


def test_extract_verdict_bear_case():
    v, r = llm_advisor._extract_verdict(
        "bear_case", {"bear_case_strength": "moderate", "bear_case_summary": "thin liquidity"})
    assert v == "moderate"
    assert r == "thin liquidity"


def test_extract_verdict_autonomous_trade():
    v, r = llm_advisor._extract_verdict(
        "autonomous", {"should_trade": True, "direction": "LONG", "confidence": 0.9,
                       "reasoning": "concrete catalyst"})
    assert v == "trade:LONG"
    assert r == "concrete catalyst"


def test_extract_verdict_autonomous_no_trade():
    v, r = llm_advisor._extract_verdict(
        "autonomous", {"should_trade": False, "direction": "none", "reasoning": "vague headline"})
    assert v == "no_trade"
    assert r == "vague headline"


def test_extract_verdict_none_data_is_empty_not_raise():
    assert llm_advisor._extract_verdict("conviction", None) == ("", "")


def test_extract_verdict_unknown_kind_is_empty():
    assert llm_advisor._extract_verdict("some_future_kind", {"x": 1}) == ("", "")


def test_extract_verdict_malformed_data_is_empty_not_raise():
    # missing every expected key -- .get() calls all fall through to "",
    # this must not raise regardless of kind.
    assert llm_advisor._extract_verdict("conviction", {}) == ("", "")
    assert llm_advisor._extract_verdict("bear_case", {}) == ("", "")
    assert llm_advisor._extract_verdict("autonomous", {}) == ("no_trade", "")


# ============================================================
# _call_llm actually logs the verdict end-to-end, per kind
# ============================================================

def _fake_anthropic_returning(monkeypatch, data):
    import anthropic
    client_holder = {}

    def _make_client(api_key=None):
        c = _FakeAnthropicClient(api_key=api_key)
        c.messages = _FakeMessages(data)
        client_holder["client"] = c
        return c

    monkeypatch.setattr(anthropic, "Anthropic", _make_client)
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "fake-key-for-tests")
    return client_holder


def test_call_llm_logs_bear_case_verdict_end_to_end(monkeypatch):
    _fake_anthropic_returning(monkeypatch, {"bear_case_strength": "strong", "bear_case_summary": "thin book"})
    llm_advisor._call_llm("SOL", "LONG", {}, "bear_case", "bear_case_assessment",
                          "TASK 2: use the bear_case_assessment tool.")
    import csv
    with open(llm_advisor.USAGE_LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["verdict"] == "strong"
    assert rows[0]["reasoning"] == "thin book"


def test_call_llm_logs_autonomous_verdict_end_to_end(monkeypatch):
    _fake_anthropic_returning(monkeypatch, {"should_trade": True, "direction": "SHORT",
                                            "confidence": 0.7, "reasoning": "whale dump headline"})
    llm_advisor._call_llm("ETH", "(none)", {}, "autonomous", "autonomous_trade_decision",
                          "TASK 3: use the autonomous_trade_decision tool.")
    import csv
    with open(llm_advisor.USAGE_LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["verdict"] == "trade:SHORT"
    assert rows[0]["reasoning"] == "whale dump headline"


def test_call_llm_logs_empty_verdict_when_no_tool_use_block(monkeypatch):
    _fake_anthropic_returning(monkeypatch, None)
    # A response with no tool_use block at all -- _FakeResponse still wraps
    # whatever data is given; None here simulates the "malformed response"
    # no-op path other callers already handle.
    llm_advisor._call_llm("BTC", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    import csv
    with open(llm_advisor.USAGE_LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["verdict"] == ""
    assert rows[0]["reasoning"] == ""


# ============================================================
# Usage-log migration -- additive across both the 2026-09-11 (call_kind)
# and 2026-09-14 (verdict/reasoning) schema changes, old data preserved
# ============================================================

def test_migration_from_original_9_col_shape_straight_to_current():
    import csv
    old_cols = ["timestamp", "ticker", "direction", "model", "input_tokens",
                "output_tokens", "cache_write_tokens", "cache_read_tokens", "est_cost_usd"]
    with open(llm_advisor.USAGE_LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(old_cols)
        w.writerow(["2026-09-01T00:00:00+00:00", "BTC", "LONG", "claude-opus-5",
                    "100", "20", "0", "0", "0.001000"])

    llm_advisor._migrate_usage_log_if_needed()

    with open(llm_advisor.USAGE_LOG_PATH, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == llm_advisor._USAGE_LOG_COLS
    assert len(rows) == 2
    assert rows[1][3] == "conviction"   # backfilled call_kind
    assert rows[1][-2:] == ["", ""]     # backfilled verdict, reasoning


def test_migration_from_intermediate_10_col_shape_adds_verdict_reasoning():
    import csv
    mid_cols = ["timestamp", "ticker", "direction", "call_kind", "model", "input_tokens",
                "output_tokens", "cache_write_tokens", "cache_read_tokens", "est_cost_usd"]
    with open(llm_advisor.USAGE_LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(mid_cols)
        w.writerow(["2026-09-12T00:00:00+00:00", "ETH", "SHORT", "bear_case", "claude-opus-5",
                    "100", "20", "0", "0", "0.001000"])

    llm_advisor._migrate_usage_log_if_needed()

    with open(llm_advisor.USAGE_LOG_PATH, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == llm_advisor._USAGE_LOG_COLS
    assert rows[1][3] == "bear_case"   # untouched, already had call_kind
    assert rows[1][-2:] == ["", ""]    # backfilled verdict, reasoning


def test_migration_already_current_shape_is_untouched():
    import csv
    with open(llm_advisor.USAGE_LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(llm_advisor._USAGE_LOG_COLS)
        w.writerow(["2026-09-14T00:00:00+00:00", "SOL", "LONG", "conviction", "claude-haiku-4-5-20251001",
                    "100", "20", "0", "0", "0.000150", "support", "clean breakout"])

    llm_advisor._migrate_usage_log_if_needed()

    with open(llm_advisor.USAGE_LOG_PATH, newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert rows[1][-2:] == ["support", "clean breakout"]   # untouched


# ============================================================
# Daily cost budget guardrail (2026-09-14, defense-in-depth on top of
# the model-tier split -- addresses an UNKNOWN future cost driver, not
# just the known one QUICK_MODEL/DEEP_MODEL already fixed)
# ============================================================

@pytest.fixture(autouse=True)
def _reset_daily_cost_cache(monkeypatch):
    # Module-level mutable cache -- must reset per test or an earlier
    # test's cached total leaks into a later one via the 60s TTL.
    monkeypatch.setattr(llm_advisor, "_daily_cost_cache", {"date": None, "total": 0.0, "checked_at": 0.0})


def _write_usage_rows(rows):
    import csv
    with open(llm_advisor.USAGE_LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(llm_advisor._USAGE_LOG_COLS)
        w.writerows(rows)


def test_todays_cost_so_far_sums_only_todays_rows():
    from datetime import datetime, timedelta, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).date().isoformat()
    _write_usage_rows([
        [f"{today}T01:00:00+00:00", "BTC", "LONG", "conviction", "claude-haiku-4-5-20251001",
         "100", "20", "0", "0", "1.500000", "support", "x"],
        [f"{today}T02:00:00+00:00", "ETH", "LONG", "bear_case", "claude-haiku-4-5-20251001",
         "100", "20", "0", "0", "2.000000", "weak", "y"],
        [f"{yesterday}T01:00:00+00:00", "SOL", "LONG", "conviction", "claude-sonnet-5",
         "100", "20", "0", "0", "99.000000", "support", "z"],
    ])
    assert llm_advisor._todays_cost_so_far() == pytest.approx(3.5)


def test_todays_cost_so_far_missing_file_is_zero():
    assert llm_advisor._todays_cost_so_far() == 0.0


def test_todays_cost_so_far_caches_within_ttl(monkeypatch):
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    _write_usage_rows([[f"{today}T01:00:00+00:00", "BTC", "LONG", "conviction",
                        "claude-haiku-4-5-20251001", "100", "20", "0", "0",
                        "1.000000", "support", "x"]])
    first = llm_advisor._todays_cost_so_far()
    # Append more rows directly (bypassing the cache) -- a cached call
    # within the TTL window must NOT see this yet.
    with open(llm_advisor.USAGE_LOG_PATH, "a", newline="") as f:
        import csv
        csv.writer(f).writerow([f"{today}T02:00:00+00:00", "ETH", "LONG", "bear_case",
                                "claude-haiku-4-5-20251001", "100", "20", "0", "0",
                                "5.000000", "weak", "y"])
    second = llm_advisor._todays_cost_so_far()
    assert first == second == pytest.approx(1.0)   # still cached


def test_call_llm_skipped_once_daily_budget_reached(fake_anthropic, monkeypatch):
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    _write_usage_rows([[f"{today}T01:00:00+00:00", "BTC", "LONG", "conviction",
                        "claude-haiku-4-5-20251001", "100", "20", "0", "0",
                        f"{llm_advisor.DAILY_COST_BUDGET_USD:.6f}", "support", "x"]])
    result = llm_advisor._call_llm("ETH", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    assert result is None
    assert "client" not in fake_anthropic   # anthropic.Anthropic() never even instantiated


def test_call_llm_proceeds_when_under_budget(fake_anthropic, monkeypatch):
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    _write_usage_rows([[f"{today}T01:00:00+00:00", "BTC", "LONG", "conviction",
                        "claude-haiku-4-5-20251001", "100", "20", "0", "0",
                        "0.001000", "support", "x"]])
    llm_advisor._call_llm("ETH", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    assert len(fake_anthropic["client"].messages.calls) == 1


def test_budget_of_zero_disables_the_check_entirely(fake_anthropic, monkeypatch):
    monkeypatch.setattr(llm_advisor, "DAILY_COST_BUDGET_USD", 0.0)
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    _write_usage_rows([[f"{today}T01:00:00+00:00", "BTC", "LONG", "conviction",
                        "claude-haiku-4-5-20251001", "100", "20", "0", "0",
                        "999999.000000", "support", "x"]])
    llm_advisor._call_llm("ETH", "LONG", {}, "conviction", "conviction_assessment", "TASK 1")
    assert len(fake_anthropic["client"].messages.calls) == 1   # unlimited when disabled


# ============================================================
# 2026-10-23 revival: request shape on current models, refusal, wrong tool,
# and failures that announce themselves instead of going silent
# ============================================================

def test_request_uses_auto_tool_choice_and_room_for_thinking(monkeypatch):
    holder = _fake_anthropic_returning(monkeypatch, {"assessment": "neutral", "confidence": 0.5, "reasoning": "x"})
    llm_advisor._call_llm("SOL", "LONG", {}, "conviction", "conviction_assessment",
                          "TASK 1: use the conviction_assessment tool.")
    call = holder["client"].messages.calls[0]
    assert call["tool_choice"] == {"type": "auto"}          # forced choice can't combine with thinking
    assert call["max_tokens"] >= 1000
    assert call["output_config"] == {"effort": "low"}
    assert call["model"] == "claude-haiku-5-5"


def test_refusal_and_wrong_tool_are_no_ops(monkeypatch):
    import anthropic
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "fake-key-for-tests")
    fake = _FakeMessages({"assessment": "support", "confidence": 1.0, "reasoning": "x"})
    fake.create = lambda **kw: _FakeResponse({"assessment": "support"}, "conviction_assessment", stop_reason="refusal")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None: type("C", (), {"messages": fake})())
    assert llm_advisor._call_llm("SOL", "LONG", {}, "conviction", "conviction_assessment",
                                 "TASK 1: use the conviction_assessment tool.") is None
    fake.create = lambda **kw: _FakeResponse({"bear_case_strength": "strong"}, "bear_case_assessment")
    assert llm_advisor._call_llm("SOL", "LONG", {}, "conviction", "conviction_assessment",
                                 "TASK 1: use the conviction_assessment tool.") is None


def test_failure_alerts_once_then_stays_quiet(monkeypatch, capsys):
    import anthropic
    monkeypatch.setattr(llm_advisor, "ANTHROPIC_API_KEY", "dead-key")
    monkeypatch.setattr(llm_advisor, "_cache", {})
    monkeypatch.setattr(llm_advisor, "_failure_last", {})
    sent = []
    monkeypatch.setattr(llm_advisor, "FAILURE_ALERT", sent.append)

    def boom(**kw):
        raise RuntimeError("invalid x-api-key")
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key=None: type("C", (), {"messages": type("M", (), {"create": staticmethod(boom)})()})())
    r1 = llm_advisor.get_llm_conviction_adjustment("SOL", "LONG", {})
    r2 = llm_advisor.get_llm_bear_case_check("ETH", "SHORT", {})
    assert r1["conviction_mult"] == 1.0 and r2["conviction_mult"] == 1.0   # still fails open
    assert len(sent) == 1 and "FAILING" in sent[0] and "invalid x-api-key" in sent[0]
    assert "FAILING" in capsys.readouterr().out


# ============================================================
# quantile_levels_context: quantile_ladder.py levels fed to the reviewer
# ============================================================
from datetime import datetime, timezone

_LADDER_HDR = ("asset,horizon,as_of_utc,q10_price,q50_price,q90_price,long_stop_beyond_dip_q10,"
               "short_stop_beyond_spike_q90,model_q10_price,model_q50_price,model_q90_price\n")
_SR_HDR = ("asset,current_price,pivot_S1,pivot_S1_pct,pivot_S1_touches,pivot_R1,density_R1,"
           "key_S1,key_levels_valid_until,as_of_utc\n")
_NOW = datetime(2026, 11, 21, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def level_files(tmp_path, monkeypatch):
    lad, sr = tmp_path / "ladder.csv", tmp_path / "sr.csv"
    lad.write_text(_LADDER_HDR
                   + "BTC,1 day,2026-11-21 04:24,54000,56000,58000,53000,59000,54500,56100,57500\n"
                   + "BTC,1 week,2026-11-21 04:24,51000,55500,60000,50000,61000,,,\n"
                   + "kPEPE,1 day,2026-11-21 04:24,0.003,0.0032,0.0034,0.0029,0.0036,,,\n",
                   encoding="utf-8")
    sr.write_text(_SR_HDR + "BTC,56000,55000,-1.8,3,57900,58500,54800,2026-11-20,2026-11-21 04:24\n",
                  encoding="utf-8")
    monkeypatch.setattr(llm_advisor, "QUANTILE_LADDER_CSV", str(lad))
    monkeypatch.setattr(llm_advisor, "SUPPORT_RESISTANCE_CSV", str(sr))
    llm_advisor._csv_cache.clear()
    return lad, sr


def test_quantile_context_prefers_model_band_and_places_entry(level_files):
    ctx = llm_advisor.quantile_levels_context("BTC", 57000, now=_NOW)
    assert "54500" in ctx["quantile_1d_band"] and "57500" in ctx["quantile_1d_band"]
    assert "fitted model" in ctx["quantile_1d_band"]
    assert "entry sits at 83% of the q10-q90 range" in ctx["quantile_1d_band"]   # (57000-54500)/3000
    assert "long stop 53000" in ctx["quantile_1d_stops"] and "short stop 59000" in ctx["quantile_1d_stops"]
    assert "51000" in ctx["quantile_1w_band"] and "60000" in ctx["quantile_1w_band"]
    assert "not forecasts" in ctx["quantile_levels_note"] and "6h old" in ctx["quantile_levels_note"]


def test_quantile_context_nearest_sr_and_expired_key_levels_dropped(level_files):
    ctx = llm_advisor.quantile_levels_context("BTC", 57000, now=_NOW)
    assert ctx["nearest_resistance"].startswith("57900") and "pivot R1" in ctx["nearest_resistance"]
    # key_S1 54800 expired 2026-11-20, so the nearest support is the pivot at 55000
    assert ctx["nearest_support"].startswith("55000") and "pivot S1" in ctx["nearest_support"]


def test_quantile_context_empirical_band_when_no_model_and_case_insensitive(level_files):
    ctx = llm_advisor.quantile_levels_context("KPEPE", 0.0032, now=_NOW)
    assert "empirical" in ctx["quantile_1d_band"] and "nearest_support" not in ctx


@pytest.mark.parametrize("coin,entry,now", [
    ("BTC", 57000, datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc)),   # 3 days stale
    ("DOGE", 0.1, _NOW),                                                  # coin not in the file
    ("BTC", 0, _NOW), ("BTC", None, _NOW), ("BTC", "abc", _NOW),          # unusable entry
])
def test_quantile_context_empty_when_stale_unknown_or_bad_entry(level_files, coin, entry, now):
    assert llm_advisor.quantile_levels_context(coin, entry, now=now) == {}


def test_quantile_context_missing_files_fail_open(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_advisor, "QUANTILE_LADDER_CSV", str(tmp_path / "nope.csv"))
    llm_advisor._csv_cache.clear()
    assert llm_advisor.quantile_levels_context("BTC", 57000, now=_NOW) == {}


def test_quantile_context_reaches_the_prompt(level_files):
    ctx = {"strategy": "meanrevert", **llm_advisor.quantile_levels_context("BTC", 57000, now=_NOW)}
    msg = llm_advisor._build_user_message("BTC", "LONG", ctx, "TASK")
    assert "- quantile_1d_band: q10 54500" in msg and "- nearest_resistance: 57900" in msg
