"""Anti-bots b85-b87 (added 2026-11-29): parent trades mirrored."""
import pytest

from core import anti
from test_strategies import load

PAIRS = {"b85_anti_capitulation": "b13_capitulation_reversal", "b86_anti_zfade": "b5_xsec_zfade",
         "b87_anti_mayne": "b29_mayne_monday_range"}


def test_mirror_swaps_stop_and_target_and_flips_side():
    assert anti.mirror(1, 100.0, 95.0, 103.0) == (-1, 103.0, 95.0)        # long -> short, stop at old target
    assert anti.mirror(-1, 100.0, 104.0, 98.0) == (1, 98.0, 104.0)
    assert anti.mirror(1, 100.0, 94.0, None) == (-1, 106.0, 94.0)         # no target: same distance, other side


def test_wrapper_emits_the_mirrored_trade():
    calls = []

    class Ctx:
        now = "t"

        def emit(self, coin, side, px, stop, risk_pct, target=None, tag="", meta=None, **kw):
            calls.append((coin, side, px, stop, target, tag, meta, kw))
            return "m", "s"

    w = anti.Mirrored(Ctx())
    assert w.emit("SOL", 1, 100.0, 95.0, 0.01, target=103.0, tag="fade", time_stop_h=12, meta={"x": 1}) == ("m", "s")
    coin, side, px, stop, target, tag, meta, kw = calls[0]
    assert (side, stop, target, tag) == (-1, 103.0, 95.0, "anti_fade")
    assert meta["parent_side"] == 1 and meta["x"] == 1 and kw["time_stop_h"] == 12
    assert w.now == "t"


@pytest.mark.parametrize("anti_bot,parent", PAIRS.items())
def test_anti_bot_keeps_the_parent_config_and_has_no_manage(anti_bot, parent):
    a, p = load(anti_bot), load(parent)
    assert a.CONFIG == p.CONFIG
    assert not hasattr(a, "manage")              # the parent's stop moves are for its own direction


@pytest.mark.parametrize("anti_bot,parent", [("b112_anti_chart_patterns", "b98_chart_patterns"),
                                             ("b113_anti_momentum", "b7_momentum")])
def test_more_anti_bots_keep_parent_config(anti_bot, parent):
    a, p = load(anti_bot), load(parent)
    assert a.CONFIG == p.CONFIG and not hasattr(a, "manage")


def test_b114_mirrors_the_pairs_package():
    m = load("b114_anti_pairs_kalman")
    sig = {"dir": 1, "beta": 1.2, "stop": -0.08, "target": 0.0, "entry": -0.05}
    mm = m.mirror(sig)
    assert (mm["dir"], mm["stop"], mm["target"]) == (-1, 0.0, -0.08) and mm["beta"] == 1.2
    t = m.b97.net_targets({"A/B": dict(mm, a="A", b="B")}, 10_000, m.CONFIG)
    assert t["A"] < 0 and t["B"] > 0                     # short A, long beta x B: the spread keeps falling
    assert t["A"] == pytest.approx(-0.01 * 10_000 / 0.05)
    assert load("b97_pairs_kalman").TAG == "pairs_kalman"   # the real b97 is untouched
