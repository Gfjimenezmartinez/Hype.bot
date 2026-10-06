"""
Unit tests for dead_mans_switch.py -- previously untested despite every
path (arm, refuse-and-clear, disarm) being a real signed action against
the real account with no dry-run mode. No live network -- broker is a
fake stub throughout.
"""
import importlib
import time

dms = importlib.import_module("dead_mans_switch")


class _FakeBroker:
    def __init__(self, positions=None):
        self._positions = positions or {}
        self.schedule_cancel_calls = []

    def get_open_positions(self):
        return self._positions

    def schedule_cancel(self, cancel_at_ms):
        self.schedule_cancel_calls.append(cancel_at_ms)


def test_arm_refuses_and_clears_when_position_open(capsys):
    broker = _FakeBroker(positions={"BTC": {"szi": 1.0}})
    dms.arm(broker, 30)
    assert broker.schedule_cancel_calls == [None]   # cleared, not armed
    out = capsys.readouterr().out
    assert "refusing to arm" in out


def test_arm_succeeds_when_flat():
    broker = _FakeBroker(positions={})
    before = time.time()
    dms.arm(broker, 30)
    assert len(broker.schedule_cancel_calls) == 1
    cancel_at_ms = broker.schedule_cancel_calls[0]
    assert cancel_at_ms is not None
    expected_ms = int(before * 1000) + 30 * 60_000
    assert abs(cancel_at_ms - expected_ms) < 5000   # within 5s of expected


def test_arm_minutes_scales_correctly():
    broker = _FakeBroker(positions={})
    t0 = time.time()
    dms.arm(broker, 90)
    cancel_at_ms = broker.schedule_cancel_calls[0]
    assert abs(cancel_at_ms - (int(t0 * 1000) + 90 * 60_000)) < 5000


def test_disarm_always_clears_regardless_of_positions():
    broker = _FakeBroker(positions={"ETH": {"szi": -5.0}})
    dms.disarm(broker)
    assert broker.schedule_cancel_calls == [None]


def test_arm_with_multiple_positions_lists_all_in_message(capsys):
    broker = _FakeBroker(positions={"BTC": {}, "ETH": {}})
    dms.arm(broker, 15)
    out = capsys.readouterr().out
    assert "2 position(s)" in out
    assert "BTC" in out and "ETH" in out


def _extract_profile_choices(module) -> set:
    """Statically parses `module`'s source for the --profile argument's
    choices=[...] list, without executing main() (which would need real
    sys.argv/broker credentials) or string-matching exact formatting."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--profile"):
            for kw in node.keywords:
                if kw.arg == "choices":
                    return {elt.value for elt in kw.value.elts}
    return set()


def test_profile_choices_match_hyperliquid_broker_api_urls():
    # Regression: this choices list used to offer two retired profiles
    # (momentum, scalp) and was missing two real ones (fade, restart).
    # Parses the REAL script's source (not a copy retyped in this test)
    # so this only passes if dead_mans_switch.py itself stays in sync
    # with hyperliquid_broker.py's actual current profile set.
    import hyperliquid_broker as hb
    choices = _extract_profile_choices(dms)
    assert choices == set(hb._API_URLS)
