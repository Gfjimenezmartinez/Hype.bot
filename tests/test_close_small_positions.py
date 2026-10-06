"""
Unit tests for close_small_positions.py -- previously untested despite
placing real reduce-only market closes against the real account
(--confirm). No live network -- broker is a fake stub throughout.
"""
import importlib

csp = importlib.import_module("close_small_positions")


def _pos(margin, side="LONG", value=None, upnl=0.0):
    return {"side": side, "margin_used": margin, "position_value": value or margin * 3, "unrealized_pnl": upnl}


class _FakeBroker:
    def __init__(self, positions=None, close_should_fail_for=None):
        self._positions = positions or {}
        self._close_should_fail_for = close_should_fail_for or set()
        self.closed = []

    def get_open_positions(self):
        return self._positions

    def market_close(self, coin):
        if coin in self._close_should_fail_for:
            raise RuntimeError(f"exchange rejected close for {coin}")
        self.closed.append(coin)
        return {"status": "ok", "coin": coin}


# ============================================================
# find_small_positions
# ============================================================

def test_find_small_positions_filters_below_threshold():
    broker = _FakeBroker(positions={"BTC": _pos(5.0), "ETH": _pos(50.0)})
    small = csp.find_small_positions(broker, min_margin=10.0)
    assert list(small.keys()) == ["BTC"]


def test_find_small_positions_no_positions_under_threshold():
    broker = _FakeBroker(positions={"ETH": _pos(50.0)})
    assert csp.find_small_positions(broker, min_margin=10.0) == {}


def test_find_small_positions_boundary_is_strictly_less_than():
    broker = _FakeBroker(positions={"BTC": _pos(10.0)})   # exactly at threshold
    assert csp.find_small_positions(broker, min_margin=10.0) == {}


def test_find_small_positions_empty_book():
    broker = _FakeBroker(positions={})
    assert csp.find_small_positions(broker, min_margin=10.0) == {}


# ============================================================
# close_positions -- one coin's failure must not stop the rest
# ============================================================

def test_close_positions_closes_every_coin():
    broker = _FakeBroker(positions={"BTC": _pos(5.0), "ETH": _pos(3.0)})
    small = csp.find_small_positions(broker, min_margin=10.0)
    results = csp.close_positions(broker, small)
    assert set(broker.closed) == {"BTC", "ETH"}
    assert results == {"BTC": "closed", "ETH": "closed"}


def test_close_positions_one_failure_does_not_block_the_rest():
    broker = _FakeBroker(positions={"BTC": _pos(5.0), "ETH": _pos(3.0)},
                         close_should_fail_for={"BTC"})
    small = csp.find_small_positions(broker, min_margin=10.0)
    results = csp.close_positions(broker, small)
    assert broker.closed == ["ETH"]   # BTC failed, ETH still attempted and succeeded
    assert "exchange rejected close" in results["BTC"]
    assert results["ETH"] == "closed"


def test_close_positions_empty_dict_is_noop():
    broker = _FakeBroker(positions={})
    assert csp.close_positions(broker, {}) == {}
    assert broker.closed == []


# ============================================================
# print_table -- doesn't crash on the real position dict shape
# ============================================================

def test_print_table_does_not_raise(capsys):
    small = {"BTC": _pos(5.0, side="SHORT", value=15.0, upnl=-0.5)}
    csp.print_table(small)
    out = capsys.readouterr().out
    assert "BTC" in out and "SHORT" in out


# ============================================================
# --profile choices stay in sync with hyperliquid_broker's real profiles
# ============================================================

def _extract_profile_choices(module) -> set:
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
    # Regression: this list used to offer two retired profiles (momentum,
    # scalp) and was missing two real ones (fade, restart).
    import hyperliquid_broker as hb
    assert _extract_profile_choices(csp) == set(hb._API_URLS)
