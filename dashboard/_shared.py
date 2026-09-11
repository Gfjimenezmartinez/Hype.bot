"""
================================================================
dashboard/_shared.py — Streamlit dashboard bootstrap + shared accessors
================================================================
Read-only. This module (and everything imported through it) may only call
hyperliquid_broker.py's read-only methods (get_equity, get_perps_equity,
get_open_positions, get_open_orders, get_fills_since) -- never
bracket_entry/take_profit/set_leverage/transfer_to_*. The dashboard adds
visibility, not control.

Reuses Script 29's own CSV loaders and grading/performance functions
(imported, not reimplemented) so the dashboard can never drift from what
the suite itself considers a win/loss/hit.
================================================================
"""

import os
import sys
from importlib import import_module

import streamlit as st

SUITE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

# Digit-prefixed module names aren't valid `import` targets -- same
# importlib pattern 30_live_executor.py already uses for Script 17.
_r29 = import_module("29_live_accuracy_check")
_r17 = import_module("17_trade_planner")
_r30 = import_module("30_live_executor")   # only for its read-only constants below -- see _shared.py's own module docstring
_scout = import_module("new_listing_sniper")   # Scout -- only for its read-only constants/log path below
_r54 = import_module("54_scalp_trader")   # Scalp -- only for its read-only constants/log columns below
_r59 = import_module("59_beta_hedge")   # Beta Hedge -- read-only analysis, see that script's own module docstring

generate_plan = _r17.generate_plan
apply_portfolio_risk_adjustments = _r17.apply_portfolio_risk_adjustments
gpd_var_levels = _r17.gpd_var_levels   # EVT/GPD fat-tailed disaster bound -- used for the Risk Desk's $ VaR95/VaR99
compute_beta = _r59.compute_beta
compute_portfolio_beta_hedge = _r59.compute_portfolio_beta_hedge
CAPITAL = _r17.CAPITAL   # generate_plan's own default capital, when no real equity is available
snapshot_status = _r29.snapshot_status
fetch_live_price = _r29.fetch_live_price
summarize_live_performance = _r29.summarize_live_performance

# Same thresholds Script 30 itself gates real execution on -- reused here
# (not re-declared) so the dashboard's "would this actually fill?" badge can
# never silently drift from what the live executor actually enforces.
HYPERLIQUID_MIN_NOTIONAL = _r30.HYPERLIQUID_MIN_NOTIONAL
MIN_TRADE_NOTIONAL_FLOOR = _r30.MIN_TRADE_NOTIONAL_FLOOR
MIN_TRADE_MARGIN_FLOOR = _r30.MIN_TRADE_MARGIN_FLOOR
MIN_EQUITY_FLOOR = _r30.MIN_EQUITY_FLOOR
MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT = _r30.MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT   # "main" profile's value -- see RISK_PROFILES for per-profile ceilings
RISK_PROFILES = _r30.RISK_PROFILES   # per-profile risk-tier presets (utilization ceiling, tranche-averaging, ...) -- see 30_live_executor.py

# Three risk-tiered bots (main/aggressive/conservative), each its own
# wallet/config file (hyperliquid_broker.py) and own order log
# (30_live_executor.py's --profile flag), plus testnet (Hyperliquid's
# sandbox) -- four fully separate accounts. A separate cached broker/log per
# profile here so a page can never accidentally blend two of them.
_LIVE_LOG_PATHS = {
    "main": _r29.LIVE_LOG_PATH,
    "aggressive": os.path.join(SUITE_DIR, "aggressive_orders_log.csv"),
    "conservative": os.path.join(SUITE_DIR, "conservative_orders_log.csv"),
    "testnet": os.path.join(SUITE_DIR, "testnet_orders_log.csv"),
}
_PROFILE_LABELS = {
    "main": "Main", "aggressive": "Aggressive", "conservative": "Conservative", "testnet": "Testnet",
}
_CONFIG_FILENAMES = {
    "main": "config.json", "aggressive": "config.aggressive.json",
    "conservative": "config.conservative.json", "testnet": "config.testnet.json",
    "scout": "config.scout.json",
}

# Scout (new_listing_sniper.py) is a genuinely separate, standalone bot --
# not one of the systematic RISK_PROFILES tiers (it never calls
# generate_plan) and its log has a different shape entirely (bet/trailing-
# stop rows, not planner-decision rows), so it deliberately isn't part of
# select_profile()'s picker or _LIVE_LOG_PATHS above. See
# dashboard/pages/5_Scout.py for its own dedicated view.
SCOUT_BET_SIZE_USD = _scout.BET_SIZE_USD
SCOUT_BUCKET_CAP_USD = _scout.BUCKET_CAP_USD


@st.cache_data(ttl=30)
def load_scout_log():
    return _scout._load_log()   # returns an empty frame with the right columns if no log yet


# Scalp (54_scalp_trader.py), unlike Scout, runs against the SAME four
# wallets/profiles as the systematic bot (30_live_executor.py) -- confirmed
# 2026-07-30 during the scalp/main coexistence bug investigation, e.g. the
# "main" profile's scalp log is main_scalp_orders_log.csv, same account as
# live_orders_log.csv. So it reuses select_profile()'s picker (like Blotter),
# not its own separate wallet page (unlike Scout).
SCALP_BET_SIZE_USD = _r54.BET_SIZE_USD
SCALP_BUCKET_CAP_USD = _r54.BUCKET_CAP_USD
SCALP_LOG_COLS = _r54.LOG_COLS
_SCALP_LOG_PATHS = {
    "main": os.path.join(SUITE_DIR, "main_scalp_orders_log.csv"),
    "aggressive": os.path.join(SUITE_DIR, "aggressive_scalp_orders_log.csv"),
    "conservative": os.path.join(SUITE_DIR, "conservative_scalp_orders_log.csv"),
    "testnet": os.path.join(SUITE_DIR, "testnet_scalp_orders_log.csv"),
}


def scalp_log_filename(profile: str) -> str:
    """Basename of the given profile's scalp-orders log -- shared by pages
    that reference it in a message, mirrors live_log_filename()."""
    return os.path.basename(_SCALP_LOG_PATHS[profile])


@st.cache_data(ttl=30)
def load_scalp_orders(profile: str = "main"):
    return _r29._load_csv_log(_SCALP_LOG_PATHS[profile], SCALP_LOG_COLS)


def config_filenames(profile: str):
    """(config_name, example_name) for the given profile -- shared by every
    page's "no config found" messaging so the mapping lives in one place."""
    name = _CONFIG_FILENAMES[profile]
    return name, f"{name}.example"


def live_log_filename(profile: str) -> str:
    """Basename of the given profile's live-orders log -- shared by pages
    that reference it in a message (e.g. "N unprotected rows in ...")."""
    return os.path.basename(_LIVE_LOG_PATHS[profile])


def select_profile() -> str:
    """Sidebar picker, same widget `key` on every page -- Streamlit's
    st.session_state keeps the choice in sync as the user navigates between
    pages (standard multipage pattern), so picking a profile on one page
    keeps it selected everywhere else."""
    labels = list(_PROFILE_LABELS.values())
    choice = st.sidebar.radio("Profile", labels, key="profile")
    return {v: k for k, v in _PROFILE_LABELS.items()}[choice]


@st.cache_resource
def get_broker(profile: str = "main"):
    """Cached singleton, one per profile. Returns (broker, None) on success,
    (None, error_message) on any failure -- surfacing the REAL exception
    (bad key, unreachable API, malformed config, ...) instead of collapsing
    every failure mode into one generic "not configured" message, which
    made a real, fixable error indistinguishable from simply never having
    set up the config file. The dashboard must still render either way, not
    crash -- callers show error_message via st.error/st.warning as
    appropriate."""
    from hyperliquid_broker import HyperliquidBroker
    try:
        return HyperliquidBroker(profile=profile), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


@st.cache_data(ttl=30)
def load_predictions():
    return _r29._load_log()


@st.cache_data(ttl=30)
def load_trade_outcomes():
    return _r29._load_trade_log()


@st.cache_data(ttl=30)
def load_live_orders(profile: str = "main"):
    return _r29._load_csv_log(_LIVE_LOG_PATHS[profile])


@st.cache_data(ttl=30)
def load_pairs_outcomes():
    return _r29._load_pairs_log()
