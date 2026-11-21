"""Measurement epoch for live-account performance reporting.

The active execution logs and main alternate-position state belong to the
current wallet only. Previous wallet records are retained in
logs_archive/new_wallet_reset_2026-11-10/; market-history caches and
wallet-independent research datasets are not reset.
"""
# 2026-11-10 NEW WALLET RESET: the previous wallet was confirmed flat with
# all orders canceled; its execution logs and position state were archived.
# The prior clean epoch (2026-10-09T19:26:05 UTC) belongs to that wallet.
CLEAN_DATA_START = "2026-11-10T05:41:17"   # UTC, naive; matches live-order timestamps
