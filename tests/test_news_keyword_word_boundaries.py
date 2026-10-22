"""
News keywords match whole words only (2026-10-07). Substring matching turned
"issues"->"sues", "warn"->"war", "hackathon"->"hack", "coupon"->"coup" into
bearish signals the bot force-closed positions on.
"""
import pytest

import news_feed as nf


@pytest.mark.parametrize("title,kws", [
    ("pendle issues new token", nf.IMPACT_BEARISH_KEYWORDS),
    ("protocol pursued by regulators? no", nf.IMPACT_BEARISH_KEYWORDS),
    ("solana hackathon winners announced", nf.IMPACT_BEARISH_KEYWORDS),
    ("analysts warn of volatility", nf.GEOPOLITICAL_RISK_OFF_KEYWORDS),
    ("staking rewards move toward new software", nf.GEOPOLITICAL_RISK_OFF_KEYWORDS),
    ("exchange offers coupon to recoup users", nf.GEOPOLITICAL_RISK_OFF_KEYWORDS),
    ("soldier of fortune fund launches", nf.SELL_VERBS),
])
def test_substring_false_positives_no_longer_match(title, kws):
    assert not any(nf._has(k, title) for k in kws)


@pytest.mark.parametrize("title,kws", [
    ("exchange hacked for $40m", nf.IMPACT_BEARISH_KEYWORDS),
    ("sec sues token issuer", nf.IMPACT_BEARISH_KEYWORDS),
    ("war breaks out, markets slide", nf.GEOPOLITICAL_RISK_OFF_KEYWORDS),
    ("whale accumulating eth again", nf.BUY_VERBS),          # stem keyword
    ("talks de-escalate border tensions", nf.GEOPOLITICAL_RISK_ON_KEYWORDS),  # stem
    ("fund sold 10k btc", nf.SELL_VERBS),
])
def test_real_hits_still_match(title, kws):
    assert any(nf._has(k, title) for k in kws)


@pytest.mark.parametrize("title,hit", [
    ("The SEC said on Tuesday", True), ("SEC sues Coinbase", True), ("SEC, CFTC agree", True),
    ("second quarter earnings", False), ("secure wallet launch", False), ("SEC's new chair", True),
])
def test_sec_keyword_matches_as_a_word(title, hit):
    """2026-10-22: "sec " (trailing space) never matched once _has added its
    word-boundary lookahead -- the char after the space is a letter."""
    assert nf._has("sec", title.lower()) is hit
