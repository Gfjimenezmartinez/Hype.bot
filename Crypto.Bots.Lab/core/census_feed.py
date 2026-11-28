"""Read the positioning census the collectors publish (collectors/census.py ->
~/.cryptobotslab/collect/census_latest.json, rewritten every 5 minutes).

latest(max_age_s) -> (ts, {coin: row}) or (None, {}) if the file is missing or stale,
so a bot skips its cycle instead of trading on an old map. Row fields: mark, oi_ntl,
tracked_long/short, coverage, n_long/short, lev_long/short, liqL_1/2/5 (long
liquidations within 1/2/5% BELOW mark), liqS_1/2/5 (shorts ABOVE), smart_net, smart_n,
liq_bins {"L-3": usd, "S5": usd} -- bin k covers [k*bin, (k+1)*bin) of mark.
"""
import json
import os
import time


def path():
    from collectors.store import collect_root
    return os.path.join(collect_root(), "census_latest.json")


def latest(max_age_s=900):
    p = path()
    try:
        d = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None, {}
    if time.time() - d.get("ts", 0) > max_age_s:
        return None, {}
    return d["ts"], d.get("coins", {})


def bin_width():
    try:
        return json.load(open(path(), encoding="utf-8")).get("bin", 0.0025)
    except (OSError, ValueError):
        return 0.0025
