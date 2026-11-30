"""Measurements past the end of earth.json, from the measurement archive.

earth.json (rtsw_products.py) keeps observations only within a day of the
website model's last output, so whenever that model stalls (an outage, a
stuck magnetogram feed) the forecast would lose its measurements too,
although SWPC is still arriving.  The measurement archive the dashboard is
built from (fetch_insitu.py: MagConnectivity/input/insitu/earth/<year>.npz,
1-minute t_unix, v_kms, n_cc, b_nT, bz_nT, T_K) is updated on its own, so
this appends whatever it has after earth.json's last observation, thinned
the same way read_obs thins it: the median per 10-minute bin, stamped at the
mean time of the bin's samples (kept inside the bin).  Earlier observations are left exactly as
earth.json has them.
"""
from __future__ import annotations

import datetime as dt
import glob
import os

import numpy as np

BIN_S = 600
DEFAULT_DIR = "/data/clear/Website_CLEAR/Website/MagConnectivity/input/insitu/earth"
FIELDS = {"v": "v_kms", "n": "n_cc", "b": "b_nT", "bz": "bz_nT", "T": "T_K"}


def extend_obs(doc, insitu_dir=DEFAULT_DIR, until=None):
    """Append archive measurements after the last observation in doc["obs"]
    (in place).  until: ignore samples after this unix time (replays).
    Returns the number of 10-minute bins added; 0 when the archive is
    missing or has nothing newer."""
    o = doc["obs"]
    times = [t for t, v in zip(o["t"], o["v"]) if v is not None]
    if not times:
        return 0
    last_bin = round(max(times) / BIN_S)
    y0 = dt.datetime.fromtimestamp(max(times), dt.timezone.utc).year
    paths = [p for p in sorted(glob.glob(os.path.join(insitu_dir, "*.npz")))
             if os.path.basename(p)[:4].isdigit() and int(os.path.basename(p)[:4]) >= y0]
    if not paths:
        return 0
    cols = {k: [] for k in ("t_unix",) + tuple(FIELDS.values())}
    for p in paths:
        try:
            d = np.load(p)
        except (OSError, ValueError):
            continue
        n = d["t_unix"].size
        for k in cols:
            cols[k].append(d[k].astype(float) if k in d else np.full(n, np.nan))
    if not cols["t_unix"]:
        return 0
    a = {k: np.concatenate(v) for k, v in cols.items()}
    t = a["t_unix"]
    m = np.isfinite(t) & np.isfinite(a["v_kms"]) & (a["v_kms"] > 0) & (np.floor(t / BIN_S) > last_bin)
    if until is not None:
        m &= t <= until
    if not m.any():
        return 0
    t = t[m]
    k = np.floor(t / BIN_S).astype(int)
    order = np.argsort(t, kind="stable")
    t, k = t[order], k[order]
    vals = {x: a[f][m][order] for x, f in FIELDS.items()}
    n0 = len(o["t"])
    others = [f for f in o if isinstance(o[f], list) and len(o[f]) == n0 and f != "t" and f not in FIELDS]
    added = 0
    for b in np.unique(k):
        sel = k == b
        # the bin's mean time, kept inside the bin so it maps back to it
        o["t"].append(float(min(t[sel].mean(), b * BIN_S + BIN_S / 2 - 1)))
        for x, col in vals.items():
            good = col[sel][np.isfinite(col[sel])]
            if x in o:
                o[x].append(float(np.median(good)) if good.size else None)
        for f in others:
            o[f].append(None)
        added += 1
    o["extended_from"] = float(max(times))
    return added
