#!/usr/bin/env python3
"""P step 1 (2026-12-07): signal check. "Is Earth's wind coming from inside a hole?"

Lulu's MagConnectivity ballistic runs (results/ballistic/runs/YYYY/MM/DD/HHMM/run.json,
every 30 min, PFSS on GONG) give, for the wind reaching Earth at each epoch, an
ensemble of photospheric footpoints (Carrington lon/lat, weight).  HEK SPoCA
coronal holes (AIA 193) are put in Carrington longitude with the map L0 of the
nearest GONG map (stepped at 360/27.2753 deg/day; checked: the plain formula is
off by up to 3 deg, this is < 1 deg).

Per epoch e (fixed in advance):
  holes = newest detection per hole observed in [e - 10 d, e - 3 d] (HEK delay as v1.2)
  hole radius = sqrt(area_atdiskcenter / pi) / R_sun (deg)
  fin   = weight of footpoints inside any hole (great-circle distance < radius)
  dedge = weighted mean of (distance to nearest hole centre - its radius), clipped
          to [-10, 30] deg  (negative = inside, WSA's "distance from the hole edge")
  also the PFSS ensemble's own: landed fraction, spread, ambiguous
Compared with the measured speed at e and with what the correction already has:
the real-time model at e (raw) and last rotation (p27).  Feb-Sep only (Oct-Dec untouched).

    python conn_hole_check.py CONN_DIR
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys

import numpy as np

import forecast_ch_test as c1
import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
from eval_harness import BIN_S

DAY = 86400.0
SYN = 360.0 / 27.2753


def utc(s):
    return dt.datetime.fromisoformat(s.replace("Z", "")).replace(tzinfo=dt.timezone.utc).timestamp()


def load_conn(root):
    ep, maps = [], {}
    for f in sorted(glob.glob(os.path.join(root, "runs", "2026", "*", "*", "*", "run.json"))):
        d = json.load(open(f))
        m = d["map"]
        maps[utc(m["map_time"])] = m["L0"]
        e = d["targets"].get("Earth")
        if not e or not e.get("members"):
            continue
        mem = np.array([[x["lon"], x["lat"], x["w"]] for x in e["members"]])
        ep.append((utc(d["epoch"]), mem, e.get("landed", np.nan), e.get("spread_deg") or 0.0, float(e.get("ambiguous", False))))
    mt = np.array(sorted(maps)); ml = np.array([maps[t] for t in mt])
    return ep, mt, ml


def l0_at(t, mt, ml):
    i = np.clip(np.searchsorted(mt, t), 1, len(mt) - 1)
    i = np.where(np.abs(mt[i - 1] - t) < np.abs(mt[i] - t), i - 1, i)
    return (ml[i] - SYN * (t - mt[i]) / DAY) % 360


def load_holes(mt, ml):
    r = json.load(open(c1.HEK))
    u = {(x["frm_specificid"], x["event_starttime"]): x for x in r}
    rows, ids = [], {}
    for x in u.values():
        if not x.get("area_atdiskcenter") or abs(float(x["hgs_x"])) > 80:
            continue
        t = 0.5 * (c1.unix(x["event_starttime"]) + c1.unix(x["event_endtime"]))
        rad = np.degrees(np.sqrt(float(x["area_atdiskcenter"]) / np.pi) / c1.R_SUN_KM)
        rows.append((t, (float(x["hgs_x"]) + l0_at(np.array([t]), mt, ml)[0]) % 360, float(x["hgs_y"]), rad,
                     ids.setdefault(x["frm_specificid"], len(ids))))
    return np.array(sorted(rows))


def gc(lon1, lat1, lon2, lat2):
    l1, b1, l2, b2 = map(np.radians, (lon1, lat1, lon2, lat2))
    c = np.sin(b1) * np.sin(b2) + np.cos(b1) * np.cos(b2) * np.cos(l1 - l2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def feats(e, mem, H_):
    sel = (H_[:, 0] >= e - 10 * DAY) & (H_[:, 0] <= e - 3 * DAY)
    if not sel.any():
        return 0.0, 30.0
    newest = {}
    for i in np.nonzero(sel)[0]:
        newest[int(H_[i, 4])] = i
    h = H_[list(newest.values())]
    d = gc(mem[:, 0][:, None], mem[:, 1][:, None], h[:, 1][None], h[:, 2][None]) - h[:, 3][None]
    dm = d.min(axis=1)
    w = mem[:, 2] / mem[:, 2].sum()
    return float(w[dm < 0].sum()), float(np.clip(w @ dm, -10, 30))


def main(root):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ep, mt, ml = load_conn(root)
    H_ = load_holes(mt, ml)
    S = fcx.Series(fe.load_series(g.SERIES))
    rows = []
    for t, mem, landed, spread, amb in ep:
        k = round(t / BIN_S)
        if not (g.ubin("2026-02-01") <= k < g.T_TEST) or k not in S.v or k not in S.model:
            continue
        p27 = S.last(S.v, k - fcx.ROT, back=3)
        if p27 is None:
            continue
        fin, de = feats(t, mem, H_)
        rows.append((S.v[k], S.model[k], p27, fin, de, landed, spread, amb))
    a = np.array(rows)
    v, raw, p27, fin, de, landed, spread, amb = a.T
    print(f"Feb-Sep epochs: {len(a)};  footpoints inside a hole (fin > 0.5): {100 * np.mean(fin > 0.5):.1f}%;"
          f"  dedge median {np.median(de):.1f} deg")
    for lab, x in (("fin (inside hole)", fin), ("-dedge (closer/inside)", -de), ("landed", landed), ("spread", spread)):
        print(f"  {lab:24} corr with measured {np.corrcoef(x, v)[0, 1]:+.2f} | with measured-raw {np.corrcoef(x, v - raw)[0, 1]:+.2f}"
              f" | with measured-p27 {np.corrcoef(x, v - p27)[0, 1]:+.2f}")
    print(f"  reference: corr(raw, measured) {np.corrcoef(raw, v)[0, 1]:+.2f}, corr(p27, measured) {np.corrcoef(p27, v)[0, 1]:+.2f}")
    print("\n  measured speed by distance from the nearest hole edge (dedge):")
    for lo, hi in ((-10, 0), (0, 5), (5, 10), (10, 20), (20, 30.1)):
        m = (de >= lo) & (de < hi)
        if m.any():
            print(f"    {lo:4d} .. {hi:4.0f} deg  n {m.sum():5d}  measured {v[m].mean():5.0f}  raw {raw[m].mean():5.0f}  "
                  f"p27 {p27[m].mean():5.0f}  fast(>=500) {100 * np.mean(v[m] >= 500):4.1f}%")
    # does it add to what the correction has? R^2 of measured on [raw, p27] vs [raw, p27, fin, dedge]
    def r2(X):
        A = np.c_[X, np.ones(len(v))]
        c = np.linalg.lstsq(A, v, rcond=None)[0]
        return 1 - np.var(v - A @ c) / np.var(v)
    print(f"\n  R^2 measured ~ raw + p27: {r2(np.c_[raw, p27]):.3f}  | + fin, dedge: {r2(np.c_[raw, p27, fin, de]):.3f}"
          f"  | + landed, spread: {r2(np.c_[raw, p27, fin, de, landed, spread]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
