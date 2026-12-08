#!/usr/bin/env python3
"""E4 (2026-12-07): refined coronal-hole signal.  forecast_ch_test.py helped fast
wind but added false alarms in slow wind (September).  Refinement, fixed in
advance and CHOSEN ON FEB-AUG CROSS-FIT ONLY (September was already seen for the
hole idea, so it is printed for reference only):

  weight each hole by closeness to Earth's heliographic latitude B0(t)
      w = exp(-((lat - B0) / sigma)^2),  sigma in {10, 20} deg
  drop holes smaller than A_min in {0, 0.2, 0.5} % of the visible hemisphere
  B0(t) ~ 7.25 sin(2 pi (doy - 158) / 365.25) deg

Same causal snapshot as forecast_ch_test.py (LAT = 3 d HEK delay, projected
central-meridian crossing, fast window 2-3.5 d, slow window 3.5-5 d).
The chosen setting (lowest CV MAE for hinge_ch) gets ONE Oct-Nov run.

    python forecast_ch2_test.py history
    python forecast_ch2_test.py confirm
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import sys

import numpy as np

import forecast_ch_test as c1
import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
from eval_harness import BIN_S

H, DAY = fcx.H, c1.DAY
LAT_DAYS = 3.0
GRID = [(s, a) for s in (10, 20) for a in (0.0, 0.2, 0.5)]
NAMES = ("base", "hinge", "ch", "hinge_ch")
CACHE = "ch2_rows_cache.pkl"


def b0_deg(tu):
    d = dt.datetime.fromtimestamp(tu, dt.timezone.utc)
    return 7.25 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 158) / 365.25)


def load():
    r = json.load(open(c1.HEK))
    u = {(x["frm_specificid"], x["event_starttime"]): x for x in r}
    rows, ids = [], {}
    for x in u.values():
        lat, lon = float(x["hgs_y"]), float(x["hgs_x"])
        if abs(lat) >= 45 or not (-80 <= lon <= 20) or not x.get("area_atdiskcenter"):
            continue
        t = 0.5 * (c1.unix(x["event_starttime"]) + c1.unix(x["event_endtime"]))
        rows.append((t, t - lon / c1.ROT_DEG_PER_DAY * DAY,
                     100 * float(x["area_atdiskcenter"]) / (2 * np.pi * c1.R_SUN_KM ** 2), lat,
                     ids.setdefault(x["frm_specificid"], len(ids))))
    return np.array(sorted(rows))


class CH2:
    def __init__(self):
        a = load()
        self.t, self.tcm, self.A, self.lat, self.hid = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(int)
        self.cache = {}

    def snap(self, t0u):
        cut = t0u - LAT_DAYS * DAY
        k = int(cut // 3600)
        if k not in self.cache:
            idx = np.nonzero((self.t <= cut) & (self.t >= cut - 2 * DAY))[0]
            newest = {}
            for i in idx:
                newest[self.hid[i]] = i
            self.cache[k] = np.array(sorted(newest.values()), int)
        return self.cache[k]

    def feats(self, t_bin, t0_bin):
        j = self.snap(t0_bin * BIN_S)
        tu = t_bin * BIN_S
        out = []
        if not len(j):
            return np.zeros(2 * len(GRID))
        tcm, A, lat = self.tcm[j], self.A[j], self.lat[j]
        b0 = b0_deg(tu - 3 * DAY)
        fw = (tcm >= tu - 3.5 * DAY) & (tcm < tu - 2.0 * DAY)
        sw = (tcm >= tu - 5.0 * DAY) & (tcm < tu - 3.5 * DAY)
        for s, amin in GRID:
            w = A * np.exp(-((lat - b0) / s) ** 2) * (A >= amin)
            out += [w[fw].sum(), w[sw].sum()]
        return np.array(out)


def rows(S):
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    ch = CH2()
    R = {}
    for L in g.LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        R[L] = (X, y, np.array([g.month(x) for x in t]), np.array([ch.feats(x, x - L * H) for x in t]))
        print(f"  lead {L:2d} h: {len(y)} rows", flush=True)
    with open(CACHE, "wb") as f:
        pickle.dump(R, f)
    return R


def design(n, X, C):
    if n in ("hinge", "hinge_ch"):
        X = g.hinge(X)
    if n in ("ch", "hinge_ch"):
        X = np.c_[X, C]
    return X


def run_span(R, gi, span_folds):
    res = {}
    for L in g.LEADS:
        X, y, mo, CC = R[L]
        C = CC[:, 2 * gi:2 * gi + 2]
        for span, tr, te in span_folds(mo):
            if not te.any():
                continue
            for n in NAMES:
                m = g.wridge(design(n, X[tr], C[tr]), y[tr])
                p = g.MIX[L] * g.wpred(design(n, X[te], C[te]), m) + (1 - g.MIX[L]) * g.blend(X[te])
                a = res.setdefault((span, n), [[], [], []])
                a[0].append(y[te]); a[1].append(p); a[2].append(X[te][:, g.I["raw"]])
    return {k: g.score(*(np.concatenate(x) for x in v)) for k, v in res.items()}


def folds(mo):
    return [("cv", (mo != m) & (mo <= 8), mo == m) for m in range(1, 9)] + [("sep", mo <= 8, mo == 9)]


def history():
    S = fcx.Series(fe.load_series(g.SERIES))
    R = rows(S)
    best = None
    print("FEB-AUG CROSS-FITTED (choice) | September (reference only, already seen for the hole idea)")
    for gi, (s, a) in enumerate(GRID):
        sc = run_span(R, gi, folds)
        if gi == 0:
            for n in ("base", "hinge"):
                print(f"  {n:24} CV {g.fmt(sc[('cv', n)])}\n  {'':24} Sep {g.fmt(sc[('sep', n)])}")
        for n in ("ch", "hinge_ch"):
            lab = f"{n} sigma{s} Amin{a}"
            print(f"  {lab:24} CV {g.fmt(sc[('cv', n)])}\n  {'':24} Sep {g.fmt(sc[('sep', n)])}")
        if best is None or sc[("cv", "hinge_ch")]["mae"] < best[0]:
            best = (sc[("cv", "hinge_ch")]["mae"], gi)
    print(f"\nCHOSEN on CV (lowest hinge_ch MAE): sigma {GRID[best[1]][0]}, A_min {GRID[best[1]][1]}")
    with open("ch2_choice.pkl", "wb") as f:
        pickle.dump(best[1], f)


def confirm():
    with open("ch2_choice.pkl", "rb") as f:
        gi = pickle.load(f)
    S = fcx.Series(fe.load_series(g.SERIES))
    R = rows(S)
    ch = CH2()
    fits = {}
    for L in g.LEADS:
        X, y, mo, CC = R[L]
        C = CC[:, 2 * gi:2 * gi + 2]
        fits[L] = {n: g.wridge(design(n, X, C), y) for n in NAMES}
    acc = {n: [[], [], []] for n in NAMES}
    runs = []
    for fc in fe.load_forecasts(g.D_FORECASTS):
        at = fcx.forecast_model_at(S, fc)
        b0 = fc["issue_bin"]
        for L in g.LEADS:
            for tt in range(b0 + L * H - 1, b0 + L * H + 2):
                if tt not in S.v or tt > b0 + 48 * H:
                    continue
                f = fcx.features(S, at, tt, b0)
                if f is None:
                    continue
                X = np.array([[f[k] for k in g.FEAT]])
                C = ch.feats(tt, b0)[None, 2 * gi:2 * gi + 2]
                runs.append(fc["name"])
                for n in NAMES:
                    p = g.MIX[L] * g.wpred(design(n, X, C), fits[L][n]) + (1 - g.MIX[L]) * g.blend(X)
                    acc[n][0].append(S.v[tt]); acc[n][1].append(float(p[0])); acc[n][2].append(f["raw"])
    print(f"\nCONFIRM sigma {GRID[gi][0]} A_min {GRID[gi][1]}: 44 real Oct-Nov forecasts (trained before Oct 1), leads 12-48 h:")
    for n in NAMES:
        print(f"  {n:10} {g.fmt(g.score(*(np.array(a) for a in acc[n])))}")
    # paired bootstrap over whole forecasts: MAE(variant) - MAE(base)
    runs = np.array(runs); u = np.unique(runs); rng = np.random.default_rng(0)
    o = np.array(acc["base"][0]); idx = {r: np.nonzero(runs == r)[0] for r in u}
    print(f"\npaired bootstrap over the {len(u)} forecasts (2000 draws), MAE difference vs base, 90% interval:")
    for n in NAMES[1:]:
        d = np.abs(np.array(acc[n][1]) - o) - np.abs(np.array(acc["base"][1]) - o)
        bs = [d[np.concatenate([idx[r] for r in rng.choice(u, len(u))])].mean() for _ in range(2000)]
        print(f"  {n:10} {d.mean():+5.2f} km/s  [{np.percentile(bs, 5):+5.2f}, {np.percentile(bs, 95):+5.2f}]  "
              f"better in {100 * np.mean(np.array(bs) < 0):.0f}% of draws")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    {"history": history, "confirm": confirm}[sys.argv[1]]()
