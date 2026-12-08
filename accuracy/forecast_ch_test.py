#!/usr/bin/env python3
"""Roadmap step C (2026-12-07): a coronal-hole signal from EUV images, independent
of the magnetogram the model uses.

Data: HEK SPoCA coronal-hole detections (SDO/AIA 193 A), Jan-Dec 2026,
FutureCast/hek_ch_2026_20261207.json (8695 unique detections).  HEK showed a
~3 day publishing delay on 2026-12-07, so the feature is strictly causal with
LAT = 3 d: a forecast issued at t0 only uses detections observed before
t0 - LAT.  (LAT = 0.5 d is run as a "what if HEK were faster" reference.)

Feature (fixed in advance):
  each detection: observed t_obs, Stonyhurst longitude lon, latitude lat, area
  A (fraction of the visible hemisphere, area_atdiskcenter / 2 pi R_sun^2);
  holes with |lat| < 45 deg and -80 <= lon <= +20 deg; projected central-meridian
  crossing t_cm = t_obs - lon / 13.2 deg/day.  Per hole (frm_specificid), only
  its newest detection before the cutoff, if observed within the last 2 days
  before the cutoff.
  ch_fast(t) = sum A of holes with t_cm in [t - 3.5 d, t - 2.0 d]
  ch_slow(t) = sum A of holes with t_cm in [t - 5.0 d, t - 3.5 d]

Variants: base, ch, hinge, hinge_ch.  Protocol as forecast_gate_test.py:
Feb-Aug monthly cross-fit (reference), September scored with a model trained
on Feb-Aug, ONE confirming run on the 44 real Oct-Nov forecasts only if it
passes history.

    python forecast_ch_test.py check        # raw correlations first
    python forecast_ch_test.py history [LAT_DAYS]
    python forecast_ch_test.py confirm [LAT_DAYS]
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pickle
import sys

import numpy as np

import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
from eval_harness import BIN_S

H = fcx.H
HEK = "C:/Users/jaxon/OneDrive/Desktop/AWSRT/FutureCast/hek_ch_2026_20261207.json"
R_SUN_KM = 695700.0
ROT_DEG_PER_DAY = 13.2
NAMES = ("base", "ch", "hinge", "hinge_ch")
DAY = 86400.0


def unix(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()


def load_hek():
    r = json.load(open(HEK))
    u = {(x["frm_specificid"], x["event_starttime"]): x for x in r}
    rows = []
    hole_ids = {}
    for x in u.values():
        lat, lon = float(x["hgs_y"]), float(x["hgs_x"])
        if abs(lat) >= 45 or not (-80 <= lon <= 20) or not x.get("area_atdiskcenter"):
            continue
        t_obs = 0.5 * (unix(x["event_starttime"]) + unix(x["event_endtime"]))
        A = float(x["area_atdiskcenter"]) / (2 * np.pi * R_SUN_KM ** 2)
        hid = hole_ids.setdefault(x["frm_specificid"], len(hole_ids))
        rows.append((t_obs, t_obs - lon / ROT_DEG_PER_DAY * DAY, A, hid))
    a = np.array(sorted(rows))
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(int)


class CH:
    def __init__(self, lat_days):
        self.t_obs, self.t_cm, self.A, self.hid = load_hek()
        self.lat = lat_days * DAY
        self._cache = {}

    def snapshot(self, t0u):
        """Newest detection per hole observed in [cutoff - 2 d, cutoff]."""
        cut = t0u - self.lat
        key = int(cut // 3600)
        if key not in self._cache:
            m = (self.t_obs <= cut) & (self.t_obs >= cut - 2 * DAY)
            idx = np.nonzero(m)[0]
            newest = {}
            for i in idx:                       # sorted by t_obs: later overwrites
                newest[self.hid[i]] = i
            j = np.array(sorted(newest.values()), int)
            self._cache[key] = (self.t_cm[j], self.A[j]) if len(j) else (np.array([]), np.array([]))
        return self._cache[key]

    def features(self, t_bin, t0_bin):
        tcm, A = self.snapshot(t0_bin * BIN_S)
        tu = t_bin * BIN_S
        f = A[(tcm >= tu - 3.5 * DAY) & (tcm < tu - 2.0 * DAY)].sum()
        s = A[(tcm >= tu - 5.0 * DAY) & (tcm < tu - 3.5 * DAY)].sum()
        return 100 * f, 100 * s                  # percent of the hemisphere


def design(name, X, C):
    if name in ("hinge", "hinge_ch"):
        X = g.hinge(X)
    if name in ("ch", "hinge_ch"):
        X = np.c_[X, C]
    return X


def fit_all(X, y, C):
    return {n: g.wridge(design(n, X, C), y) for n in NAMES}


def predict(n, fits, X, C, L):
    return g.MIX[L] * g.wpred(design(n, X, C), fits[n]) + (1 - g.MIX[L]) * g.blend(X)


def rows(S, ch, lat_days):
    path = f"ch_rows_cache_lat{lat_days}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    R = {}
    for L in g.LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        C = np.array([ch.features(x, x - L * H) for x in t])
        R[L] = (X, y, np.array([g.month(x) for x in t]), C, t)
        print(f"  lead {L:2d} h: {len(y)} rows, ch_fast>0 in {100 * np.mean(C[:, 0] > 0):.0f}%", flush=True)
    with open(path, "wb") as f:
        pickle.dump(R, f)
    return R


def check(lat_days=3.0):
    S = fcx.Series(fe.load_series(g.SERIES))
    R = rows(S, CH(lat_days), lat_days)
    for L in (24, 48):
        X, y, mo, C, t = R[L]
        raw, p27 = X[:, g.I["raw"]], X[:, g.I["p27"]]
        print(f"lead {L} h (Feb-Sep, n {len(y)}): corr(ch_fast, measured) {np.corrcoef(C[:, 0], y)[0, 1]:+.2f}  "
              f"corr(ch_slow, measured) {np.corrcoef(C[:, 1], y)[0, 1]:+.2f}  | corr(ch_fast, measured - raw) "
              f"{np.corrcoef(C[:, 0], y - raw)[0, 1]:+.2f}  corr(ch_fast, measured - p27) {np.corrcoef(C[:, 0], y - p27)[0, 1]:+.2f}  "
              f"| corr(raw, measured) {np.corrcoef(raw, y)[0, 1]:+.2f}")


def history(lat_days=3.0):
    S = fcx.Series(fe.load_series(g.SERIES))
    R = rows(S, CH(lat_days), lat_days)
    res = {}
    for L in g.LEADS:
        X, y, mo, C, _ = R[L]
        folds = [("cv", (mo != m) & (mo <= 8), mo == m) for m in range(1, 9)] + [("sep", mo <= 8, mo == 9)]
        for span, tr, te in folds:
            if not te.any():
                continue
            fits = fit_all(X[tr], y[tr], C[tr])
            for n in NAMES:
                a = res.setdefault((span, n), [[], [], []])
                a[0].append(y[te]); a[1].append(predict(n, fits, X[te], C[te], L)); a[2].append(X[te][:, g.I["raw"]])
    print(f"LAT = {lat_days} d")
    for span, lab in (("cv", "FEB-AUG CROSS-FITTED"), ("sep", "SEPTEMBER (trained on Feb-Aug)")):
        print(f"\n{lab}, leads 12-48 h:")
        for n in NAMES:
            print(f"  {n:10} {g.fmt(g.score(*(np.concatenate(x) for x in res[(span, n)])))}")


def confirm(lat_days=3.0):
    S = fcx.Series(fe.load_series(g.SERIES))
    ch = CH(lat_days)
    R = rows(S, ch, lat_days)
    fits = {L: fit_all(R[L][0], R[L][1], R[L][3]) for L in g.LEADS}
    acc = {n: [[], [], []] for n in NAMES}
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
                X, C = np.array([[f[k] for k in g.FEAT]]), np.array([ch.features(tt, b0)])
                for n in NAMES:
                    acc[n][0].append(S.v[tt]); acc[n][1].append(float(predict(n, fits[L], X, C, L)[0]))
                    acc[n][2].append(f["raw"])
    print(f"\nCONFIRM (LAT = {lat_days} d): 44 real Oct-Nov forecasts (trained before Oct 1), leads 12-48 h:")
    for n in NAMES:
        print(f"  {n:10} {g.fmt(g.score(*(np.array(a) for a in acc[n])))}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    lat = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    {"check": check, "history": history, "confirm": confirm}[sys.argv[1]](lat)
