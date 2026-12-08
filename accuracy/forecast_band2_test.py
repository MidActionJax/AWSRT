#!/usr/bin/env python3
"""E14 (2026-12-07): an 80% range that learns from RECENT misses.

The live band (forecast_confidence.py) is fixed: an error-size model on today's
signals times quantiles set once from Feb-Sep.  In a rough stretch (Dec 3-7 the
site showed ~12% of points inside the 80% range) nothing tells it that the
forecast has been missing a lot lately.

Adaptive band (fixed in advance):
  ratio r = |error| / predicted size s, for forecast points ALREADY MEASURED at
  issue time t0 (targets in [t0 - W, t0]):
      history (Feb-Sep): out-of-fold proxy rows of the same lead
      real forecasts (Oct-Nov, Dec): earlier real runs' points (issued < t0)
  k(t0) = clip(median(r_recent) / median(r_calibration), 0.8, 3.0); k = 1 if
  fewer than 12 recent points.  Band = p + q * s * k, with q the 10/90%
  quantiles of res / (s * k) on Feb-Aug (R0: q of res / s, k = 1 = live method).
  W in {3 d, 7 d}: chosen by the lowest Feb-Aug 80% interval score
  (width + 10 * distance outside), for each point forecast (base, v12).
Scored: September (calibrated on Feb-Aug), then ONE run on the 44 Oct-Nov real
forecasts and on the 12 Dec (E7) real forecasts, calibrated on everything before
Oct 1.  Leads 12-48 h.

    python forecast_band2_test.py E7_DIR
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

import forecast_ch2_test as c2
import forecast_confidence as fconf
import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
import obs_store
from phase2_model import ridge_fit, ridge_predict

H, GI = fcx.H, c2.GRID.index((20, 0.0))
CACHE = "band2_rows_cache.pkl"
WINDOWS = (3, 7)
POINT = ("base", "v12")
FIRST_E7 = None


def design(n, X, C):
    return np.c_[g.hinge(X), C] if n == "v12" else X


def pt(n, m, X, C, L):
    return g.MIX[L] * g.wpred(design(n, X, C), m) + (1 - g.MIX[L]) * g.blend(X)


def rows(S):
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    ch = c2.CH2()
    R = {}
    for L in g.LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        X, t = np.asarray(X), np.asarray(t)
        C = np.array([ch.feats(x, x - L * H)[2 * GI:2 * GI + 2] for x in t])
        R[L] = (X, np.asarray(y), t, np.array([g.month(x) for x in t]), C)
        print(f"  lead {L}: {len(t)} rows", flush=True)
    with open(CACHE, "wb") as f:
        pickle.dump(R, f)
    return R


def oof(n, X, y, mo, C, L, months):
    """Out-of-fold predictions for rows in `months` (each month fit on the others)."""
    p = np.full(len(y), np.nan)
    for m in months:
        te = mo == m
        tr = np.isin(mo, months) & ~te
        if te.any():
            p[te] = pt(n, g.wridge(design(n, X[tr], C[tr]), y[tr]), X[te], C[te], L)
    return p


def k_hist(t, L, ratio, ok, W, r_cal):
    """Causal recent-miss factor for proxy rows: rows with target in [t0 - W, t0]."""
    t0 = t - L * H
    order = np.argsort(t)
    ts, rs = t[order], np.where(ok, ratio, np.nan)[order]
    k = np.ones(len(t))
    lo = np.searchsorted(ts, t0 - W * 24 * H, "left")
    hi = np.searchsorted(ts, t0, "right")
    for i in range(len(t)):
        seg = rs[lo[i]:hi[i]]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 12:
            k[i] = np.clip(np.median(seg) / r_cal, 0.8, 3.0)
    return k


def calibrate(R, L, n, months, W):
    X, y, t, mo, C = R[L]
    sel = np.isin(mo, months)
    p = oof(n, X, y, mo, C, L, months)
    res = y - p
    U = fconf.unc_matrix(X, g.I)
    sc = ridge_fit(U[sel], np.abs(res[sel]), 1.0)
    s = np.maximum(ridge_predict(U, *sc), fconf.MIN_SCALE)
    ratio = np.abs(res) / s
    r_cal = np.nanmedian(ratio[sel])
    k = k_hist(t, L, ratio, sel, W, r_cal) if W else np.ones(len(t))
    q = np.quantile((res / (s * k))[sel], (0.10, 0.90))
    return dict(sc=sc, r_cal=r_cal, q=q, model=g.wridge(design(n, X[sel], C[sel]), y[sel]),
                res=res, s=s, k=k, p=p, sel=sel)


def iscore(y, lo, hi):
    return np.mean((hi - lo) + 10 * np.maximum(lo - y, 0) + 10 * np.maximum(y - hi, 0))


def summary(lab, y, lo, hi, k=None):
    inn = (y >= lo) & (y <= hi)
    fast, slow = y >= 500, y < 450
    kk = f"  k median {np.median(k):.2f} (>1.5 in {100 * np.mean(k > 1.5):.0f}%)" if k is not None else ""
    return (f"{lab:10} cover {100 * inn.mean():5.1f}%  fast {100 * inn[fast].mean() if fast.any() else np.nan:5.1f}%  "
            f"slow {100 * inn[slow].mean() if slow.any() else np.nan:5.1f}%  width {np.mean(hi - lo):5.1f}  "
            f"interval score {iscore(y, lo, hi):6.1f}{kk}")


def history(S):
    R = rows(S)
    choice = {}
    for n in POINT:
        print(f"\n=== point forecast {n} ===")
        best = None
        for W in (0,) + WINDOWS:
            acc = {"fa": [[], [], [], []], "sep": [[], [], [], []]}
            for L in g.LEADS:
                X, y, t, mo, C = R[L]
                cal = calibrate(R, L, n, list(range(1, 9)), W)
                lo_i = cal["p"] + cal["q"][0] * cal["s"] * cal["k"]
                hi_i = cal["p"] + cal["q"][1] * cal["s"] * cal["k"]
                for key, m in (("fa", cal["sel"]), ):
                    for a, v in zip(acc[key], (y[m], lo_i[m], hi_i[m], cal["k"][m])):
                        a.append(v)
                # September: model trained on Feb-Aug; its errors feed k causally
                te = mo == 9
                p9 = pt(n, cal["model"], X[te], C[te], L)
                s9 = np.maximum(ridge_predict(fconf.unc_matrix(X[te], g.I), *cal["sc"]), fconf.MIN_SCALE)
                ratio = np.abs(cal["res"]) / cal["s"]
                ratio[te] = np.abs(y[te] - p9) / s9
                ok = cal["sel"] | te
                k9 = k_hist(t, L, ratio, ok, W, cal["r_cal"])[te] if W else np.ones(te.sum())
                for a, v in zip(acc["sep"], (y[te], p9 + cal["q"][0] * s9 * k9, p9 + cal["q"][1] * s9 * k9, k9)):
                    a.append(v)
            fa = [np.concatenate(a) for a in acc["fa"]]
            sp = [np.concatenate(a) for a in acc["sep"]]
            lab = "live (R0)" if W == 0 else f"adapt {W}d"
            print("  Feb-Aug " + summary(lab, *fa[:3], fa[3] if W else None))
            print("  Sep     " + summary(lab, *sp[:3], sp[3] if W else None))
            if W and (best is None or iscore(*fa[:3]) < best[0]):
                best = (iscore(*fa[:3]), W)
        choice[n] = best[1]
        print(f"  CHOSEN window on Feb-Aug interval score: {best[1]} d")
    return R, choice


def real_runs(S, R, choice, fcs, tag):
    print(f"\n=== {tag}: real forecasts, calibrated on everything before Oct 1 ===")
    ch = c2.CH2()
    for n in POINT:
        W = choice[n]
        cals = {L: calibrate(R, L, n, list(range(1, 10)), W) for L in g.LEADS}
        pts = []                                   # (issue, target, y, p, s, lead)
        for fc in fcs:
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
                    C = ch.feats(tt, b0)[None, 2 * GI:2 * GI + 2]
                    c = cals[L]
                    p = float(pt(n, c["model"], X, C, L)[0])
                    s = float(max(ridge_predict(fconf.unc_matrix(X, g.I), *c["sc"])[0], fconf.MIN_SCALE))
                    pts.append((b0, tt, S.v[tt], p, s, L))
        a = np.array(pts)
        b0s, tts, y, p, s, Ls = a.T
        r_cal = np.median([cals[L]["r_cal"] for L in g.LEADS])
        k = np.ones(len(y))
        for i in range(len(y)):
            m = (b0s < b0s[i]) & (tts <= b0s[i]) & (tts >= b0s[i] - W * 24 * H)
            if m.sum() >= 12:
                k[i] = np.clip(np.median(np.abs(y[m] - p[m]) / s[m]) / r_cal, 0.8, 3.0)
        q0 = np.array([fconf_q(cals, L, 0, False) for L in Ls]); q1 = np.array([fconf_q(cals, L, 1, False) for L in Ls])
        live_q0 = np.array([live_q(R, n, L, 0) for L in Ls]); live_q1 = np.array([live_q(R, n, L, 1) for L in Ls])
        print(f"  [{n}] " + summary("live (R0)", y, p + live_q0 * s, p + live_q1 * s))
        print(f"  [{n}] " + summary(f"adapt {W}d", y, p + q0 * s * k, p + q1 * s * k, k))


_LIVEQ = {}


def live_q(R, n, L, j):
    if (n, L) not in _LIVEQ:
        _LIVEQ[(n, L)] = calibrate(R, L, n, list(range(1, 10)), 0)["q"]
    return _LIVEQ[(n, L)][j]


def fconf_q(cals, L, j, _):
    return cals[int(L)]["q"][j]


def main(e7):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    S = fcx.Series(fe.load_series(g.SERIES))
    R, choice = history(S)
    real_runs(S, R, choice, fe.load_forecasts(g.D_FORECASTS), "OCT-NOV (44 runs, ONE run)")
    doc = fe.load_series(g.SERIES)
    obs_store.extend_obs(doc, os.path.join(e7, "MagConnectivity", "input", "insitu", "earth"))
    S2 = fcx.Series(doc)
    first = g.ubin("2026-11-20")          # 2026-11-20 00 UT
    fcs = [fc for fc in fe.load_forecasts(os.path.join(e7, "forecast_ih", "forecasts")) if fc["issue_bin"] >= first]
    real_runs(S2, R, choice, fcs, "DEC E7 (12 runs, ONE run)")


if __name__ == "__main__":
    main(sys.argv[1])
