#!/usr/bin/env python3
"""Roadmap step D (2026-12-07): stop the correction flattening fast streams the
raw model has right (miss audit: Nov 7-9, ~15% of big-miss hours).

History first.  Train on targets before Aug 1, choose each variant's setting on
August, score on September (real-time history as the forecast proxy, as for
the live model).  Then ONE confirming run on the 44 real Oct-Nov forecasts
(trained before Oct 1, as deployed).

Variants (fixed before looking at any result):
  base      the deployed recipe: mix(L) * ridge + (1 - mix(L)) * (raw + p27) / 2
  gate      when the raw model predicts a rise of more than J km/s above the
            latest measurement (raw - p0 > J) and is above the corrected value,
            move a fraction a of the way back to raw; optional support: last
            rotation also faster than now (p27 > p0 + J/2)
  hinge     the ridge also gets piecewise terms, so it can trust raw more at
            high speed: max(raw-p0,0), max(raw-500,0), max(p27-500,0),
            max(raw-p0,0)*[p27>p0]
  weighted  ridge with weight 1 + k on fast-wind targets (measured >= 500)

Choice rule on August (fixed in advance): lowest big-miss rate (|error| > 100
km/s, leads 12-48 h) among settings whose overall MAE is no more than 1% worse
than base on August.

    python forecast_gate_test.py history      # Aug choice + Sep score
    python forecast_gate_test.py confirm      # the one Oct-Nov check
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import sys

import numpy as np

import forecast_correction as fcx
import forecast_eval as fe
import jaf_models
from eval_harness import BIN_S

H = fcx.H
SERIES = "series_cache_20261119.json"
CACHE = "gate_rows_cache.pkl"
LEADS = (12, 18, 24, 30, 36, 42, 48)
STEP = 3                                   # every 30 min
MISS = 100.0
D_FORECASTS = "C:/Users/jaxon/OneDrive/Desktop/AWSRT/forecast_ih"


def ubin(s):
    return round(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() / BIN_S)


T_TRAIN, T_VAL, T_TEST, T_END = ubin("2026-08-01"), ubin("2026-09-01"), ubin("2026-10-01"), ubin("2026-10-01")

M = jaf_models.load("jaf_forecast_model.json")
FEAT = tuple(M["features"])
MIX = {int(k): float(v) for k, v in M["mix"].items()}
fcx.FEATURES = FEAT
I = {k: j for j, k in enumerate(FEAT)}


# ---- fitting ---------------------------------------------------------------
def wridge(X, y, alpha=fcx.RIDGE_ALPHA, w=None):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    A = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    w = np.ones(len(y)) if w is None else w
    reg = np.eye(A.shape[1]) * alpha
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(A.T @ (A * w[:, None]) + reg, A.T @ (w * y))
    return mean, std, coef


def wpred(X, m):
    mean, std, coef = m
    return np.hstack([(X - mean) / std, np.ones((len(X), 1))]) @ coef


def hinge(X):
    raw, p0, p27 = X[:, I["raw"]], X[:, I["p0"]], X[:, I["p27"]]
    rise = np.maximum(raw - p0, 0)
    return np.hstack([X, np.c_[rise, np.maximum(raw - 500, 0), np.maximum(p27 - 500, 0), rise * (p27 > p0)]])


def blend(X):
    return 0.5 * X[:, I["raw"]] + 0.5 * X[:, I["p27"]]


def gate(pred, X, J, a, sup):
    raw, p0, p27 = X[:, I["raw"]], X[:, I["p0"]], X[:, I["p27"]]
    c = (raw - p0 > J) & (raw > pred)
    if sup:
        c &= p27 > p0 + J / 2
    return np.where(c, pred + a * (raw - pred), pred)


VARIANTS = (
    [("base", {})]
    + [(f"gate J{J} a{a} {'sup' if s else 'nosup'}", dict(kind="gate", J=J, a=a, sup=s))
       for J in (50, 100, 150) for a in (0.25, 0.5, 0.75, 1.0) for s in (False, True)]
    + [("hinge", dict(kind="hinge"))]
    + [(f"weighted k{k}", dict(kind="weighted", k=k)) for k in (1, 2, 4)]
)


def fit_variants(X, y):
    out = {"ridge": wridge(X, y), "hinge": wridge(hinge(X), y)}
    for k in (1, 2, 4):
        out[f"w{k}"] = wridge(X, y, w=1 + k * (y >= 500))
    return out


def predict_variant(name, opt, fits, X, L):
    mix = MIX[L]
    if opt.get("kind") == "hinge":
        r = wpred(hinge(X), fits["hinge"])
    elif opt.get("kind") == "weighted":
        r = wpred(X, fits[f"w{opt['k']}"])
    else:
        r = wpred(X, fits["ridge"])
    p = mix * r + (1 - mix) * blend(X)
    if opt.get("kind") == "gate":
        p = gate(p, X, opt["J"], opt["a"], opt["sup"])
    return p


# ---- scoring ---------------------------------------------------------------
def score(o, p, raw):
    e = p - o
    fast, slow = o >= 500, o < 450
    big = np.abs(e) > MISS
    return dict(mae=np.abs(e).mean(), fast=np.abs(e[fast]).mean(), slow=np.abs(e[slow]).mean(),
                big=100 * big.mean(), made=100 * (big & (np.abs(raw - o) < 60)).mean(),
                bias_fast=e[fast].mean(), n=len(o), nfast=int(fast.sum()))


def fmt(s):
    return (f"MAE {s['mae']:5.1f}  fast {s['fast']:5.1f} (bias {s['bias_fast']:+5.1f})  slow {s['slow']:5.1f}  "
            f"big-miss {s['big']:4.1f}%  made-by-corr {s['made']:4.2f}%")


def month(t):
    return dt.datetime.fromtimestamp(t * BIN_S, dt.timezone.utc).month


def rows_cached(S):
    """All rows before Oct 1 per lead, with their target month."""
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    R = {}
    for L in LEADS:
        X, y, w, t = fcx.training_rows(S, L, T_TEST, None, return_t=True, step=STEP)
        R[L] = (X, y, np.array([month(x) for x in t]))
        print(f"  lead {L:2d} h: {len(y)} rows", flush=True)
    with open(CACHE, "wb") as f:
        pickle.dump(R, f)
    return R


def history():
    """CHANGED 2026-12-07 before any choice was made: August has ~110 rows per
    lead and no fast wind (data gap), so the choice is made by monthly
    cross-fitting on Feb-Aug (each month predicted by a model trained on the
    other Feb-Aug months), pooled; September is scored with a model trained on
    all of Feb-Aug.  Oct-Nov stays for the one confirming run."""
    S = fcx.Series(fe.load_series(SERIES))
    R = rows_cached(S)
    res = {}
    for L in LEADS:
        X, y, mo = R[L]
        folds = [("cv", m, (mo != m) & (mo <= 8), mo == m) for m in range(1, 9)] + [("sep", 9, mo <= 8, mo == 9)]
        for span, m, tr, te in folds:
            if not te.any():
                continue
            fits = fit_variants(X[tr], y[tr])
            for name, opt in VARIANTS:
                res.setdefault((span, name), [[], [], []])
                res[(span, name)][0].append(y[te])
                res[(span, name)][1].append(predict_variant(name, opt, fits, X[te], L))
                res[(span, name)][2].append(X[te][:, I["raw"]])
    S_ = {k: score(*(np.concatenate(v[i]) for i in range(3))) for k, v in res.items()}
    base_aug = S_[("cv", "base")]
    print("\nFEB-AUG CROSS-FITTED (choice), leads 12-48 h:")
    ok = []
    for name, _ in VARIANTS:
        s = S_[("cv", name)]
        flag = s["mae"] <= 1.01 * base_aug["mae"]
        if flag:
            ok.append((s["big"], name))
        print(f"  {name:22} {fmt(s)}  {'ok' if flag else 'MAE >1% worse'}")
    fam_best = {}
    for big, name in sorted(ok):
        fam_best.setdefault(name.split()[0], name)
    print("\nchosen on Feb-Aug cross-fit (lowest big-miss rate, MAE within 1%):", fam_best)
    print("\nSEPTEMBER (score; trained on Feb-Aug), leads 12-48 h:")
    for name in ["base"] + [v for k, v in fam_best.items() if k != "base"]:
        print(f"  {name:22} {fmt(S_[('sep', name)])}  (fast n={S_[('sep', name)]['nfast']} of {S_[('sep', name)]['n']})")
    with open("gate_choice.pkl", "wb") as f:
        pickle.dump(fam_best, f)


def confirm():
    with open("gate_choice.pkl", "rb") as f:
        fam_best = pickle.load(f)
    S = fcx.Series(fe.load_series(SERIES))
    R = rows_cached(S)
    names = ["base"] + [v for k, v in fam_best.items() if k != "base"]
    opts = dict(VARIANTS)
    fits = {}
    for L in LEADS:
        X, y, _ = R[L]                                 # everything before Oct 1, as deployed
        fits[L] = fit_variants(X, y)
    acc = {n: [[], [], []] for n in names}
    for fc in fe.load_forecasts(D_FORECASTS):
        at = fcx.forecast_model_at(S, fc)
        b0 = fc["issue_bin"]                           # as in forecast_correction.score_real
        for L in LEADS:
            t = b0 + L * H
            for tt in range(t - 1, t + 2):            # the 3 bins around each lead hour
                if tt not in S.v or tt > b0 + 48 * H:
                    continue
                f = fcx.features(S, at, tt, b0)
                if f is None:
                    continue
                X = np.array([[f[k] for k in FEAT]])
                for n in names:
                    acc[n][0].append(S.v[tt])
                    acc[n][1].append(float(predict_variant(n, opts[n], fits[L], X, L)[0]))
                    acc[n][2].append(f["raw"])
    print("\nCONFIRM: 44 real Oct-Nov forecasts (trained before Oct 1), leads 12-48 h every 6 h:")
    for n in names:
        print(f"  {n:22} {fmt(score(*(np.array(a) for a in acc[n])))}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    {"history": history, "confirm": confirm}[sys.argv[1]]()
