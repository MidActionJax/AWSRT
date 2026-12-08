#!/usr/bin/env python3
"""E6 (2026-12-07): write the Oct-Nov forecasts of today's recipe (rebuilt) and of
the v1.2 candidate (hinge + refined coronal holes) as CSVs for Keheng's scorer.

Both are trained on everything before Oct 1 (one model per lead hour, rows every
30 min), and corrected as delivered/live ("fresh" mode of forecast_apply.py,
ahead 24 h): each target t is corrected at issue = max(run start + 3.6 h, t - 24 h)
with the measurements up to then; lead = t - issue.  (First build used one
correction at start + 3.6 h: rebuilt base 50.6 vs delivered v1 45.2 -> unfair.)

    python build_v12_candidate.py OUT_DIR
    -> OUT_DIR/base_rebuilt/RESULTS_*/jaf_<stamp>.csv, OUT_DIR/v12_hinge_ch/...
Then:
    python score_ih_forecasts.py OUT_DIR/base_rebuilt OUT_DIR/v12_hinge_ch DELIVERED_V1 \
        --label base_rebuilt --label v12_hinge_ch --label v1_delivered --baseline .../forecast_ih
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import sys

import numpy as np

import forecast_ch2_test as c2
import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
from eval_harness import BIN_S

H = fcx.H
GI = c2.GRID.index((20, 0.0))
LAT_IN_HAND = round(3.6 * H)
LEADS = range(0, 25)
AHEAD = 24 * H


def main(out):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    S = fcx.Series(fe.load_series(g.SERIES))
    ch = c2.CH2()
    models = {}
    for L in LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        C = np.array([ch.feats(x, x - L * H)[2 * GI:2 * GI + 2] for x in t])
        models[L] = {"base": g.wridge(X, y), "v12": g.wridge(np.c_[g.hinge(X), C], y)}
        print(f"  trained lead {L} ({len(y)} rows)", flush=True)
    mix = lambda L: g.MIX[min(L, 48)]
    n_written = 0
    for fc in fe.load_forecasts(g.D_FORECASTS):
        at = fcx.forecast_model_at(S, fc)
        b_issue = fc["issue_bin"]
        rows = {"base_rebuilt": [], "v12_hinge_ch": []}
        for t in sorted(fc["v"]):
            if t < b_issue + LAT_IN_HAND or t > b_issue + 48 * H:
                continue
            b0 = max(b_issue + LAT_IN_HAND, t - AHEAD)
            Lb = t - b0
            f = fcx.features(S, at, t, b0, end=b_issue + 48 * H)
            if f is None:
                continue
            L = min(24, round(Lb / H))
            X = np.array([[f[k] for k in g.FEAT]])
            C = ch.feats(t, b0)[None, 2 * GI:2 * GI + 2]
            bl = g.blend(X)
            pb = mix(L) * g.wpred(X, models[L]["base"]) + (1 - mix(L)) * bl
            pv = mix(L) * g.wpred(np.c_[g.hinge(X), C], models[L]["v12"]) + (1 - mix(L)) * bl
            iso = dt.datetime.fromtimestamp(t * BIN_S, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows["base_rebuilt"].append((iso, float(pb[0])))
            rows["v12_hinge_ch"].append((iso, float(pv[0])))
        stamp = fc["name"].split("_")[-1]
        for lab, rr in rows.items():
            d = os.path.join(out, lab, fc["name"])
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"jaf_{stamp}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "v"])
                w.writerows((a, f"{b:.1f}") for a, b in rr)
        n_written += 1
    print(f"wrote {n_written} runs x 2 versions to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
