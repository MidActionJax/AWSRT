#!/usr/bin/env python3
"""Export the v1.3 models for the live shadow run (jaf_v13.py) and check them.

Train (as tested): every row before Oct 1, 30-min steps, one model per lead hour 0..24.
  v13   = hinge + holes + footpoints, on rows that have a footpoint ensemble
  v12   = hinge + holes            (fallback: no footpoints), all rows
  hinge = hinge only               (fallback: HEK stale), all rows
Band (recalibrated for v1.3): residual quantiles (10/90, 25/75) per lead and kind from
  month-out cross-fits over Feb-Sep (each month predicted by a fit on the others).
Check 1: jaf_v13.correct_run on the Oct-Nov runs reproduces fp_confirm/octnov/v12_fp.
Check 2: band coverage on Oct-Nov (80% and 50% bands).

    python build_v13_live.py FP_NPZ CONN_DIR OUT_JSON [CONFIRM_V13_DIR]
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import pickle
import sys

import numpy as np

import forecast_ch2_test as c2
import forecast_correction as fcx
import forecast_eval as fe
import forecast_fp_test as fpt
import forecast_gate_test as g
import jaf_models
import jaf_v13
from eval_harness import BIN_S

H = fcx.H
LEADS = range(0, 25)
KINDS = ("v13", "v12", "hinge")


def design(kind, X, C, F):
    return jaf_v13.design(kind, X, C, F, g.I)


def main(npz, conn, out_json, confirm_dir=None):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    S = fcx.Series(fe.load_series(g.SERIES))
    fp = fpt.FP(npz, conn)
    ch = c2.CH2()
    leads, band = {}, {}
    for L in LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        X, y, t = np.asarray(X), np.asarray(y), np.asarray(t)
        C = np.array([ch.feats(x, x - L * H)[2 * fpt.GI:2 * fpt.GI + 2] for x in t])
        Fl = [fp.feats(x, x - L * H) for x in t]
        k = np.array([f is not None for f in Fl])
        F = np.zeros((len(t), 2))
        F[k] = np.array([f for f in Fl if f is not None])
        mo = np.array([g.month(x) for x in t])
        sets = {"v13": k, "v12": np.ones(len(t), bool), "hinge": np.ones(len(t), bool)}
        leads[L], band[L] = {}, {}
        mix = g.MIX[min(L, 48)]
        for kind, sel in sets.items():
            D = design(kind, X[sel], C[sel], F[sel])
            leads[L][kind] = g.wridge(D, y[sel])
            res = []
            for m in range(2, 10):
                te, tr = mo[sel] == m, (mo[sel] != m) & (mo[sel] >= 2)
                if te.any():
                    mm = g.wridge(D[tr], y[sel][tr])
                    p = mix * g.wpred(D[te], mm) + (1 - mix) * g.blend(X[sel][te])
                    res.append(y[sel][te] - p)
            r = np.concatenate(res)
            band[L][kind] = {f"q{q}": float(np.percentile(r, q)) for q in (10, 90, 25, 75)}
        print(f"  lead {L:2d}: {len(y)} rows ({k.sum()} with footpoints); v13 band 80% "
              f"[{band[L]['v13']['q10']:+.0f}, {band[L]['v13']['q90']:+.0f}]", flush=True)
    M = {"version": "1.3", "trained_before": "2026-10-01", "features": list(g.FEAT),
         "mix": {int(k): v for k, v in g.MIX.items()}, "leads": leads, "band": band,
         "hole_weighting": {"sigma_deg": 20.0, "amin_pct": 0.0, "lat_days": 3.0},
         "hek_stale_days": jaf_v13.HEK_STALE_D}
    jaf_models.save(M, out_json)
    print(f"wrote {out_json}")
    check(S, npz, out_json, confirm_dir)


def check(S, npz, model_json, confirm_dir):
    model = jaf_v13.Model(model_json)
    mt, ml = pickle.load(open(fpt.L0_CACHE, "rb"))
    import forecast_ch_test as c1
    holes = jaf_v13.Holes(c1.HEK, (mt, ml))
    holes.newest = 1e12                         # history replay: never stale
    foot = jaf_v13.Footpoints(npz, holes)
    diffs, cover80, cover50, kinds = [], [], [], {}
    for fc in fe.load_forecasts(g.D_FORECASTS):
        out = jaf_v13.correct_run(S, fc, model, holes, foot)
        ref = {}
        if confirm_dir:
            p = os.path.join(confirm_dir, fc["name"], f"jaf_{fc['name'].split('_')[-1]}.csv")
            if os.path.exists(p):
                ref = {r["time"]: float(r["v"]) for r in csv.DictReader(open(p))}
        for t, (lead, raw, pred, lo80, hi80, lo50, hi50, kind) in out.items():
            kinds[kind] = kinds.get(kind, 0) + 1
            iso = dt.datetime.fromtimestamp(t * BIN_S, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if iso in ref and kind == "v13":
                diffs.append(abs(round(pred, 1) - ref[iso]))
            if t in S.v and lead >= 12:
                o = S.v[t]
                cover80.append(lo80 <= o <= hi80); cover50.append(lo50 <= o <= hi50)
    print(f"check: kinds used {kinds}")
    if diffs:
        print(f"check 1: {len(diffs)} values vs the tested v1.3 CSVs: max |diff| {max(diffs):.2f} km/s, "
              f"{100 * np.mean(np.array(diffs) <= 0.11):.1f}% within 0.1")
    print(f"check 2: Oct-Nov coverage (leads >= 12 h): 80% band {100 * np.mean(cover80):.1f}%, "
          f"50% band {100 * np.mean(cover50):.1f}% ({len(cover80)} bins)")


if __name__ == "__main__":
    main(*sys.argv[1:])
