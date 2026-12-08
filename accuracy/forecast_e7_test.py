#!/usr/bin/env python3
"""E7 (2026-12-07): fresh test period, Nov 20 - Dec 7 2026 (12 real forecasts:
production stalled Nov 24 - Dec 2, so that is all that exists).  Nothing chosen
today ever saw these dates.

Compares today's recipe (base, = live v1/v1.1 speed) with the v1.2 candidate
(hinge + refined holes, sigma 20, A_min 0), both trained on 2026 rows before
Oct 1 exactly as in E4/E6.  Measurements: the series cache extended with the
connectivity archive (obs_store.extend_obs), as the live jaf_daily does.

  (1) my protocol: leads 12-48 h from the issue time, MAE / big-miss, per run
  (2) fresh-mode CSVs (as build_v12_candidate.py) for Keheng's scorer, plus an
      extended truth file (his file through Nov 19, then 10-min medians of the
      archive, provisional=1).  No ICME flags after Nov 19 -> nothing excluded.

    python forecast_e7_test.py E7_DIR OUT_DIR
      E7_DIR = extracted e7 bundle (forecast_ih/forecasts/RESULTS_*, MagConnectivity/...)
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import shutil
import sys

import numpy as np

import build_v12_candidate as b12
import forecast_ch2_test as c2
import forecast_correction as fcx
import forecast_eval as fe
import forecast_gate_test as g
import obs_store
from eval_harness import BIN_S

H, GI = fcx.H, c2.GRID.index((20, 0.0))
FIRST = round(dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc).timestamp() / BIN_S)
TRUTH_IN = ("C:/Users/jaxon/OneDrive/Desktop/AWSRT/FutureCast/redailysw24hforecast/"
            "ih_forecast_scoring_for_jaxon_20261119/ih_forecast_scoring/earth_measured_10min.csv")


def design(n, X, C):
    return np.c_[g.hinge(X), C] if n == "v12" else X


def pred(n, m, X, C, L):
    return g.MIX[min(L, 48)] * g.wpred(design(n, X, C), m) + (1 - g.MIX[min(L, 48)]) * g.blend(X)


def write_truth(path, insitu):
    """Keheng's truth through its end, then archive 10-min medians (provisional)."""
    with open(TRUTH_IN) as f:
        lines = f.readlines()
    last = lines[-1].split(",")[0]
    k_last = round(dt.datetime.fromisoformat(last).replace(tzinfo=dt.timezone.utc).timestamp() / BIN_S)
    d = np.load(os.path.join(insitu, "2026.npz"))
    k = (d["t_unix"] // BIN_S).astype(np.int64)
    sel = k > k_last
    add = 0
    with open(path, "w", newline="") as f:
        f.writelines(lines[:4])
        f.write("# E7 2026-12-07: rows after the original end appended from the connectivity archive 2026.npz "
                "(10-min medians, provisional=1, icme=0: no ICME list after Nov 19).\n")
        f.writelines(lines[4:])
        w = csv.writer(f)
        for kk in np.unique(k[sel]):
            m = sel & (k == kk)
            vals = []
            for key in ("v_kms", "n_cc", "b_nT", "bz_nT", "T_K"):
                x = d[key][m].astype(float)
                x = x[np.isfinite(x)]
                vals.append(f"{np.median(x):.4g}" if len(x) else "")
            if not vals[0]:
                continue
            t = dt.datetime.fromtimestamp(int(kk) * BIN_S, dt.timezone.utc)
            w.writerow([f"{t:%Y-%m-%dT%H:%M}"] + vals + [1, 0])
            add += 1
    print(f"truth: appended {add} archive bins after {last}")


def main(e7, out):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    insitu = os.path.join(e7, "MagConnectivity", "input", "insitu", "earth")
    doc = fe.load_series(g.SERIES)
    print("archive bins added:", obs_store.extend_obs(doc, insitu))
    S = fcx.Series(doc)
    ch = c2.CH2()
    fcs = [fc for fc in fe.load_forecasts(os.path.join(e7, "forecast_ih", "forecasts")) if fc["issue_bin"] >= FIRST]
    print("E7 runs:", " ".join(fc["name"] for fc in fcs))
    # (1) leads 12-48 from issue
    R = c2.rows(None)
    fits = {L: {n: g.wridge(design(n, R[L][0], R[L][3][:, 2 * GI:2 * GI + 2]), R[L][1]) for n in ("base", "v12")}
            for L in g.LEADS}
    acc = {n: [[], [], []] for n in ("base", "v12")}
    runs = []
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
                runs.append(fc["name"])
                for n in acc:
                    acc[n][0].append(S.v[tt]); acc[n][1].append(float(pred(n, fits[L][n], X, C, L)[0])); acc[n][2].append(f["raw"])
    runs = np.array(runs)
    print(f"\nE7 (Nov 20 - Dec 7, {len(np.unique(runs))} runs with scored points), leads 12-48 h:")
    o = np.array(acc["base"][0]); raw = np.array(acc["base"][2])
    print(f"  raw      MAE {np.abs(raw - o).mean():5.1f}")
    for n in acc:
        print(f"  {n:8} {g.fmt(g.score(o, np.array(acc[n][1]), raw))}")
    print("  per run MAE (base -> v12, raw):")
    for r in np.unique(runs):
        m = runs == r
        print(f"    {r:24} {np.abs(np.array(acc['base'][1])[m] - o[m]).mean():6.1f} -> "
              f"{np.abs(np.array(acc['v12'][1])[m] - o[m]).mean():6.1f}   raw {np.abs(raw[m] - o[m]).mean():6.1f}  (n {m.sum()})")
    # (2) fresh-mode CSVs for Keheng's scorer
    models = {}
    for L in b12.LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        C = np.array([ch.feats(x, x - L * H)[2 * GI:2 * GI + 2] for x in t])
        models[L] = {"base": g.wridge(np.asarray(X), np.asarray(y)), "v12": g.wridge(np.c_[g.hinge(np.asarray(X)), C], np.asarray(y))}
    base_dir = os.path.join(out, "baseline_runs")
    for fc in fcs:
        src = os.path.join(e7, "forecast_ih", "forecasts", fc["name"])
        shutil.copytree(src, os.path.join(base_dir, fc["name"]), dirs_exist_ok=True)
        at = fcx.forecast_model_at(S, fc)
        bi = fc["issue_bin"]
        rows = {"base_rebuilt": [], "v12_hinge_ch": []}
        for t in sorted(fc["v"]):
            if t < bi + b12.LAT_IN_HAND or t > bi + 48 * H:
                continue
            b0 = max(bi + b12.LAT_IN_HAND, t - b12.AHEAD)
            f = fcx.features(S, at, t, b0, end=bi + 48 * H)
            if f is None:
                continue
            L = min(24, round((t - b0) / H))
            X = np.array([[f[k] for k in g.FEAT]])
            C = ch.feats(t, b0)[None, 2 * GI:2 * GI + 2]
            iso = dt.datetime.fromtimestamp(t * BIN_S, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            rows["base_rebuilt"].append((iso, float(pred("base", models[L]["base"], X, C, L)[0])))
            rows["v12_hinge_ch"].append((iso, float(pred("v12", models[L]["v12"], X, C, L)[0])))
        for lab, rr in rows.items():
            d = os.path.join(out, lab, fc["name"])
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"jaf_{fc['name'].split('_')[-1]}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "v"])
                w.writerows((a, f"{b:.1f}") for a, b in rr)
    write_truth(os.path.join(out, "earth_measured_10min_e7.csv"), insitu)
    print(f"wrote CSVs for {len(fcs)} runs to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
