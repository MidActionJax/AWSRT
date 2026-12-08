#!/usr/bin/env python3
"""P step 3 (2026-12-07): add "is the wind that will reach Earth coming from inside
a coronal hole?" to the v1.2 candidate.

Inputs (fixed in advance):
  footpoints: fc_footpoints.py output (spacedisk, Lulu's PFSS code read-only):
    issue grid every 6 h, map <= issue, mapping speed = measured over the last
    3 h, ensembles for targets issue + 6..54 h hourly.
  for a row (target t, issue t0): grid issue g = latest grid time <= t0 with
    t - g >= 6 h; target hour = t rounded to the hour.  Fully causal.
  holes: HEK, newest detection per hole seen in [g - 10 d, g - 3 d], Carrington
    longitude via the nearest GONG map's L0 (conn_hole_check.py).
  features: fin (weight of footpoint members inside a hole), dedge (weighted
    distance to the nearest hole edge, clipped -10..30 deg).
Variants: base | v12 (hinge + holes) | v12+fp (v12 + fin, dedge).
Rule: keep v12+fp only if it beats v12 on the Feb-Aug cross-fit AND September;
then ONE run each on Oct-Nov (44) and Dec E7 (12), and Keheng's scorer (fresh
mode) on both.  Rows without a footpoint ensemble are dropped for ALL variants.

    python forecast_fp_test.py history FP_NPZ CONN_DIR
    python forecast_fp_test.py confirm FP_NPZ CONN_DIR E7_DIR OUT_DIR
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import pickle
import shutil
import sys

import numpy as np

import build_v12_candidate as b12
import conn_hole_check as ck
import forecast_band2_test as bd
import forecast_ch2_test as c2
import forecast_correction as fcx
import forecast_e7_test as e7t
import forecast_eval as fe
import forecast_gate_test as g
import obs_store
from eval_harness import BIN_S

H, GI = fcx.H, c2.GRID.index((20, 0.0))
L0_CACHE = "conn_l0_table.pkl"
NAMES = ("base", "v12", "v12+fp")


class FP:
    def __init__(self, npz, conn):
        d = np.load(npz)
        self.issue, self.target, self.n, self.off = d["issue"], d["target"], d["n"], d["offset"]
        self.lon, self.lat, self.w = d["lon"], d["lat"], d["w"]
        self.idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(self.issue, self.target))}
        self.grid = np.unique(self.issue)
        if os.path.exists(L0_CACHE):
            mt, ml = pickle.load(open(L0_CACHE, "rb"))
        else:
            _, mt, ml = ck.load_conn(conn)
            pickle.dump((mt, ml), open(L0_CACHE, "wb"))
        self.holes = ck.load_holes(mt, ml)
        self.cache = {}

    def feats(self, t_bin, t0_bin):
        t, t0 = t_bin * BIN_S, t0_bin * BIN_S
        th = int(round(t / 3600) * 3600)
        j = np.searchsorted(self.grid, min(t0, th - 6 * 3600), side="right") - 1
        if j < 0:
            return None
        gi = int(self.grid[j])
        i = self.idx.get((gi, th))
        if i is None or self.n[i] == 0:
            return None
        if i not in self.cache:
            s = slice(self.off[i], self.off[i] + self.n[i])
            mem = np.c_[self.lon[s], self.lat[s], self.w[s]]
            self.cache[i] = ck.feats(gi, mem, self.holes)
        return self.cache[i]


def design(n, X, C, F):
    if n == "base":
        return X
    D = np.c_[g.hinge(X), C]
    return np.c_[D, F] if n == "v12+fp" else D


def pred(n, m, X, C, F, L):
    return g.MIX[min(L, 48)] * g.wpred(design(n, X, C, F), m) + (1 - g.MIX[min(L, 48)]) * g.blend(X)


def rows(fp):
    R0 = bd.rows(None)                                 # (X, y, t, month, C) per lead, with t
    R = {}
    for L in g.LEADS:
        X, y, t, mo, C = R0[L]
        F = [fp.feats(x, x - L * H) for x in t]
        k = np.array([f is not None for f in F])
        R[L] = (X[k], y[k], t[k], mo[k], C[k], np.array([f for f in F if f is not None]))
        print(f"  lead {L}: {k.sum()} of {len(k)} rows have footpoints; fin>0.5 in {100 * np.mean(R[L][5][:, 0] > 0.5):.1f}%", flush=True)
    return R


def history(npz, conn):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    fp = FP(npz, conn)
    R = rows(fp)
    res = {}
    for L in g.LEADS:
        X, y, t, mo, C, F = R[L]
        for span, tr, te in c2.folds(mo):
            if not te.any():
                continue
            for n in NAMES:
                m = g.wridge(design(n, X[tr], C[tr], F[tr]), y[tr])
                a = res.setdefault((span, n), [[], [], []])
                a[0].append(y[te]); a[1].append(pred(n, m, X[te], C[te], F[te], L)); a[2].append(X[te][:, g.I["raw"]])
    sc = {k: g.score(*(np.concatenate(x) for x in v)) for k, v in res.items()}
    for span, lab in (("cv", "FEB-AUG CROSS-FITTED"), ("sep", "SEPTEMBER")):
        print(f"\n{lab}, leads 12-48 h:")
        for n in NAMES:
            print(f"  {n:7} {g.fmt(sc[(span, n)])}")
    keep = all(sc[(s, "v12+fp")]["mae"] < sc[(s, "v12")]["mae"] for s in ("cv", "sep"))
    print(f"\nv12+fp vs v12 on history: {'PASSES' if keep else 'FAILS'}")
    pickle.dump(keep, open("fp_choice.pkl", "wb"))


def score_runs(S, fcs, fits, ch, fp, tag):
    acc = {n: [[], [], []] for n in NAMES}
    runs = []
    for fc in fcs:
        at = fcx.forecast_model_at(S, fc)
        b0 = fc["issue_bin"]
        for L in g.LEADS:
            for tt in range(b0 + L * H - 1, b0 + L * H + 2):
                if tt not in S.v or tt > b0 + 48 * H:
                    continue
                f = fcx.features(S, at, tt, b0)
                F = fp.feats(tt, b0)
                if f is None or F is None:
                    continue
                X = np.array([[f[k] for k in g.FEAT]])
                C = ch.feats(tt, b0)[None, 2 * GI:2 * GI + 2]
                runs.append(fc["name"])
                for n in NAMES:
                    acc[n][0].append(S.v[tt]); acc[n][1].append(float(pred(n, fits[L][n], X, C, np.array([F]), L)[0]))
                    acc[n][2].append(f["raw"])
    print(f"\n{tag}, leads 12-48 h:")
    for n in NAMES:
        print(f"  {n:7} {g.fmt(g.score(*(np.array(a) for a in acc[n])))}")
    runs = np.array(runs); u = np.unique(runs); idx = {r: np.nonzero(runs == r)[0] for r in u}
    o = np.array(acc["v12"][0]); rng = np.random.default_rng(0)
    d = np.abs(np.array(acc["v12+fp"][1]) - o) - np.abs(np.array(acc["v12"][1]) - o)
    bs = [d[np.concatenate([idx[r] for r in rng.choice(u, len(u))])].mean() for _ in range(2000)]
    print(f"  paired bootstrap v12+fp minus v12 over {len(u)} runs: {d.mean():+5.2f} [{np.percentile(bs, 5):+5.2f}, "
          f"{np.percentile(bs, 95):+5.2f}], better in {100 * np.mean(np.array(bs) < 0):.0f}%")


def write_csvs(S, fcs, models, ch, fp, out, src_root):
    for fc in fcs:
        if src_root:
            shutil.copytree(os.path.join(src_root, fc["name"]), os.path.join(out, "baseline_runs", fc["name"]), dirs_exist_ok=True)
        at = fcx.forecast_model_at(S, fc)
        bi = fc["issue_bin"]
        rows_ = {"v12": [], "v12+fp": []}
        for t in sorted(fc["v"]):
            if t < bi + b12.LAT_IN_HAND or t > bi + 48 * H:
                continue
            b0 = max(bi + b12.LAT_IN_HAND, t - b12.AHEAD)
            f = fcx.features(S, at, t, b0, end=bi + 48 * H)
            F = fp.feats(t, b0)
            if f is None or F is None:
                continue
            L = min(24, round((t - b0) / H))
            X = np.array([[f[k] for k in g.FEAT]])
            C = ch.feats(t, b0)[None, 2 * GI:2 * GI + 2]
            iso = dt.datetime.fromtimestamp(t * BIN_S, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for n in rows_:
                rows_[n].append((iso, float(pred(n, models[L][n], X, C, np.array([F]), L)[0])))
        for n, rr in rows_.items():
            d = os.path.join(out, n.replace("+", "_"), fc["name"])
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"jaf_{fc['name'].split('_')[-1]}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "v"])
                w.writerows((a, f"{b:.1f}") for a, b in rr)


def confirm(npz, conn, e7, out):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if not pickle.load(open("fp_choice.pkl", "rb")):
        sys.exit("history failed: no Oct-Nov / Dec run")
    fp = FP(npz, conn)
    R = rows(fp)
    fits = {L: {n: g.wridge(design(n, R[L][0], R[L][4], R[L][5]), R[L][1]) for n in NAMES} for L in g.LEADS}
    ch = c2.CH2()
    S = fcx.Series(fe.load_series(g.SERIES))
    doc = fe.load_series(g.SERIES)
    obs_store.extend_obs(doc, os.path.join(e7, "MagConnectivity", "input", "insitu", "earth"))
    S2 = fcx.Series(doc)
    fc_on = fe.load_forecasts(g.D_FORECASTS)
    fc_de = [fc for fc in fe.load_forecasts(os.path.join(e7, "forecast_ih", "forecasts")) if fc["issue_bin"] >= g.ubin("2026-11-20")]
    score_runs(S, fc_on, fits, ch, fp, "OCT-NOV (44 runs, ONE run)")
    score_runs(S2, fc_de, fits, ch, fp, "DEC E7 (12 runs, ONE run)")
    # Keheng's scorer inputs: fresh mode, leads 0-24, trained before Oct 1
    models = {}
    for L in b12.LEADS:
        X, y, w, t = fcx.training_rows(S, L, g.T_TEST, None, return_t=True, step=g.STEP)
        X, y, t = np.asarray(X), np.asarray(y), np.asarray(t)
        F = [fp.feats(x, x - L * H) for x in t]
        k = np.array([f is not None for f in F])
        X, y, t, F = X[k], y[k], t[k], np.array([f for f in F if f is not None])
        C = np.array([ch.feats(x, x - L * H)[2 * GI:2 * GI + 2] for x in t])
        models[L] = {n: g.wridge(design(n, X, C, F), y) for n in ("v12", "v12+fp")}
    write_csvs(S, fc_on, models, ch, fp, os.path.join(out, "octnov"), None)
    write_csvs(S2, fc_de, models, ch, fp, os.path.join(out, "dec"), os.path.join(e7, "forecast_ih", "forecasts"))
    e7t.write_truth(os.path.join(out, "dec", "earth_measured_10min_e7.csv"), os.path.join(e7, "MagConnectivity", "input", "insitu", "earth"))
    print(f"wrote Keheng CSVs to {out}/octnov and {out}/dec")


if __name__ == "__main__":
    {"history": history, "confirm": confirm}[sys.argv[1]](*sys.argv[2:])
