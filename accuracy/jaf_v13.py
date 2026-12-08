#!/usr/bin/env python3
"""Justified Adaptive fluX v1.3 speed correction, as tested (2026-12-07/08), in a
form that runs on spacedisk without the test harness.

v1.3 = v1.2 (hinge + latitude-weighted HEK coronal holes) + footpoint features
(fin = footpoint weight inside an observed hole, dedge = distance to the hole edge).
Same recipe as forecast_fp_test.py / forecast_fpint_test.write_csvs: "fresh" mode,
target t corrected at issue b0 = max(run start + 3.6 h, t - 24 h), lead = t - b0,
one ridge model per lead hour 0..24, mixed with blend(raw, p27) by MIX[lead].

Fallbacks, decided in advance (ih_forecast_log.txt 2026-12-08):
  holes stale (newest HEK detection older than HEK_STALE_D before the issue)
      -> "hinge" (no holes, no footpoints)
  holes fine but no footpoint ensemble for that target -> "v12" (hinge + holes)
  otherwise -> "v13"

Inputs:
  model JSON  from build_v13_live.py (jaf_models format)
  HEK JSON    list of HEK coronal-hole events (hek_feed.py; same query as the history)
  L0 table    (map_time, L0) of the GONG maps, from MagConnectivity run.json files
  footpoints  directory of fp_<issue>.npz (fc_footpoints_live.py) or one big npz
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os

import numpy as np

import forecast_correction as fcx
import jaf_models
from eval_harness import BIN_S

H = round(3600 / BIN_S)
DAY = 86400.0
R_SUN_KM = 695700.0
ROT_DEG_PER_DAY = 13.2
SYN = 360.0 / 27.2753
LAT_DAYS = 3.0
SIGMA, AMIN = 20.0, 0.0          # the chosen hole weighting (forecast_ch2_test GRID (20, 0.0))
LAT_IN_HAND = round(3.6 * H)
AHEAD = 24 * H
HEK_STALE_D = 5.0


def unix(s):
    return dt.datetime.fromisoformat(s.replace("Z", "")).replace(tzinfo=dt.timezone.utc).timestamp()


def b0_deg(tu):
    d = dt.datetime.fromtimestamp(tu, dt.timezone.utc)
    return 7.25 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 158) / 365.25)


# ---- the model --------------------------------------------------------------
def hinge(X, I):
    raw, p0, p27 = X[:, I["raw"]], X[:, I["p0"]], X[:, I["p27"]]
    rise = np.maximum(raw - p0, 0)
    return np.hstack([X, np.c_[rise, np.maximum(raw - 500, 0), np.maximum(p27 - 500, 0), rise * (p27 > p0)]])


def design(kind, X, C, F, I):
    D = hinge(X, I)
    if kind == "hinge":
        return D
    D = np.c_[D, C]
    return np.c_[D, F] if kind == "v13" else D


def wpred(D, m):
    mean, std, coef = m
    return np.hstack([(D - mean) / std, np.ones((len(D), 1))]) @ coef


class Model:
    def __init__(self, path):
        self.M = jaf_models.load(path)
        self.feat = tuple(self.M["features"])
        self.I = {k: j for j, k in enumerate(self.feat)}
        self.mix = {int(k): float(v) for k, v in self.M["mix"].items()}

    def predict(self, kind, L, X, C, F):
        m = self.M["leads"][L][kind]
        mix = self.mix[min(L, 48)]
        bl = 0.5 * X[:, self.I["raw"]] + 0.5 * X[:, self.I["p27"]]
        return mix * wpred(design(kind, X, C, F, self.I), m) + (1 - mix) * bl

    def band(self, L, kind):
        b = self.M["band"][L][kind]
        return b["q10"], b["q90"], b["q25"], b["q75"]


# ---- coronal holes (HEK) -----------------------------------------------------
class Holes:
    """Both hole products from one HEK file, exactly as the history tests built them:
    ch  = latitude-weighted area crossing central meridian (forecast_ch2_test.CH2)
    fp  = holes in Carrington coordinates for the footpoint features (conn_hole_check)."""

    def __init__(self, hek_path, l0_table):
        r = json.load(open(hek_path))
        u = {(x["frm_specificid"], x["event_starttime"]): x for x in r}
        self.mt, self.ml = l0_table
        ch, fp, ids = [], [], {}
        self.newest = 0.0
        for x in u.values():
            if not x.get("area_atdiskcenter"):
                continue
            lat, lon = float(x["hgs_y"]), float(x["hgs_x"])
            t = 0.5 * (unix(x["event_starttime"]) + unix(x["event_endtime"]))
            self.newest = max(self.newest, unix(x["event_endtime"]))
            hid = ids.setdefault(x["frm_specificid"], len(ids))
            if abs(lat) < 45 and -80 <= lon <= 20:
                ch.append((t, t - lon / ROT_DEG_PER_DAY * DAY,
                           100 * float(x["area_atdiskcenter"]) / (2 * np.pi * R_SUN_KM ** 2), lat, hid))
            if abs(lon) <= 80 and len(self.mt):
                rad = np.degrees(np.sqrt(float(x["area_atdiskcenter"]) / np.pi) / R_SUN_KM)
                fp.append((t, (lon + self.l0_at(t)) % 360, lat, rad, hid))
        self.ch = np.array(sorted(ch)).reshape(-1, 5)
        self.fp = np.array(sorted(fp)).reshape(-1, 5)
        self._snap = {}

    def l0_at(self, t):
        mt, ml = self.mt, self.ml
        i = int(np.clip(np.searchsorted(mt, t), 1, len(mt) - 1)) if len(mt) > 1 else 0
        if len(mt) > 1 and abs(mt[i - 1] - t) < abs(mt[i] - t):
            i -= 1
        return (ml[i] - SYN * (t - mt[i]) / DAY) % 360

    def stale(self, t0u):
        return t0u - self.newest > HEK_STALE_D * DAY

    def ch_feats(self, t_bin, t0_bin):
        cut = t0_bin * BIN_S - LAT_DAYS * DAY
        k = int(cut // 3600)
        if k not in self._snap:
            a = self.ch
            idx = np.nonzero((a[:, 0] <= cut) & (a[:, 0] >= cut - 2 * DAY))[0]
            newest = {}
            for i in idx:
                newest[int(a[i, 4])] = i
            self._snap[k] = np.array(sorted(newest.values()), int)
        j = self._snap[k]
        if not len(j):
            return np.zeros(2)
        tu = t_bin * BIN_S
        tcm, A, lat = self.ch[j, 1], self.ch[j, 2], self.ch[j, 3]
        w = A * np.exp(-((lat - b0_deg(tu - 3 * DAY)) / SIGMA) ** 2) * (A >= AMIN)
        fw = (tcm >= tu - 3.5 * DAY) & (tcm < tu - 2.0 * DAY)
        sw = (tcm >= tu - 5.0 * DAY) & (tcm < tu - 3.5 * DAY)
        return np.array([w[fw].sum(), w[sw].sum()])

    def fp_feats(self, e, mem):
        H_ = self.fp
        sel = (H_[:, 0] >= e - 10 * DAY) & (H_[:, 0] <= e - 3 * DAY)
        if not sel.any():
            return 0.0, 30.0
        newest = {}
        for i in np.nonzero(sel)[0]:
            newest[int(H_[i, 4])] = i
        h = H_[list(newest.values())]
        l1, b1, l2, b2 = map(np.radians, (mem[:, 0][:, None], mem[:, 1][:, None], h[:, 1][None], h[:, 2][None]))
        c = np.sin(b1) * np.sin(b2) + np.cos(b1) * np.cos(b2) * np.cos(l1 - l2)
        d = np.degrees(np.arccos(np.clip(c, -1, 1))) - h[:, 3][None]
        dm = d.min(axis=1)
        w = mem[:, 2] / mem[:, 2].sum()
        return float(w[dm < 0].sum()), float(np.clip(w @ dm, -10, 30))


def l0_table_from_runs(conn_root, since_u=None):
    """(map_time, L0) from MagConnectivity results/ballistic/runs/YYYY/MM/DD/HHMM/run.json;
    since_u limits the scan to recent days (live)."""
    maps = {}
    days = None
    if since_u is not None:
        d0 = dt.datetime.fromtimestamp(since_u, dt.timezone.utc).date()
        n = (dt.datetime.now(dt.timezone.utc).date() - d0).days + 2
        days = [d0 + dt.timedelta(days=i) for i in range(max(n, 1))]
    pats = ([os.path.join(conn_root, "runs", f"{d:%Y}", f"{d:%m}", f"{d:%d}", "*", "run.json") for d in days]
            if days else [os.path.join(conn_root, "runs", "*", "*", "*", "*", "run.json")])
    for pat in pats:
        for f in sorted(glob.glob(pat)):
            try:
                m = json.load(open(f))["map"]
                maps[unix(m["map_time"])] = float(m["L0"])
            except (OSError, ValueError, KeyError):
                continue
    mt = np.array(sorted(maps))
    return mt, np.array([maps[t] for t in mt])


# ---- footpoints ----------------------------------------------------------------
class Footpoints:
    """Footpoint ensembles keyed by (issue grid time, target hour), from one npz or a
    directory of fp_*.npz; lookup as forecast_fp_test.FP.feats (causal)."""

    def __init__(self, src, holes):
        files = sorted(glob.glob(os.path.join(src, "fp_*.npz"))) if os.path.isdir(src) else [src]
        self.ens = {}
        for f in files:
            with np.load(f) as z:   # read each array ONCE (npz decompresses on every d[key])
                d = {k: z[k] for k in ("issue", "target", "n", "offset", "lon", "lat", "w")}
            for a, b, n, o in zip(d["issue"], d["target"], d["n"], d["offset"]):
                if n:
                    s = slice(int(o), int(o) + int(n))
                    self.ens[(int(a), int(b))] = np.c_[d["lon"][s], d["lat"][s], d["w"][s]]
        self.grid = np.array(sorted({k[0] for k in self.ens}))
        self.holes = holes
        self.cache = {}

    def feats(self, t_bin, t0_bin):
        if not len(self.grid):
            return None
        t, t0 = t_bin * BIN_S, t0_bin * BIN_S
        th = int(round(t / 3600) * 3600)
        j = np.searchsorted(self.grid, min(t0, th - 6 * 3600), side="right") - 1
        if j < 0:
            return None
        key = (int(self.grid[j]), th)
        if key not in self.ens:
            return None
        if key not in self.cache:
            self.cache[key] = self.holes.fp_feats(key[0], self.ens[key])
        return self.cache[key]


# ---- one run ---------------------------------------------------------------------
def correct_run(S, fc, model, holes, foot, now_bin=None):
    """{t: (lead_h, raw, pred, lo80, hi80, lo50, hi50, kind)} in fresh mode.
    Targets whose issue time is after now_bin use now_bin (as jaf_daily)."""
    fcx.FEATURES = model.feat
    at = fcx.forecast_model_at(S, fc)
    bi = fc["issue_bin"]
    out = {}
    for t in sorted(fc["v"]):
        if t < bi + LAT_IN_HAND or t > bi + 48 * H:
            continue
        b0 = max(bi + LAT_IN_HAND, t - AHEAD)
        if now_bin is not None:
            b0 = min(b0, now_bin)
            if b0 < bi + LAT_IN_HAND:
                continue
        f = fcx.features(S, at, t, b0, end=bi + 48 * H)
        if f is None:
            continue
        L = min(24, round((t - b0) / H))
        X = np.array([[f[k] for k in model.feat]])
        if holes is None or holes.stale(b0 * BIN_S):
            kind, C, F = "hinge", None, None
        else:
            C = holes.ch_feats(t, b0)[None]
            F = foot.feats(t, b0) if foot is not None else None
            kind = "v13" if F is not None else "v12"
            F = np.array([F]) if F is not None else None
        p = float(model.predict(kind, L, X, C, F)[0])
        q10, q90, q25, q75 = model.band(L, kind)
        out[t] = ((t - b0) / H, f["raw"], p, p + q10, p + q90, p + q25, p + q75, kind)
    return out
