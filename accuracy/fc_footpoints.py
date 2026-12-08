#!/usr/bin/env python3
"""P step 2 (2026-12-07): FORECAST-STYLE footpoints of the wind that will reach
Earth, using Lulu's MagConnectivity code read-only (run on spacedisk; writes
only to --out, never into MagConnectivity).

For each issue time t0 on a 6-hour grid:
  map   = the most recent GONG map at or before t0 (causal)
  speed = mean measured speed at Earth over [t0 - 3 h, t0] (causal; the archive
          run.json uses the measured speed AT the epoch, which a forecast can't)
  for each target hour t = t0 + 6 .. 54 h: the footpoint ensemble of
  connectivity.ensemble() (speed +- 75 km/s, R_ss 2.0 and 2.5, as per_epoch.py)
Output: one compressed npz with flat arrays (issue, target, member lon/lat/w).

    PY=/data/zhlulu/.venv/bin/python
    nice -n 10 $PY fc_footpoints.py --from 2026-02-01 --to 2026-12-07 --out ~/fc_footpoints --workers 4
    (--limit 20 for a timing pilot)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = "/data/clear/Website_CLEAR/Website/MagConnectivity"
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np                                     # noqa: E402

from connectivity import ensemble                      # noqa: E402
from pfss import PFSS                                  # noqa: E402
from per_epoch import _load_ephemerides, build_map_index  # noqa: E402

LEAD_H = np.arange(6, 55)                              # target hours after issue
V_SIGMA, V_MIN, N_V, RSS = 75.0, 300.0, 15, (2.0, 2.5)


def speed_before(t0, tt, vv):
    m = (tt > t0 - 3 * 3600) & (tt <= t0) & np.isfinite(vv)
    return float(np.mean(vv[m])) if m.sum() >= 3 else 450.0


def work(job):
    fits_path, issues, speeds = job
    eph, _ = _load_ephemerides(ROOT)
    earth = eph["Earth"]
    grid = PFSS.from_fits(fits_path, lmax=60, rss=2.5).on_grid()
    out = []
    for t0, v0 in zip(issues, speeds):
        for h in LEAD_H:
            when = np.datetime64(int(t0 + h * 3600), "s")
            en = ensemble(grid, when, earth, earth, target="Earth", v_kms=v0, v_sigma=V_SIGMA,
                          v_min=V_MIN, n_v=N_V, rss_values=RSS, ds=0.005)
            ok = en.member_status == "photosphere"
            out.append((t0, t0 + h * 3600, v0, en.member_lon[ok], en.member_lat[ok], en.member_weight[ok],
                        float(en.landed_fraction), float(en.spread_deg or 0.0), float(en.ambiguous)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="frm", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step-h", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N issue times (timing pilot)")
    a = p.parse_args()
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)

    index = build_map_index(ROOT)
    mt = np.array([t for t, _ in index]).astype("datetime64[s]").astype(np.int64)
    ins = np.load(os.path.join(ROOT, "input", "insitu", "earth", "2026.npz"))
    tt, vv = ins["t_unix"], ins["v_kms"].astype(float)
    t_a = np.datetime64(a.frm, "s").astype(np.int64)
    t_b = np.datetime64(a.to, "s").astype(np.int64)
    issues = np.arange(t_a, t_b + 1, a.step_h * 3600)
    if a.limit:
        issues = issues[:a.limit]
    groups = {}
    for t0 in issues:
        i = np.searchsorted(mt, t0, side="right") - 1
        if i < 0:
            continue
        groups.setdefault(index[i][1], []).append(int(t0))
    jobs = [(f, iss, [speed_before(t0, tt, vv) for t0 in iss]) for f, iss in sorted(groups.items())]
    print(f"{len(issues)} issue times, {len(jobs)} maps, {len(issues) * len(LEAD_H)} ensembles, {a.workers} workers", flush=True)
    t_start = time.perf_counter()
    rows = []
    with mp.Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
            rows += r
            if k % 20 == 0 or k == len(jobs):
                el = time.perf_counter() - t_start
                print(f"  {k}/{len(jobs)} maps, {len(rows)} ensembles, {el / 60:.1f} min, "
                      f"~{el / k * (len(jobs) - k) / 60:.0f} min left", flush=True)
    rows.sort(key=lambda r: (r[0], r[1]))
    n = np.array([len(r[3]) for r in rows])
    np.savez_compressed(os.path.join(os.path.expanduser(a.out), f"fc_footpoints_{a.frm}_{a.to}.npz"),
                        issue=np.array([r[0] for r in rows]), target=np.array([r[1] for r in rows]),
                        v0=np.array([r[2] for r in rows]), n=n, offset=np.r_[0, np.cumsum(n)[:-1]],
                        lon=np.concatenate([r[3] for r in rows]), lat=np.concatenate([r[4] for r in rows]),
                        w=np.concatenate([r[5] for r in rows]), landed=np.array([r[6] for r in rows]),
                        spread=np.array([r[7] for r in rows]), ambiguous=np.array([r[8] for r in rows]))
    print(f"done: {len(rows)} ensembles in {(time.perf_counter() - t_start) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
