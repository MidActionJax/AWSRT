#!/usr/bin/env python3
"""Live footpoints for Justified Adaptive fluX v1.3 (spacedisk cron, hourly; cheap when
there is nothing to do).  Same recipe as fc_footpoints.py (Lulu's MagConnectivity code,
read-only; writes only to --out): for each 6-hour issue time t0 in the last --back-h
hours that has no file yet, the newest GONG map at or before t0, the mean measured
speed over [t0 - 3 h, t0], and the footpoint ensemble for targets t0 + 6 .. 54 h.
One file per issue: OUT/fp_<YYYYmmddTHH>.npz (same arrays as fc_footpoints.py).
Files older than --keep-d days are removed.

An issue is only done once the measured speed covers [t0 - 3 h, t0] (>= 3 values);
until then it waits for the next hour (no 450 km/s default, unlike the history run,
which only used it for gaps).

    PY=/data/zhlulu/.venv/bin/python
    nice -n 10 $PY fc_footpoints_live.py --out ~/jaf_daily/footpoints
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import sys
import time

import fc_footpoints as fcf
import numpy as np

STEP_H = 6


def measured(root, t0):
    """(t, v) for the years around t0 from MagConnectivity's in-situ archive."""
    tt, vv = [], []
    for y in sorted({dt.datetime.fromtimestamp(t0 - 86400, dt.timezone.utc).year,
                     dt.datetime.fromtimestamp(t0, dt.timezone.utc).year}):
        p = os.path.join(root, "input", "insitu", "earth", f"{y}.npz")
        if os.path.exists(p):
            d = np.load(p)
            tt.append(d["t_unix"]); vv.append(d["v_kms"].astype(float))
    return (np.concatenate(tt), np.concatenate(vv)) if tt else (np.array([]), np.array([]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.expanduser("~/jaf_daily/footpoints"))
    p.add_argument("--back-h", type=int, default=24)
    p.add_argument("--keep-d", type=int, default=20)
    p.add_argument("--now", help="pretend it is this UTC time (testing)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    now = (dt.datetime.fromisoformat(a.now).replace(tzinfo=dt.timezone.utc).timestamp() if a.now else time.time())
    last = int(now // (STEP_H * 3600)) * STEP_H * 3600
    todo = [t0 for t0 in range(last - a.back_h * 3600, last + 1, STEP_H * 3600)
            if not os.path.exists(os.path.join(a.out, f"fp_{dt.datetime.fromtimestamp(t0, dt.timezone.utc):%Y%m%dT%H}.npz"))]
    stamp = lambda: f"[{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S}Z]"
    if not todo:
        print(f"{stamp()} nothing to do", flush=True)
    index = fcf.build_map_index(fcf.ROOT) if todo else []
    mt = np.array([t for t, _ in index]).astype("datetime64[s]").astype(np.int64) if index else np.array([])
    for t0 in todo:
        tt, vv = measured(fcf.ROOT, t0)
        m = (tt > t0 - 3 * 3600) & (tt <= t0) & np.isfinite(vv)
        name = f"fp_{dt.datetime.fromtimestamp(t0, dt.timezone.utc):%Y%m%dT%H}.npz"
        if m.sum() < 3:
            print(f"{stamp()} {name}: measured speed not in yet, waiting", flush=True)
            continue
        i = np.searchsorted(mt, t0, side="right") - 1
        if i < 0:
            print(f"{stamp()} {name}: no map at or before the issue time", flush=True)
            continue
        v0 = float(np.mean(vv[m]))
        t_start = time.perf_counter()
        rows = fcf.work((index[i][1], [t0], [v0]))
        n = np.array([len(r[3]) for r in rows])
        tmp = os.path.join(a.out, name + ".tmp.npz")
        np.savez_compressed(tmp, issue=np.array([r[0] for r in rows]), target=np.array([r[1] for r in rows]),
                            v0=np.array([r[2] for r in rows]), n=n, offset=np.r_[0, np.cumsum(n)[:-1]],
                            lon=np.concatenate([r[3] for r in rows]), lat=np.concatenate([r[4] for r in rows]),
                            w=np.concatenate([r[5] for r in rows]), landed=np.array([r[6] for r in rows]),
                            spread=np.array([r[7] for r in rows]), ambiguous=np.array([r[8] for r in rows]),
                            map_file=os.path.basename(index[i][1]))
        os.replace(tmp, os.path.join(a.out, name))
        os.chmod(os.path.join(a.out, name), 0o664)
        print(f"{stamp()} {name}: map {os.path.basename(index[i][1])}, v0 {v0:.0f} km/s, {len(rows)} targets, "
              f"{(time.perf_counter() - t_start):.0f} s", flush=True)
    for f in glob.glob(os.path.join(a.out, "fp_*.npz")):
        if os.path.getmtime(f) < now - a.keep_d * 86400:
            os.remove(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
