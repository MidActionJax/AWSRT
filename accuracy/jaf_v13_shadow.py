#!/usr/bin/env python3
"""SHADOW run of Justified Adaptive fluX v1.3 on spacedisk (hourly cron, next to
jaf_daily.py).  Corrects every new IH run with v1.3 and writes

  forecasts_jaf_v13/RESULTS_<src>_<stamp>/jaf_<stamp>.csv        time,v      (Keheng's scorer)
  forecasts_jaf_v13/RESULTS_<src>_<stamp>/jaf_v13_<stamp>.csv    + lead, raw, bands, kind

The website does NOT read this folder; the live forecast stays v1.1 until Lulu says
otherwise.  Same fresh-mode timing and FINAL rule as jaf_daily.py.  The kind column
says which model made each value: v13, v12 (no footpoints yet) or hinge (HEK stale).

    python3 jaf_v13_shadow.py            (cron; spacedisk defaults)
    python3 jaf_v13_shadow.py --now 2026-12-09T06:00 ...   (replay for testing)
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                   # noqa: E402

import forecast_correction as fcx    # noqa: E402
import forecast_eval as fe           # noqa: E402
import jaf_v13                       # noqa: E402
import obs_store                     # noqa: E402
from eval_harness import BIN_S, fetch  # noqa: E402

H = round(3600 / BIN_S)
ROOT = "/data/clear/Website_CLEAR/Website/RealTimeSW"
CONN = "/data/clear/Website_CLEAR/Website/MagConnectivity/results/ballistic"
OBS_STALE_H = 6.0


def log(msg):
    print(f"[{dt.datetime.utcnow():%Y-%m-%d %H:%M:%S}Z] {msg}", flush=True)


def ubin_iso(s):
    return round(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() / BIN_S)


def l0_table(state, conn, now_u):
    """GONG map L0s, cached in STATE/l0_table.json; only the last few days are re-scanned."""
    p = os.path.join(state, "l0_table.json")
    tab = {float(k): v for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
    since = max(tab) - 2 * 86400 if tab else now_u - 60 * 86400
    mt, ml = jaf_v13.l0_table_from_runs(conn, since_u=since)
    tab.update(zip(mt.tolist(), ml.tolist()))
    tab = {k: v for k, v in tab.items() if k >= now_u - 90 * 86400}
    tmp = p + ".tmp"
    json.dump({str(k): v for k, v in tab.items()}, open(tmp, "w"))
    os.replace(tmp, p)
    mt = np.array(sorted(tab))
    return mt, np.array([tab[t] for t in mt])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forecasts", default=f"{ROOT}/input/forecast_ih/forecasts")
    ap.add_argument("--out", default=f"{ROOT}/input/forecast_ih/forecasts_jaf_v13")
    ap.add_argument("--insitu", default=obs_store.DEFAULT_DIR)
    ap.add_argument("--series", default=f"{ROOT}/products/earth.json")
    ap.add_argument("--model", default=os.path.join(HERE, "jaf_v13_model_20261208.json"))
    ap.add_argument("--hek", default=os.path.expanduser("~/jaf_daily/hek/hek_ch.json"))
    ap.add_argument("--footpoints", default=os.path.expanduser("~/jaf_daily/footpoints"))
    ap.add_argument("--conn", default=CONN)
    ap.add_argument("--state", default=os.path.join(HERE, "state_v13"))
    ap.add_argument("--first", default="2026-12-08", help="only runs starting on/after this (UTC)")
    ap.add_argument("--now", help="pretend it is this UTC time (testing)")
    a = ap.parse_args()

    now_bin = ubin_iso(a.now) if a.now else round(time.time() / BIN_S)
    first_bin = ubin_iso(a.first)
    os.makedirs(a.state, exist_ok=True)

    doc = fetch(path=a.series)
    obs_store.extend_obs(doc, a.insitu)
    if a.now:
        for key in ("obs", "model"):
            d = doc[key]
            keep = [i for i, t in enumerate(d["t"]) if round(t / BIN_S) <= now_bin]
            for f in list(d):
                if isinstance(d[f], list) and len(d[f]) == len(d["t"]):
                    d[f] = [d[f][i] for i in keep]
    last_obs = max(round(t / BIN_S) for t, v in zip(doc["obs"]["t"], doc["obs"]["v"]) if v is not None)
    obs_ok = (now_bin - last_obs) <= OBS_STALE_H * H

    model = jaf_v13.Model(a.model)
    holes = None
    if os.path.exists(a.hek):
        holes = jaf_v13.Holes(a.hek, l0_table(a.state, a.conn, now_bin * BIN_S))
        age_d = (now_bin * BIN_S - holes.newest) / 86400
        log(f"HEK: newest detection {age_d:.1f} d old{' -> STALE, hinge fallback' if holes.stale(now_bin * BIN_S) else ''}")
    else:
        log(f"HEK file missing ({a.hek}) -> hinge fallback")
    foot = jaf_v13.Footpoints(a.footpoints, holes) if holes is not None and os.path.exists(a.footpoints) else None
    S = fcx.Series(doc)

    done = 0
    for sat in sorted(glob.glob(os.path.join(a.forecasts, "RESULTS_*", "IH", "sat_earth_*.sat"))):
        name = os.path.basename(os.path.dirname(os.path.dirname(sat)))
        stamp = name.split("_")[-1]
        b_stamp = round(dt.datetime.strptime(stamp, "%y%m%dt%H%M").replace(tzinfo=dt.timezone.utc).timestamp() / BIN_S)
        if b_stamp < first_bin or os.path.exists(os.path.join(a.state, name + ".final")):
            continue
        v, n, b, b0 = fe.load_forecast(sat)
        fc = {"name": name, "issue_bin": b0, "v": v, "n": n, "b": b}
        out = jaf_v13.correct_run(S, fc, model, holes, foot, now_bin=now_bin)
        if not out:
            log(f"{name}: nothing correctable yet")
            continue
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o2775)
        rows = sorted(out.items())
        iso = lambda t: dt.datetime.utcfromtimestamp(t * BIN_S).strftime("%Y-%m-%dT%H:%M:%SZ")
        for fn, head, fmt in ((f"jaf_{stamp}.csv", "time,v", lambda t, r: f"{iso(t)},{r[2]:.1f}"),
                              (f"jaf_v13_{stamp}.csv", "time,lead_h,raw_v,v,lo80,hi80,lo50,hi50,kind",
                               lambda t, r: f"{iso(t)},{r[0]:.2f},{r[1]:.1f}," + ",".join(f"{x:.1f}" for x in r[2:7]) + f",{r[7]}")):
            p = os.path.join(d, fn)
            with open(p + ".tmp", "w") as f:
                f.write(head + "\n" + "\n".join(fmt(t, r) for t, r in rows) + "\n")
            os.replace(p + ".tmp", p)
            os.chmod(p, 0o664)
        kinds = {}
        for _, r in rows:
            kinds[r[7]] = kinds.get(r[7], 0) + 1
        final = obs_ok and now_bin >= b0 + 48 * H - 24 * H + H
        if final:
            open(os.path.join(a.state, name + ".final"), "w").write(f"{dt.datetime.utcnow():%FT%TZ}\n")
        done += 1
        log(f"{name}: {len(rows)} bins {kinds}{' (FINAL)' if final else ''}")
    log(f"done: {done} runs updated")


if __name__ == "__main__":
    main()
