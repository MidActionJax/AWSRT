#!/usr/bin/env python3
"""Live HEK coronal-hole feed for Justified Adaptive fluX v1.3 (spacedisk cron, every 6 h).

Same query as the history pull (HEK event_type=ch, full disk, all FRMs; in practice
SPoCA on AIA 193), so the live features match what v1.3 was tested on.  Keeps one JSON
list of events (unique by frm_specificid + event_starttime), the last KEEP_D days.
Re-fetches from LOOKBACK_D before the newest event it has, since HEK adds detections
late (~3 days on 2026-12-07).  Writes atomically; a failed fetch leaves the file as is,
so jaf_v13 sees it go stale and falls back to the hinge model after 5 days.

    python3 hek_feed.py [--out ~/jaf_daily/hek/hek_ch.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.request

FIELDS = "event_starttime,event_endtime,frm_name,hgs_x,hgs_y,area_atdiskcenter,obs_channelid,frm_specificid"
URL = ("https://www.lmsal.com/hek/her?cosec=2&cmd=search&type=column&event_type=ch"
       "&event_starttime={a}&event_endtime={b}"
       "&event_coordsys=helioprojective&x1=-1200&x2=1200&y1=-1200&y2=1200"
       "&result_limit=500&page={page}&return=" + FIELDS)
KEEP_D, LOOKBACK_D, CHUNK_D = 45, 6, 3


def log(msg):
    print(f"[{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S}Z] {msg}", flush=True)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:          # noqa: BLE001 (network: retry, then give up)
            log(f"retry {k + 1}: {e}")
            time.sleep(10)
    raise RuntimeError("HEK unreachable")


def fetch(t, end):
    out = []
    while t < end:
        t2, page = min(t + dt.timedelta(days=CHUNK_D), end), 1
        while True:
            d = get(URL.format(a=f"{t:%Y-%m-%dT%H:%M:%S}", b=f"{t2:%Y-%m-%dT%H:%M:%S}", page=page))
            r = d.get("result", [])
            out += r
            if d.get("overmax") and r:
                page += 1
                continue
            break
        t = t2
        time.sleep(0.5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/jaf_daily/hek/hek_ch.json"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    have = json.load(open(a.out)) if os.path.exists(a.out) else []
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    newest = max((dt.datetime.fromisoformat(x["event_starttime"]) for x in have), default=now - dt.timedelta(days=KEEP_D))
    start = max(newest - dt.timedelta(days=LOOKBACK_D), now - dt.timedelta(days=KEEP_D))
    try:
        new = fetch(start, now)
    except RuntimeError as e:
        log(f"FAILED: {e}; keeping {len(have)} events (newest {newest:%Y-%m-%d %H:%M})")
        return 1
    u = {(x["frm_specificid"], x["event_starttime"]): x for x in have + new}
    keep = sorted((x for x in u.values()
                   if dt.datetime.fromisoformat(x["event_starttime"]) >= now - dt.timedelta(days=KEEP_D)),
                  key=lambda x: x["event_starttime"])
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(keep, f)
    os.replace(tmp, a.out)
    nw = max((x["event_endtime"] for x in keep), default="none")
    log(f"{len(new)} fetched since {start:%Y-%m-%d}, {len(keep)} kept, newest detection ends {nw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
