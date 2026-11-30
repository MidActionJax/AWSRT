#!/usr/bin/env python3
"""Version 1.1 of the corrected forecasts, beside version 1, for scoring.

Version 1.1 = version 1 with corrected density never below 0.5 cm^-3
(forecast_multivar.N_FLOOR; see the comment there).  The rule is a floor on
the final value, so v1.1 is exactly max(v1 density, 0.5) with every other
column unchanged; this copies a forecasts_jaf tree into a new tree that way
(checked 2026-11-30: rerunning all 44 delivered runs with the floor gives the
same files).  The source tree is never modified.

    python3 jaf_v11_folder.py                       (spacedisk defaults)
    python3 jaf_v11_folder.py --src DIR --out DIR
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

FH = "/data/clear/Website_CLEAR/Website/RealTimeSW/input/forecast_ih"
N_FLOOR = 0.5

README = """# Justified Adaptive fluX, version 1.1

Same files and layout as forecasts_jaf/ (one RESULTS_<src>_<stamp>/jaf_<stamp>.csv
per run: time, v, n, b, bz, T), with one change: corrected density n is
never below 0.5 cm^-3. Everything else is identical.

Why: the density correction is a linear fit. In very fast wind (e.g. Nov 8-10,
726 km/s measured) it extrapolated below zero and the old floor (5% of the raw
model) held it at ~0.1 cm^-3. 0.5 cm^-3 is the 0.1th percentile of measured
density and was the best of seven guards tested on pre-October history only.

forecasts_jaf/ keeps version 1 for every run made before 2026-11-30 (the
frozen results); runs corrected from 2026-11-30 on use version 1.1 there too.
{changed} of {rows} rows differ from forecasts_jaf/ (all density < 0.5 there).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=FH + "/forecasts_jaf")
    ap.add_argument("--out", default=FH + "/forecasts_jaf_v11")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.out):
        raise SystemExit("--out must differ from --src")
    rows = changed = runs = 0
    for f in sorted(glob.glob(os.path.join(a.src, "RESULTS_*", "jaf_*.csv"))):
        d = os.path.join(a.out, os.path.basename(os.path.dirname(f)))
        os.makedirs(d, exist_ok=True)
        with open(f, newline="") as fi:
            r = csv.DictReader(fi)
            fields, data = r.fieldnames, list(r)
        for row in data:
            rows += 1
            if row["n"] != "" and float(row["n"]) < N_FLOOR:
                row["n"] = f"{N_FLOOR:.4f}"
                changed += 1
        tmp = os.path.join(d, os.path.basename(f) + ".tmp")
        with open(tmp, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
        os.replace(tmp, os.path.join(d, os.path.basename(f)))
        for p, mode in ((d, 0o2775), (os.path.join(d, os.path.basename(f)), 0o664)):
            try:
                os.chmod(p, mode)
            except OSError:
                pass
        runs += 1
    with open(os.path.join(a.out, "README_jaf_v11.md"), "w") as fo:
        fo.write(README.format(changed=changed, rows=rows))
    print(f"{runs} runs, {rows} rows, density raised to {N_FLOOR} in {changed} -> {a.out}")


if __name__ == "__main__":
    main()
