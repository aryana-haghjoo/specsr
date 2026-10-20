#!/usr/bin/env python3
"""Median line-flux offsets behind Figure 9, in the forms the figure hides.

The figure plots SR2 and prism flux against the reference on logarithmic axes
spanning three decades, and its boxes quote the median *ratio*. Two things make
that median look inconsistent with the one-to-one scatter the eye sees: fits of
zero amplitude count in the median but cannot be drawn on a log axis, and an
offset of 0.05 dex is invisible at that scale. This reports, per line and per
product, on exactly the figure's selection (reference S/N >= 5):

* the median ratio (as in the figure),
* the median log10 offset over the plotted (positive) points,
* the fraction of non-positive fits,
* the SR2 median split by redshift error |dv| < 500 km/s.

Run from the repository root:

    python scripts/line_flux_offsets.py
"""
import argparse
from pathlib import Path

import numpy as np

from specsr.evaluation.figures import LINE_FLUX_LINES, line_flux_rows

REPO = Path(__file__).resolve().parent.parent
NAMES = {1000: "[O II] 3727", 54: "Hbeta", 56: "[O III] 5007", 72: "Halpha"}
DV_GOOD = 500.0   # km/s

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--cache", default=str(REPO / "cache" / "predictions_val.npz"))
args = ap.parse_args()

rows = line_flux_rows(dict(np.load(args.cache, allow_pickle=True)))

print(f"{'line':13s} {'prod':5s} {'n':>4s} {'med ratio':>9s} {'med dex':>8s} "
      f"{'non-pos':>8s}")
print("-" * 54)
for li in LINE_FLUX_LINES:
    r = rows[rows[:, 2] == li]
    hr = r[:, 3]
    for col, lab in ((6, "SR2"), (11, "prism")):
        ratio = r[:, col] / hr
        pos = np.isfinite(r[:, col]) & (r[:, col] > 0)
        print(f"{NAMES[li]:13s} {lab:5s} {len(r):4d} {np.nanmedian(ratio):9.3f} "
              f"{np.median(np.log10(ratio[pos])):+8.3f} {1 - pos.mean():8.1%}")
    good = np.abs(r[:, 10]) < DV_GOOD
    print(f"{'':13s} SR2 |dv|<{DV_GOOD:.0f}: n={good.sum()} "
          f"median {np.nanmedian(r[good, 6] / hr[good]):.3f}; "
          f"otherwise {np.nanmedian(r[~good, 6] / hr[~good]):.3f}")
