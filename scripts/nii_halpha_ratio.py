#!/usr/bin/env python3
"""How much [N II] does the prism H-alpha flux carry?

At prism resolution H-alpha and [N II] 6548, 6583 are one feature, so a single
Gaussian on it measures their sum. The grating resolves them. Fitting the three
jointly in the grating spectrum (fixed relative centres, one shared width, the
model `linefit.fit_hbeta_oiii` uses for the [O III] complex) gives [N II]/H-alpha
for each galaxy in Figure 9's H-alpha panel, and so the excess the prism should
show: 1 + ([N II] 6548 + 6583)/H-alpha.

Run from the repository root:

    python scripts/nii_halpha_ratio.py
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from specsr.evaluation.figures import line_flux_rows

REPO = Path(__file__).resolve().parent.parent
C = 299792.458
REST_UM = np.array([0.65481, 0.65628, 0.65835])   # [N II] 6548, Halpha, [N II] 6583
WINDOW_KMS = 4000.0


def fit_ha_nii(wave, flux, z):
    """(A_6548, A_Ha, A_6583) of a shared-width three-Gaussian fit, or None."""
    centres = REST_UM * (1.0 + z)
    lam0 = centres[1]
    v_all = (wave - lam0) / lam0 * C
    m = np.abs(v_all) <= WINDOW_KMS
    if centres[0] < wave[0] or centres[2] > wave[-1] or m.sum() < 30:
        return None
    v, y = v_all[m], flux[m]
    vc = (centres - lam0) / lam0 * C

    def model(p):
        g = p[0] + p[1] * v
        for amp, v0 in zip(p[3:], vc, strict=True):
            g = g + amp * np.exp(-0.5 * ((v - v0) / p[2]) ** 2)
        return g

    med = float(np.median(y))
    amp0 = max(float(np.max(y) - med), 1e-6)
    r = least_squares(lambda p: model(p) - y,
                      [med, 0.0, 150.0, 0.03 * amp0, amp0, 0.1 * amp0],
                      bounds=([-np.inf, -np.inf, 40.0, 0, 0, 0],
                              [np.inf, np.inf, 3000.0, np.inf, np.inf, np.inf]),
                      max_nfev=4000)
    return r.x[3:] if r.success else None


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--cache", default=str(REPO / "cache" / "predictions_val.npz"))
args = ap.parse_args()

d = dict(np.load(args.cache, allow_pickle=True))
wave, z = np.asarray(d["wave"], float), np.asarray(d["z_true"], float)
hm, hs = np.asarray(d["hi_mean"], float), np.asarray(d["hi_std"], float)
hr = (np.asarray(d["flux_high"], float) - hm[:, None]) / hs[:, None]

# The galaxies of Figure 9's H-alpha panel, with their prism-to-reference ratio.
rows = line_flux_rows(d)
rows = rows[rows[:, 2] == 72]
out = []
for row in rows:
    g = int(np.flatnonzero(np.isclose(z, row[0]))[0])
    amps = fit_ha_nii(wave, hr[g], z[g])
    if amps is None or amps[1] <= 0:
        continue
    out.append((amps[2] / amps[1], (amps[0] + amps[2]) / amps[1], row[11] / row[3]))
out = np.asarray(out)

print(f"{len(out)} H-alpha lines (median z {np.median(rows[:, 0]):.2f})")
print(f"median [N II] 6583 / Halpha          : {np.median(out[:, 0]):.3f}")
print(f"median ([N II] 6548 + 6583) / Halpha : {np.median(out[:, 1]):.3f}")
print(f"predicted prism excess               : {1 + np.median(out[:, 1]):.3f}")
print(f"measured prism / reference (median)  : {np.nanmedian(out[:, 2]):.3f}")
