"""The residual maps must place each pixel at its own wavelength.

The project grid is logarithmic. Until 1.2.1 the maps were drawn with
``imshow`` and a linear extent, which spaces pixels uniformly: every ridge sat
at the wrong wavelength while the emission-line tracks drawn over it were
correct (H-alpha at z = 3, 2.63 um, appeared at 3.49 um). These tests build the
figure on a log grid and check where a single bright pixel lands.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402

from specsr import plotting  # noqa: E402

WL = np.geomspace(1.0, 5.3, 400)


def _meshes(fig):
    """The three map panels' meshes (the colorbar carries a fourth)."""
    return [c for ax in fig.axes[:3] for c in ax.collections if isinstance(c, QuadMesh)]


def test_bright_pixel_is_drawn_at_its_wavelength():
    n = 12
    lr = np.zeros((n, WL.size))
    hr = np.zeros_like(lr)
    j = int(np.searchsorted(WL, 2.625))       # H-alpha at z = 3
    lr[:, j] = 1.0
    fig = plotting.plot_residual_maps(WL, lr, hr, hr, z_true=np.linspace(1, 4, n))
    try:
        meshes = _meshes(fig)
        assert len(meshes) == 3
        coords = meshes[0].get_coordinates()          # (rows+1, cols+1, 2)
        x_edges = coords[0, :, 0]
        assert x_edges.size == WL.size + 1
        # The bright pixel's cell straddles its true wavelength, not the
        # uniformly spaced position an extent would give it (~3.49 um).
        assert x_edges[j] < WL[j] < x_edges[j + 1]
        assert abs(0.5 * (x_edges[j] + x_edges[j + 1]) - 2.625) < 0.01
    finally:
        plotting.plt.close(fig)


def test_maps_span_the_grid():
    lr = np.random.default_rng(0).normal(size=(5, WL.size))
    fig = plotting.plot_residual_maps(WL, lr, lr * 0, lr * 0, z_true=np.arange(5.0))
    try:
        for ax in fig.axes[:3]:
            assert ax.get_xlim() == (WL[0], WL[-1])
    finally:
        plotting.plt.close(fig)
