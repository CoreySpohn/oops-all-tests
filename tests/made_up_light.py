"""A filter and a cool star, made up by formula, as fine in wavelength as real ones.

The filter has steep sides and ripples. The star has a falling continuum with 9,000
lines, given as its mean flux at 10 pc in each cell between two of ``EDGES_NM``.
"""

import numpy as np

FILTER_NM = np.linspace(2948.0, 3901.0, 706)
PASSED = 0.45 * (1 + 0.06 * np.sin(FILTER_NM / 23) + 0.03 * np.sin(FILTER_NM / 7.1))
PASSED /= 1 + np.exp((3170 - FILTER_NM) / 6)
PASSED /= 1 + np.exp((FILTER_NM - 3540) / 8)

EDGES_NM = np.geomspace(2900.0, 3950.0, 4600)


def _flux_jy():
    """9.5 Jy at 2900 nm, falling as 1 / lambda, less what the lines take away."""
    draws = np.random.default_rng(1)
    cell = draws.integers(0, EDGES_NM.size - 1, 9000)
    depth = np.bincount(cell, draws.lognormal(-3.6, 1.0, cell.size), EDGES_NM.size - 1)
    depth = np.convolve(depth, [0.1, 0.8, 0.1], "same")
    return 9.5 * 2900.0 / EDGES_NM[1:] * np.exp(-depth)


FLUX_JY = _flux_jy()
