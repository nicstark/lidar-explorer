#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private binning scheme catalog for trf.viz plot functions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_CATALOG: dict[str, np.ndarray] = {
    "linear": np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=float),
    "geometric": np.array([0, 1, 2, 4, 8, 16, 32, 64], dtype=float),
    "esri": np.array([0, 5, 20, 40, 100], dtype=float),
    "sqrt": np.array([0, 3, 6, 10, 16, 25, 40, 64], dtype=float),
    "schmidt": np.degrees(np.arccos(1.0 - np.arange(7) / 6.0)),
}


def slope_bins(scheme: str | npt.ArrayLike = "linear") -> np.ndarray:
    """Return slope bin edges in degrees for the given scheme or array-like edges.

    :param scheme: Named scheme (``'linear'``, ``'geometric'``, ``'esri'``,
        ``'sqrt'``, ``'schmidt'``) or an array-like of explicit bin edges.
        Defaults to ``'linear'``.
    :returns: 1-D numpy array of bin edges in degrees.
    :raises ValueError: For unrecognized scheme names or invalid array-like input.
    """
    if isinstance(scheme, str):
        if scheme in _CATALOG:
            return _CATALOG[scheme].copy()
        valid = ", ".join(f"'{s}'" for s in _CATALOG)
        raise ValueError(f"Unknown slope binning scheme {scheme!r}. Valid schemes: {valid}.")
    if np.ndim(scheme) == 0:
        raise TypeError(
            f"slope_bins() expects a scheme name (str) or array-like bin edges; got {type(scheme).__name__}."
        )
    edges = np.asarray(scheme, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Array-like bin edges must be a 1-D strictly monotonically increasing sequence.")
    if edges[0] < 0:
        raise ValueError("Array-like bin edges must start at or above 0°.")
    if edges[-1] > 90:
        raise ValueError("Array-like bin edges must not exceed 90°.")
    return edges


def aspect_bins(n_bins: int = 16) -> np.ndarray:
    """Return aspect bin edges in degrees, evenly spaced from 0° to 360°.

    :param n_bins: Number of equal-width bins. Must be positive. Defaults to 16.
    :returns: 1-D numpy array of n_bins+1 edges from 0 to 360 (inclusive).
    :raises ValueError: If n_bins is not a positive integer.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be a positive integer; got {n_bins}.")
    return np.linspace(0.0, 360.0, n_bins + 1)
