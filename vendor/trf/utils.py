#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Utility functions for TRF module."""

from pathlib import Path

import numpy as np


def vector(az: float, el: float) -> np.ndarray:
    """
    Convert compass azimuth and elevation to a normalized direction vector.

    :param az: Compass direction (from north, increasing clockwise).  In degrees [0-359]
    :param el: Elevation above idealized horizon. In degrees [0-90].  0=horizon, 90=overhead
    :return: normalized vector (as 1-D numpy array) representing light direction
    """
    az_rad = float(az) * (np.pi / 180)
    el_rad = float(el) * (np.pi / 180)

    lv = np.array(
        [
            np.sin(az_rad) * np.cos(el_rad),  # X
            np.cos(az_rad) * np.cos(el_rad),  # Y
            np.sin(el_rad),  # Z
        ]
    )
    lv /= np.sqrt((lv**2).sum())
    return lv


def read_sky_config(path: str | Path) -> np.ndarray:
    """
    Parse a sky-model configuration file.

    The file format is a plain-text header followed by CSV data lines of
    ``azimuth,elevation,weight``.  Header lines and blank lines are skipped
    automatically; data lines are identified as those containing exactly
    three comma-separated numeric values.

    :param path: Path to the sky configuration file.
    :returns: Structured NumPy array with fields ``az`` (float), ``el``
        (float), and ``wt`` (float), one row per light.  Weights are
        normalized to sum to exactly 1.0.
    """
    dt = np.dtype([("az", float), ("el", float), ("wt", float)])
    rows: list[tuple[float, float, float]] = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 3:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    result = np.array(rows, dtype=dt)
    wt_sum = result["wt"].sum()
    if wt_sum > 0:
        result["wt"] /= wt_sum
    return result


def clamp(arr: np.ndarray) -> np.ndarray:
    """Clamp array values to [0, 1]."""
    return np.clip(arr, 0, 1)


def soft(arr: np.ndarray) -> np.ndarray:
    """Map [-1, 1] to [0, 1] linearly."""
    return (arr + 1) / 2


def half(arr: np.ndarray) -> np.ndarray:
    """Map [-1, 1] to [0, 1] with a squared (gamma) response."""
    return ((arr + 1) / 2) ** 2


def s_curve_tanh(x: np.ndarray, contrast: float, brightness: float = 0.0) -> np.ndarray:
    """
    S-curve contrast stretch via tanh.  Brown (2014) equation 7.

    Maps unbounded zero-centered input (e.g. fractional Laplacian output) to
    ``(-1, +1)``, compressing outliers smoothly rather than clipping them.
    Pair with a reversed colormap so that ridges (positive values) appear light.

    :param x: Input array, zero-centered and unbounded.
    :param contrast: Steepness of the S-curve (Brown's *a*).  Trades contrast
        in outlier ridges/canyons against midtone separation.  A useful
        starting point is ``1.0 / np.std(x)``.
    :param brightness: Midtone shift (Brown's *b*).  Default ``0.0`` places
        mid-gray at zero (terrain equal to its surroundings).
    :returns: Array in ``(-1, +1)``.
    """
    return np.tanh(contrast * x + brightness)


def s_curve_algebraic(x: np.ndarray, contrast: float, brightness: float = 0.0) -> np.ndarray:
    """
    S-curve contrast stretch via algebraic sigmoid.  Brown (2014) equation 8.

    Equivalent in shape to :func:`s_curve_tanh` but computed as
    ``(az + b) / sqrt(1 + (az + b)^2)``.  Slightly cheaper to evaluate and
    avoids the exponential; behaviour near the tails is marginally less
    aggressive than ``tanh``.

    :param x: Input array, zero-centered and unbounded.
    :param contrast: Steepness of the S-curve (Brown's *a*).
    :param brightness: Midtone shift (Brown's *b*).  Default ``0.0``.
    :returns: Array in ``(-1, +1)``.
    """
    z = contrast * x + brightness
    return z / np.sqrt(1.0 + z**2)
