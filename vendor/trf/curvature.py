#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""ZT terrain attribute functions computed from gradient and Hessian field tuples.

All functions are operator-agnostic: they accept the tuples returned by
``Terrain.gradient`` and ``Terrain.hessian`` and return a NumPy array.

Gradient convention: ``gradient = (q, p)`` where ``q = ∂z/∂y`` and
``p = ∂z/∂x``.  In ZT notation, H = q and G = p.

Hessian convention: ``hessian = (zxx, zyy, zxy)``.  ZT halved
coefficients (D = zxx/2, E = zyy/2, F = zxy) are internal to the
formulas and do not appear in any public signature.

Sign convention: positive curvature = concave upward (ZT standard).
Aspect follows GIS compass convention: north = 0, east = π/2, values
in (−π, π].  Flat cells return ``np.nan`` throughout.

Caller preconditions — behavior is undefined if these are violated:

* **Projected CRS.** Pixel dimensions must be in consistent linear units
  (metres, feet, etc.).  Geographic CRS inputs (degrees) produce slope
  and curvature values whose magnitudes are CRS-distortion-dependent and
  whose units are undefined.  Reproject before calling.
* **No raster rotation.** The affine transform's off-diagonal terms (b, c)
  must be zero or negligible.  A rotated raster means row and column axes
  do not align with the CRS x and y axes; ``np.gradient`` along array axes
  then mixes the two geographic partial derivatives, producing incorrect
  ``p`` and ``q``.  Re-orient before calling.
* **North-up orientation (dy < 0).** Row 0 must be the northernmost row.
  This holds for any standard north-up raster regardless of hemisphere;
  it is a raster-orientation constraint, not a hemisphere constraint.  A
  south-up raster (dy > 0) inverts the sign of ``q``, producing wrong
  aspect bearings and incorrect gradient-dependent curvature signs.
  Re-orient before calling.

Reference: Zevenbergen, L.W. and Thorne, C.R. (1987). Quantitative
analysis of land surface topography. *Earth Surface Processes and
Landforms*, 12(1), 47–56.
"""

import numpy as np

__all__ = [
    "slope",
    "aspect",
    "mean_curvature",
    "profile_curvature",
    "plan_curvature",
    "gaussian_curvature",
]


def profile_curvature(
    gradient: tuple[np.ndarray, np.ndarray],
    hessian: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Profile curvature — ZT formula ``2(DG² + EH² + FGH) / (G² + H²)``.

    Positive values indicate concave-up profiles (slope increasing downhill).
    Flat cells (G² + H² = 0) return ``np.nan`` without raising a warning.

    :param gradient: ``(q, p)`` tuple as returned by ``Terrain.gradient``.
    :param hessian: ``(zxx, zyy, zxy)`` tuple as returned by ``Terrain.hessian``.
    :returns: Profile curvature array with the same shape as each gradient element.
    """
    q, p = gradient
    zxx, zyy, zxy = hessian
    denom = p**2 + q**2
    numer = zxx * p**2 + zyy * q**2 + 2 * zxy * p * q
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom == 0, np.nan, numer / denom)


def plan_curvature(
    gradient: tuple[np.ndarray, np.ndarray],
    hessian: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Plan curvature — ZT formula ``2(DH² + EG² − FGH) / (G² + H²)``.

    Positive values indicate convergent (concave) plan shape; negative values
    indicate divergent (convex) plan shape.
    Flat cells (G² + H² = 0) return ``np.nan`` without raising a warning.

    :param gradient: ``(q, p)`` tuple as returned by ``Terrain.gradient``.
    :param hessian: ``(zxx, zyy, zxy)`` tuple as returned by ``Terrain.hessian``.
    :returns: Plan curvature array with the same shape as each gradient element.
    """
    q, p = gradient
    zxx, zyy, zxy = hessian
    denom = p**2 + q**2
    numer = zxx * q**2 + zyy * p**2 - 2 * zxy * p * q
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom == 0, np.nan, numer / denom)


def mean_curvature(hessian: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Mean curvature — ZT formula ``−(D + E)`` = ``−(zxx + zyy) / 2``.

    :param hessian: ``(zxx, zyy, zxy)`` tuple as returned by ``Terrain.hessian``.
    :returns: Mean curvature array with the same shape as each hessian element.
    """
    zxx, zyy, _ = hessian
    return -(zxx + zyy) / 2


def gaussian_curvature(hessian: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Gaussian curvature — ZT small-slope approximation ``zxx·zyy − zxy²``.

    :param hessian: ``(zxx, zyy, zxy)`` tuple as returned by ``Terrain.hessian``.
    :returns: Gaussian curvature array with the same shape as each hessian element.
    """
    zxx, zyy, zxy = hessian
    return zxx * zyy - zxy**2


def aspect(gradient: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Slope aspect — compass bearing of steepest descent in radians.

    Returns GIS compass convention: north = 0, east = π/2, south = ±π,
    west = −π/2; range (−π, π].  Flat cells (G² + H² = 0) return
    ``np.nan``.

    The uphill gradient in (east, north) map coordinates is ``(p, q)``.
    The downhill direction is therefore ``(−p, −q)``.  The GIS compass
    bearing from north, measured clockwise, is ``atan2(east, north)``
    applied to that vector: ``atan2(−p, −q)``.

    :param gradient: ``(q, p)`` tuple as returned by ``Terrain.gradient``.
    :returns: Aspect array with the same shape as each gradient element.
    """
    q, p = gradient
    result = np.arctan2(-p, -q)
    flat = (p == 0) & (q == 0)
    return np.where(flat, np.nan, result)


def slope(gradient: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Slope magnitude — ZT formula ``sqrt(G² + H²)``.

    :param gradient: ``(q, p)`` tuple as returned by ``Terrain.gradient``.
    :returns: Slope magnitude array with the same shape as each gradient element.
    """
    q, p = gradient
    return np.sqrt(p**2 + q**2)
