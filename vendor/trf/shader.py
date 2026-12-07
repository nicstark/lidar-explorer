#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Terrain shading algorithms.

All reflectance shaders share the signature ``(snv, az, el, ...)``:

- **snv** — surface normal vectors, shape ``(ny, nx, 3)``.
- **az**  — light azimuth in degrees (compass bearing, 0 = north, clockwise).
- **el**  — light elevation in degrees above the horizon (0 = horizon, 90 = overhead).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import utils

if TYPE_CHECKING:
    from .terrain import Terrain


def lambert(snv: np.ndarray, az: float, el: float) -> np.ndarray:
    """Lambertian (cosine) shading."""
    lv = utils.vector(az, el)
    return np.dot(snv, lv)


def aspect_shade(snv: np.ndarray, az: float, el: float) -> np.ndarray:
    """Shading based purely on aspect (slope facing direction), ignoring steepness."""
    x = snv[:, :, 0]
    y = snv[:, :, 1]

    with np.errstate(all="ignore"):
        mag = np.sqrt(x**2 + y**2)
        aspect_vectors = np.stack([x / mag, y / mag, np.zeros_like(x)], 2)

    az_rad = np.radians(az)
    light_xy = np.array([np.sin(az_rad), np.cos(az_rad), 0.0])
    return np.dot(aspect_vectors, light_xy)


def lommel_seeliger(snv: np.ndarray, az: float, el: float) -> np.ndarray:
    """Lommel-Seeliger single-scattering reflectance model."""
    lv = utils.vector(az, el)
    cv = np.array([0.0, 0.0, 1.0])
    cos_e = np.dot(snv, cv)
    cos_i = np.dot(snv, lv)
    bv = np.zeros(cos_i.shape)
    bv[cos_i >= 0] = 1 / (1 + (cos_e[cos_i >= 0] / cos_i[cos_i >= 0]))
    return bv


def minnaerts_reflectance(snv: np.ndarray, az: float, el: float, k: float) -> np.ndarray:
    """Minnaert reflectance with limb-darkening exponent *k*."""
    lv = utils.vector(az, el)
    _k = min(abs(k), 1)
    cv = np.array([0.0, 0.0, 1.0])
    cos_e = np.dot(snv, cv)
    cos_i = np.dot(snv, lv)

    with np.errstate(invalid="ignore"):
        bv = cos_i**_k * cos_e ** (_k - 1)
    bv[np.isnan(bv)] = 0
    return bv


def oren_nayar(snv: np.ndarray, az: float, el: float, sigma: float) -> np.ndarray:
    """Oren-Nayar rough-surface diffuse reflectance.

    Parameters
    ----------
    snv : array, shape (ny, nx, 3)
        Surface normal vectors.
    az : float
        Light azimuth (degrees, compass bearing).
    el : float
        Light elevation (degrees above horizon).
    sigma : float
        Roughness parameter — standard deviation of the microfacet angle
        distribution, in radians.
    """
    # Adapted from:
    # https://github.com/ranjak/opengl-tutorial/blob/master/shaders/illumination/diramb_orennayar_pcn.vert

    lv = utils.vector(az, el)
    cv = np.array([0.0, 0.0, 1.0])

    a = 1 - 0.5 * sigma**2 / (sigma**2 + 0.57)
    b = 0.45 * sigma**2 / (sigma**2 + 0.09)

    cos_i = np.dot(snv, lv)
    cos_i[cos_i < 0] = 0

    cos_e = np.dot(snv, cv)

    cos_az_sin_a_tan_b = (np.dot(lv, cv) - (cos_e * cos_i)) / np.maximum(cos_e, cos_i)

    return cos_i * (a + b * np.maximum(0, cos_az_sin_a_tan_b))


def _march_rows(dem: np.ndarray, dh_step: float, p: float, *, diag_left: bool) -> np.ndarray:
    """March shadow rays forward along rows (top → bottom).

    Implements the core shadow-propagation loop for the north quadrant.
    Other quadrants orient their DEM into this frame via flip/transpose
    before calling.

    Parameters
    ----------
    dem : 2D array
        Elevation grid, oriented so that light enters from the top edge.
    dh_step : float
        Height drop per row step (``abs(delta_z / delta_primary) × cellsize``).
    p : float
        Interpolation weight for the diagonal neighbor
        (``abs(delta_secondary / delta_primary)``).
    diag_left : bool
        If True the diagonal neighbour is to the left (``:-2``),
        otherwise to the right (``2:``).
    """
    result = np.zeros(dem.shape)
    shadow = np.pad(dem, 1, "edge")

    for line in range(1, dem.shape[0] + 1):
        d = dem[line - 1, :]
        prev = shadow[line - 1, 1:-1]
        sl = shadow[line, 1:-1]
        a = result[line - 1]
        diag = shadow[line - 1, :-2] if diag_left else shadow[line - 1, 2:]
        tst = prev * (1 - p) + diag * p - dh_step
        mask = d < tst
        sl[mask] = tst[mask]
        a[mask] = tst[mask] - d[mask]

    return result


def _march_rows_batch(
    dem: np.ndarray, dh_step: np.ndarray, p: np.ndarray, wt: np.ndarray, *, diag_left: bool
) -> np.ndarray:
    """March shadow rays for a batch of lights together, row by row.

    Reproduces :func:`_march_rows`' shadow decisions for every light in the
    batch, but keeps only the current shadow row per light, never a full
    raster, and returns the weighted sum of the lights' shadow indicators.
    All lights must share the orientation of *dem* and the diagonal side.

    :param dem: Elevation grid, oriented so that light enters from the top
        edge.  Its dtype is the working precision.
    :param dh_step: Per-light height drop per row step, shape ``(L,)``.
    :param p: Per-light interpolation weight for the diagonal neighbour,
        shape ``(L,)``.
    :param wt: Per-light weight, shape ``(L,)``.
    :param diag_left: If True the diagonal neighbour is to the left,
        otherwise to the right.
    :returns: Array of *dem*'s shape and dtype: at each cell, the sum of
        ``wt`` over the lights that shadow it.
    """
    dem = np.ascontiguousarray(dem)
    dtype = dem.dtype
    nrows, ncols = dem.shape
    dh = dh_step.astype(dtype)[:, None]
    p = p.astype(dtype)[:, None]
    q = 1 - p
    wt = wt.astype(dtype)

    out = np.empty(dem.shape, dtype=dtype)
    # Shadow surface of the previous row, one row per light; the first row's
    # predecessor is the DEM's own first row (the edge pad of _march_rows).
    prev = np.repeat(dem[:1], len(wt), axis=0)
    tst = np.empty_like(prev)
    tmp = np.empty_like(prev)
    shadowed = np.empty(prev.shape, dtype=bool)

    for r in range(nrows):
        # The padded shadow array's outer columns are never raised, so the
        # diagonal neighbour beyond the edge is the previous DEM row's edge.
        prev_dem = dem[r - 1] if r else dem[0]
        # Same expression and operation order as _march_rows:
        # prev * (1 - p) + diag * p - dh_step
        np.multiply(prev, q, out=tst)
        if diag_left:
            np.multiply(prev[:, :-1], p, out=tmp[:, 1:])
            np.multiply(prev_dem[0], p, out=tmp[:, :1])
        else:
            np.multiply(prev[:, 1:], p, out=tmp[:, :-1])
            np.multiply(prev_dem[-1], p, out=tmp[:, -1:])
        tst += tmp
        tst -= dh
        d = dem[r]
        np.greater(tst, d, out=shadowed)
        out[r] = wt @ shadowed
        np.maximum(tst, d, out=prev)

    return out


def _march_rows_batch_lambert(
    dem: np.ndarray,
    normals: np.ndarray,
    dh_step: np.ndarray,
    p: np.ndarray,
    wt: np.ndarray,
    light_vectors: np.ndarray,
    *,
    diag_left: bool,
) -> np.ndarray:
    """March shadow rays for a batch of lights, weighting each lit cell by its clamped Lambert cosine.

    The shadow decisions are :func:`_march_rows_batch`'s, made the same way: a
    cell is lit by a light where the march's candidate does not exceed the DEM.
    Each lit cell then contributes ``wt * max(0, n . L)`` for that light.  Only
    the current row of state is kept per light, never a full raster.

    :param dem: Elevation grid, oriented so that light enters from the top
        edge.  Its dtype is the working precision.
    :param normals: Surface normals, shape ``(3, rows, cols)``, with cells
        oriented like *dem* and components in the map frame (x east, y north,
        z up).
    :param dh_step: Per-light height drop per row step, shape ``(L,)``.
    :param p: Per-light interpolation weight for the diagonal neighbour,
        shape ``(L,)``.
    :param wt: Per-light weight, shape ``(L,)``.
    :param light_vectors: Per-light unit vector toward the light, shape
        ``(L, 3)``, in the map frame.
    :param diag_left: If True the diagonal neighbour is to the left,
        otherwise to the right.
    :returns: Array of *dem*'s shape and dtype: at each cell, the sum over the
        lights that reach it of ``wt * max(0, n . L)``.
    """
    dem = np.ascontiguousarray(dem)
    dtype = dem.dtype
    nrows, ncols = dem.shape
    dh = dh_step.astype(dtype)[:, None]
    p = p.astype(dtype)[:, None]
    q = 1 - p
    wt = wt.astype(dtype)
    lv = light_vectors.astype(dtype)

    out = np.empty(dem.shape, dtype=dtype)
    # Shadow state exactly as in _march_rows_batch.
    prev = np.repeat(dem[:1], len(wt), axis=0)
    tst = np.empty_like(prev)
    tmp = np.empty_like(prev)
    lit = np.empty_like(prev)
    cosine = np.empty_like(prev)

    for r in range(nrows):
        prev_dem = dem[r - 1] if r else dem[0]
        # Same expression and operation order as _march_rows:
        # prev * (1 - p) + diag * p - dh_step
        np.multiply(prev, q, out=tst)
        if diag_left:
            np.multiply(prev[:, :-1], p, out=tmp[:, 1:])
            np.multiply(prev_dem[0], p, out=tmp[:, :1])
        else:
            np.multiply(prev[:, 1:], p, out=tmp[:, :-1])
            np.multiply(prev_dem[-1], p, out=tmp[:, -1:])
        tst += tmp
        tst -= dh
        d = dem[r]
        # Lit is the exact complement of _march_rows_batch's tst > d, as 1.0 / 0.0.
        np.less_equal(tst, d, out=lit)
        np.matmul(lv, normals[:, r, :], out=cosine)
        np.maximum(cosine, 0, out=cosine)
        cosine *= lit
        out[r] = wt @ cosine
        np.maximum(tst, d, out=prev)

    return out


def _march_rows_v2(dem: np.ndarray, dh_step: float, p: float, *, diag_left: bool) -> np.ndarray:
    """Optimised shadow ray march — reduced allocations, no boolean masking.

    Drop-in replacement for :func:`_march_rows` with the same signature
    and return semantics.  Differences:

    * Pre-computes 2-D views into the padded shadow array (no per-row slicing).
    * Uses ``np.maximum`` instead of boolean mask + fancy indexing.
    * Computes the result array in a single vectorised pass after the loop,
      which also fixes the off-by-one row bug in the original.
    """
    nrows, ncols = dem.shape
    shadow = np.pad(dem, 1, "edge")

    # 2-D views — row index *i* in these corresponds to shadow row *i*
    center = shadow[:, 1:-1]  # (nrows+2, ncols)
    diag = shadow[:, :-2] if diag_left else shadow[:, 2:]

    q = 1.0 - p  # complement weight
    tst = np.empty(ncols)
    tmp = np.empty(ncols)

    for row in range(1, nrows + 1):
        # tst = center[row-1]*q + diag[row-1]*p - dh_step  (all in-place)
        np.multiply(center[row - 1], q, out=tst)
        np.multiply(diag[row - 1], p, out=tmp)
        np.add(tst, tmp, out=tst)
        tst -= dh_step
        # Shadow surface can only stay or rise, never fall below the DEM
        np.maximum(center[row], tst, out=center[row])

    # Result: where shadow surface exceeds the original DEM, report depth
    return np.maximum(shadow[1:-1, 1:-1] - dem, 0.0)


def shadowline_v2(t: Terrain, az: float, el: float) -> np.ndarray:
    """Compute cast shadows via optimised ray marching.

    Drop-in replacement for :func:`shadowline`.  Uses :func:`_march_rows_v2`
    for reduced per-row overhead.

    Parameters
    ----------
    t : Terrain
        Terrain data structure.
    az : float
        Light azimuth (degrees, compass bearing).
    el : float
        Light elevation (degrees above horizon).

    Returns
    -------
    np.ndarray
        Array matching the DEM shape.  Zero where unshadowed; positive values
        give the height difference between the DEM and the shadow surface.
    """
    lv = utils.vector(az, el)
    delta_col = lv[0]
    delta_row = -lv[1]
    delta_ht = lv[2]

    if az <= 45.0 or az > 315.0:
        dh = abs(delta_ht / delta_row) * t.cellsize
        p = abs(delta_col / delta_row)
        return _march_rows_v2(t.dem, dh, p, diag_left=(delta_col <= 0))

    if 135 < az <= 225:
        dh = abs(delta_ht / delta_row) * t.cellsize
        p = abs(delta_col / delta_row)
        r = _march_rows_v2(np.flipud(t.dem), dh, p, diag_left=(delta_col <= 0))
        return np.flipud(r)

    if 225 < az <= 315:
        dh = abs(delta_ht / delta_col) * t.cellsize
        p = abs(delta_row / delta_col)
        r = _march_rows_v2(t.dem.T, dh, p, diag_left=(delta_row <= 0))
        return r.T

    if 45 < az <= 135:
        dh = abs(delta_ht / delta_col) * t.cellsize
        p = abs(delta_row / delta_col)
        r = _march_rows_v2(np.flipud(t.dem.T), dh, p, diag_left=(delta_row <= 0))
        return np.flipud(r).T

    return np.zeros(t.dem.shape)


def shadowline(t: Terrain, az: float, el: float) -> np.ndarray:
    """Compute cast shadows via ray marching.

    Parameters
    ----------
    t : Terrain
        Terrain data structure.
    az : float
        Light azimuth (degrees, compass bearing).
    el : float
        Light elevation (degrees above horizon).

    Returns
    -------
    np.ndarray
        Array matching the DEM shape.  Zero where unshadowed; positive values
        give the height difference between the DEM and the shadow surface.
    """
    lv = utils.vector(az, el)
    delta_col = lv[0]
    delta_row = -lv[1]
    delta_ht = lv[2]

    if az <= 45.0 or az > 315.0:
        # North: row-dominant, march top → bottom
        dh = abs(delta_ht / delta_row) * t.cellsize
        p = abs(delta_col / delta_row)
        return _march_rows(t.dem, dh, p, diag_left=(delta_col <= 0))

    if 135 < az <= 225:
        # South: row-dominant, march bottom → top  →  flipud to orient north
        dh = abs(delta_ht / delta_row) * t.cellsize
        p = abs(delta_col / delta_row)
        r = _march_rows(np.flipud(t.dem), dh, p, diag_left=(delta_col <= 0))
        return np.flipud(r)

    if 225 < az <= 315:
        # West: col-dominant, march left → right  →  transpose to orient north
        dh = abs(delta_ht / delta_col) * t.cellsize
        p = abs(delta_row / delta_col)
        r = _march_rows(t.dem.T, dh, p, diag_left=(delta_row <= 0))
        return r.T

    if 45 < az <= 135:
        # East: col-dominant, march right → left  →  transpose + flipud
        dh = abs(delta_ht / delta_col) * t.cellsize
        p = abs(delta_row / delta_col)
        r = _march_rows(np.flipud(t.dem.T), dh, p, diag_left=(delta_row <= 0))
        return np.flipud(r).T

    return np.zeros(t.dem.shape)
