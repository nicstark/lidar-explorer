#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private implementation of plot_stereonet for trf.viz."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..terrain import Terrain
from ._helpers import (
    _FLAT_THRESHOLD_DEFAULT,
    PixelCounts,
    _add_density_contour,
    segmentation_bar,
    validate_terrain,
)

_VALID_MODES = {"scatter", "density"}

# Node-grid resolution for the density contour (internal default; not a public
# parameter — the disk extent is fixed at radius sqrt(2)). See spec A-3.
_DENSITY_GRID_N = 100

# Stereonet projections and their primitive-circle radius. "schmidt" is the
# Lambert azimuthal equal-area net (default); "wulff" is the stereographic
# equal-angle net. See docs/specs/viz-stereonet-wulff-projection.md.
_PRIMITIVE_RADIUS: dict[str, float] = {"schmidt": math.sqrt(2.0), "wulff": 1.0}
_VALID_PROJECTIONS = frozenset(_PRIMITIVE_RADIUS)


def _project_to_disk(normals: np.ndarray, projection: str) -> tuple[np.ndarray, np.ndarray]:
    """Project upper-hemisphere unit normals onto the stereonet disk.

    The single source of the stereonet projection formulas, shared by the pole
    positioning here and reusable by other stereonet overlays. Both projections are
    well-defined for the whole upper hemisphere (``nz > 0`` ⇒ ``1 + nz ≥ 1``).

    :param normals: ``(N, 3)`` array of upward unit normals ``(nx, ny, nz)``.
    :param projection: ``"schmidt"`` (Lambert equal-area, primitive radius √2) or
        ``"wulff"`` (stereographic equal-angle, primitive radius 1).
    :returns: ``(x, y)`` projected disk coordinates, each shape ``(N,)``.
    :raises ValueError: If *projection* is not a recognised projection.
    """
    if projection not in _VALID_PROJECTIONS:
        raise ValueError(f"Unknown projection {projection!r}. Valid projections: {sorted(_VALID_PROJECTIONS)}.")
    nx = normals[:, 0]
    ny = normals[:, 1]
    nz = normals[:, 2]
    if projection == "wulff":
        scale = 1.0 / (1.0 + nz)
    else:
        scale = np.sqrt(2.0 / (1.0 + nz))
    return scale * nx, scale * ny


def _projected_poles(
    terrain: Terrain, flat_threshold: float, projection: str = "schmidt"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, PixelCounts]:
    """Compute surface-normal poles for plottable pixels and their disk projection.

    :param terrain: Terrain to process.
    :param flat_threshold: Slope magnitude below which pixels are excluded.
    :param projection: Stereonet projection for the disk coordinates (``"schmidt"``
        equal-area, default, or ``"wulff"`` equal-angle). The poles themselves are
        projection-independent.
    :returns: ``(x_proj, y_proj, poles, counts)`` — the projected disk coordinates,
        the ``(N, 3)`` array of upward unit normals ``(nx, ny, nz)`` for plottable
        pixels, and the nodata/flat/plottable :class:`PixelCounts`.
    """
    nodata_mask = np.isnan(terrain.dem)
    n_nodata = int(nodata_mask.sum())

    fill_val = float(np.nanmedian(terrain.dem)) if not nodata_mask.all() else 0.0
    dem_filled = terrain.dem.copy()
    dem_filled[nodata_mask] = fill_val

    q_arr, p_arr = terrain.gfunc(dem_filled, terrain.dy, terrain.dx)

    slope = np.sqrt(p_arr**2 + q_arr**2)
    plottable_mask = ~nodata_mask & (slope >= flat_threshold)
    flat_mask = ~nodata_mask & ~plottable_mask
    n_flat = int(flat_mask.sum())
    n_plottable = int(plottable_mask.sum())

    p_plot = p_arr[plottable_mask]
    q_plot = q_arr[plottable_mask]

    norm = np.sqrt(p_plot**2 + q_plot**2 + 1.0)
    nx = -p_plot / norm
    ny = -q_plot / norm
    nz = 1.0 / norm

    poles = np.stack([nx, ny, nz], axis=1)
    x_proj, y_proj = _project_to_disk(poles, projection)

    counts = PixelCounts(n_nodata=n_nodata, n_flat=n_flat, n_plottable=n_plottable)
    return x_proj, y_proj, poles, counts


def _kamb_density_field(
    poles: np.ndarray,
    *,
    sigma: float = 3.0,
    smoothed: bool = False,
    grid_n: int = _DENSITY_GRID_N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kamb spherical orientation-density field over the Schmidt disk.

    For each node direction the poles within a fixed-solid-angle cone are counted
    by **axial** counting (``|node·pole| >= cos θ_c`` — a pole and its antipode
    both count), so counting cones near the primitive are not truncated against
    the empty lower hemisphere; the count is reported in standard deviations above
    the uniform-distribution expectation. The cone half-angle follows Kamb's
    criterion (expected uniform count ``E = sigma²``, constant across the disk
    under axial counting). The field is returned over rectangular projected disk
    coordinates with cells outside the primitive (radius ``sqrt(2)``) masked as
    ``NaN``, ready for :func:`go.Contour`.

    :param poles: ``(N, 3)`` array of unit upward surface normals.
    :param sigma: Kamb counting-cone expectation scale; ``E = sigma²`` expected
        poles per cone under uniformity. Larger widens the cone and smooths.
    :param smoothed: If ``True``, use Vollmer's exponential distance weighting
        instead of the hard counting cone (standardised under the axial-uniform
        approximation ``|dot| ~ Uniform[0, 1]``).
    :param grid_n: Node-grid resolution per axis.
    :returns: ``(z, x_centers, y_centers)`` — the σ field and its grid centres.
    """
    s2 = math.sqrt(2.0)
    centers = np.linspace(-s2, s2, grid_n)
    xx, yy = np.meshgrid(centers, centers)
    r2 = xx**2 + yy**2
    inside = r2 <= 2.0

    z = np.full((grid_n, grid_n), np.nan, dtype=np.float64)
    n = int(poles.shape[0])
    if n == 0:
        return z, centers, centers

    # Inverse Schmidt projection: node directions for in-disk cells.
    nz_node = 1.0 - r2[inside] / 2.0
    node_scale = np.sqrt((1.0 + nz_node) / 2.0)
    nodes = np.stack([xx[inside] * node_scale, yy[inside] * node_scale, nz_node], axis=1)

    # Kamb cone: expected uniform count E = sigma², per-pole capture probability g.
    cos_theta_c = float(np.clip(1.0 - sigma**2 / n, 0.0, 1.0))
    g = 1.0 - cos_theta_c
    expected = n * g
    variance = n * g * (1.0 - g)
    b = g if g > 0.0 else 1.0 / n
    mu1 = b * (1.0 - math.exp(-1.0 / b))
    mu2 = (b / 2.0) * (1.0 - math.exp(-2.0 / b))
    e_w = n * mu1
    var_w = n * (mu2 - mu1**2)

    poles_t = poles.T
    sigma_vals = np.empty(nodes.shape[0], dtype=np.float64)

    # Chunk over nodes to bound the (nodes × poles) dot-product memory.
    chunk = max(1, 4_000_000 // n)
    for start in range(0, nodes.shape[0], chunk):
        block = nodes[start : start + chunk]
        dots = np.abs(block @ poles_t)
        if smoothed:
            signal = np.exp(-(1.0 - dots) / b).sum(axis=1)
            block_z = (signal - e_w) / math.sqrt(var_w) if var_w > 0.0 else np.zeros(block.shape[0])
        else:
            counts = (dots >= cos_theta_c).sum(axis=1).astype(np.float64)
            block_z = (counts - expected) / math.sqrt(variance) if variance > 0.0 else np.zeros(block.shape[0])
        sigma_vals[start : start + block.shape[0]] = block_z

    z[inside] = sigma_vals
    return z, centers, centers


def plot_stereonet(
    terrain: Terrain,
    *,
    mode: str = "scatter",
    projection: str = "schmidt",
    sigma: float = 3.0,
    smoothed: bool = False,
    overlay: bool = False,
    flat_threshold: float = _FLAT_THRESHOLD_DEFAULT,
) -> go.Figure:
    """Plot terrain surface normals on a stereonet (Schmidt equal-area by default).

    :param terrain: Terrain to visualise. Must have square pixels.
    :param mode: ``"scatter"`` (one marker per plottable pixel) or ``"density"``
        (Kamb spherical orientation density as filled contours with the poles
        overlaid).
    :param projection: ``"schmidt"`` (Lambert azimuthal equal-area, primitive radius
        √2, default) or ``"wulff"`` (stereographic equal-angle, primitive radius 1).
        Density mode requires the equal-area net, so ``"wulff"`` with
        ``mode="density"`` is rejected (an equal-angle net distorts area and would
        render a dishonest density).
    :param sigma: Kamb counting-cone expectation scale (density mode). Default ``3.0``.
    :param smoothed: Use Vollmer's distance-weighted kernel instead of the hard
        counting cone (density mode). Default ``False``.
    :param overlay: Overlay the individual pole scatter on top of the density
        contours (density mode). Default ``False`` (contours only).
    :param flat_threshold: Slope magnitude below which pixels are excluded (gradient
        units). Default ``tan(1°)``.
    :returns: Plotly figure with a stereonet panel and segmentation bar.
    :raises ValueError: If terrain pixels are not square, or *mode* or *projection*
        is unrecognised, or *projection* is ``"wulff"`` in density mode.
    """
    validate_terrain(terrain)
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid modes: {sorted(_VALID_MODES)}.")
    if projection not in _VALID_PROJECTIONS:
        raise ValueError(f"Unknown projection {projection!r}. Valid projections: {sorted(_VALID_PROJECTIONS)}.")
    if mode == "density" and projection == "wulff":
        raise ValueError(
            "Density mode requires the equal-area Schmidt net; projection='wulff' "
            "(equal-angle) would render a distorted, dishonest density. Use projection='schmidt'."
        )

    x_proj, y_proj, poles, counts = _projected_poles(terrain, flat_threshold, projection)

    fig = make_subplots(rows=2, cols=1, row_heights=[95, 5])

    if mode == "density":
        z, x_centers, y_centers = _kamb_density_field(poles, sigma=sigma, smoothed=smoothed)
        overlay_pts = (x_proj, y_proj) if overlay else None
        _add_density_contour(fig, z, x_centers, y_centers, scatter_overlay=overlay_pts)
    else:
        fig.add_trace(
            go.Scattergl(x=x_proj, y=y_proj, mode="markers", showlegend=False),
            row=1,
            col=1,
        )

    radius = _PRIMITIVE_RADIUS[projection]
    fig.update_layout(
        xaxis=dict(range=[-radius, radius]),
        yaxis=dict(range=[-radius, radius], scaleanchor="x", scaleratio=1),
        shapes=[
            go.layout.Shape(
                type="circle",
                xref="x",
                yref="y",
                x0=-radius,
                y0=-radius,
                x1=radius,
                y1=radius,
            )
        ],
        barmode="stack",
        legend=dict(orientation="h", yanchor="top", y=-0.05),
    )

    bar_fig = segmentation_bar(counts.n_nodata, counts.n_flat, counts.n_plottable)
    for trace in bar_fig.data:
        fig.add_trace(trace, row=2, col=1)

    return fig
