#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private implementation of plot_gradient_space for trf.viz."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..terrain import Terrain
from ._helpers import _FLAT_THRESHOLD_DEFAULT, _add_density_contour, segmentation_bar, validate_terrain

_VALID_MODES = {"scatter", "density"}


def plot_gradient_space(
    terrain: Terrain,
    *,
    mode: str = "scatter",
    overlay: bool = False,
    bin_size: float = 0.05,
    unit_circle: bool = True,
    flat_threshold: float = _FLAT_THRESHOLD_DEFAULT,
) -> go.Figure:
    """Plot (p, q) gradient components in Cartesian gradient space.

    :param terrain: Terrain to visualise. Must have square pixels.
    :param mode: Display mode — ``"scatter"`` (one point per plottable pixel)
        or ``"density"`` (linear density per unit area as filled contours).
    :param overlay: In density mode, overlay the individual ``(p, q)`` points on
        top of the contour. Default ``False`` (contours only). Contour cosmetics
        are caller-side: restyle after return via
        ``fig.update_traces(..., selector=dict(type="contour"))``.
    :param bin_size: Histogram bin width in gradient units (density mode only).
    :param unit_circle: If True, overlay a unit circle marking slope = 1 (45°).
    :param flat_threshold: Slope magnitude below which pixels are excluded
        (gradient units). Same convention as :func:`classify_pixels`.
    :returns: Plotly figure with gradient-space panel and segmentation bar.
    :raises ValueError: If terrain pixels are not square, or mode is unrecognised.
    """
    validate_terrain(terrain)
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid modes: {sorted(_VALID_MODES)}.")

    nodata_mask = np.isnan(terrain.dem)
    n_nodata = int(nodata_mask.sum())

    # Fill NaN with nanmedian before gradient computation to prevent np.gradient
    # from propagating NaN to neighbours of nodata cells.
    fill_val = float(np.nanmedian(terrain.dem)) if not nodata_mask.all() else 0.0
    dem_filled = terrain.dem.copy()
    dem_filled[nodata_mask] = fill_val
    q_arr, p_arr = terrain.gfunc(dem_filled, terrain.dy, terrain.dx)

    slope = np.sqrt(p_arr**2 + q_arr**2)
    plottable_mask = ~nodata_mask & (slope >= flat_threshold)
    flat_mask = ~nodata_mask & ~plottable_mask
    n_flat = int(flat_mask.sum())
    n_plottable = int(plottable_mask.sum())

    p_vals = p_arr[plottable_mask]
    q_vals = q_arr[plottable_mask]

    fig = make_subplots(rows=2, cols=1, row_heights=[95, 5])

    if mode == "scatter":
        fig.add_trace(
            go.Scattergl(x=p_vals, y=q_vals, mode="markers", marker=dict(size=0.5), showlegend=False),
            row=1,
            col=1,
        )
    else:
        if p_vals.size == 0:
            extent = (0.0, 0.0, 0.0, 0.0)
        else:
            extent = (float(p_vals.min()), float(p_vals.max()), float(q_vals.min()), float(q_vals.max()))
        z, x_centers, y_centers = _histogram_density_field(p_vals, q_vals, extent=extent, bin_size=bin_size)
        _add_density_contour(
            fig,
            z,
            x_centers,
            y_centers,
            scatter_overlay=(p_vals, q_vals) if overlay else None,
        )

    _apply_layout(fig, p_vals, q_vals, unit_circle)
    _add_segmentation_bar(fig, n_nodata, n_flat, n_plottable)

    return fig


def _add_segmentation_bar(
    fig: go.Figure,
    n_nodata: int,
    n_flat: int,
    n_plottable: int,
) -> None:
    """Inject the three segmentation bar traces into subplot row 2."""
    bar_fig = segmentation_bar(n_nodata, n_flat, n_plottable)
    for trace in bar_fig.data:
        fig.add_trace(trace, row=2, col=1)


def _apply_layout(
    fig: go.Figure,
    p_vals: np.ndarray,
    q_vals: np.ndarray,
    unit_circle: bool,
) -> None:
    """Apply equal-aspect axes, origin-including range, and optional unit circle."""
    if p_vals.size > 0:
        pmax = max(4 * float(np.std(p_vals)), abs(float(np.mean(p_vals))) + 0.5)
    else:
        pmax = 1.0
    if q_vals.size > 0:
        qmax = max(4 * float(np.std(q_vals)), abs(float(np.mean(q_vals))) + 0.5)
    else:
        qmax = 1.0
    fig.update_layout(
        xaxis=dict(range=[-pmax, pmax]),
        yaxis=dict(range=[-qmax, qmax], scaleanchor="x", scaleratio=1),
        barmode="stack",
        legend=dict(orientation="h", yanchor="top", y=-0.05),
    )

    if unit_circle:
        fig.update_layout(
            shapes=[
                go.layout.Shape(
                    type="circle",
                    xref="x",
                    yref="y",
                    x0=-1,
                    y0=-1,
                    x1=1,
                    y1=1,
                )
            ]
        )


def _bin_edges(lo: float, hi: float, bin_size: float) -> np.ndarray:
    """Return bin edges of width ``bin_size`` spanning ``[lo, hi]``.

    The upper edge always exceeds ``hi`` so a point exactly at ``hi`` is counted.
    A degenerate span (``lo == hi``, e.g. all points identical) yields a single
    bin centred on the value, so the grid never has fewer than one cell.

    :param lo: Lower bound of the span.
    :param hi: Upper bound of the span.
    :param bin_size: Bin width.
    :returns: 1-D array of monotonically increasing bin edges (length >= 2).
    """
    edges = np.arange(lo, hi + bin_size, bin_size)
    if edges.size < 2:
        return np.array([lo - bin_size / 2.0, lo + bin_size / 2.0])
    return edges


def _histogram_density_field(
    p: np.ndarray,
    q: np.ndarray,
    *,
    extent: tuple[float, float, float, float],
    bin_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Planar gradient-space density field as linear density per unit area.

    Bins the ``(p, q)`` points over the caller-supplied ``extent`` and divides
    each cell count by the cell area, so the field is in density-per-unit-area
    units (ADR 002 Rule 4) rather than raw counts. The grid extent is an input —
    not derived from the points — so a fixed shared grid is possible (ADR 002
    Rule 5). Empty cells read ``0.0`` (a planar grid has no inapplicable cells).

    :param p: 1-D array of ``∂z/∂x`` gradient components.
    :param q: 1-D array of ``∂z/∂y`` gradient components.
    :param extent: ``(p_min, p_max, q_min, q_max)`` grid bounds in gradient units.
    :param bin_size: Square bin width in gradient units.
    :returns: ``(z, x_centers, y_centers)`` — the 2-D density field
        ``z[row=q, col=p]`` and the grid-cell centres.
    """
    p_min, p_max, q_min, q_max = extent
    p_edges = _bin_edges(p_min, p_max, bin_size)
    q_edges = _bin_edges(q_min, q_max, bin_size)

    counts, q_edges_out, p_edges_out = np.histogram2d(q, p, bins=[q_edges, p_edges])

    cell_area = (p_edges_out[1] - p_edges_out[0]) * (q_edges_out[1] - q_edges_out[0])
    z = counts / cell_area

    x_centers = (p_edges_out[:-1] + p_edges_out[1:]) / 2.0
    y_centers = (q_edges_out[:-1] + q_edges_out[1:]) / 2.0
    return z, x_centers, y_centers
