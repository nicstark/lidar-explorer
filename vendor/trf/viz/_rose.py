#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private implementation of plot_rose for trf.viz."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..curvature import aspect as compute_aspect
from ..terrain import Terrain
from ._bins import aspect_bins
from ._helpers import _FLAT_THRESHOLD_DEFAULT, segmentation_bar, validate_terrain


def plot_rose(
    terrain: Terrain,
    *,
    n_aspect_bins: int = 16,
    flat_threshold: float = _FLAT_THRESHOLD_DEFAULT,
    uniform_circle: bool = True,
) -> go.Figure:
    """Plot aspect distribution as an equal-area wedge rose diagram.

    :param terrain: Terrain to visualise. Must have square pixels.
    :param n_aspect_bins: Number of equal-width aspect bins spanning [0°, 360°).
    :param flat_threshold: Slope magnitude below which pixels are excluded
        (gradient units). Same convention as :func:`classify_pixels`.
    :param uniform_circle: If True, overlay a dashed circle at radius
        √(1/n_aspect_bins) marking the expected uniform-distribution radius.
    :returns: Plotly figure with equal-area rose panel and segmentation bar.
    :raises ValueError: If terrain pixels are not square.
    """
    validate_terrain(terrain)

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

    # Compute aspect via the project's established function (constraint A-6).
    # Returns (-π, π] radians; NaN for flat cells.
    aspect_rad = compute_aspect((q_arr, p_arr))
    # Convert to degrees [0°, 360°) and filter to plottable pixels.
    # np.histogram silently excludes NaN values.
    aspect_deg = (np.degrees(aspect_rad) % 360)[plottable_mask]

    bin_edges = aspect_bins(n_aspect_bins)
    counts, _ = np.histogram(aspect_deg, bins=bin_edges)

    n_pixels = n_plottable
    radii = np.sqrt(counts / n_pixels) if n_pixels > 0 else np.zeros(n_aspect_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_width = 360.0 / n_aspect_bins

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[95, 5],
        specs=[[{"type": "polar"}], [{"type": "xy"}]],
    )

    fig.add_trace(
        go.Barpolar(r=radii, theta=bin_centers, width=bin_width, showlegend=False),
        row=1,
        col=1,
    )

    if uniform_circle:
        r_ref = np.sqrt(1.0 / n_aspect_bins)
        theta_circle = np.linspace(0.0, 360.0, 361)
        fig.add_trace(
            go.Scatterpolar(
                r=np.full(361, r_ref),
                theta=theta_circle,
                mode="lines",
                showlegend=False,
                line=dict(dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        polar=dict(angularaxis=dict(direction="clockwise", rotation=90)),
        barmode="stack",
        legend=dict(orientation="h", yanchor="top", y=-0.05),
    )

    bar_fig = segmentation_bar(n_nodata, n_flat, n_plottable)
    for trace in bar_fig.data:
        fig.add_trace(trace, row=2, col=1)

    return fig
