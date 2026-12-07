#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private implementation of plot_aspect_slope for trf.viz."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..curvature import aspect as compute_aspect
from ..terrain import Terrain
from ._bins import aspect_bins
from ._bins import slope_bins as slope_bins_fn
from ._helpers import _FLAT_THRESHOLD_DEFAULT, segmentation_bar, validate_terrain


def plot_aspect_slope(
    terrain: Terrain,
    *,
    mode: str = "heatmap",
    slope_bins: str = "linear",
    n_aspect_bins: int = 16,
    convention: str = "outward",
    flat_threshold: float = _FLAT_THRESHOLD_DEFAULT,
) -> go.Figure:
    """Plot joint aspect-slope distribution as a 2D polar histogram.

    Heatmap mode renders the joint distribution as a polar stack of
    ``go.Barpolar`` rings; each bin's colour encodes the **raw per-cell pixel
    count** in that aspect × slope cell — no perceptual transform is applied
    (ADR 002 Rules 1-2; the scale is a documented count per Rule 4). Per ADR 002
    §4 this polar ``go.Barpolar`` render is the documented exception to the
    ``go.Contour`` density idiom (Rule 3), so this function deliberately does not
    route through the shared ``_add_density_contour`` helper; cosmetics remain
    caller-side via ``fig.update_traces`` / ``fig.update_layout``.

    :param terrain: Terrain to visualise. Must have square pixels.
    :param mode: Display mode — ``'heatmap'`` (polar histogram, bins coloured by count)
        or ``'scatter'`` (one point per plottable pixel).
    :param slope_bins: Named slope binning scheme or array-like of bin edges
        in degrees. Passed to :func:`trf.viz._bins.slope_bins`.
    :param n_aspect_bins: Number of equal-width aspect bins spanning [0°, 360°).
    :param convention: Radial direction convention — ``'outward'`` (flat at centre,
        steep at perimeter) or ``'inward'`` (steep at centre, flat at perimeter).
    :param flat_threshold: Slope magnitude below which pixels are excluded (gradient
        units). Default ``tan(1°)``.
    :returns: Plotly figure with a polar panel and segmentation bar.
    :raises ValueError: If terrain pixels are not square, ``mode`` is unrecognised,
        or ``convention`` is unrecognised.
    """
    validate_terrain(terrain)

    if mode not in {"heatmap", "scatter"}:
        raise ValueError(f"Unrecognised mode {mode!r}. Valid values: 'heatmap', 'scatter'.")

    if convention not in {"outward", "inward"}:
        raise ValueError(f"Unrecognised convention {convention!r}. Valid values: 'outward', 'inward'.")

    nodata_mask = np.isnan(terrain.dem)
    n_nodata = int(nodata_mask.sum())

    fill_val = float(np.nanmedian(terrain.dem)) if not nodata_mask.all() else 0.0
    dem_filled = terrain.dem.copy()
    dem_filled[nodata_mask] = fill_val

    q_arr, p_arr = terrain.gfunc(dem_filled, terrain.dy, terrain.dx)

    slope_grad = np.sqrt(p_arr**2 + q_arr**2)
    slope_deg = np.degrees(np.arctan(slope_grad))

    plottable_mask = ~nodata_mask & (slope_grad >= flat_threshold)
    flat_mask = ~nodata_mask & ~plottable_mask
    n_flat = int(flat_mask.sum())
    n_plottable = terrain.dem.size - n_nodata - n_flat

    aspect_rad = compute_aspect((q_arr, p_arr))
    aspect_deg = np.degrees(aspect_rad) % 360

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[95, 5],
        specs=[[{"type": "polar"}], [{"type": "xy"}]],
    )

    if mode == "scatter":
        r_vals = slope_deg[plottable_mask]
        radial_max = 90.0
        fig.add_trace(
            go.Scatterpolar(
                theta=aspect_deg[plottable_mask],
                r=r_vals,
                mode="markers",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    else:
        slope_bin_edges = slope_bins_fn(slope_bins)
        aspect_bin_edges = aspect_bins(n_aspect_bins)
        counts, _, _ = np.histogram2d(
            slope_deg[plottable_mask],
            aspect_deg[plottable_mask],
            bins=[slope_bin_edges, aspect_bin_edges],
        )
        n_slope_bins = len(slope_bin_edges) - 1
        aspect_centers = (aspect_bin_edges[:-1] + aspect_bin_edges[1:]) / 2.0
        bin_width = 360.0 / n_aspect_bins
        radial_max = float(slope_bin_edges[-1])

        # ADR 002 §4 exception: the density is rendered as polar go.Barpolar rings
        # (not go.Contour via _add_density_contour); each ring's marker.color carries
        # the raw per-cell pixel count.
        for i in range(n_slope_bins):
            ring_width = float(slope_bin_edges[i + 1] - slope_bin_edges[i])
            fig.add_trace(
                go.Barpolar(
                    theta=aspect_centers,
                    width=bin_width,
                    r=[ring_width] * n_aspect_bins,
                    base=slope_bin_edges[i],
                    marker=dict(color=counts[i, :].tolist()),
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    radial_range = [radial_max, 0] if convention == "inward" else [0, radial_max]
    fig.update_layout(
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90),
            radialaxis=dict(range=radial_range, tickvals=[0, 30, 60, 90]),
        ),
        barmode="stack",
        legend=dict(orientation="h", yanchor="top", y=-0.05),
    )

    bar_fig = segmentation_bar(n_nodata, n_flat, n_plottable)
    for trace in bar_fig.data:
        fig.add_trace(trace, row=2, col=1)

    return fig
