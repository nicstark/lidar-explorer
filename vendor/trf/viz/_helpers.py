#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Private shared helpers for trf.viz plot functions."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go

from ..terrain import Terrain

_FLAT_THRESHOLD_DEFAULT: float = math.tan(math.radians(1.0))


class PixelCounts(NamedTuple):
    """Nodata / flat / plottable pixel counts for a Terrain."""

    n_nodata: int
    n_flat: int
    n_plottable: int


def validate_terrain(terrain: Terrain) -> None:
    """Raise ValueError if terrain pixels are not approximately square.

    :param terrain: Terrain to validate.
    :raises ValueError: If abs(dx) and abs(dy) differ beyond relative tolerance.
    """
    if not np.isclose(abs(terrain.dx), abs(terrain.dy), rtol=1e-3):
        raise ValueError(
            f"trf.viz requires square pixels; got dx={terrain.dx}, dy={terrain.dy}. "
            "Reproject to an equal-area or projected CRS with square pixels."
        )


def classify_pixels(terrain: Terrain, flat_threshold: float = _FLAT_THRESHOLD_DEFAULT) -> PixelCounts:
    """Classify DEM pixels into nodata, flat, and plottable categories.

    Classification order: nodata first (NaN in terrain.dem), then flat
    (slope < flat_threshold among non-nodata pixels), then plottable.

    :param terrain: Terrain to classify.
    :param flat_threshold: Slope magnitude below which pixels are flat (gradient units).
    :returns: PixelCounts namedtuple with n_nodata, n_flat, n_plottable.
    """
    dem = terrain.dem
    nodata_mask = np.isnan(dem)
    n_nodata = int(nodata_mask.sum())

    q, p = terrain.gradient
    slope = np.sqrt(p**2 + q**2)

    valid_mask = ~nodata_mask
    flat_mask = valid_mask & (slope < flat_threshold)
    n_flat = int(flat_mask.sum())
    n_plottable = dem.size - n_nodata - n_flat

    return PixelCounts(n_nodata=n_nodata, n_flat=n_flat, n_plottable=n_plottable)


def segmentation_bar(n_nodata: int, n_flat: int, n_plottable: int) -> go.Figure:
    """Return a stacked horizontal bar figure showing the pixel population breakdown.

    Three segments — nodata (red), flat (yellow), plottable (green) — are
    proportional to their counts and suitable for injection as a panel within
    each primary plot figure.

    :param n_nodata: Number of nodata (NaN) pixels.
    :param n_flat: Number of flat pixels (slope below threshold).
    :param n_plottable: Number of plottable pixels.
    :returns: go.Figure with three stacked go.Bar traces.
    """
    tot = n_nodata + n_flat + n_plottable
    fig = go.Figure(
        data=[
            go.Bar(y=["pixels"], x=[n_nodata / tot], orientation="h", marker_color="red", name="nodata"),
            go.Bar(y=["pixels"], x=[n_flat / tot], orientation="h", marker_color="yellow", name="flat"),
            go.Bar(y=["pixels"], x=[n_plottable / tot], orientation="h", marker_color="green", name="plottable"),
        ]
    )
    fig.update_layout(barmode="stack")
    return fig


def _add_density_contour(
    fig: go.Figure,
    z: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    *,
    row: int = 1,
    col: int = 1,
    scatter_overlay: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Inject a filled density contour (and optional point overlay) into a subplot.

    The shared density-rendering enforcement point for ``trf.viz`` (ADR 002 §3).
    The function owns only the trace *type* and the *z* data; all contour
    cosmetics (colorscale, levels, coloring, colorbar, line smoothing) are left
    at publication-quality defaults and are the caller's to restyle post-hoc via
    ``fig.update_traces(..., selector=dict(type="contour"))`` (ADR 002 Rule 1).

    :param fig: Figure (with subplots) to inject traces into.
    :param z: 2-D density field; cells outside the valid region may be ``NaN``.
    :param x_centers: 1-D grid-cell centres for the columns of *z*.
    :param y_centers: 1-D grid-cell centres for the rows of *z*.
    :param row: Subplot row to add the traces to.
    :param col: Subplot column to add the traces to.
    :param scatter_overlay: Optional ``(x, y)`` point coordinates drawn on top of
        the contour as a separate scatter trace.
    """
    # Outlier-robust default colour range: saturate at a high percentile so a few
    # dominant cells don't wash out the field. z stays the honest values (ADR 002
    # Rule 2 — colour saturation, not a transform); the caller can override zmax.
    finite = z[np.isfinite(z)]
    zmax = float(np.percentile(finite, 99)) if finite.size else None
    fig.add_trace(
        go.Contour(
            z=z,
            x=x_centers,
            y=y_centers,
            contours_coloring="fill",
            colorscale="Viridis",
            connectgaps=False,
            zmax=zmax,
            zmin=float(np.nanmin(finite)) if finite.size else None,
        ),
        row=row,
        col=col,
    )
    if scatter_overlay is not None:
        x_ov, y_ov = scatter_overlay
        fig.add_trace(
            go.Scatter(x=x_ov, y=y_ov, mode="markers", showlegend=False),
            row=row,
            col=col,
        )
