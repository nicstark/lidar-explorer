#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Visualization subpackage for trf. Requires the ``trf[viz]`` optional extras."""

try:
    import plotly  # noqa: F401
except ImportError as exc:
    raise ImportError("trf.viz requires plotly. Install it with: trf[viz]") from exc

from ._aspect_slope import plot_aspect_slope
from ._gradient_space import plot_gradient_space
from ._rose import plot_rose
from ._stereonet import plot_stereonet

__all__: list[str] = ["plot_aspect_slope", "plot_gradient_space", "plot_rose", "plot_stereonet"]
