#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Terrain Raster Functions (TRF) module."""

from importlib.metadata import PackageNotFoundError, version

from .terrain import Terrain

try:
    __version__ = version("trf")
except PackageNotFoundError:
    # A vendored copy is not pip-installed, so there is no dist-info for
    # importlib.metadata to find. The vendor build writes _version.py; see
    # docs/roadmap-qgis-plugin.md (Vendoring).
    try:
        from ._version import __version__ as _vendored_version

        __version__ = _vendored_version
    except ImportError:
        __version__ = "0.0.0+unknown"


__all__ = [
    "Terrain",
]
