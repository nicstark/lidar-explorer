#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Terrain data structure."""

import pathlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .operators.findiff import hessian as _default_hessian


@dataclass
class Terrain:
    """
    Simple data structure for grouping together terrain data and metadata.

    It is convenient to group the DEM raster/array itself with metadata that we'll need
    for some of the calculations -- notably the height and width of pixels.

    In addition, I wanted to make foundational operations on the DEM methods rather than
    stand-alone functions, in order to help with the logical bundling.  This let me
    use a strategy-like pattern for the gradient operator. The ``gradient`` method
    is initially set as the generic ``numpy.gradient``.  Other gradient operators in
    this library are intended to have the same calling signature, so can operate as
    drop-in replacements, merely by setting ``self.gfunc`` to one of those operators.

    """

    dem: np.ndarray
    dx: float
    dy: float
    gfunc: Callable[[np.ndarray, float, float], tuple[np.ndarray, np.ndarray]] = np.gradient
    hfunc: Callable[[np.ndarray, float, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = _default_hessian

    @classmethod
    def from_rasterio(cls, filename):
        """
        Read data via ``rasterio`` library.

        Read a given dataset using the open-source ``rasterio`` library.  ``rasterio`` is based on
        GDAL/OGR libraries, so any driver supported by that project will read via ``rasterio`` (and
        this method.)
        """
        import rasterio

        _sourcefile = pathlib.Path(filename)
        with rasterio.open(_sourcefile) as src:
            _dem_data = src.read(1)
            _dx = src.transform.a
            _dy = src.transform.e
        return cls(dem=_dem_data, dx=_dx, dy=_dy)

    @classmethod
    def from_arcpy(cls, filename):
        """
        Read data via ``arcpy`` module.

        ESRI's ``arcpy`` library is licensed, bundled with ArcGIS Pro (among other products). If you
        are writing tools or notebooks in the ArcGIS Pro environment, you might choose to use this
        class method to ingest the raster rather than the open-source ``rasterio`` method.
        """
        import arcpy

        _sourcefile = pathlib.Path(filename)
        _dem_data = arcpy.RastertoNumPyArray(_sourcefile)
        deminfo = arcpy.da.Describe(_sourcefile)
        _dx = abs(deminfo["meanCellWidth"])
        _dy = abs(deminfo["meanCellHeight"]) * -1.0
        return cls(dem=_dem_data, dx=_dx, dy=_dy)

    @property
    def cellsize(self) -> float:
        """
        Average pixel dimension.

        The cellsize property is the average of the pixel width and height.
        """
        return (abs(self.dx) + abs(self.dy)) / 2.0

    @property
    def isotropic(self) -> bool:
        """
        Is this DEM isotropic?

        That is, are the pixels square? The tools in the terrain toolbox work best when the
        pixels are square, or very near so. We do not **require** that the rasters be given
        in a projection which enforces this, but it makes things work better if it is true.
        This boolean property is an easy way to check if pixels are square-ish.
        """
        return bool(np.isclose(abs(self.dx), abs(self.dy), rtol=1e-3))

    @property
    def gradient(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(q, p)`` gradient using the configured ``gfunc``."""
        return self.gfunc(self.dem, self.dy, self.dx)

    @property
    def hessian(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(zxx, zyy, zxy)`` Hessian using the configured ``hfunc``."""
        return self.hfunc(self.dem, self.dy, self.dx)

    @property
    def snv(self) -> np.ndarray:
        """
        Surface Normal Vector

        Surface normal vectors arise directly from the gradients in x and y axial directions.
        The returned array is a rank-three array stacked in the 3rd axis in the order x, y, z.
        The x component, is then snv[:,:,0]
        """
        (q, p) = self.gradient
        mag = np.sqrt(p**2 + q**2 + 1.0)
        return np.stack([-p / mag, -q / mag, 1.0 / mag], 2)
