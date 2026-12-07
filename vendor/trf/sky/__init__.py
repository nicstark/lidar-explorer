#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Sky-dome lighting models for terrain shading.

Provides icosphere mesh generation, CIE standard sky luminance models,
and functions to generate weighted point-light arrays and composite
sky-shade maps.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING

import numpy as np

from .. import shader, utils
from .luminance import CIE_TYPES, SkyLuminanceModel, SkyLuminanceRegistry
from .mesh import (
    Face,
    IcoSphere,
    PointLight,
    SkyDensity,
    Vertex,
    build_mesh,
    subdivide,
)

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from ..terrain import Terrain

__all__ = [
    "CIE_TYPES",
    "CIEregistry",
    "Face",
    "IcoSphere",
    "PointLight",
    "SkyDensity",
    "SkyLuminanceModel",
    "SkyLuminanceRegistry",
    "Vertex",
    "build_mesh",
    "illuminate",
    "lights",
    "shade",
    "shade_v2",
    "shade_v3",
    "subdivide",
]

# ---------------------------------------------------------------------------
# CIE registry singleton
# ---------------------------------------------------------------------------

CIEregistry = SkyLuminanceRegistry()

for _m in CIE_TYPES:
    CIEregistry.register(SkyLuminanceModel(**_m))

CIEregistry.add_alias("OVERCAST", "I.1")
CIEregistry.add_alias("UNIFORM", "III.1")
CIEregistry.add_alias("CLEAR", "V.4")
CIEregistry.add_alias("TURBID", "VI.5")


# ---------------------------------------------------------------------------
# Public API — separate steps
# ---------------------------------------------------------------------------


def lights(
    mesh: IcoSphere,
    model: SkyLuminanceModel,
    sun_az: float,
    sun_el: float,
    *,
    min_elevation: float = 10.0,
) -> list[PointLight]:
    """Generate weighted point lights from a sky mesh and luminance model.

    Each centroid of the icosphere mesh above *min_elevation* degrees
    becomes a :class:`PointLight` whose weight is the CIE relative
    luminance at that sky position.

    :param mesh: Icosphere mesh (from :func:`build_mesh`).
    :param model: CIE sky luminance model.
    :param sun_az: Sun azimuth in degrees (compass bearing).
    :param sun_el: Sun elevation in degrees above the horizon.
    :param min_elevation: Minimum elevation angle (degrees) for a light
        to be included.  Defaults to 10.
    :returns: List of weighted point lights.
    """
    sun_vector = utils.vector(sun_az, sun_el)
    result: list[PointLight] = []

    for centroid in mesh.centroids():
        v = centroid.normalize()
        el = np.degrees(np.arctan2(v.z, np.sqrt(v.x**2 + v.y**2)))
        if el < min_elevation:
            continue
        poi = np.array([v.x, v.y, v.z])
        wt = model.luminance(sun_vector, poi)
        result.append(PointLight(v.x, v.y, v.z, wt))

    return result


def shade(
    terrain: Terrain,
    point_lights: list[PointLight],
    *,
    dtype: DTypeLike = np.float64,
    progress: Callable[[float], object] | None = None,
) -> np.ndarray | None:
    """Compute a composite sky-shade map from weighted shadow casts.

    For each light source, a binary shadow mask is cast by ray marching
    (Ware, 1989; the method of :func:`~trf.shader.shadowline`) and weighted
    by the light's normalized luminance.  The result is a sky-view-like
    array where 1.0 = fully illuminated and lower values indicate shadow.

    Reference: Ware, C. (1989). Fast Hill Shading with Cast Shadows.
    Computers & Geosciences 15(8), 1327–1334.  Bib key: ``Ware1989``.

    :param terrain: Terrain object with DEM data.
    :param point_lights: List of weighted point lights (from :func:`lights`).
    :param dtype: Working precision of the shadow march, ``float64`` (the
        default) or ``float32``; any value :func:`numpy.dtype` resolves to one
        of those is accepted.  The DEM is converted to this precision whatever
        its own dtype, and the result has this dtype.  ``float32`` is faster
        and differs from ``float64`` where one light's shadow edge flips.
    :param progress: Optional callable, called repeatedly with the fraction of
        lights processed so far (a float in [0, 1]); the last call passes
        exactly 1.0.  If it returns a truthy value, the computation stops and
        ``None`` is returned, even when that happens on the final call.
    :returns: Array matching the DEM shape with values in roughly [0, 1], or
        ``None`` if *progress* requested cancellation.
    :raises ValueError: If *dtype* is not float64 or float32.
    """
    try:
        work_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"dtype must be float64 or float32, got {dtype!r}") from exc
    if work_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"dtype must be float64 or float32, got {dtype!r}")

    dem = terrain.dem.astype(work_dtype)
    wt_total = sum(pl.wt for pl in point_lights)
    result = np.ones(dem.shape, dtype=work_dtype)

    # Each group shares one oriented DEM and is marched in chunks of _CHUNK lights.
    groups, unshadowed = _group_lights(point_lights, terrain.cellsize)

    n = len(point_lights)
    done = len(unshadowed)  # lights that cast no shadow
    reported = None
    for (orientation, diag_left), entries in groups.items():
        oriented = np.ascontiguousarray(_ORIENT[orientation](dem))
        params_arr = np.array([(dh, p, point_lights[i].wt / wt_total) for dh, p, i in entries])
        for start in range(0, len(entries), _CHUNK):
            chunk = params_arr[start : start + _CHUNK]
            shadowed = shader._march_rows_batch(oriented, chunk[:, 0], chunk[:, 1], chunk[:, 2], diag_left=diag_left)
            result -= _UNORIENT[orientation](shadowed)
            done += len(chunk)
            reported = done / n
            if progress is not None and progress(reported):
                return None

    if reported != 1.0 and progress is not None and progress(1.0):
        return None
    return result


def illuminate(
    terrain: Terrain,
    point_lights: list[PointLight],
    *,
    dtype: DTypeLike = np.float64,
    progress: Callable[[float], object] | None = None,
) -> np.ndarray | None:
    """Compute sky illumination: each light's clamped Lambertian shade, wherever that light reaches.

    For each cell, ``sum((w / W) * lit * max(0, n . L))`` over the lights, where
    ``w`` is a light's weight, ``W`` the sum of the weights, ``lit`` is 1 unless
    the cell is in that light's cast shadow, ``n`` is the cell's surface normal
    and ``L`` the unit vector toward the light.  This is Kennelly & Stewart's
    general-sky rendering (Eq. 5) with the albedo taken as 1 and the cosine
    clamped per light.  Shadows are cast as :func:`shade` casts them (Ware, 1989).

    Values lie in [0, 1], as for a stock clamped-Lambert hillshade, and are not
    rescaled.  An open, flat cell therefore reads ``sum((w / W) * sin(el))``
    rather than 1, because low lights strike it obliquely.

    References: Kennelly, P.J. & Stewart, A.J. (2014). General sky models for
    illuminating terrains. *IJGIS* 28(2), 383–406.  Bib key
    ``KennellyStewart2014``.  Ware, C. (1989). Fast Hill Shading with Cast
    Shadows.  Bib key ``Ware1989``.

    :param terrain: Terrain object with DEM data.  Its own surface normals
        (``terrain.snv``, from its gradient operator) give ``n``.
    :param point_lights: Non-empty list of weighted point lights (from
        :func:`lights`).
    :param dtype: Working precision, ``float64`` (the default) or ``float32``;
        any value :func:`numpy.dtype` resolves to one of those is accepted.  The
        DEM and the normals are converted to it, and the result has this dtype.
    :param progress: Optional callable, called repeatedly with the fraction of
        lights processed so far (a float in [0, 1]); the last call passes
        exactly 1.0.  If it returns a truthy value, the computation stops and
        ``None`` is returned, even when that happens on the final call.
    :returns: Array matching the DEM shape with values in [0, 1], or ``None``
        if *progress* requested cancellation.
    :raises ValueError: If *point_lights* is empty, or *dtype* is not float64
        or float32.
    """
    if not point_lights:
        raise ValueError("point_lights must contain at least one light")
    try:
        work_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"dtype must be float64 or float32, got {dtype!r}") from exc
    if work_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"dtype must be float64 or float32, got {dtype!r}")

    dem = terrain.dem.astype(work_dtype)
    snv = terrain.snv.astype(work_dtype)
    wt_total = sum(pl.wt for pl in point_lights)
    weights = np.array([pl.wt / wt_total for pl in point_lights], dtype=work_dtype)
    vectors = np.array([[pl.x, pl.y, pl.z] for pl in point_lights], dtype=work_dtype)
    result = np.zeros(dem.shape, dtype=work_dtype)

    groups, unshadowed = _group_lights(point_lights, terrain.cellsize)

    # Lights that cast no shadow (e.g. at the zenith) reach every cell.
    for i in unshadowed:
        result += weights[i] * np.maximum(snv @ vectors[i], 0)

    n = len(point_lights)
    done = len(unshadowed)
    reported = None
    for (orientation, diag_left), entries in groups.items():
        # Cells are reoriented with the DEM; the normals' components stay in the
        # map frame, where the light vectors are, so n . L needs no rotation.
        oriented = np.ascontiguousarray(_ORIENT[orientation](dem))
        normals = np.ascontiguousarray(np.stack([_ORIENT[orientation](snv[..., k]) for k in range(3)]))
        index = np.array([i for _, _, i in entries])
        params_arr = np.array([(dh, p) for dh, p, _ in entries])
        for start in range(0, len(entries), _CHUNK):
            chunk = slice(start, start + _CHUNK)
            idx = index[chunk]
            lambert = shader._march_rows_batch_lambert(
                oriented,
                normals,
                params_arr[chunk, 0],
                params_arr[chunk, 1],
                weights[idx],
                vectors[idx],
                diag_left=diag_left,
            )
            result += _UNORIENT[orientation](lambert)
            done += len(idx)
            reported = done / n
            if progress is not None and progress(reported):
                return None

    if reported != 1.0 and progress is not None and progress(1.0):
        return None
    return result


# Lights processed together by one batched march.  Bounds the per-light state
# (a few rows of the DEM's width per light) while amortising Python overhead.
_CHUNK = 64

# Orient a DEM so the light enters from the top edge, and map a result back.
_ORIENT: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "N": lambda a: a,
    "S": np.flipud,
    "W": lambda a: a.T,
    "E": lambda a: np.flipud(a.T),
}
_UNORIENT: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "N": lambda a: a,
    "S": np.flipud,
    "W": lambda a: a.T,
    "E": lambda a: np.flipud(a).T,
}


def _group_lights(
    point_lights: list[PointLight], cellsize: float
) -> tuple[dict[tuple[str, bool], list[tuple[float, float, int]]], list[int]]:
    """Group lights by the march they share: orientation and diagonal side.

    :param point_lights: Light set.
    :param cellsize: DEM cell size.
    :returns: ``(groups, unshadowed)``.  *groups* maps ``(orientation, diag_left)``
        to ``(dh_step, p, index)`` entries, in light order; *index* is the
        light's position in *point_lights*.  *unshadowed* lists the indices of
        lights that cast no shadow (see :func:`_march_params`).
    """
    groups: dict[tuple[str, bool], list[tuple[float, float, int]]] = {}
    unshadowed: list[int] = []
    for i, light in enumerate(point_lights):
        params = _march_params(light.azimuth, light.elevation, cellsize)
        if params is None:
            unshadowed.append(i)
            continue
        orientation, diag_left, dh, p = params
        groups.setdefault((orientation, diag_left), []).append((dh, p, i))
    return groups, unshadowed


def _march_params(az: float, el: float, cellsize: float) -> tuple[str, bool, float, float] | None:
    """Decompose a light into the parameters :func:`~trf.shader.shadowline` marches with.

    Mirrors ``shadowline``'s azimuth ranges and step arithmetic exactly, so the
    batched march makes the same shadow decisions.

    :param az: Light azimuth in degrees (compass bearing).
    :param el: Light elevation in degrees above the horizon.
    :param cellsize: DEM cell size.
    :returns: ``(orientation, diag_left, dh_step, p)``, or ``None`` for a light
        ``shadowline`` casts no shadow for (an azimuth outside every range,
        e.g. NaN at the zenith).
    """
    lv = utils.vector(az, el)
    delta_col = lv[0]
    delta_row = -lv[1]
    delta_ht = lv[2]

    if az <= 45.0 or az > 315.0:
        return "N", bool(delta_col <= 0), abs(delta_ht / delta_row) * cellsize, abs(delta_col / delta_row)
    if 135 < az <= 225:
        return "S", bool(delta_col <= 0), abs(delta_ht / delta_row) * cellsize, abs(delta_col / delta_row)
    if 225 < az <= 315:
        return "W", bool(delta_row <= 0), abs(delta_ht / delta_col) * cellsize, abs(delta_row / delta_col)
    if 45 < az <= 135:
        return "E", bool(delta_row <= 0), abs(delta_ht / delta_col) * cellsize, abs(delta_row / delta_col)
    return None


# ---------------------------------------------------------------------------
# Parallel shade
# ---------------------------------------------------------------------------

# Module-level globals set by the pool initializer in each worker process.
_worker_terrain: Terrain | None = None


def _init_worker(dem: np.ndarray, cellsize: float) -> None:
    """Pool initializer — stash the shared Terrain in each worker."""
    global _worker_terrain  # noqa: PLW0603
    from ..terrain import Terrain

    _worker_terrain = Terrain(dem=dem, dx=cellsize, dy=-cellsize)


def _shadow_worker_chunk(
    chunk: list[tuple[float, float, float]],
) -> np.ndarray:
    """Process a batch of lights and return the accumulated shadow contribution.

    :param chunk: List of ``(az, el, wt)`` tuples.
    :returns: Accumulated weighted binary shadow array for the chunk.
    """
    assert _worker_terrain is not None
    accum = np.zeros(_worker_terrain.dem.shape)
    for az, el, wt in chunk:
        shadow = shader.shadowline(_worker_terrain, az, el)
        accum += wt * np.where(shadow > 0, 1.0, 0.0)
    return accum


def shade_v2(
    terrain: Terrain,
    point_lights: list[PointLight],
    *,
    max_workers: int | None = None,
) -> np.ndarray:
    """Compute a composite sky-shade map using parallel shadow casts.

    Drop-in replacement for :func:`shade` that dispatches independent
    ``shadowline`` calls across CPU cores via
    :class:`~concurrent.futures.ProcessPoolExecutor`.

    The DEM is sent to each worker once via the pool initializer.
    Lights are divided into chunks (one per worker) to minimise
    inter-process data transfer.

    :param terrain: Terrain object with DEM data.
    :param point_lights: List of weighted point lights (from :func:`lights`).
    :param max_workers: Maximum number of worker processes.  ``None`` lets
        Python choose based on CPU count.
    :returns: Array matching the DEM shape with values in roughly [0, 1].

    .. deprecated::
        Use :func:`shade`, which is faster in a single process.  Removal is
        tracked in #106.
    """
    warnings.warn(
        "trf.sky.shade_v2 is deprecated; use trf.sky.shade instead, which is faster in a single process. "
        "Removal is tracked in #106.",
        DeprecationWarning,
        stacklevel=2,
    )
    import os

    wt_total = sum(pl.wt for pl in point_lights)
    n_workers = max_workers or os.cpu_count() or 4

    tasks = [(pl.azimuth, pl.elevation, pl.wt / wt_total) for pl in point_lights]

    # Split tasks into roughly equal chunks, one per worker
    chunks = [tasks[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]  # drop empty chunks

    result = np.ones(terrain.dem.shape)
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(terrain.dem, terrain.cellsize),
    ) as pool:
        for contribution in pool.map(_shadow_worker_chunk, chunks):
            result -= contribution
    return result


# ---------------------------------------------------------------------------
# Parallel shade — shared memory
# ---------------------------------------------------------------------------

# Module-level globals set by the pool initializer in each v3 worker.
_shm_terrain: Terrain | None = None


def _init_shm_worker(shm_name: str, shape: tuple[int, int], dtype: str, cellsize: float) -> None:
    """Pool initializer — attach to shared memory and build a Terrain view."""
    global _shm_terrain  # noqa: PLW0603
    from ..terrain import Terrain

    shm = SharedMemory(name=shm_name, create=False)
    dem: np.ndarray = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
    _shm_terrain = Terrain(dem=dem, dx=cellsize, dy=-cellsize)
    # Stash the SharedMemory handle so the GC doesn't close it.
    _shm_terrain._shm = shm  # type: ignore[attr-defined]


def _shm_worker_chunk(
    chunk: list[tuple[float, float, float]],
) -> np.ndarray:
    """Process a batch of lights using the shared-memory DEM.

    :param chunk: List of ``(az, el, wt)`` tuples.
    :returns: Accumulated weighted binary shadow array for the chunk.
    """
    assert _shm_terrain is not None
    accum = np.zeros(_shm_terrain.dem.shape)
    for az, el, wt in chunk:
        shadow = shader.shadowline(_shm_terrain, az, el)
        accum += wt * np.where(shadow > 0, 1.0, 0.0)
    return accum


def shade_v3(
    terrain: Terrain,
    point_lights: list[PointLight],
    *,
    max_workers: int | None = None,
) -> np.ndarray:
    """Compute a composite sky-shade map using shared-memory parallelism.

    Like :func:`shade_v2` but places the DEM in a single
    :class:`~multiprocessing.shared_memory.SharedMemory` block that all
    worker processes attach to — zero copies, zero serialisation of the
    elevation data.

    :param terrain: Terrain object with DEM data.
    :param point_lights: List of weighted point lights (from :func:`lights`).
    :param max_workers: Maximum number of worker processes.  ``None`` lets
        Python choose based on CPU count.
    :returns: Array matching the DEM shape with values in roughly [0, 1].

    .. deprecated::
        Use :func:`shade`, which is faster in a single process.  Removal is
        tracked in #106.
    """
    warnings.warn(
        "trf.sky.shade_v3 is deprecated; use trf.sky.shade instead, which is faster in a single process. "
        "Removal is tracked in #106.",
        DeprecationWarning,
        stacklevel=2,
    )
    import os

    wt_total = sum(pl.wt for pl in point_lights)
    n_workers = max_workers or os.cpu_count() or 4

    # Copy the DEM into shared memory, preserving its dtype
    dem = np.ascontiguousarray(terrain.dem)
    shm = SharedMemory(create=True, size=dem.nbytes)
    try:
        shm_dem: np.ndarray = np.ndarray(dem.shape, dtype=dem.dtype, buffer=shm.buf)
        shm_dem[:] = dem

        tasks = [(pl.azimuth, pl.elevation, pl.wt / wt_total) for pl in point_lights]
        chunks = [tasks[i::n_workers] for i in range(n_workers)]
        chunks = [c for c in chunks if c]

        result = np.ones(dem.shape)
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_shm_worker,  # type: ignore[arg-type]  # mypy stubs don't support initializer args
            initargs=(shm.name, dem.shape, dem.dtype.str, terrain.cellsize),  # type: ignore[arg-type]
        ) as pool:
            for contribution in pool.map(_shm_worker_chunk, chunks):
                result -= contribution
    finally:
        shm.close()
        shm.unlink()

    return result
