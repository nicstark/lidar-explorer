#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2025 g.trantham
# See full copyright notice in LICENSE.md
#
"""Icosphere mesh generation for sky-dome light source distribution."""

from __future__ import annotations

from enum import IntEnum
from functools import cached_property
from typing import NamedTuple

import numpy as np

__all__ = [
    "Face",
    "IcoSphere",
    "PointLight",
    "SkyDensity",
    "Vertex",
    "build_mesh",
    "subdivide",
]


class Vertex:
    """A point in 3D space with vector arithmetic.

    :param x: X coordinate.
    :param y: Y coordinate.
    :param z: Z coordinate.
    """

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"

    @cached_property
    def magnitude(self) -> float:
        """Euclidean length of the vector."""
        return (self.x**2 + self.y**2 + self.z**2) ** 0.5

    def normalize(self) -> Vertex:
        """Return a unit-length copy of this vertex."""
        return Vertex(
            self.x / self.magnitude,
            self.y / self.magnitude,
            self.z / self.magnitude,
        )

    def __add__(self, other: object) -> Vertex:
        if isinstance(other, Vertex):
            return Vertex(self.x + other.x, self.y + other.y, self.z + other.z)
        return NotImplemented

    def __mul__(self, other: object) -> Vertex:
        if isinstance(other, (int, float)):
            return Vertex(self.x * other, self.y * other, self.z * other)
        return NotImplemented

    def __truediv__(self, other: object) -> Vertex:
        if isinstance(other, (int, float)):
            return Vertex(self.x / other, self.y / other, self.z / other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.x, self.y, self.z))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vertex):
            return NotImplemented
        return self.x == other.x and self.y == other.y and self.z == other.z

    @property
    def azimuth(self) -> float:
        """Compass bearing in degrees (0 = north, clockwise)."""
        northarrow = np.array([0.0, 1.0, 0.0])
        projected = np.array([self.x, self.y, 0.0])
        projected = projected / np.linalg.norm(projected)
        angle = np.degrees(np.arccos(np.dot(northarrow, projected)))
        if self.x < 0:
            return 360.0 - angle
        return float(angle)

    @property
    def elevation(self) -> float:
        """Elevation angle in degrees above the horizon."""
        v = np.array([self.x, self.y, self.z])
        v = v / np.linalg.norm(v)
        return float(np.degrees(np.arctan2(v[2], np.sqrt(v[0] ** 2 + v[1] ** 2))))


class PointLight(Vertex):
    """A directional light source with a luminance weight.

    :param x: X component of the direction vector.
    :param y: Y component of the direction vector.
    :param z: Z component of the direction vector.
    :param wt: Luminance weight.
    """

    def __init__(self, x: float, y: float, z: float, wt: float) -> None:
        super().__init__(x, y, z)
        self.wt = float(wt)


class Face(NamedTuple):
    """Triangular face defined by three vertex indices."""

    v1: int
    v2: int
    v3: int


class SkyDensity(IntEnum):
    """Icosphere subdivision level.

    The integer value is the subdivision order (number of recursive subdivisions
    applied to the base icosahedron).
    """

    COARSE = 1
    MEDIUM = 2
    FINE = 3
    SUPERFINE = 4


# Golden ratio, used to construct the base icosahedron.
_PHI = (5**0.5 + 1) / 2

_ORDER_ZERO_VERTICES = [
    (-1, _PHI, 0),
    (1, _PHI, 0),
    (-1, -_PHI, 0),
    (1, -_PHI, 0),
    (0, -1, _PHI),
    (0, 1, _PHI),
    (0, -1, -_PHI),
    (0, 1, -_PHI),
    (_PHI, 0, -1),
    (_PHI, 0, 1),
    (-_PHI, 0, -1),
    (-_PHI, 0, 1),
]

_ORDER_ZERO_FACES = [
    (0, 11, 5),
    (0, 5, 1),
    (0, 1, 7),
    (0, 7, 10),
    (0, 10, 11),
    (11, 10, 2),
    (5, 11, 4),
    (1, 5, 9),
    (7, 1, 8),
    (10, 7, 6),
    (3, 9, 4),
    (3, 4, 2),
    (3, 2, 6),
    (3, 6, 8),
    (3, 8, 9),
    (9, 8, 1),
    (4, 9, 5),
    (2, 4, 11),
    (6, 2, 10),
    (8, 6, 7),
]


class IcoSphere:
    """Geodesic icosphere built from a subdivided icosahedron.

    The base (order-0) icosphere has 12 vertices and 20 triangular faces.
    All vertices are normalized to lie on the unit sphere.
    """

    def __init__(self) -> None:
        self.vertices: list[Vertex] = []
        self.faces: list[Face] = []
        self.order: int = 0

        for v in _ORDER_ZERO_VERTICES:
            self.vertices.append(Vertex(*v).normalize())

        for f in _ORDER_ZERO_FACES:
            self.faces.append(Face(*f))

    def _face_centroid(self, face: Face) -> Vertex:
        v1 = self.vertices[face.v1]
        v2 = self.vertices[face.v2]
        v3 = self.vertices[face.v3]
        return (v1 + v2 + v3) / 3.0

    def centroids(self):
        """Yield the centroid of each face."""
        for f in self.faces:
            yield self._face_centroid(f)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(Order={self.order}; {len(self.vertices)} Vertices; {len(self.faces)} Faces)"


def subdivide(sphere: IcoSphere) -> IcoSphere:
    """Subdivide each face of an icosphere into four sub-triangles.

    New vertices are projected onto the unit sphere so the result remains
    a geodesic approximation.

    :param sphere: The icosphere to subdivide.
    :returns: A new icosphere one order higher.
    """

    def _midpoint(v1: Vertex, v2: Vertex, mesh: IcoSphere) -> int:
        v12 = ((v1 + v2) / 2.0).normalize()
        try:
            return mesh.vertices.index(v12)
        except ValueError:
            mesh.vertices.append(v12)
            return len(mesh.vertices) - 1

    new = IcoSphere()
    new.vertices = list(sphere.vertices)
    new.faces = []

    for face in sphere.faces:
        v1 = sphere.vertices[face.v1]
        v2 = sphere.vertices[face.v2]
        v3 = sphere.vertices[face.v3]

        v12 = _midpoint(v1, v2, new)
        v23 = _midpoint(v2, v3, new)
        v31 = _midpoint(v3, v1, new)

        new.faces.extend(
            [
                Face(face.v1, v12, v31),
                Face(v12, face.v2, v23),
                Face(v31, v23, face.v3),
                Face(v12, v23, v31),
            ]
        )

    new.order = sphere.order + 1
    return new


def build_mesh(density: SkyDensity) -> IcoSphere:
    """Build an icosphere at the requested subdivision density.

    :param density: Subdivision level (e.g. ``SkyDensity.FINE``).
    :returns: An icosphere subdivided *density* times.
    """
    mesh = IcoSphere()
    for _ in range(int(density)):
        mesh = subdivide(mesh)
    return mesh
