"""FluxCube: a 3-axis flux_cube.bin (the format is in cube/fileio.py) in memory, with cubic Hermite interpolation in
Teff, log g and [M/H]. SEDModel (cube/model.py) and the flux cube tool (cube/tool.py, which re-exports it) use it.
AllAxesCube: a split grid's all-axes flux_cube_nd.bin, memory-mapped, with the same cubic Hermite on every numeric axis.

Empty grid points. A grid point no spectrum fills is stored as zeros at every wavelength, and that is how one is
recognised here (_filled). Where the cubic Hermite of a star would use such a point, both cubes give instead the
linear interpolation inside the star's own cell over the cell's filled corners, or NaN when those corners carry less
than half of the cell's linear weight (_over_filled_corners; Nill, 9 Dec 2026). Every other star keeps the Hermite
result. Only this Python evaluation follows the rule: the cube files, and so what MESA reads, are as before.
"""

from __future__ import annotations

import struct  # noqa: F401  (kept: older code star-imports this module)
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .fileio import CubeHeader, read_axes, read_dims


def _node(values: np.ndarray, index: int, axis: int) -> np.ndarray:
    """``values`` at one index of ``axis``, as a view. np.take gives the same numbers, but first copies the whole
    of an array that is not contiguous, which the cube as read from its file is not: once per call, per star."""
    return values[(slice(None),) * axis + (index,)]


@dataclass
class FluxCube:
    """In-memory representation of a pre-computed flux cube."""

    teff_grid: np.ndarray
    logg_grid: np.ndarray
    meta_grid: np.ndarray
    wavelengths: np.ndarray
    flux: np.ndarray  # shape (nt, nl, nm, nw)

    @classmethod
    def from_file(cls, path: str) -> "FluxCube":
        """Load a :class:`FluxCube` from a binary file."""
        with open(path, "rb") as fh:
            nt, nl, nm, nw = read_dims(fh, path)
            teff, logg, meta, wavelengths = read_axes(fh, nt, nl, nm, nw)
            flux_expected = nt * nl * nm * nw
            flux_flat = np.fromfile(fh, dtype=np.float64, count=flux_expected)
            leftover = fh.read(1) if flux_flat.size == flux_expected else b""

        if flux_flat.size != flux_expected:
            raise ValueError(f"Flux cube body truncated: expected {flux_expected} values, found {flux_flat.size}")

        if leftover:
            print("Warning: trailing data detected in flux cube; ignoring extra bytes.")

        # The body is stored in Fortran order (Teff varies fastest) for MESA,
        # so read it as (nw, nm, nl, nt) and transpose back.
        flux = flux_flat.reshape((nw, nm, nl, nt)).transpose(3, 2, 1, 0)
        return cls(teff, logg, meta, wavelengths, flux)

    def _hermite_interp_axis(self, values: np.ndarray, grid: np.ndarray, x: float, axis: int) -> np.ndarray:
        """Cubic Hermite interpolation along one axis."""
        if values.shape[axis] < 2 or len(grid) < 2:
            # Degenerate axis: return the lone slice without interpolation.
            return _node(values, 0, axis)

        if not (grid[0] <= x <= grid[-1]):
            raise ValueError(f"Requested value {x} is outside interpolation range [{grid[0]}, {grid[-1]}]")

        idx = int(np.searchsorted(grid, x) - 1)
        idx = max(0, min(idx, len(grid) - 2))

        x0 = grid[idx]
        h = grid[idx + 1] - x0
        t = (x - x0) / h if h != 0 else 0.0

        f0 = _node(values, idx, axis)
        f1 = _node(values, idx + 1, axis)

        m0 = self._axis_derivative(values, grid, idx, axis)
        m1 = self._axis_derivative(values, grid, idx + 1, axis)

        h00 = (2 * t**3) - (3 * t**2) + 1
        h10 = (t**3) - (2 * t**2) + t
        h01 = (-2 * t**3) + (3 * t**2)
        h11 = (t**3) - (t**2)

        return h00 * f0 + h10 * h * m0 + h01 * f1 + h11 * h * m1

    def _axis_derivative(self, values: np.ndarray, grid: np.ndarray, idx: int, axis: int) -> np.ndarray:
        n = len(grid)
        if idx <= 0:
            lo, hi = 0, 1
        elif idx >= n - 1:
            lo, hi = n - 2, n - 1
        else:
            lo, hi = idx - 1, idx + 1
        return (_node(values, hi, axis) - _node(values, lo, axis)) / (grid[hi] - grid[lo])

    def interpolate_spectrum(self, teff: float, logg: float, meta: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(wavelength, flux)`` at the requested parameter point: cubic Hermite, or the module's rule for
        empty grid points where the Hermite would use one."""
        tmp = self._hermite_interp_axis(self.flux, self.teff_grid, teff, axis=0)
        tmp = self._hermite_interp_axis(tmp, self.logg_grid, logg, axis=0)
        flux = self._hermite_interp_axis(tmp, self.meta_grid, meta, axis=0)
        at = list(zip((self.teff_grid, self.logg_grid, self.meta_grid), (float(teff), float(logg), float(meta))))
        stencils = [_hermite_stencil(grid, x) for grid, x in at]
        if _uses_empty(stencils, _filled(self.flux[tuple(nodes for nodes, _ in stencils)])):
            cell = [_linear_cell(grid, x) for grid, x in at]
            flux = _over_filled_corners(cell, *_blend(self.flux[tuple(nodes for nodes, _ in cell)], cell))
        return self.wavelengths.copy(), np.array(flux)  # a copy: a cube of one node gives a view of its flux


def _hermite_stencil(grid: np.ndarray, x: float) -> Tuple[slice, np.ndarray]:
    """FluxCube's cubic Hermite along one axis at ``x``, as weights on at most four neighbouring nodes:
    (the nodes, as a slice of ``grid``; their weights). The slopes are FluxCube's finite differences, so this is
    FluxCube's interpolation; at a node the weights are exactly 1 there and 0 elsewhere. A length-1 axis gives its
    node. ValueError outside the grid."""
    n = len(grid)
    if n < 2:
        return slice(0, 1), np.ones(1)
    if not grid[0] <= x <= grid[-1]:
        raise ValueError(f"Requested value {x} is outside interpolation range [{grid[0]}, {grid[-1]}]")
    idx, h, t = _cell(grid, x)
    weights = {idx: 2 * t**3 - 3 * t**2 + 1, idx + 1: -2 * t**3 + 3 * t**2}
    for node, factor in ((idx, (t**3 - 2 * t**2 + t) * h), (idx + 1, (t**3 - t**2) * h)):
        lo, hi = (0, 1) if node <= 0 else (n - 2, n - 1) if node >= n - 1 else (node - 1, node + 1)
        slope = factor / (grid[hi] - grid[lo])
        weights[hi] = weights.get(hi, 0.0) + slope
        weights[lo] = weights.get(lo, 0.0) - slope
    nodes = sorted(node for node, weight in weights.items() if weight != 0)
    return slice(nodes[0], nodes[-1] + 1), np.array([weights.get(k, 0.0) for k in range(nodes[0], nodes[-1] + 1)])


def _cell(grid: np.ndarray, x: float) -> Tuple[int, float, float]:
    """The cell of ``grid`` (two nodes or more) that holds ``x``: its lower node, its width and how far across it
    ``x`` is, from 0 to 1."""
    idx = max(0, min(int(np.searchsorted(grid, x)) - 1, len(grid) - 2))
    h = grid[idx + 1] - grid[idx]
    return idx, h, (x - grid[idx]) / h if h != 0 else 0.0


def _linear_cell(grid: np.ndarray, x: float) -> Tuple[slice, np.ndarray]:
    """The two nodes of the cell of ``grid`` that holds ``x`` and their linear weights, in the form
    _hermite_stencil gives. A length-1 axis gives its node."""
    if len(grid) < 2:
        return slice(0, 1), np.ones(1)
    idx, _, t = _cell(grid, x)
    return slice(idx, idx + 2), np.array([1.0 - t, t])


def _filled(block: np.ndarray) -> np.ndarray:
    """Which grid points of ``block`` (wavelength last) hold a spectrum. This is the one place that decides it:
    a grid point no spectrum fills is zero at every wavelength, as the cube builders leave it."""
    return (block != 0).any(axis=-1)


def _blend(block: np.ndarray, stencils: Sequence[Tuple[slice, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """``block`` (one leading axis per stencil, in their order, then wavelength) contracted with each stencil's
    weights, and which of its grid points are filled."""
    filled = _filled(block)
    for _, weights in stencils:
        block = np.tensordot(weights, block, axes=(0, 0))
    return block, filled


def _weights(stencils: Sequence[Tuple[slice, np.ndarray]]) -> np.ndarray:
    """The weight of each grid point of the stencils' block: the product of its per-axis weights."""
    weights = np.ones(())
    for _, axis_weights in stencils:
        weights = np.multiply.outer(weights, axis_weights)
    return weights


def _uses_empty(stencils: Sequence[Tuple[slice, np.ndarray]], filled: np.ndarray) -> bool:
    """Whether the stencils give weight to a grid point that is not ``filled``."""
    return bool(((_weights(stencils) != 0) & ~filled).any())


def _over_filled_corners(cell: Sequence[Tuple[slice, np.ndarray]], blend: np.ndarray,
                         filled: np.ndarray) -> np.ndarray:
    """The rule for a star whose Hermite stencil uses an empty grid point. ``blend`` is the linear interpolation
    over the star's ``cell`` with the empty corners as the zeros they are, so dividing it by the filled corners'
    share of the weight is the linear interpolation over the filled corners alone, their weights rescaled to sum
    to 1. NaN at every wavelength when the filled corners carry less weight than the empty ones (less than half),
    which includes a cell with no filled corner and a star on an empty grid point."""
    weights = _weights(cell)
    kept, lost = weights[filled].sum(), weights[~filled].sum()
    return blend / kept if kept >= lost else np.full_like(blend, np.nan, dtype=np.float64)


@dataclass
class AllAxesCube:
    """A split grid's all-axes flux cube (cube/fileio.py), its flux memory-mapped and never read whole."""

    header: CubeHeader
    flux: np.ndarray  # as stored: header.shape

    @classmethod
    def from_header(cls, path, header: CubeHeader) -> "AllAxesCube":
        return cls(header, np.memmap(path, dtype="<f8", mode="r", offset=header.offset, shape=header.shape))

    def interpolate_spectrum(self, values: Sequence) -> Tuple[np.ndarray, np.ndarray]:
        """``(wavelength, flux)`` at ``values``, one per parameter axis: a number on a numeric axis (cubic Hermite,
        as FluxCube), the index of a label on a text axis (exact). Where the Hermite would use a grid point no
        spectrum fills, the module's rule for empty grid points applies on every axis, as in FluxCube. Read a part
        of wavelengths at a time, so memory stays near 256 MiB."""
        stencils, cell = ([(slice(int(v), int(v) + 1), np.ones(1)) if k in self.header.labels else shape(axis, float(v))
                           for k, (axis, v) in enumerate(zip(self.header.axes, values))]
                          for shape in (_hermite_stencil, _linear_cell))
        flux, filled = self._blend(stencils)
        if _uses_empty(stencils, filled):
            flux = _over_filled_corners(cell, *self._blend(cell))
        return self.header.wavelengths.copy(), flux

    def _blend(self, stencils: Sequence[Tuple[slice, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        """_blend of the stencils' grid points, read from the file a part of wavelengths at a time."""
        corners = int(np.prod([len(weights) for _, weights in stencils]))
        nw = len(self.header.wavelengths)
        step = max(1, (256 * 2**20) // (8 * corners))
        p = len(stencils)
        # stored order to (teff, logg, meta, 4..P, w), so axis k is contracted k-th: version 3 stores
        # (P..4, meta, logg, teff, w), each node's spectrum whole; versions 1 and 2 (P..4, w, meta, logg, teff)
        v3 = self.header.version >= 3
        order = ([p - 1, p - 2, p - 3, *range(p - 4, -1, -1), p] if v3
                 else [p, p - 1, p - 2, *range(p - 4, -1, -1), p - 3])
        extra, nodes = [s for s, _ in stencils[:2:-1]], [s for s, _ in stencils[2::-1]]
        flux, filled = np.empty(nw), np.zeros([len(weights) for _, weights in stencils], dtype=bool)
        for w0 in range(0, nw, step):
            band = slice(w0, w0 + step)
            where = (*extra, *nodes, band) if v3 else (*extra, band, *nodes)
            flux[w0:w0 + step], part_filled = _blend(
                np.asarray(self.flux[where], dtype=np.float64).transpose(order), stencils)
            filled |= part_filled
        return flux, filled
