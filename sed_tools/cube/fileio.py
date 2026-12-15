"""The flux cube in its two formats: flux_cube.bin (3-axis) and flux_cube_nd.bin (all-axes).

3-axis, flux_cube.bin (every grid's cube, and each variant's of a split grid; MESA reads it): four int32 axis lengths (Teff, log g, [M/H],
wavelength), the four float64 axes, then the float64 flux in (wavelength, [M/H], log g, Teff) order with Teff varying
fastest, as MESA reads it. Every writer of a flux_cube.bin writes its flux through write_flux, which writes 0 for a
negative value.

All-axes, flux_cube_nd.bin (the top folder of a split grid, one cube for every variant; MESA does not read it, and a
split grid's top folder holds no flux_cube.bin), little-endian: int32 -1 (where a 3-axis cube holds its Teff count,
at least 1), the magic ``FLUXCUBE``, int32 version 3, int32 P (parameter axes, wavelength not counted), int32 W (the
bytes each name and label takes), int32 n_1..n_P and n_wavelength, int32 kind_1..kind_P (0 numeric, 1 text), the P
names (W bytes each, space-padded UTF-8), the labels of each text axis in axis order (W bytes each), the float64 axes
one after another
(a text axis stores 0..n-1), the float64 wavelengths, then the flux: one spectrum per node, each stored whole
(wavelength varying fastest), the nodes in the order (n_P, ..., n_4, [M/H], log g, Teff) with Teff varying fastest.
One evaluation therefore reads only its neighbouring nodes' spectra. A node no spectrum fills is zero.
Version 2 (24 Nov 2026) has the same header but stores the flux as a 3-axis cube's, one block per combination of the
extra axes (axis 4 varying fastest), each in (wavelength, [M/H], log g, Teff) order; version 1 (19-24 Nov 2026,
written as a split grid's top flux_cube.bin) is version 2 without W, taking 32 bytes per name and label. Both are
still read.

Each reader checks a short or corrupt file itself.
"""

import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

ALL_AXES_NAME = "flux_cube_nd.bin"
ALL_AXES_MARKER = -1
MAGIC = b"FLUXCUBE"
VERSION = 3
NAME_BYTES_V1 = 32
NUMERIC, TEXT = 0, 1


def flux_offset(nt, nl, nm, nw):
    """Byte offset where the flux starts."""
    return 16 + 8 * (nt + nl + nm + nw)


def read_axes(fh, nt, nl, nm, nw):
    """The Teff, log g, [M/H] and wavelength axes, read from ``fh`` just after the 16-byte header."""
    return [np.fromfile(fh, dtype=np.float64, count=n) for n in (nt, nl, nm, nw)]


def is_all_axes(path) -> bool:
    """Whether the file at ``path`` starts as an all-axes cube does (its first int32 is -1)."""
    with open(path, "rb") as fh:
        return fh.read(4) == struct.pack("<i", ALL_AXES_MARKER)


def read_dims(fh, path):
    """The four axis lengths of a 3-axis cube, read from the start of ``fh``; ValueError for a short header or an
    all-axes cube, which a 3-axis reader must not read."""
    header = fh.read(16)
    if len(header) != 16:
        raise ValueError(f"Flux cube header truncated in {path}")
    dims = struct.unpack("4i", header)
    if dims[0] == ALL_AXES_MARKER:
        raise ValueError(f"{path} is the all-axes flux cube of a split grid, not a 3-axis (Teff, log g, [M/H]) "
                         "cube; use one of the grid's variant cubes, or open it with sed_tools.SED")
    return dims


def load_axes(path):
    """Teff, log g, [M/H] and wavelengths of the flux cube at ``path`` (either format), read without its flux."""
    header = read_header(path)
    return [*header.axes[:3], header.wavelengths]


def load(path):
    """Teff, log g, [M/H], wavelengths and the flux as stored, shape (nw, nm, nl, nt), of a 3-axis cube."""
    with open(path, "rb") as fh:
        nt, nl, nm, nw = read_dims(fh, path)
        teff, logg, meta, wavelengths = read_axes(fh, nt, nl, nm, nw)
        flux = np.fromfile(fh, dtype=np.float64, count=nt * nl * nm * nw).reshape((nw, nm, nl, nt))
    return teff, logg, meta, wavelengths, flux


def write_header(fh, teff, logg, meta, wavelengths):
    """The axis lengths and the four axes, as float64."""
    fh.write(struct.pack("4i", len(teff), len(logg), len(meta), len(wavelengths)))
    for axis in (teff, logg, meta, wavelengths):
        np.asarray(axis).astype(np.float64).tofile(fh)


def write_flux(fh, flux: np.ndarray) -> None:
    """Write ``flux`` (a part of a flux_cube.bin's flux, already in the file's order) to ``fh``: the one way flux
    reaches a flux_cube.bin. A negative value is written as 0 (Nill, 9 Dec 2026): MESA's development version stops
    on a cube with negative flux above 0.1 % of a spectrum, where released MESA sets it to zero after
    interpolating. Zeros, positive values and NaN are written as they are, so a part with no negative value is
    written to the same bytes as before; ``flux`` itself is not changed. The spectrum files keep their values."""
    negative = flux < 0
    if negative.any():
        flux = np.where(negative, 0.0, flux)
    flux.tofile(fh)


def check_length(path) -> None:
    """ValueError naming the 3-axis flux_cube.bin at ``path`` when the file is shorter than its own header says (a
    cube cut short), and read_dims' ValueError for a header cut short or an all-axes cube. Only the header is read."""
    with open(path, "rb") as fh:
        nt, nl, nm, nw = read_dims(fh, path)
    stated, held = flux_offset(nt, nl, nm, nw) + 8 * nt * nl * nm * nw, os.path.getsize(path)
    if held < stated:
        raise ValueError(f"{path} is cut short: it holds {held:,} bytes where its header says {stated:,}")


def copy_cube(src, dst, part_bytes: int = 64 * 2**20) -> None:
    """Write the 3-axis flux_cube.bin at ``src`` to ``dst``, about ``part_bytes`` at a time: its header and axes
    as they are, its flux through write_flux. A cube with no negative value is copied byte for byte. A cube shorter
    than its header says is not copied (check_length's ValueError, before ``dst`` is opened)."""
    check_length(src)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        offset = flux_offset(*read_dims(fin, src))
        fin.seek(0)
        fout.write(fin.read(offset))
        for raw in iter(lambda: fin.read(max(8, part_bytes - part_bytes % 8)), b""):
            whole = len(raw) - len(raw) % 8
            write_flux(fout, np.frombuffer(raw, dtype=np.float64, count=whole // 8))
            fout.write(raw[whole:])  # bytes after the last whole value (a file with trailing data), as they are


@dataclass
class CubeHeader:
    """A flux cube's axes: ``names`` and ``axes`` of its P parameter axes (teff, logg, meta, then a split grid's
    extra axes), ``labels`` {axis number: its text values} for a text axis, the wavelengths, and where the flux
    starts. ``shape`` is the flux as stored, in C order: (n_P, ..., n_4, n_meta, n_logg, n_teff, n_wavelength) for
    version 3, and (n_P, ..., n_4, n_wavelength, n_meta, n_logg, n_teff) for a 3-axis cube and versions 1 and 2."""
    names: List[str]
    axes: List[np.ndarray]
    wavelengths: np.ndarray
    offset: int
    labels: Dict[int, List[str]] = field(default_factory=dict)
    all_axes: bool = False
    version: int = 0

    @property
    def shape(self):
        n = [len(axis) for axis in self.axes]
        if self.version >= 3:
            return (*n[:2:-1], n[2], n[1], n[0], len(self.wavelengths))
        return (*n[:2:-1], len(self.wavelengths), n[2], n[1], n[0])


def _text(raw: bytes) -> str:
    return raw.decode("utf-8").rstrip(" ")


def read_header(path) -> CubeHeader:
    """The header of the flux cube at ``path``, in either format; ValueError for a truncated or malformed file, or
    one whose size is not what its header gives."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        if fh.read(4) != struct.pack("<i", ALL_AXES_MARKER):
            fh.seek(0)
            nt, nl, nm, nw = read_dims(fh, path)
            if min(nt, nl, nm, nw) < 1:
                raise ValueError(f"{path}: the header gives dimensions {nt}, {nl}, {nm}, {nw}")
            teff, logg, meta, wavelengths = read_axes(fh, nt, nl, nm, nw)
            if len(wavelengths) != nw:
                raise ValueError(f"Flux cube axes truncated in {path}")
            return CubeHeader(["teff", "logg", "meta"], [teff, logg, meta], wavelengths, flux_offset(nt, nl, nm, nw))
        fixed = fh.read(16)
        if len(fixed) != 16 or fixed[:8] != MAGIC:
            raise ValueError(f"{path} starts as an all-axes flux cube but has no {MAGIC.decode()} header")
        version, p = struct.unpack("<2i", fixed[8:])
        if version not in (1, 2, VERSION) or p < 3:
            raise ValueError(f"{path}: all-axes flux cube version {version} with {p} axes is not one this reads")
        width = NAME_BYTES_V1 if version == 1 else int(np.fromfile(fh, dtype="<i4", count=1).sum())
        counts = np.fromfile(fh, dtype="<i4", count=2 * p + 1)
        if len(counts) != 2 * p + 1 or counts[:p + 1].min() < 1 or width < 1:
            raise ValueError(f"{path}: the all-axes header is truncated or gives an empty axis or name")
        n, nw, kinds = [int(c) for c in counts[:p]], int(counts[p]), [int(k) for k in counts[p + 1:]]
        names = [_text(fh.read(width)) for _ in range(p)]
        labels = {k: [_text(fh.read(width)) for _ in range(n[k])] for k in range(p) if kinds[k] == TEXT}
        axes = [np.fromfile(fh, dtype="<f8", count=count) for count in n]
        wavelengths = np.fromfile(fh, dtype="<f8", count=nw)
        offset = fh.tell()
    header = CubeHeader(names, axes, wavelengths, offset, labels, all_axes=True, version=version)
    expected = offset + 8 * int(np.prod(header.shape, dtype=np.int64))
    if len(wavelengths) != nw or size != expected:
        raise ValueError(f"{path}: {size} bytes, but its all-axes header gives {expected}")
    return header


def write_all_axes_header(fh, names, axes, labels, wavelengths) -> None:
    """The header of an all-axes cube: ``names`` and ``axes`` of its parameter axes, ``labels`` {axis number: text
    values} for each text axis (whose axis is then 0..n-1), and the wavelengths. Each name and label takes as many
    bytes as the longest."""
    texts = [str(text).encode("utf-8") for text in (*names, *(label for k in sorted(labels) for label in labels[k]))]
    width = max(map(len, texts))
    fh.write(struct.pack("<i", ALL_AXES_MARKER) + MAGIC + struct.pack("<3i", VERSION, len(names), width))
    np.array([*map(len, axes), len(wavelengths)] + [TEXT if k in labels else NUMERIC for k in range(len(names))],
             dtype="<i4").tofile(fh)
    fh.write(b"".join(text.ljust(width, b" ") for text in texts))
    for axis in (*axes, wavelengths):
        np.asarray(axis, dtype="<f8").tofile(fh)
