"""Flux cubes: reading and building them, their variants and mesa_prepare, combining and densifying grids, the
combine, densifier and flux-cube-tool prompts, extra-axis collisions, interpolation, and synthetic photometry.

One test walks tables of named rows; each row runs as a test of its own (support.Rows).
"""

from __future__ import annotations

import importlib
import io
import json
import logging
import math
import re
import shutil
import struct
import sys
import types
import warnings

import numpy as np
import pytest

from sed_tools import _constants, cli
from sed_tools.api import _build_flux_cube, _flux_cube_shortfall
from sed_tools.cube import fileio, mesa_export, tool, variants
from sed_tools.cube.build import resample_to_grid, spectra_not_in_cube
from sed_tools.cube.collision import CollisionConfig, copy_global_config_to_model, load_config, match_filter_value
from sed_tools.cube.densify import densify_grid
from sed_tools.cube.mesa_export import list_variants
from sed_tools.cube.model import SED, SEDModel, _build_filter_index
from sed_tools.cube.tool import FluxCube, bolometric_magnitude
from sed_tools.cube.variants import _extra_key_to_filename
from sed_tools.grids.clean import clean_model_dir
from sed_tools.grids.lookup import regenerate_lookup_table
from sed_tools.photometry import PC_TO_M, RSUN_TO_M

from support import (GOLDEN_MODELS, GRID, KURUCZ, affine_cube, answer, copy_without_times, run_cli, scenarios, wide_lines,
                     write_flux_cube, write_lookup)

SCENARIOS, row = scenarios()

# sed_tools re-exports the function precompute_flux_cube under the module's name.
pcf = importlib.import_module("sed_tools.cube.build")
ALPHA_04 = f"{GRID}__alpha_04"
COLUMNS = ("file_name", "teff", "logg", "metallicity")
ANGSTROM = "# WavelengthUnit = Angstrom"
ND = fileio.ALL_AXES_NAME


# ----------------------------------------------------------------------
# Grids, cubes and filters the rows build
# ----------------------------------------------------------------------
def _write_grid(model_dir, rows, columns=COLUMNS, *, missing=(), lookup_name="lookup_table.csv"):
    """One flat spectrum per row (except those in ``missing``) and a lookup table."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row[0] not in missing:
            (model_dir / row[0]).write_text("".join(f"{w:.1f} {1e-10:.6e}\n" for w in np.linspace(1000.0, 1e4, 20)))
    (model_dir / lookup_name).write_text("\n".join(",".join(map(str, r)) for r in [columns, *rows]) + "\n")
    return model_dir


def _simple_grid(model_dir, **kwargs):
    """Teff 5000 and 6000 K at log g 4.0 and 4.5."""
    return _write_grid(model_dir, [("a.txt", 5000.0, 4.0, 0.0), ("b.txt", 6000.0, 4.0, 0.0),
                                   ("c.txt", 5000.0, 4.5, 0.0), ("d.txt", 6000.0, 4.5, 0.0)], **kwargs)


def _two_variant_grid(model_dir):
    return _write_grid(model_dir, [("a0.txt", 5000.0, 4.0, 0.0, "0.0"), ("b0.txt", 6000.0, 4.0, 0.0, "0.0"),
                                   ("a4.txt", 5000.0, 4.0, 0.0, "0.4"), ("b4.txt", 6000.0, 4.0, 0.0, "0.4")],
                       (*COLUMNS, "alpha"))


def _build(model_dir, **kwargs):
    """precompute_flux_cube into ``model_dir``/flux_cube.bin."""
    pcf.precompute_flux_cube(str(model_dir), str(model_dir / "flux_cube.bin"), **kwargs)
    return model_dir


def _raw_cube(path, teff, logg, meta, wavelengths, body=()):
    """A flux_cube.bin's header and axes, then ``body``: no flux at all unless given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("4i", len(teff), len(logg), len(meta), len(wavelengths)))
        for values in (teff, logg, meta, wavelengths, body):
            np.asarray(values, dtype=np.float64).tofile(fh)
    return path


def _small_cube(path, teff=(5000.0, 7000.0), nw=40):
    write_flux_cube(path, teff, [4.0], [0.0], np.linspace(3000.0, 10000.0, nw), np.ones((len(teff), 1, 1, nw)))


def _box_filter(path, *header, edges=(3000.0, 4000.0, 5000.0, 6000.0)):
    """A filter file: ``header`` lines, then transmission 1 between the middle two edges and 0 at the outer two."""
    path.write_text("".join(f"{line}\n" for line in header)
                    + "".join(f"{w:.1f} {tr}\n" for w, tr in zip(edges, (0.0, 1.0, 1.0, 0.0))))
    return path


def flat_filter(name="V"):
    wavelength = np.arange(4000.0, 6001.0, 100.0)
    return tool.FilterCurve(name, wavelength, np.ones_like(wavelength), {})


def _kurucz_alpha(folder, build=False):
    """Both golden Kurucz grids ([alpha/M] 0 and 0.4) as one grid; lh and vtur are the same throughout. Built,
    it is split into one subgrid per alpha, listed in variants_index.csv, and its own cube is the all-axes one,
    flux_cube_nd.bin; its top folder holds no flux_cube.bin."""
    import pandas as pd

    folder.mkdir(parents=True)
    for name in (GRID, ALPHA_04):
        for path in (GOLDEN_MODELS / name).glob("*.txt"):
            shutil.copy2(path, folder / path.name)
    regenerate_lookup_table(str(folder))
    assert sorted(set(pd.read_csv(folder / "lookup_table.csv", dtype=str)[" vtur"])) == ["2 km/s"]  # a ' ' and '/'
    if build:
        assert _build_flux_cube(folder).name == "variants_index.csv"
        assert fileio.is_all_axes(folder / ND) and not (folder / "flux_cube.bin").exists()
    return folder


def _golden_pair(t):
    """The golden Kurucz grids at [alpha/M] 0 and 0.4, side by side in the row's models folder."""
    for name in (GRID, ALPHA_04):
        shutil.copytree(GOLDEN_MODELS / name, t.tmp / "models" / name)
    return t.tmp / "models"


def _combine(models, output="combined"):
    from sed_tools.api import SED  # the API's, not the models' SED

    SED.combine([GRID, ALPHA_04], output=output, model_root=models, visualization=False)


def _collision_grid(model_dir):
    """Two Teff nodes x two alpha variants, in Jansky over 400-700 nm, cleaned: two real collisions."""
    model_dir.mkdir()
    for name, teff, alpha, flux_jy in (("a1.txt", 5000.0, 0.0, 100.0), ("a2.txt", 5000.0, 0.4, 300.0),
                                       ("b1.txt", 6000.0, 0.0, 400.0), ("b2.txt", 6000.0, 0.4, 600.0)):
        (model_dir / name).write_text(
            f"# source = synthetic\n# teff = {teff}\n# logg = 4.0\n# metallicity = 0.0\n# alpha = {alpha}\n"
            "# wavelength_unit = nm\n# flux in Jansky\n"
            + "".join(f"{w:.6f} {flux_jy:.8e}\n" for w in np.linspace(400.0, 700.0, 8)))
    clean_model_dir(str(model_dir))
    return model_dir


# ----------------------------------------------------------------------
# Reading flux_cube.bin: truncated header or body, trailing bytes
# ----------------------------------------------------------------------
@row
def truncated_header_raises_low_level(t):
    (t.tmp / "cube.bin").write_bytes(b"\x00" * 10)  # the header is 16 bytes (4 int32s)
    with pytest.raises(ValueError, match="truncated"):
        FluxCube.from_file(str(t.tmp / "cube.bin"))


@row
def a_3_axis_header_with_an_empty_axis_or_cut_short_axes_is_refused(t):
    lookup = t.tmp / "lookup_table.csv"
    lookup.write_text("#file_name,teff,logg,metallicity\na.txt,5000,4.0,0.0\n")
    empty = _raw_cube(t.tmp / "empty.bin", [], [4.0], [0.0], [4000.0, 5000.0])
    for read in (lambda: fileio.read_header(empty), lambda: spectra_not_in_cube(empty, lookup)):
        with pytest.raises(ValueError, match="the header gives dimensions 0, 1, 1, 2"):
            read()
    (t.tmp / "short.bin").write_bytes(_raw_cube(t.tmp / "whole.bin", [5000.0], [4.0], [0.0], [4e3, 5e3]).read_bytes()[:-8])
    with pytest.raises(ValueError, match="Flux cube axes truncated"):
        fileio.read_header(t.tmp / "short.bin")
    lookup.write_text("#file_name,teff,logg,metallicity\n")  # no rows: nothing to look for, so the cube is not read
    assert spectra_not_in_cube(empty, lookup) == ([], [])


@row
def truncated_body_raises_with_expected_and_found_counts(t):
    bad = _raw_cube(t.tmp / "cube.bin", [4000.0, 6000.0], [3.0], [0.0], [4000.0, 5000.0], body=[1.0, 2.0])
    with pytest.raises(ValueError) as excinfo:  # 2 x 1 x 1 x 2 = 4 values, 2 of them written
        FluxCube.from_file(str(bad))
    message = str(excinfo.value)
    assert "4" in message  # expected count
    assert "2" in message  # actual count found


@row
def trailing_bytes_emit_warning_but_do_not_raise(t):
    cube = affine_cube(t.tmp)
    with cube.path.open("ab") as fh:
        fh.write(b"\x00")
    fc = FluxCube.from_file(str(cube.path))  # does not raise
    np.testing.assert_allclose(fc.flux[0, 0, 0, :], cube.expected(cube.teff[0], cube.logg[0], cube.meta[0]),
                               rtol=1e-10)
    assert "trailing data" in t.capsys.readouterr().out.lower()


#: name: (the all-axes cube of the split Kurucz pair's bytes made corrupt, or as an earlier version wrote it; what
#: the ValueError says, or None). Its header: -1 at 0, FLUXCUBE at 4, version at 12, P = 4 at 16, the name width 5
#: at 20, the 9 counts from 24, the names from 60.
CORRUPT_HEADERS = {
    "a_corrupt_all_axes_header_is_refused_no_magic": (lambda b: b[:4] + b"NOTACUBE" + b[12:], "has no FLUXCUBE header"),
    "a_corrupt_all_axes_header_is_refused_unknown_version": (
        lambda b: b[:12] + struct.pack("<i", 4) + b[16:], "version 4 with 4 axes is not one this reads"),
    "a_corrupt_all_axes_header_is_refused_fewer_than_3_axes": (
        lambda b: b[:16] + struct.pack("<i", 2) + b[20:], "version 3 with 2 axes is not one this reads"),
    "a_corrupt_all_axes_header_is_refused_no_name_width": (
        lambda b: b[:20] + struct.pack("<i", 0) + b[24:], "truncated or gives an empty axis or name"),
    "a_corrupt_all_axes_header_is_refused_an_empty_axis": (
        lambda b: b[:24] + struct.pack("<i", 0) + b[28:], "truncated or gives an empty axis or name"),
    "a_corrupt_all_axes_header_is_refused_truncated": (lambda b: b[:40], "truncated or gives an empty axis or name"),
    "a_corrupt_all_axes_header_is_refused_wrong_size": (lambda b: b[:-8], r"bytes, but its all-axes header gives"),
    # Version 2 (24 Nov 2026): the flux in blocks of (wavelength, [M/H], log g, Teff); still read, to the same bits.
    "a_version_2_all_axes_cube_is_read": (lambda b: _as_version_2(b), None),
    # Version 1 (19-24 Nov 2026, named flux_cube.bin): version 2 with no name width, 32 bytes per name.
    "a_version_1_all_axes_cube_is_read": (lambda b: (lambda v2: v2[:12] + struct.pack("<2i", 1, 4) + v2[24:60]
                                                     + b"".join(v2[60 + 5 * k:65 + 5 * k].ljust(32) for k in range(4))
                                                     + v2[80:])(_as_version_2(b)), None),
}


def _as_version_2(b):
    """The version 3 all-axes cube ``b`` (P = 4) as version 2 stores it."""
    *n, nw = struct.unpack("<5i", b[24:44])
    head = len(b) - 8 * nw * int(np.prod(n))
    flux = np.frombuffer(b[head:], dtype="<f8").reshape(n[3], n[2], n[1], n[0], nw)
    return b[:12] + struct.pack("<i", 2) + b[16:head] + np.moveaxis(flux, -1, 1).tobytes()


def _corrupt_header(t, corrupt, message):
    grid = _kurucz_alpha(t.tmp / "K", build=True)
    (t.tmp / "bad.bin").write_bytes(corrupt((grid / ND).read_bytes()))
    if message is None:  # at nodes and between them, the same bits as version 3
        assert fileio.read_header(t.tmp / "bad.bin").names == ["teff", "logg", "meta", "alpha"]
        old, new = SEDModel("old", t.tmp / "bad.bin"), SEDModel("v3", grid / ND)
        for point in ((5750.0, 4.0, -0.5, 0.0), (6250.0, 4.5, 0.0, 0.4), (5900.0, 4.2, -0.3, 0.13)):
            assert np.array_equal(old(*point[:3], alpha=point[3]).flux, new(*point[:3], alpha=point[3]).flux)
        return
    with pytest.raises(ValueError, match=message):
        SEDModel("bad", t.tmp / "bad.bin")


@row
def a_fetch_or_rebuild_rewrites_a_version_1_or_2_all_axes_cube_as_version_3_to_the_same_bits(t):
    """Nill, 25 Nov 2026: the earlier layouts are rewritten on the next rebuild or fetch (ensure_all_axes_cube); the
    new file is written in full and then swapped in, and is the version 3 cube byte for byte."""
    from sed_tools.cube import variants

    grid = _kurucz_alpha(t.tmp / "K", build=True)
    v3 = (grid / ND).read_bytes()
    swaps = []

    def swap(src, dst):  # at the swap, the new file is whole and the old one still in place
        swaps.append((fileio.read_header(src).version, fileio.read_header(dst).version))
        return replace(src, dst)

    replace = variants.os.replace
    t.mp.setattr(variants.os, "replace", swap)
    for version in (2, 1):
        (grid / ND).write_bytes(CORRUPT_HEADERS[f"a_version_{version}_all_axes_cube_is_read"][0](v3))
        variants.ensure_all_axes_cube(str(grid))
        assert (grid / ND).read_bytes() == v3, f"version {version}"
    assert swaps == [(3, 2), (3, 1)] and not (grid / (ND + ".tmp")).exists()
    variants.ensure_all_axes_cube(str(grid))  # a version 3 cube is left as it is
    assert len(swaps) == 2


# ----------------------------------------------------------------------
# Building a cube: lookup values, spectra, the split strategy, the RAM probe
# ----------------------------------------------------------------------
#: name: (lookup rows, their columns, what the ValueError says); no cube is written.
UNUSABLE_LOOKUP = {
    # regenerate_lookup_table writes "nan" when a header lacks logg/[M/H] (blackbodies); every spectrum used to
    # be skipped and an all-zero cube written.
    "unusable_lookup_values_raise_and_write_no_cube_nan_logg_and_metallicity": (
        [("bb1.txt", 5000.0, "nan", "nan"), ("bb2.txt", 6000.0, "nan", "nan")], COLUMNS,
        r"logg = 'nan' for bb1\.txt is not a finite number"),
    "unusable_lookup_values_raise_and_write_no_cube_blank_teff": (
        [("a.txt", 5000.0, 4.0, 0.0), ("b.txt", "", 4.0, 0.0)], COLUMNS, r"teff = '' for b\.txt"),
    "unusable_lookup_values_raise_and_write_no_cube_missing_teff_column": (
        [("a.txt", 4.0, 0.0), ("b.txt", 4.5, 0.0)], ("file_name", "logg", "metallicity"), "has no Teff column"),
}


def _unusable_lookup(t, rows, columns, message):
    model = _write_grid(t.tmp / "grid", rows, columns)
    with pytest.raises(ValueError, match=message):
        pcf.precompute_flux_cube(str(model), str(model / "flux_cube.bin"))
    assert not (model / "flux_cube.bin").exists()


#: name: (/proc/meminfo's text, or None when there is none; sysconf's page count; the RAM measured; the warning's
#: words). Without psutil the RAM is MemAvailable, else half the physical RAM, else 2 GiB with a warning.
RAM = {
    "meminfo_is_read_when_psutil_is_missing_memavailable": (
        "MemTotal:  1000 kB\nMemAvailable:  512 kB\n", 1000, 512 * 1024, ()),
    "meminfo_is_read_when_psutil_is_missing_half_the_physical_ram_without_memavailable": (
        "MemTotal:  1000 kB\n", 1000, 4096 * 1000 // 2, ()),
    "ram_probe_failure_warns_and_assumes_2_gib": (None, -1, 2 * 1024**3, (
        "Could not measure available RAM", "psutil is not installed", "no_meminfo could not be read",
        "SC_PHYS_PAGES is -1")),
}


def _ram(t, meminfo, pages, available, warned):
    path = t.tmp / ("meminfo" if meminfo else "no_meminfo")
    if meminfo:
        path.write_text(meminfo)
    t.mp.setattr(_constants, "psutil", None)  # the golden venv has psutil
    t.mp.setattr(_constants, "_MEMINFO", str(path))
    t.mp.setattr(_constants.os, "sysconf", {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": pages}.__getitem__)
    with t.caplog.at_level(logging.WARNING, logger=_constants.__name__):
        assert _constants.available_memory_bytes() == available
    assert [w for w in warned if w not in t.caplog.text] == [] and bool(t.caplog.records) == bool(warned)


#: name: (the flux cube tool's search, what it says it was searching for)
SEARCHES = {
    "a_search_warns_when_a_directory_cannot_be_searched_for_vega_spectra": ("discover_vega_candidates", "Vega spectra"),
    "a_search_warns_when_a_directory_cannot_be_searched_for_flux_cubes": ("discover_flux_cube_files", "flux cubes"),
}


def _unsearchable(t, search, what):
    def unreadable(self, pattern):
        raise PermissionError(13, "Permission denied", str(self))

    t.mp.setattr(tool.Path, "rglob", unreadable)
    with t.caplog.at_level(logging.WARNING, logger=tool.__name__):
        assert getattr(tool, search)([t.tmp]) == []
    assert f"Could not finish searching {t.tmp.resolve()} for {what}" in t.caplog.text


@row
def missing_logg_and_metallicity_columns_still_read_as_zero(t):
    # Unchanged convention: MESA's bbody lookup has only file_name and teff.
    model = _build(_write_grid(t.tmp / "bbody", [("bb1.txt", 5000.0), ("bb2.txt", 6000.0)], ("file_name", "teff")))
    cube = FluxCube.from_file(str(model / "flux_cube.bin"))
    assert (list(cube.teff_grid), list(cube.logg_grid), list(cube.meta_grid)) == ([5000.0, 6000.0], [0.0], [0.0])
    assert np.all(cube.flux > 0)


@row
def missing_spectra_raise_listing_every_file(t):
    model = _simple_grid(t.tmp / "grid", missing=("b.txt", "d.txt"))
    with pytest.raises(FileNotFoundError, match="2 spectra listed") as excinfo:
        _build(model)
    assert "b.txt" in str(excinfo.value) and "d.txt" in str(excinfo.value)
    assert not (model / "flux_cube.bin").exists()


@row
def empty_spectrum_raises_and_leaves_no_cube_or_temp_file(t):
    model = _simple_grid(t.tmp / "grid")
    (model / "c.txt").write_text("# no data\n")
    t.mp.setattr(pcf, "_available_ram_bytes", lambda: 1)  # the disk-backed cube, with its temporary memmap
    with pytest.raises(ValueError, match="1 spectra hold no numeric data") as excinfo:
        _build(model)
    assert "c.txt" in str(excinfo.value)
    assert not (model / "flux_cube.bin").exists() and not (model / "flux_cube.bin.tmp.memmap").exists()


@row
def a_grid_without_rows_or_without_one_readable_spectrum_raises_and_writes_no_cube(t):
    model = _write_grid(t.tmp / "none", [])
    with pytest.raises(RuntimeError, match="No entries in lookup table"):
        _build(model)
    empty = _simple_grid(t.tmp / "empty")
    for name in "abcd":
        (empty / f"{name}.txt").write_text("# no data\n")
    with pytest.raises(RuntimeError, match="all sampled files empty"):
        _build(empty)
    assert not (model / "flux_cube.bin").exists() and not (empty / "flux_cube.bin").exists()


@row
def a_split_over_the_threshold_asks_first_at_a_terminal(t):
    # Nill chose to keep this question (_confirm_large_split): "a" builds nothing, "s" splits.
    model = _two_variant_grid(t.tmp / "Grid")
    t.mp.setattr(pcf, "SPLIT_THRESHOLD", 1)
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    answer(t.mp, "a")
    _build(model)
    assert "Aborted. No flux cube built." in t.capsys.readouterr().out and not list(model.glob("Grid_*"))
    for back in "0qb":  # leaving the question builds nothing either
        answer(t.mp, back)
        _build(model)
        assert "Aborted. No flux cube built." in t.capsys.readouterr().out and not list(model.glob("Grid_*"))
    prompts = answer(t.mp, "s")
    _build(model)
    assert prompts == ["[1-2, 0/q/b = back] > "]
    assert all((model / f"Grid_alpha_{a}" / "flux_cube.bin").is_file() for a in ("0p00", "0p40"))


@row
def a_split_grid_keeps_the_users_own_links_and_sub_folders_and_refuses_only_names_that_escape(t):
    # The rule for names from a listing (njm_mirror.inside, R9 S1) is about the name as written: where a user's own
    # link leads, or a sub-folder in a user's own lookup table, is the user's choice and keeps working.
    model = _build(_two_variant_grid(t.tmp / "models" / "Grid"))
    moved = (model / "Grid_alpha_0p40").rename(t.tmp / "another_disk")  # a variant moved away and linked back
    (model / "Grid_alpha_0p40").symlink_to(moved)
    assert SED(model_root=t.tmp / "models").available_grids() == ["Grid/Grid_alpha_0p00", "Grid/Grid_alpha_0p40"]
    assert fileio.read_header(variants.write_all_axes_cube(str(model))).all_axes

    nested = t.tmp / "Nested"  # spectra in a sub-folder of the grid, named so in its lookup table
    rows = [(f"sub/{name}", teff, 4.0, 0.0, alpha) for alpha in ("0.0", "0.4") for name, teff in
            ((f"a{alpha}.txt", 5000.0), (f"b{alpha}.txt", 6000.0))]
    (nested / "sub").mkdir(parents=True)
    _build(_write_grid(nested, rows, (*COLUMNS, "alpha")))
    link = nested / "Nested_alpha_0p40" / "sub" / "a0.4.txt"
    assert link.is_symlink() and link.resolve() == (nested / "sub" / "a0.4.txt").resolve()
    assert "Could not link" not in t.caplog.text

    for name in ("../a.txt", "sub/../../a.txt", str(t.tmp / "a.txt")):  # a name that escapes is still refused
        with pytest.raises(ValueError, match=re.escape(f"lookup_table.csv lists {name!r}")):
            variants._link_spectra(str(model / "Grid_alpha_0p00"), ["a0.txt", name])
    (model / "variants_index.csv").write_text("variant_name,alpha,n_spectra,path\nv,0.0,1,../another_disk\n")
    with pytest.raises(ValueError, match="variants_index.csv lists '../another_disk'"):
        SED(model_root=t.tmp / "models").available_grids()


@row
def a_split_over_the_threshold_without_a_terminal_exits_2_and_builds_nothing(t):
    # R5 4.7 (8 Dec 2026): the question raised RuntimeError without a terminal, so the command exited 1 where
    # docs/cli.md gives 2 for a question nobody can answer. It is asked like any other question now.
    model = _two_variant_grid(t.tmp / "Grid")
    t.mp.setattr(pcf, "SPLIT_THRESHOLD", 1)
    t.mp.setattr("sys.stdin", io.StringIO())
    t.mp.setitem(cli._COMMANDS, "rebuild", lambda args, parser: _build(model))
    assert run_cli(t.mp, "rebuild") == 2
    err = t.capsys.readouterr().err
    assert "sed-tools rebuild: error: it asked a question with no terminal attached" in err
    assert "2 extra-axis combinations exceed the auto-split threshold (1); no flux cube was built" in err
    assert 'set strategy = "filter" or "mean" under [on_collision] in mesa_config.toml' in err
    with pytest.raises(EOFError, match="exceed the auto-split threshold"):  # from Python, with stdin at its end
        _build(model)
    assert not list(model.glob("Grid_*"))


@row
def symlink_failure_warns_and_still_builds_the_subgrid_cube(t):
    model = _two_variant_grid(t.tmp / "Grid")

    def refuse(src, dst):
        raise OSError("symlinks not permitted")

    t.mp.setattr(pcf.os, "symlink", refuse)
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.cube.variants"):
        _build(model)
    messages = [r.getMessage() for r in t.caplog.records if r.levelno == logging.WARNING]
    assert any("Could not link 2 spectra" in m and "symlinks not permitted" in m for m in messages)
    assert all((model / f"Grid_alpha_{a}" / "flux_cube.bin").exists() for a in ("0p00", "0p40"))


@row
def other_lookup_table_file_is_not_used(t):
    # Until 0.6.0 any lookup_table*.csv was used, after a warning, when lookup_table.csv was missing.
    model = _simple_grid(t.tmp / "grid", lookup_name="lookup_table_full.csv")
    with pytest.raises(FileNotFoundError, match=r"lookup_table\.csv"):
        pcf.precompute_flux_cube(str(model), str(model / "flux_cube.bin"))
    assert not (model / "flux_cube.bin").exists()


@row
def list_variants_raises_on_a_truncated_flux_cube(t):
    # An unreadable cube header used to be logged at debug level and shown as n/a.
    model = _simple_grid(t.tmp / "grid")
    (model / "flux_cube.bin").write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="Flux cube header truncated"):
        mesa_export.list_variants(model)


@row
def list_variants_without_a_built_cube_shows_no_wavelengths(t):
    # Unchanged: a grid whose cube has not been built yet lists with n/a wavelengths.
    (variant,) = mesa_export.list_variants(_simple_grid(t.tmp / "grid"))
    assert variant.wavelength_n == 0 and np.isnan(variant.wavelength_min)
    # nor, in a grid without log g or [M/H] columns (a blackbody's), those ranges
    (bbody,) = mesa_export.list_variants(_write_grid(t.tmp / "bb", [("bb1.txt", 5000.0)], ("file_name", "teff")))
    assert (bbody.logg_n, bbody.meta_n) == (0, 0) and np.isnan(bbody.logg_min)
    mesa_export.print_variant_table([bbody])
    row_line = next(line for line in t.capsys.readouterr().out.splitlines() if line.startswith("[ 1]"))
    assert row_line.split()[-3:] == ["n/a", "n/a", "n/a"]


@row
def list_variants_of_an_unbuilt_grid_with_variants_says_to_rebuild(t):
    with pytest.raises(FileNotFoundError, match="No flux_cube.bin or variants_index.csv found in .*sed-tools rebuild"):
        mesa_export.list_variants(_two_variant_grid(t.tmp / "Grid"))


@row
def export_variant_raises_on_missing_spectra_before_writing(t):
    (variant,) = mesa_export.list_variants(_simple_grid(t.tmp / "grid", missing=("c.txt",)))
    with pytest.raises(FileNotFoundError, match="1 spectra of variant 'full_grid' are missing") as excinfo:
        mesa_export.export_variant(variant, t.tmp / "export")
    assert "c.txt" in str(excinfo.value)
    assert not (t.tmp / "export").exists()


def _mesa_exits(t, base, *replies, **kwargs):
    """mesa_prepare's menu over ``base``, answered with ``replies``: the message it exits with."""
    answer(t.mp, *replies)
    with pytest.raises(SystemExit) as excinfo:
        mesa_export.run_interactive(base_dir=str(base), **kwargs)
    return str(excinfo.value.code)


@row
def run_interactive_exits_non_zero_when_the_grid_has_no_lookup(t):
    (t.tmp / "Empty").mkdir()
    assert "lookup_table.csv" in _mesa_exits(t, t.tmp, model="Empty", output=str(t.tmp / "out"))


@row
def non_numeric_vega_zero_point_in_a_filter_file_raises(t):
    # It used to be skipped, so the magnitude silently came from the Vega spectrum instead.
    model = _build(_simple_grid(t.tmp / "grid"))
    sed = SEDModel(name="grid", flux_cube_path=model / "flux_cube.bin")(5500.0, 4.25, 0.0)
    band = str(_box_filter(t.tmp / "Band.dat", "# zp_vega = 3.6e-9 erg/s/cm2/A", ANGSTROM))
    with pytest.raises(ValueError, match=r"Filter 'Band': metadata zp_vega = '3.6e-9 erg/s/cm2/A' is not a number"):
        sed.photometry(band, system="Vega")  # a Vega spectrum, when given, wins and the header is not read (Q8)


@row
def a_given_vega_spectrum_wins_then_the_curves_header_then_its_properties_json(t):
    # The order of a Vega zero point (Nill, 24 Nov 2026, Q8): a supplied Vega spectrum; else the curve's header
    # zp_vega; else ZeroPointVega_flam in the properties.json beside it (NJM's); else an error. properties.json was
    # never read, and the header used to win over a supplied spectrum (review 24 Nov 2026, tests.md R3). Both
    # routes: EvaluatedSED.photometry and photometry._band_magnitude (the flux-cube tool's).
    from sed_tools.photometry import _band_magnitude, band_average_flux_lambda, load_filter_curve, load_spectrum

    model = _build(_simple_grid(t.tmp / "grid"))  # flat 1e-10
    sed = SEDModel(name="grid", flux_cube_path=model / "flux_cube.bin")(5500.0, 4.25, 0.0)
    (t.tmp / "set").mkdir()
    (t.tmp / "set" / "properties.json").write_text(json.dumps({"bands": {
        "Band": {"ZeroPointVega_flam": 4e-10}, "Bare": {"ZeroPointVega_flam": 4e-10}, "None": {"error": "no Vega"}}}))
    band = str(_box_filter(t.tmp / "set" / "Band.dat", "# zp_vega = 2e-10", ANGSTROM))
    _box_filter(t.tmp / "set" / "Bare.dat", ANGSTROM)
    _box_filter(t.tmp / "set" / "None.dat", ANGSTROM)
    vega = str(_box_filter(t.tmp / "vega.dat", ANGSTROM))  # a zero point of about 1

    def both(name, **given):
        path, spectrum = str(t.tmp / "set" / f"{name}.dat"), given.get("vega_spectrum")
        return (sed.photometry(path, system="Vega", **given)[name].magnitude,
                _band_magnitude(sed.wavelength, sed.flux, load_filter_curve(path), "Vega",
                                lambda: load_spectrum(spectrum), given_vega=spectrum is not None)[2])

    spectrum = load_spectrum(vega)
    zero = band_average_flux_lambda(spectrum.wavelength, spectrum.flux, load_filter_curve(band))
    assert both("Band", vega_spectrum=vega) == pytest.approx((-2.5 * math.log10(1e-10 / zero),) * 2)
    assert both("Band") == pytest.approx((-2.5 * math.log10(0.5),) * 2)
    assert both("Bare") == pytest.approx((-2.5 * math.log10(0.25),) * 2)
    with pytest.raises(ValueError, match="Filter 'None' states no Vega zero point"):
        sed.photometry(str(t.tmp / "set" / "None.dat"), system="Vega")


def _run_tool(tmp, mp, filters_dir):
    model = _build(_simple_grid(tmp / "grid"))
    mp.setattr("builtins.input", lambda *args: "")  # no distance scaling
    return tool.main(["--flux-cube", str(model / "flux_cube.bin"), "--teff", "5500", "--logg", "4.25",
                      "--metallicity", "0", "--filters", str(filters_dir), "--filter-system", "all",
                      "--photometric-system", "AB", "--plot", str(tmp / "sed.png")])


@row
def flux_cube_tool_exits_non_zero_when_a_filter_fails(t):
    # A failing filter used to print an error and the tool still exited 0.
    filters = t.tmp / "filters"
    filters.mkdir()
    _box_filter(filters / "Good.dat", ANGSTROM)
    (filters / "Dark.dat").write_text(f"{ANGSTROM}\n4000.0 0.0\n5000.0 0.0\n")
    assert _run_tool(t.tmp, t.mp, filters) == 1
    out = t.capsys.readouterr().out
    assert "Photometry failed for 1 filter(s):" in out
    assert "Dark: Filter transmission integrates to zero" in out
    assert "Good" in out and "mag=" in out


@row
def a_variants_grid_is_compared_variant_by_variant(t):
    folder = _kurucz_alpha(t.tmp / "a" / GRID, build=True)
    assert _flux_cube_shortfall(folder) is None
    assert _flux_cube_shortfall(copy_without_times(folder, t.tmp / "b" / GRID)) is None
    # One more spectrum, at a Teff no variant's cube has
    text = (KURUCZ / "Kurucz2003all_fid16515.txt").read_text().replace("# teff = 5750.0", "# teff = 6500.0")
    (folder / "Kurucz2003all_fid99999.txt").write_text(text)
    regenerate_lookup_table(str(folder))
    assert _flux_cube_shortfall(folder) == "does not include 1 of the 25 spectra beside it"


@row
def a_split_grid_is_checked_by_its_variants_not_by_a_top_level_copy(t):
    # NJM serves a split grid with a top-level flux_cube.bin, a copy of its default variant's. The check compared
    # that copy with every variant's rows, so Kurucz2003all "lacked" 476 of 8092 spectra and SED.fetch rebuilt it on
    # every call; and downloaded without the variant folders, Husfeld (the same nodes in every variant) passed.
    grid = _write_grid(t.tmp / "G", [("a0.txt", 5000.0, 4.0, 0.0, "0.0"), ("a4.txt", 5000.0, 4.0, 0.0, "0.4"),
                                     ("b4.txt", 6000.0, 4.0, 0.0, "0.4")], (*COLUMNS, "alpha"))
    _build(grid)
    shutil.copy2(grid / "G_alpha_0p00" / "flux_cube.bin", grid / "flux_cube.bin")
    assert _flux_cube_shortfall(grid) is None
    shutil.rmtree(grid / "G_alpha_0p00")
    assert _flux_cube_shortfall(grid).startswith("cannot be compared with the spectra beside it")


@row
def a_file_that_is_not_an_hdf5_bundle_cannot_be_compared(t):
    from sed_tools.api import _bundle_shortfall

    grid = _simple_grid(t.tmp / "G")
    (grid / "G.h5").write_bytes(b"not an HDF5 file")
    assert _bundle_shortfall(grid / "G.h5", grid).startswith("cannot be compared with the spectra beside it (")


@row
def a_grid_built_as_one_cube_after_a_split_keeps_the_split_folders_beside_it(t):
    # A rebuild that no longer split the grid left the earlier variants_index.csv, read as its cubes; it then
    # deleted the subgrids too. The index goes, and the subgrids and flux_cube_nd.bin stay (Nill, 24 Nov 2026).
    grid = _two_variant_grid(t.tmp / "G")
    _build(grid)
    split = {p: p.read_bytes() for p in [grid / ND, *grid.glob("*/flux_cube.bin")]}
    for name in ("a4.txt", "b4.txt"):
        (grid / name).unlink()
    _write_grid(grid, [("a0.txt", 5000.0, 4.0, 0.0, "0.0"), ("b0.txt", 6000.0, 4.0, 0.0, "0.0")], (*COLUMNS, "alpha"))
    _build(grid)
    assert [variant.label for variant in list_variants(grid)] == ["full_grid"] and _flux_cube_shortfall(grid) is None
    assert {p: p.read_bytes() for p in split} == split and not (grid / "variants_index.csv").exists()
    assert FluxCube.from_file(str(grid / "flux_cube.bin")).teff_grid.tolist() == [5000.0, 6000.0]


@row
def variants_are_told_apart_by_value_and_named_apart(t):
    # Variants were grouped by text and named by number with two decimals: alpha "0" and "0.0" were two variants
    # in one folder, the second overwriting the first (its 4000 K spectrum in no cube), as yhe 0.001 and 0.004 were.
    grid = _write_grid(t.tmp / "G", [("a.txt", 4000.0, 4.0, 0.0, "0", "0.001"),
                                     ("b.txt", 5000.0, 4.0, 0.0, "0.0", "0.001"),
                                     ("c.txt", 4000.0, 4.0, 0.0, "0.4", "0.004")], (*COLUMNS, "alpha", "yhe"))
    _build(grid)
    assert sorted(p.name for p in grid.iterdir() if p.is_dir()) == [
        "G_alpha_0p00_yhe_0p001", "G_alpha_0p40_yhe_0p004"]
    assert _flux_cube_shortfall(grid) is None
    # The filter strategy finds that variant by either spelling, whichever row comes first
    grid = _write_grid(t.tmp / "F", [("a.txt", 4000.0, 4.0, 0.0, "0.0"), ("b.txt", 5000.0, 4.0, 0.0, "0"),
                                     ("c.txt", 4000.0, 4.0, 0.0, "0.4")], (*COLUMNS, "alpha"))
    _build(grid, override_dict={"on_collision": {"strategy": "filter", "filter": {"alpha": "0"}}})
    assert FluxCube.from_file(str(grid / "flux_cube.bin")).teff_grid.tolist() == [4000.0, 5000.0]
    # Text values that differ only in punctuation would share a folder: refused before anything is written
    grid = _write_grid(t.tmp / "P", [("a.txt", 4000.0, 4.0, 0.0, "h-rich"), ("b.txt", 4000.0, 4.0, 0.0, "h_rich")],
                       (*COLUMNS, "atm"))
    with pytest.raises(ValueError, match="would share the subgrid folder.* P_atm_h_rich; no flux cube was written"):
        _build(grid)
    assert not [p for p in grid.iterdir() if p.is_dir() or p.suffix == ".bin"]


@row
def a_parameter_column_under_any_name_lookup_accepts_is_no_extra_axis(t):
    # A Teff column named temperature, or an [M/H] column named Z/Zo, was read as that axis and also split on: one
    # subgrid per Teff. lookup's find_*_column accept these names; the extra-axis list did not.
    grid = _write_grid(t.tmp / "G", [("a.txt", 4000.0, 4.0, 0.0), ("b.txt", 5000.0, 4.0, 0.02),
                                     ("c.txt", 6000.0, 4.5, 0.02)], ("file_name", "temperature", "logg", "Z/Zo"))
    _build(grid)
    assert (grid / "flux_cube.bin").is_file() and not (grid / "variants_index.csv").exists()


@row
def a_split_grid_opens_by_its_all_axes_cube_and_refuses_a_flux_cube_bin_at_its_top(t):
    # A rebuild that split a grid left the cube of an earlier single build at the top, which MESA pointed at the
    # grid's folder read, and SED.local and SED().model() used. Then (19-24 Nov 2026) the all-axes cube was written
    # there as flux_cube.bin, which MESA 25.12.1 spins on. The split now writes flux_cube_nd.bin, which they open; a
    # flux_cube.bin left at the top is kept (Nill, 24 Nov 2026) and refused, and a split without flux_cube_nd.bin
    # names its variants.
    from sed_tools.api import SED as API

    grid = _write_grid(t.tmp / "G", [("a0.txt", 5000.0, 4.0, 0.0, "0.0"), ("b0.txt", 6000.0, 4.0, 0.0, "0.0")],
                       (*COLUMNS, "alpha"))
    _build(grid)
    single = (grid / "flux_cube.bin").read_bytes()
    _two_variant_grid(grid)
    _build(grid)
    assert fileio.is_all_axes(grid / ND) and (grid / "flux_cube.bin").read_bytes() == single
    variants = "G is split into variants.*G/G_alpha_0p00, G/G_alpha_0p40, or "
    loads = (lambda: API.local("G", model_root=t.tmp), lambda: SED(model_root=t.tmp).model("G"))
    for load in loads:
        with pytest.raises(FileNotFoundError, match=variants + f"remove or rename {grid / 'flux_cube.bin'}, which is "
                                                               "not its cube$"):
            load()
    (grid / "flux_cube.bin").rename(t.tmp / "single.bin")
    for load in (lambda: API.local("G", model_root=t.tmp).model(), lambda: SED(model_root=t.tmp).model("G")):
        assert list(load().extra_axes) == ["alpha"] and load().flux_cube_path == grid / ND
    (grid / ND).rename(t.tmp / "nd.bin")
    # no all-axes cube: alone, or beside a 3-axis copy of a variant (NJM's until 19 Nov) or the all-axes cube under
    # its old name
    for top, more in ((None, ""), (grid / "G_alpha_0p00" / "flux_cube.bin", "remove or rename .* and "),
                      (t.tmp / "nd.bin", "remove or rename .* and ")):
        if top:
            shutil.copy2(top, grid / "flux_cube.bin")
        for load in loads:
            with pytest.raises(FileNotFoundError, match=variants + more + "rebuild G to get its all-axes cube$"):
                load()
    assert API.local("G/G_alpha_0p40", model_root=t.tmp).model().flux_cube_path.is_file()
    _build_flux_cube(grid)  # the rebuild writes flux_cube_nd.bin and leaves the flux_cube.bin there as it is
    assert (grid / ND).read_bytes() == (t.tmp / "nd.bin").read_bytes()
    assert (grid / "flux_cube.bin").read_bytes() == (t.tmp / "nd.bin").read_bytes()


@row
def the_all_axes_cube_equals_each_variant_cube_at_that_variants_nodes(t):
    # D1, D4: the golden Kurucz pair split by alpha; lh and vtur are constant, so they are no axes. Each variant's
    # spectra are stored unchanged in the all-axes cube, and evaluated at its nodes the two agree exactly. Version 3
    # stores each node's spectrum whole, at node ((alpha * n_meta + meta) * n_logg + logg) * n_teff + teff.
    from sed_tools.cube.variants import _variant_rows

    folder = _kurucz_alpha(t.tmp / "K", build=True)
    header = fileio.read_header(folder / ND)
    assert header.names == ["teff", "logg", "meta", "alpha"] and header.labels == {}
    (nt, nl, nm, _), nw = map(len, header.axes), len(header.wavelengths)
    model = SEDModel("K", folder / ND)
    for row in _variant_rows(folder / "variants_index.csv")[1]:
        variant = FluxCube.from_file(str(folder / row["path"] / "flux_cube.bin"))
        a = list(header.axes[3]).index(float(row["alpha"]))
        for i, teff in enumerate(variant.teff_grid):
            for j, logg in enumerate(variant.logg_grid):
                for k, meta in enumerate(variant.meta_grid):
                    it, il, im = (int(np.searchsorted(axis, v)) for axis, v in zip(header.axes, (teff, logg, meta)))
                    node = ((a * nm + im) * nl + il) * nt + it
                    stored = np.fromfile(folder / ND, dtype="<f8", count=nw, offset=header.offset + 8 * node * nw)
                    assert np.array_equal(stored, variant.flux[i, j, k])
                    assert np.array_equal(model(teff, logg, meta, alpha=float(row["alpha"])).flux,
                                          variant.interpolate_spectrum(teff, logg, meta)[1])


@row
def the_all_axes_cube_holds_text_axes_as_labels_and_zeros_where_no_variant_is(t):
    # D2, D3: atm is text (matched exactly, ignoring case), lh constant (no axis); (alpha 0.4, MS) has no variant,
    # so its block is zero in the file, and a star on it gets no value (NaN; Nill, 9 Dec 2026).
    grid = _write_grid(t.tmp / "G", [(f"{alpha}{atm}{teff}.txt", teff, 4.0, 0.0, alpha, atm, 1.25)
                                     for alpha, atm in (("0.0", "ap"), ("0.0", "MS"), ("0.4", "ap"))
                                     for teff in (5000.0, 6000.0)], (*COLUMNS, "alpha", "atm", "lh"))
    _build(grid)
    model = SEDModel("G", grid / ND)
    assert model.extra_axes["atm"] == ["ap", "MS"] and model.extra_axes["alpha"].tolist() == [0.0, 0.4]
    header = fileio.read_header(grid / ND)
    stored = np.fromfile(grid / ND, dtype="<f8", offset=header.offset).reshape(header.shape)
    assert header.labels == {4: ["ap", "MS"]} and not stored[1, 1].any() and stored[0].all() and stored[1, 0].all()
    assert np.isnan(model(5000, 4.0, 0.0, alpha=0.4, atm="ms").flux).all()
    assert model(5000, 4.0, 0.0, alpha=0.4, ATM="AP").flux.all()
    with pytest.raises(ValueError, match="Requested value nan is outside interpolation range"):
        model(float("nan"), 4.0, 0.0, alpha=0.4, atm="ap")  # NaN passes the clamp, as for a 3-axis cube
    with pytest.raises(ValueError, match="atm='xx' is not one of atm's values: ap, MS"):
        model(5000, 4.0, 0.0, alpha=0.0, atm="xx")
    with pytest.raises(ValueError, match=r"extra axes, by keyword: alpha \(0 to 0.4\); atm \(ap, MS\)"):
        model(5000, 4.0, 0.0, alpha=0.0)


@row
def the_all_axes_cube_interpolates_every_numeric_axis_as_the_3_axis_cube_does(t):
    # D3: cubic Hermite on every axis, FluxCube's; beyond an axis the value is clamped, as for Teff. D2: the node
    # (6000 K, alpha 0.3) is empty, and a star whose Hermite would use it follows the rule for empty grid points on
    # the extra axis as on Teff (Nill, 9 Dec 2026): the linear value of its cell's filled corners, or NaN where
    # they carry less than half of the weight. It was blended in as zero.
    rng = np.random.default_rng(0)
    nodes = [(teff, alpha) for teff in (4000.0, 5000.0, 6000.0, 7000.0, 8000.0) for alpha in ("0.0", "0.1", "0.3", "0.6")
             if (teff, alpha) != (6000.0, "0.3")]
    grid = _write_grid(t.tmp / "G", [(f"s{i}.txt", teff, 4.0, 0.0, alpha) for i, (teff, alpha) in enumerate(nodes)],
                       (*COLUMNS, "alpha"))
    for i in range(len(nodes)):
        wl = np.linspace(1000.0, 1e4, 20)
        np.savetxt(grid / f"s{i}.txt", np.column_stack([wl, rng.uniform(1, 2) * 1e-10 * (1 + wl / 1e4)]))
    _build(grid)
    header = fileio.read_header(grid / ND)
    stored = np.fromfile(grid / ND, dtype="<f8", offset=header.offset).reshape(header.shape)
    assert not stored[2, 0, 0, 2].any()  # alpha 0.3, Teff 6000
    model, hermite = SEDModel("G", grid / ND), FluxCube(*header.axes[:3], header.wavelengths, None)
    by_node = stored.transpose(3, 2, 1, 0, 4)[:, 0, 0]  # (Teff, alpha, wavelength)
    for point in ((5000.0, 4.0, 0.0, 0.2), (7000.0, 4.0, 0.0, 0.05), (8000.0, 4.0, 0.0, 0.6)):  # Hermite in alpha
        expected = stored.transpose(3, 2, 1, 0, 4)
        for axis, x in zip(header.axes, point):
            expected = hermite._hermite_interp_axis(expected, axis, x, axis=0)
        np.testing.assert_allclose(model(*point[:3], alpha=point[3]).flux, expected, rtol=1e-12, atol=0)
    # the cell of (5500 K, 0.2) is 5000 and 6000 K by alpha 0.1 and 0.3: three filled corners of equal weight
    np.testing.assert_allclose(model(5500.0, 4.0, 0.0, alpha=0.2).flux,
                               (by_node[1, 1] + by_node[1, 2] + by_node[2, 1]) / 3, rtol=1e-12, atol=0)
    # only the wider stencil of (7500 K, 0.05) reaches the empty node: linear over its cell's four corners
    np.testing.assert_allclose(model(7500.0, 4.0, 0.0, alpha=0.05).flux, by_node[3:5, 0:2].mean(axis=(0, 1)),
                               rtol=1e-12, atol=0)
    for teff, alpha in ((6000.0, 0.3), (5900.0, 0.28), (6400.0, 0.3)):  # on it; it carries 0.81 and 0.6 of the weight
        assert np.isnan(model(teff, 4.0, 0.0, alpha=alpha).flux).all(), (teff, alpha)
    assert np.array_equal(model(9000, 4.0, 0.0, alpha=0.9).flux, model(8000, 4.0, 0.0, alpha=0.6).flux)


@row
def three_axis_readers_leave_the_all_axes_cube_alone(t):
    # No reader of flux_cube.bin meets the all-axes cube (flux_cube_nd.bin): it reads it (its Teff, log g, [M/H] and
    # wavelength axes), refuses it as a 3-axis cube, or, under the name an earlier version gave it, skips it; MESA's
    # inlist paths still name the variants, and the band sampling report lists each variant's cube once.
    from sed_tools.cube.model import _read_flux_cube_header
    from sed_tools.grids.coverage import grid_wavelength_axes
    from sed_tools.mesa_inlist import mesa_inlist_lines
    from sed_tools.ml.common import training_libraries

    folder = _kurucz_alpha(t.tmp / "models" / "K", build=True)
    top = folder / ND
    variants = [folder / f"K_alpha_{alpha}_lh_1p25_vtur_2_km_s" for alpha in ("0p00", "0p40")]
    assert list(grid_wavelength_axes(folder)) == [f"{v.name}/flux_cube.bin" for v in variants]
    for read in (lambda: FluxCube.from_file(str(top)), lambda: fileio.load(top),
                 lambda: spectra_not_in_cube(top, folder / "lookup_table.csv"),
                 lambda: densify_grid(str(top), str(t.tmp / "dense.bin"), teff_spacing=125.0)):
        with pytest.raises(ValueError, match="is the all-axes flux cube of a split grid, not a 3-axis"):
            read()
    shutil.copy2(top, folder / "flux_cube.bin")  # as an install of 19-24 Nov 2026 holds it
    found = tool.discover_flux_cube_files([folder])  # also searches the working directory
    assert (folder / "flux_cube.bin").resolve() not in found and all(v.resolve() / "flux_cube.bin" in found
                                                                     for v in variants)
    # the ML train menus offer each variant, as the API names it (they offered no split grid)
    assert [library["name"] for library in training_libraries(str(t.tmp / "models"))] == [f"K/{v.name}" for v in variants]
    assert fileio.load_axes(top)[0].tolist() == _read_flux_cube_header(top)["teff"].tolist() == [5750.0, 6000.0, 6250.0]
    assert SED(model_root=t.tmp / "models").available_grids() == [f"K/{v.name}" for v in variants]
    assert mesa_inlist_lines(folder) == [f"stellar_atm = '{v}'" for v in variants]


#: name: (the extra-axis columns, each variant's values in them, the text axes' labels {axis number: labels}). Each
#: variant's spectra differ from every other's, and the all-axes cube evaluated at a variant's nodes is that
#: variant's own cube there: blocks in their order with two extra axes, a column of numbers and text or with nan a
#: text axis, and names and labels of any length.
EXTRA_AXES = {
    "the_all_axes_cube_puts_each_variant_at_its_values_on_two_extra_axes": (
        ("alpha", "yhe"), [(a, y) for a in ("0.0", "0.4") for y in ("0.1", "0.2", "0.3")], {}),
    "a_column_of_numbers_and_text_is_a_text_axis": (("x",), [("0.5",), ("h-rich",)], {3: ["0.5", "h-rich"]}),
    "a_column_of_text_and_numbers_is_a_text_axis": (("x",), [("solar",), ("0.4",)], {3: ["0.4", "solar"]}),
    "a_column_with_nan_is_a_text_axis": (("x",), [("0.0",), ("nan",)], {3: ["0.0", "nan"]}),
    "names_and_labels_over_32_bytes_are_kept": (
        ("alpha_enhancement_relative_to_solar", "atmosphere"),
        [("0.0", "plane_parallel_local_thermodynamic_equilibrium"), ("0.4", "spherical")],
        {4: ["plane_parallel_local_thermodynamic_equilibrium", "spherical"]}),
}


def _extra_axes(t, columns, values, labels):
    rows = [(f"s{i}_{teff:.0f}.txt", teff, 4.0, 0.0, *v) for i, v in enumerate(values) for teff in (5000.0, 6000.0)]
    grid = _write_grid(t.tmp / "G", rows, (*COLUMNS, *columns))
    wl = np.linspace(1000.0, 1e4, 20)
    for k, row in enumerate(rows):
        np.savetxt(grid / row[0], np.column_stack([wl, 1e-10 * (1 + k) * (1 + (k % 3) * wl / 1e4)]))
    _build(grid)
    header = fileio.read_header(grid / ND)
    assert header.names == ["teff", "logg", "meta", *columns] and header.labels == labels
    model = SEDModel("G", grid / ND)
    for k, row in enumerate(rows):
        own = np.interp(wl, *np.loadtxt(grid / row[0], unpack=True))
        given = {col: (value if 3 + c in labels else float(value))
                 for c, (col, value) in enumerate(zip(columns, row[4:]))}
        np.testing.assert_allclose(model(row[1], 4.0, 0.0, **given).flux, own, rtol=1e-12, err_msg=row[0])


@row
def the_3_axis_cube_puts_each_spectrum_where_mesa_reads_it(t):
    # Read as MESA's colors module reads flux_cube.bin, not through fileio: four integers, the Teff, log g, [M/H] and
    # wavelength axes, then the flux with Teff varying fastest, then log g, [M/H] and wavelength. A writer that
    # swapped log g and [M/H] in the flux passed every row but golden, which CI does not run (review 24 Nov 2026).
    nodes = [(te, lg, mh) for te in (5000.0, 6000.0, 7000.0) for lg in (4.0, 4.5) for mh in (-1.0, 0.0, 0.5)]
    folder = _write_grid(t.tmp / "g", [(f"s{i}.txt", *node) for i, node in enumerate(nodes)])
    for i in range(len(nodes)):  # a flat spectrum of its own height
        (folder / f"s{i}.txt").write_text("".join(f"{w:.1f} {i + 1:.6e}\n" for w in np.linspace(1000.0, 1e4, 20)))
    raw = (_build(folder) / "flux_cube.bin").read_bytes()
    nt, nl, nm, nw = struct.unpack("<4i", raw[:16])
    values = np.frombuffer(raw[16:], dtype="<f8")
    teff, logg, meta, _ = np.split(values[:nt + nl + nm + nw], np.cumsum([nt, nl, nm]))
    flux = values[nt + nl + nm + nw:]
    assert (nt, nl, nm, nw, flux.size) == (3, 2, 3, 20, 3 * 2 * 3 * 20)
    for i, (te, lg, mh) in enumerate(nodes):
        it, il, im = (int(np.flatnonzero(axis == v)[0]) for axis, v in ((teff, te), (logg, lg), (meta, mh)))
        assert np.allclose(flux[it + nt * (il + nl * (im + nm * np.arange(nw)))], i + 1, rtol=1e-12)


@row
def an_inlist_path_with_an_apostrophe_is_doubled(t):
    # MESA's namelist read failed on stellar_atm = '/x/O'Brien/...' (review 24 Nov 2026, code.md B2).
    from sed_tools.mesa_inlist import mesa_inlist_lines

    grid = _simple_grid(t.tmp / "O'Brien grids" / "G")
    assert mesa_inlist_lines(grid) == [f"stellar_atm = '{t.tmp}/O''Brien grids/G'"]


@row
def variant_cubes_on_different_wavelengths_get_no_all_axes_cube(t):
    from sed_tools.cube.variants import write_all_axes_cube

    grid = _build(_two_variant_grid(t.tmp / "G"))
    before = (grid / ND).read_bytes()
    # Written a part of the wavelengths at a time (one wavelength, then a few, where a grid this small takes one
    # part): each part lands at its own wavelengths, to the same bytes (review 8 Dec 2026, tests C3).
    for part_bytes in (1, 100):
        write_all_axes_cube(str(grid), part_bytes=part_bytes)
        assert (grid / ND).read_bytes() == before, f"the all-axes cube written in parts of {part_bytes} bytes"
    _small_cube(grid / "G_alpha_0p40" / "flux_cube.bin")
    with pytest.raises(ValueError, match="have different wavelengths.*rebuild the grid"):
        write_all_axes_cube(str(grid))
    assert (grid / ND).read_bytes() == before and not (grid / f"{ND}.tmp").exists()


@row
def an_all_axes_cube_where_a_variants_cube_should_be_gets_no_all_axes_cube(t):
    from sed_tools.cube.variants import write_all_axes_cube

    grid = _build(_two_variant_grid(t.tmp / "G"))
    before = (grid / ND).read_bytes()
    shutil.copy2(grid / ND, grid / "G_alpha_0p40" / "flux_cube.bin")
    with pytest.raises(ValueError, match="G_alpha_0p40/flux_cube.bin is an all-axes cube, not a variant's"):
        write_all_axes_cube(str(grid))
    assert (grid / ND).read_bytes() == before


@row
def a_split_grid_from_njm_comes_with_its_variant_folders_and_is_not_rebuilt(t):
    # NJM serves Kurucz2003all and Husfeld split, each variant's folder with its cube and lookup table, but the client
    # took only the top-level files (and NJM's top-level copy of a variant's cube): SED.fetch rebuilt the grid, and
    # sed-tools grids rebuilt it on every download. Neither NJM's top flux_cube.bin (a variant's copy until 19 Nov,
    # then the all-axes cube) nor its flux_cube_nd.bin is taken: the all-axes cube is built here, once, and a
    # flux_cube.bin an earlier install left at the top is moved aside. SED.fetch returns the grid, callable.
    from sed_tools.api import SED as API
    from sed_tools.cube import build, variants
    from support import GridServer, run_cli

    root = t.tmp / "njm"
    served = _kurucz_alpha(root / "stellar_models" / GRID, build=True)
    variant = f"{GRID}_alpha_0p00_lh_1p25_vtur_2_km_s"
    shutil.copy2(served / variant / "flux_cube.bin", served / "flux_cube.bin")
    (root / "index.json").write_text('{"models": ["%s"]}' % GRID)
    server = GridServer(root)
    t.mp.setattr("sed_tools.grids.njm.requests.Session", server)
    builds, written = [], []
    t.mp.setattr(build, "precompute_flux_cube", lambda *args, **kwargs: builds.append(args))
    t.mp.setattr(variants, "write_all_axes_cube", lambda d, *a, real=variants.write_all_axes_cube: written.append(d)
                 or real(d, *a))
    sed = API.fetch(GRID, source="njm", model_root=t.tmp / "api")
    printed = [t.capsys.readouterr().out]
    (t.tmp / "cli" / GRID).mkdir(parents=True)
    (t.tmp / "cli" / GRID / "flux_cube.bin").write_bytes((served / ND).read_bytes())  # as 19-24 Nov left it
    assert run_cli(t.mp, "grids", "--source", "njm", "--grids", GRID, "--base", str(t.tmp / "cli")) == 0
    printed.append(t.capsys.readouterr().out)
    assert not [key for key in server.calls if key.endswith((f"{GRID}/flux_cube.bin", f"{GRID}/{ND}"))]
    for folder, out in zip((t.tmp / "api" / GRID, t.tmp / "cli" / GRID), printed):
        # Each route says the MESA colors inlist line of each variant: MESA cannot read the grid's own folder.
        assert ("The MESA colors inlist path for this is:\n" + "".join(
            f"    stellar_atm = '{folder / f'{GRID}_alpha_{alpha}_lh_1p25_vtur_2_km_s'}'\n" for alpha in ("0p00", "0p40"))
            + "  (one line per variant: MESA reads one, so use one of these 2; variants_index.csv lists them)\n") in out
        assert (folder / ND).read_bytes() == (served / ND).read_bytes()
        assert (folder / "flux_cube.bin").exists() == (folder.parent.name == "cli")
        assert _flux_cube_shortfall(folder) is None
        assert (folder / variant / "flux_cube.bin").read_bytes() == (served / variant / "flux_cube.bin").read_bytes()
        assert [v.label for v in list_variants(folder)] == ["alpha_0", "alpha_0.4"]
    # The cli folder's earlier flux_cube.bin is kept (Nill, 24 Nov 2026), and the grid's loaders refuse it
    assert (t.tmp / "cli" / GRID / "flux_cube.bin").read_bytes() == (served / ND).read_bytes()
    with pytest.raises(FileNotFoundError, match=rf"_km_s, or remove or rename {t.tmp / 'cli' / GRID / 'flux_cube.bin'}"
                                                r", which is not its cube$"):
        API.local(GRID, model_root=t.tmp / "cli")
    own = FluxCube.from_file(str(served / variant / "flux_cube.bin"))
    node = (own.teff_grid[0], own.logg_grid[0], own.meta_grid[0])
    assert np.array_equal(sed(*node, alpha=0.0).flux, own.interpolate_spectrum(*node)[1])
    API.fetch(GRID, source="njm", model_root=t.tmp / "api")  # complete: its all-axes cube is not written again
    assert builds == [] and written == [str(t.tmp / "api" / GRID), str(t.tmp / "cli" / GRID)]
    # A cut re-fetch of a split grid an earlier version installed (its all-axes cube only as flux_cube.bin) writes
    # flux_cube_nd.bin and leaves flux_cube.bin as it is, so the loaders still refuse the grid
    (t.tmp / "api" / GRID / ND).rename(t.tmp / "api" / GRID / "flux_cube.bin")
    (t.tmp / "cli" / GRID / ND).rename(t.tmp / "cli_nd.bin")  # its flux_cube.bin is already there
    with pytest.raises(FileNotFoundError, match="remove or rename"):
        API.fetch(GRID, source="njm", model_root=t.tmp / "api", teff_min=5700, teff_max=6300)
    assert run_cli(t.mp, "grids", "--source", "njm", "--grids", GRID, "--teff", "5700", "6300",
                   "--base", str(t.tmp / "cli")) == 0
    assert written[2:] == [str(t.tmp / "api" / GRID), str(t.tmp / "cli" / GRID)] and builds == []
    for folder in (t.tmp / "api" / GRID, t.tmp / "cli" / GRID):
        assert (folder / ND).read_bytes() == (folder / "flux_cube.bin").read_bytes() == (served / ND).read_bytes()


@row
def a_spectrum_zero_at_every_sampled_wavelength_is_still_found(t):
    """A spectrum covering only part of the cube's wavelengths is zero elsewhere (resample_to_grid)."""
    flux = np.zeros((3, 1, 1, 20))  # the sampled wavelength planes are 2, 4, 6, 8, 11, 13, 15, 17
    flux[0, 0, 0] = 1.0  # covers every wavelength
    flux[1, 0, 0, [0, 19]] = 1.0  # only at wavelengths no sampled plane has
    write_flux_cube(t.tmp / "flux_cube.bin", [5000.0, 6000.0, 7000.0], [4.0], [0.0], np.linspace(1e3, 2e4, 20), flux)
    (t.tmp / "lookup_table.csv").write_text(
        "#file_name,teff,logg,metallicity\na.txt,5000,4.0,0.0\nb.txt,6000,4.0,0.0\nc.txt,7000,4.0,0.0\n")
    names, missing = spectra_not_in_cube(t.tmp / "flux_cube.bin", t.tmp / "lookup_table.csv")
    assert names == ["a.txt", "b.txt", "c.txt"] and missing == ["c.txt"]  # 7000 K: zero throughout


@row
def the_densifier_line_fits_80_columns(t):
    write_flux_cube(t.tmp / "src.bin", [4000.0, 8000.0], [4.0], [0.0], np.linspace(3000.0, 9000.0, 7),
                    np.ones((2, 1, 1, 7)))
    densify_grid(str(t.tmp / "src.bin"), str(t.tmp / "dense.bin"), teff_spacing=1000.0)
    lines = t.capsys.readouterr().out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("Generating"))
    assert lines[at:at + 2] == ["Generating 3 synthetic Teff points (0 by ML, 3 blackbody)",
                                "  in 1 wavelength block(s)..."]


@row
def an_ml_extended_grid_with_different_wavelength_ends_is_one_cube(t):
    # Each row's wl_max differs, so these columns used to split the grid into one "variant" per spectrum, with no
    # flux_cube.bin in the grid itself.
    grid = t.tmp / "Kurucz_extended"
    grid.mkdir()
    rows = []
    for i, (teff, logg) in enumerate([(5000.0, 4.0), (6000.0, 4.0), (5000.0, 4.5), (6000.0, 4.5)]):
        wl_max = 20000.0 + 5000.0 * i
        (grid / f"s{i}.txt").write_text("".join(f"{w:.1f} {1e-10:.6e}\n" for w in np.linspace(1000.0, wl_max, 30)))
        rows.append(f"s{i}.txt,{teff},{logg},0.0,True,1000.0,{wl_max}")
    (grid / "lookup_table.csv").write_text(
        "#file_name,teff,logg,metallicity,extended_by_ml,wl_min,wl_max\n" + "\n".join(rows) + "\n")
    pcf.precompute_flux_cube(str(grid), str(grid / "flux_cube.bin"))
    assert (grid / "flux_cube.bin").is_file()
    assert not (grid / "variants_index.csv").exists()
    assert not [p for p in grid.iterdir() if p.is_dir()]
    assert "No extra axes detected" in t.capsys.readouterr().out
    # A file column under another name (the first column is taken) gave one subgrid per spectrum until 0.6.0
    (grid / "lookup_table.csv").write_text((grid / "lookup_table.csv").read_text().replace("#file_name,", "#spectrum,"))
    pcf.precompute_flux_cube(str(grid), str(grid / "flux_cube.bin"))
    assert not [p for p in grid.iterdir() if p.is_dir()] and "No extra axes detected" in t.capsys.readouterr().out


# ----------------------------------------------------------------------
# Combining grids: stop on spectra that cannot be read or placed
# ----------------------------------------------------------------------
#: name: the grid whose lookup table lists a spectrum that is not there. Its normalisation factor used to be 1
#: (alpha_04), or its node was left empty for nearest-neighbour filling (Kurucz), silently.
COMBINE_MISSING = {"combine_stops_on_a_missing_spectrum_kurucz2003all": GRID,
                   "combine_stops_on_a_missing_spectrum_kurucz2003all_alpha_04": ALPHA_04}


def _combine_missing(t, grid):
    models = _golden_pair(t)
    with open(models / grid / "lookup_table.csv", "a") as fh:
        fh.write("missing.txt,0,999.9,2,1.25,4.0,0.0,999.9,999.9,999.9,9000.0,999.9,2,999.9\n")
    with pytest.raises(ValueError, match=r"No such file or directory: '.*missing\.txt'"):
        _combine(models)
    assert not (models / "combined").exists()


@row
def combine_stops_on_a_row_without_parameters(t):
    # A NaN Teff used to land on grid node [0, ...] and overwrite it.
    models = _golden_pair(t)
    with open(models / GRID / "lookup_table.csv", "a") as fh:
        fh.write("Kurucz2003all_fid16515.txt,0,999.9,2,1.25,4.0,-0.5,999.9,999.9,999.9,,999.9,2,999.9\n")
    with pytest.raises(ValueError, match=r"non-finite parameters \(teff=nan"):
        _combine(models)


@row
def combine_raises_after_writing_when_a_copy_fails(t):
    # Copy failures used to be printed and the run reported success.
    import sed_tools.cube.combine as csa

    models = _golden_pair(t)
    real_copy = shutil.copy2

    def flaky_copy(src, dst):
        if src.endswith("Kurucz2003all_fid16516.txt"):
            raise PermissionError(13, "Permission denied", src)
        return real_copy(src, dst)

    t.mp.setattr(csa.shutil, "copy2", flaky_copy)
    with pytest.raises(OSError, match=r"(?s)Could not copy 1 spectra.*fid16516"):
        _combine(models)
    assert (models / "combined" / "lookup_table.csv").exists()


def _planck_grid(t, name, nodes, scale=1.0, columns=("teff", "logg", "metallicity"), wl=None):
    """A grid of pi*B_lambda spectra, ``scale`` times their own flux in the files, at ``nodes``: one tuple of values per
    spectrum, for the lookup ``columns`` (Teff first), at the wavelengths ``wl`` (1000 Å to 30 µm by default)."""
    folder = t.tmp / "models" / name
    folder.mkdir(parents=True)
    wl = np.geomspace(1000.0, 3.0e5, 2000) if wl is None else wl
    rows = ["#file_name," + ",".join(columns)]
    for i, values in enumerate(nodes):
        np.savetxt(folder / f"s{i}.txt", np.column_stack([wl, scale * _constants.planck_flam(wl, values[0])]))
        rows.append(f"s{i}.txt," + ",".join(str(v) for v in values))
    (folder / "lookup_table.csv").write_text("\n".join(rows) + "\n")


def _combined_cubes(t, grids):
    """Combine ``grids`` into models/combined: {cube folder: {(Teff, log g, [M/H]) of each lookup row: the node's
    integral over that row's spectrum's}}. The combine guard: each folder's lookup table has one row per node a
    spectrum fills, and that node holds the row's spectrum (the combined folder's copy, resampled onto the cube's
    wavelengths as the cube is built) to 1 %, as NJM's check 4 requires of every served grid."""
    from sed_tools.api import SED
    from sed_tools.cube import fileio
    from sed_tools.grids.spectrum_io import read_text_spectrum

    SED.combine(grids, output="combined", model_root=t.tmp / "models", visualization=False)
    cubes = {}
    for folder in (p.parent for p in sorted((t.tmp / "models" / "combined").rglob("flux_cube.bin"))):
        teff, logg, meta, wl, flux = fileio.load(folder / "flux_cube.bin")
        rows = [line.split(",") for line in (folder / "lookup_table.csv").read_text().splitlines()[1:]]
        nodes = [(float(r[1]), float(r[2]), float(r[3])) for r in rows]
        assert len(set(nodes)) == len(nodes), f"{folder}: two lookup rows at one node"
        ratios = {}
        for node, row in zip(nodes, rows):
            it, il, im = (int(np.argmin(np.abs(axis - value))) for axis, value in zip((teff, logg, meta), node))
            own_flux = resample_to_grid(*read_text_spectrum(folder / row[0]), wl)
            ratios[node] = np.trapezoid(flux[:, im, il, it], wl) / np.trapezoid(own_flux, wl)
        assert all(abs(r - 1) <= 0.01 for r in ratios.values()), (folder, ratios)
        cubes[folder.name] = ratios
    return cubes


@row
def combined_cube_nodes_hold_their_own_spectra(t):
    # Combine used to scale every spectrum to the nearest spectrum of a reference grid, however far away: here the
    # 3500 and 3600 K nodes held 0.00055 and 0.00048 of their own flux, scaled to the 800 K blackbody's.
    _planck_grid(t, "cool", [(800.0, 4.5, 0.0), (900.0, 4.5, 0.0)])
    _planck_grid(t, "warm", [(3500.0, 4.5, 0.0), (3600.0, 4.5, 0.0)])
    assert [len(ratios) for ratios in _combined_cubes(t, ["cool", "warm"]).values()] == [4]


@row
def combine_leaves_a_node_no_spectrum_fills_at_zero(t):
    # Every empty node used to hold its nearest filled node's spectrum, unscaled: (3500 K, log g 4.5) held the
    # 900 K star's and (800 K, log g 5.0) the 3500 K star's, which the 1 % guard cannot see (it checks listed nodes).
    from sed_tools.cube import fileio

    _planck_grid(t, "cool", [(800.0, 4.5, 0.0), (900.0, 4.5, 0.0)])
    _planck_grid(t, "warm", [(3500.0, 5.0, 0.0), (3600.0, 5.0, 0.0)])
    _combined_cubes(t, ["cool", "warm"])
    *_, flux = fileio.load(t.tmp / "models" / "combined" / "flux_cube.bin")
    assert flux.any(axis=0)[0].tolist() == [[True, True, False, False], [False, False, True, True]]  # [log g][Teff]


@row
def combine_keeps_axis_values_that_are_close(t):
    # Values within 1 K, 0.01 dex of log g or 0.01 of [M/H] used to be merged into one node, the later spectrum
    # kept: MSG's OSTAR2002 states Z/Zo 0, 0.001 and 0.01, and only the 0.01 spectrum stayed, at node 0.
    from sed_tools.cube import fileio

    _planck_grid(t, "O", [(30000.0, 4.0, z) for z in (0.0, 0.001, 0.01, 0.02)])
    assert [len(ratios) for ratios in _combined_cubes(t, ["O"]).values()] == [4]
    assert fileio.load_axes(t.tmp / "models" / "combined" / "flux_cube.bin")[2].tolist() == [0.0, 0.001, 0.01, 0.02]


@row
def combine_refuses_to_write_into_one_of_its_grids(t):
    # The CLI refused this; SED.combine replaced a's lookup table and cube and copied a's own spectra into it.
    from sed_tools.api import SED

    _planck_grid(t, "a", [(5000.0, 4.5, 0.0)])
    _planck_grid(t, "b", [(6000.0, 4.5, 0.0)])
    before = sorted(p.name for p in (t.tmp / "models" / "a").iterdir())
    with pytest.raises(ValueError, match="The output grid a is also one of the grids to combine"):
        SED.combine(["a", "b"], output="a", model_root=t.tmp / "models", visualization=False)
    assert sorted(p.name for p in (t.tmp / "models" / "a").iterdir()) == before


@row
def combine_refuses_a_folder_name_its_tables_cannot_hold_before_writing_anything(t):
    # The copies of a grid's spectra are named after its folder. For a folder "b, old" the combine wrote the cube and
    # the copies and then stopped at the lookup table, telling the user to rename "the spectrum file" (8 Dec 2026).
    from sed_tools.api import SED

    models = t.tmp / "models"
    _planck_grid(t, "a", [(5000.0, 4.5, 0.0)])
    _planck_grid(t, "b, old", [(6000.0, 4.5, 0.0)])
    _planck_grid(t, "alpha", [(5000.0, 4.5, 0.0, 0.0), (5000.0, 4.5, 0.0, 0.4)],
                 columns=("teff", "logg", "metallicity", "alpha"))
    before = sorted(str(p.relative_to(t.tmp)) for p in t.tmp.rglob("*"))
    grid, out = models / "b, old", models / "new, mix"
    for grids, output, message in (
            (["a", "b, old"], "mix", f"Nothing was combined: its copied spectra would be named after the folder {grid}, "
             "and MESA cannot read a name with a comma, a double quote or a line break from the combined grid's "
             f"tables. Rename the grid folder {grid}."),
            # a split combination names each variant's folder after the output folder, in variants_index.csv
            (["a", "alpha"], "new, mix", f"Nothing was combined: its variant folders would be named after the folder "
             f"{out}, and MESA cannot read a name with a comma, a double quote or a line break from the combined "
             f"grid's tables. Rename the grid folder {out}.")):
        with pytest.raises(ValueError) as refused:
            SED.combine(grids, output=output, model_root=models, visualization=False)
        assert str(refused.value) == message
        assert sorted(str(p.relative_to(t.tmp)) for p in t.tmp.rglob("*")) == before  # no cube, no copy, no folder
    _planck_grid(t, "b", [(6000.0, 4.5, 0.0)])
    SED.combine(["a", "b"], output="new, mix", model_root=models, visualization=False)  # one cube: no table names it
    assert (out / "flux_cube.bin").is_file() and '"' not in (out / "lookup_table.csv").read_text()


@row
def combining_again_into_a_folder_replaces_the_earlier_combination(t):
    # A rerun kept what the earlier one wrote: combining [a, b] then [b, a] left a_000002.txt, listed at 4000 K,
    # holding a's 6000 K spectrum, with four stale copies beside it. An earlier combination's cubes and variant
    # folders are kept (Nill, 24 Nov 2026): a single cube left beside a later split is refused, not read as it.
    from sed_tools.api import SED as API

    _planck_grid(t, "a", [(4000.0, 4.5, 0.0), (5000.0, 4.5, 0.0), (6000.0, 4.5, 0.0)])
    _planck_grid(t, "b", [(7000.0, 4.5, 0.0), (8000.0, 4.5, 0.0)])
    _planck_grid(t, "al", [(4000.0, 4.5, 0.0, 0.0), (4000.0, 4.5, 0.0, 0.4)], columns=("teff", "logg", "meta", "alpha"))
    combined = t.tmp / "models" / "combined"
    _combined_cubes(t, ["a", "b"])
    _combined_cubes(t, ["b", "a"])  # each listed copy holds its own node's spectrum
    assert _flux_cube_shortfall(combined) is None  # no stale copies
    single = (combined / "flux_cube.bin").read_bytes()
    with pytest.raises(FileNotFoundError, match=f"remove or rename {combined / 'flux_cube.bin'}, which is not its"):
        API.combine(["a", "al"], output="combined", model_root=t.tmp / "models", visualization=False)
    assert sorted(p.name for p in combined.iterdir() if not p.name.endswith(".txt")) == [
        "combined_alpha_0p00", "combined_alpha_0p40", "flux_cube.bin", ND, "lookup_table.csv", "variants_index.csv"]
    assert (combined / "flux_cube.bin").read_bytes() == single and _flux_cube_shortfall(combined) is None
    nd = (combined / ND).read_bytes()
    # A single cube after a split: the split's folders and cube stay (the copies their lookup tables list do not)
    assert API.combine(["a", "b"], output="combined", model_root=t.tmp / "models", visualization=False).model()
    assert sorted(p.name for p in combined.iterdir() if not p.name.endswith(".txt")) == [
        "combined_alpha_0p00", "combined_alpha_0p40", "flux_cube.bin", ND, "lookup_table.csv"]
    assert (combined / ND).read_bytes() == nd and _flux_cube_shortfall(combined) is None


@row
def combine_names_the_variant_folders_mesa_can_read(t):
    # After a split combination the command told MESA stellar_atm = '<output>/', a folder that holds no flux cube.
    import matplotlib

    from sed_tools.cli import run_combine_flow

    matplotlib.use("Agg")
    _planck_grid(t, "a", [(5000.0, 4.5, 0.0, 0.0), (5000.0, 4.5, 0.0, 0.4)], columns=("teff", "logg", "meta", "alpha"))
    _planck_grid(t, "b", [(6000.0, 4.5, 0.0)])
    run_combine_flow(str(t.tmp / "models"), output_name="ab", interactive=False, models=["a", "b"])
    out, ab = t.capsys.readouterr().out, t.tmp / "models" / "ab"
    assert f"stellar_atm = '{ab}'" not in out and f"stellar_atm = '{ab}/'" not in out
    assert (f"The MESA colors inlist path for this is:\n    stellar_atm = '{ab / 'ab_alpha_0p00'}'\n"
            f"    stellar_atm = '{ab / 'ab_alpha_0p40'}'\n") in out


@row
def mesa_prepare_counts_and_copies_each_spectrum_of_a_combined_variant_once(t):
    # A combined grid lists a spectrum at every node it fills (a blackbody at every log g), and mesa_prepare counted
    # those rows as spectra: 4 for these 3 files, and "Copied 4 spectrum files", one file twice.
    _planck_grid(t, "stars", [(5000.0, logg, 0.0, alpha) for alpha in (0.0, 0.4) for logg in (4.0, 4.5)],
                 columns=("teff", "logg", "meta", "alpha"))
    _planck_grid(t, "bb", [(7000.0,)], columns=("teff",))
    _combined_cubes(t, ["stars", "bb"])
    variants = list_variants(t.tmp / "models" / "combined")
    assert [(len(v.lookup_rows), v.n_spectra) for v in variants] == [(4, 3), (4, 3)]
    mesa_export.export_variant(variants[0], t.tmp / "export")
    assert "Copied 3 spectrum files." in t.capsys.readouterr().out


@row
def combine_builds_its_cubes_on_disk_and_writes_them_in_parts(t):
    # combine held every cube of a combination in memory, and a copy of each as it was written: about 28 GB for
    # notebook 06's three grids once the axis is every grid's wavelengths. Each cube is now built on disk and written
    # in parts (here of 1 MiB), the same bytes; the golden combine_models shows they are the same.
    import tracemalloc

    import sed_tools.cube.combine as combine
    from sed_tools.grids.pipeline import _build_combined_grid

    t.mp.setattr(combine, "_PART_BYTES", 1 << 20)
    _planck_grid(t, "stars", [(5000.0, logg, 0.0) for logg in np.linspace(3.0, 5.0, 20)])
    _planck_grid(t, "bb", [(teff,) for teff in np.linspace(3010.0, 9010.0, 100)], columns=("teff",))
    models = t.tmp / "models"
    tracemalloc.start()
    try:
        _build_combined_grid([(name, str(models / name)) for name in ("stars", "bb")], str(models / "combined"),
                             visualization=False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    size = (models / "combined" / "flux_cube.bin").stat().st_size
    assert size > 32e6 and peak < size / 4, (size, peak)
    assert not [p for p in models.iterdir() if p.name.startswith(".")]  # its working folder is gone


@row
def combine_places_a_grid_without_log_g_at_every_log_g(t):
    # A grid without log g or [M/H] (a blackbody) used to be placed at log g 0 and [M/H] 0, as stars of that log g.
    # It holds the same spectrum at every log g, so it fills every value the other grids give the axis, except
    # where a spectrum placed by its own log g is: the stars keep 5000 K, though the blackbodies are named later.
    _planck_grid(t, "stars", [(5000.0, 4.0, 0.0), (5000.0, 4.5, 0.0), (6000.0, 4.0, 0.0), (6000.0, 4.5, 0.0)])
    _planck_grid(t, "bb", [(5000.0,), (7000.0,)], scale=2.0, columns=("teff",))
    [ratios] = _combined_cubes(t, ["stars", "bb"]).values()
    assert sorted(ratios) == [(teff, logg, 0.0) for teff in (5000.0, 6000.0, 7000.0) for logg in (4.0, 4.5)]
    lookup = (t.tmp / "models" / "combined" / "lookup_table.csv").read_text().splitlines()
    assert [line.split(",")[4] for line in lookup[1:]] == ["stars"] * 4 + ["bb"] * 2
    assert lookup[-2:] == ["bb_000005.txt,7000.0,4.0,0.0,bb,s1.txt", "bb_000005.txt,7000.0,4.5,0.0,bb,s1.txt"]
    assert not (t.tmp / "models" / "combined" / "bb_000004.txt").exists()  # its 5000 K spectrum fills no node
    # Alone, such a grid has the log g and [M/H] 0 the cube builder reads it at
    from sed_tools.cube.combine import create_unified_grid, load_model_data

    axes = create_unified_grid([load_model_data(str(t.tmp / "models" / "bb"))])
    assert [axis.tolist() for axis in axes] == [[5000.0, 7000.0], [0.0], [0.0]]


@row
def combine_refuses_a_grid_without_teff_or_a_spectrum_of_one_row(t):
    from sed_tools.cube.combine import load_model_data, prepare_sed

    _planck_grid(t, "noteff", [(5000.0, 4.5, 0.0)], columns=("mass", "logg", "metallicity"))
    with pytest.raises(ValueError, match="lookup_table.csv has no Teff column"):
        load_model_data(str(t.tmp / "models" / "noteff"))
    (t.tmp / "one.txt").write_text("# a header\n5000.0 1.0e-10\n")
    with pytest.raises(ValueError, match="one.txt: fewer than 2 readable wavelength/flux rows"):
        prepare_sed(str(t.tmp / "one.txt"))


@row
def combine_sed_samples_skip_empty_nodes_and_show_at_most_nine(t):
    # The panels: up to 5 Teff x 3 log g nodes at the [M/H] nearest 0, or the middle one when 0 is off the grid.
    import matplotlib

    import sed_tools.cube.combine as combine

    matplotlib.use("Agg")
    saved = []  # (file, visible panels, title) instead of the picture
    t.mp.setattr(combine.plt, "savefig", lambda path, **kw: saved.append(
        (path, sum(ax.get_visible() for ax in combine.plt.gcf().axes), combine.plt.gcf()._suptitle.get_text())))
    teff, logg, meta, wl = np.linspace(4000.0, 8000.0, 5), np.array([3.0, 4.0, 5.0]), np.array([0.1, 0.2, 0.3]), \
        np.array([4000.0, 5000.0])
    flux = np.ones((5, 3, 3, 2))
    flux[0, 0, 1] = 0.0  # an empty node at the plotted [M/H] (0.2): 14 of 15 are left
    data = [{"model_dir": str(t.tmp / "a")}]
    combine.plot_sed_samples(teff, logg, meta, wl, flux, np.zeros((5, 3, 3), int), data, str(t.tmp))
    assert saved == [(str(t.tmp / "sed_samples.png"), 9,
                      "SED Samples Across Combined Parameter Space  ([M/H] ≈ 0.20)")]
    combine.plot_sed_samples(teff, logg, meta, wl, np.zeros_like(flux), np.zeros((5, 3, 3), int), data, str(t.tmp))
    assert len(saved) == 1 and "no valid SED samples found" in t.capsys.readouterr().out


@row
def combine_keeps_each_grids_flux_at_shared_nodes(t):
    # The later grid's spectra used to be scaled onto the earlier grid's at their shared nodes, to 0.971 of their own
    # flux here: combine is not a calibration step, so the second grid's 3 % stays. a's extra column has one value,
    # so it is no axis and does not make a's spectra outrank b's.
    _planck_grid(t, "a", [(5000.0, 4.5, 0.0, 2), (5500.0, 4.5, 0.0, 2), (6000.0, 4.5, 0.0, 2)],
                 columns=("teff", "logg", "metallicity", "vtur"))
    _planck_grid(t, "b", [(5000.0, 4.5, 0.0), (5500.0, 4.5, 0.0)], scale=1.03)
    assert [len(ratios) for ratios in _combined_cubes(t, ["a", "b"]).values()] == [3]
    lookup = (t.tmp / "models" / "combined" / "lookup_table.csv").read_text()
    assert "b_000003.txt,5000.0,4.5,0.0,b,s0.txt" in lookup  # the shared nodes are b's, 3 % brighter than a's
    assert sorted(p.name for p in (t.tmp / "models" / "combined").glob("*.txt")) == [
        "a_000002.txt", "b_000003.txt", "b_000004.txt"]  # a's two overwritten spectra are not copied


@row
def combined_wavelengths_are_the_union_of_the_grids_own(t):
    # The axis used to be at most 5000 even steps over 3000-25000 Å, set by spectra drawn at random: no flux in the
    # UV or the mid-IR (a 30,000 K star 2.4 mag too faint), and two runs on the same grids could write two cubes.
    from sed_tools.cube import fileio

    uv, ir = np.geomspace(900.0, 3.0e4, 300), np.geomspace(2.0e4, 3.0e5, 200)
    _planck_grid(t, "uv", [(30000.0, 4.0, 0.0)], wl=uv)
    _planck_grid(t, "ir", [(3000.0, 5.0, 0.0)], wl=ir)
    _combined_cubes(t, ["uv", "ir"])
    assert np.array_equal(fileio.load_axes(t.tmp / "models" / "combined" / "flux_cube.bin")[3], np.union1d(uv, ir))


# ----------------------------------------------------------------------
# The grid densifier: the Kurucz slice's axes, spectra and sigma*T^4; ML failures; its menu; block sizes
# ----------------------------------------------------------------------
_DENSIFIED = {}


def _kurucz_cubes(t):
    """(source, densified) FluxCubes of the golden Kurucz slice (Teff 5750-6250 K) at 125 K spacing: built once,
    as the old module-scoped fixture was, and only read."""
    if not _DENSIFIED:
        work = t.tmp.parent / "densify"
        shutil.copytree(KURUCZ, work / GRID)
        _build(work / GRID)
        densify_grid(str(work / GRID / "flux_cube.bin"), str(work / "dense.bin"), teff_spacing=125.0)
        _DENSIFIED["cubes"] = (FluxCube.from_file(str(work / GRID / "flux_cube.bin")),
                               FluxCube.from_file(str(work / "dense.bin")))
    return _DENSIFIED["cubes"]


@row
def densified_grid_keeps_source_axes_and_adds_teff_nodes(t):
    source, dense = _kurucz_cubes(t)
    np.testing.assert_array_equal(source.teff_grid, [5750.0, 6000.0, 6250.0])
    np.testing.assert_array_equal(dense.teff_grid, [5750.0, 5875.0, 6000.0, 6125.0, 6250.0])
    for axis in ("logg_grid", "meta_grid", "wavelengths"):
        np.testing.assert_array_equal(getattr(dense, axis), getattr(source, axis))


@row
def densified_cube_copies_source_spectra_exactly(t):
    # Before the fix the copied rows differed from the source by up to 2.6e9.
    source, dense = _kurucz_cubes(t)
    for i_src, teff in enumerate(source.teff_grid):
        np.testing.assert_array_equal(dense.flux[int(np.flatnonzero(dense.teff_grid == teff)[0])], source.flux[i_src])


@row
def every_densified_node_integrates_to_sigma_t4(t):
    # Before the fix every node integrated to 64-89 times sigma*T^4.
    for cube in _kurucz_cubes(t):
        for i_t, i_l, i_m in np.ndindex(cube.flux.shape[:3]):
            ratio = np.trapezoid(cube.flux[i_t, i_l, i_m], cube.wavelengths) / (
                _constants.SIGMA * cube.teff_grid[i_t] ** 4)
            assert ratio == pytest.approx(1.0, rel=0.02), (cube.teff_grid[i_t], i_l, i_m)


@row
def densify_leaves_a_hole_empty_and_writes_the_lookup_table_mesa_needs(t):
    # A synthetic Teff beside an empty node got an unscaled blackbody, so a hole became zeros and blackbodies along
    # Teff (4.0e6 at 5000 K, log g 5, here); and the output had no lookup_table.csv, which MESA stops without.
    flux = np.zeros((2, 2, 1, 7))
    flux[:, 0, 0] = _constants.planck_flam(np.linspace(3000.0, 9000.0, 7), np.array([[4000.0], [6000.0]]))
    write_flux_cube(t.tmp / "src" / "flux_cube.bin", [4000.0, 6000.0], [4.0, 5.0], [0.0], np.linspace(3e3, 9e3, 7),
                    flux)
    (t.tmp / "src" / "lookup_table.csv").write_text("#file_name,teff,logg,meta\na.txt,4000,4.0,0\nb.txt,6000,4.0,0\n")
    densify_grid(str(t.tmp / "src" / "flux_cube.bin"), str(t.tmp / "dense" / "flux_cube.bin"), teff_spacing=1000.0)
    dense = FluxCube.from_file(str(t.tmp / "dense" / "flux_cube.bin"))
    assert dense.teff_grid.tolist() == [4000.0, 5000.0, 6000.0]
    assert dense.flux[:, 0, 0].any(axis=1).tolist() == [True] * 3 and not dense.flux[:, 1].any()
    assert (t.tmp / "dense" / "lookup_table.csv").read_text() == (t.tmp / "src" / "lookup_table.csv").read_text()


@row
def densify_of_a_cube_of_one_wavelength_leaves_its_synthetic_nodes_empty(t):
    # One wavelength has no bolometric flux to scale a blackbody to, so the blackbody nodes are zero.
    write_flux_cube(t.tmp / "src.bin", [5000.0, 7000.0], [4.0], [0.0], [5000.0], np.ones((2, 1, 1, 1)))
    densify_grid(str(t.tmp / "src.bin"), str(t.tmp / "dense.bin"), teff_spacing=1000.0)
    dense = FluxCube.from_file(str(t.tmp / "dense.bin"))
    assert dense.teff_grid.tolist() == [5000.0, 6000.0, 7000.0] and dense.flux.ravel().tolist() == [1.0, 0.0, 1.0]


@row
def densify_of_a_cube_of_one_teff_writes_it_and_any_teff_above_it(t):
    # One Teff has no gap to report: "zero-size array to reduction operation maximum" (final review, R5). It is
    # densified as any cube is: its plane as it is, and the blackbody plane at the next multiple of the spacing.
    for name, teff, dense_teff in (("on", 6000.0, [6000.0]), ("off", 5777.0, [5777.0, 6000.0])):
        wl = np.linspace(3000.0, 9000.0, 7)
        write_flux_cube(t.tmp / f"{name}.bin", [teff], [4.0], [0.0], wl,
                        _constants.planck_flam(wl, teff)[None, None, None])
        densify_grid(str(t.tmp / f"{name}.bin"), str(t.tmp / f"{name}-dense.bin"), teff_spacing=1000.0)
        dense = FluxCube.from_file(str(t.tmp / f"{name}-dense.bin"))
        assert dense.teff_grid.tolist() == dense_teff, name
        assert np.array_equal(dense.flux[0], FluxCube.from_file(str(t.tmp / f"{name}.bin")).flux[0]), name
        assert "One Teff: no gap" in t.capsys.readouterr().out, name
    np.testing.assert_allclose(dense.flux[1, 0, 0], _constants.planck_flam(wl, 6000.0), rtol=1e-12)


def _ml_generator(t, generate):
    """sed_tools.ml.generator's SEDGenerator replaced by one whose ``generate`` is this function."""
    fake = types.ModuleType("sed_tools.ml.generator")
    fake.SEDGenerator = type("SEDGenerator", (), {"__init__": lambda self, path: None, "generate": generate})
    t.mp.setitem(sys.modules, "sed_tools.ml.generator", fake)


@row
def densify_stops_when_ml_generation_fails_and_leaves_the_output_as_it_was(t):
    # Used to log a warning and write a blackbody in place of the ML SED; then it stopped but left the part it had
    # written at the output, where MESA could read it. The cube is now renamed into place only when complete.
    def generate(self, **kwargs):
        raise ValueError("network produced NaN")

    _ml_generator(t, generate)
    _small_cube(t.tmp / "src.bin")
    (t.tmp / "out").mkdir()
    (t.tmp / "out" / "dense.bin").write_bytes(b"an earlier cube")
    with pytest.raises(RuntimeError, match=r"Teff=6000 logg=4\.00 meta=0\.00.*network produced NaN.*was not written"):
        densify_grid(str(t.tmp / "src.bin"), str(t.tmp / "out" / "dense.bin"), teff_spacing=1000.0, ml_model="fake")
    assert [p.name for p in (t.tmp / "out").iterdir()] == ["dense.bin"]
    assert (t.tmp / "out" / "dense.bin").read_bytes() == b"an earlier cube"


@row
def densify_fills_the_wavelengths_an_ml_model_does_not_reach_with_its_scaled_blackbody(t):
    # A generator's SED stops at its own wavelengths (100 to 100,000 Å); the cube's beyond them were written as zero
    # in every plane it filled, so MESA read no flux there and under half of it beside those planes (final review,
    # R5). They now hold the blackbody of the plane's Teff, scaled to the generated SED over the generator's range.
    model_wl = np.geomspace(100.0, 1e5, 1000)

    def generate(self, teff, logg, meta, check_bounds=True):
        return model_wl.copy(), 0.8 * _constants.planck_flam(model_wl, teff)

    _ml_generator(t, generate)
    wl = np.geomspace(95.0, 1.6e6, 60)
    teff = [4000.0, 6000.0, 8000.0]
    write_flux_cube(t.tmp / "src.bin", teff, [4.0], [0.0], wl,
                    np.array([0.8 * _constants.planck_flam(wl, te) for te in teff])[:, None, None])
    densify_grid(str(t.tmp / "src.bin"), str(t.tmp / "dense.bin"), teff_spacing=1000.0, ml_model="fake")
    dense = FluxCube.from_file(str(t.tmp / "dense.bin"))
    assert dense.teff_grid.tolist() == [4000.0, 5000.0, 6000.0, 7000.0, 8000.0]
    beyond = (wl < 100.0) | (wl > 1e5)
    assert beyond[0] and beyond[-10:].all() and not beyond[1:30].any()
    for i_t, te in ((1, 5000.0), (3, 7000.0)):
        truth = 0.8 * _constants.planck_flam(wl, te)
        np.testing.assert_allclose(dense.flux[i_t, 0, 0][beyond], truth[beyond], rtol=1e-12, err_msg=str(te))
        np.testing.assert_allclose(dense.flux[i_t, 0, 0][~beyond], truth[~beyond], rtol=1e-2, err_msg=str(te))
    for i_t, i_src in ((0, 0), (2, 1), (4, 2)):  # the source planes, as they were
        assert np.array_equal(dense.flux[i_t], FluxCube.from_file(str(t.tmp / "src.bin")).flux[i_src])


#: name: the cube chosen from a menu of two. "0" and negative numbers used to pick cubes from the end of the list;
#: 0, q and b go back, as from every numbered list.
DENSIFIER_CHOICES = {f"densifier_menu_rejects_out_of_range_choice_{name}": reply
                     for name, reply in (("0", "0"), ("q", "q"), ("b", "b"), ("minus_1", "-1"), ("3", "3"), ("x", "x"))}


def _densifier_rejects(t, reply):
    from sed_tools.cube.densify import run_interactive_workflow

    for name in ("a", "b"):
        _small_cube(t.tmp / name / "flux_cube.bin")
    prompts = answer(t.mp, reply, "0")  # 0, q or b goes back; any other answer that is no listed number asks again
    t.mp.setattr("sed_tools.cube.densify.densify_grid", lambda **kw: pytest.fail("must not run"))
    assert run_interactive_workflow(str(t.tmp)) is None
    asked_again = "  Valid answers: 1-2, 0/q/b = back.\n" in t.capsys.readouterr().out
    assert prompts == ["[1-2, 0/q/b = back] > "] * (1 if reply in "0qb" else 2)
    assert asked_again == (reply not in "0qb"), "an answer that is no listed cube asks again, and 0, q or b goes back"


#: name: (a generator is saved in the models folder, the answers to "Fill the new Teff planes with:", the model
#: folder densify_grid is given: None for blackbodies). The typed model path became this list (Niall, 14 Dec 2026).
DENSIFIER_FILLS = {
    "densifier_enter_fills_the_new_planes_with_blackbodies": (True, [""], None),
    "densifier_passes_a_listed_generator_on_as_its_folder": (True, ["2"], "gen"),
    "densifier_asks_again_after_a_number_that_is_not_listed": (True, ["3", "-1", "x", "2"], "gen"),
    "densifier_with_no_generator_saved_asks_nothing_and_says_blackbodies": (False, [], None),
}


def _densifier_fills(t, saved, replies, model):
    from sed_tools.cube.densify import run_interactive_workflow

    _small_cube(t.tmp / "grid" / "flux_cube.bin")
    models = t.tmp / "models"  # <base>/models, the folder the menu's ML SED Generator saves to
    for name, config in (("gen", {"model_type": "sed_generator", "parameter_ranges": {"teff": [3500, 8000]}}),
                         ("completer", {"version": "1", "framework": "pytorch"})) if saved else ():
        (models / name).mkdir(parents=True)  # a completer cannot fill a Teff plane: it is not listed
        (models / name / "config.json").write_text(json.dumps(config))
    calls = []
    t.mp.setattr("sed_tools.cube.densify.densify_grid", lambda **kw: calls.append(kw))
    prompts = answer(t.mp, "1", "", *replies, "")
    assert run_interactive_workflow(str(t.tmp)) is None
    out = t.capsys.readouterr().out
    assert [c["ml_model"] for c in calls] == [model and str(models / model)], "the generator chosen, as its folder"
    assert prompts[2:-1] == ["[1-2, Enter = 1, 0/q/b = back] > "] * len(replies)
    assert "ML model path" not in "".join(prompts)
    listed = "\nFill the new Teff planes with:\n  1) Blackbodies only  [Enter]\n  2) gen  (Teff 3500-8000 K)\n"
    nothing_saved = f"No trained ML generators in {models}: the new Teff planes are filled with blackbodies.\n"
    assert (listed in out, nothing_saved in out) == (saved, not saved), "the list, or the line that there is none"
    assert out.count("  Valid answers: 1-2, Enter = 1, 0/q/b = back.\n") == len(replies[:-1]), \
        "an answer that is no listed number asks again"
    for back in "0qb" if saved else "":  # leaving the list densifies nothing
        answer(t.mp, "1", "", back)
        assert run_interactive_workflow(str(t.tmp)) is None and len(calls) == 1, back


@row
def densifier_lists_the_cube_of_each_variant_folder_of_a_split_grid(t):
    # It listed only <grid>/flux_cube.bin, so a split grid, whose 3-axis cubes are one folder further down, had
    # nothing to densify from the menu, though docs/grids.md says to densify a variant's cube (Niall, 15 Dec 2026).
    from sed_tools.cube.densify import run_interactive_workflow

    _small_cube(t.tmp / "Plain" / "flux_cube.bin")
    split = t.tmp / "Split"
    for variant in ("Split_alpha_0p00", "Split_alpha_0p40"):
        _small_cube(split / variant / "flux_cube.bin")
    _small_cube(split / "not_in_the_index" / "flux_cube.bin")
    (split / "variants_index.csv").write_text(  # as a rebuild writes it; the last variant's cube is not there
        "#variant_name,alpha,n_spectra,path\n" + "".join(
            f"{name},{alpha},1,{name}\n" for name, alpha in (("Split_alpha_0p00", 0.0), ("Split_alpha_0p40", 0.4),
                                                             ("Split_alpha_0p80", 0.8))))
    for all_axes in ("flux_cube_nd.bin", "flux_cube.bin"):  # the all-axes cube, and under its earlier name
        (split / all_axes).write_bytes(struct.pack("<i", -1) + bytes(64))
    calls = []
    t.mp.setattr("sed_tools.cube.densify.densify_grid", lambda **kw: calls.append(kw))
    prompts = answer(t.mp, "3", "", "")
    assert run_interactive_workflow(str(t.tmp)) is None
    listed = re.findall(r"^\s+(\d+)\) (\S+)$", t.capsys.readouterr().out, flags=re.M)
    assert listed == [("1", "Plain"), ("2", "Split/Split_alpha_0p00"), ("3", "Split/Split_alpha_0p40")]
    assert prompts[0] == "[1-3, 0/q/b = back] > "
    assert [(c["src"], c["dst"]) for c in calls] == [(
        str(split / "Split_alpha_0p40" / "flux_cube.bin"), str(t.tmp / "Split_alpha_0p40_dense" / "flux_cube.bin"))]


@row
def densified_ml_nodes_do_not_depend_on_the_block_size(t):
    model_wl = np.geomspace(900.0, 60000.0, 200)

    def generate(self, teff, logg, meta, check_bounds=True):
        return model_wl.copy(), 1e-3 * teff * (model_wl / 5000.0) ** (-2.0 - 0.1 * logg + meta)

    def densify(name, ram):
        """Densify src.bin into <name>.bin as if ``ram`` bytes of RAM were available; its bytes."""
        t.mp.setattr("sed_tools.cube.densify._available_ram_bytes", lambda: ram)
        densify_grid(str(t.tmp / "src.bin"), str(t.tmp / f"{name}.bin"), teff_spacing=1000.0, ml_model="fake")
        return (t.tmp / f"{name}.bin").read_bytes()

    _ml_generator(t, generate)
    # 3 Teff x 3 logg x 2 [M/H] x 30 wavelengths, a different spectrum at every node
    teff, wl, rng = [4000.0, 6000.0, 9000.0], np.geomspace(1000.0, 50000.0, 30), np.random.default_rng(3)
    flux = np.array([_constants.planck_flam(wl, te) * rng.uniform(0.5, 1.5, size=(3, 2, 30)) for te in teff])
    write_flux_cube(t.tmp / "src.bin", teff, [3.0, 4.0, 5.0], [-1.0, 0.0], wl, flux)
    # 6 dense Teffs: each wavelength holds (3 + 6) x 3 x 2 doubles = 432 bytes, of which a block may use half the
    # RAM, so 2 x 7 x 432 bytes gives blocks of 7 wavelengths: 7, 7, 7, 7, 2.
    one_block = densify("one", 2**40)
    assert densify("five", 2 * 7 * 432) == one_block
    dense = FluxCube.from_file(str(t.tmp / "five.bin"))
    for i_t, te in ((1, 5000.0), (3, 7000.0), (4, 8000.0)):
        for i_l, logg in enumerate(dense.logg_grid):
            for i_m, meta in enumerate(dense.meta_grid):
                expected = resample_to_grid(*generate(None, te, logg, meta), dense.wavelengths)
                np.testing.assert_array_equal(dense.flux[i_t, i_l, i_m], expected)


# ----------------------------------------------------------------------
# The menus: mesa_prepare exits non-zero whenever nothing was exported; combine and densifier prompts ask again
# or go back; split, mean and combined grids; averaged rows; 80 columns
# ----------------------------------------------------------------------
def _variant_grid(t):
    """``<base>/Grid`` with two alpha variants, split as ``sed-tools rebuild`` splits them: a subgrid per variant
    with its lookup table and cube, listed in variants_index.csv; returns base."""
    grid = t.tmp / "stellar" / "Grid"
    write_lookup(grid, [*COLUMNS, "alpha"], [("a.txt", 5000, 4.0, 0.0, "0.0"), ("b.txt", 5000, 4.0, 0.0, "0.4")])
    index = ["variant_name,alpha,n_spectra,path"]
    for name, alpha in (("a.txt", "0.0"), ("b.txt", "0.4")):
        (grid / name).write_text("4000 1.0\n5000 2.0\n")
        write_lookup(grid / f"alpha_{alpha}", [*COLUMNS, "alpha"], [(name, 5000, 4.0, 0.0, alpha)])
        write_flux_cube(grid / f"alpha_{alpha}" / "flux_cube.bin", [5000.0], [4.0], [0.0], [4000.0, 5000.0],
                        np.ones((1, 1, 1, 2)))
        index.append(f"alpha_{alpha},{alpha},1,alpha_{alpha}")
    (grid / "variants_index.csv").write_text("\n".join(index) + "\n")
    return grid.parent


@row
def mesa_prepare_exits_1_without_spectral_grids(t):
    message = _mesa_exits(t, t.tmp)
    assert message.startswith("Error: no spectral grids found in")


@row
def mesa_prepare_asks_again_on_an_invalid_grid_choice(t):
    # It exited with status 1 ("invalid spectral grid selection"); a menu question is asked again (Niall, 10 Dec 2026).
    base = _variant_grid(t)
    prompts = answer(t.mp, "9", "", "Grid", "1")  # no listed number, Enter, then the grid by name; variant 1
    mesa_export.run_interactive(base_dir=str(base), output=str(base / "out"))
    assert prompts == ["[1, a grid's name, 0/q/b = back] > "] * 3 + ["[1-2, 0/q/b = back] > "]
    assert t.capsys.readouterr().out.count("  Valid answers: 1, a grid's name, 0/q/b = back.\n") == 2
    assert sorted(p.name for p in (base / "out").iterdir()) == ["a.txt", "flux_cube.bin", "lookup_table.csv"]
    for back in "0qb":  # the list could be left only with Ctrl-C or Ctrl-D
        answer(t.mp, back)
        assert mesa_export.run_interactive(base_dir=str(base), output=str(base / "none")) is None
    assert not (base / "none").exists()


@row
def mesa_prepare_exits_1_for_a_single_grid_without_a_flux_cube(t):
    # It used to print "the existing flux_cube.bin already covers the full grid" and exit 0 even when no
    # flux_cube.bin had been built.
    write_lookup(t.tmp / "Plain", list(COLUMNS), [("a.txt", 5000, 4.0, 0.0)])
    message = _mesa_exits(t, t.tmp, model="Plain", output=str(t.tmp / "out"))
    assert "has no flux_cube.bin" in message and "Nothing was exported" in message
    assert not (t.tmp / "out").exists()


@row
def mesa_prepare_asks_again_on_an_invalid_variant_choice(t):
    # It exited with status 1 ("invalid variant selection"); a menu question is asked again (Niall, 10 Dec 2026).
    base = _variant_grid(t)
    exported = []
    t.mp.setattr(mesa_export, "export_variant", lambda chosen, output_dir: exported.append(
        ((base / "out").exists(), chosen.flux_cube_path.parent.name)))
    prompts = answer(t.mp, "3", "-1", "x", "", "2")
    mesa_export.run_interactive(base_dir=str(base), model="Grid", output=str(base / "out"))
    assert prompts == ["[1-2, 0/q/b = back] > "] * 5
    assert t.capsys.readouterr().out.count("  Valid answers: 1-2, 0/q/b = back.\n") == 4
    assert exported == [(False, "alpha_0.4")]  # nothing was written before the valid answer
    for back in "0qb":  # the list could be left only with Ctrl-C or Ctrl-D
        answer(t.mp, back)
        assert mesa_export.run_interactive(base_dir=str(base), model="Grid", output=str(base / "out")) is None
    assert len(exported) == 1, "leaving the variant list exports nothing"


@row
def mesa_prepare_writes_into_an_existing_folder_without_asking(t):
    # It asked "Overwrite? [y/N]" even with every argument given (Nill, 24 Nov 2026, Q6), and export_variant raised
    # FileExistsError without overwrite=True (Nill, 25 Nov: "same as the command"): both now replace the files they
    # write and leave the folder's other files alone. answer() fails the row on any further prompt.
    out = _variant_grid(t) / "out"
    out.mkdir()
    (out / "keep.txt").write_text("untouched")
    (out / "lookup_table.csv").write_text("stale")
    answer(t.mp, "1")
    mesa_export.run_interactive(base_dir=str(out.parent), model="Grid", output=str(out))
    assert sorted(p.name for p in out.iterdir()) == ["a.txt", "flux_cube.bin", "keep.txt", "lookup_table.csv"]
    assert (out / "keep.txt").read_text() == "untouched" and "a.txt" in (out / "lookup_table.csv").read_text()
    mesa_export.export_variant(list_variants(out.parent / "Grid")[1], out)
    assert sorted(p.name for p in out.iterdir()) == ["a.txt", "b.txt", "flux_cube.bin", "keep.txt", "lookup_table.csv"]


@row
def mesa_prepare_still_exports_the_chosen_variant(t):
    out = _variant_grid(t) / "out"
    answer(t.mp, "2")
    mesa_export.run_interactive(base_dir=str(out.parent), model="Grid", output=str(out))
    assert sorted(p.name for p in out.iterdir()) == ["b.txt", "flux_cube.bin", "lookup_table.csv"]


@row
def combine_menu_asks_again_on_a_selection_it_cannot_use(t):
    from sed_tools.cube.combine import select_models_interactive

    grids = [(name, str(t.tmp / name)) for name in ("A", "B", "C")]
    # Empty input and a bad token used to combine every grid; out-of-range numbers were dropped silently. A
    # repeated grid is refused too. Each is asked again, as every menu question is (Niall, 10 Dec 2026).
    refused = ("", "two", "1,", "0,1", "4", "1,9", "2,2")
    prompts = answer(t.mp, *refused, "3,1")
    assert select_models_interactive(grids) == [grids[2], grids[0]]  # in the order typed
    out = t.capsys.readouterr().out
    assert prompts == ["[1-3, several like 1,3, all, 0/q/b = back] > "] * 8 and "Using all" not in out
    assert out.count("  Valid answers: 1-3, several like 1,3, all, 0/q/b = back.\n") == 7


@row
def combine_menu_all_still_selects_every_grid(t):
    from sed_tools.cube.combine import select_models_interactive

    grids = [(name, str(t.tmp / name)) for name in ("A", "B")]
    answer(t.mp, "ALL")
    assert select_models_interactive(grids) == grids


#: name: the reply that goes back from the combine menu; only Ctrl-C used to leave it.
GOES_BACK = {f"combine_grid_selection_goes_back_{reply}": reply for reply in "qb0"}


def _goes_back(t, reply):
    from sed_tools.cube.combine import select_models_interactive

    grids = [(name, str(t.tmp / name)) for name in ("A", "B")]
    answer(t.mp, reply)
    assert select_models_interactive(grids) is None


@row
def model_photometry_warns_once_about_filters_past_the_model(t):
    cube = affine_cube(t.tmp, wavelengths=(3000.0, 4000.0, 5000.0))
    sed = SEDModel(name="affine", flux_cube_path=cube.path)(4500.0, 2.5, -0.3)
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.photometry"):
        sed.photometry(flat_filter("V"), flat_filter("B"), system="AB")
    [warning] = [r.getMessage() for r in t.caplog.records]
    # the share is of the band's weight: a curve given without a detector type is photon-counting (T λ), so the
    # half of each flat band beyond 5000 Å holds 55 % of it (50 % when such a curve was energy-counting)
    assert warning.endswith("so these bands are biased low: V (55%), B (55%).")


def _averaged_rows(model_dir, caplog, **override):
    """Build the grid's cube; the warnings that lookup rows were averaged onto one node."""
    with caplog.at_level(logging.WARNING, logger="sed_tools.cube.variants"):
        _build(model_dir, override_dict=override or None)
    return [r.getMessage() for r in caplog.records if "lookup rows were averaged" in r.getMessage()]


@row
def a_column_that_tells_apart_spectra_at_one_node_splits_the_grid(t):
    # BOSZ's am, cm, vturb and atmos were bookkeeping by name ("MAST BOSZ specific"), so rows differing in them were
    # averaged onto one node, with a warning. Only what SED_Tools writes to describe a file is bookkeeping now: a
    # column that tells apart spectra at one node splits the grid, and one that varies only between nodes (atmos
    # here, hres's model code on NJM) labels the spectra and splits nothing.
    grid = _write_grid(t.tmp / "BOSZ", [
        ("a.txt", 5000, 4.0, 0.0, 0.0, 0.0, 1, "ap"), ("b.txt", 5000, 4.0, 0.0, 0.4, 0.0, 2, "ap"),
        ("c.txt", 6000, 4.0, 0.0, 0.0, 0.0, 1, "mp"), ("d.txt", 6000, 4.0, 0.0, 0.4, 0.0, 2, "mp")],
        (*COLUMNS, "am", "cm", "vturb", "atmos"))
    assert _averaged_rows(grid, t.caplog) == []
    assert sorted(p.name for p in grid.iterdir() if p.is_dir()) == [
        "BOSZ_am_0p00_cm_0p00_vturb_1p00", "BOSZ_am_0p40_cm_0p00_vturb_2p00"]


@row
def duplicate_nodes_without_extra_axes_are_reported(t):
    grid = _write_grid(t.tmp / "Plain", [("a.txt", 5000, 4.0, 0.0), ("b.txt", 5000.0, 4.0, 0.0),
                                         ("c.txt", 6000, 4.0, 0.0)])
    (message,) = _averaged_rows(grid, t.caplog)
    assert "2 lookup rows were averaged onto 1 (Teff, logg, [M/H]) node(s)" in message
    assert message.endswith("differ in: no column but the file name (duplicate nodes).")


@row
def a_grid_with_one_row_per_node_does_not_warn(t):
    grid = _write_grid(t.tmp / "Plain", [("a.txt", 5000, 4.0, 0.0), ("b.txt", 6000, 4.0, 0.0)])
    assert _averaged_rows(grid, t.caplog) == []


@row
def split_and_filter_cubes_report_their_own_averaged_rows(t):
    columns = (*COLUMNS, "alpha", "source")
    rows = [("a.txt", 5000, 4.0, 0.0, "0.0", "x"), ("b.txt", 5000, 4.0, 0.0, "0.0", "y"),
            ("c.txt", 5000, 4.0, 0.0, "0.4", "x")]
    split = _write_grid(t.tmp / "Split", rows, columns)
    (message,) = _averaged_rows(split, t.caplog)
    assert message.startswith(f"{split / 'Split_alpha_0p00' / 'flux_cube.bin'}: 2 lookup rows were averaged")
    assert message.endswith("differ in: source.")

    t.caplog.clear()
    filtered = _write_grid(t.tmp / "Filtered", rows, columns)
    strategy = {"on_collision": {"strategy": "filter", "filter": {"alpha": "0.4"}}}
    assert _averaged_rows(filtered, t.caplog, **strategy) == []
    strategy["on_collision"]["filter"]["alpha"] = "0.0"
    (message,) = _averaged_rows(filtered, t.caplog, **strategy)
    assert message.startswith(f"{filtered / 'flux_cube.bin'}: 2 lookup rows were averaged")


@row
def combine_menu_q_returns_to_the_menu_without_failing(t):
    from sed_tools import cli

    for name in ("A", "B"):
        (t.tmp / name).mkdir()
        (t.tmp / name / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\na.txt,5000,4,0\n")
    answer(t.mp, "q")
    assert cli._run_menu_flow(lambda: cli.run_combine_flow(base_dir=str(t.tmp))) is True
    assert "No spectral grids selected." in t.capsys.readouterr().out
    assert not (t.tmp / "combined_models").exists()


@row
def densifier_cube_list_fits_80_columns(t):
    from sed_tools.cube.densify import run_interactive_workflow

    name = "a-rather-long-spectral-grid-name_dense"
    write_flux_cube(t.tmp / name / "flux_cube.bin", [5750, 6000, 6250], [4.0], [0.0], [1000.0, 2000.0],
                    np.ones((3, 1, 1, 2)))
    answer(t.mp, "", "0")  # Enter picks nothing: asked again; 0 goes back
    run_interactive_workflow(base_dir=str(t.tmp))
    out = t.capsys.readouterr().out
    assert f"   1) {name}\n      Teff 5750–6250 K  max gap 250 K  (3 pts)\n" in out
    assert wide_lines(out, str(t.tmp)) == []  # was 92 wide with a short name


@row
def densifier_without_a_folder_searches_the_stellar_models_folder_and_says_it_has_no_cubes(t):
    from sed_tools.cube.densify import run_interactive_workflow

    t.mp.setattr("sed_tools.cube.model.STELLAR_DIR_DEFAULT", t.tmp)
    answer(t.mp)  # nothing is asked
    assert run_interactive_workflow() is None
    assert f"No flux_cube.bin files found under {t.tmp}" in t.capsys.readouterr().out


@row
def mesa_prepare_invalid_choice_fits_80_columns(t):
    (t.tmp / "Kurucz").mkdir()
    (t.tmp / "Kurucz" / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\na.txt,5000,4,0\n")
    message = _mesa_exits(t, t.tmp, "", "1")  # asked again after Enter; the grid then has no flux cube to export
    assert "has no flux_cube.bin" in message
    out = t.capsys.readouterr().out
    assert "  Valid answers: 1, a grid's name, 0/q/b = back.\n" in out
    assert wide_lines(out, str(t.tmp)) == []  # the line for an invalid choice was 107 wide


@row
def densifier_spacing_prompt_takes_the_spacing_typed(t):
    from sed_tools.cube.densify import run_interactive_workflow

    write_flux_cube(t.tmp / "grid" / "flux_cube.bin", [5000.0, 7000.0], [4.0], [0.0], [1000.0, 2000.0],
                    np.ones((2, 1, 1, 2)))
    calls = []
    t.mp.setattr("sed_tools.cube.densify.densify_grid", lambda **kw: calls.append(kw))
    answer(t.mp, "1", "250", "")  # the cube, the spacing and the output path: no generator is saved, so no list
    run_interactive_workflow(str(t.tmp))
    assert [c["teff_spacing"] for c in calls] == [250.0]


def _split_grid(t):
    """KuruczAlpha after a rebuild: one subgrid per alpha and variants_index.csv; what it printed is dropped."""
    split_grid = _kurucz_alpha(t.tmp / "stellar" / "KuruczAlpha", build=True)
    t.capsys.readouterr()
    return split_grid


@row
def list_variants_reads_the_subgrids_rebuild_writes(t):
    # Used to raise "No flux_cube.bin found in .../KuruczAlpha. Run 'sed-tools rebuild' first."
    split_grid = _split_grid(t)
    variants = list_variants(split_grid)
    assert [v.label for v in variants] == ["alpha_0", "alpha_0.4"]
    assert [v.extra_axes for v in variants] == [{"alpha": "0"}, {"alpha": "0.4"}]
    assert [v.n_spectra for v in variants] == [12, 12]
    sub = "KuruczAlpha_alpha_0p40_lh_1p25_vtur_2_km_s"
    assert variants[1].flux_cube_path == split_grid / sub / "flux_cube.bin"
    assert variants[1].source_model_dir == split_grid
    assert variants[1].wavelength_n == 1199
    assert set(variants[1].lookup_rows["alpha"]) == {"0.4"}


@row
def mesa_prepare_menu_exports_a_variant_of_a_split_grid(t):
    split_grid = _split_grid(t)
    answer(t.mp, "2", "")
    mesa_export.run_interactive(base_dir=str(split_grid.parent), model="KuruczAlpha")
    out = t.capsys.readouterr().out
    assert "Sub-variants of KuruczAlpha: 2 variants over alpha" in out
    assert "lh" not in out.split("Sub-variants")[1] and "vtur" not in out
    exported = split_grid.parent / "KuruczAlpha__alpha_0.4"
    assert len(list(exported.glob("*.txt"))) == 12 and (exported / "flux_cube.bin").is_file()


@row
def mesa_prepare_exports_the_variant_named_without_asking(t):
    # mesa_prepare asked which variant to export and had no option to name it, so it could not be scripted.
    from support import run_cli

    split_grid = _split_grid(t)
    base, variant = str(split_grid.parent), "KuruczAlpha_alpha_0p40_lh_1p25_vtur_2_km_s"
    out = t.tmp / "exported"
    assert run_cli(t.mp, "mesa_prepare", "--base", base, "--grid", "KuruczAlpha", "--variant", variant,
                   "--output", str(out)) == 0
    assert (out / "flux_cube.bin").read_bytes() == (split_grid / variant / "flux_cube.bin").read_bytes()
    assert t.capsys.readouterr().out.endswith(f"The MESA colors inlist path for this is:\n    stellar_atm = '{out}'\n")
    with pytest.raises(SystemExit, match="KuruczAlpha has no variant 'alpha_0.4'; its variants are "
                                         f"KuruczAlpha_alpha_0p00_lh_1p25_vtur_2_km_s, {variant}. Nothing was exported"):
        run_cli(t.mp, "mesa_prepare", "--base", base, "--grid", "KuruczAlpha", "--variant", "alpha_0.4",
                "--output", str(t.tmp / "other"))
    assert not (t.tmp / "other").exists()


@row
def list_variants_raises_for_a_subgrid_without_its_cube(t):
    sub = _split_grid(t) / "KuruczAlpha_alpha_0p00_lh_1p25_vtur_2_km_s"
    (sub / "flux_cube.bin").rename(sub / "flux_cube.bin.moved")
    with pytest.raises(FileNotFoundError, match="lists the subgrid KuruczAlpha_alpha_0p00_lh_1p25_vtur_2_km_s"):
        list_variants(sub.parent)


@row
def mesa_prepare_on_a_uniform_grid_says_one_thing(t):
    # The golden Kurucz grid has alpha, lh and vtur columns with one value each. It used to print "the master
    # flux_cube.bin averages all extra-axis variants (alpha, lh, vtur)" and then "This spectral grid has no
    # extra-axis variants".
    shutil.copytree(KURUCZ, t.tmp / GRID)
    _build(t.tmp / GRID)
    t.capsys.readouterr()
    answer(t.mp, "1")  # the grid by its number in the menu
    mesa_export.run_interactive(base_dir=str(t.tmp))
    out = t.capsys.readouterr().out
    assert "averages" not in out and "Note" not in out
    assert "has one flux_cube.bin for all its spectra and no variants to choose between" in out
    assert "already MESA-ready" in out


@row
def mesa_prepare_notes_a_mean_cube_naming_only_the_varying_axes(t):
    grid = _build(_kurucz_alpha(t.tmp / "KuruczAlpha"), override_dict={"on_collision": {"strategy": "mean"}})
    t.capsys.readouterr()
    (variant,) = mesa_export.list_variants(grid)
    out = t.capsys.readouterr().out
    assert "Note: KuruczAlpha has 2 variants over alpha, but no per-variant cubes" in out
    assert "lh" not in out and "vtur" not in out
    assert variant.label == "full_grid" and variant.flux_cube_path == grid / "flux_cube.bin"


@row
def export_variant_finds_the_spectra_by_any_recognised_file_column(t):
    # It looked only for a column named file_name, so a grid listed by "filename" was listed but its export raised
    # KeyError (Nill, 25 Nov 2026); it now finds the column as list_variants and MESA do.
    rows = [("a.txt", 5000.0, 4.0, 0.0), ("b.txt", 6000.0, 4.0, 0.0)]
    grid = _build(_write_grid(t.tmp / "Plain", rows, ("filename", "teff", "logg", "metallicity")))
    (variant,) = mesa_export.list_variants(grid)
    out = mesa_export.export_variant(variant, t.tmp / "out")
    assert sorted(p.name for p in out.iterdir()) == ["a.txt", "b.txt", "flux_cube.bin", "lookup_table.csv"]


@row
def export_variant_refuses_a_missing_cube_before_writing(t):
    grid = t.tmp / "Plain"
    grid.mkdir()
    (grid / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\na.txt,5000,4.0,0.0\n")
    (grid / "a.txt").write_text("4000 1.0\n5000 2.0\n")
    (variant,) = mesa_export.list_variants(grid)
    with pytest.raises(FileNotFoundError, match="does not exist; nothing was exported"):
        mesa_export.export_variant(variant, t.tmp / "out")
    assert not (t.tmp / "out").exists()


#: name: what is left of the variant's cube. Run 4 (F3): the variant export copied a cube shorter than its own header
#: says (a half-length cube came out as a 32 MB flux_cube.bin for MESA, exit 0), and where it did stop (an all-axes
#: cube in the variant's place) it left a 0-byte flux_cube.bin, having opened it before reading the source. The
#: length is now checked against the header before anything is written, and the cube is written under a temporary
#: name and renamed when complete.
SHORT_CUBES = {
    "export_variant_refuses_a_cube_of_half_its_length_before_writing": "half",
    "export_variant_refuses_a_cube_missing_its_last_3_bytes_before_writing": "last 3 bytes",
    "export_variant_refuses_a_cube_of_header_and_axes_only_before_writing": "no flux",
    "export_variant_refuses_a_cube_of_its_16_byte_header_only_before_writing": "16 bytes",
    "export_variant_refuses_an_all_axes_cube_in_a_variants_place_before_writing": "all-axes",
}


def _short_cube(t, left):
    rows = [("a.txt", 5000.0, 4.0, 0.0), ("b.txt", 6000.0, 4.0, 0.0)]
    grid = _build(_write_grid(t.tmp / "Plain", rows))
    cube = grid / "flux_cube.bin"
    whole = cube.read_bytes()
    assert len(whole) == 16 + 8 * (2 + 1 + 1 + 20) + 8 * 2 * 20
    (variant,) = mesa_export.list_variants(grid)
    cube.write_bytes({"half": whole[:len(whole) // 2], "last 3 bytes": whole[:-3], "no flux": whole[:16 + 8 * 24],
                      "16 bytes": whole[:16], "all-axes": struct.pack("<i", -1) + whole[4:]}[left])
    said = {"half": f"{cube} is cut short: it holds 264 bytes where its header says 528",
            "last 3 bytes": f"{cube} is cut short: it holds 525 bytes where its header says 528",
            "no flux": f"{cube} is cut short: it holds 208 bytes where its header says 528",
            "16 bytes": f"{cube} is cut short: it holds 16 bytes where its header says 528",
            "all-axes": f"{cube} is the all-axes flux cube of a split grid"}[left]
    with pytest.raises(ValueError) as error:
        mesa_export.export_variant(variant, t.tmp / "out")
    message = str(error.value)
    assert message.startswith(f"The flux cube of variant 'full_grid' cannot be exported: {said}")
    assert message.endswith("Nothing was exported. Build it again with 'sed-tools rebuild'.") and "\n" not in message
    assert not (t.tmp / "out").exists()
    with pytest.raises(ValueError):
        fileio.copy_cube(cube, t.tmp / "copy.bin")
    assert not (t.tmp / "copy.bin").exists()
    # the whole cube is exported byte for byte, and one with bytes after its flux as well (read with a warning)
    for full in (whole, whole + b"tail"):
        cube.write_bytes(full)
        assert (mesa_export.export_variant(variant, t.tmp / "out") / "flux_cube.bin").read_bytes() == full
    assert sorted(p.name for p in (t.tmp / "out").iterdir()) == ["a.txt", "b.txt", "flux_cube.bin", "lookup_table.csv"]


@row
def export_variant_that_fails_while_writing_the_cube_leaves_no_partial_cube(t):
    """Run 4 (F3): flux_cube.bin was written in place, so a failure part-way left a cube cut short (0 bytes in run
    4's case) under the name MESA reads. It is written under a temporary name and renamed when complete."""
    grid = _build(_write_grid(t.tmp / "Plain", [("a.txt", 5000.0, 4.0, 0.0), ("b.txt", 6000.0, 4.0, 0.0)]))
    (variant,) = mesa_export.list_variants(grid)
    whole = (grid / "flux_cube.bin").read_bytes()
    for earlier in (None, b"an earlier export's cube"):
        out = t.tmp / f"out{earlier is not None}"
        if earlier:
            out.mkdir()
            (out / "flux_cube.bin").write_bytes(earlier)
        with t.mp.context() as mp:
            mp.setattr(fileio, "write_flux", lambda fh, flux: (_ for _ in ()).throw(OSError("disk full")))
            with pytest.raises(OSError, match="disk full"):
                mesa_export.export_variant(variant, out)
        assert sorted(p.name for p in out.iterdir()) == ["a.txt", "b.txt", *(["flux_cube.bin"] if earlier else []),
                                                         "lookup_table.csv"]
        assert earlier is None or (out / "flux_cube.bin").read_bytes() == earlier
        assert (mesa_export.export_variant(variant, out) / "flux_cube.bin").read_bytes() == whole


@row
def find_stellar_models_leaves_out_earlier_combine_outputs(t):
    from sed_tools.cube.combine import find_stellar_models

    two_grids = _golden_pair(t)
    _combine(two_grids, "omni")
    # A combine output whose lookup was rebuilt since is still found by its default name.
    shutil.copytree(KURUCZ, two_grids / "combined_models")
    # A lookup table that cannot be read as text is offered; loading it reports the problem
    (two_grids / "Odd").mkdir()
    (two_grids / "Odd" / "lookup_table.csv").write_bytes(b"\xff\xfe#file_name,teff\n")
    t.capsys.readouterr()
    found = find_stellar_models(str(two_grids))
    assert sorted(name for name, _ in found) == ["Kurucz2003all", "Kurucz2003all__alpha_04", "Odd"]
    assert ("Leaving out combined_models, omni: written by an earlier combine. "
            "To combine one again, name it explicitly.") in t.capsys.readouterr().out
    t.mp.setattr("sed_tools.cube.model.STELLAR_DIR_DEFAULT", two_grids)  # searched when no folder is given
    assert find_stellar_models() == found


@row
def non_interactive_combine_does_not_fold_in_the_previous_output(t):
    # The second run used to combine the two grids and combined_models: each spectrum twice.
    import matplotlib
    import pandas as pd

    from sed_tools.cli import run_combine_flow

    matplotlib.use("Agg")
    _planck_grid(t, "a", [(5000.0, 4.5, 0.0), (5500.0, 4.5, 0.0), (6000.0, 4.5, 0.0)])
    _planck_grid(t, "b", [(7000.0, 4.5, 0.0), (7500.0, 4.5, 0.0)])
    two_grids = t.tmp / "models"
    run_combine_flow(str(two_grids), interactive=False)
    run_combine_flow(str(two_grids), output_name="combined2", interactive=False)
    out = t.capsys.readouterr().out
    assert "Selected 2 spectral grids to combine:" in out and "- combined_models" not in out
    lookup = pd.read_csv(two_grids / "combined2" / "lookup_table.csv")
    assert len(lookup) == 5
    assert set(lookup["source_model"]) == {"a", "b"}


@row
def mesa_prepare_takes_a_combined_grid_as_it_is(t):
    # source_model and original_file differ on every row of a combined grid's lookup; they say where each
    # spectrum came from and are not variants of the grid.
    _planck_grid(t, "a", [(5000.0, 4.5, 0.0), (5500.0, 4.5, 0.0)])
    _planck_grid(t, "b", [(6000.0, 4.5, 0.0)])
    _combined_cubes(t, ["a", "b"])
    t.capsys.readouterr()
    answer(t.mp, "combined")  # the grid by its name in the menu
    mesa_export.run_interactive(base_dir=str(t.tmp / "models"))
    out = t.capsys.readouterr().out
    assert "Note" not in out and "variants over" not in out
    assert "has one flux_cube.bin for all its spectra and no variants to choose between" in out


@row
def combine_keeps_every_variant_of_an_extra_axis(t):
    # Extra axes used to be dropped: spectra that differ only in alpha met on one node, and the later overwrote the
    # earlier. The combination is split as the cube builder splits one grid, and a grid without the axis is in
    # every variant ("any value", as for log g).
    _planck_grid(t, "alpha", [(5000.0, 4.5, 0.0, 0.0), (5000.0, 4.5, 0.0, 0.4)],
                 columns=("teff", "logg", "metallicity", "alpha"))
    _planck_grid(t, "plain", [(6000.0, 4.5, 0.0)])
    cubes = _combined_cubes(t, ["alpha", "plain"])
    assert sorted(cubes) == ["combined_alpha_0p00", "combined_alpha_0p40"]
    assert all(sorted(ratios) == [(5000.0, 4.5, 0.0), (6000.0, 4.5, 0.0)] for ratios in cubes.values())
    combined = t.tmp / "models" / "combined"
    for variant, own in (("combined_alpha_0p00", "alpha_000000.txt,5000.0,4.5,0.0,0.0,alpha,s0.txt"),
                         ("combined_alpha_0p40", "alpha_000001.txt,5000.0,4.5,0.0,0.4,alpha,s1.txt")):
        assert (combined / variant / "lookup_table.csv").read_text().splitlines() == [
            "#file_name,teff,logg,meta,alpha,source_model,original_file", own,
            f"plain_000002.txt,6000.0,4.5,0.0,{own.split(',')[4]},plain,s0.txt"]
    assert fileio.is_all_axes(combined / ND) and not (combined / "flux_cube.bin").exists()  # as a split grid's
    assert [v.label for v in list_variants(combined)] == ["alpha_0.0", "alpha_0.4"]
    from sed_tools.api import SED as API  # which returns its all-axes model

    again = API.combine(["alpha", "plain"], output="again", model_root=t.tmp / "models", visualization=False)
    assert list(again.model().extra_axes) == ["alpha"]


@row
def combine_takes_a_column_with_one_value_throughout_for_no_axis(t):
    # NJM's bbody states conversion = "F_lambda = pi*B_lambda" on every row; combined with Husfeld (split by yhe) it
    # named every variant folder and was written on Husfeld's rows (review 24 Nov 2026, api.md 6).
    _planck_grid(t, "alpha", [(5000.0, 4.5, 0.0, 0.0), (5000.0, 4.5, 0.0, 0.4)],
                 columns=("teff", "logg", "metallicity", "alpha"))
    _planck_grid(t, "bb", [(6000.0, "pi")], columns=("teff", "conversion"))
    assert sorted(_combined_cubes(t, ["alpha", "bb"])) == ["combined_alpha_0p00", "combined_alpha_0p40"]
    assert "conversion" not in (t.tmp / "models" / "combined" / "lookup_table.csv").read_text()


# ----------------------------------------------------------------------
# photometry() takes a (name, path) tuple as one filter, several such tuples, and plain paths as before
# ----------------------------------------------------------------------
def _evaluated(t):
    """A SED at 5000 K, log g 4.5, [M/H] 0 from a 2 x 2 x 2 cube: one shape, scaled by Teff."""
    teff, logg, meta = [4000.0, 6000.0], [4.0, 5.0], [-0.5, 0.5]
    wave = np.arange(3000.0, 8001.0, 100.0)
    shape = np.exp(-((wave - 5500.0) / 2000.0) ** 2) + 0.1
    flux = np.array([[[te / 5000.0 * shape for _ in meta] for _ in logg] for te in teff])
    write_flux_cube(t.tmp / "flux_cube.bin", teff, logg, meta, wave, flux)
    return SEDModel(name="tiny", flux_cube_path=t.tmp / "flux_cube.bin")(5000.0, 4.5, 0.0)


def _bands(t):
    """Box filters johnson_v (5000-6000 Å) and johnson_b (4000-5000 Å)."""
    return tuple(_box_filter(t.tmp / f"johnson_{band}.dat", ANGSTROM, edges=(lo - 100, lo, lo + 1000, lo + 1100))
                 for band, lo in (("v", 5000.0), ("b", 4000.0)))


def magnitudes(results):
    return {name: result.magnitude for name, result in results.items()}


@row
def photometry_takes_a_single_name_path_tuple_as_one_filter(t):
    evaluated, (v, _) = _evaluated(t), _bands(t)
    plain = magnitudes(evaluated.photometry(v))
    assert magnitudes(evaluated.photometry(("V", v))) == {"V": plain["johnson_v"]}
    assert magnitudes(evaluated.photometry(("V", str(v)))) == {"V": plain["johnson_v"]}


@row
def photometry_takes_several_name_path_tuples(t):
    evaluated, (v, b) = _evaluated(t), _bands(t)
    plain = magnitudes(evaluated.photometry(v, b))
    expected = {"V": plain["johnson_v"], "B": plain["johnson_b"]}
    assert magnitudes(evaluated.photometry(("V", v), ("B", b))) == expected
    assert magnitudes(evaluated.photometry((("V", v), ("B", b)))) == expected  # one tuple of specs


@row
def photometry_keeps_apart_the_bands_of_two_sets_that_share_a_name(t):
    # photometry("Johnson", "2MASS") gave one J, 2MASS's having replaced Johnson's (notebooks review, 24 Nov 2026).
    evaluated = _evaluated(t)
    one, two = (_box_filter(t.tmp / name / "J.dat", ANGSTROM, edges=(lo - 100, lo, lo + 1000, lo + 1100))
                for name, lo in (("One", 4000.0), ("Two", 6000.0)) if (t.tmp / name).mkdir() is None)
    both = magnitudes(evaluated.photometry(one.parent, two.parent))
    alone = [magnitudes(evaluated.photometry(curve))["J"] for curve in (one, two)]
    assert both == {"One/J": alone[0], "Two/J": alone[1]}
    assert both["One/J"] != both["Two/J"]
    assert list(evaluated.photometry(one, one.parent)) == ["J"]  # one file asked for twice is one curve
    # Two curves whose folders share a name too cannot be told apart that way
    (t.tmp / "x" / "One").mkdir(parents=True)
    other = shutil.copy2(one, t.tmp / "x" / "One" / "J.dat")
    with pytest.raises(ValueError, match="Two filters would both be reported as 'One/J'; name one with a"):
        evaluated.photometry(one, other)
    assert magnitudes(evaluated.photometry(("J1", one), ("J2", other))) == {"J1": alone[0], "J2": alone[0]}


@row
def photometry_gives_st_magnitudes_and_refuses_another_system(t):
    evaluated, (v, _) = _evaluated(t), _bands(t)
    st = evaluated.photometry(v, system="st")["johnson_v"]
    assert st.system == "ST" and st.magnitude == -2.5 * math.log10(st.flux_density / 3.631e-9)
    with pytest.raises(ValueError, match="Photometric system must be 'AB', 'ST' or 'Vega'"):
        evaluated.photometry(v, system="XY")


@row
def photometry_table_gives_each_star_the_magnitudes_photometry_gives_it(t):
    # Nill, 11 Nov 2026 (P1): one call for a table of stars, for pipelines.
    from sed_tools import photometry_table

    _evaluated(t)
    (t.tmp / "stellar" / "tiny").mkdir(parents=True)
    shutil.move(t.tmp / "flux_cube.bin", t.tmp / "stellar" / "tiny" / "flux_cube.bin")
    v, b = _bands(t)
    vega = t.tmp / "vega.txt"
    vega.write_text("".join(f"{w} {1e-9 * (1 + w / 1e4)}\n" for w in range(3000, 8001, 100)))
    stars = [{"id": "a", "teff": 4500.0, "logg": 4.2, "metallicity": -0.3},
             {"id": "b", "teff": 9000.0, "logg": 4.8, "metallicity": 0.1}]  # 9000 K: clamped to 6000 K
    table = photometry_table(stars, "tiny", [v, b], ("ab", "ST", "Vega"), model_root=t.tmp / "stellar",
                             vega_spectrum=vega)
    bands = [f"johnson_{x}_{s}" for x in "vb" for s in ("AB", "ST", "Vega")]
    assert list(table.columns) == ["id", "teff", "logg", "metallicity", *bands]
    model = SEDModel("tiny", t.tmp / "stellar" / "tiny" / "flux_cube.bin")
    for star, row in zip(stars, table.to_dict("records")):
        sed = model(star["teff"], star["logg"], star["metallicity"])
        for system in ("AB", "ST", "Vega"):
            for band, result in sed.photometry(v, b, system=system, vega_spectrum=vega).items():
                assert row[f"{band}_{system}"] == result.magnitude, (star["id"], band, system)
    # radius and distance together: apparent magnitudes; one system and one filter as plain strings
    apparent = photometry_table({"teff": [4500.0], "logg": [4.2], "metallicity": [-0.3], "radius": [2.0],
                                 "distance": [10.0]}, t.tmp / "stellar" / "tiny", str(v), "AB")
    assert apparent["johnson_v_AB"][0] == pytest.approx(
        table["johnson_v_AB"][0] - 5 * math.log10(2.0 * RSUN_TO_M / (10.0 * PC_TO_M)), rel=1e-12)
    with pytest.raises(ValueError, match="Requested Teff=9000.0 is outside the grid range"):
        photometry_table(stars, "tiny", v, model_root=t.tmp / "stellar", fill_gaps=False)


#: name: (the table of stars, the ValueError's message). Final review, R5: a missing column was a KeyError (a
#: traceback from sed-tools photometry); a blank or text value stopped the table without saying which star, or
#: passed unseen on an axis of one value; a column named as a result column came back twice.
_STAR_B = {"id": "b", "teff": 5000.0, "logg": 4.5, "metallicity": 0.0}
TABLE_REFUSALS = {
    "photometry_table_names_a_missing_logg_column": (
        [{"id": "a", "teff": 5000.0, "metallicity": 0.0}],
        r"^The table of stars has no logg column: it needs teff, logg, metallicity \(its columns: id, teff, "
        r"metallicity\)$"),
    "photometry_table_names_every_missing_column": (
        [{"Teff": 5000.0, "logg": 4.5}], r"has no teff or metallicity column.*its columns: Teff, logg"),
    "photometry_table_names_the_star_with_a_blank_teff": (
        [_STAR_B, {**_STAR_B, "teff": None}],
        r"^Star 2 of the table \(teff=nan, logg=4\.5, metallicity=0\.0\): teff, logg, metallicity must each be a "
        r"number$"),
    "photometry_table_names_the_star_with_a_text_teff": (
        [_STAR_B, _STAR_B, {**_STAR_B, "teff": "hot"}],
        r"^Star 3 of the table \(teff='hot', logg=4\.5, metallicity=0\.0\): could not convert string to float"),
    "photometry_table_names_the_star_with_a_blank_value_on_an_axis_of_one_value": (
        [{**_STAR_B, "metallicity": float("nan")}], r"^Star 1 of the table \(.*metallicity=nan\)"),
    "photometry_table_refuses_a_column_named_as_a_result_column": (
        [{**_STAR_B, "johnson_v_AB": 1.0}],
        r"^The table of stars already has a column named johnson_v_AB, which is the name of a magnitude column"),
}


def _table_refuses(t, stars, message):
    from sed_tools import photometry_table

    wave = np.arange(3000.0, 8001.0, 100.0)
    write_flux_cube(t.tmp / "stellar" / "tiny" / "flux_cube.bin", [4000.0, 6000.0], [4.0, 5.0], [0.0], wave,
                    np.ones((2, 2, 1, wave.size)))
    with pytest.raises(ValueError, match=message):
        photometry_table(stars, "tiny", _bands(t)[0], model_root=t.tmp / "stellar")


@row
def interpolation_reads_the_nodes_it_uses_and_copies_no_more_of_the_cube(t):
    # Each star's spectrum copied the whole cube six times (np.take on the cube as read, which is not contiguous):
    # 0.2 s a star on a 65 MB cube in sed-tools photometry (final review, R5). The numbers are np.take's, bit for bit.
    import tracemalloc

    rng = np.random.default_rng(5)
    teff, logg, meta = np.linspace(4000, 9000, 20), np.linspace(3, 5, 5), [-1.0, 0.0, 0.5]
    wl = np.linspace(1e3, 1e4, 400)
    write_flux_cube(t.tmp / "cube.bin", teff, logg, meta, wl, rng.uniform(1.0, 2.0, size=(20, 5, 3, 400)))
    cube = FluxCube.from_file(str(t.tmp / "cube.bin"))
    assert not cube.flux.flags.c_contiguous
    points = [(5555.0, 4.1, -0.3), (4000.0, 3.0, -1.0), (9000.0, 5.0, 0.5), (float(teff[7]), 3.5, 0.0)]
    tracemalloc.start()
    spectra = [cube.interpolate_spectrum(*point)[1] for point in points]
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < cube.flux.nbytes / 2, (peak, cube.flux.nbytes)  # was 1.26 times the cube

    def hermite(values, grid, x):
        """The interpolation along the first axis as it was written, with np.take."""
        i = max(0, min(int(np.searchsorted(grid, x) - 1), len(grid) - 2))
        h = grid[i + 1] - grid[i]
        s = (x - grid[i]) / h

        def slope(k):
            lo, hi = max(k - 1, 0), min(k + 1, len(grid) - 1)
            return (np.take(values, hi, axis=0) - np.take(values, lo, axis=0)) / (grid[hi] - grid[lo])

        return ((2 * s**3 - 3 * s**2 + 1) * np.take(values, i, axis=0) + (s**3 - 2 * s**2 + s) * h * slope(i)
                + (-2 * s**3 + 3 * s**2) * np.take(values, i + 1, axis=0) + (s**3 - s**2) * h * slope(i + 1))

    for point, spectrum in zip(points, spectra):
        expected = cube.flux
        for grid, x in zip((cube.teff_grid, cube.logg_grid, cube.meta_grid), point):
            expected = hermite(expected, grid, x)
        assert spectrum.tobytes() == expected.tobytes(), point
    # a cube of one node gives its spectrum as a copy, not as a view of the cube
    write_flux_cube(t.tmp / "one.bin", [5000.0], [4.0], [0.0], wl, np.ones((1, 1, 1, 400)))
    one = FluxCube.from_file(str(t.tmp / "one.bin"))
    one.interpolate_spectrum(5000.0, 4.0, 0.0)[1][:] = 7.0
    assert (one.flux == 1.0).all()


#: name: whether the grid's spectra hold negative samples (5 % of the local flux, as R3's test grid S1).
CUBE_WRITERS = {
    "every_cube_writer_writes_0_for_a_negative_flux_value_and_leaves_the_spectrum_files_as_they_are": True,
    "every_cube_writer_writes_a_cube_without_negative_values_to_the_same_bytes_as_before": False,
}


def _cube_writers(t, negative):
    # 0.7.0 stored a negative sample as it is (Q12, 25 Nov 2026), and MESA main and the photon-counting branch
    # stopped on such a cube (MESA_ERROR linear_interp.f90:230; R3 S1). Nill, 9 Dec 2026: every writer of a
    # flux_cube.bin writes 0 for a negative value. The writers: the build, combine, the densifier and the variant
    # export. Zeros and positive values are written as before, so a cube without negatives has the same bytes.
    from sed_tools.api import SED as API
    from sed_tools.photometry import resample_to_grid

    rng = np.random.default_rng(11)
    wl = np.linspace(3000.0, 9000.0, 31)
    nodes = [(teff, logg) for teff in (5000.0, 6000.0) for logg in (4.0, 5.0)]
    samples = rng.uniform(1.0, 2.0, size=(4, wl.size)) * 1e6
    samples[:, 20] = 0.0  # a zero sample stays zero
    if negative:
        samples[0, 3:9:2] *= -0.05
        samples[3, 4] *= -0.05
    grid = _write_grid(t.tmp / "models" / "G", [(f"s{i}.txt", *node, 0.0) for i, node in enumerate(nodes)])
    for i, spectrum in enumerate(samples):
        np.savetxt(grid / f"s{i}.txt", np.column_stack([wl, spectrum]))
    files = {path.name: path.read_bytes() for path in grid.glob("*.txt")}
    as_stored = np.array([resample_to_grid(wl, spectrum, wl) for spectrum in samples]).reshape(2, 2, 1, wl.size)
    assert (as_stored < 0).any() == negative and (as_stored < 0).sum() == (4 if negative else 0)
    expected = np.where(as_stored < 0, 0.0, as_stored)
    axes = ([5000.0, 6000.0], [4.0, 5.0], [0.0], wl)

    def cube_bytes(flux, teff=axes[0]):
        write_flux_cube(t.tmp / "expected.bin", teff, *axes[1:], flux)
        return (t.tmp / "expected.bin").read_bytes()

    # the build: 0 at exactly the negative samples, every other value as it was written before
    assert (_build(grid) / "flux_cube.bin").read_bytes() == cube_bytes(expected)
    assert ((expected == 0) == (as_stored <= 0)).all()
    # combine, with a second grid at other Teffs
    other = _write_grid(t.tmp / "models" / "H", [(f"h{i}.txt", teff, logg, 0.0)
                                                 for i, (teff, logg) in enumerate([(7000.0, 4.0), (7000.0, 5.0)])])
    for i in range(2):
        np.savetxt(other / f"h{i}.txt", np.column_stack([wl, np.full(wl.size, 3e6)]))
    _build(other)
    API.combine(["G", "H"], output="GH", model_root=t.tmp / "models", visualization=False)
    combined = fileio.load(t.tmp / "models" / "GH" / "flux_cube.bin")[4].transpose(3, 2, 1, 0)
    assert combined[:2].tobytes() == expected.tobytes() and not (combined < 0).any()
    # a cube an earlier version wrote, its negative samples as they are: the densifier and the variant export
    old = t.tmp / "old" / "flux_cube.bin"
    write_flux_cube(old, *axes, as_stored)
    shutil.copy2(grid / "lookup_table.csv", old.parent / "lookup_table.csv")
    for name, data in files.items():
        (old.parent / name).write_bytes(data)
    densify_grid(str(old), str(t.tmp / "dense" / "flux_cube.bin"), teff_spacing=500.0)
    teff, _, _, _, dense = fileio.load(t.tmp / "dense" / "flux_cube.bin")
    assert teff.tolist() == [5000.0, 5500.0, 6000.0] and not (dense < 0).any()
    assert dense.transpose(3, 2, 1, 0)[::2].tobytes() == expected.tobytes()
    exported = mesa_export.export_variant(list_variants(old.parent)[0], t.tmp / "exported")
    assert (exported / "flux_cube.bin").read_bytes() == cube_bytes(expected)
    assert (old.read_bytes() == cube_bytes(expected)) == (not negative)  # the source cube is not rewritten
    # a cube with bytes after its flux (read with a warning) is exported whole, in parts of any size
    old.write_bytes(old.read_bytes() + b"tail")
    fileio.copy_cube(old, t.tmp / "copied.bin", part_bytes=100)
    assert (t.tmp / "copied.bin").read_bytes() == cube_bytes(expected) + b"tail"
    # no spectrum file was changed
    for folder in (grid, old.parent, exported):
        assert {path.name: path.read_bytes() for path in folder.glob("*.txt")} == files


#: A cube of Teff 4000 to 8000 K by log g 2 to 5 with a ragged edge: no model at 7000 and 8000 K with log g 2 or 3.
#: name: (the star's Teff and log g, what it gets). "hermite" is the cubic Hermite as it was, bit for bit; a dict
#: gives the weight of each filled corner of the star's cell (Teff, log g), which sum to 1; None is no value (NaN).
EMPTY_POINTS = {
    "a_star_on_a_ragged_edge_gets_the_linear_value_of_its_cells_filled_corners": (
        (6500.0, 3.25), {(6000.0, 3.0): 0.375 / 0.625, (6000.0, 4.0): 0.125 / 0.625, (7000.0, 4.0): 0.125 / 0.625}),
    "a_star_whose_cell_is_complete_but_whose_wider_stencil_reaches_an_empty_point_gets_the_linear_value": (
        (5500.0, 3.5), {(5000.0, 3.0): 0.25, (5000.0, 4.0): 0.25, (6000.0, 3.0): 0.25, (6000.0, 4.0): 0.25}),
    "a_star_whose_filled_corners_carry_half_of_the_weight_gets_their_linear_value": (
        (6500.0, 2.5), {(6000.0, 2.0): 0.5, (6000.0, 3.0): 0.5}),
    "a_star_whose_filled_corners_carry_less_than_half_of_the_weight_gets_no_value": ((6600.0, 2.5), None),
    "a_star_in_a_cell_with_no_filled_corner_gets_no_value": ((7500.0, 2.5), None),
    "a_star_on_an_empty_grid_point_gets_no_value": ((7000.0, 3.0), None),
    "a_star_away_from_empty_points_is_unchanged_bit_for_bit": ((4400.0, 4.6), "hermite"),
    "a_star_on_a_filled_grid_point_beside_an_empty_one_gets_that_points_spectrum": ((7000.0, 4.0), "hermite"),
}


def _beside_empty(t, star, expected):
    # The empty points were mixed in as zeros: a star beside one came out too faint (by 1.4 mag at the 90th
    # percentile of the research's test stars) and one on it got inf. Nill chose the rule on 9 Dec 2026
    # (empty-grid-points-research.md, option (b) with the half-weight limit).
    import pandas as pd

    from support import run_cli

    rng = np.random.default_rng(3)
    teff, logg, wl = np.arange(4000.0, 8001.0, 1000.0), np.arange(2.0, 5.1, 1.0), np.arange(3000.0, 8001.0, 100.0)
    flux = rng.uniform(1.0, 2.0, size=(5, 4, 1, wl.size))
    flux[3:, :2] = 0.0
    path = t.tmp / "stellar" / "ragged" / "flux_cube.bin"
    write_flux_cube(path, teff, logg, [0.0], wl, flux)
    before = path.read_bytes()
    cube = FluxCube.from_file(str(path))
    spectrum = cube.interpolate_spectrum(*star, 0.0)[1]
    hermite = cube.flux
    for grid, x in zip((cube.teff_grid, cube.logg_grid, cube.meta_grid), (*star, 0.0)):
        hermite = cube._hermite_interp_axis(hermite, grid, x, axis=0)
    if expected == "hermite":
        assert spectrum.tobytes() == np.array(hermite).tobytes() and np.isfinite(spectrum).all()
    elif expected is None:
        assert np.isnan(spectrum).all()
    else:
        assert sum(expected.values()) == pytest.approx(1.0, abs=1e-15)
        linear = sum(weight * flux[list(teff).index(te), list(logg).index(lg), 0] for (te, lg), weight in expected.items())
        np.testing.assert_allclose(spectrum, linear, rtol=1e-12, atol=0)  # an independent sum: not to the bit
        assert not np.allclose(spectrum, hermite, rtol=1e-3)  # not the Hermite with the zeros mixed in
    # the table command: a magnitude from that spectrum, or an empty one (null in JSON) where there is no value
    v = _box_filter(t.tmp / "V.dat", ANGSTROM, edges=(4900.0, 5000.0, 6000.0, 6100.0))
    (t.tmp / "stars.csv").write_text(f"teff,logg,metallicity\n{star[0]},{star[1]},0\n")
    argv = ("photometry", str(t.tmp / "stars.csv"), "--grid", "ragged", "--base", str(t.tmp / "stellar"),
            "--filters", str(v))
    assert run_cli(t.mp, *argv) == 0
    printed = t.capsys.readouterr().out
    magnitude = pd.read_csv(io.StringIO(printed))["V_AB"][0]
    assert run_cli(t.mp, *argv, "--json") == 0
    as_json = json.loads(t.capsys.readouterr().out)[0]["V_AB"]
    if expected is None:
        assert printed.splitlines()[1].endswith(",0,") and np.isnan(magnitude) and as_json is None
    else:
        # three routes to one number (the CSV read by pandas, the JSON, the API): to a relative 1e-12, not exactly,
        # because pandas before 3.0 reads a printed number to within one unit in the last place (CI on Python 3.10)
        own = SEDModel("ragged", path)(*star, 0.0).photometry(("V", v))["V"].magnitude
        assert np.isfinite(own) and [magnitude, as_json] == pytest.approx([own, own], rel=1e-12, abs=0)
    assert path.read_bytes() == before  # the file MESA reads is not touched


@row
def photometry_table_takes_a_split_grids_extra_axes_from_their_columns(t):
    from sed_tools import photometry_table
    from sed_tools.api import SED as API

    _split_grid(t)
    v = _box_filter(t.tmp / "V.dat", ANGSTROM)
    stars = {"name": ["x", "y"], "teff": [5500.0, 5750.0], "logg": [4.5, 4.0], "metallicity": [0.0, 0.0],
             "Alpha": [0.4, 0.0]}
    table = photometry_table(stars, "KuruczAlpha", v, model_root=t.tmp / "stellar")
    sed = API.local("KuruczAlpha", model_root=t.tmp / "stellar")
    assert list(table["V_AB"]) == [sed(5500.0, 4.5, 0.0, alpha=0.4).photometry(v)["V"].magnitude,
                                   sed(5750.0, 4.0, 0.0, alpha=0.0).photometry(v)["V"].magnitude]
    # Without the column the table is told what it needs, in the table's own terms: it said "needs a value for
    # each of its extra axes, by keyword: alpha", and the photometry command has no keywords.
    said = ("The table of stars has no alpha column, and KuruczAlpha is split by alpha (0 to 0.4): add a column of "
            "that name with each star's value, or give one variant as the grid (KuruczAlpha/<variant folder>)")
    import pandas as pd

    three = pd.DataFrame({k: stars[k] for k in ("teff", "logg", "metallicity")})
    with pytest.raises(ValueError) as refused:
        photometry_table(three, "KuruczAlpha", v, model_root=t.tmp / "stellar")
    assert str(refused.value) == said
    three.to_csv(t.tmp / "stars.csv", index=False)
    assert run_cli(t.mp, "photometry", str(t.tmp / "stars.csv"), "--grid", "KuruczAlpha", "--filters", str(v),
                   "--base", str(t.tmp / "stellar")) == 1
    assert t.capsys.readouterr().err.endswith(f"sed-tools: error: {said}\n")


@row
def a_lone_pair_of_names_stays_two_filters(t):
    # ("V", "B") must not become filter "B" labelled "V": only a path makes a (name, path) spec.
    from sed_tools.cube.model import _normalize_filter_sequence

    v, _ = _bands(t)
    assert _normalize_filter_sequence([("V", "B")]) == ["V", "B"]
    assert _normalize_filter_sequence([("V", str(v))]) == [("V", str(v))]
    assert _normalize_filter_sequence([("V", v)]) == [("V", v)]


@row
def photometry_plain_paths_and_sequences_of_them_are_unchanged(t):
    evaluated, (v, b) = _evaluated(t), _bands(t)
    plain = magnitudes(evaluated.photometry(str(v), str(b)))
    assert set(plain) == {"johnson_v", "johnson_b"}
    assert plain["johnson_v"] != plain["johnson_b"]
    assert magnitudes(evaluated.photometry(v, b)) == plain
    assert magnitudes(evaluated.photometry([str(v), str(b)])) == plain
    assert magnitudes(evaluated.photometry((v, b))) == plain  # Paths, so not a (name, path) spec


# ----------------------------------------------------------------------
# The flux cube tool's prompts: which cube, which Vega spectrum, the stellar radius; the whole tool
# ----------------------------------------------------------------------
TOOL_WL = np.linspace(3000.0, 9000.0, 61)


def _searched_only_here(t):
    """The cube and Vega searches see an empty working directory and data directory, and no environment hints."""
    import matplotlib

    matplotlib.use("Agg")
    (t.tmp / "work").mkdir()
    t.mp.chdir(t.tmp / "work")
    t.mp.setattr("sed_tools.cube.model.DATA_DIR_DEFAULT", t.tmp / "data")
    for variable in ("SED_FLUX_CUBE", "SED_FLUX_CUBE_DIR", "SED_VEGA_SPECTRUM"):
        t.mp.delenv(variable, raising=False)


def _tool_grid(t):
    """grids/g/flux_cube.bin (flat spectra at two Teff and two log g), with filters B and V in grids/filters/Sys;
    the searches look only in the row's folder."""
    _searched_only_here(t)
    flux = np.ones((2, 2, 1, TOOL_WL.size)) * np.array([1.0, 2.0])[:, None, None, None]
    write_flux_cube(t.tmp / "grids" / "g" / "flux_cube.bin", [5000.0, 6000.0], [4.0, 4.5], [0.0], TOOL_WL, flux)
    system = t.tmp / "grids" / "filters" / "Sys"
    system.mkdir(parents=True)
    for band, (lo, hi) in {"B": (4000, 5000), "V": (5000, 6000)}.items():
        (system / f"{band}.dat").write_text(f"Wavelength,Transmission\n{lo - 100},0\n{lo},1\n{hi},1\n{hi + 100},0\n")
    return t.tmp / "grids" / "g"


@row
def the_cube_search_skips_a_file_where_it_looks_for_folders(t):
    # A file named like a default search folder (here ./data) was offered as a flux cube (Nill, 25 Nov 2026).
    _searched_only_here(t)
    (t.tmp / "work" / "data").write_text("not a cube\n")
    write_flux_cube(t.tmp / "work" / "models" / "g" / "flux_cube.bin", [5000.0], [4.0], [0.0], TOOL_WL,
                    np.ones((1, 1, 1, TOOL_WL.size)))
    found = tool.discover_flux_cube_files()
    assert (t.tmp / "work" / "models" / "g" / "flux_cube.bin").resolve() in found
    assert (t.tmp / "work" / "data").resolve() not in found


def _write_vega(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack([TOOL_WL, np.full(TOOL_WL.size, 3.0)]))
    return path


@row
def several_flux_cubes_are_offered_by_number(t):
    grid = _tool_grid(t)
    other = t.tmp / "grids" / "h" / "flux_cube.bin"
    other.parent.mkdir()
    other.write_bytes((grid / "flux_cube.bin").read_bytes())
    answer(t.mp, "2")
    assert tool.prompt_for_flux_cube_path([t.tmp / "grids"]) == other.resolve()
    assert "Discovered flux cube files:" in t.capsys.readouterr().out
    # not listed, or a path with no cube (which says so): it asks again
    prompts = answer(t.mp, "3", "", str(t.tmp / "nowhere"), "2")  # Enter marks no default: it stopped the tool
    assert tool.prompt_for_flux_cube_path([t.tmp / "grids"]) == other.resolve()
    assert prompts == ["[1-2, a path, 0/q/b = quit] > "] * 4
    out = t.capsys.readouterr().out
    assert out.count("  Valid answers: 1-2, a path, 0/q/b = quit.\n") == 3
    for back in "0qb":  # the tool has no list before this one: it stops
        answer(t.mp, back)
        with pytest.raises(SystemExit, match="No flux cube selected; aborting."):
            tool.prompt_for_flux_cube_path([t.tmp / "grids"])
    assert f"Flux cube path '{t.tmp / 'nowhere'}' does not exist\n" in out
    answer(t.mp, str(grid))  # or a path: a folder holding one cube
    assert tool.prompt_for_flux_cube_path([t.tmp / "grids"]) == grid / "flux_cube.bin"
    # a folder holding both, or none, is no answer
    with pytest.raises(FileNotFoundError, match="Multiple flux_cube.bin files found; please specify one explicitly:\n  "
                                                f"{grid / 'flux_cube.bin'}\n  {other}$"):
        tool.resolve_flux_cube_path(str(t.tmp / "grids"))
    with pytest.raises(FileNotFoundError, match="No flux_cube.bin found under directory"):
        tool.resolve_flux_cube_path(str(t.tmp / "grids" / "filters"))


@row
def with_no_flux_cube_found_a_path_is_asked_for_until_it_holds_a_cube(t):
    grid = _tool_grid(t)
    answer(t.mp, str(grid / "flux_cube.bin"))
    assert tool.prompt_for_flux_cube_path() == grid / "flux_cube.bin"
    prompts = answer(t.mp, "missing", str(grid / "flux_cube.bin"))  # a path with no cube says so and asks again
    assert tool.prompt_for_flux_cube_path() == grid / "flux_cube.bin"
    assert prompts == ["Enter path to flux_cube.bin (or 'q' to quit): "] * 2
    assert t.capsys.readouterr().out == (
        "Flux cube path 'missing' does not exist\n"
        "  Enter the path of a flux_cube.bin, or of the folder that holds one, or q to quit.\n")
    for reply in ("", "q"):
        answer(t.mp, reply)
        with pytest.raises(SystemExit, match="No flux cube selected; aborting."):
            tool.prompt_for_flux_cube_path()


@row
def several_filter_systems_are_offered_by_number(t):
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    entries = [("Gaia/G.dat", t.tmp / "G.dat"), ("Johnson/B.dat", t.tmp / "B.dat"), ("Johnson/V.dat", t.tmp / "V.dat")]
    answer(t.mp, "3")
    assert tool.prompt_for_filter_system(entries, None) == ("Johnson", entries[1:])
    # "All systems" was an extra entry numbered 0; it is item 1, and Enter still gives it
    assert ("  1) All systems  [Enter]\n  2) Gaia (1 filters)\n  3) Johnson (2 filters)\n"
            in t.capsys.readouterr().out)
    for reply in ("", "1", "ALL", "a", "*"):
        answer(t.mp, reply)
        assert tool.prompt_for_filter_system(entries, None) == (None, entries), reply
    t.capsys.readouterr()
    prompts = answer(t.mp, "4", "x", "2")  # not listed: it asks again
    assert tool.prompt_for_filter_system(entries, None) == ("Gaia", entries[:1])
    assert prompts == ["[1-3, all, Enter = 1, 0/q/b = quit] > "] * 3
    assert t.capsys.readouterr().out.count("  Valid answers: 1-3, all, Enter = 1, 0/q/b = quit.\n") == 2
    for back in "0qb":  # 0 was "All systems"; it leaves the list, as everywhere, and the tool stops
        answer(t.mp, back)
        with pytest.raises(SystemExit, match="No filter system selected; aborting."):
            tool.prompt_for_filter_system(entries, None)


@row
def the_split_question_numbers_its_choices_and_asks_again(t):
    # Anything but "s" aborted, Enter and a typo included.
    model = _two_variant_grid(t.tmp / "Grid")
    t.mp.setattr(pcf, "SPLIT_THRESHOLD", 1)
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    prompts = answer(t.mp, "", "y", "2")
    _build(model)
    out = t.capsys.readouterr().out
    assert ("  1) Split all 2 combinations into subgrid directories\n  2) Abort — no flux cube built\n"
            "  Valid answers: 1-2, 0/q/b = back.\n") in out
    assert prompts == ["[1-2, 0/q/b = back] > "] * 3
    assert "Aborted. No flux cube built." in out and not list(model.glob("Grid_*"))
    answer(t.mp, "1")
    _build(model)
    assert all((model / f"Grid_alpha_{a}" / "flux_cube.bin").is_file() for a in ("0p00", "0p40"))


@row
def mesa_prepare_without_a_terminal_exits_2_at_its_first_question(t):
    base = _variant_grid(t)
    t.mp.setattr("sys.stdin", io.StringIO("9\n"))
    assert run_cli(t.mp, "mesa_prepare", "--base", str(base)) == 2, "a question nobody can answer is not repeated"
    assert "sed-tools mesa_prepare: error: it asked a question with no terminal attached" in t.capsys.readouterr().err


@row
def the_flux_cube_tool_asks_again_and_numbers_the_magnitude_systems(t):
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    prompts = answer(t.mp, "ten pc", "", "10 pc")  # no number: it raised ValueError, or IndexError for Enter
    assert tool.prompt_distance_m() == 10 * PC_TO_M and len(prompts) == 3
    assert t.capsys.readouterr().out.count(DISTANCE_UNITS_LINE) == 2
    assert prompts[0] == "Enter distance (units: pc, kpc, Mpc, ly, AU, km, m, cm; default pc): "
    prompts = answer(t.mp, "hot", "", "5777")
    assert tool.prompt_for_parameter("effective temperature", "K", np.array([5000.0, 6000.0]), None) == 5777.0
    assert len(prompts) == 3 and t.capsys.readouterr().out.count("  Enter a number.\n") == 2
    prompts = answer(t.mp, "perhaps", "y")  # anything but y or yes was no
    assert tool.prompt_scale_choice() is True and len(prompts) == 2
    answer(t.mp, "")
    assert tool.prompt_scale_choice() is False
    t.capsys.readouterr()
    answer(t.mp, "")
    assert tool.prompt_for_photometric_system(None) == "AB"
    assert t.capsys.readouterr().out == "Compute magnitudes in which system?\n  1) AB  [Enter]\n  2) Vega\n"
    prompts = answer(t.mp, "3", "2")  # any other answer raised KeyError
    assert tool.prompt_for_photometric_system(None) == "Vega"
    assert prompts == ["[1-2, Enter = 1, 0/q/b = quit] > "] * 2
    for back in "0qb":
        answer(t.mp, back)
        with pytest.raises(SystemExit, match="No photometric system selected; aborting."):
            tool.prompt_for_photometric_system(None)
    answer(t.mp, "vega")
    assert tool.prompt_for_photometric_system(None) == "Vega"
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: False))
    answer(t.mp)  # without a terminal a question with a default is not asked
    assert tool.prompt_for_photometric_system(None) == "AB" and tool.prompt_scale_choice() is False
    entries = [("Gaia/G.dat", t.tmp / "G.dat"), ("Johnson/B.dat", t.tmp / "B.dat")]
    assert tool.prompt_for_filter_system(entries, None) == (None, entries)


@row
def a_vega_spectrum_given_or_hinted_is_used(t):
    cube = _tool_grid(t) / "flux_cube.bin"
    vega = _write_vega(t.tmp / "ref" / "my_vega.dat")
    assert tool.resolve_vega_spectrum_path(str(vega), cube) == vega.resolve()
    assert tool.resolve_vega_spectrum_path(None, cube, [vega]) == vega.resolve()
    assert tool.resolve_vega_spectrum_path(None, cube, [vega.parent]) == vega.resolve()  # a folder is searched
    band = vega.parent / "B.dat"
    band.write_text("4000 1\n")
    assert tool.resolve_vega_spectrum_path(None, cube, [band]) == vega.resolve()  # and a filter file's folder
    t.mp.setenv("SED_VEGA_SPECTRUM", str(vega))
    assert tool.resolve_vega_spectrum_path(None, cube) == vega.resolve()


@row
def vega_spectra_near_the_cube_are_found_and_offered_by_number(t):
    grid = _tool_grid(t)
    cube = grid / "flux_cube.bin"
    with pytest.raises(FileNotFoundError, match="Could not locate a Vega reference spectrum."):
        tool.resolve_vega_spectrum_path(None, cube)
    first = _write_vega(grid / "vega.dat")
    assert tool.resolve_vega_spectrum_path(None, cube) == first.resolve()
    second = _write_vega(grid.parent / "alpha_lyr_vega.txt")
    answer(t.mp, "2")  # listed nearest first
    assert tool.resolve_vega_spectrum_path(None, cube) == second.resolve()
    assert "Discovered potential Vega spectra:" in t.capsys.readouterr().out
    prompts = answer(t.mp, "x", "3", "", "1")  # not listed: it asks again
    assert tool.resolve_vega_spectrum_path(None, cube) == first.resolve()
    assert prompts == ["[1-2, 0/q/b = quit] > "] * 4
    assert t.capsys.readouterr().out.count("  Valid answers: 1-2, 0/q/b = quit.\n") == 3
    for back in "0qb":  # the list had no way out
        answer(t.mp, back)
        with pytest.raises(SystemExit, match="No Vega spectrum selected; aborting."):
            tool.resolve_vega_spectrum_path(None, cube)


#: name: (what is typed, the radius in metres). A bare number is in R☉, as the prompt says (it was taken as metres).
RADII = {"radius_prompt_takes_a_bare_number_in_solar_radii_1_5": ("1.5", 1.5 * RSUN_TO_M),
         "radius_prompt_takes_a_bare_number_in_solar_radii_7e8_m": ("7e8 m", 7e8)}

DISTANCE_UNITS_LINE = "  Enter a number, then pc, kpc, Mpc, ly, AU, km, m or cm (no unit: pc).\n"
RADIUS_UNITS_LINE = "  Enter a number, then Rsun, Rjup, Rearth, km, m or cm (no unit: Rsun).\n"

#: (the question, what is typed, the length in metres): every unit the two questions list, in its usual spelling
#: and in another case. Any other unit was read as metres ("10 kpc" was 10 m).
LENGTHS = (
    ("distance", "10", 10 * PC_TO_M), ("distance", "10 pc", 10 * PC_TO_M), ("distance", "10 kpc", 1e4 * PC_TO_M),
    ("distance", "2 Mpc", 2e6 * PC_TO_M), ("distance", "2 mpc", 2e6 * PC_TO_M),
    ("distance", "4.2 ly", 4.2 * 9.4607304725808e15), ("distance", "1 AU", 1.495978707e11),
    ("distance", "1 au", 1.495978707e11), ("distance", "3 km", 3e3), ("distance", "3.1e17 m", 3.1e17),
    ("distance", "5 cm", 0.05), ("distance", "10 KPC", 1e4 * PC_TO_M),
    ("radius", "2", 2 * RSUN_TO_M), ("radius", "2 Rsun", 2 * RSUN_TO_M), ("radius", "2 rsun", 2 * RSUN_TO_M),
    ("radius", "1 R☉", RSUN_TO_M), ("radius", "1 R_sun", RSUN_TO_M), ("radius", "1 Rjup", 7.1492e7),
    ("radius", "1 Rearth", 6.3781e6), ("radius", "7e5 km", 7e8), ("radius", "7e8 m", 7e8), ("radius", "7e10 cm", 7e8),
)


@row
def the_flux_cube_tool_reads_each_listed_unit_and_asks_again_for_any_other(t):
    ask = {"distance": tool.prompt_distance_m, "radius": tool.prompt_radius_m}
    for question, typed, metres in LENGTHS:
        answer(t.mp, typed)
        assert ask[question]() == pytest.approx(metres, rel=1e-12), f"{question} {typed!r} is {metres:g} m"
    t.capsys.readouterr()
    prompts = answer(t.mp, "10 parsecs", "10 Rsun", "1 furlong", "10 kpc")
    assert tool.prompt_distance_m() == 1e4 * PC_TO_M and len(set(prompts)) == 1 and len(prompts) == 4, \
        "a unit the distance question does not list asks again: it is not read as metres"
    assert t.capsys.readouterr().out.count(DISTANCE_UNITS_LINE) == 3
    prompts = answer(t.mp, "1 pc", "1 Rsol", "1 Rjup")
    assert tool.prompt_radius_m() == 7.1492e7 and len(prompts) == 3, "a unit the radius question lacks asks again"
    assert prompts[0] == "Enter stellar radius (units: Rsun, Rjup, Rearth, km, m, cm; default Rsun): "
    assert t.capsys.readouterr().out.count(RADIUS_UNITS_LINE) == 2


def _radius(t, typed, metres):
    _searched_only_here(t)
    answer(t.mp, typed)
    assert tool.prompt_radius_m() == metres


@row
def tool_scales_and_measures_vega_magnitudes_with_the_cube_it_finds(t):
    grid = _tool_grid(t)
    _write_vega(grid / "vega.dat")
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    answer(t.mp, "y", "10 pc", "1 Rsun")  # scale for distance; the cube, filters and Vega are found
    status = tool.main(["--model-dir", str(grid), "--teff", "5000", "--logg", "4.0", "--metallicity", "0",
                        "--photometric-system", "Vega", "--plot", str(t.tmp / "sed.png"),
                        "--save-sed", str(t.tmp / "sed.txt")])
    assert status == 0
    out = t.capsys.readouterr().out
    scale = (RSUN_TO_M / (10 * PC_TO_M)) ** 2
    assert f"Using flux cube: {(grid / 'flux_cube.bin').resolve()}" in out
    assert f"[scaling] Applied geometric dilution: (R/d)^2 = {scale:.3e}" in out
    assert out.count("Using Vega spectrum:") == 1  # read once for both filters
    assert "Photometric system: Vega" in out and "(system: Sys)" in out
    mag = -2.5 * np.log10(scale / 3.0)  # a flat SED of flux 1, scaled, against a flat Vega of flux 3
    for band in ("Sys/B", "Sys/V"):
        line = next(line for line in out.splitlines() if line.strip().startswith(band))
        assert float(line.split("mag=")[1]) == pytest.approx(mag, abs=1e-3)
    assert np.loadtxt(t.tmp / "sed.txt")[:, 1] == pytest.approx(np.full(TOOL_WL.size, scale))
    assert (t.tmp / "sed.png").is_file()
    # Without a terminal nothing is asked (it asked about distance, and a folder of curves was one system per
    # curve); --model-dir is the cube's folder (it was only a hint for a search).
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: False))
    answer(t.mp)
    other = t.tmp / "grids" / "h" / "flux_cube.bin"
    other.parent.mkdir()
    other.write_bytes((grid / "flux_cube.bin").read_bytes())
    assert tool.main(["--model-dir", str(other.parent), "--teff", "5000", "--logg", "4.0", "--metallicity", "0",
                      "--filters", str(grid.parent / "filters" / "Sys"), "--plot", str(t.tmp / "sed2.png")]) == 0
    out = t.capsys.readouterr().out
    assert f"Using flux cube: {other.resolve()}" in out and "(using 2 filters from" in out
    assert "(system:" not in out and "[scaling]" not in out and "Photometric system: AB" in out


@row
def flux_cube_tool_asks_for_the_parameters_not_given_and_takes_the_cube_the_environment_names(t):
    grid = _tool_grid(t)
    t.mp.setenv("SED_FLUX_CUBE", str(grid / "flux_cube.bin"))
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: False))
    (t.tmp / "no_filters").mkdir()
    prompts = answer(t.mp, "5500", "4.25", "0")
    assert tool.main(["--filters", str(t.tmp / "no_filters"), "--bolometric-reference-flux", "0",
                      "--plot", str(t.tmp / "sed.png")]) == 0
    assert prompts == ["Enter target effective temperature in K (range: 5000–6000 K): ",
                       "Enter target surface gravity (log g) in dex (range: 4–4.5 dex): ",
                       "Enter target metallicity [M/H] in dex (range: 0–0 dex): "]
    out = t.capsys.readouterr().out
    assert f"Using flux cube: {(grid / 'flux_cube.bin').resolve()}" in out
    assert "Interpolated SED at Teff=5500.0, logg=4.25, [M/H]=0.0" in out
    assert "Bolometric magnitude: undefined (non-positive flux or reference flux)" in out
    assert "No filter files found; skipping filter photometry." in out and (t.tmp / "sed.png").is_file()


@row
def the_flux_cube_tool_ends_an_error_of_any_type_with_one_line_and_status_1(t):
    # Each of these ended the tool with a traceback: an option naming nothing, a temperature outside the grid, a
    # distance of 0, and the end of the input at a question.
    grid = _tool_grid(t)
    star = ["--model-dir", str(grid), "--teff", "5000", "--logg", "4.0", "--metallicity", "0"]
    plot = ["--plot", str(t.tmp / "sed.png")]
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: False))
    assert tool.main(["--flux-cube", str(t.tmp / "nowhere")]) == 1
    assert tool.main(star + ["--filters", str(t.tmp / "nowhere.dat")] + plot) == 1
    assert tool.main(["--model-dir", str(grid), "--teff", "9000", "--logg", "4.0", "--metallicity", "0"]) == 1
    t.mp.setattr("sys.stdin", io.StringIO(""))
    assert tool.main(["--model-dir", str(grid)]) == 1, "the temperature is asked for, and the input is at its end"
    t.mp.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    answer(t.mp, "y", "0", "1")
    assert tool.main(star + plot) == 1, "distance 0"
    lines = t.capsys.readouterr().err.splitlines()
    assert len(lines) == 5 and all(line.startswith("sed-tools: error: ") and len(line) > 18 for line in lines), lines
    assert "nowhere.dat" in lines[1] and "9000" in lines[2], "the message is the error's own"
    assert lines[3] == "sed-tools: error: no more input" and lines[4].endswith("division by zero")
    t.mp.setattr(tool, "_run", lambda args: (_ for _ in ()).throw(KeyboardInterrupt))  # Ctrl-C
    assert tool.main(star) == 130 and t.capsys.readouterr().err == "\nsed-tools: interrupted\n"


@row
def filter_files_are_collected_from_files_and_folders_and_named_apart(t):
    for folder in ("a", "b"):
        (t.tmp / folder).mkdir()
        (t.tmp / folder / "V.dat").write_text("4000 1\n5000 1\n")
    cube = str(t.tmp / "flux_cube.bin")
    # two folders each with a V: one system, and the bands are printed as photometry names them, a/V and b/V (were
    # V and V_1)
    assert tool.collect_filter_files([str(t.tmp / "a"), str(t.tmp / "b")], cube) == (
        [("V", t.tmp / "a" / "V.dat"), ("V", t.tmp / "b" / "V.dat")], [t.tmp / "a", t.tmp / "b"])
    model = _build(_simple_grid(t.tmp / "grid"))
    t.mp.setattr("builtins.input", lambda *args: "")
    tool.main(["--flux-cube", str(model / "flux_cube.bin"), "--teff", "5500", "--logg", "4.25", "--metallicity", "0",
               "--filters", str(t.tmp / "a"), str(t.tmp / "b"), "--photometric-system", "AB",
               "--plot", str(t.tmp / "sed.png")])
    assert re.findall(r"^  (\S+) +(?:\w+=|error:)", t.capsys.readouterr().out, re.M) == ["a/V", "b/V"]
    # a file is named below the folder that holds it
    assert tool.collect_filter_files([str(t.tmp / "a" / "V.dat")], cube) == ([("V", t.tmp / "a" / "V.dat")], [t.tmp / "a"])
    with pytest.raises(FileNotFoundError, match="Filter path 'nowhere.dat' does not exist"):
        tool.collect_filter_files(["nowhere.dat"], cube)
    entries = [("Gaia/G.dat", t.tmp / "G.dat"), ("Johnson/B.dat", t.tmp / "B.dat")]
    assert tool.prompt_for_filter_system(entries, " Johnson ") == ("Johnson", entries[1:])  # given: not asked


@row
def the_sed_plot_leaves_out_an_empty_curve_and_takes_the_limits_given(t):
    import matplotlib

    matplotlib.use("Agg")
    shown = []
    t.mp.setattr(tool.plt, "show", lambda: shown.append(
        (tool.plt.gca().get_xlim(), [line.get_label() for line in tool.plt.gca().get_lines()])))
    empty = tool.FilterCurve("E", np.array([]), np.array([]), {})
    tool.plot_sed(TOOL_WL, np.ones_like(TOOL_WL), {"V": flat_filter("V"), "E": empty}, xlim=(4500.0, 5500.0))
    assert shown == [((4500.0, 5500.0), ["Interpolated SED", "Filter V"])]


# ----------------------------------------------------------------------
# Extra-axis collisions and collision_config
# ----------------------------------------------------------------------
@row
def filter_strategy_no_match_raises_clear_error(t):
    model_dir = _collision_grid(t.tmp / "FilterGridBad")
    with pytest.raises(ValueError, match="No exact match"):
        _build(model_dir, override_dict={"on_collision": {"strategy": "filter", "filter": {"alpha": "0.9999"}}})
    # Each value is one of its axis's, but no variant has the two together
    grid = _write_grid(t.tmp / "Pairs", [("a.txt", 5000.0, 4.0, 0.0, "0.0", "0.1"),
                                         ("b.txt", 5000.0, 4.0, 0.0, "0.4", "0.2")], (*COLUMNS, "alpha", "yhe"))
    with pytest.raises(ValueError, match=r"No variant matches filter .*\nAvailable variants:\n  \{'alpha': '0.0'"):
        _build(grid, override_dict={"on_collision": {"strategy": "filter", "filter": {"alpha": "0.0", "yhe": "0.2"}}})
    assert not (grid / "flux_cube.bin").exists()


@row
def extra_key_to_filename_sanitizes_unsafe_characters(t):
    name = _extra_key_to_filename((("[alpha/Fe]", "0.4"), ("f sed", "2.0")))
    assert name == "alpha_Fe_0.4__f_sed_2.0" and "/" not in name and " " not in name


@row
def mesa_prepare_can_list_variants_after_default_split_build(t):
    # mesa_prepare used to read per-variant cubes only from fluxcube_library/ or a master flux_cube.bin, and the
    # default split strategy writes neither, so list_variants() raised on a grid 'sed-tools rebuild' had split.
    model_dir = _collision_grid(t.tmp / "CollisionGrid")
    _build(model_dir)  # the default strategy: split
    variants = list_variants(model_dir)
    assert {v.label for v in variants} == {"alpha_0.0", "alpha_0.4"}


#: name: (the filter spec, the values on offer, the axis; the value matched, and the words of the error, if any)
MATCHES = {
    "match_filter_value_min_numeric": ("min", [0.4, 0.0, -0.2], "alpha", -0.2, None),
    "match_filter_value_max_numeric": ("max", [0.4, 0.0, -0.2], "alpha", 0.4, None),
    "match_filter_value_min_max_string_fallback": ("min", ["h-rich", "he-rich"], "composition", "h-rich", None),
    "match_filter_value_string_exact_match_case_insensitive": (
        "H-RICH", ["h-rich", "he-rich"], "composition", "h-rich", None),
    "match_filter_value_no_match_reports_available": (
        "bogus", ["h-rich", "he-rich"], "composition", None, ("h-rich", "he-rich")),
    "match_filter_value_empty_available_list": ("x", [], "alpha", None, ("No values found",)),
}


def _match(t, spec, values, axis, matched, words):
    got, err = match_filter_value(spec, values, axis)
    assert got == matched
    assert err is None if words is None else all(w in err for w in words)


@row
def collision_config_rejects_invalid_strategy(t):
    with pytest.raises(ValueError, match="Invalid strategy"):
        CollisionConfig(strategy="bogus")


@row
def resolve_filter_values_reports_unmatched_key(t):
    cfg = CollisionConfig(strategy="filter", filter_specs={"bogus_key": "0.4"})
    resolved, errors = cfg.resolve_filter_values({"alpha": [0.0, 0.4]})
    assert resolved == {} and len(errors) == 1 and "bogus_key" in errors[0]


def _root_and_model(t):
    for name in ("root", "model"):
        (t.tmp / name).mkdir()
    return t.tmp / "root", t.tmp / "model"


@row
def load_config_root_dir_overrides_builtin(t):
    root, model = _root_and_model(t)
    (root / "sed_tools.defaults").write_text('[on_collision]\nstrategy = "mean"\n')
    cfg = load_config(model_dir=model, root_dir=root)
    assert (cfg.strategy, cfg.source) == ("mean", str(root / "sed_tools.defaults"))
    # A cube built with that root uses its configuration and keeps a copy of it beside it
    _build(_simple_grid(model), root_dir=str(root))
    assert f"On-collision strategy: mean  (source: {root / 'sed_tools.defaults'})" in t.capsys.readouterr().out
    assert (model / "sed_tools.defaults").read_text() == (root / "sed_tools.defaults").read_text()


@row
def global_config_is_copied_to_the_model(t):
    root, model = _root_and_model(t)
    (root / "sed_tools.defaults").write_text('[on_collision]\nstrategy = "split"\n')
    copy_global_config_to_model(root, model)
    assert (model / "sed_tools.defaults").read_text() == (root / "sed_tools.defaults").read_text()


# ----------------------------------------------------------------------
# Interpolation off the cube, and magnitudes of zero or negative flux or zero point
# ----------------------------------------------------------------------
#: name: (the affine cube's axes, fill_gaps, the parameters asked for); SEDModel raises ValueError. A NaN passes
#: the fill_gaps clamp (every comparison is False), and FluxCube._hermite_interp_axis's bounds check raises.
OFF_THE_CUBE = {
    "singleton_axis_raises_with_fill_gaps_false": ({"logg": (3.0,)}, False, (4700.0, 999.0, -1.0)),
    "nan_parameter_raises_even_with_fill_gaps": ({}, True, (float("nan"), 2.0, -0.3)),
}


def _off_the_cube(t, axes, fill_gaps, params):
    model = SEDModel(name="affine", flux_cube_path=affine_cube(t.tmp, **axes).path, fill_gaps=fill_gaps)
    with pytest.raises(ValueError):
        model(teff=params[0], logg=params[1], metallicity=params[2])


def _same(value, expected):
    """``value`` is ``expected``, NaN included."""
    if math.isnan(expected):
        assert math.isnan(value)
    else:
        assert value == expected


#: name: (the band's flux level, the system, the band's Vega zero point; the magnitude both EvaluatedSED.photometry
#: and flux_cube_tool._band_magnitude give, without a warning)
MAGNITUDES = {
    # The Vega path used to raise ValueError from math.log10(0).
    "magnitude_of_zero_flux_is_infinite_in_both_systems_ab": (0.0, "AB", 2.0e-10, math.inf),
    "magnitude_of_zero_flux_is_infinite_in_both_systems_vega": (0.0, "Vega", 2.0e-10, math.inf),
    # The AB path used to return inf for a negative flux.
    "magnitude_of_negative_flux_is_nan_in_both_systems_ab": (-1e-12, "AB", 2.0e-10, math.nan),
    "magnitude_of_negative_flux_is_nan_in_both_systems_vega": (-1e-12, "Vega", 2.0e-10, math.nan),
    # A non-positive Vega zero point used to raise ValueError in both modules.
    **{f"vega_magnitude_with_a_zero_or_negative_zero_point_is_computed_{case}": data for case, data in {
        "zero_point_0": (1e-12, "Vega", 0.0, -math.inf), "zero_point_0_zero_flux": (0.0, "Vega", 0.0, math.nan),
        "zero_point_negative": (1e-12, "Vega", -2.0e-10, math.nan),
        "zero_point_negative_zero_flux": (0.0, "Vega", -2.0e-10, math.inf)}.items()},
}


def _magnitude(t, flux_level, system, zero_point, expected):
    from sed_tools.cube.tool import FilterCurve, _band_magnitude
    from sed_tools.cube.model import EvaluatedSED

    def band():
        return FilterCurve("Band", np.array([3000.0, 4000.0, 5000.0, 6000.0]), np.array([0.0, 1.0, 1.0, 0.0]),
                           {"zp_vega": zero_point})

    wl = np.linspace(2000.0, 8000.0, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sed = EvaluatedSED(wl, np.full(wl.size, flux_level), {"teff": 5000.0, "logg": 4.0, "meta": 0.0},
                           types.SimpleNamespace(_resolve_filters=lambda filters, curve=band(): {"Band": curve}))
        for magnitude in (sed.photometry("Band", system=system)["Band"].magnitude,
                          _band_magnitude(wl, np.full(wl.size, flux_level), band(), system, None)[2]):
            _same(magnitude, expected)


#: name: (the flux's scale, the reference flux, the bolometric magnitude), computed without a warning
BOLOMETRIC = {f"bolometric_magnitude_of_non_positive_flux_or_reference_is_computed_{case}": data for case, data in {
    "zero_flux": (0.0, 1.0, math.inf),  # used to be inf by a special case
    "negative_flux": (-1.0, 1.0, math.nan),  # used to be inf by a special case
    "zero_reference": (1.0, 0.0, -math.inf),  # used to raise ZeroDivisionError
    "negative_reference": (1.0, -1.0, math.nan),  # used to raise ValueError from math.log10
    "zero_flux_and_reference": (0.0, 0.0, math.nan),  # used to be inf by a special case
}.items()}


def _bolometric(t, flux_scale, reference_flux, expected):
    wl = np.linspace(2000.0, 8000.0, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, mbol = bolometric_magnitude(wl, flux_scale * 3e-12 * (1.0 + wl / 7000.0), reference_flux=reference_flux)
    _same(mbol, expected)


@row
def a_non_numeric_line_inside_a_filter_curve_raises(t):
    # Bad rows used to be dropped silently, removing points from the curve.
    from sed_tools.cube.tool import load_filter_curve

    (t.tmp / "Band.dat").write_text("Wavelength,Transmission\n4000.0,0.5\n4500.0,O.9\n5000.0,0.5\n")
    with pytest.raises(ValueError, match=r"Band\.dat, line 3: expected two numbers, found '4500\.0,O\.9'"):
        load_filter_curve(str(t.tmp / "Band.dat"))


@row
def header_lines_before_the_data_are_still_skipped(t):
    from sed_tools.photometry import load_two_column_file

    path = t.tmp / "vega.csv"
    path.write_text("Vega reference\nwavelength,flux\n4000.0,1e-9\n5000.0,2e-9\n")
    assert load_two_column_file(str(path))[:2] == ([4000.0, 5000.0], [1e-9, 2e-9])


# ----------------------------------------------------------------------
# Resampling, grid coverage, the config's ui table, and finding atmospheres and filters
# ----------------------------------------------------------------------
@row
def read_grid_nodes_fallback_has_path(t):
    from sed_tools.grids.coverage import read_grid_nodes

    spectrum = t.tmp / "model.txt"
    spectrum.write_text("# Teff = 5000\n# logg = 4.0\n# metallicity = 0.0\n1000 1.0\n2000 2.0\n3000 1.5\n")
    nodes = read_grid_nodes(t.tmp)
    assert nodes.loc[0, "filename"] == "model.txt"
    assert nodes.loc[0, "path"] == str(spectrum.resolve())
    # A lookup table's columns are found as everywhere else (lookup.find_*_column) since 0.6.0
    (t.tmp / "lookup_table.csv").write_text("#file_name,T_eff,log_g,[Fe/H]\nmodel.txt,5000,4.0,-0.5\n")
    assert read_grid_nodes(t.tmp).loc[0, ["teff", "logg", "metallicity"]].tolist() == [5000.0, 4.0, -0.5]


@row
def set_data_dir_preserves_nested_ui(t):
    import sed_tools.config as config

    config_file = t.tmp / "config.toml"
    config_file.write_text('[ui]\nterminal_plots = "always"\nterminal_color = "never"\n')
    t.mp.setattr(config, "_CONFIG_DIR", t.tmp)
    t.mp.setattr(config, "_CONFIG_FILE", config_file)
    config.set_data_dir(str(t.tmp / "data"))
    loaded = config.load_user_config()
    assert loaded["ui"] == {"terminal_plots": "always", "terminal_color": "never"}
    assert loaded["data_dir"] == str(t.tmp / "data")


@row
def terminal_plots_say_when_there_is_nothing_to_draw(t):
    from sed_tools.terminal_plots import lineplot, scatter2d

    assert scatter2d([np.nan, 1.0], [1.0, np.inf], title="T", xlabel="x", ylabel="y") == "T\n(no finite data)\nx / y"
    assert lineplot([{"x": [1.0], "y": [2.0]}, {"x": [np.nan, 2.0], "y": [1.0, 2.0]}], title="T", xlabel="x",
                    ylabel="y") == "T\n(no finite series)\nx / y"  # under two finite points each
    # a series at one x is drawn over a unit width
    assert f"\n     2{' ' * 28}3\n" in lineplot([{"x": [2.0, 2.0], "y": [1.0, 3.0]}], title="T", xlabel="x",
                                                 ylabel="y", width=30, color="never")


@row
def a_split_grid_is_listed_by_its_variants(t):
    # A grid split into variants has no top-level cube, so SED.query (local), available_grids, find_grids and
    # find_model left it out, though SED.local("<grid>/<variant>") loads one: 10 of MSG's 25 grids split now.
    from sed_tools.api import SED as API

    models = t.tmp / "models"
    _build(_simple_grid(models / "Plain"))
    _build(_two_variant_grid(models / "Split"))
    names = ["Plain", "Split/Split_alpha_0p00", "Split/Split_alpha_0p40"]
    assert SED(model_root=models).available_grids() == names
    assert sorted(match.name for match in SED(model_root=models).find_model(5000.0, 4.0, 0.0)) == names
    t.mp.setattr(API, "_model_root", models)
    assert [info.name for info in API.query(include_remote=False)] == names


@row
def find_grids_prefers_full_coverage(t):
    root = t.tmp / "stellar_models"  # header-only cubes: find_grids reads only the axes
    _raw_cube(root / "model_a" / "flux_cube.bin", [4000.0, 5000.0, 6000.0], [1.0, 2.0, 3.0], [-1.0, 0.0, 1.0],
              [4000.0, 5000.0])
    _raw_cube(root / "model_b" / "flux_cube.bin", [4500.0, 5200.0], [1.5, 2.5], [-0.5, 0.2], [4000.0, 5000.0])
    sed = SED(model_root=root)
    ranges = {"teff_range": (4600.0, 5500.0), "logg_range": (1.8, 2.4), "metallicity_range": (-0.3, 0.1)}
    matches = sed.find_grids(**ranges)
    assert [m.name for m in matches] == ["model_a"] and matches[0].covers_range is True
    partial = sed.find_grids(**ranges, allow_partial=True)
    assert {m.name for m in partial} == {"model_a", "model_b"} and any(not m.covers_range for m in partial)


@row
def build_filter_index_accepts_string_root(t):
    (t.tmp / "GAIA" / "GAIA").mkdir(parents=True)
    (t.tmp / "GAIA" / "GAIA" / "Gbp.dat").write_text("Wavelength,Transmission\n5000,1\n")
    index = _build_filter_index(str(t.tmp))
    assert "gbp" in index and index["gbp"][0].name == "Gbp.dat"
    assert _build_filter_index(t.tmp / "missing") == {}
    # A folder of no curves but two sub-folders is not read as either one
    from sed_tools.cube.model import _filter_files_in_dir

    (t.tmp / "GAIA" / "DR3").mkdir()
    assert _filter_files_in_dir(t.tmp / "GAIA") == []
    assert _filter_files_in_dir(t.tmp / "GAIA" / "GAIA") == [t.tmp / "GAIA" / "GAIA" / "Gbp.dat"]


@row
def sedmodel_resolves_nested_instrument_directory_from_name(t):
    cube = _raw_cube(t.tmp / "flux_cube.bin", [5000.0], [4.0], [0.0], [5000.0, 6000.0])
    filters = t.tmp / "filters" / "GAIA" / "GAIA"
    filters.mkdir(parents=True)
    for band in ("Gbp", "Grp"):
        (filters / f"{band}.dat").write_text("Wavelength,Transmission\n5000,1\n6000,1\n")
    model = SEDModel(name="test", flux_cube_path=str(cube), filters_dir=str(t.tmp / "filters"))
    assert sorted(p.name for p in model._locate_filter_paths("GAIA")) == ["Gbp.dat", "Grp.dat"]


@row
def sedmodel_finds_a_filter_by_its_path_in_the_filters_folder_or_by_part_of_its_name(t):
    cube = _raw_cube(t.tmp / "flux_cube.bin", [5000.0], [4.0], [0.0], [5000.0, 6000.0])
    filters = t.tmp / "filters" / "GAIA" / "GAIA"
    filters.mkdir(parents=True)
    for band in ("Gbp", "Grp"):
        (filters / f"{band}.dat").write_text("Wavelength,Transmission\n5000,1\n6000,1\n")
    t.mp.chdir(t.tmp)  # no relative spec below names a file or folder here
    model = SEDModel(name="test", flux_cube_path=str(cube), filters_dir=str(t.tmp / "filters"))
    assert model._locate_filter_paths("GAIA/GAIA/Gbp.dat") == [filters / "Gbp.dat"]
    assert model._locate_filter_paths("bp") == [filters / "Gbp.dat"]  # the one curve whose name holds it
    # The matches come in the directory's order, which differs between macOS and Linux.
    with pytest.raises(FileExistsError, match=r"'G' is ambiguous; matches: .*G[br]p\.dat, .*G[br]p\.dat"):
        model._locate_filter_paths("G")
    with pytest.raises(FileNotFoundError, match="No filter file matching 'zz' was found under"):
        model._locate_filter_paths("zz")
    with pytest.raises(FileExistsError, match="'GAIA' resolves to multiple filters; use photometry"):
        model._locate_filter_path("GAIA")  # a custom name is for one curve
    bare = SEDModel(name="test", flux_cube_path=str(cube))
    with pytest.raises(FileNotFoundError, match="Filter 'Gbp' could not be resolved because no filters directory"):
        bare._locate_filter_paths("Gbp")


@row
def sed_takes_its_model_by_name_or_as_one_already_loaded(t):
    _build(_simple_grid(t.tmp / "models" / "Plain"))
    assert SED(model_root=t.tmp / "missing").available_grids() == []
    by_name = SED(model_root=t.tmp / "models", atm="Plain")
    assert by_name(5500.0, 4.25, z=0.0).flux.tolist() == pytest.approx([1e-10] * 20)
    loaded = SEDModel(name="Plain", flux_cube_path=t.tmp / "models" / "Plain" / "flux_cube.bin")
    sed = SED(model_root=t.tmp / "missing", atm=loaded)
    assert sed.model(loaded) is loaded and sed(5500.0, 4.25, 0.0).flux.tolist() == by_name(5500.0, 4.25, 0.0).flux.tolist()


# ----------------------------------------------------------------------
# Band sampling: coverage --filters names the bands a grid's wavelengths do not sample (MIRI on ATLAS9's step)
# ----------------------------------------------------------------------
#: ATLAS9's sampling in miniature: 40 Å steps to 10,000 Å, then 20,000 and 40,000 Å.
STEP_AXIS = np.concatenate([np.arange(1000.0, 10001.0, 40.0), [20000.0, 40000.0]])
#: name: (the box band's edges in Å, grid wavelengths where it transmits, whether STEP_AXIS samples it)
BANDS = {
    "band_sampling_dense": ((4000.0, 6000.0), 51, True),
    # MIRI F1130W-F1550C and F2550W on Kurucz2003all: MESA's band average is empty, its "no data" placeholder.
    "band_sampling_inside_the_step": ((12000.0, 15000.0), 0, False),
    # F1800W-F2300C and WISE W4: MESA's band average is the one flux sample.
    "band_sampling_one_sample": ((18000.0, 22000.0), 1, False),
    # F1000W and WISE W3: half or more of the band lies in the step.
    "band_sampling_half_in_the_step": ((9000.0, 11000.0), 26, False),
    # A narrow band between two samples of a fine stretch (HST F656N on MESA's bbody grid).
    "band_sampling_between_two_samples": ((4005.0, 4035.0), 0, False),
    "band_sampling_past_the_end": ((30000.0, 50000.0), 1, False),
}


def _box_band(name, lo, hi):
    wavelength = np.linspace(lo, hi, 101)
    return tool.FilterCurve(name, wavelength, np.ones_like(wavelength), {})


def _band_sampling(t, edges, inside, sampled):
    from sed_tools.photometry import band_sampling

    sampling = band_sampling(STEP_AXIS, _box_band("Band", *edges))
    assert (sampling.inside, sampling.sampled) == (inside, sampled), sampling


def _step_grid(root):
    """A grid folder whose flux cube has STEP_AXIS, and a filter folder: one band dense, one inside the step."""
    cube = root / "Step" / "flux_cube.bin"
    write_flux_cube(cube, [5000.0, 6000.0], [4.0], [0.0], STEP_AXIS, np.ones((2, 1, 1, STEP_AXIS.size)))
    (cube.parent / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\na.txt,5000,4,0\nb.txt,6000,4,0\n")
    filters = root / "filters" / "Cam"
    filters.mkdir(parents=True)
    for name, (lo, hi) in (("Dense", (4000.0, 6000.0)), ("Step", (12000.0, 15000.0))):
        (filters / f"{name}.dat").write_text(f"{ANGSTROM}\n" + "".join(f"{w:.1f} 1.0\n" for w in np.linspace(lo, hi, 11)))
    return cube, filters


@row
def coverage_with_filters_exits_1_naming_the_bands_the_grid_does_not_sample(t):
    from support import run_cli

    _, filters = _step_grid(t.tmp)
    assert run_cli(t.mp, "coverage", "--base", str(t.tmp), "--grids", "Step", "--no-plot",
                   "--filters", str(filters)) == 1
    out = t.capsys.readouterr().out
    assert "Cam/Step: 0 grid wavelengths where it transmits, 100% where lambda/delta-lambda < 16, " \
           "as between 10000 and 20000 Å" in out
    assert "Cam/Dense" not in out.split("Band sampling of Step")[1]


@row
def cube_build_says_which_spectra_were_put_onto_its_axis(t):
    # The axis is the union of five sampled spectra (as NextGen2's is); the sixth has one wavelength more.
    model_dir = _write_grid(t.tmp / "Step", [(f"s{i}.txt", 5000.0 + 100 * i, 4.0, 0.0) for i in range(6)])
    for i in range(6):
        wavelengths = STEP_AXIS if i < 5 else np.sort(np.append(STEP_AXIS, 15000.0))
        (model_dir / f"s{i}.txt").write_text("".join(f"{w:.1f} 1.0e-10\n" for w in wavelengths))
    _build(model_dir)
    out = t.capsys.readouterr().out
    assert "1 of them have wavelengths that are not on the cube's axis" in out


def test_cubes(rows):
    rows(SCENARIOS)
    rows(BANDS, _band_sampling)
    rows(UNUSABLE_LOOKUP, _unusable_lookup)
    rows(CORRUPT_HEADERS, _corrupt_header)
    rows(EXTRA_AXES, _extra_axes)
    rows(RAM, _ram)
    rows(SEARCHES, _unsearchable)
    rows(COMBINE_MISSING, _combine_missing)
    rows(DENSIFIER_CHOICES, _densifier_rejects)
    rows(DENSIFIER_FILLS, _densifier_fills)
    rows(TABLE_REFUSALS, _table_refuses)
    rows(EMPTY_POINTS, _beside_empty)
    rows(CUBE_WRITERS, _cube_writers)
    rows(SHORT_CUBES, _short_cube)
    rows(GOES_BACK, _goes_back)
    rows(RADII, _radius)
    rows(MATCHES, _match)
    rows(OFF_THE_CUBE, _off_the_cube)
    rows(MAGNITUDES, _magnitude)
    rows(BOLOMETRIC, _bolometric)
