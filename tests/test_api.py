"""Public API, top level and the 0.4.1/0.5.x legacy surface: query, fetch and local, the local grids, the
filters, tagging and the ML wrappers fail loudly; the 0.4.1 names that remain still work; the config file and
data directory. One test walks the tables below; each row runs isolated (support.Rows).
"""

import importlib
import importlib.util
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import requests

import sed_tools
import sed_tools.config as config
from sed_tools import api, ml
from sed_tools.api import SED, Filters, MLGenerator, SpectralGrid, SpectralGridInfo, Spectrum
from sed_tools.cube.collision import CollisionConfig
from sed_tools.cube.model import SED as GridFinder
from sed_tools.ml.completer import SEDCompleter
from sed_tools.ml.generator import SEDGenerator
from sed_tools.photometry import AB_ZERO_FLUX

from support import (CLEAN, GRABBERS, GRID, KURUCZ, STALE, answer, atmosphere_site, cpu_torch, fake_grabber,
                     filters_api, njm_grids, run_cli, scenarios, tiny_library, write_flux_cube)

SCENARIOS, row = scenarios()


def _raise(error):
    raise error


def _spectrum(teff=5000.0, logg=4.0, metallicity=0.0, filename=None):
    return Spectrum(wavelength=np.array([1000.0, 2000.0, 3000.0]), flux=np.array([1.0, 2.0, 3.0]), teff=teff,
                    logg=logg, metallicity=metallicity, filename=filename)


# ----------------------------------------------------------------------
# Failures are raised or warned about: spectral grid sources, local grids, filters, tagging, ML
# ----------------------------------------------------------------------
def _sources(t, **grabbers):
    """The four spectral grid grabbers replaced; those not given list nothing."""
    for name, target in GRABBERS.items():
        t.mp.setattr(target, grabbers.get(name, fake_grabber()))


def _api_warnings(t):
    return t.caplog.at_level(logging.WARNING, logger="sed_tools.api")


@row
def query_leaves_out_an_unreachable_njm_and_raises_when_it_is_the_source_asked_for(t):
    _sources(t, njm=fake_grabber(["NJMgrid"], available=False), mast=fake_grabber(["BOSZ"]))
    with _api_warnings(t):
        assert [g.name for g in SED.query(include_local=False)] == ["BOSZ"]
    assert not t.caplog.text  # the NJM client warns; the API does not again
    with pytest.raises(RuntimeError, match="NJM mirror https://mirror.invalid is unreachable"):
        SED.query(source="njm", include_local=False)


@row
def fetch_error_names_every_source_that_failed(t):
    _sources(t, njm=fake_grabber(available=False), msg=fake_grabber(["Missing"]))
    with _api_warnings(t), pytest.raises(ValueError) as excinfo:
        SED.fetch("Missing", model_root=t.tmp)
    message = str(excinfo.value)
    assert "Spectral grid 'Missing' could not be fetched" in message
    assert "njm: discovery failed: NJM mirror https://mirror.invalid is unreachable" in message
    assert "njm" not in t.caplog.text  # the NJM client warns; the API does not again
    assert "msg: no metadata for Missing" in message
    assert "svo: no metadata for Missing" in message
    assert "svo: no metadata for Missing, trying next" in t.caplog.text


@row
def fetch_falls_back_to_the_next_source_with_a_warning(t):
    _sources(t, njm=fake_grabber(["Grid"], metadata=RuntimeError("NJM mirror has no files for Grid")),
             svo=fake_grabber(["Grid"], metadata=[{"fid": 1}], download_error=RuntimeError("SVO timed out")),
             msg=fake_grabber(["Grid"], metadata={"m": 1}, downloaded=1))
    t.mp.setattr("sed_tools.grids.clean.clean_model_dir", lambda *a, **k: dict(CLEAN))
    with _api_warnings(t):
        sed = SED.fetch("Grid", model_root=t.tmp)
    assert sed.grid.source == "msg"
    assert "njm: NJM mirror has no files for Grid, trying next" in t.caplog.text
    assert "svo: SVO timed out, trying next" in t.caplog.text


@row
def fetch_stops_when_a_failed_download_left_files_behind(t):
    _sources(t, svo=fake_grabber(["Grid"], metadata=[{"fid": 1}], downloaded=2,
                                 download_error=RuntimeError("1 of 3 failed")),
             msg=fake_grabber(["Grid"], metadata={"m": 1}, downloaded=1))
    with pytest.raises(RuntimeError, match="svo failed after changing .*mixed with its files.*svo: 1 of 3 failed"):
        SED.fetch("Grid", model_root=t.tmp)
    assert sorted(p.name for p in (t.tmp / "Grid").iterdir()) == ["spectrum0.txt", "spectrum1.txt"]


@row
def fetch_from_mast_does_not_wait_for_the_keyboard(t):
    t.mp.setattr("builtins.input", lambda prompt="": pytest.fail("SED.fetch must not prompt"))
    with pytest.raises(ValueError, match="mast: MAST \\(BOSZ\\) grids are fetched with "
                                         "'sed-tools grids --source mast'"):
        SED.fetch("BOSZ-2024-r10000", source="mast", model_root=t.tmp)


#: name: the call that names the misspelt source.
UNKNOWN_SOURCE = {
    "query_rejects_an_unknown_source": lambda t: (_sources(t), SED.query(source="sov")),
}


def _unknown_source(t, call):
    with pytest.raises(ValueError, match="Unknown source: sov"):
        call(t)


#: A flux cube of one point at 1000 and 2000 Å, its flux zero.
ONE_POINT_CUBE = struct.pack("4i", 1, 1, 1, 2) + np.array([5000.0, 4.0, 0.0, 1000.0, 2000.0, 0.0, 0.0]).tobytes()


def _local_grid(t, files):
    """Files under the model root, which SED.query then reads."""
    for name, data in files.items():
        (t.tmp / name).parent.mkdir(exist_ok=True)
        (t.tmp / name).write_bytes(data)
    t.mp.setattr(SED, "_model_root", t.tmp)


@row
def query_raises_for_a_local_grid_whose_cube_header_is_unreadable(t):
    _local_grid(t, {"Broken/flux_cube.bin": b"abc"})
    with pytest.raises(ValueError, match="flux cube header of local grid 'Broken'.*sed-tools rebuild --grids Broken"):
        SED.query(include_remote=False)


@row
def query_raises_for_a_local_grid_whose_lookup_table_is_unreadable(t):
    _local_grid(t, {"Grid/flux_cube.bin": ONE_POINT_CUBE, "Grid/lookup_table.csv": b""})
    with pytest.raises(ValueError, match="lookup_table.csv of local grid 'Grid'"):
        SED.query(include_remote=False)


@row
def local_raises_for_a_listed_spectrum_it_cannot_read(t):
    grid = t.tmp / "Grid"
    grid.mkdir()
    (grid / "flux_cube.bin").write_bytes(ONE_POINT_CUBE)
    (grid / "lookup_table.csv").write_text("file_name,teff,logg,meta\ngone.txt,5000,4.0,0.0\nbad.txt,5000,4.0,0.0\n")
    assert SED.local("Grid", model_root=t.tmp).grid.spectra == []  # gone.txt is not there: it is left out
    (grid / "bad.txt").write_text("not a spectrum\n")
    with pytest.raises(ValueError, match="Cannot read spectrum .*bad.txt listed in"):
        SED.local("Grid", model_root=t.tmp)


@row
def grid_write_raises_when_there_is_nothing_to_bundle(t):
    grid = SpectralGrid(name="Grid", source="local", spectra=[_spectrum(filename="a.dat")])
    with pytest.raises(RuntimeError, match="No .txt spectra in .* to bundle into Grid.h5"):
        grid.write(t.tmp / "out", build_flux_cube=False)


@row
def grid_write_lists_in_its_lookup_table_the_files_it_writes(t):
    grid = SpectralGrid(name="Grid", source="local", spectra=[_spectrum(), _spectrum(teff=5500.0, logg=4.5)])
    out = grid.write(t.tmp / "out", build_flux_cube=False, build_h5=False)
    listed = [line.split(",")[0] for line in (out / "lookup_table.csv").read_text().splitlines()[1:]]
    assert listed == ["teff5000_logg4.00_meta0.00.txt", "teff5500_logg4.50_meta0.00.txt"]
    assert all((out / name).is_file() for name in listed)
    t.capsys.readouterr()
    grid.write(t.tmp / "out", build_flux_cube=False)
    assert t.capsys.readouterr().out.endswith("[write] Built Grid.h5\n")
    with h5py.File(out / "Grid.h5", "r") as fh:
        assert sorted(fh["spectra"]) == listed


@row
def grid_write_keeps_a_split_grids_variants_and_leaves_out_an_unknown_axis(t):
    # write() kept only Teff, log g and [M/H]: a split grid's variants were averaged onto one cube and its variant
    # folders removed, and a grid without log g (bbody) could not be written (review 24 Nov 2026, api.md 1).
    wl = np.linspace(1000.0, 1e4, 20)
    for name, rows in (("split", [(teff, alpha) for teff in (5000.0, 6000.0) for alpha in ("0.0", "0.4")]),
                       ("bb", [(5000.0, None), (6000.0, None)])):
        (t.tmp / name).mkdir()
        lines = ["file_name,teff" + (",logg,metallicity,Alpha" if name == "split" else "")]
        for i, (teff, alpha) in enumerate(rows):  # flat, each at its own height
            height = teff + 100 * float(alpha or 0)
            np.savetxt(t.tmp / name / f"s{i}.txt", np.column_stack([wl, np.full(wl.size, height)]))
            lines.append(f"s{i}.txt,{teff}" + (f",4.0,0.0,{alpha}" if alpha else ""))
        (t.tmp / name / "lookup_table.csv").write_text("\n".join(lines) + "\n")
        sed_tools.precompute_flux_cube(str(t.tmp / name), str(t.tmp / name / "flux_cube.bin"))
    out = SED.local("split", model_root=t.tmp).grid.write(t.tmp / "out", build_h5=False)
    variants = sed_tools.mesa_inlist_lines(out)
    assert len(variants) == 2
    for line in variants:
        variant = SED.local(line.split("'")[1], model_root=t.tmp)
        alpha = float(variant.grid.spectra[0].extra["Alpha"])  # as the lookup spells it
        assert np.allclose(variant(5000.0, 4.0, 0.0).flux, 5000.0 + 100 * alpha, rtol=1e-12)
    one = SpectralGrid(name="one", source="local", spectra=[s for s in SED.local("split", model_root=t.tmp).grid
                                                             if s.extra["Alpha"] == "0.4"])
    # write() refused one variant over a split folder (Nill, 24 Nov 2026, Q19): it now writes it as one grid there,
    # and the variant folders and the all-axes cube stay beside it (R5).
    one.write(out, build_h5=False)
    assert sed_tools.mesa_inlist_lines(out) == [f"stellar_atm = '{out.resolve()}'"] and not (out / "variants_index.csv").exists()
    assert np.allclose(SED.local("out", model_root=t.tmp)(5000.0, 4.0, 0.0).flux, 5040.0, rtol=1e-12)
    assert all((Path(line.split("'")[1]) / "flux_cube.bin").is_file() for line in variants)
    bb = SED.local("bb", model_root=t.tmp).grid.write(t.tmp / "bb_out", build_h5=False)
    assert (bb / "lookup_table.csv").read_text().splitlines()[0] == "file_name,teff"
    assert np.allclose(SED.local("bb_out", model_root=t.tmp)(5500.0, 0.0, 0.0).flux, 5500.0, rtol=1e-12)
    assert SpectralGrid(name="none", source="local").write(t.tmp / "none").is_dir()  # no spectra: nothing to build


@row
def a_loaded_sed_reads_a_filter_curve_edited_on_disk(t):
    # The curve was cached for the model's lifetime, so after Filters.correct_detector_type the loaded SED kept the
    # old curve (review 24 Nov 2026, api.md 3). Also: a filter set by its instrument's name, a band by its name.
    sed = _sloped_sed(t)
    by_set = sed.photometry("Johnson")
    assert sorted(by_set) == ["B", "V"] and sed.photometry("V")["V"].magnitude == by_set["V"].magnitude
    _johnson_band(t, "V", 6000.0)
    assert sed.photometry("V")["V"].magnitude == _sloped_sed(t).photometry("V")["V"].magnitude != by_set["V"].magnitude


def _johnson_band(t, band, low):
    folder = t.tmp / "filters" / "Generic" / "Johnson"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{band}.dat").write_text(f"Wavelength,Transmission\n{low - 100},0\n{low},1\n{low + 1000},1\n"
                                        f"{low + 1100},0\n")


@row
def an_evaluated_sed_saves_as_a_grid_stores_its_spectra(t):
    # EvaluatedSED had no save(); the docs wrote its arrays with np.savetxt, with no parameters (Nill, 24 Nov 2026,
    # Q16). It writes the format of Spectrum.save, which the lookup table and the cube builder read.
    wl = np.linspace(1000.0, 1e4, 20)
    (t.tmp / "g").mkdir()
    lines = ["file_name,teff,logg,metallicity,alpha"]
    for i, (teff, alpha) in enumerate((teff, alpha) for teff in (5000.0, 6000.0) for alpha in ("0.0", "0.4")):
        np.savetxt(t.tmp / "g" / f"s{i}.txt", np.column_stack([wl, np.full(wl.size, teff + 100 * float(alpha))]))
        lines.append(f"s{i}.txt,{teff},4.0,0.0,{alpha}")
    (t.tmp / "g" / "lookup_table.csv").write_text("\n".join(lines) + "\n")
    sed_tools.precompute_flux_cube(str(t.tmp / "g"), str(t.tmp / "g" / "flux_cube.bin"))
    sed = SED.local("g", model_root=t.tmp)(5500.0, 4.0, 0.0, alpha=0.2)
    (t.tmp / "out").mkdir()
    sed.save(t.tmp / "out" / "star.txt")
    text = (t.tmp / "out" / "star.txt").read_text().splitlines()
    assert text[:7] == ["# teff = 5500.0", "# logg = 4.0", "# metallicity = 0.0", "# wavelength_unit = angstrom",
                        "# flux_unit = erg/cm2/s/A", "# units_standardized = True", "# alpha = 0.2"]
    assert np.allclose(np.loadtxt(text[7:]), np.column_stack([sed.wavelength, sed.flux]), rtol=1e-8)
    sed_tools.grids.lookup.regenerate_lookup_table(str(t.tmp / "out"))
    lookup = (t.tmp / "out" / "lookup_table.csv").read_text().splitlines()
    header, row = ([value.strip() for value in line.split(",")] for line in lookup)
    assert {k: v for k, v in zip(header, row) if k in ("#file_name", "teff", "logg", "metallicity", "alpha")} == {
        "#file_name": "star.txt", "teff": "5500.0", "logg": "4.0", "metallicity": "0.0", "alpha": "0.2"}


def _sloped_sed(t):
    """A spectrum falling as lambda^-2 at 5500 K, log g 4.25, [M/H] 0, with filters Generic/Johnson B and V."""
    for band, low in (("B", 4000.0), ("V", 5000.0)):
        if not (t.tmp / "filters" / "Generic" / "Johnson" / f"{band}.dat").exists():
            _johnson_band(t, band, low)
    wl = np.linspace(3000.0, 9000.0, 61)
    write_flux_cube(t.tmp / "g" / "flux_cube.bin", [5000.0, 6000.0], [4.0, 4.5], [0.0], wl,
                    np.ones((2, 2, 1, 1)) * (wl / 5000.0) ** -2)
    return SED.local("g", model_root=t.tmp, filter_root=t.tmp / "filters")(5500.0, 4.25, 0.0)


def _mcp_calls(server, *calls):
    """Each ``(tool, arguments)`` called through an MCP client (the official SDK's ``Client``); their structured
    results, after checking that no call failed."""
    import anyio
    from mcp import Client

    async def call():
        async with Client(server) as client:
            return [await client.call_tool(name, arguments) for name, arguments in calls]

    results = anyio.run(call)
    assert not [r for r in results if r.is_error], [r.content for r in results if r.is_error]
    return [r.structured_content for r in results]


@row
def the_mcp_server_answers_every_tool_in_json_with_units(t):
    # sed-tools-mcp, the optional extra sed-tools[mcp] (0.7.0, Nill's P2): its six tools through an MCP client,
    # in-process. A band beyond the spectrum gives an infinite magnitude and a missing property NaN; JSON has null.
    from sed_tools import mcp_server

    filters = filters_api(t)
    johnson = t.tmp / "filters" / "Generic" / "Johnson"
    t.mp.setattr(filters, "fetch", classmethod(lambda cls, facility, instrument: (
        print("printed by a fetch"), Path(shutil.copytree(KURUCZ.parent.parent / "filters" / facility / instrument,
                                                           johnson)))[1]))
    found = pd.DataFrame({"facility": ["Generic"] * 2, "instrument": ["Johnson"] * 2, "band": ["V", "M"],
                          "ABminusVega": [0.02, math.nan]})
    found.attrs["units"] = {"ABminusVega": "mag"}
    t.mp.setattr(filters, "search", lambda *a, **k: found)
    t.mp.setattr(SED, "_model_root", t.tmp)
    t.mp.setattr(SED, "_filter_root", t.tmp / "filters")
    search, fetched, *_ = _mcp_calls(mcp_server.server(), ("search_filters", {"text": "Johnson", "limit": 1}),
                                     ("fetch_filter_set", {"facility": "Generic", "instrument": "Johnson"}))
    assert search == {"n_matches": 2, "bands": [{"facility": "Generic", "instrument": "Johnson", "band": "V",
                                                 "ABminusVega": 0.02}], "units": {"ABminusVega": "mag"}}
    assert fetched == {"folder": str(johnson), "bands": ["B", "I", "J", "M", "R", "U", "V"],
                       "mesa_inlist_lines": [f"instrument = '{johnson}'"]}
    sed = _sloped_sed(t)  # the grid g, its spectrum 3000 to 9000 A
    (t.tmp / "g" / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\n")  # what MESA's inlist needs
    grids, magnitudes, spectrum, grid_line, set_line = _mcp_calls(
        mcp_server.server(), ("list_grids", {}),
        ("synthetic_photometry", {"grid": "g", "stars": [{"id": "a", "teff": 5500, "logg": 4.25, "metallicity": 0}],
                                  "filters": ["Generic/Johnson"], "systems": ["AB"]}),
        ("get_spectrum", {"grid": "g", "teff": 5500, "logg": 4.25, "metallicity": 0, "wavelength_min": 4950,
                          "wavelength_max": 5100}),
        ("mesa_inlist", {"name": "g"}), ("mesa_inlist", {"name": str(johnson)}))
    assert [g["name"] for g in grids["grids"]] == ["g"] and grids["units"]["teff_range"] == "K"
    row = magnitudes["rows"][0]
    assert row["id"] == "a" and row["M_AB"] is None and "mag" in magnitudes["units"]["magnitudes"]
    assert math.isclose(row["V_AB"], sed.photometry(johnson / "V.dat")["V"].magnitude)
    assert spectrum["wavelength"] == [5000.0, 5100.0] and spectrum["n_points"] == 2
    assert np.allclose(spectrum["flux"], [1.0, (5100 / 5000) ** -2]) and spectrum["units"]["wavelength"] == "Angstrom"
    assert grid_line["lines"] == [f"stellar_atm = '{t.tmp / 'g'}'"] and set_line["lines"] == fetched["mesa_inlist_lines"]


@row
def the_mcp_server_fetches_a_grid_and_says_its_size(t):
    # fetch_grid (Nill, 1 Dec 2026): SED.fetch with the ranges given; the result gives the folder, what was fetched,
    # its size and the MESA inlist line.
    from sed_tools import mcp_server

    asked = []

    def fetch(name, **ranges):
        asked.append(ranges)
        shutil.copytree(KURUCZ, t.tmp / name)
        return SED(catalog=SED._load_catalog_from_dir(t.tmp / name, name, "njm"))

    t.mp.setattr(SED, "_model_root", t.tmp)
    t.mp.setattr(SED, "fetch", fetch)
    fetched, = _mcp_calls(mcp_server.server(), ("fetch_grid", {"name": GRID, "teff_max": 6000}))
    size = sum(path.stat().st_size for path in KURUCZ.iterdir()) / 1e6
    assert asked == [{"source": None, "teff_min": None, "teff_max": 6000, "logg_min": None, "logg_max": None,
                      "metallicity_min": None, "metallicity_max": None}]
    assert fetched == {"folder": str(t.tmp / GRID), "source": "njm", "n_spectra": 12, "teff_range": [5750.0, 6250.0],
                       "logg_range": [4.0, 4.5], "metallicity_range": [-0.5, 0.0], "size_mb": round(size, 1),
                       "mesa_inlist_lines": [f"stellar_atm = '{t.tmp / GRID}'"],
                       "note": f"12 spectra, {size:.1f} MB on disk", "units": fetched["units"]}


@row
def the_mcp_server_runs_over_stdio(t):
    # What Claude Desktop, Claude Code and the others do: start sed-tools-mcp and talk to it over stdin and stdout.
    # What SED_Tools prints goes to standard error: a line left in the buffer was written to the protocol at exit.
    import matplotlib
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client

    write_flux_cube(t.tmp / "data" / "stellar_models" / "g" / "flux_cube.bin", [5000.0, 6000.0], [4.0], [0.0],
                    [1000.0, 2000.0], np.ones((2, 1, 1, 2)))
    printing = ("from sed_tools.api import SED; from sed_tools import mcp_server; query = SED.query; "
                "SED.query = lambda **k: (print('printed by a query'), query(**k))[1]; mcp_server.main()")
    server = StdioServerParameters(command=sys.executable, args=["-c", printing], env=dict(
        os.environ, HOME=str(t.tmp), SED_DATA_DIR=str(t.tmp / "data"), MPLCONFIGDIR=matplotlib.get_configdir()))
    with open(t.tmp / "stderr", "w") as errlog:  # the server's own; pytest's capture has no file descriptor
        grids, = _mcp_calls(stdio_client(server, errlog=errlog), ("list_grids", {}))
    assert [(g["name"], g["teff_range"]) for g in grids["grids"]] == [("g", [5000.0, 6000.0])]
    assert "printed by a query" in (t.tmp / "stderr").read_text()


@row
def import_dry_run_counts_spectra_lacking_a_parameter(t):
    src = t.tmp / "src"
    src.mkdir()
    _spectrum().save(src / "good.txt")
    _spectrum(metallicity=float("nan")).save(src / "no_meta.txt")
    report = SED.import_grid(src, name="Grid", model_root=t.tmp / "models", dry_run=True)
    assert report["n_missing"] == 1


@row
def import_bundles_and_builds_the_cube_of_the_spectra_it_copied(t):
    src = t.tmp / "src"
    src.mkdir()
    _spectrum().save(src / "a.txt")
    _spectrum(teff=6000.0).save(src / "b.txt")
    built = []
    t.mp.setattr(api, "build_h5_bundle", lambda folder, bundle: built.append(("h5", Path(folder), Path(bundle).name)))
    t.mp.setattr(api, "_build_flux_cube", lambda folder: built.append(("cube", Path(folder))))
    result = SED.import_grid(src, name="Grid", model_root=t.tmp / "models", flux_unit="flam")
    dest = t.tmp / "models" / "Grid"
    assert Path(result["dest"]) == dest and sorted(p.name for p in dest.glob("*.txt")) == ["a.txt", "b.txt"]
    assert built == [("h5", dest, "Grid.h5"), ("cube", dest)]


@row
def combine_without_a_flux_cube_returns_the_grid_it_wrote(t):
    def write(selected, output_dir, visualization=True):  # a combination that wrote no cube
        out = Path(output_dir)
        out.mkdir()
        _spectrum().save(out / "a_000000.txt")
        (out / "lookup_table.csv").write_text("file_name,teff,logg,metallicity\na_000000.txt,5000,4.0,0.0\n")

    t.mp.setattr(api, "_build_combined_grid", write)
    sed = SED.combine(["a", "b"], output="ab", model_root=t.tmp)
    assert [s.filename for s in sed.grid.spectra] == ["a_000000.txt"] and sed.grid.name == "ab"
    assert sed.grid.spectra[0].teff == 5000.0
    assert "Successfully combined 2 spectral grids!" in t.capsys.readouterr().out


@row
def filter_query_warns_about_discovery_errors(t):
    from sed_tools.filters.library import FilterLibrary

    filters = filters_api(t)
    report = {"entries": [{"key": "HST", "label": "HST", "sources": ["original"]}],
              "errors": ["SVO facility list: connection refused"]}
    t.mp.setattr(FilterLibrary, "facilities", lambda self: report)
    with _api_warnings(t):
        rows = filters.query(include_local=False)
    assert [row["facility"] for row in rows] == ["HST"]
    assert "Filter discovery: SVO facility list: connection refused" in t.caplog.text


@row
def bibtex_citations_raise_when_a_target_failed(t):
    from sed_tools.filters.njm_catalogue import CatalogueError

    filters = filters_api(t)
    result = {"instruments": [], "references": [], "acknowledgements": [], "errors": ["A/B: not cached"]}
    t.mp.setattr(filters, "citations", classmethod(lambda cls, *targets, **kwargs: result))
    with pytest.raises(CatalogueError, match="Cannot cite every target: A/B: not cached"):
        filters.cite("A/B", format="bibtex")
    assert "[filters] A/B: not cached" in filters.cite("A/B", format="text")


PLOT_NOTICE = {"plot_warns_when_njm_cannot_resolve_an_instrument_name": True,  # whether NJM's catalogue lists it
               "plot_fetches_a_set_njm_never_listed_without_a_notice": False}


def _plot_notice(t, njms):
    from sed_tools.filters.library import FilterLibrary
    from sed_tools.filters.njm_catalogue import CatalogueError

    filters = filters_api(t)
    t.mp.setattr(FilterLibrary, "_bundled", {"Fac": {"instruments": {"Cam": {"bands": ["g"]}}}} if njms else {})
    fetched = t.tmp / "fetched" / "Fac" / "Cam"
    fetched.mkdir(parents=True)
    (fetched / "g.dat").write_text("Wavelength,Transmission\n4000,0\n4500,1\n5000,0\n")
    catalogue = SimpleNamespace(resolve=lambda facility, instrument: _raise(
        CatalogueError(f"NJM does not serve {facility}/{instrument}")))
    t.mp.setattr(filters, "_fetch_published", classmethod(lambda cls, fac, inst, filter_root=None: fetched))
    with _api_warnings(t):
        chosen = filters._plot_bands(("Fac/Cam",), None, catalogue, fetch=True)
    assert chosen == [("Fac", "Cam", "g", fetched)]
    # A set NJM never listed was shown with its other source, so NJM not serving it is no news.
    assert ("NJM does not serve Fac/Cam; fetching Fac/Cam under the name given" in t.caplog.text) == njms


@row
def ml_generator_parameter_ranges_need_the_trained_ranges(t):
    generator = MLGenerator(base_dir=None)
    generator._generator = SimpleNamespace(config={"parameter_ranges": {
        "teff": [3000, 9000], "logg": [0, 5], "meta": [-2, 0.5]}})
    assert generator.parameter_ranges() == {"teff": (3000, 9000), "logg": (0, 5), "metallicity": (-2, 0.5)}
    generator._generator = SimpleNamespace(config={})
    with pytest.raises(KeyError, match="parameter_ranges"):
        generator.parameter_ranges()


def _precompute_writes(t, *names):
    """precompute_flux_cube replaced by one that writes these files (or nothing)."""
    def fake(model_dir, output_file):
        for name in names:
            (Path(model_dir) / name).write_text("built")

    t.mp.setattr(importlib.import_module("sed_tools.cube.build"), "precompute_flux_cube", fake)


@row
def flux_cube_helper_raises_when_nothing_new_was_written(t):
    from sed_tools.api import _build_flux_cube

    (t.tmp / "flux_cube.bin").write_text("from an earlier build")
    _precompute_writes(t)
    with pytest.raises(RuntimeError, match="No flux cube was built in"):
        _build_flux_cube(t.tmp)


@row
def grid_write_says_when_it_built_one_cube_per_variant(t):
    _precompute_writes(t, "variants_index.csv")
    SpectralGrid(name="Grid", source="local", spectra=[_spectrum()]).write(t.tmp / "out", build_h5=False)
    out = t.capsys.readouterr().out
    assert "Built one flux cube per extra-axis variant" in out and "Built flux_cube.bin" not in out


@row
def ml_generator_writes_outputs_beside_the_loaded_model(t):
    calls = []

    class Generator:
        def __init__(self, path=None):
            self.config = {}

        def generate_with_outputs(self, **kwargs):
            calls.append(kwargs["output_dir"])

    t.mp.setattr("sed_tools.ml.generator.SEDGenerator", Generator)
    (t.tmp / "models" / "gen").mkdir(parents=True)
    MLGenerator(base_dir=t.tmp).load("gen").generate_with_outputs(5800, 4.4, 0.0)
    assert calls == [str(t.tmp / "models" / "gen" / "SED")]


def tagged(path):
    return SimpleNamespace(path=path, detector_type="photon", source="svo", filter_id="F", changed=True,
                           migrated=False, note="", kept=False, resolved_type="photon", resolved_source="svo")


def _tag_with(t, bands, tag):
    """Filter files for ``bands`` in the row's folder, tagged by ``tag``; returns Filters."""
    import sed_tools.filters.curve_metadata as fm

    for band in bands:
        (t.tmp / f"{band}.dat").write_text("Wavelength,Transmission\n1,1\n")
    t.mp.setattr(fm, "SVOMetadataClient", lambda: None)
    t.mp.setattr(fm, "tag_filter_file", tag)
    return filters_api(t)


@row
def tagging_one_facility_finishes_every_file_then_lists_failures(t):
    def tag(path, **kwargs):
        if path.stem == "r":
            raise requests.ConnectionError("SVO timed out")
        return tagged(path)

    filters = _tag_with(t, "gri", tag)
    with pytest.raises(RuntimeError, match=r"(?s)1 of 3 filter files could not be tagged.*r\.dat: SVO timed out"):
        filters.tag_detector_types(t.tmp, facility="Fac")
    out = t.capsys.readouterr().out
    assert "g.dat: photon [svo]" in out and "i.dat: photon [svo]" in out


@row
def tagging_stops_at_once_when_svo_is_unreachable(t):
    import sed_tools.filters.curve_metadata as fm

    calls = []

    def tag(path, **kwargs):
        calls.append(path.stem)
        raise fm.SVOUnreachableError("SVO unreachable")

    filters = _tag_with(t, "gr", tag)
    with pytest.raises(fm.SVOUnreachableError):
        filters.tag_detector_types(t.tmp, facility="Fac")
    assert len(calls) == 1


# ----------------------------------------------------------------------
# Public API (0.4.1 names, most of them) that nothing else calls: Spectrum, SpectralGrid, SpectralGridInfo
# ----------------------------------------------------------------------
@row
def spectrum_to_dict(t):
    s = _spectrum(5000.0, 4.5, 0.0, "5000.0.txt")
    assert s.to_dict() == {"wavelength": s.wavelength, "flux": s.flux, "teff": 5000.0, "logg": 4.5,
                           "metallicity": 0.0, "filename": "5000.0.txt"}


@row
def spectral_grid_axes_and_indexing(t):
    grid = SpectralGrid("G", "local", [_spectrum(*point, f"{point[0]}.txt") for point in
                                       [(6000.0, 4.0, 0.0), (5000.0, 4.5, -1.0), (5000.0, 4.0, 0.0)]])
    assert grid.teff_grid.tolist() == [5000.0, 6000.0]
    assert grid.logg_grid.tolist() == [4.0, 4.5]
    assert grid.metallicity_grid.tolist() == [-1.0, 0.0]
    assert grid[1].logg == 4.5 and grid[-1].teff == 5000.0


@row
def spectral_grid_filter_raises_on_a_minimum_above_its_maximum(t):
    # It returned an empty grid; one rule for a reversed range (ui_utils.ordered_range), as SED.fetch's bounds.
    grid = SpectralGrid("G", "local", [_spectrum(5000.0), _spectrum(6000.0)])
    with pytest.raises(ValueError, match="6000 to 5000 is reversed"):
        grid.filter(teff_min=6000.0, teff_max=5000.0)
    assert [s.teff for s in grid.filter(teff_min=5000.0, teff_max=5000.0)] == [5000.0]  # one value is a range
    assert len(grid.filter(teff_min=5500.0)) == 1  # one bound leaves the other side open


@row
def grid_info_covers_a_point_and_shows_its_ranges(t):
    info = SpectralGridInfo("G", "njm", teff_range=(4000.0, 6000.0), logg_range=(4.0, 5.0))
    assert info.covers(5000.0, 4.5, 3.0)  # no [M/H] range: any value is covered
    assert info.covers() and not info.covers(teff=7000.0) and not info.covers(logg=3.9)
    assert repr(info) == "SpectralGridInfo('G', source='njm', teff=(4000.0, 6000.0), logg=(4.0, 5.0))"
    assert repr(SpectralGridInfo("G", "svo", n_spectra=3)) == "SpectralGridInfo('G', source='svo', n_spectra=3)"


@row
def query_fetch_and_local_reach_the_njm_and_svo_grids(t):
    njm_grids(t)
    for source in ("svo", "msg", "mast"):
        t.mp.setattr(GRABBERS[source], fake_grabber(["SVOgrid"] if source == "svo" else []))
    t.mp.setattr(SED, "_model_root", t.tmp)
    assert [(g.name, g.source) for g in api.query(include_local=False)] == [("SVOgrid", "svo"), (GRID, "njm")]
    sed = api.fetch(GRID, source="njm", teff_min=5900, teff_max=6100)
    assert len(sed.grid) == 4 and sed.grid.teff_grid.tolist() == [6000.0]
    assert [g.name for g in api.query(source="local", include_remote=False)] == [GRID]
    local = api.local(GRID, filter_root=t.tmp / "filters")
    node = next(s for s in local.grid if (s.logg, s.metallicity) == (4.5, 0.0))
    at_node = local(6000.0, 4.5, 0.0)
    assert len(local.grid) == 4 and np.array_equal(at_node.wavelength, node.wavelength)
    assert np.allclose(at_node.flux, node.flux, rtol=1e-9, atol=0)


def _installed(t):
    """Cool (Teff 4000-5000) and Hot (Teff 5000-7000), at log g 4-5 and [M/H] -1-0, and a folder without a cube."""
    for name, teff in {"Cool": [4000.0, 5000.0], "Hot": [5000.0, 6000.0, 7000.0]}.items():
        write_flux_cube(t.tmp / name / "flux_cube.bin", teff, [4.0, 5.0], [-1.0, 0.0], [4000.0, 5000.0, 6000.0],
                        np.ones((len(teff), 2, 2, 3)))
    (t.tmp / "Empty").mkdir()
    return t.tmp


@row
def find_model_lists_the_grids_covering_a_point_nearest_first(t):
    installed = _installed(t)
    sed = SED(model_root=installed, filter_root=installed / "filters")
    assert [m.name for m in sed.find_model(5000, 4.5, -0.5)] == ["Cool", "Hot"]  # equally near: by name
    assert [m.name for m in sed.find_model(5000, 4.5, -0.5, limit=1)] == ["Cool"]
    [hot] = sed.find_model(6500, 4.5, -0.5)
    assert hot.as_dict() == {"name": "Hot", "flux_cube": str(installed / "Hot" / "flux_cube.bin"),
                             "teff_range": (5000.0, 7000.0), "logg_range": (4.0, 5.0),
                             "metallicity_range": (-1.0, 0.0), "distance": pytest.approx(0.75),
                             "contains_point": True, "covers_range": False}
    assert sed.find_model(8000, 4.5, -0.5) == []
    partial = GridFinder(model_root=installed).find_model(8000, 4.5, -0.5, allow_partial=True)
    assert [(m.name, m.contains_point) for m in partial] == [("Hot", False), ("Cool", False)]
    assert partial[0] < partial[1]  # ModelMatch orders by distance


@row
def model_selects_a_grid_to_interpolate(t):
    installed = _installed(t)
    sed = SED(model_root=installed, filter_root=installed / "filters")
    chosen = sed.model("Hot")
    assert sed.model() is chosen and chosen.name == "Hot"
    assert sed(6500, 4.5, -0.5).flux.tolist() == pytest.approx([1.0, 1.0, 1.0])


@row
def the_grid_finder_resolves_a_model_and_takes_z_for_metallicity(t):
    installed = _installed(t)
    finder = GridFinder(model_root=installed, filter_root=installed / "filters")
    cube, loose = installed / "Hot" / "flux_cube.bin", installed / "Loose.bin"
    loose.write_bytes(cube.read_bytes())
    # the cube, its folder, a grid's name, the name of a <name>.bin under the model root
    for given, found in ((cube, cube), (installed / "Hot", cube), ("Hot", cube), ("Loose", loose)):
        assert finder._resolve_model_path(given) == found
    with pytest.raises(FileNotFoundError, match="Could not resolve model 'Empty'"):
        finder.model("Empty")
    assert finder.model("Loose").flux_cube_path == loose and finder.model("Hot").name == "Hot"
    assert finder.model("Loose").name == finder.model(loose).name == "Loose"  # not the model root's name
    for call in ({"z": -0.5}, {"Z": -0.5}, {"metallicity": -0.5}):
        assert finder(6000, 4.5, **call).flux.tolist() == pytest.approx([1.0, 1.0, 1.0])
    with pytest.raises(TypeError, match="Unexpected keyword arguments: feh"):
        finder(6000, 4.5, feh=0.0)


@row
def coverage_reports_a_local_grid(t):
    shutil.copytree(KURUCZ, t.tmp / GRID)
    summary = SED.coverage(GRID, model_root=t.tmp, plot=False)
    assert summary["n_spectra"] == 12 and summary["axes"]["teff"]["unique"].tolist() == [5750.0, 6000.0, 6250.0]
    assert f"Coverage: {GRID}" in t.capsys.readouterr().out


@row
def coverage_counts_the_nodes_of_a_grid_without_log_g_or_metallicity(t):
    # A missing axis made every node "unknown": bbody reported 0 nodes and 0 % fill (review 24 Nov 2026, api.md 4).
    (t.tmp / "bb").mkdir()
    (t.tmp / "bb" / "lookup_table.csv").write_text("file_name,teff\na.txt,3000\nb.txt,4000\nc.txt,5000\n")
    summary = SED.coverage("bb", model_root=t.tmp, plot=False)
    assert (summary["n_distinct_nodes"], summary["full_product"], summary["fill_fraction"]) == (3, 3, 1.0)


@row
def a_reversed_range_raises_from_the_cli_flags_fetch_the_grid_finder_and_mast(t):
    # One rule (ui_utils.ordered_range), as in the menus and the ML completer. The CLI flags passed a reversed
    # cut on, SED.fetch looked for spectra within it, and find_grids/find_model and the MAST cuts swapped its ends.
    from sed_tools.grids import mast

    assert run_cli(t.mp, "grids", "--source", "svo", "--models", "X", "--base", str(t.tmp),
                   "--teff", "8000", "3500") == 1
    assert "8000 to 3500 is reversed" in t.capsys.readouterr().err
    with pytest.raises(ValueError, match="reversed"):
        SED.fetch("X", source="svo", teff_min=8000, teff_max=3500, model_root=t.tmp / "fetched")
    assert not (t.tmp / "fetched").exists()  # raised before anything was made or asked
    with pytest.raises(ValueError, match="reversed"):
        GridFinder(model_root=t.tmp).find_grids(teff_range=(8000, 3500))
    with pytest.raises(ValueError, match="reversed"):
        mast._in_range(5000.0, (8000.0, 3500.0))
    with pytest.raises(ValueError, match="reversed"):
        mast._apply_wl_range(np.array([1.0, 2.0]), np.array([1.0, 1.0]), None, (2.0, 1.0))


# ----------------------------------------------------------------------
# MLCompleter, MLGenerator and the 0.4.1 ml API, on a tiny grid
# ----------------------------------------------------------------------
def _tiny_training(t):
    """CPU torch, the tiny library, and no training plots; returns torch."""
    torch = cpu_torch(t)
    tiny_library(t)
    for engine, names in ((SEDCompleter, ("_plot_training_results", "_plot_prediction_examples")),
                          (SEDGenerator, ("_plot_training", "_plot_predictions"))):
        for name in names:
            t.mp.setattr(engine, name, lambda self, *args, **kwargs: None)
    return torch


@row
def ml_completer_trains_and_loads_a_model(t):
    _tiny_training(t)
    completer = SED.ml_completer(model_root=t.tmp)
    assert (completer.base_dir, completer.models_dir) == (t.tmp, "models")
    assert completer.train("lib", epochs=1, batch_size=3) is completer and completer._model.is_trained
    assert [m["name"] for m in ml.Completer.available_models(str(t.tmp / "models"))] == ["lib_completer"]
    loaded = SED.ml_completer(model_root=t.tmp).load("lib_completer")
    assert repr(loaded._model) == f"<Completer(trained @ {t.tmp / 'models' / 'lib_completer'})>"


@row
def ml_generator_trains_lists_and_loads_a_model(t):
    _tiny_training(t)
    t.mp.setattr(SED, "_model_root", t.tmp)
    generator = SED.ml_generator()
    assert generator.train("lib", epochs=1, batch_size=3) is generator
    # list_models() read ./models, not the <model_root>/models that train() saves to and load() reads.
    assert MLGenerator.list_models() == generator.list_models() == MLGenerator.list_models(str(t.tmp / "models"))
    [listed] = MLGenerator.list_models()
    assert listed["name"] == "sed_generator_lib"
    assert listed["parameter_ranges"] == {"teff": [4000.0, 6000.0], "logg": [4.0, 4.5], "meta": [-0.5, 0.0]}
    loaded = SED.ml_generator(model_root=t.tmp).load("sed_generator_lib")
    wl, flux = loaded.generate(5000.0, 4.25, -0.25)
    assert wl.shape == flux.shape == (1000,) and np.isfinite(flux).all()


@row
def the_041_completer_api_loads_and_describes_a_model(t):
    _tiny_training(t)
    lib, first, second = t.tmp / "lib", t.tmp / "models" / "a", t.tmp / "models" / "b"
    for path in (first, second):
        SEDCompleter().train(str(lib), str(path), epochs=1, batch_size=3, hidden_layers=[8], verbose=False)
    loaded = ml.load_completer(str(first))
    assert isinstance(loaded, SEDCompleter) and loaded.config["architecture"]["hidden_layers"] == [8]
    assert repr(ml.Completer()) == "<Completer(untrained)>"
    assert repr(ml.Completer(str(second))) == f"<Completer(trained @ {second})>"
    assert ml.Completer().load(str(first)).model_path == str(first)
    assert sorted(m["name"] for m in ml.Completer.available_models(str(t.tmp / "models"))) == ["a", "b"]


@row
def ml_completer_extends_a_grid_and_the_041_functions_complete_and_list(t):
    # MLCompleter.extend, ml.complete_sed and ml.list_models were public and run by no row (review 24 Nov 2026).
    _tiny_training(t)
    completer = SED.ml_completer(model_root=t.tmp).train("lib", epochs=1, batch_size=3)
    shutil.copytree(KURUCZ, t.tmp / GRID)
    extended = completer.extend(GRID, wavelength_range=(500.0, 60000.0))
    assert len(extended) == 12  # every spectrum of the grid
    assert all(s.wavelength.min() <= 500.0 and s.wavelength.max() >= 60000.0 for s in extended)
    assert all(np.isfinite(s.flux).all() for s in extended)
    assert [m["name"] for m in ml.list_models(str(t.tmp / "models"))] == ["lib_completer"]
    spectrum = extended[0]
    inside = (spectrum.wavelength > 3000.0) & (spectrum.wavelength < 9000.0)
    wl, flux = ml.complete_sed(ml.load_completer(str(t.tmp / "models" / "lib_completer")), spectrum.wavelength[inside],
                               spectrum.flux[inside], teff=spectrum.teff, logg=spectrum.logg,
                               meta=spectrum.metallicity, extension_range=(1000.0, 20000.0))
    assert wl.shape == flux.shape and wl.min() <= 1000.0 and wl.max() >= 20000.0 and np.isfinite(flux).all()


# ----------------------------------------------------------------------
# Smaller pieces
# ----------------------------------------------------------------------
@row
def ui_settings_come_from_the_config_file(t):
    assert config.get_ui_config() == {"terminal_plots": "auto", "terminal_color": "auto"}  # the shipped defaults
    config._CONFIG_FILE.write_text('[ui]\nterminal_plots = "Always"\nterminal_color = "never"\n')
    assert config.get_ui_setting("terminal_plots") == "always"
    assert config.get_ui_setting("unset", default="never") == "never"


@row
def available_memory_is_what_psutil_reports_when_it_is_installed(t):
    from sed_tools import _constants

    t.mp.setattr(_constants, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=123 << 30)))
    assert _constants.available_memory_bytes() == 123 << 30


@row
def list_txt_spectra_gives_the_names_of_the_top_level_spectra(t):
    for name in ("b.txt", "a.TXT", "c.dat", "sub/d.txt"):
        (t.tmp / name).parent.mkdir(exist_ok=True)
        (t.tmp / name).write_text("1 1\n")
    assert sed_tools.list_txt_spectra(str(t.tmp)) == ["a.TXT", "b.txt"]


@row
def collision_config_repr(t):
    assert repr(CollisionConfig("filter", {"alpha": "0.0"}, source="model")) == (
        "CollisionConfig(strategy='filter', filter_specs={'alpha': '0.0'}, source='model')")


@row
def atmospheres_lists_the_installed_sites(t):
    atmosphere_site(t.tmp, "lsst_std", STALE, ["am1.20.dat"])
    assert Filters.atmospheres(t.tmp / "filters", include_remote=False) == {"lsst_std": {
        "altitude_m": 2647.0, "airmass": [1.2], "pwv": [], "unstated_airmass": False, "source": "Rubin",
        "kind": None, "model": None, "model_version": None, "citation": None}}


@row
def every_module_star_imports_and_keeps_its_recorded_names(t):
    # Older code runs `from sed_tools.filters.svo import *`: it fails outright once a module's __all__
    # names something gone, and a dropped name breaks whoever used it. tests/star_imports.py records the
    # surface in tests/fixtures/star_imports.json (its docstring gives the one command); names may be added.
    # A module whose optional dependency is not installed is skipped. Run apart, so that importing every
    # module leaves this process as it was.
    out = t.tmp / "surface.json"
    done = subprocess.run([sys.executable, str(Path(__file__).with_name("star_imports.py")), "--out", str(out)],
                          env={**os.environ, "HOME": str(t.tmp)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    now = json.loads(out.read_text())
    recorded = json.loads((Path(__file__).parent / "fixtures" / "star_imports.json").read_text())
    failing = {module: names for module, names in now.items() if isinstance(names, str)}
    lost = {module: "the module is gone" if module not in now else sorted(set(names) - set(now[module]))
            for module, names in recorded.items()
            if module not in now or (isinstance(now[module], list) and set(names) - set(now[module]))}
    assert not failing and not lost, f"star imports that fail: {failing}; recorded names no longer given: {lost}"


# ----------------------------------------------------------------------
# Programmatic use as 0.4.1 documented it: grid names, find_atm, interpolation, photometry
# ----------------------------------------------------------------------
DEMO_WL = np.array([4000.0, 5000.0])


def _cube(t, name, teff, logg, flux=1.0):
    """A flat 2 x 2 x 2 cube at [M/H] -1 and 0, 4000 and 5000 Å."""
    write_flux_cube(t.tmp / name / "flux_cube.bin", teff, logg, [-1.0, 0.0], DEMO_WL, np.full((2, 2, 2, 2), flux))


def _evaluated(t, flux, **roots):
    """A flat cube found with find_grids, loaded with model(), and evaluated at 1500 K, log g 1.5, -0.5."""
    _cube(t, "demo", [1000.0, 2000.0], [1.0, 2.0], flux)
    sed = GridFinder(model_root=t.tmp, **roots)
    atm = sed.find_grids(teff_range=(1000.0, 2000.0), logg_range=(1.0, 2.0), metallicity_range=(-1.0, 0.0))
    return sed.model(atm[0])(teff=1500.0, logg=1.5, metallicity=-0.5)


def _gaia_photometry(t):
    """Photometry of the flat cube (2.0) through a GAIA filter."""
    curve = t.tmp / "filters" / "GAIA" / "GAIA.dat"
    curve.parent.mkdir(parents=True)
    curve.write_text("# wavelength_unit = angstrom\n4000 1.0\n5000 1.0\n")
    return _evaluated(t, 2.0, filter_root=t.tmp / "filters").photometry("Gaia")


@row
def spectral_grid_names_preserve_api_compatibility(t):
    from sed_tools import Catalog, CatalogInfo, SpectralGrid, SpectralGridInfo
    from sed_tools.api import SED

    assert SpectralGrid is Catalog
    assert SpectralGridInfo is CatalogInfo
    grid = SpectralGrid(name="example", source="local")
    sed = SED(catalog=grid)
    assert sed.grid is sed.cat is grid


@row
def spectral_grid_discovery_names(t):
    from sed_tools import SED, find_grids

    _cube(t, "demo", [4000.0, 6000.0], [3.0, 5.0])
    sed = SED(model_root=t.tmp)
    assert sed.available_grids() == ["demo"]
    matches = find_grids(teff_range=(4500.0, 5500.0), model_root=t.tmp)
    assert [match.name for match in matches] == ["demo"]


@row
def find_atm_alias(t):
    _cube(t, "demo", [4000.0, 6000.0], [3.0, 5.0])
    matches = sed_tools.find_atm(teff_range=(4500.0, 5500.0), logg_range=(3.5, 4.5),
                                 metallicity_range=(-0.5, 0.0), model_root=t.tmp)  # within the cube's [M/H] [-1, 0]
    assert len(matches) >= 1


@row
def find_grids_returns_model_match(t):
    _cube(t, "m1", [4000.0, 6000.0], [3.0, 5.0])
    matches = GridFinder(model_root=t.tmp).find_grids(teff_range=(4500.0, 5500.0), logg_range=(3.5, 4.5),
                                                    metallicity_range=(-0.5, 0.0))
    assert len(matches) >= 1
    m = matches[0]
    assert hasattr(m, "name")
    assert hasattr(m, "contains_point")
    assert hasattr(m, "teff_range")
    assert hasattr(m, "logg_range")
    assert hasattr(m, "metallicity_range")


@row
def find_grids_no_match(t):
    _cube(t, "m1", [4000.0, 5000.0], [3.0, 4.0])
    matches = GridFinder(model_root=t.tmp).find_grids(teff_range=(50000.0, 60000.0), logg_range=(3.5, 4.5),
                                                    metallicity_range=(-0.5, 0.0))
    assert matches == []


@row
def interpolation_returns_correct_shape(t):
    result = _evaluated(t, 3.0)
    assert result.wavelength.shape == DEMO_WL.shape
    assert result.flux.shape == DEMO_WL.shape


@row
def interpolation_flat_field(t):
    flux_value = 2.0
    result = _evaluated(t, flux_value)
    assert np.allclose(result.flux, flux_value)


@row
def photometry_ab_magnitude_finite(t):
    phot = _gaia_photometry(t)
    assert "GAIA" in phot
    assert math.isfinite(phot["GAIA"].magnitude)
    assert phot["GAIA"].system == "AB"


@row
def photometry_magnitude_formula(t):
    g = _gaia_photometry(t)["GAIA"]
    expected = -2.5 * math.log10(g.flux_density / AB_ZERO_FLUX)
    assert math.isclose(g.magnitude, expected)


@row
def evaluated_sed_properties(t):
    result = _evaluated(t, 1.0)
    assert math.isclose(result.teff, 1500.0)
    assert math.isclose(result.logg, 1.5)
    assert math.isclose(result.metallicity, -0.5)


# ----------------------------------------------------------------------
# The config file and the data directory
# ----------------------------------------------------------------------
@row
def env_var_overrides_default(t):
    from importlib import reload

    import sed_tools.config as cfg

    t.mp.setenv("SED_DATA_DIR", str(t.tmp))
    reload(cfg)  # re-import to pick up the environment
    assert cfg.get_data_dir() == t.tmp
    t.mp.delenv("SED_DATA_DIR")
    reload(cfg)


@row
def config_reads_toml_with_tomli_where_python_has_no_tomllib(t):
    from importlib import reload

    parser = config.tomllib
    t.mp.setitem(sys.modules, "tomllib", None)  # Python 3.10, which has no tomllib
    t.mp.setitem(sys.modules, "tomli", parser)  # the dependency declared there, which became tomllib
    reload(config)  # as env_var_overrides_default does; nothing is written while it points at ~/.sed_tools
    assert config.tomllib is parser
    (t.tmp / "ui.toml").write_text('[ui]\nterminal_color = "never"\n')
    assert config.load_toml(t.tmp / "ui.toml") == {"ui": {"terminal_color": "never"}}


@row
def set_data_dir_asks_then_moves_and_says_what_was_left(t):
    t.mp.delenv("SED_DATA_DIR", raising=False)
    old, new, third = t.tmp / "old", t.tmp / "new", t.tmp / "third"
    config._CONFIG_FILE.write_text(f'data_dir = "{old}"\nverbose = true\nquiet = false\nthreads = 4\nscale = 0.5\n')
    for root, text in ((old, "old"), (new, "new")):
        (root / "filters" / "A").mkdir(parents=True)
        (root / "filters" / "A" / "clash.dat").write_text(text)
    prompts = answer(t.mp, "y")
    config.set_data_dir(str(new), interactive=True)
    assert prompts == [f"Move existing data from {old} to {new}? [y/N] "]
    out = t.capsys.readouterr().out
    assert (f"  1 file(s) differ between old and target and were NOT moved (target kept). Reconcile by hand:\n"
            f"    old:    {old / 'filters' / 'A' / 'clash.dat'}\n"
            f"    target: {new / 'filters' / 'A' / 'clash.dat'}\n") in out
    assert f"  1 file(s) remain under {old} (conflicts and/or non-empty dirs). Nothing was overwritten." in out
    assert (new / "filters" / "A" / "clash.dat").read_text() == "new"
    # The settings already in the file are kept, with their types.
    assert config.load_user_config() == {"data_dir": str(new), "verbose": True, "quiet": False, "threads": 4,
                                         "scale": 0.5}
    t.mp.setenv("SED_DATA_DIR", str(new))  # the data directory in use, whatever the file says
    config.set_data_dir(str(third), move=True)
    out = t.capsys.readouterr().out
    assert f"  Old data location {new} fully drained." in out
    assert out.endswith("Note: SED_DATA_DIR is set and overrides the config file until unset.\n")
    assert (third / "filters" / "A" / "clash.dat").read_text() == "new" and not (new / "filters").exists()


@row
def data_dir_default_is_home_relative(t):
    from sed_tools.config import _DEFAULT_DATA_DIR

    home = Path("~").expanduser()
    assert str(_DEFAULT_DATA_DIR).startswith(str(home))


@row
def load_toml_missing_file_is_empty_unless_strict(t):
    missing = t.tmp / "absent.toml"
    assert config.load_toml(missing) == {}
    with pytest.raises(FileNotFoundError):
        config.load_toml(missing, strict=True)


@row
def load_toml_malformed_file_raises_naming_it(t):
    bad = t.tmp / "bad.toml"
    bad.write_text('data_dir = "unterminated\n')
    for strict in (False, True):
        with pytest.raises(ValueError, match="bad.toml"):
            config.load_toml(bad, strict=strict)


@row
def malformed_user_config_stops_data_dir_lookup(t):
    # Used to fall back silently to the default data directory.
    bad = t.tmp / "config.toml"
    bad.write_text("data_dir = \n")
    t.mp.setattr(config, "_CONFIG_FILE", bad)
    t.mp.delenv("SED_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="config.toml"):
        config.get_data_dir()


@row
def move_data_removes_drained_dirs_and_keeps_conflicts(t):
    old, new = t.tmp / "old", t.tmp / "new"
    for root, text in ((old, "old"), (new, "new")):
        (root / "filters" / "A").mkdir(parents=True)
        (root / "filters" / "A" / "same.dat").write_text("x")
        (root / "stellar_models" / "B").mkdir(parents=True)
        (root / "stellar_models" / "B" / "clash.txt").write_text(text)
    (old / "filters" / "OnlyOld").mkdir()
    (old / "filters" / "OnlyOld" / "x.dat").write_text("x")
    (old / "stellar_models" / "B" / "only_old.txt").write_text("old")
    conflicts = config._move_data(old, new)
    assert (new / "filters" / "OnlyOld" / "x.dat").read_text() == "x"  # a folder new lacks is moved whole
    assert (new / "stellar_models" / "B" / "only_old.txt").read_text() == "old"
    assert f"  moved {old / 'filters' / 'OnlyOld'} -> {new / 'filters' / 'OnlyOld'}" in t.capsys.readouterr().out
    assert not (old / "filters").exists()
    assert (old / "stellar_models" / "B" / "clash.txt").read_text() == "old"
    assert (new / "stellar_models" / "B" / "clash.txt").read_text() == "new"
    assert conflicts == [(str(old / "stellar_models" / "B" / "clash.txt"),
                          str(new / "stellar_models" / "B" / "clash.txt"))]


#: name: the answer to the config menu's data-directory question, which keeps it ("q" used to be saved).
CONFIG_KEEPS = {"config_menu_keeps_the_data_directory_on_enter": "", "config_menu_keeps_the_data_directory_on_q": "q",
                "config_menu_keeps_the_data_directory_on_b": "b"}


def _config_menu(t, reply):
    """The config menu (14) answered ``reply``; returns the data directories it saved."""
    from sed_tools import cli

    answer(t.mp, reply)
    changed = []
    t.mp.setattr(cli, "set_data_dir", lambda path, **k: changed.append(path))
    cli.run_config_flow()
    return changed


def _config_menu_keeps(t, reply):
    changed = _config_menu(t, reply)
    assert changed == []  # "q" used to be saved as data_dir = "q"


@row
def config_menu_takes_any_other_answer_as_a_path(t):
    changed = _config_menu(t, str(t.tmp / "q"))
    assert changed == [str(t.tmp / "q")]


def test_api(rows):
    rows(UNKNOWN_SOURCE, _unknown_source)
    rows(PLOT_NOTICE, _plot_notice)
    rows(SCENARIOS)
    rows(CONFIG_KEEPS, _config_menu_keeps)
