"""CLI and ``python -m`` entry points: exit statuses and messages, the menus, pickers and prompts, the CLI
without its optional packages, and the flux cube tool's main().

One test walks the tables below; each row runs isolated (support.Rows) and no row uses the network. Rows
from ``python -m`` runs (MAINS, HELP) start in their own folder; menu and picker rows (MENUS) see an
80-column terminal.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import requests

from sed_tools import cli, ui_utils
from sed_tools.api import SED, Filters
from sed_tools.filters.compose import ComponentError

from support import (CLEAN, CURVE, GRABBERS, KURUCZ, answer, fake_grabber, filters_api, narrow_terminal, run_cli,
                     run_module, scenarios, wide_lines, write_flux_cube, write_lookup)

# runpy warns that a module imported earlier in the session is in sys.modules; python -m starts afresh.
pytestmark = pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package:RuntimeWarning")

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS, row = scenarios()
MAINS, main_row = scenarios()
MENUS, menu_row = scenarios()


def _raise(error):
    raise error


# ----------------------------------------------------------------------
# The filter pickers' stand-ins: a terminal, availability summaries, GAIA's instruments
# ----------------------------------------------------------------------
class Stdin:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def availability(**extra):
    info = {"facility": "Fac", "instrument": "Cam", "bands": ["J", "H"], "published_source": "", "published": "",
            "published_bands": {}, "components": ["filter"], "partial_components": {}, "buildable": ["filter"],
            "component_status": "", "component_availability": {"status": "supported", "builder": None},
            "missing_files": [], "errors": [], "atmosphere": False, "atmosphere_site": None,
            "atmosphere_sites": [], "platform": "ground", "detector_type": "", "detector_type_sources": {},
            "availability_source": "local", "variants": {}}
    info.update(extra)
    info.setdefault("recipes_by_band", {recipe: info["bands"] for recipe in info["buildable"]})
    return info


def summary_inputs(mp, info=None, catalogue=None):
    """Stub what the picker's summary reads (FilterLibrary.available, NJM's catalogue entry); return the calls."""
    from sed_tools.filters.library import FilterLibrary

    calls = []
    mp.setattr(FilterLibrary, "available",
               lambda self, f, i, remote=True: calls.append(f"{f}/{i}") or (info or availability()))
    mp.setattr(cli.filters, "_catalogue_entry", lambda *a, **k: catalogue or {
        "info": None, "properties": None, "errors": ["NJM does not serve it"]})
    return calls


GAIA_INSTRUMENTS = [
    {"key": name, "label": name, "fetch_key": name, "sources": sources, "description": description}
    for name, sources, description in [
        ("DR2", ["njm", "original"], "Gaia DR2 passbands (Evans et al. 2018)"),
        ("DR2r", ["njm", "original"], "Gaia DR2 revised passbands (Evans et al. 2018)"),
        ("GAIA", ["njm"], "Gaia DR3 passbands + BP bright/faint (Maíz Apellániz & Weiler 2018)"),
        ("GAIA0", ["njm"], "Gaia pre-launch passbands (Jordi et al. 2010)"),
        ("Gaia2m", ["svo"], "Revised passbands for Gaia DR2.")]]


def _picker_library(t, facilities, instruments):
    from sed_tools.filters.library import FilterLibrary

    t.mp.setattr(FilterLibrary, "facilities", lambda self: {"entries": facilities, "errors": []})
    t.mp.setattr(FilterLibrary, "instruments", lambda self, facility: {"entries": instruments, "errors": []})
    fetched = []
    t.mp.setattr(FilterLibrary, "published", lambda self, f, i: fetched.append(f"{f}/{i}") or t.tmp)
    t.mp.setattr(cli.filters, "_offer_composition", lambda directory: None)
    return fetched


def gaia(t):
    """The filter pickers over GAIA and its instruments, NJM up; returns the sets fetched."""
    from sed_tools.filters.library import FilterLibrary

    t.mp.setattr(FilterLibrary, "mirror", SimpleNamespace(is_available=lambda: True))
    return _picker_library(t, [{"key": "GAIA", "label": "GAIA", "fetch_key": "GAIA", "sources": ["njm", "svo"],
                                "description": "Gaia mission."}], GAIA_INSTRUMENTS)


def catalogue(t):
    """The filter pickers over GAIA and 2MASS from SVO, with the summary stubbed; returns the sets fetched."""
    fetched = _picker_library(t, [{"key": "GAIA", "label": "GAIA", "fetch_key": "Gaia", "sources": ["svo"]},
                                  {"key": "TWOMASS", "label": "2MASS", "sources": ["svo"]}],
                              [{"key": "GAIA2", "label": "GAIA2", "fetch_key": "DR2", "sources": ["svo"]},
                               {"key": "Cam", "label": "Cam", "sources": ["svo"]}])
    summary_inputs(t.mp)
    return fetched


# ----------------------------------------------------------------------
# Top-level workflows, the config subcommand and the filter-combine wizard
# ----------------------------------------------------------------------
@row
def top_level_workflows_are_cli_aliases(t):
    import sed_tools

    assert sed_tools.run_rebuild_flow is cli.run_rebuild_flow
    assert sed_tools.run_spectra_flow is cli.run_spectra_flow
    assert sed_tools.run_combine_flow is cli.run_combine_flow
    assert sed_tools.menu is cli.menu


@row
def cli_config_subcommand_show(t):
    t.mp.delenv("SED_DATA_DIR", raising=False)
    with contextlib.suppress(SystemExit):
        run_cli(t.mp, "config")
    captured = t.capsys.readouterr()
    assert "Data directory" in captured.out
    assert run_cli(t.mp, "config", "--set", str(t.tmp / "data")) == 0
    assert f"Data directory set to: {t.tmp / 'data'}\n" in t.capsys.readouterr().out
    assert run_cli(t.mp, "config") == 0
    assert f"Data directory : {t.tmp / 'data'}  [config file (" in t.capsys.readouterr().out
    t.mp.setenv("SED_DATA_DIR", str(t.tmp / "env"))
    assert run_cli(t.mp, "config") == 0
    assert f"Data directory : {t.tmp / 'env'}  [environment variable SED_DATA_DIR]" in t.capsys.readouterr().out


@row
def photometry_prints_the_table_as_csv_or_as_json_with_null_for_inf(t):
    # Nill, 11 Nov 2026 (P1): sed-tools photometry runs sed_tools.photometry_table on a CSV of stars.
    import pandas as pd

    wave = np.arange(3000.0, 8001.0, 100.0)
    write_flux_cube(t.tmp / "stellar" / "tiny" / "flux_cube.bin", [4000.0, 6000.0], [4.0, 5.0], [-0.5, 0.5], wave,
                    np.ones((2, 2, 2, wave.size)) * np.exp(-((wave - 5500.0) / 2000.0) ** 2))
    for band, edges in (("V", "4900 0\n5000 1\n6000 1\n6100 0\n"), ("Far", "9000 0\n9100 1\n9400 1\n9500 0\n")):
        (t.tmp / f"{band}.dat").write_text(f"# WavelengthUnit = Angstrom\n{edges}")
    (t.tmp / "stars.csv").write_text("id,teff,logg,metallicity\na,5000,4.5,0\nb,5500,4.2,0.1\n")
    argv = ["photometry", str(t.tmp / "stars.csv"), "--grid", "tiny", "--base", str(t.tmp / "stellar"),
            "--filters", str(t.tmp / "V.dat"), str(t.tmp / "Far.dat"), "--system", "ab", "ST"]
    assert run_cli(t.mp, *argv) == 0
    table = pd.read_csv(io.StringIO(t.capsys.readouterr().out))
    assert list(table.columns) == ["id", "teff", "logg", "metallicity", "V_AB", "V_ST", "Far_AB", "Far_ST"]
    assert np.isfinite(table["V_AB"]).all() and np.isinf(table["Far_AB"]).all()  # Far is beyond the spectra
    assert run_cli(t.mp, *argv, "--json") == 0
    records = json.loads(t.capsys.readouterr().out)
    assert [r["id"] for r in records] == ["a", "b"] and records[0]["Far_ST"] is None
    # the same number read back twice: to a relative 1e-12, not exactly, because pandas before 3.0 reads a printed
    # number to within one unit in the last place (-21.078273759065095 as ...098 on Python 3.10, CI, 9 Dec 2026)
    assert records[0]["V_AB"] == pytest.approx(table["V_AB"][0], rel=1e-12, abs=0)
    # a table the command cannot use ends in one line and exit status 1, as docs/pipelines.md says, not in a
    # traceback (final review, R5, and stratus run 3: KeyError: 'logg')
    for stars, message in (("id,teff,metallicity\na,5000,0\n", "The table of stars has no logg column"),
                           ("id,teff,logg,metallicity\na,5000,4.5,0\nb,,4.2,0.1\n", "Star 2 of the table (teff=nan"),
                           ("V_AB,teff,logg,metallicity\n1,5000,4.5,0\n",
                            "The table of stars already has a column named V_AB")):
        (t.tmp / "stars.csv").write_text(stars)
        assert run_cli(t.mp, *argv) == 1, message
        captured = t.capsys.readouterr()
        assert captured.err.startswith(f"sed-tools: error: {message}") and captured.err.count("\n") == 1, captured.err
        assert captured.out == "", message


@row
def json_puts_only_the_result_on_stdout_and_the_progress_on_stderr(t):
    t.mp.delenv("SED_DATA_DIR", raising=False)
    assert run_cli(t.mp, "config", "--json") == 0
    captured = t.capsys.readouterr()
    assert json.loads(captured.out)["source"] == "default" and "Data directory :" in captured.err
    summary = {"name": "G", "axes": {"teff": {"unique": np.array([4000.0, 5000.0]), "min": np.float64(4000.0)}},
               "fill_fraction": float("nan"), "_df": object()}
    t.mp.setattr(SED, "coverage", classmethod(lambda cls, name, **kw: print("Coverage: G") or summary))
    assert run_cli(t.mp, "coverage", "--grids", "G", "--no-plot", "--json") == 0
    captured = t.capsys.readouterr()
    assert json.loads(captured.out) == {"grids": [{"name": "G", "axes": {"teff": {"unique": [4000.0, 5000.0],
                                                                                  "min": 4000.0}},
                                                   "fill_fraction": None}], "errors": []}
    assert captured.err == "Coverage: G\n"
    (t.tmp / "U").mkdir()
    (t.tmp / "U" / "lookup_table.csv").write_text("#file_name,teff\na.txt,5000\n")
    assert run_cli(t.mp, "mesa-path", str(t.tmp / "U"), "--json") == 0
    assert json.loads(t.capsys.readouterr().out)["inlist_lines"] == [f"stellar_atm = '{t.tmp / 'U'}'"]


@row
def a_subcommand_that_asks_without_a_terminal_exits_2_at_once(t):
    # A pipeline runs sed-tools without a terminal: a question it cannot answer used to wait on an open stdin, or
    # end as "sed-tools: error: EOFError". In a terminal the question is asked as before.
    t.mp.setitem(cli._COMMANDS, "coverage", lambda args, parser: input("Which grid? "))
    t.mp.setattr("sys.stdin", Stdin(False))
    assert run_cli(t.mp, "coverage") == 2
    assert "sed-tools coverage: error: it asked a question with no terminal attached" in t.capsys.readouterr().err
    # Standard input closed (a shell's <&-) leaves sys.stdin None: every subcommand ended with "AttributeError:
    # 'NoneType' object has no attribute 'isatty'" (stratus run 3, 8 Dec 2026). It is no terminal either.
    t.mp.setattr("sys.stdin", None)
    assert run_cli(t.mp, "coverage") == 2 and sys.stdin is None
    assert "sed-tools coverage: error: it asked a question with no terminal attached" in t.capsys.readouterr().err
    assert run_cli(t.mp, "config") == 0 and "Data directory :" in t.capsys.readouterr().out
    terminal = Stdin(True)
    t.mp.setattr("sys.stdin", terminal)
    t.mp.setitem(cli._COMMANDS, "coverage", lambda args, parser: 0 if sys.stdin is terminal else 1)
    assert run_cli(t.mp, "coverage") == 0


@row
def an_ml_menu_without_a_terminal_exits_2_naming_the_python_interface_and_the_menu(t):
    # The two ML menus have no options for their questions, so the general message ("give the answer as an option
    # (see --help), or run it in a terminal") pointed to options that do not exist. Nill, 9 Dec 2026: they keep
    # stopping with exit status 2, and say what still does every ML task.
    import sed_tools.api as api

    t.mp.setattr("sys.stdin", Stdin(False))
    for command, imports, calls, entry in (
            ("ml_completer", "from sed_tools.api import SED",
             "SED.ml_completer().train(...) trains a model, .load(...) opens a saved one and .extend(...) extends a "
             "grid's spectra", "ML SED Completer"),
            ("ml_generator", "from sed_tools.api import SED, MLGenerator",
             "SED.ml_generator().train(...) trains a model, .load(...) opens a saved one, .generate(...) and "
             ".generate_with_outputs(...) make a spectrum and MLGenerator.list_models() lists the saved models",
             "ML SED Generator")):
        assert run_cli(t.mp, command, "--base", str(t.tmp)) == 2
        captured = t.capsys.readouterr()
        assert captured.err == (
            f"sed-tools {command}: error: it asks questions that no option answers, and no terminal is attached to "
            f"answer them. Use the Python interface ({imports}): {calls}. Or run sed-tools with no command, which "
            f"opens the interactive menu, and choose {entry}\n")
        # what the message names exists: the menu's entry, and each call of the Python interface
        assert any(key == command and label.startswith(entry)
                   for _, entries in cli._MENU for key, label in entries)
        made = getattr(api.SED, command)(models_dir=str(t.tmp / "models"))
        names = re.findall(r"\.(\w+)\(\.\.\.\)", calls)
        assert names[:2] == ["train", "load"] and all(callable(getattr(made, name)) for name in names), names
    assert callable(api.MLGenerator.list_models)
    # ml_generator --auto asks nothing, so it is not stopped
    t.mp.setattr(cli, "refused_without", lambda *names: True)
    assert run_cli(t.mp, "ml_generator", "--auto", "--library", "lib", "--output", "out") == 1


@row
def grids_without_its_grids_and_without_a_terminal_exits_2_at_once_naming_the_option(t):
    # It asked every source for its grids and printed the whole list before stopping at the picker's question with
    # the general message; 0.6.0 stopped at once and named --grids (stratus run 3, 8 Dec 2026, D4).
    flows = []
    t.mp.setattr(cli, "run_spectra_flow", lambda **given: flows.append(given["models"]))
    t.mp.setattr("sys.stdin", Stdin(False))
    assert run_cli(t.mp, "grids") == 2
    captured = t.capsys.readouterr()
    assert captured.out == "" and flows == [] and captured.err == (
        "sed-tools grids: error: it asked a question with no terminal attached to answer it: which spectral grids to "
        "download. Name them with --grids NAME ... (or --grids all), or run it in a terminal\n")
    assert run_cli(t.mp, "grids", "--grids", "all") == 0 and flows == [["all"]]  # named: no question
    t.mp.setattr("sys.stdin", Stdin(True))
    assert run_cli(t.mp, "grids") == 0 and flows == [["all"], None]  # in a terminal the picker is opened


@row
def run_filter_combine_flow_wizard(t):
    for folder, band, wl in (("GAIA/GAIA", "G", 1), ("2MASS/2MASS", "J", 2)):
        (t.tmp / folder).mkdir(parents=True)
        (t.tmp / folder / f"{band}.dat").write_text(f"Wavelength,Transmission\n{wl},1\n")
    answer(t.mp, "", "q")  # quit at the picker
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    assert t.capsys.readouterr().out.endswith("No filter sets selected.\n")
    answer(t.mp, "", "1", "", "", "", "", "n")  # the defaults, then not confirmed
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    assert t.capsys.readouterr().out.endswith("Cancelled.\n") and not (t.tmp / "Combined").exists()
    # the base dir given, both local sets, a name, then the defaults: facility, output name, conflicts, proceed
    answer(t.mp, "", "1,2", "Gaia2MASS", "", "", "", "")
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    out = t.tmp / "Combined" / "Gaia2MASS"
    assert sorted(p.name for p in out.glob("*.dat")) == ["G.dat", "J.dat"]
    assert (out / "Gaia2MASS").read_text().splitlines() == ["G.dat", "J.dat"]
    assert "Combined 2 filters" in t.capsys.readouterr().out


@row
def filter_combine_wizard_names_the_folder_and_index_it_writes(t):
    (t.tmp / "GAIA" / "GAIA").mkdir(parents=True)
    (t.tmp / "GAIA" / "GAIA" / "G.dat").write_text("Wavelength,Transmission\n1,1\n")
    out = t.tmp / "elsewhere" / "Mine"
    # the base dir given, the set, an absolute output, the default facility, an instrument name, conflicts, proceed
    answer(t.mp, "", "1", str(out), "", "MyIndex", "", "")
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    printed = t.capsys.readouterr().out
    assert f"Folder    : {out}\n" in printed and (out / "Mine").is_file()  # an absolute output keeps its name
    assert f"Wrote MESA index file: {out / 'Mine'}\n" in printed


# ----------------------------------------------------------------------
# Failures exit non-zero or say so: filters-info, coverage, the spectra and filter flows, rebuild, densify
# ----------------------------------------------------------------------
#: name: (source errors, NJM catalogue errors, --offline, exit status). NJM's catalogue is an extra: without
#: it the availability report still stands.
FILTERS_INFO = {
    "filters_info_exit_status_0_when_the_sources_answer": ([], [], False, 0),
    "filters_info_exit_status_1_when_a_source_failed": (["SVO: no metadata for Fac/Cam.g"], [], False, 1),
    "filters_info_exit_status_0_when_njm_is_unreachable": ([], ["NJM unreachable"], False, 0),
    "filters_info_exit_status_0_offline_without_the_cached_catalogue": (
        [], ["info.json is not cached and working offline"], True, 0),
}


def _filters_info(t, source_errors, catalogue_errors, offline, expected):
    info = {"facility": "Fac", "instrument": "Cam", "bands": [], "published_source": "", "published": "",
            "published_bands": {}, "components": [], "partial_components": {}, "buildable": [],
            "component_status": "", "component_availability": {"status": "unreviewed", "builder": None},
            "missing_files": [], "errors": source_errors, "atmosphere": False, "platform": "ground",
            "detector_type": "", "detector_type_sources": {}, "availability_source": "svo",
            "sources_failed": {"svo": [e.split(": ", 1)[1] for e in source_errors]} if source_errors else {},
            "fallback_from": []}
    t.mp.setattr(filters_api(t), "available", classmethod(lambda cls, *args, **kwargs: info))
    t.mp.setattr(cli, "_catalogue_entry", lambda *args, **kwargs:
                 {"info": None, "properties": None, "errors": catalogue_errors})
    argv = ["filters-info", "Fac/Cam"] + (["--offline"] if offline else [])
    assert run_cli(t.mp, *argv) == expected


@row
def filters_inventory_exits_1_only_when_the_listing_is_incomplete(t):
    # NJM down left its "NJM unavailable" in errors, so a complete listing from SVO exited 1.
    listing = {"instruments": [{"facility": "Fac", "instrument": "Cam", "sources": ["svo"],
                                "component_availability": {"status": "unreviewed"}}]}
    for errors, status in ((["NJM unavailable"], 0), (["NJM unavailable", "SVO: timed out"], 1)):
        t.mp.setattr(filters_api(t), "inventory", classmethod(lambda cls, **kw: dict(listing, errors=errors)))
        assert run_cli(t.mp, "filters-inventory") == status
        out = t.capsys.readouterr().out
        assert "Fac/Cam: unreviewed [svo]" in out and "NJM unavailable" not in out
        assert ("[filters] SVO: timed out" in out) == bool(status)


@row
def coverage_exits_1_when_there_are_no_local_grids(t):
    assert run_cli(t.mp, "coverage", "--base", str(t.tmp)) == 1
    assert "No local grids found" in t.capsys.readouterr().out


def _python_m_cli(*argv, **kwargs):
    """``python -m sed_tools.cli *argv`` in a fresh interpreter."""
    return subprocess.run([sys.executable, "-m", "sed_tools.cli", *argv], cwd=ROOT, capture_output=True, text=True,
                          **kwargs)


@row
def running_the_cli_module_passes_on_the_exit_status(t):
    done = _python_m_cli("coverage", "--base", str(t.tmp))
    assert done.returncode == 1, done.stderr
    import runpy  # python -m sed_tools, in this process

    t.mp.setattr(sys, "argv", ["sed_tools", "coverage", "--base", str(t.tmp)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("sed_tools", run_name="__main__", alter_sys=True)
    assert stop.value.code == 1 and "No local grids found" in t.capsys.readouterr().out


def _spectra_flow(t, **grabbers):
    """run_spectra_flow with these grabbers (the others list nothing), and cleaning and product builds faked;
    returns the grids built."""
    built = []
    for name, target in GRABBERS.items():
        t.mp.setattr(target, grabbers.get(name, fake_grabber()))
    t.mp.setattr(cli.grids, "clean_model_dir", lambda *a, **k: CLEAN)
    t.mp.setattr(cli.grids, "undeclared_flux_unit", lambda *a, **k: None)  # cleaning is faked too
    t.mp.setattr(cli.grids, "_build_data_products", lambda name, *a: built.append(name) or [])
    return built


@row
def spectra_flow_builds_what_it_can_then_lists_every_grid_not_completed(t):
    built = _spectra_flow(t, svo=fake_grabber(["Good", "NoMeta", "Empty"]),
                          msg=fake_grabber(["Good"], metadata={"m": 1}, downloaded=1),
                          mast=fake_grabber(["Empty"], metadata={"m": 1}, downloaded=0))
    with pytest.raises(RuntimeError) as excinfo:
        cli.run_spectra_flow("all", base_dir=str(t.tmp), models=["Good", "NoMeta", "Empty", "Missing"])
    message = str(excinfo.value)
    assert built == ["Good"]
    assert "NoMeta: RuntimeError: no source could supply it. Tried: svo: no metadata" in message
    assert ("Empty: RuntimeError: no source could supply it. Tried: svo: no metadata for Empty; "
            "mast: no spectra downloaded") in message
    assert "Missing: not listed by any source" in message
    assert "Good" not in message
    assert "Done." not in t.capsys.readouterr().out


@row
def spectra_flow_takes_all_a_source_and_name_or_a_pick(t):
    built = _spectra_flow(t, msg=fake_grabber(["Good", "Other"], metadata={"m": 1}, downloaded=1))
    cli.run_spectra_flow("msg", base_dir=str(t.tmp), models=["all"])
    cli.run_spectra_flow("all", base_dir=str(t.tmp), models=["MSG: Good"])
    assert built == ["Good", "Other", "Good"]
    answer(t.mp, "q")
    assert cli.run_spectra_flow("msg", base_dir=str(t.tmp)) is None
    answer(t.mp, "2")
    cli.run_spectra_flow("msg", base_dir=str(t.tmp))
    assert built == ["Good", "Other", "Good", "Other"]
    t.mp.setattr(cli.grids, "clean_model_dir", lambda model_dir, **kwargs: [
        path.unlink() for path in Path(model_dir).glob("*.txt")] and dict(CLEAN))
    with pytest.raises(RuntimeError, match="Good: no spectra remaining after cleaning"):
        cli.run_spectra_flow("msg", base_dir=str(t.tmp), models=["Good"])
    assert "\n  No spectra remaining after cleaning\n" in t.capsys.readouterr().out
    assert built == ["Good", "Other", "Good", "Other"]


@row
def spectra_flow_raises_when_no_grid_is_discovered(t):
    _spectra_flow(t, svo=fake_grabber([]))  # as a grabber that could not read its index, after its warning
    with pytest.raises(RuntimeError, match="No spectral grids discovered"):
        cli.run_spectra_flow("svo", base_dir=str(t.tmp), models=["Grid"])


@row
def axis_cut_prompt_takes_ranges_and_never_reads_a_typo_as_no_cut(t):
    grabber = SimpleNamespace(get_grid_info=lambda name, model_url=None: None)
    answer(t.mp, "3500,8000", "", "", "")
    cuts = cli.grids.prompt_njm_axis_cuts("Grid", grabber)
    assert cuts == {"teff_range": (3500.0, 8000.0), "logg_range": None, "meta_range": None, "wl_range": None}
    t.capsys.readouterr()
    # a typo and a reversed range are not None, which would download the whole grid: the question is asked again
    prompts = answer(t.mp, "3500 to 8000", "8000,3500", "3500,8000", "", "", "")
    assert cli.grids.prompt_njm_axis_cuts("Grid", grabber)["teff_range"] == (3500.0, 8000.0)
    assert prompts[:3] == ["  Teff range (e.g. '3500,8000') or blank for all: "] * 3
    assert t.capsys.readouterr().out.count(
        "  Enter two numbers, the lower first, like 3500,8000, or leave it blank for no cut.\n") == 2
    info = {"n_spectra": 12, "teff_min": 5750.0, "teff_max": 6250.0, "teff_unique": 3, "logg_min": 4.0,
            "logg_max": 4.5, "logg_unique": 2, "meta_min": -0.5, "meta_max": 0.0, "meta_unique": 2}
    answer(t.mp, "", "", "", "")
    cuts = cli.grids.prompt_njm_axis_cuts("Grid", SimpleNamespace(get_grid_info=lambda name, model_url=None: info))
    assert cuts == dict.fromkeys(("teff_range", "logg_range", "meta_range", "wl_range"))
    out = t.capsys.readouterr().out
    assert ("  Available grid (12 spectra):\n    Teff:  5750 – 6250 K  (3 values)\n"
            "    logg:  4.00 – 4.50    (2 values)\n    [M/H]: -0.50 – +0.00    (2 values)\n") in out
    assert out.endswith("\n  No cuts — downloading full grid.\n\n")


def _rebuild(t):
    """Local grids A, B and C with rebuild's cleaning and builds faked; cleaning B fails. Returns the grids
    rebuilt."""
    for name in "ABC":
        (t.tmp / name).mkdir()
        (t.tmp / name / "s.txt").write_text("1000 1\n")
    rebuilt = []

    def clean(model_dir, **kwargs):
        if model_dir.endswith("B"):
            raise ValueError("corrupt header in s.txt")
        rebuilt.append(Path(model_dir).name)
        return dict(CLEAN)

    t.mp.setattr(cli.grids, "clean_model_dir", clean)
    t.mp.setattr(cli.grids, "regenerate_lookup_table", lambda model_dir: None)
    t.mp.setattr(cli.grids, "build_h5_bundle_from_txt", lambda model_dir, out: None)
    t.mp.setattr("sed_tools.cli.grids._build_flux_cube", lambda model_dir: Path(model_dir) / "flux_cube.bin")
    return rebuilt


@row
def rebuild_rebuilds_every_grid_it_can_then_lists_the_rest(t):
    rebuilt = _rebuild(t)
    with pytest.raises(RuntimeError) as excinfo:
        cli.run_rebuild_flow(base_dir=str(t.tmp), models=["A", "B", "C"])
    assert rebuilt == ["A", "C"]
    assert "B: ValueError: corrupt header in s.txt" in str(excinfo.value)


@row
def rebuild_asks_which_grids(t):
    rebuilt = _rebuild(t)
    answer(t.mp, "1,3")
    cli.run_rebuild_flow(base_dir=str(t.tmp))
    assert rebuilt == ["A", "C"]
    cli.run_rebuild_flow(base_dir=str(t.tmp), models=[])
    assert t.capsys.readouterr().out.endswith("Nothing selected.\n") and rebuilt == ["A", "C"]

    def clean_away(model_dir, **kwargs):  # cleaning that leaves no spectrum
        for path in Path(model_dir).glob("*.txt"):
            path.unlink()
        return dict(CLEAN)

    t.mp.setattr(cli.grids, "clean_model_dir", clean_away)
    with pytest.raises(RuntimeError, match=r"^Spectral grids not rebuilt \(1\): A: no spectra \(.txt\) present "
                                           r"after cleaning$"):
        cli.run_rebuild_flow(base_dir=str(t.tmp), models=["A"])
    assert "[rebuild] no spectra (.txt) present after cleaning; skipping A." in t.capsys.readouterr().out


@row
def rebuild_never_writes_its_bundle_over_a_downloaded_grid_file(t):
    from sed_tools.grids.pipeline import build_h5_bundle_from_txt

    _rebuild(t)
    t.mp.setattr(cli.grids, "build_h5_bundle_from_txt", build_h5_bundle_from_txt)  # the real bundle
    msg = t.tmp / "sg-Test"
    msg.mkdir()
    (msg / "s.txt").write_text("1000 1\n")
    with h5py.File(msg / "sg-Test.h5", "w") as fh:  # the grid file as MSG serves it: no 'spectra' group
        fh.create_group("specsource")
    downloaded = (msg / "sg-Test.h5").read_bytes()
    cli.run_rebuild_flow(base_dir=str(t.tmp), models=["sg-Test", "A", "A"])
    assert (msg / "sg-Test.h5").read_bytes() == downloaded
    with h5py.File(msg / "sg-Test_bundle.h5", "r") as fh:
        assert list(fh["spectra"]) == ["s.txt"]
    assert sorted(p.name for p in (t.tmp / "A").glob("*.h5")) == ["A.h5"]  # a bundle is rebuilt in place


@row
def rebuild_and_combine_raise_when_there_are_no_local_grids(t):
    with pytest.raises(FileNotFoundError, match="No local spectral grids found"):
        cli.run_rebuild_flow(base_dir=str(t.tmp), models=["A"])
    with pytest.raises(FileNotFoundError, match="No spectral grids found"):
        cli.run_combine_flow(base_dir=str(t.tmp), interactive=False)


def _filter_browser(t, listing_errors=None):
    """Facilities A and B with instruments Cam1 and Cam2; fetching B/Cam2 fails. Returns the sets fetched."""
    from sed_tools.filters.library import FilterLibrary

    filters_api(t)
    t.mp.setattr(FilterLibrary, "facilities", lambda self: {
        "entries": [{"key": "A", "label": "A"}, {"key": "B", "label": "B"}], "errors": []})
    t.mp.setattr(FilterLibrary, "instruments", lambda self, facility: {
        "entries": [{"key": "Cam1", "label": "Cam1"}, {"key": "Cam2", "label": "Cam2"}],
        "errors": (listing_errors or {}).get(facility, [])})
    fetched = []

    def fetch(self, facility, instrument):
        if (facility, instrument) == ("B", "Cam2"):
            raise requests.ConnectionError("SVO down")
        fetched.append(f"{facility}/{instrument}")
        directory = t.tmp / facility / instrument
        directory.mkdir(parents=True, exist_ok=True)
        (directory / instrument).touch()  # its MESA index, listing no curve
        return directory

    t.mp.setattr(FilterLibrary, "published", fetch)  # the browser downloads with its own library
    t.mp.setattr(cli.filters, "_offer_composition", lambda directory: None)
    # What the browser describes before asking to download (Filters.available, NJM's catalogue entry).
    t.mp.setattr(FilterLibrary, "available", lambda self, facility, instrument, remote=True: {
        "facility": facility, "instrument": instrument, "bands": ["g"], "published": "filter",
        "published_bands": {}, "components": [], "partial_components": {}, "component_status": None,
        "errors": [], "atmosphere": False, "platform": "ground", "variants": {}})
    t.mp.setattr(cli.filters, "_catalogue_entry", lambda *a, **k: {"info": None, "properties": None, "errors": []})
    return fetched


@row
def filter_batch_downloads_the_rest_then_lists_failures(t):
    fetched = _filter_browser(t, {"A": ["SVO A: timed out"]})
    t.mp.setattr("sys.stdin", Stdin(True))  # a terminal: the count is confirmed
    answer(t.mp, "1,2,", "y")  # an empty item (the trailing comma) is skipped
    assert cli.run_filters_flow() == 1
    out = t.capsys.readouterr().out
    assert fetched == ["A/Cam1", "A/Cam2", "B/Cam1"]
    assert f"The MESA colors inlist path for this is:\n    instrument = '{t.tmp / 'B' / 'Cam1'}'\n" in out
    assert "B/Cam2: SVO down" in out
    assert "A: instrument list incomplete: SVO A: timed out" in out
    assert "Cannot fetch: SVO down" in out


@row
def filter_browser_reports_a_failed_build_when_browsing_ends(t):
    _filter_browser(t)
    t.mp.setattr(cli.filters, "_offer_composition", lambda directory: _raise(
        ValueError("Airmass and PWV must be numbers (could not convert string to float: 'x')")))
    # facility A, instrument 1, download, another; then q goes back from the instrument list, and from the facilities
    answer(t.mp, "1", "1", "y", "y", "q", "q")
    assert cli.run_filters_flow() == 1
    out = t.capsys.readouterr().out
    assert "Composed product of A/Cam1 not built: Airmass and PWV must be numbers" in out
    assert "A/Cam1 composed product: Airmass and PWV must be numbers" in out.split("Failed (1):")[1]


@row
def filters_command_without_a_target_fails_when_a_download_failed(t):
    _filter_browser(t)
    answer(t.mp, "2", "2", "y", "n", "q")
    assert run_cli(t.mp, "filters") == 1
    assert "B/Cam2: SVO down" in t.capsys.readouterr().out.split("Failed (1):")[1]
    t.mp.setattr(Filters, "fetch", classmethod(lambda cls, *a, **k: _raise(RuntimeError("SVO down"))))
    assert run_cli(t.mp, "filters", "B/Cam2", "--base", str(t.tmp)) == 1  # with a target: the same failure
    assert t.capsys.readouterr().out == "[filters] SVO down\n"


def _paranal(t, atmospheres):
    """An instrument whose curve can be composed with Paranal's atmosphere, listed by ``atmospheres``."""
    filters = filters_api(t)
    info = {"buildable": ["filter"], "recipes_by_band": {"filter": ["g"]}, "atmosphere": True,
            "atmosphere_site": "paranal", "atmosphere_sites": None,
            "component_availability": {"status": "supported", "large_download": False}}
    t.mp.setattr(filters, "available", classmethod(lambda cls, *a, **k: info))
    t.mp.setattr(filters, "atmospheres", classmethod(atmospheres))
    t.mp.setattr(cli.filters, "print_filter_availability", lambda info: None)
    return filters


@row
def offer_composition_folds_in_the_site_and_airmass_typed(t):
    built = []
    filters = _paranal(t, lambda cls, *a, **k: {})
    t.mp.setattr(filters, "compose",
                 classmethod(lambda cls, *a, **k: built.append(k["atmosphere"]) or t.tmp / "product"))
    answer(t.mp, "y", "1", "2", "1.2", "")  # the site, item 2 of the numbered atmosphere choice (1 is none)
    cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert built == [{"site": "paranal", "airmass": 1.2, "pwv": None}]


def _densify_calls(t):
    """densify_grid's calls, each checked to bind to its real signature; nothing is densified."""
    import inspect

    module = importlib.import_module("sed_tools.cube.densify")
    signature = inspect.signature(module.densify_grid)
    calls = []

    def record(*args, **kwargs):
        signature.bind(*args, **kwargs)
        calls.append(kwargs)

    t.mp.setattr(module, "densify_grid", record)
    return calls


@row
def densify_passes_only_what_densify_grid_accepts(t):
    calls = _densify_calls(t)
    base = ["densify", "--flux-cube", "in.bin", "--output", "out.bin", "--teff-spacing", "250"]
    assert run_cli(t.mp, *base) == 0
    assert run_cli(t.mp, *base, "--ml-model", "gen") == 0
    assert calls == [
        {"src": "in.bin", "dst": "out.bin", "teff_spacing": 250.0, "ml_model": None},
        {"src": "in.bin", "dst": "out.bin", "teff_spacing": 250.0, "ml_model": "gen"},
    ]


@row
def cleaning_report_reads_the_summary_clean_model_dir_returns(t):
    cli.grids._print_cleaning_report(dict(CLEAN, total=4, converted=["a", "b"], recovered=["c"], skipped_already=["d"],
                                    catalog_units={"wavelength": "angstrom", "flux": "flam"},
                                    detection_stats={"status": "consensus"}))
    out = t.capsys.readouterr().out
    assert "Cleaned       : 2 files" in out and "Recovered     : 1 files" in out
    assert "Already done  : 1 files" in out
    assert "All 4 files ready for use" in out
    cli.grids._print_cleaning_report(dict(CLEAN, total=2, converted=["a", "b"],
                                    catalog_units={"wavelength": "nm", "flux": "fnu"}))
    assert "Converted     : 2 files\n   λ: nm → angstrom\n   F: fnu → F_lambda\n" in t.capsys.readouterr().out


@row
def import_dry_run_says_whether_the_spectra_declare_their_flux_unit(t):
    (t.tmp / "Mine").mkdir()
    (t.tmp / "Mine" / "s.txt").write_text("1000 1\n")
    guesses = iter([None, None, "fnu_jy", "fnu_jy"])
    t.mp.setattr(cli.grids, "undeclared_flux_unit", lambda files: next(guesses))
    for flux_unit in (None, "flam", "flam", None):
        cli.grids._report_import_flux_unit(str(t.tmp / "Mine"), None, flux_unit)
    lines = t.capsys.readouterr().out.splitlines()
    assert lines[:3] == ["[import] Mine: the spectra declare their flux unit",
                         "[import] Mine: the spectra declare their flux unit; --flux-unit flam would not be used",
                         "[import] Mine: flux unit not declared; --flux-unit flam would be used (best guess: fnu_jy)"]
    assert lines[3].startswith("[import] Mine: flux unit not declared; best guess: fnu_jy, ")
    answer(t.mp, "")
    cli.run_import_flow(base_dir=str(t.tmp / "models"))
    assert t.capsys.readouterr().out == "No path given.\n" and not (t.tmp / "models").exists()


@row
def filters_detector_refuses_dry_run_with_an_edit_in_place(t):
    edited = []
    t.mp.setattr(Filters, "correct_detector_type", classmethod(lambda cls, *a, **k: edited.append(a) or []))
    with pytest.raises(SystemExit) as stop:
        run_cli(t.mp, "filters-detector", str(t.tmp), "--correct", "photon", "--dry-run")
    assert stop.value.code == 2 and edited == []
    assert "--correct and --convert edit the files in place; they take no --dry-run" in t.capsys.readouterr().err


@row
def picker_rejects_an_invalid_regex_instead_of_showing_everything(t):
    from sed_tools.ui_utils import prompt_choice

    answer(t.mp, "/beta", "//[unclosed", "1")
    assert prompt_choice(["alpha", "beta", "gamma"], "Things", max_label=20) == 0
    out = t.capsys.readouterr().out
    assert "Invalid regular expression '[unclosed'" in out
    # The substring filter stays in force: the last listing shows beta only.
    last_listing = out.rsplit("Things", 1)[1]
    assert "beta" in last_listing and "alpha" not in last_listing


@row
def picker_pages_filters_and_ignores_numbers_it_does_not_list(t):
    from sed_tools.ui_utils import prompt_choice

    t.mp.setenv("COLUMNS", "80")
    t.mp.setenv("LINES", "40")
    labels = [f"item{i:02d}" for i in range(12)] + ["other"]
    prompts = answer(t.mp, "!other", "g 3", "//item0[0-6]", "//", "id 99", "99", "zzz", "", "zzz", "q")
    assert prompt_choice(labels, "Things", page_size=5, max_cols=1, use_color=False) is None
    out = t.capsys.readouterr().out
    assert 'Page 1/3 filter="!other"\n' in out and 'Page 3/3 filter="!other"\n' in out
    assert 'Page 1/2 filter="//item0[0-6]"\n' in out  # 7 of the 13 match
    # First, then after '//' (which clears the regex), 'id 99', '99' and the Enter that clears 'zzz'
    assert out.count("Page 1/3\n") == 5
    assert out.count("No matches for filter.") == 2
    assert prompts.count("Press Enter to clear the filter [0/q/b = back]: ") == 2
    assert "\nn, p, g <page>, /text, !text, //regex, id <N> (or just N), clear, 0/q/b = back\n" in out
    for back in ("0", "q", "b", "B", "zzz\nb"):  # every numbered list is left the same way; b is no search for "b"
        answer(t.mp, *back.split("\n"))
        assert prompt_choice(["able", "baker"], "Things", multi=back == "0", use_color=False) is None, back
    assert "No matches for filter." in t.capsys.readouterr().out, "b also leaves the line that clears a filter"
    answer(t.mp, ",", "2")  # an empty list picks nothing
    assert prompt_choice(["a", "b"], "Things", multi=True, use_color=False) == [1]
    assert prompt_choice([], "Things") is None
    assert t.capsys.readouterr().out.endswith("No Things options available.\n")


#: A value an option cannot read: the usage error says so in plain words. It named the function that reads the
#: value ("invalid _airmass_arg value: 'high'", "invalid photometric_system value: 'Johnson'").
BAD_VALUES = (
    (("filters", "2MASS/2MASS", "--airmass", "high"), "argument --airmass: 'high' is not a number or 'unstated'"),
    (("filters-compose", "2MASS/2MASS", "--airmass", ""), "argument --airmass: '' is not a number or 'unstated'"),
    (("photometry", "stars.csv", "--grid", "G", "--filters", "V", "--system", "Johnson"),
     "argument --system: 'Johnson' is not a photometric system: choose from AB, ST, Vega"),
)


@row
def a_value_an_option_cannot_read_is_named_in_plain_words(t):
    for argv, said in BAD_VALUES:
        with pytest.raises(SystemExit) as stop:
            run_cli(t.mp, *argv)
        err = t.capsys.readouterr().err
        assert stop.value.code == 2 and err.endswith(f"sed-tools {argv[0]}: error: {said}\n"), err
        assert "_arg" not in err and "photometric_system" not in err
    parsed = cli._build_parser().parse_args(["filters", "A/B", "--airmass", "Unstated"])  # read as before
    assert parsed.airmass == "unstated"
    parsed = cli._build_parser().parse_args(["photometry", "s.csv", "--grid", "G", "--filters", "V", "--system",
                                             "vega", "ab", "--no-fill-gaps"])
    assert parsed.system == ["Vega", "AB"] and cli._build_parser().parse_args(
        ["filters", "A/B", "--airmass", "1.5"]).airmass == 1.5


@row
def composing_a_set_named_by_one_word_says_what_a_set_is_named_by(t):
    # filters-compose 2MASS answered "No source can provide filters/2MASS: ... SVO facility not found: filters":
    # the filter folder's own name was read as the facility.
    root = t.tmp / "filters"
    (root / "2MASS").mkdir(parents=True)
    assert run_cli(t.mp, "filters-compose", "2MASS", "--base", str(root)) == 1
    captured = t.capsys.readouterr()
    assert captured.out == ("[filters] 2MASS is not a filter set: give its facility and instrument, as "
                            "Facility/Instrument, or the folder of an installed set\n")
    assert "not found: filters" not in captured.out + captured.err


@row
def ml_generator_auto_fails_at_once_without_optuna(t):
    find_spec = importlib.util.find_spec
    t.mp.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "optuna" else find_spec(name, *args))
    assert run_cli(t.mp, "ml_generator", "--auto", "--library", "lib", "--output", "out") == 1
    out, err = t.capsys.readouterr()
    assert not out and len(err.splitlines()) == 1  # the one-line refusal of the other ML actions
    assert err.startswith("Error: missing ") and "optuna" in err and "ml-tune" in err
    assert "ml-tune" in err.split("pip install ")[1]


@row
def composition_says_when_the_atmosphere_list_failed(t):
    _paranal(t, lambda cls, *a, **k: _raise(RuntimeError("NJM mirror unreachable")))
    answer(t.mp, "y", "1", "", "y")
    with pytest.raises(RuntimeError, match="could not list the atmosphere grids for paranal: NJM mirror unreachable"):
        cli.filters._offer_composition(t.tmp / "Fac" / "Cam")


@row
def sed_tools_mesa_prepare_exit_status_is_1_on_failure(t):
    write_lookup(t.tmp / "Plain", ["file_name", "teff", "logg", "metallicity"], [("a.txt", 5000, 4.0, 0.0)])
    done = _python_m_cli("mesa_prepare", "--base", str(t.tmp), "--grid", "Plain", "--output", str(t.tmp / "out"),
                         stdin=subprocess.DEVNULL)
    assert done.returncode == 1 and "has no flux_cube.bin" in done.stderr


# ----------------------------------------------------------------------
# python -m <module>: --help, a bad argument and a short run of every module with a main()
# ----------------------------------------------------------------------
def _in_its_folder(t):
    """As ``python -m`` from a shell in the row's folder."""
    t.mp.chdir(t.tmp)


#: Each module with a main(), and its help's description.
HELP = {
    "cube.tool": "Inspect and interpolate a flux cube",
    "filters.label_check": "The rules a served filter tree's labels must keep; NJM checks them on every refresh, "
                           "a MESA build against its last tree.",
}


def _help(t, module):
    _in_its_folder(t)
    assert run_module(t.mp, module, "--help") == 0
    out = " ".join(t.capsys.readouterr().out.split())
    assert out.lower().startswith("usage:") and HELP[module] in out


def _bad_argument(t, module):
    _in_its_folder(t)
    assert run_module(t.mp, module, "--no-such-option") == 2
    captured = t.capsys.readouterr()
    assert captured.out == "" and "usage:" in captured.err and "error:" in captured.err


def _in_its_folder_run(t, scenario):
    _in_its_folder(t)
    scenario(t)


def _johnson(t, band, curve):
    (t.tmp / "Generic" / "Johnson").mkdir(parents=True)
    (t.tmp / "Generic" / "Johnson" / f"{band}.dat").write_text("Wavelength,Transmission\n" + curve)


@main_row
def filters_combine_command_writes_the_combined_set(t):
    _johnson(t, "V", "5000,0\n5500,1\n6000,0\n")
    assert run_cli(t.mp, "filters-combine", "Mine/Set", "Generic/Johnson", "--base", str(t.tmp)) == 0
    assert (t.tmp / "Mine" / "Set" / "Set").read_text().split() == ["V.dat"]
    assert t.capsys.readouterr().out == (f"[filters] Combined filter set written to {t.tmp / 'Mine' / 'Set'}\n\n"
                                         f"The MESA colors inlist path for this is:\n"
                                         f"    instrument = '{t.tmp / 'Mine' / 'Set'}'\n")
    assert run_cli(t.mp, "filters-combine", "Mine/Set", "Generic/Johnson", "--base", str(t.tmp), "--json") == 0
    captured = t.capsys.readouterr()  # --json: the set's folder alone on stdout, the rest on stderr
    assert json.loads(captured.out) == {"path": str(t.tmp / "Mine" / "Set")}
    assert "[filters] Combined filter set written to" in captured.err


@main_row
def mesa_path_prints_the_inlist_lines_of_a_grid_or_a_filter_set(t):
    # Nill, 14 Nov 2026: a download says its MESA colors inlist path; of many variants, the first two, "…" and the
    # last. MESA reads a relative path from MESA_DIR and opens <instrument>/<its last name>: absolute, no slash.
    # mesa-path is asked for the lines, so it prints every one: of 5 variants it printed 3, and the other 2 could
    # not be copied (review 8 Dec 2026, R3 C3).
    from sed_tools import mesa_inlist_lines
    from sed_tools.mesa_inlist import _print_mesa_inlist

    split = t.tmp / "models" / "G"
    split.mkdir(parents=True)
    variants = [f"G_alpha_{alpha}" for alpha in ("0p00", "0p10", "0p20", "0p30", "0p40")]
    (split / "variants_index.csv").write_text("variant_name,alpha,n_spectra,path\n"
                                              + "".join(f"{v},0.{i},1,{v}\n" for i, v in enumerate(variants)))
    (t.tmp / "models" / "U").mkdir()
    (t.tmp / "models" / "U" / "lookup_table.csv").write_text("#file_name,teff\na.txt,5000\n")
    _johnson(t, "V", "5000,0\n5500,1\n6000,0\n")
    (t.tmp / "Generic" / "Johnson" / "Johnson").write_text("V.dat\n")
    assert mesa_inlist_lines("models/G") == [f"stellar_atm = '{split / v}'" for v in variants]
    note = "  (one line per variant: MESA reads one, so use one of these 5; variants_index.csv lists them)"
    printed = {"models/G": [*(f"stellar_atm = '{split / v}'" for v in variants)],
               "models/U/": [f"stellar_atm = '{t.tmp / 'models' / 'U'}'"],
               "Generic/Johnson/": [f"instrument = '{t.tmp / 'Generic' / 'Johnson'}'"]}
    for path, lines in printed.items():
        assert run_cli(t.mp, "mesa-path", path) == 0
        out = t.capsys.readouterr().out.splitlines()
        assert out[1:] == ["The MESA colors inlist path for this is:", *(f"    {line}" for line in lines),
                           *([note] if path == "models/G" else [])]
    _print_mesa_inlist("models/G")  # as a download prints them
    assert t.capsys.readouterr().out.splitlines()[1:] == [
        "The MESA colors inlist path for this is:", *(f"    stellar_atm = '{split / v}'" for v in variants[:2]),
        "    …", f"    stellar_atm = '{split / variants[-1]}'", note]
    assert run_cli(t.mp, "mesa-path", "Generic") == 1
    assert f"{t.tmp / 'Generic'} is neither a spectral grid" in t.capsys.readouterr().err


@row
def mesa_path_gives_the_vega_sed_line_for_a_vega_spectrum(t):
    # It exited 1 saying MESA cannot read the file, which MESA reads as vega_sed. The file is known by its columns.
    t.mp.chdir(t.tmp)
    (t.tmp / "vega").mkdir()
    for name in ("vega/vega_flam.csv", "my's.txt"):
        (t.tmp / name).write_text("WAVELENGTH,FLUX,CONTINUUM\n900.4,1.2E-17,1.7E-17\n901.3,1.7E-17,1.7E-17\n")
    line = f"vega_sed = '{t.tmp / 'vega' / 'vega_flam.csv'}'"
    assert run_cli(t.mp, "mesa-path", "vega/vega_flam.csv") == 0
    assert t.capsys.readouterr().out == f"\nThe MESA colors inlist path for this is:\n    {line}\n"
    assert run_cli(t.mp, "mesa-path", "my's.txt", "--json") == 0, "whatever the file is called"
    assert json.loads(t.capsys.readouterr().out)["inlist_lines"] == [f"vega_sed = '{t.tmp}/my''s.txt'"]
    (t.tmp / "vega" / "vega_flam.csv").write_text("# teff = 9600\n900.4 1.2E-17\n")  # the name alone is not enough
    assert run_cli(t.mp, "mesa-path", "vega/vega_flam.csv") == 1
    assert t.capsys.readouterr().err == (
        f"sed-tools: error: {t.tmp / 'vega' / 'vega_flam.csv'} is neither a spectral grid (it has no "
        "lookup_table.csv) nor a filter set (it has no index file vega_flam.csv) nor a Vega spectrum (a file whose "
        "first line is WAVELENGTH,FLUX), so MESA cannot read it\n")


@row
def mesa_path_says_that_a_folder_does_not_exist(t):
    # It said the folder was "neither a spectral grid ... nor a filter set", as for a folder that is there (stratus
    # run 3, 8 Dec 2026, D6).
    from sed_tools.mesa_inlist import _print_mesa_inlist

    t.mp.chdir(t.tmp)
    assert run_cli(t.mp, "mesa-path", "models/gone") == 1
    captured = t.capsys.readouterr()
    assert captured.err == f"sed-tools: error: {t.tmp / 'models' / 'gone'} does not exist, so MESA cannot read it\n"
    assert captured.out == ""
    _print_mesa_inlist("models/gone")  # after a download that left no folder: nothing, as before
    assert t.capsys.readouterr().out == ""


@main_row
def building_all_components_runs_every_builder_and_lists_the_failures(t):
    built = []

    def builder(name):
        def build(base, **kwargs):
            if name == "bad":
                raise RuntimeError("source did not answer")
            built.append((name, base, kwargs))
            return Path(base) / name  # what the builder wrote
        return build

    t.mp.setattr(cli, "AUTOMATIC_BUILDERS", ("first", "skycalc", "bad"))
    t.mp.setattr(cli, "get_builder", builder)
    assert run_cli(t.mp, "filters-build-components", "all", "--base", str(t.tmp)) == 1
    # Each with its own defaults: 'all' used to give skycalc the sites paranal and lasilla by name.
    assert built == [("first", str(t.tmp), {}), ("skycalc", str(t.tmp), {})]
    out = t.capsys.readouterr().out
    assert "[filters] === bad ===" in out and out.endswith("[filters] FAILED bad: source did not answer\n")
    built.clear()
    # An option is one source's input: 'all' refuses it, rather than give it to skycalc alone or ignore it.
    with pytest.raises(SystemExit) as stop:
        run_cli(t.mp, "filters-build-components", "all", "--base", str(t.tmp), "--sites", "lapalma")
    assert stop.value.code == 2 and built == []
    assert "'all' runs every builder with its own defaults" in t.capsys.readouterr().err
    # One named source takes the options given.
    assert run_cli(t.mp, "filters-build-components", "skycalc", "--base", str(t.tmp), "--sites", "lapalma") == 0
    assert built == [("skycalc", str(t.tmp), {"sites": ["lapalma"]})]
    assert t.capsys.readouterr().out == f"[filters] Built {t.tmp / 'skycalc'}\n"
    from sed_tools.component_sources import skycalc

    assert inspect.signature(skycalc.build).parameters["sites"].default == ("paranal", "lasilla")  # NJM's two
    # A source that needs an option says so (exit 2); without --instrument, tabular ended in a TypeError traceback.
    from sed_tools.component_sources import get_builder

    t.mp.setattr(cli, "get_builder", get_builder)
    with pytest.raises(SystemExit) as stop:
        run_cli(t.mp, "filters-build-components", "tabular", "--base", str(t.tmp))
    assert stop.value.code == 2 and "error: tabular needs --instrument" in t.capsys.readouterr().err


@main_row
def the_coverage_menu_reports_the_grid_chosen(t):
    from sed_tools.cli.grids import run_coverage_flow

    base = t.tmp / "stellar_models"
    base.mkdir()
    run_coverage_flow(str(base))
    assert t.capsys.readouterr().out == f"No local grids found under {base}\n"
    shutil.copytree(KURUCZ, base / KURUCZ.name)
    answer(t.mp, "b")
    run_coverage_flow(str(base))
    assert not (base / KURUCZ.name / "coverage.png").exists()
    answer(t.mp, "1")
    run_coverage_flow(str(base))
    assert (base / KURUCZ.name / "coverage.png").is_file()
    out = t.capsys.readouterr().out
    assert f"Coverage: {KURUCZ.name}" in out and "range   : 5750 -> 6250" in out


# ----------------------------------------------------------------------
# Menus: messages instead of tracebacks, and the menu survives a failed workflow
# ----------------------------------------------------------------------
def _no_banner(t):
    t.mp.setattr(cli, "_print_banner", lambda: None)


@row
def the_menu_banner_shows_the_version_beside_the_logo_with_and_without_colour(t):
    # Niall, 10 Dec 2026: the version stands on the logo's bottom line, two spaces after the art, bold without a
    # colour of its own, and as plain text when colour is off.
    import sed_tools
    version = f"v{sed_tools.__version__}"
    for colour in (False, True):
        t.mp.setattr(cli, "terminal_color_enabled", lambda mode: colour)
        cli._print_banner()
        lines = t.capsys.readouterr().out.splitlines()
        logo = lines[-3:]
        bold, reset, blue = ("\x1b[1m", "\x1b[0m", cli._ansi(True, "blue")[0]) if colour else ("", "", "")
        assert logo[2] == f"{bold}{blue}▄▌▙▖▙▘▄▖▐ ▙▌▙▌▐▖▄▌{reset}  {bold}{version}{reset}"
        assert logo[2].endswith(version + reset) and version not in logo[0] + logo[1]
        assert ("\x1b" in "".join(lines)) == colour
        assert [line.replace(bold, "").replace(reset, "") for line in lines[:3]] == ["", "", "=" * 50]
    assert lines[-3].endswith("▄▖▄▖▄   ▄▖    ▜   " + reset) and "▚ ▙▖▌▌  ▐ ▛▌▛▌▐ ▛▘" in lines[-2]


def _menu_choices(t, *choices):
    """The main menu, without its banner, chosen ``choices`` in turn."""
    _no_banner(t)
    t.mp.setattr(cli, "menu", iter(choices).__next__)


@menu_row
def debug_variable_shows_the_traceback(t):
    t.mp.setenv("SED_TOOLS_DEBUG", "1")
    assert run_cli(t.mp, "rebuild", "--base", str(t.tmp)) == 1
    err = t.capsys.readouterr().err
    assert "Traceback (most recent call last)" in err and err.endswith("No local spectral grids found under "
                                                                         f"{t.tmp}\n")


@menu_row
def menu_reports_a_failed_workflow_and_shows_the_menu_again(t):
    ran = []
    _menu_choices(t, "rebuild", "config", "quit")
    t.mp.setattr(cli, "run_rebuild_flow", lambda: _raise(FileNotFoundError("No local spectral grids found under /x")))
    t.mp.setattr(cli, "run_config_flow", lambda: ran.append("config"))
    assert cli._run_menu() == 1
    assert ran == ["config"]
    assert "sed-tools: error: No local spectral grids found under /x" in t.capsys.readouterr().err


#: name: (the exit code a workflow raises SystemExit with, what the menu prints to stderr, its exit status).
MENU_EXITS = {
    "menu_survives_a_workflow_that_exits_0": (None, "", 0),
    "menu_survives_a_workflow_that_exits_with_a_message": ("Not a variant grid", "Not a variant grid\n", 1),
}


def _menu_survives_a_workflow_that_exits(t, exit_code, printed, status):
    narrow_terminal(t)
    _menu_choices(t, "mesa_prepare", "quit")
    t.mp.setattr(cli, "run_mesa_prepare_flow", lambda: _raise(SystemExit(exit_code)))
    assert cli._run_menu() == status
    assert t.capsys.readouterr().err == printed


@menu_row
def menu_returns_after_ctrl_c_in_a_workflow(t):
    _menu_choices(t, "coverage", "quit")
    t.mp.setattr(cli, "run_coverage_flow", lambda: _raise(KeyboardInterrupt))
    assert cli._run_menu() == 0
    assert "Interrupted; back to the menu." in t.capsys.readouterr().out
    # A command run from the shell ends at once, with the shell's status for Ctrl-C.
    t.mp.setitem(cli._COMMANDS, "coverage", lambda args, parser: _raise(KeyboardInterrupt))
    assert run_cli(t.mp, "coverage") == 130
    assert t.capsys.readouterr().err == "\nsed-tools: interrupted\n"


@menu_row
def menu_says_unknown_option_and_asks_again(t):
    _no_banner(t)
    prompts = answer(t.mp, "x", "b", "", "q")  # the menu has nothing before it: b goes nowhere, and Enter marks nothing
    assert cli._run_menu() == 0
    assert t.capsys.readouterr().out.count("Unknown option: enter a number from the menu, or q to quit.") == 3
    assert prompts == ["[1-14, 0/q = quit] > "] * 4


@menu_row
def menu_quits_when_input_ends(t):
    _no_banner(t)
    t.mp.setattr("builtins.input", lambda prompt="": _raise(EOFError))
    assert cli._run_menu() == 0
    assert run_cli(t.mp) == 0  # sed-tools without a subcommand opens the menu


@menu_row
def rebuild_uses_the_flux_unit_option_without_asking(t):
    (t.tmp / "Cool").mkdir()
    for i, teff in enumerate((3500, 3600, 3700)):  # a grid that does not say its flux unit
        (t.tmp / "Cool" / f"s{i}.txt").write_text(f"# teff = {teff}\n# logg = 4.5\n# meta = 0.0\n"
                                                 "4000 1e-3\n5000 2e-3\n6000 3e-3\n")
    cleaned = []
    t.mp.setattr("sys.stdin", Stdin(False))
    t.mp.setattr(cli.grids, "clean_model_dir", lambda d, **k: cleaned.append(k["flux_unit"]) or
                 {"total": 3, "error": [], "skipped_invalid": [], "skipped_index": []})
    t.mp.setattr(cli.grids, "regenerate_lookup_table", lambda d: None)
    assert run_cli(t.mp, "rebuild", "--base", str(t.tmp), "--grids", "Cool", "--no-h5", "--no-cube",
                   "--flux-unit", "flam") == 0
    assert cleaned == ["flam"]


# ----------------------------------------------------------------------
# Variants, atmospheres and the composition prompt
# ----------------------------------------------------------------------
def _composed(t):
    """Filters.compose and Filters.fetch record their calls; returns them."""
    calls = []
    t.mp.setattr(Filters, "compose", classmethod(lambda cls, *a, **k: calls.append((a, k)) or t.tmp / "product"))
    t.mp.setattr(Filters, "fetch", classmethod(lambda cls, *a, **k: calls.append((a, k)) or "dir"))
    return calls


ARGUS_VARIANTS = {"filter": {"production": {"description": "Production filters", "default": True},
                             "addem": {"description": "ADDem filters"}}}

#: name: (availability fields, what the report says, what it must not say).
AVAILABILITY = {
    "availability_lists_variants_with_the_default_marked": (
        {"variants": ARGUS_VARIANTS}, "Variants (API only) : filter: production (default), addem", "--variant"),
    "availability_lists_every_atmosphere_site": (
        {"atmosphere": True, "atmosphere_sites": ["hopkins_2mass", "ctio_2mass"]},
        "Atmosphere : can be added at its own sites: hopkins_2mass, ctio_2mass; no default, "
        "so choose one with --atmosphere-site (in Python, Filters.atmospheres() lists the conditions)", "None"),
    "availability_lists_what_each_band_contains_when_the_curves_differ": (
        {"published": "mixed", "published_bands": {"J": "filter", "H": "filter+atmosphere"}},
        "Published curves contain : mixed J: filter H: filter+atmosphere", "unknown"),
    "availability_lists_the_bands_a_component_covers_when_it_covers_only_some": (
        {"partial_components": {"qe": ["J"]}}, "qe only for: J", "None"),
}


def _availability_lists(t, fields, says, unsaid):
    narrow_terminal(t)
    cli.filters.print_filter_availability(availability(**fields))
    out = " ".join(t.capsys.readouterr().out.split())
    assert says in out
    assert unsaid not in out


#: name: (the site's conditions, what is typed, the airmass and PWV chosen).
AIRMASS = {
    "airmass_defaults_to_the_first_condition_the_site_has_unstated": (
        {"airmass": [], "pwv": [], "unstated_airmass": True}, [""], None, None),
    "airmass_defaults_to_the_first_condition_the_site_has_listed": (
        {"airmass": [1.0, 1.5], "pwv": [2.5, 5.0], "unstated_airmass": False}, ["1.5", "5"], 1.5, 5.0),
}


def _airmass_defaults(t, grid, typed, airmass, pwv):
    narrow_terminal(t)
    prompts = answer(t.mp, *typed)
    assert cli.filters._ask_conditions("site", grid) == (airmass, pwv)
    shown = "unstated" if not grid["airmass"] else f"{grid['airmass'][0]:g}"
    assert prompts[0] == f"Airmass [{shown}]: "


@menu_row
def composition_takes_a_typed_recipe(t):
    composed = _composed(t)
    t.mp.setattr(Filters, "available", classmethod(lambda cls, *a, **k: availability()))
    answer(t.mp, "y", "published,optics")
    cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert composed[0][1]["components"] == ["published", "optics"] and "detector_type" not in composed[0][1]
    # An instrument without parts is described, and nothing is asked or built.
    t.mp.setattr(Filters, "available", classmethod(lambda cls, *a, **k: availability(
        buildable=[], components=[], component_availability={"status": "total-only", "builder": None})))
    answer(t.mp)
    cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert len(composed) == 1 and "Source review            : total-only" in t.capsys.readouterr().out


@menu_row
def composable_bands_compose_in_memory(t):
    import sed_tools.filters.compose as fc

    manifest = SimpleNamespace(primary_bands=lambda: ["J", "Z"])
    t.mp.setattr(fc.InstrumentManifest, "load", classmethod(lambda cls, d: manifest))
    t.mp.setattr(fc, "compose_band", lambda directory, band, components, **kwargs:
                 _raise(ComponentError("covers 9000-56000 A")) if band == "Z" else None)
    working, failed = cli.filters._composable_bands(t.tmp / "Paranal" / "VISTA",
                                            {"components": ["filter"], "atmosphere": None, "variants": None})
    assert working == ["J"] and failed == {"Z": "covers 9000-56000 A"}


SITES = {
    "paranal": {"airmass": [1.0, 1.5], "pwv": [2.5, 5.0], "unstated_airmass": False, "kind": "derived",
                "source": "ESO SkyCalc sky model (Noll et al. 2012)"},
    "paranal_vircam": {"airmass": [1.0, 2.0], "pwv": [1.0, 3.0], "unstated_airmass": False, "kind": "team",
                       "source": "Model atmospheres distributed with ESO's VIRCAM curves"},
    "lsst_std": {"airmass": [1.0, 1.2], "pwv": [], "unstated_airmass": False,
                 "source": "Rubin fiducial atmosphere (MODTRAN, with aerosols), lsst/throughputs v1.9.2"}}


@menu_row
def pressing_enter_at_the_atmosphere_choice_folds_in_none(t):
    composed, listings = _composed(t), []  # listings: include_remote of each Filters.atmospheres call
    t.mp.setattr(Filters, "atmospheres", classmethod(
        lambda cls, filter_root=None, include_remote=True: listings.append(include_remote) or SITES))
    t.mp.setattr(Filters, "available", classmethod(lambda cls, *a, **k: availability(
        atmosphere=True, atmosphere_site="lsst_std", atmosphere_sites=["lsst_std"])))
    prompts = answer(t.mp, "y", "1", "")
    cli.filters._offer_composition(t.tmp / "LSST" / "LSST")
    assert prompts[2:] == ["[1-2, a site's name, Enter = 1, 0/q/b = back] > "]
    assert composed[0][1]["atmosphere"] is None and listings == [True]  # one listing; installed sites are checked daily
    out = t.capsys.readouterr().out
    assert ("Atmosphere to fold in:\n"
            "  1. none                     the curve without atmosphere  [Enter]\n"
            "  2. lsst_std (default site)  Rubin fiducial atmosphere (MODTRAN, with aerosols…\n"
            ) in out


# ----------------------------------------------------------------------
# The picker: 0.4.1's numbered columns of names, then a summary; menu entries 3 and 4
# ----------------------------------------------------------------------
LICENCE = {"redistribution": "attribution",
           "terms": "MIT License Copyright (c) 2026 The University. Permission is hereby granted, free of charge.",
           "url": "https://github.com/argus-hdps/argus_sim/blob/main/LICENSE-file-with-hyphens"}


@menu_row
def the_description_block_names_in_full_and_cuts_descriptions_at_the_edge(t):
    t.mp.setenv("COLUMNS", "40")
    cli.filters._print_instrument_descriptions("Cameras", [
        {"key": "PointGrey_Grasshopper2_14S5C", "description": "Point Grey Grasshopper2 14S5C colour camera"},
        {"key": "SQM", "description": ""}])
    assert t.capsys.readouterr().out.splitlines() == [
        "", "Cameras: 2 instruments",
        "  PointGrey_Grasshopper2_14S5C  Point G…",
        "  SQM                           no desc…"]
    cli.filters._print_instrument_descriptions("Solo", [{"key": "A" * 40, "description": "text"}])
    assert t.capsys.readouterr().out.splitlines() == ["", "Solo: 1 instrument", "  " + "A" * 40]


@menu_row
def picking_an_instrument_shows_its_summary_before_the_download_question(t):
    fetched = gaia(t)
    info = availability(facility="GAIA", instrument="DR2", bands=["BP", "G", "RP"], published="filter+optics+qe",
                        components=[], buildable=[], platform="space",
                        component_status="ESA publishes only total passbands (Riello et al. 2021).")
    entry = {"info": {"licence": LICENCE, "references": ["a", "b"]}, "properties": None, "errors": []}
    looked_up = summary_inputs(t.mp, info, entry)
    shown = []
    t.mp.setattr("builtins.input", lambda prompt="": shown.append((prompt, t.capsys.readouterr().out))
                 or ["1", "1", "y", "n", "q"][len(shown) - 1])
    assert cli.run_filters_flow(str(t.tmp)) == 0
    prompt, summary = shown[2]  # what was printed between picking DR2 and the download question
    assert prompt == "Download GAIA/DR2? [Y/n] "
    assert summary.splitlines() == [
        "",
        "GAIA/DR2  (3 bands)",
        "  Gaia DR2 passbands (Evans et al. 2018)",
        "  From       : NJM, then the original source",
        "  Note       : ESA publishes only total passbands (Riello et al. 2021).",
        "  Bands      : BP, G, RP",
        "  Components : filter+optics+qe in each curve",
        "  Separate   : none identified",
        "  Atmosphere : not applicable (space-based)",
        "  Licence    : attribution. MIT License Copyright (c) 2026 The University. http…",
        "  Cite       : 2 references; in Python: Filters.cite('GAIA/DR2')"]
    assert looked_up == ["GAIA/DR2"] and fetched == ["GAIA/DR2"]


@menu_row
def declining_the_download_goes_back_to_the_instrument_list(t):
    fetched = gaia(t)
    summary_inputs(t.mp)
    prompts = answer(t.mp, "1", "2", "n", "b", "q")
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert prompts == ["> ", "> ", "Download GAIA/DR2r? [Y/n] ", "> ", "> "]
    assert fetched == []
    assert t.capsys.readouterr().out.count("Instruments for GAIA") == 2


@menu_row
def the_summary_fits_80_columns_in_about_a_dozen_lines(t):
    info = availability(bands=[f"F{n}W" for n in range(100, 700, 10)], variants=ARGUS_VARIANTS,
                        notes=["no component manifest: NJM serves only the published curves, described here "
                               "from their headers"], atmosphere=True, atmosphere_site="paranal",
                        atmosphere_sites=["paranal", "lasilla"], published="filter+instrument+atmosphere")
    entry = {"info": {"licence": LICENCE, "references": ["a"], "description": "Long. Text."},
             "properties": None, "errors": []}
    lines = cli.filters._pick_summary("Fac/Cam", {"description": "word " * 30}, info, entry, "SVO")
    assert all(len(line) <= 80 for line in lines) and len(lines) <= 13
    flat = "\n".join(lines)
    assert "Fac/Cam  (60 bands)" in flat and "… (" in flat and "more)" in flat
    assert "Atmosphere : own sites: paranal (default), lasilla" in flat
    assert "Variants   : API only; filter: production (default), addem" in flat
    assert "filters-cite" not in flat and "--variant" not in flat
    # Terms without a full stop are cut at a word before 200 characters.
    terms = cli.filters._licence_summary({"redistribution": "free", "terms": "word " * 60})
    assert terms == "free. " + "word " * 39 + "word …"
    assert cli.filters._curve_contents(availability(published="mixed", published_bands={
        "J": "filter", "H": "filter+atmosphere", "K": "filter"})) == "differs by band: filter, filter+atmosphere"


@menu_row
def the_summary_says_where_a_download_comes_from(t):
    up = SimpleNamespace(mirror=SimpleNamespace(is_available=lambda: True), root=Path("/data/filters"))
    down = SimpleNamespace(mirror=SimpleNamespace(is_available=lambda: False))
    entry = {"sources": ["svo", "local", "njm", "original"]}
    assert cli.filters._download_origin(up, entry, None) == "NJM, then the original source, then SVO"
    assert cli.filters._download_origin(down, entry, None) == "the original source, then SVO; NJM is unreachable"
    assert (cli.filters._download_origin(up, {"sources": ["local"]}, None)
            == "only the installed copy, which is incomplete")
    assert cli.filters._download_origin(up, entry, up.root / "GAIA" / "DR2") == "installed in /data/filters/GAIA/DR2"
    up.root = Path("/a/data/directory/long/enough/that/its/path/does/not/fit/beside/the/name/filters")
    origin = cli.filters._download_origin(up, entry, up.root / "GAIA" / "DR2")
    assert origin == "installed in the filter directory, as GAIA/DR2"
    lines = cli.filters._pick_summary("GAIA/DR2", {}, availability(), {"info": None, "properties": None, "errors": []},
                              origin)
    assert "  From       : installed in the filter directory, as GAIA/DR2" in lines
    assert all(len(line) <= 80 for line in lines)


@menu_row
def downloads_use_the_fetch_key(t):
    fetched = catalogue(t)
    answer(t.mp, "1", "1", "y", "n", "q")
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert fetched == ["Gaia/DR2"]
    out = t.capsys.readouterr().out  # an SVO-only set: From names SVO, and NJM's 'does not serve' is not shown
    assert "  From       : SVO\n" in out and "Licence" not in out


@menu_row
def menu_3_shows_filters_info_for_a_picked_instrument(t):
    fetched = gaia(t)
    _no_banner(t)
    looked_up = summary_inputs(t.mp, availability(facility="GAIA", instrument="GAIA0"), {
        "info": {"licence": LICENCE, "references": ["a"]}, "properties": None, "errors": []})
    prompts = answer(t.mp, "3", "1", "4", "n", "q", "q")
    assert cli._run_menu() == 0
    out = t.capsys.readouterr().out
    assert "\nGAIA/GAIA0  (2 bands)\n  Published curves contain" in out
    assert "Cite                     : 1 references; in Python: Filters.cite('GAIA/GAIA0')" in out
    assert looked_up == ["GAIA/GAIA0"] and fetched == []  # nothing downloaded
    assert prompts[4] == "> "  # back at the facility picker, then the menu


def _lsst(t, parts):
    """Facility LSST with instrument LSST, whose parts are ``parts`` and whose curves download to
    <tmp>/LSST/LSST; returns the compose calls."""
    from sed_tools.filters.library import FilterLibrary

    _no_banner(t)
    for listing in ("facilities", "instruments"):
        t.mp.setattr(FilterLibrary, listing, lambda self, *facility: {"entries": [
            {"key": "LSST", "label": "LSST", "sources": ["njm"]}], "errors": []})
    t.mp.setattr(FilterLibrary, "published", lambda self, f, i: t.tmp / f / i)
    composed = []
    t.mp.setattr(Filters, "compose", classmethod(lambda cls, *a, **k: composed.append((a, k)) or t.tmp / "product"))
    summary_inputs(t.mp, availability(facility="LSST", instrument="LSST", **parts))
    return composed


@menu_row
def menu_4_builds_a_curve_from_the_parts_of_a_picked_instrument(t):
    # A recipe only some bands have is offered with those bands (the menu listed only recipes every band has)
    parts = {"buildable": ["filter"], "recipes_by_band": {"filter": ["g", "u"], "filter+optics+qe": ["g"]},
             "components": ["filter", "optics", "qe"]}
    composed = _lsst(t, parts)
    t.mp.setattr(cli.filters, "_installed_availability", lambda directory: availability(
        facility="LSST", instrument="LSST", **parts))
    prompts = answer(t.mp, "4", "1", "1", "2", "q")
    assert cli._run_menu() == 0
    out = t.capsys.readouterr().out
    assert ("  3) Filter set information\n"
            "  4) Build a filter curve from its parts (filter, optics, camera, atmosphere)\n") in out
    assert "  1. filter  [Enter]\n  2. filter,optics,qe (only g)\n  3. published\n" in out
    # no detector question before building
    assert prompts[3:] == ["[1-3, roles such as published,optics, Enter = 1, 0/q/b = back] > ", "[1-14, 0/q = quit] > "]
    assert composed == [((t.tmp / "LSST" / "LSST",), {"filter_root": t.tmp, "components": ["filter", "optics", "qe"],
                                                       "allow_heavy": False, "atmosphere": None})]


@menu_row
def menu_4_says_in_one_line_when_an_instrument_has_no_parts(t):
    composed = _lsst(t, {"buildable": [], "components": [],
                         "component_availability": {"status": "total-only", "builder": None}})
    t.mp.setattr(cli.filters, "_installed_availability", lambda directory: pytest.fail("nothing is downloaded"))
    answer(t.mp, "4", "1", "1", "q")
    assert cli._run_menu() == 0
    out = t.capsys.readouterr().out
    assert "\nLSST/LSST has no separate parts to build a filter curve from.\n" in out and composed == []
    answer(t.mp, "q")  # quit at the facility picker: nothing to build
    assert cli.filters.run_filter_compose_flow(str(t.tmp)) == 0
    summary_inputs(t.mp, availability(facility="LSST", instrument="LSST", availability_source="unknown",
                                      errors=["NJM unreachable", "SVO: timed out"]))
    answer(t.mp, "1", "1")
    with pytest.raises(RuntimeError, match="^cannot tell what LSST/LSST is made of: NJM unreachable; SVO: timed out$"):
        cli.filters.run_filter_compose_flow(str(t.tmp))
    assert composed == []


@menu_row
def band_descriptions_wrap_to_the_terminal(t):
    props = {"G": {"WavelengthPivot": 6217.6, "FWHM": 4548.2, "DetectorType": "photon"}}
    info = {"bands": {"G": {"MagSys": "Vega", "Description": "GAIA Gbp filter, DR2 Maíz Apellániz & Weiler "
                                                            "revision (faint, G>10.87)"}}}
    cli.filters.print_catalogue_entry("GAIA/GAIA", {"info": info, "properties": {"bands": props}, "errors": []})
    lines = t.capsys.readouterr().out.splitlines()
    assert all(len(line) <= 80 for line in lines) and len(lines) > 2


# ----------------------------------------------------------------------
# combine, coverage, grid cuts without a terminal, --auto limits, older spellings, the cached catalogue
# ----------------------------------------------------------------------
def _combine(t):
    """Grids Kurucz and Phoenix, and two combined ones; combining records (grid names, output) instead."""
    for name, combined in (("Kurucz", False), ("Phoenix", False), ("combined_models", True), ("older_mix", True)):
        (t.tmp / name).mkdir(parents=True)
        columns = "#file_name,teff,logg,meta" + (",source_model,original_file" if combined else "")
        (t.tmp / name / "lookup_table.csv").write_text(columns + "\n")
    built = []
    t.mp.setattr("sed_tools.cube.combine.write_combined_grid", lambda grids, out, visualization=True: built.append(
        ([Path(grid["model_dir"]).name for grid in grids], Path(out).name)))
    return built


@menu_row
def non_interactive_combine_leaves_out_earlier_combined_grids(t):
    built = _combine(t)
    assert run_cli(t.mp, "combine", "--base", str(t.tmp), "--non-interactive") == 0
    assert [(sorted(names), out) for names, out in built] == [(["Kurucz", "Phoenix"], "combined_models")]
    out = t.capsys.readouterr().out
    assert "Leaving out combined_models: it is the output grid" in out
    assert "Leaving out older_mix: an earlier combined grid (name it with --grids to include it)" in out


#: name: (the grids named, what stderr says).
COMBINE_REFUSES = {
    "combine_refuses_unknown_grids_and_combining_into_an_input_output": (
        ["--grids", "Kurucz", "combined_models"], "The output grid combined_models is also one of the grids"),
    # was a traceback ending in KeyError: 'nosuch' (final review, R5)
    "combine_refuses_a_grid_name_that_is_not_there": (
        ["--grids", "Kurucz", "nosuch", "nor_this"],
        "sed-tools: error: No spectral grid named nosuch, nor_this in"),
}


def _combine_refuses(t, argv, message):
    narrow_terminal(t)
    built = _combine(t)
    assert run_cli(t.mp, "combine", "--base", str(t.tmp), *argv) == 1
    assert message in t.capsys.readouterr().err and built == []


@menu_row
def combine_prompt_has_a_space_and_refuses_an_input_name(t):
    built = _combine(t)
    t.mp.setattr("sed_tools.cube.combine.select_models_interactive",
                 lambda dirs: [d for d in dirs if d[0] in ("Kurucz", "Phoenix")])
    answer(t.mp, "Kurucz")
    with pytest.raises(ValueError, match="The output grid Kurucz is also one of the grids to combine"):
        cli.run_combine_flow(base_dir=str(t.tmp))
    prompts = answer(t.mp, "mine")
    cli.run_combine_flow(base_dir=str(t.tmp))
    assert prompts[0] == "What should the combined spectral grid be called? [combined_models] "
    assert [(sorted(names), out) for names, out in built] == [(["Kurucz", "Phoenix"], "mine")]


@menu_row
def coverage_prints_each_failure_once(t):
    t.mp.setattr(SED, "coverage", classmethod(lambda cls, name, **kwargs: _raise(
        ValueError("lookup_table.csv has no Teff column"))))
    assert run_cli(t.mp, "coverage", "--grids", "B", "--no-plot", "--base", str(t.tmp)) == 1
    assert t.capsys.readouterr().out.count("lookup_table.csv has no Teff column") == 1


@menu_row
def njm_cuts_are_asked_in_a_terminal(t):
    t.mp.setattr("sys.stdin", Stdin(True))
    t.mp.setattr(cli.grids, "prompt_njm_axis_cuts", lambda name, g, model_url=None: {"teff_range": (1.0, 2.0)})
    assert cli.grids._download_cuts("G", "njm", None, {"model_url": "u"}, {}) == {"teff_range": (1.0, 2.0)}


def _auto_trainer(t):
    """ml_generator --auto with a stand-in trainer (optuna-free): the keyword arguments of each training."""
    calls = []

    class AutoTrainer:
        def train_best(self, **kwargs):
            calls.append(kwargs)

        train_best.__signature__ = inspect.signature(lambda self, library_path, output_path, n_trials=20, epochs=100: 0)

    t.mp.setattr(importlib.util, "find_spec", lambda name, *a: object())
    t.mp.setitem(sys.modules, "sed_tools.ml.tuning", SimpleNamespace(AutoTrainer=AutoTrainer))
    return calls


@menu_row
def auto_training_takes_trials_and_epochs(t):
    calls = _auto_trainer(t)
    assert run_cli(t.mp, "ml_generator", "--auto", "--library", "lib", "--output", "out",
                   "--trials", "2", "--epochs", "1") == 0
    assert run_cli(t.mp, "ml_generator", "--auto", "--library", "lib", "--output", "out") == 0
    assert calls == [{"library_path": "lib", "output_path": "out", "n_trials": 2, "epochs": 1},
                     {"library_path": "lib", "output_path": "out"}]
    assert t.capsys.readouterr().err == "", "nothing was replaced, so no default is announced"


#: The --trials and --epochs given (None: not given), the limits the training gets and the line on stderr. 0 is
#: replaced by the default, as before, and no longer without a word (Niall, 10 Dec 2026).
AUTO_DEFAULTS = (
    ((0, None), {}, "using defaults: 20 trials\n"),
    ((None, 0), {}, "using defaults: 100 epochs\n"),
    ((0, 0), {}, "using defaults: 20 trials, 100 epochs\n"),
    ((0, 7), {"epochs": 7}, "using defaults: 20 trials\n"),
    ((3, 0), {"n_trials": 3}, "using defaults: 100 epochs\n"),
)


@menu_row
def a_given_value_replaced_by_a_default_is_announced(t):
    calls = _auto_trainer(t)
    for (trials, epochs), limits, line in AUTO_DEFAULTS:
        given = [arg for option, value in (("--trials", trials), ("--epochs", epochs)) if value is not None
                 for arg in (option, str(value))]
        assert run_cli(t.mp, "ml_generator", "--auto", "--library", "lib", "--output", "out", *given) == 0
        assert calls.pop() == {"library_path": "lib", "output_path": "out", **limits}, f"{given}: the limits passed on"
        assert t.capsys.readouterr().err == line, f"{given}: only the values replaced are named"
    # The same rule for every option a command replaces: an empty --raw is the source's own, and it says so.
    built = []
    t.mp.setattr(cli, "get_builder", lambda name: lambda base, raw=None, *, instrument="System": built.append(raw))
    assert run_cli(t.mp, "filters-build-components", "argus", "--base", str(t.tmp), "--raw", "",
                   "--instrument", "") == 0
    assert built == [None] and t.capsys.readouterr().err == "using defaults: no --raw, --instrument System\n"
    assert run_cli(t.mp, "filters-build-components", "argus", "--base", str(t.tmp), "--raw", "r") == 0
    assert built == [None, "r"] and t.capsys.readouterr().err == ""


@menu_row
def auto_training_without_an_output_folder_saves_where_the_menu_would_and_says_where(t):
    # Without --output it trained to the end and then failed with a TypeError: nothing was saved.
    calls = _auto_trainer(t)
    base = t.tmp / "stellar_models"
    library = base / "Kurucz2003all" / "Kurucz2003all_alpha_0p00"
    t.mp.chdir(t.tmp)
    assert run_cli(t.mp, "ml_generator", "--auto", "--base", str(base), "--library", f"{library}/") == 0
    saved = base / "models" / "sed_generator_Kurucz2003all_alpha_0p00"
    assert calls == [{"library_path": f"{library}/", "output_path": str(saved)}]
    assert t.capsys.readouterr().out.endswith(f"Generator saved to: {saved.resolve()}\n")
    assert run_cli(t.mp, "ml_generator", "--auto", "--base", str(base), "--models-dir", str(t.tmp / "kept"),
                   "--library", str(library)) == 0
    assert calls[1]["output_path"] == str(t.tmp / "kept" / "sed_generator_Kurucz2003all_alpha_0p00")
    assert run_cli(t.mp, "ml_generator", "--auto", "--library", str(library), "--output", str(t.tmp / "mine")) == 0
    assert calls[2]["output_path"] == str(t.tmp / "mine"), "--output is used as given"
    from sed_tools.ml.generator import default_model_path

    assert Path(default_model_path("models", "Kurucz2003all/Kurucz2003all_alpha_0p00")) == Path(
        "models", "sed_generator_Kurucz2003all_alpha_0p00"), "the menu's default name: the variant's folder name"


@menu_row
def the_picker_finds_an_instrument_installed_under_an_older_spelling(t):
    # 0.4.1 wrote Gemini/GMOS-N; NJM's name is GMOS_N. The picker must see the installed copy, not offer a second one.
    from sed_tools.filters.library import FilterLibrary

    installed = t.tmp / "Gemini" / "GMOS-N"
    installed.mkdir(parents=True)
    (installed / "g.dat").write_text("Wavelength,Transmission\n4000,0.1\n5000,0.5\n6000,0.1\n")
    (installed / "GMOS-N").write_text("g.dat\n")
    library = FilterLibrary(t.tmp)
    facility, instrument, directory = cli.filters._picked_names(library, {"key": "Gemini"}, {"key": "GMOS_N"})
    assert (facility, instrument) == ("Gemini", "GMOS_N")
    assert directory is None or directory.resolve() == installed.resolve()
    assert library.installed_directory("Gemini", "GMOS_N").resolve() == installed.resolve()
    # Installed under two spellings: no directory is taken; the download step names both.
    t.mp.setattr(FilterLibrary, "installed_directory",
                 lambda self, f, i: _raise(ComponentError("Gemini/GMOS_N is installed as GMOS-N and GMOS_N")))
    assert cli.filters._picked_names(library, {"key": "Gemini"}, {"key": "GMOS_N"}) == ("Gemini", "GMOS_N", None)


@menu_row
def filters_info_says_when_the_catalogue_is_the_cached_copy(t):
    cli.filters.print_catalogue_entry("Fac/Cam", {"info": {"description": "d"}, "properties": None, "errors": [],
                                          "origin": {"source": "cache", "checked": 0.0 + 1761600000,
                                                     "njm_unreachable": True}})
    out = " ".join(t.capsys.readouterr().out.split())  # the field wraps to the terminal
    assert "Catalogue : from the cached copy, checked 2025-10-27 21:20 UTC; NJM could not be asked" in out


@menu_row
def cli_passes_the_atmosphere_site_and_unstated_airmass(t):
    seen = {}
    t.mp.setattr(Filters, "compose", classmethod(lambda cls, target, **kw: seen.update(kw)))
    assert run_cli(t.mp, "filters-compose", "2MASS/2MASS", "--base", str(t.tmp), "--components", "filter",
                   "--airmass", "unstated", "--atmosphere-site", "ctio_2mass") in (0, None)
    assert seen["atmosphere"] == {"airmass": None, "pwv": None, "site": "ctio_2mass"}


# ----------------------------------------------------------------------
# Without the optional packages: models listed with any partial install, an ML action refused only when it
# is chosen, one line naming what to install, and tracebacks kept for a module that is not optional
# ----------------------------------------------------------------------
@row
def filter_combine_intro_fits_80_columns(t):
    answer(t.mp, "")
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    out = t.capsys.readouterr().out
    assert "MESA-compatible filter folder and index file" in out
    assert wide_lines(out, str(t.tmp)) == []  # was 87 wide


FULL = 'pip install "sed-tools[full]"'

#: The packages missing in each partial install: none of the three, scipy only, torch only.
INSTALLS = {"none": ("scipy", "torch", "sklearn"), "scipy-only": ("torch", "sklearn"),
            "torch-only": ("scipy", "sklearn")}

#: (command, menu choice, what each install lacks for it); None: the action is not refused.
REFUSALS = [
    ("ml_completer", "1", {"none": "torch, scikit-learn", "scipy-only": "torch, scikit-learn",
                           "torch-only": "scikit-learn"}),
    ("ml_completer", "2", {"none": "scipy, torch", "scipy-only": "torch", "torch-only": "scipy"}),
    ("ml_generator", "1", {"none": "torch, scikit-learn", "scipy-only": "torch, scikit-learn",
                           "torch-only": "scikit-learn"}),
    ("ml_generator", "2", {"none": "torch", "scipy-only": "torch", "torch-only": None}),
    ("ml_generator", "3", {"none": "torch", "scipy-only": "torch", "torch-only": None}),
]


def _without(t, *modules):
    """Make ``modules`` uninstalled for this row: importing them (or a submodule another row imported
    already) fails, and find_spec finds nothing."""
    for name in modules:
        for loaded in [key for key in sys.modules if key == name or key.startswith(name + ".")] or [name]:
            t.mp.setitem(sys.modules, loaded, None)


def _listing_models_works_with_any_partial_install(t, install):
    # 0.4.1 listed models with scipy but no torch; that must keep working (and now needs neither)
    _without(t, *INSTALLS[install])
    models = t.tmp / "models"  # one completer and one generator, as list_models reads them
    (models / "my_completer_model").mkdir(parents=True)
    (models / "my_completer_model" / "config.json").write_text('{"version": "1", "framework": "pytorch"}')
    (models / "my_generator_model").mkdir()
    (models / "my_generator_model" / "config.json").write_text('{"model_type": "sed_generator"}')
    answer(t.mp, "3")
    assert run_cli(t.mp, "ml_completer", "--base", str(t.tmp), "--models-dir", str(models)) == 0
    answer(t.mp, "4")
    assert run_cli(t.mp, "ml_generator", "--base", str(t.tmp), "--models-dir", str(models)) == 0
    captured = t.capsys.readouterr()
    assert "my_completer_model" in captured.out and "my_generator_model" in captured.out
    assert captured.err == ""


@row
def ml_menus_keep_models_where_the_python_api_does(t):
    # The ML commands and menu entries 8 and 9 kept models in ./models of the folder they were run in, the Python
    # API in <grid folder>/models: a model trained from Python was not listed, and opening a menu left an empty
    # ./models behind (review 8 Dec 2026, R5 item 8). --models-dir is still taken as given, for models kept elsewhere.
    def model(folder, name, config):
        (folder / name).mkdir(parents=True)
        (folder / name / "config.json").write_text(config)

    base, run = t.tmp / "grids", t.tmp / "run"
    model(base / "models", "api_completer", '{"version": "1", "framework": "pytorch"}')
    model(base / "models", "api_generator", '{"model_type": "sed_generator"}')
    run.mkdir()
    t.mp.chdir(run)
    for command, choice, listed in (("ml_completer", "3", "api_completer"), ("ml_generator", "4", "api_generator")):
        answer(t.mp, choice)
        assert run_cli(t.mp, command, "--base", str(base)) == 0
        out = t.capsys.readouterr().out
        assert listed in out and "--models-dir" not in out and not (run / "models").exists()
    # models an earlier version's menus saved in ./models: said once, and listed when the folder is given
    model(run / "models", "old_generator", '{"model_type": "sed_generator"}')
    answer(t.mp, "4")
    assert run_cli(t.mp, "ml_generator", "--base", str(base)) == 0
    out = t.capsys.readouterr().out
    assert "api_generator" in out and "old_generator" not in out
    assert out.count(f"{run / 'models'} also holds trained models (SED_Tools 0.6.0 and earlier kept them in the "
                     "folder it was run in): use them with --models-dir models") == 1
    answer(t.mp, "4")
    assert run_cli(t.mp, "ml_generator", "--base", str(base), "--models-dir", "models") == 0
    out = t.capsys.readouterr().out
    assert "old_generator" in out and "api_generator" not in out and "also holds" not in out
    # Run 4 (O2): started inside the grid folder, ./models is the folder in use, and the line said it "also holds
    # trained models ... use them with --models-dir models". It is not printed about the folder in use, by whatever
    # path the grid folder is given.
    t.mp.chdir(base)
    for given in (str(base), ".", str(run / ".." / "grids")):
        answer(t.mp, "4")
        assert run_cli(t.mp, "ml_generator", "--base", given) == 0
        out = t.capsys.readouterr().out
        assert "api_generator" in out and "also holds" not in out and "--models-dir" not in out
    t.mp.chdir(run)
    # the two functions behind the commands, called from Python without a models folder, use the same one
    for flow, choice, listed in ((cli.grids.run_ml_completer_flow, "3", "api_completer"),
                                 (cli.grids.run_ml_generator_flow, "4", "api_generator")):
        answer(t.mp, choice)
        assert not flow(base_dir=str(base))
        out = t.capsys.readouterr().out
        assert listed in out and "old_generator" not in out
    # the menu's entries use the default grid folder's models, as SED.ml_generator() does
    t.mp.setattr(cli, "STELLAR_DIR_DEFAULT", base)
    seen = []
    for name in ("run_ml_completer_flow", "run_ml_generator_flow"):
        t.mp.setattr(cli, name, lambda models_dir, name=name: seen.append((name, models_dir)))
    answer(t.mp, "8", "9", "q")
    assert cli._run_menu() == 0
    assert seen == [("run_ml_completer_flow", str(base / "models")), ("run_ml_generator_flow", str(base / "models"))]


def _an_ml_action_is_refused_when_chosen_if_it_needs_a_missing_package(t, command, choice, lacking, install):
    _without(t, *INSTALLS[install])
    answer(t.mp, choice)  # refused before any of the action's questions (a further one fails)
    status = run_cli(t.mp, command, "--base", str(t.tmp), "--models-dir", str(t.tmp / "models"))
    err = t.capsys.readouterr().err
    if lacking[install] is None:  # generating needs only torch: it goes on (here: no generator to choose)
        assert status == 0 and err == ""
    else:
        assert status == 1 and err == f"Error: missing {lacking[install]}: {FULL}\n"


def _densifier_inputs(t):
    write_flux_cube(t.tmp / "Kurucz" / "flux_cube.bin", [5000, 7000], [4.0], [0.0], [1000.0, 2000.0],
                    np.ones((2, 1, 1, 2)))
    model = t.tmp / "models" / "gen"  # a saved generator, as the densifier's menu lists it
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"model_type": "sed_generator"}')
    return model


@row
def densify_with_an_ml_model_without_torch_says_what_to_install(t):
    model = _densifier_inputs(t)
    _without(t, "torch")
    assert run_cli(t.mp, "densify", "--flux-cube", str(t.tmp / "Kurucz" / "flux_cube.bin"),
                   "--output", str(t.tmp / "dense" / "flux_cube.bin"), "--ml-model", str(model)) == 1
    assert t.capsys.readouterr().err == f"Error: missing torch: {FULL}\n"
    assert not (t.tmp / "dense").exists()


def _menu_ml_flows_in_the_row_folder(t):
    """Point menu options 8, 9 and 10 at the row's folder: they create their grid and models folders."""
    for name in ("run_ml_completer_flow", "run_ml_generator_flow"):
        t.mp.setattr(cli, name, lambda flow=getattr(cli, name), **_: flow(str(t.tmp), str(t.tmp / "models")))
    densifier = cli.run_grid_densifier_flow
    t.mp.setattr(cli, "run_grid_densifier_flow", lambda **_: densifier(base_dir=str(t.tmp)))


@row
def menu_ml_options_open_and_refuse_only_the_action_that_needs_a_package(t):
    _without(t, *INSTALLS["none"])
    _densifier_inputs(t)
    _menu_ml_flows_in_the_row_folder(t)
    answer(t.mp, "9", "0", "q")
    assert cli._run_menu() == 0  # nothing refused: the session ends with status 0, as in 0.4.1
    assert t.capsys.readouterr().err == ""
    # 8 and 9 open and go back with 0, as in 0.4.1; their training is refused when chosen; 10 is refused
    # once a listed ML generator is chosen (2: the one saved), before the output question
    answer(t.mp, "8", "0", "9", "0", "8", "1", "9", "1", "10", "1", "", "2", "q")
    assert cli._run_menu() == 1  # the refused actions failed, so the session ends with status 1
    captured = t.capsys.readouterr()
    assert captured.err.splitlines() == [f"Error: missing torch, scikit-learn: {FULL}"] * 2 + [
        f"Error: missing torch: {FULL}"]
    assert "Traceback" not in captured.out + captured.err
    assert captured.out.count("0/q) Quit") == 6  # shown first, then again after each of the 5 options
    assert not (t.tmp / "Kurucz_dense").exists()


@row
def a_flow_without_scipy_says_what_to_install(t):
    def needs_scipy():
        from scipy.stats import anderson  # noqa: F401  (as the coverage report does)

    _without(t, "scipy")
    assert cli._run_menu_flow(needs_scipy) is False
    assert t.capsys.readouterr().err == f"Error: missing scipy: {FULL}\n"


@row
def a_missing_module_that_is_not_optional_prints_one_line_like_any_other_error(t):
    typo = ModuleNotFoundError("No module named 'sed_tools_typo'", name="sed_tools_typo")
    assert cli._run_menu_flow(lambda: _raise(typo)) is False
    t.mp.setitem(cli._COMMANDS, "coverage", lambda args, parser: _raise(typo))
    assert run_cli(t.mp, "coverage") == 1
    assert t.capsys.readouterr().err == "sed-tools: error: No module named 'sed_tools_typo'\n" * 2


#: An error of any type, as a command or a menu task raises it: the one line printed for it. One with no message
#: is named by its kind in plain words.
ANY_ERROR = (
    (KeyError("nosuch"), "sed-tools: error: 'nosuch'"),
    (ZeroDivisionError("integer modulo by zero"), "sed-tools: error: integer modulo by zero"),
    (TypeError("expected str, bytes or os.PathLike object, not NoneType"),
     "sed-tools: error: expected str, bytes or os.PathLike object, not NoneType"),
    (AttributeError("'NoneType' object has no attribute 'site'"),
     "sed-tools: error: 'NoneType' object has no attribute 'site'"),
    (FileNotFoundError("No local spectral grids found under /x"),
     "sed-tools: error: No local spectral grids found under /x"),
    (EOFError(), "sed-tools: error: no more input"),
    (EOFError("EOF when reading a line"), "sed-tools: error: no more input"),
    (EOFError("12 variants exceed the auto-split threshold"),
     "sed-tools: error: 12 variants exceed the auto-split threshold"),
    (ZeroDivisionError(), "sed-tools: error: zero division error"),
    (AssertionError(), "sed-tools: error: assertion error"),
)


@row
def an_error_of_any_type_prints_one_line_exits_1_and_leaves_the_menu_open(t):
    for error, line in ANY_ERROR:
        t.mp.setitem(cli._COMMANDS, "coverage", lambda args, parser, error=error: _raise(error))
        assert run_cli(t.mp, "coverage") == 1, f"a command that raises {error!r} exits 1"
        assert t.capsys.readouterr().err == line + "\n", f"{error!r} prints one line and no traceback"
        ran = []
        _menu_choices(t, "coverage", "config", "quit")
        t.mp.setattr(cli, "run_coverage_flow", lambda error=error: _raise(error))
        t.mp.setattr(cli, "run_config_flow", lambda: ran.append("config"))
        assert cli._run_menu() == 1 and ran == ["config"], f"after {error!r} only the task ends: the menu goes on"
        assert t.capsys.readouterr().err == line + "\n", f"the menu prints the same line for {error!r}"
    t.mp.setenv("SED_TOOLS_DEBUG", "1")
    assert run_cli(t.mp, "coverage") == 1
    err = t.capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last)") and err.endswith("\n" + line + "\n"), \
        "SED_TOOLS_DEBUG=1 puts the traceback before the line, for an error of any type"


# ----------------------------------------------------------------------
# The pickers at 80 columns: a label is cut only when the terminal is narrower than it
# ----------------------------------------------------------------------
def _picker_page(t, labels, columns, **kwargs):
    from sed_tools.ui_utils import prompt_choice

    t.mp.setenv("COLUMNS", str(columns))
    t.mp.setenv("LINES", "40")
    answer(t.mp, "q")
    assert prompt_choice(labels, "Local filter sets to combine", use_color=False, **kwargs) is None
    return t.capsys.readouterr().out.splitlines()


@row
def combine_picker_shows_a_long_product_label_whole_at_80_columns(t):
    long = "2MASS/2MASS/products/filter+atm_ctio_2mass_amunstated (3 filters)"
    lines = _picker_page(t, [long, "Generic/Johnson (7 filters)"], 80, multi=True, page_size=50, max_cols=2)
    assert any(line.strip() == f"1. {long}" for line in lines)  # was cut to '(3 filter…'
    assert max(len(line) for line in lines) <= 80


@row
def picker_keeps_its_columns_for_short_names(t):
    lines = _picker_page(t, [f"name{i:02d}" for i in range(30)], 80)
    rows = [line for line in lines if line.lstrip()[:1].isdigit()]
    assert len(rows) == 10 and all(line.count(".") == 3 for line in rows)  # three columns, as before


@row
def picker_shows_the_longest_label_in_full(t):
    from sed_tools import ui_utils

    t.mp.setattr(ui_utils, "terminal_width", lambda default=80: 80)
    answer(t.mp, "1")
    assert ui_utils.prompt_choice(["alpha", "beta"], "Things", use_color=False) == 0
    out = t.capsys.readouterr().out
    # The longest label used to be cut 2 characters short ("alp", "bet").
    assert "   1. alpha  " in out and "   2. beta" in out


# ----------------------------------------------------------------------
# Prompts and pickers: numbers, names only, descriptions once, full names in
# columns, long labels cut with an ellipsis, and a count before downloading several
# ----------------------------------------------------------------------
@menu_row
def number_prompts_take_a_number_a_default_or_a_word(t):
    answer(t.mp, "1.5")
    assert cli.filters._ask_number("Airmass: ") == 1.5
    answer(t.mp, "")
    assert cli.filters._ask_number("PWV: ", default=None) is None
    answer(t.mp, "UNSTATED")
    assert cli.filters._ask_number("Airmass: ", words=("unstated",)) == "unstated"
    from sed_tools.ml import generator

    answer(t.mp, "5000, 5500")
    assert generator._ask_numbers("Teff values: ") == [5000.0, 5500.0]


@menu_row
def composition_offers_the_bands_that_work(t):
    calls = []

    def compose(cls, directory, **kwargs):
        calls.append(kwargs.get("bands"))
        if kwargs.get("bands") is None:
            raise ComponentError("am1.00_pwv1.dat covers 9000-56000 A but 70% of the band lies beyond it")
        return t.tmp / "product"  # not made: no detector type to review

    t.mp.setattr(Filters, "compose", classmethod(compose))
    composable = {"bands": (["J", "H"], {"Z": "covers 9000-56000 A"})}
    t.mp.setattr(cli.filters, "_composable_bands", lambda d, request: composable["bands"])
    answer(t.mp, "y")
    request = {"components": ["filter"], "variants": None, "detector_type": None, "allow_heavy": False,
               "atmosphere": {"site": "paranal", "airmass": 1.0, "pwv": 1.0}}
    cli.filters._compose_the_bands_that_work(t.tmp / "Paranal" / "VISTA", request, ComponentError("no"))
    assert calls == [["J", "H"]]
    assert "Z: covers 9000-56000 A" in t.capsys.readouterr().out
    # After a download: every band failed, so the bands that work are offered and built.
    t.mp.setattr(Filters, "available", classmethod(lambda cls, *a, **k: availability()))
    answer(t.mp, "y", "1", "y")  # build a composed version, recipe 1, only the bands that work
    cli.filters._offer_composition(t.tmp / "Paranal" / "VISTA")
    assert calls == [["J", "H"], None, ["J", "H"]]
    # Declined, or no band works: the error stands and nothing more is built.
    answer(t.mp, "n")
    with pytest.raises(ComponentError, match="^no$"):
        cli.filters._compose_the_bands_that_work(t.tmp / "Paranal" / "VISTA", request, ComponentError("no"))
    composable["bands"] = ([], {"J": "covers 9000-56000 A", "Z": "covers 9000-56000 A"})
    with pytest.raises(ComponentError, match="^no$"):
        cli.filters._compose_the_bands_that_work(t.tmp / "Paranal" / "VISTA", request, ComponentError("no"))
    assert calls == [["J", "H"], None, ["J", "H"]]


@menu_row
def the_pickers_show_names_only(t):
    gaia(t)
    answer(t.mp, "1", "q", "q")  # q goes back from the instruments to the facilities, and from those it leaves
    assert cli.run_filters_flow(str(t.tmp)) == 0
    out = t.capsys.readouterr().out
    assert "   1. GAIA" in out and "Gaia mission" not in out  # no facility descriptions are invented
    pickers = out.split("\nGAIA: 5 instruments\n")[0] + out.split("Instruments for GAIA")[1]
    assert not any(text in pickers for text in ("[njm", "[svo", "Tags show", "Evans et al."))
    assert cli.filters._picker_labels(GAIA_INSTRUMENTS + [{"key": "Other"}]) == [
        "DR2", "DR2r", "GAIA", "GAIA0", "Gaia2m", "Other"]


@menu_row
def the_browser_says_when_no_facility_or_no_instrument_is_listed(t):
    _picker_library(t, [], [])
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert t.capsys.readouterr().out == "No facilities found.\n"
    fetched = _picker_library(t, [{"key": "Empty", "label": "Empty"}], [])
    prompts = answer(t.mp, "1", "q")  # the facility, then quit when its list is shown again
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert "No instruments found for Empty.\n" in t.capsys.readouterr().out
    assert prompts == ["> ", "> "] and fetched == []


@menu_row
def a_detector_type_edit_that_fails_says_the_curves_are_not_changed(t):
    (t.tmp / "Fac" / "Cam").mkdir(parents=True)
    (t.tmp / "Fac" / "Cam" / "g.dat").write_text(CURVE)
    t.mp.setattr(Filters, "correct_detector_type",
                 classmethod(lambda cls, *a, **k: _raise(ValueError("g.dat is not writable"))))
    prompts = answer(t.mp, "2")
    cli.filters.review_detector_types(t.tmp / "Fac" / "Cam", t.tmp)
    assert prompts == ["[1-3, Enter = 1, 0/q/b = back] > "]
    assert t.capsys.readouterr().out == (
        "This filter set is labelled photon-counting (stated by the original source).\n"
        "  1) Keep it as it is  [Enter]\n"
        "  2) The label is wrong: change the label to energy-counting, keep the curve\n"
        "     values\n"
        "  3) Convert the curve values to energy-counting, and relabel\n"
        "  Not changed: g.dat is not writable\n")


@menu_row
def picking_a_facility_lists_its_instruments_with_their_descriptions_once(t):
    gaia(t)
    answer(t.mp, "1", "/DR2", "q", "q")
    cli.run_filters_flow(str(t.tmp))
    out = t.capsys.readouterr().out
    block = out.split("\nGAIA: 5 instruments\n")[1].split("\n\nInstruments for GAIA")[0]
    assert block.splitlines() == [
        "  DR2     Gaia DR2 passbands (Evans et al. 2018)",
        "  DR2r    Gaia DR2 revised passbands (Evans et al. 2018)",
        "  GAIA    Gaia DR3 passbands + BP bright/faint (Maíz Apellániz & Weiler 2018)",
        "  GAIA0   Gaia pre-launch passbands (Jordi et al. 2010)",
        "  Gaia2m  Revised passbands for Gaia DR2."]
    assert out.count("GAIA: 5 instruments") == 1  # not again when the list is filtered


@menu_row
def the_instrument_picker_shows_full_names_in_columns(t):
    gaia(t)
    answer(t.mp, "1", "q", "q")
    cli.run_filters_flow(str(t.tmp))
    rows = t.capsys.readouterr().out.split("Instruments for GAIA\n")[1].splitlines()[1:3]
    assert re.fullmatch(r"\s+1\. DR2\s+3\. GAIA\s+5\. Gaia2m\s*", rows[0])  # 0.4.1 cut these to 'D', 'GA', 'Gaia'
    assert re.fullmatch(r"\s+2\. DR2r\s+4\. GAIA0\s*", rows[1])
    assert all(len(row) <= 80 for row in rows)


@menu_row
def picker_cuts_long_labels_with_an_ellipsis(t):
    t.mp.setenv("COLUMNS", "40")
    answer(t.mp, "q")
    cli.filters.prompt_choice(["x" * 50], "Things")
    assert "x" * 23 + "…" in t.capsys.readouterr().out


@menu_row
def downloading_several_facilities_asks_first_with_the_count(t):
    fetched = catalogue(t)
    t.mp.setattr("sys.stdin", Stdin(True))  # only a terminal is asked; piped input downloads, as in 0.4.1
    prompts = answer(t.mp, "1,2", "n")
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert fetched == []
    assert prompts[-1] == "Download all 4? [y/N] "
    assert "4 instruments in 2 facilities: GAIA (2), 2MASS (2)" in t.capsys.readouterr().out


@menu_row
def every_number_question_is_the_same_one(t):
    from sed_tools import ui_utils
    from sed_tools.ml import completer, generator

    assert cli.filters._ask_number is generator._ask_number is completer._ask_number is ui_utils.ask_number


# ----------------------------------------------------------------------
# Every menu question (Niall, 10 Dec 2026): Enter takes the default shown, an answer that is not valid asks the
# same question again after one line listing the valid answers, and the end of input ends the question. The
# detector-type question is asked only under "Filter set information".
# ----------------------------------------------------------------------
#: What Enter gives for a question without a default: it is not a valid answer, so the question is asked again.
NO_ENTER = object()

#: name: (the question, answers that are not valid, (a valid answer, what it gives), what Enter gives, the line
#: listing the valid answers)
QUESTIONS = {
    "a_yes_or_no_question": (
        lambda: ui_utils.ask_yes("Build it? [y/N] "), ["maybe", "5"], ("YES", True), False,
        "Answer y or n, or press Enter for no."),
    "a_yes_or_no_question_that_defaults_to_yes": (
        lambda: ui_utils.ask_yes("Proceed? [Y/n] ", default=True), ["x", "0"], ("n", False), True,
        "Answer y or n, or press Enter for yes."),
    "a_numbered_choice": (
        lambda: ui_utils.ask_choice(["keep", "change"], default=0), ["-1", "3", "one"], ("2", 1), 0,
        "Valid answers: 1-2, Enter = 1, 0/q/b = back."),
    "a_numbered_choice_without_a_default": (
        lambda: ui_utils.ask_choice(["split", "abort"], words=("s", "a")), ["", "3"], ("A", 1), NO_ENTER,
        "Valid answers: 1-2, 0/q/b = back."),
    "a_number_or_name_from_a_list": (
        lambda: ui_utils.ask_option("Atmosphere [0, none]: ", ["0", "1", "paranal"], default="0"),
        ["2", "lasilla"], ("Paranal", "paranal"), "0", "Valid answers: 0, 1, paranal; Enter for 0."),
    "a_number": (
        lambda: ui_utils.ask_number("Airmass [1]: ", 1.0), ["high", "1,2"], ("1.5", 1.5), 1.0,
        "Enter a number, or press Enter for the default."),
    "a_whole_number_without_a_default": (
        lambda: ui_utils.ask_number("Epochs: ", whole=True), ["", "2.5"], ("7", 7), NO_ENTER,
        "Enter a whole number."),
    "a_number_or_a_word": (
        lambda: ui_utils.ask_number("Airmass: ", words=("unstated",)), ["", "none"], ("Unstated", "unstated"),
        NO_ENTER, "Enter a number, or unstated."),
    "a_number_with_a_lower_limit": (
        lambda: ui_utils.ask_number("Longest wavelength [60]: ", 60.0, at_least=50.0), ["40", "long"], ("50", 50.0),
        60.0, "Enter a number of 50 or more, or press Enter for the default."),
    "a_list_of_numbers": (
        lambda: ui_utils.ask_numbers("Teff values: "), ["", "5000;5500"], ("5000, 5500", [5000.0, 5500.0]), NO_ENTER,
        "Enter numbers separated by commas, like 5000,5500,6000."),
    "a_range": (
        lambda: ui_utils.ask_range("Teff range: "), ["3500 to 8000", "8000,3500", "5000"],
        ("3500,8000", (3500.0, 8000.0)), None,
        "Enter two numbers, the lower first, like 3500,8000, or leave it blank for no cut."),
    "a_number_from_a_list_already_printed": (
        lambda: ui_utils.menu_choice(["a", "b"]), ["", "3", "-1", "a"], ("2", "b"), NO_ENTER,
        "Valid answers: 1-2, 0/q/b = back."),
    "a_number_or_name_from_a_list_already_printed": (
        lambda: ui_utils.menu_choice(["a", "b"], default=1, also="a name", read=lambda raw: {"bee": "b"}[raw]),
        ["3", "a"], ("bee", "b"), "b", "Valid answers: 1-2, a name, Enter = 2, 0/q/b = back."),
}


@menu_row
def every_numbered_list_is_left_with_0_q_or_b_and_says_so_in_one_form(t):
    # The one rule (Niall, 15 Dec 2026): 0 went back in some lists, q or b in others, Enter in one, nothing in several.
    for back in ("0", "q", "b", "Q", "B", "quit", "exit", "back"):
        for ask in (lambda: ui_utils.menu_choice(["a", "b"]), lambda: ui_utils.menu_choice(["a", "b"], default=0),
                    lambda: ui_utils.menu_choice(["a", "b"], read=lambda raw: _raise(AssertionError(raw))),
                    lambda: ui_utils.ask_choice(["keep", "change"], default=0, words=("k", "c"))):
            prompts = answer(t.mp, back)
            assert ask() is None and len(prompts) == 1, back
    assert ui_utils.list_keys(5) == "1-5, 0/q/b = back" and ui_utils.list_keys(1) == "1, 0/q/b = back"
    assert ui_utils.list_keys(5, 0, "a name") == "1-5, a name, Enter = 1, 0/q/b = back"
    assert ui_utils.list_keys(14, leave="0/q = quit") == "1-14, 0/q = quit"
    prompts = answer(t.mp, "1")
    assert ui_utils.menu_choice(["a", "b"], default=1) == "a" and prompts == ["[1-2, Enter = 2, 0/q/b = back] > "]


def _question(t, ask, bad, good, enter, line):
    reply, result = good
    prompts = answer(t.mp, *bad, reply)
    assert ask() == result, "a valid answer is taken after answers that are not valid"
    assert len(prompts) == len(bad) + 1 and len(set(prompts)) == 1, "a bad answer asks the same question again"
    assert t.capsys.readouterr().out.count(f"  {line}\n") == len(bad), "one line lists the valid answers"
    if enter is not NO_ENTER:
        prompts = answer(t.mp, "")
        assert ask() == enter and len(prompts) == 1, "Enter takes the default"
    asked = []
    t.mp.setattr("builtins.input",
                 lambda prompt="": bad[0] if asked.append(prompt) or len(asked) == 1 else _raise(EOFError()))
    with pytest.raises(EOFError):
        ask()
    assert len(asked) == 2, "the end of input ends the question: it does not loop"


@menu_row
def a_question_in_a_menu_task_ends_with_the_input_and_the_menu_quits(t):
    _no_banner(t)
    t.mp.setattr(cli, "run_rebuild_flow", lambda: ui_utils.ask_yes("Rebuild? [y/N] "))
    asked, replies = [], iter(["6", "maybe"])  # the menu's Rebuild, a bad answer, then the input ends

    def typed(prompt=""):
        asked.append(prompt)
        return next(replies) if len(asked) <= 2 else _raise(EOFError())

    t.mp.setattr("builtins.input", typed)
    assert cli._run_menu() == 1
    assert asked == ["[1-14, 0/q = quit] > ", "Rebuild? [y/N] ", "Rebuild? [y/N] ", "[1-14, 0/q = quit] > "], \
        "end of input does not loop: the menu quits"
    assert "sed-tools: error: no more input\n" in t.capsys.readouterr().err


@menu_row
def building_from_parts_does_not_ask_about_the_detector_type(t):
    # "This product is labelled for ... Do you wish to edit/correct this?" was asked after every build.
    composed = _composed(t)
    (t.tmp / "product").mkdir()
    (t.tmp / "product" / "g.dat").write_text(CURVE)
    t.mp.setattr(Filters, "available", classmethod(lambda cls, *a, **k: availability()))
    prompts = answer(t.mp, "y", "1")  # build it, recipe 1; answer() fails the row on any further question
    cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert len(composed) == 1 and len(prompts) == 2
    assert "is labelled" not in t.capsys.readouterr().out, "the detector question is not asked after a build"
    answer(t.mp)  # and a folder without curves has no detector type to ask about
    cli.filters.review_detector_types(t.tmp / "Fac" / "Cam", t.tmp)
    assert t.capsys.readouterr().out == ""


@menu_row
def filter_set_information_asks_about_the_detector_type_of_an_installed_set(t):
    gaia(t)
    _no_banner(t)
    summary_inputs(t.mp, availability(facility="GAIA", instrument="GAIA0"),
                   {"info": None, "properties": None, "errors": []})
    installed = t.tmp / "GAIA" / "GAIA0"
    installed.mkdir(parents=True)
    (installed / "g.dat").write_text(CURVE)
    t.mp.setattr(cli.filters, "_picked_names", lambda library, facility, instrument: ("GAIA", "GAIA0", installed))
    edits = []
    t.mp.setattr(Filters, "correct_detector_type",
                 classmethod(lambda cls, directory, target, **k: edits.append((directory, target))))
    # Filter set information, GAIA, GAIA0; a bad answer, then "the label is wrong"; no other instrument; quit
    prompts = answer(t.mp, "3", "1", "4", "x", "2", "n", "q", "q")
    assert cli._run_menu() == 0
    out = t.capsys.readouterr().out
    question = ("GAIA/GAIA0 is labelled photon-counting (stated by the original source).\n"
                "  1) Keep it as it is  [Enter]\n"
                "  2) The label is wrong: change the label to energy-counting, keep the curve\n"
                "     values\n"
                "  3) Convert the curve values to energy-counting, and relabel\n")
    assert question in out, "the detector question is asked under Filter set information"
    assert out.index("Published curves contain") < out.index(question), "after the set's information is shown"
    assert out.count("  Valid answers: 1-3, Enter = 1, 0/q/b = back.\n") == 1
    assert prompts[3:5] == ["[1-3, Enter = 1, 0/q/b = back] > "] * 2
    assert edits == [(installed, "energy")]


@row
def building_from_parts_asks_each_question_again_after_an_answer_that_is_not_valid(t):
    built = []
    filters = _paranal(t, lambda cls, *a, **k: {})
    t.mp.setattr(filters, "compose", classmethod(
        lambda cls, *a, **k: built.append((k["components"], k["atmosphere"])) or t.tmp / "product"))
    # build it; the recipe; the atmosphere; the airmass (no default here, so Enter asks again); the PWV
    prompts = answer(t.mp, "what", "y", "filter,bogus", "9", "1", "7", "lasilla", "paranal", "high", "", "1.2",
                     "wet", "")
    cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert built == [(["filter"], {"site": "paranal", "airmass": 1.2, "pwv": None})]
    assert [prompts.count(prompt) for prompt in dict.fromkeys(prompts)] == [2, 3, 3, 3, 2]
    out = t.capsys.readouterr().out
    assert out.count("  Valid answers: 1-2, roles such as published,optics, Enter = 1, 0/q/b = back.\n") == 2
    assert out.count("  Valid answers: 1-2, a site's name, Enter = 1, 0/q/b = back.\n") == 2
    # 0, q or b leaves the recipe list or the atmosphere list, and nothing is built
    for typed in [("y", back) for back in "0qb"] + [("y", "1", back) for back in "0qb"]:
        answer(t.mp, *typed)
        cli.filters._offer_composition(t.tmp / "Fac" / "Cam")
    assert len(built) == 1, "nothing more was built"


@row
def filter_combine_wizard_numbers_the_duplicate_band_choices_and_asks_again(t):
    for folder, wl in (("GAIA/GAIA", 1), ("Other/Cam", 2)):
        (t.tmp / folder).mkdir(parents=True)
        (t.tmp / folder / "G.dat").write_text(f"Wavelength,Transmission\n{wl},1\n")
    # the base dir, both sets, a name, the default facility and folder; "overwrite" was a word to type, and a
    # mistyped one failed only after "Proceed?"
    prompts = answer(t.mp, "", "1,2", "Both", "", "", "overwrit", "2", "maybe", "y")
    cli.run_filter_combine_flow(base_dir=str(t.tmp))
    out = t.capsys.readouterr().out
    assert ("If two sets have a band of the same name:\n"
            "  1) rename: keep both, the later curve under a new name  [Enter]\n"
            "  2) overwrite: the later curve replaces the earlier one\n"
            "  3) error: stop, and combine nothing\n"
            "  Valid answers: 1-3, Enter = 1, 0/q/b = back.\n") in out
    assert "  Conflicts : overwrite\n" in out and prompts.count("Proceed? [Y/n] ") == 2
    assert [p.name for p in (t.tmp / "Combined" / "Both").glob("*.dat")] == ["G.dat"]
    for back in "0qb":  # leaving the question combines nothing
        answer(t.mp, "", "1,2", "Left", "", "", back)
        cli.run_filter_combine_flow(base_dir=str(t.tmp))
        assert t.capsys.readouterr().out.endswith("Cancelled.\n") and not (t.tmp / "Combined" / "Left").exists()


@menu_row
def the_download_question_asks_again_after_an_answer_that_is_not_y_or_n(t):
    fetched = catalogue(t)
    prompts = answer(t.mp, "1", "1", "5", "", "n", "q")  # "5" used to download; Enter is the default, yes
    assert cli.run_filters_flow(str(t.tmp)) == 0
    assert fetched == ["Gaia/DR2"] and prompts.count("Download Gaia/DR2? [Y/n] ") == 2


@row
def rebuild_selection_asks_again_after_numbers_it_cannot_use(t):
    prompts = answer(t.mp, "x", "9", "", "0,1", "2,1")  # Enter marks no default here, so it asks again
    assert cli.grids._ask_rebuild_selection(["A", "B"]) == ["A", "B"]
    assert prompts == ["[1-2, several like 1,3-6, all, 0/q/b = back] > "] * 5
    assert t.capsys.readouterr().out.count("  Valid answers: 1-2, several like 1,3-6, all, 0/q/b = back.\n") == 4
    answer(t.mp, "ALL")
    assert cli.grids._ask_rebuild_selection(["A", "B"]) == ["A", "B"]
    answer(t.mp, "2")
    assert cli.grids._ask_rebuild_selection(["A", "B"]) == ["B"]
    (t.tmp / "A").mkdir()
    (t.tmp / "A" / "a.txt").write_text("1 1\n")
    for back in "0qb":  # Enter used to be the only way out
        answer(t.mp, back)
        assert cli.grids._ask_rebuild_selection(["A", "B"]) is None
        answer(t.mp, back)
        cli.run_rebuild_flow(base_dir=str(t.tmp))
        assert t.capsys.readouterr().out.endswith("Nothing selected.\n")


def _narrow(t, scenario):
    narrow_terminal(t)
    scenario(t)


def test_cli(rows):
    rows(SCENARIOS)
    rows(FILTERS_INFO, _filters_info)
    rows({f"{module}_help_prints_the_usage_and_exits_0": module for module in HELP}, _help)
    rows({f"{module}_a_bad_argument_prints_the_usage_and_exits_2": module for module in HELP}, _bad_argument)
    rows(MAINS, _in_its_folder_run)
    rows(MENUS, _narrow)
    rows(MENU_EXITS, _menu_survives_a_workflow_that_exits)
    rows({f"{name}_asks_again_after_a_bad_answer_takes_enter_as_its_default_and_ends_with_the_input": data
          for name, data in QUESTIONS.items()}, _question)
    rows(AVAILABILITY, _availability_lists)
    rows(AIRMASS, _airmass_defaults)
    rows(COMBINE_REFUSES, _combine_refuses)
    rows({f"listing_models_works_with_any_partial_install_{i.replace('-', '_')}": i for i in INSTALLS},
         _listing_models_works_with_any_partial_install)
    rows({f"an_ml_action_is_refused_when_chosen_if_it_needs_a_missing_package_{c}_{n}_{i.replace('-', '_')}":
          (c, n, lacking, i) for c, n, lacking in REFUSALS for i in INSTALLS},
         _an_ml_action_is_refused_when_chosen_if_it_needs_a_missing_package)
