"""The ``sed-tools`` command: the argument parser, the subcommand handlers, the menu and main().

The menu flows are in cli/grids.py (spectral grids, ML and tools) and cli/filters.py (filter sets).
"""

import argparse
import contextlib
import inspect
import io
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from requests import RequestException

from ..api import SED, Filters, photometry_table
from ..api.filters import _listing_failures
from ..component_sources import AUTOMATIC_BUILDERS, BUILDERS, get_builder
from ..config import config_info, set_data_dir, show_config
from ..cube.model import FILTER_DIR_DEFAULT, STELLAR_DIR_DEFAULT
from ..filters.manifest import ComponentError
from ..grids.units import FLUX_UNITS
from ..grids.pipeline import local_grids
from ..mesa_inlist import _line, _print_mesa_inlist, mesa_inlist_lines
from ..photometry import photometric_system
from ..terminal_plots import terminal_color_enabled
from ..ui_utils import _ansi, list_keys, ordered_range, refused_without, report_error, run_command
from .filters import (
    _UNSTATED, _availability_errors, _catalogue_entry, _print_filter_set, run_filter_combine_flow,
    run_filter_compose_flow, run_filter_info_flow, run_filters_flow,
)
from .grids import (
    _ask_import_flux_unit, _report_import_flux_unit, run_combine_flow, run_coverage_flow, run_grid_densifier_flow,
    run_import_flow, run_mesa_prepare_flow, run_ml_completer_flow, run_ml_generator_flow, run_rebuild_flow,
    run_spectra_flow,
)

logger = logging.getLogger(__name__)


def run_config_flow() -> None:
    show_config()
    print("\nEnter new data directory path, or press Enter (or q) to keep current:")
    raw = input("> ").strip()
    # q and b leave the setting alone, as in the pickers; a directory with that name is ./q
    if not raw or raw.lower() in ("q", "b"):
        return
    # set_data_dir handles the "move existing data?" prompt itself.
    set_data_dir(raw, interactive=True)
    print("Restart sed-tools for the change to take effect.")


#: The menu's sections, each a heading and its (command, label) entries, numbered from 1 in this order.
_MENU = (
    ("Filters", (("filters", "Download Filters (NJM / SVO)"),
                 ("filters_combine", "Combine filter sets"),
                 ("filter_info", "Filter set information"),
                 ("filter_compose", "Build a filter curve from its parts (filter, optics, camera, atmosphere)"))),
    ("Spectral grids", (("grids", "Download spectral grids (NJM / SVO / MSG / MAST)"),
                        ("rebuild", "Rebuild (lookup + HDF5 + flux cube)"),
                        ("combine", "Combine grids into omni grid"))),
    ("ML", (("ml_completer", "ML SED Completer (train/extend incomplete SEDs)"),
            ("ml_generator", "ML SED Generator (generate SEDs from parameters)"),
            ("grid_densifier", "Grid Densifier (fill coarse Teff gaps)"))),
    ("Tools", (("coverage", "Coverage (parameter-space summary + plot)"),
               ("import", "Import a local spectral grid"),
               ("mesa_prepare", "Prepare a spectral grid for MESA"),
               ("config", "Config (data directory)"))),
)


def menu() -> str:
    BOLD, DIM, CYAN, YELL, RED, RESET = _ansi(terminal_color_enabled("auto"),
                                              "bold", "dim", "cyan", "yellow", "red", "reset")
    print(BOLD + "=" * 50 + RESET)
    mapping = dict.fromkeys(("q", "Q", "quit", "QUIT", "Quit", "0"), "quit")
    number = 0
    for heading, entries in _MENU:
        print("\n" + YELL + f"-- {heading} ".ljust(50, "-") + RESET)
        for command, label in entries:
            number += 1
            mapping[str(number)] = command
            print(" " * (3 - len(str(number))) + f"{CYAN}{number}){RESET} {label}")
    print("\n" + DIM + "-" * 50 + RESET)
    print(f"  {RED}0/q){RESET} Quit")
    print(BOLD + "=" * 50 + RESET)
    return mapping.get(input(f"[{list_keys(number, leave='0/q = quit')}] > ").strip(), "")

# ------------ Command-line parser ------------

def _build_parser() -> argparse.ArgumentParser:
    """The ``sed-tools`` parser, subcommands in --help order; each subcommand's parser is its
    ``command_parser`` default, so its handler's usage errors show that subcommand's usage line."""
    parser = argparse.ArgumentParser(description="SED Tools — spectral grids and photometric filters")
    sub = parser.add_subparsers(dest="cmd", required=False)
    _add_grid_download_parser(sub)
    _add_filter_download_parsers(sub)
    _add_filter_catalogue_parsers(sub)
    _add_filter_component_parsers(sub)
    _add_grid_build_parsers(sub)
    _add_grid_tool_parsers(sub)
    _add_photometry_parser(sub)
    for command_parser in sub.choices.values():
        command_parser.set_defaults(command_parser=command_parser)
    return parser


def _add_base_option(parser, default, help: str) -> None:
    parser.add_argument("--base", default=str(default), help=help)


def _add_models_dir_option(parser) -> None:
    """--models-dir: without it the folder is <--base>/models (see _models_dir)."""
    parser.add_argument("--models-dir", default=None, help="Directory for trained ML models")


def _add_json_option(parser, what: str = "the result") -> None:
    parser.add_argument("--json", action="store_true",
                        help=f"Print {what} as JSON on stdout (NaN and infinities as null), and progress on stderr")


def _add_flux_unit_option(parser) -> None:
    parser.add_argument("--flux-unit", choices=list(FLUX_UNITS),
                        help="Flux unit of spectra whose headers do not declare one (otherwise sed-tools "
                             "asks in a terminal, and stops without one); spectra that declare theirs keep it")


def _airmass_arg(text):
    """argparse type: an airmass, or 'unstated' for an atmosphere published without one."""
    return _UNSTATED if text.strip().lower() == _UNSTATED else float(text)


def _value(read, expected: str):
    """An argparse ``type``: ``read(text)``, and for a value it refuses (ValueError) the usage error "'<text>' is
    not <expected>". Left to argparse, the error names the function: "invalid _airmass_arg value"."""
    def value(text):
        try:
            return read(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not {expected}") from None
    return value


def _add_filter_product_options(parser, *, components=None):
    """Keep filter fetch and composition options identical."""
    _add_base_option(parser, FILTER_DIR_DEFAULT, "Base filter directory")
    parser.add_argument("--components", default=components,
                        help="Roles separated by commas or '+': filter, optics, qe, published")
    parser.add_argument("--bands", nargs="+", help="Compose only these bands")
    parser.add_argument("--detector-type", choices=["energy", "photon"],
                        help="Label the product with this type without converting its curves, in a separate "
                             "+detector_<type> folder; to convert, use filters-detector --convert on the product")
    parser.add_argument("--airmass", type=_value(_airmass_arg, "a number or 'unstated'"),
                        help="Add the instrument's own-site atmosphere at this airmass ('unstated' for a "
                             "team atmosphere whose source gives none)")
    parser.add_argument("--pwv", type=float, help="Atmospheric precipitable water vapour (mm)")
    parser.add_argument("--atmosphere-site",
                        help="One of the instrument's own atmosphere sites (default: its default site)")
    parser.add_argument("--allow-heavy", action="store_true", help="Permit large original-source downloads")
    parser.add_argument("--allow-partial", action="store_true", help="Use zero outside component wavelength coverage")
    _add_json_option(parser, "the product's folder")


def _add_grid_download_parser(sub) -> None:
    sp = sub.add_parser("grids", aliases=["spectra"], help="Download and build spectral grids")
    sp.add_argument("--source",
                    choices=["njm", "svo", "msg", "mast", "all"],
                    default="all",
                    help="Which provider(s) to use. NJM mirror is checked first when available.")
    sp.add_argument("--grids", "--models", dest="models", nargs="*", default=None,
                    help="Spectral grid names to process, or 'all'")
    _add_base_option(sp, STELLAR_DIR_DEFAULT, "Output directory for spectral grids")
    sp.add_argument("--workers", type=int, default=5, help="Parallel workers")
    sp.add_argument("--no-cube", action="store_true", help="Skip flux cube build")
    _add_flux_unit_option(sp)
    cut = ("; every source keeps only the spectra within the cuts (MSG downloads its grid file whole first). "
           "Without any cut option an NJM download asks for cuts in a terminal and takes the full grid otherwise")
    sp.add_argument("--teff", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="Download only spectra with Teff in this range (K)" + cut)
    sp.add_argument("--logg", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="Download only spectra with log g in this range")
    sp.add_argument("--meta", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="Download only spectra with [M/H] in this range")
    sp.add_argument("--wavelength", nargs=2, type=float, metavar=("LOW", "HIGH"),
                    help="Keep only this wavelength range (Å)")


def _add_filter_download_parsers(sub) -> None:
    fp = sub.add_parser("filters", help="Download instrument passbands or browse interactively")
    fp.add_argument("target", nargs="?", help="Facility/Instrument; omit to browse")
    _add_filter_product_options(fp)

    fcp = sub.add_parser("filters-combine", help="Combine filter sets into one MESA-compatible instrument")
    fcp.add_argument("output", help="Output name or Facility/Instrument path for the combined filter set")
    fcp.add_argument("inputs", nargs="+", help="Filter-set directories or .dat files to combine")
    _add_base_option(fcp, FILTER_DIR_DEFAULT, "Base filter directory")
    fcp.add_argument("--facility", default=None, help="Output facility label (default: Combined)")
    fcp.add_argument("--instrument", default=None,
                     help="Output instrument folder name; an absolute output path ignores it")
    fcp.add_argument("--on-conflict", choices=["rename", "overwrite", "error"], default="rename",
                     help="How duplicate filter filenames are handled")
    _add_json_option(fcp, "the combined set's folder")

    fdp = sub.add_parser("filters-detector",
                         help="Tag filter files as photon- or energy-counting (DetectorType header), "
                              "or correct or convert their type in place")
    fdp.add_argument("path", nargs="?", default=str(FILTER_DIR_DEFAULT),
                     help="Filter root, instrument directory or single .dat file")
    fdp.add_argument("--facility", default=None,
                     help="SVO facility name when PATH is a single instrument directory or file")
    fdp.add_argument("--force", action="store_true",
                     help="Re-resolve files that are already tagged; a result never replaces a type "
                          "from a stronger source (original > inferred > svo > svo-curve-match > assumed)")
    fdp.add_argument("--dry-run", action="store_true", help="Report without modifying files")
    edit = fdp.add_mutually_exclusive_group()
    edit.add_argument("--correct", choices=["energy", "photon"],
                      help="Relabel the curves at PATH as this type, in place; the numbers are unchanged")
    edit.add_argument("--convert", choices=["energy", "photon"],
                      help="Convert the curves at PATH to this type, in place: T_E = T_P*lambda or "
                           "T_P = T_E/lambda, rescaled to the same peak")
    fdp.add_argument("--bands", nargs="+", help="With --correct or --convert: only these bands of the set")
    _add_json_option(fdp, "a row per file")


def _add_filter_catalogue_parsers(sub) -> None:
    fip = sub.add_parser("filters-info",
                         help="Show what a filter set contains and which components can be requested")
    fip.add_argument("target", help="Facility/Instrument, e.g. SLOAN/SDSS")
    _add_base_option(fip, FILTER_DIR_DEFAULT, "Base filter directory")

    fip.add_argument("--offline", action="store_true", help="Inspect local data without contacting sources")
    _add_json_option(fip, "the availability and NJM's catalogue entry")

    vp = sub.add_parser("vega", help="Download NJM's Vega spectrum, which MESA colors needs for Vega magnitudes")
    vp.add_argument("--out", default=None, metavar="DIR",
                    help="Folder to write vega_flam.csv to (default: vega/ in the data directory)")
    _add_json_option(vp, "the spectrum's path")


def _add_filter_component_parsers(sub) -> None:
    fcop = sub.add_parser("filters-compose", help="Compose optical-path components")
    fcop.add_argument("target", help="Facility/Instrument or installed instrument directory")
    _add_filter_product_options(fcop, components="filter")

    finv = sub.add_parser("filters-inventory", help="Inventory all SVO, NJM, local and registered instruments")
    _add_base_option(finv, FILTER_DIR_DEFAULT, "Base filter directory")
    finv.add_argument("--facility", help="Limit discovery to this facility")
    finv.add_argument("--offline", action="store_true", help="List local and registered instruments only")
    _add_json_option(finv, "the inventory and the source errors")

    fbp = sub.add_parser("filters-build-components",
                         help="(Mirror curation) populate components/atmospheres from a published source")
    fbp.add_argument("source", help=f"Component source: {', '.join(sorted(BUILDERS))}; or 'all' for "
                                    f"those that need no input ({', '.join(AUTOMATIC_BUILDERS)})")
    _add_base_option(fbp, FILTER_DIR_DEFAULT, "Base filter directory")
    fbp.add_argument("--raw", default=None, help="Raw input directory (source specific)")
    fbp.add_argument("--instrument", help="Instrument to build, for a source that holds several "
                                          "(e.g. tabular, surveys, space); a source that needs one says so")
    fbp.add_argument("--sites", nargs="+", default=None, help="SkyCalc or team atmosphere sites")
    fbp.add_argument("--archive", default=None,
                     help="Keep every raw download here with its URL, time and SHA-256 (skycalc, team_atmospheres)")
    fbp.add_argument("--airmass", nargs="+", type=float, default=None, help="SkyCalc airmass grid")
    fbp.add_argument("--pwv", nargs="+", type=float, default=None, help="SkyCalc PWV grid (mm)")


def _add_grid_build_parsers(sub) -> None:
    rp = sub.add_parser("rebuild", help="Rebuild lookup table + HDF5 + flux cube")
    _add_base_option(rp, STELLAR_DIR_DEFAULT, "Base spectral grid dir")
    rp.add_argument("--grids", "--models", dest="models", nargs="*", default=None,
                    help="Names of local spectral grids to rebuild")
    rp.add_argument("--no-h5", action="store_true", help="Skip HDF5 bundle")
    rp.add_argument("--no-cube", action="store_true", help="Skip flux cube")
    _add_flux_unit_option(rp)

    cp = sub.add_parser("combine", help="Combine multiple grids into omni grid")
    _add_base_option(cp, STELLAR_DIR_DEFAULT, "Base spectral grid directory")
    cp.add_argument("--output", default="combined_models", help="Name for the combined spectral grid")
    cp.add_argument("--non-interactive", action="store_true",
                    help="Combine without prompting: the --grids given, else every local spectral grid "
                         "except earlier combined ones")
    cp.add_argument("--grids", "--models", dest="models", nargs="+", default=None,
                    help="Names of the local spectral grids to combine (no prompts)")

    mp = sub.add_parser("ml_completer", help="Train/use ML SED completer")
    _add_base_option(mp, STELLAR_DIR_DEFAULT, "Base spectral grid directory")
    _add_models_dir_option(mp)

    gp = sub.add_parser("ml_generator", help="Train/use ML SED generator")
    _add_base_option(gp, STELLAR_DIR_DEFAULT, "Base spectral grid directory")
    _add_models_dir_option(gp)
    gp.add_argument("--auto", action="store_true", help="Run optimized auto-training with hyperparameter search")
    gp.add_argument("--library", help="Library path for auto-training")
    gp.add_argument("--output", help="Output directory for auto-training (default: "
                                         "sed_generator_<library folder name> in the models directory)")
    gp.add_argument("--trials", type=int, default=None,
                    help="With --auto: number of hyperparameter search trials (default 20)")
    gp.add_argument("--epochs", type=int, default=None,
                    help="With --auto: maximum epochs of the final training (default 100)")

    p_densify = sub.add_parser("densify", help="Fill coarse Teff gaps in a flux_cube.bin")
    p_densify.add_argument("--flux-cube", required=True, help="The flux_cube.bin to densify")
    p_densify.add_argument("--output", required=True, help="Where to write the densified flux cube")
    p_densify.add_argument("--teff-spacing", type=float, default=1000.0, help="Target Teff spacing in K")
    p_densify.add_argument("--ml-model", default=None,
                           help="Trained ML generator for gaps inside the grid's Teff range")


def _add_grid_tool_parsers(sub) -> None:
    pp = sub.add_parser("mesa_prepare", help="Export a spectral grid variant as a clean MESA-ready folder")
    _add_base_option(pp, STELLAR_DIR_DEFAULT, "Base spectral grid directory")
    pp.add_argument("--grid", "--model", dest="model", default=None,
                    help="Spectral grid name (e.g. Kurucz2003all); prompted if omitted")
    pp.add_argument("--variant", default=None,
                    help="The variant's subgrid folder name, as variants_index.csv lists it (e.g. "
                         "Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s); prompted if omitted")
    pp.add_argument("--output", default=None, help="Output directory for the exported variant; prompted if omitted")

    mpp = sub.add_parser("mesa-path", help="Print the MESA colors inlist line(s) for a local spectral grid, "
                                           "filter set or Vega spectrum")
    mpp.add_argument("path", help="The grid's folder (e.g. ~/.sed_tools/data/stellar_models/Kurucz2003all) or the "
                                  "filter set's (e.g. ~/.sed_tools/data/filters/Generic/Johnson), or the Vega "
                                  "spectrum file (e.g. ~/.sed_tools/data/vega/vega_flam.csv)")
    _add_json_option(mpp, "the line(s)")

    cfg_p = sub.add_parser("config", help="Show or set the data directory")
    cfg_p.add_argument("--set", metavar="PATH", default=None, help="Set data directory to PATH")
    cfg_p.add_argument("--move", action="store_true", help="With --set: move existing data to the new path")
    _add_json_option(cfg_p, "the directories")

    covp = sub.add_parser("coverage", help="Report parameter-space coverage of a local grid")
    _add_base_option(covp, STELLAR_DIR_DEFAULT, "Base spectral grid dir")
    covp.add_argument("--grids", "--models", dest="models", nargs="*", default=None,
                      help="Spectral grid folder name(s); default: every local grid")
    covp.add_argument("--no-plot", action="store_true", help="Skip the coverage plot")
    covp.add_argument("--out", default=None, help="Output path for the plot PNG (single spectral grid only)")
    covp.add_argument("--filters", nargs="+", default=None, metavar="FILTERS",
                      help="Filter curves or instrument folders (e.g. JWST/MIRI) to check the grid's wavelengths "
                           "against; exits 1 if the grid does not sample one of the bands")
    _add_json_option(covp, "each grid's summary")

    imp = sub.add_parser("import", help="Ingest a local grid of .txt spectra into the pipeline")
    imp.add_argument("--path", required=True, help="Directory of .txt spectra (or a single .txt file)")
    imp.add_argument("--name", default=None, help="Spectral grid name (default: source folder name)")
    _add_base_option(imp, STELLAR_DIR_DEFAULT, "Base spectral grid dir")
    imp.add_argument("--move", action="store_true", help="Move files instead of copying")
    imp.add_argument("--no-h5", action="store_true", help="Skip HDF5 bundle")
    imp.add_argument("--no-cube", action="store_true", help="Skip flux cube")
    imp.add_argument("--dry-run", action="store_true",
                     help="Report parseable headers and whether the flux unit is declared, without importing")
    _add_flux_unit_option(imp)
    _add_json_option(imp, "the summary")


def _add_photometry_parser(sub) -> None:
    php = sub.add_parser("photometry", help="Synthetic magnitudes for a table of stars (sed_tools.photometry_table)")
    php.add_argument("stars", help="CSV file, one row per star: teff, logg, metallicity, a column per extra axis of a "
                                   "split grid, optionally radius (Rsun) and distance (pc); other columns are kept")
    php.add_argument("--grid", required=True, help="Local spectral grid: its name (or <grid>/<variant>) or folder")
    php.add_argument("--filters", nargs="+", required=True,
                     help="Filter sets (e.g. GAIA, Generic/Johnson), band names or curve files")
    php.add_argument("--system", nargs="+", default=["AB"], choices=("AB", "ST", "Vega"),
                     type=_value(photometric_system, "a photometric system: choose from AB, ST, Vega"),
                     help="Photometric system(s), case ignored; a column per band and system, <band>_<system> "
                          "(default: AB)")
    php.add_argument("--vega-sed", default=None,
                     help="Vega spectrum for Vega magnitudes; it wins over the zero points the curves state")
    _add_base_option(php, STELLAR_DIR_DEFAULT, "Base spectral grid directory")
    php.add_argument("--filter-base", default=str(FILTER_DIR_DEFAULT), help="Base filter directory")
    php.add_argument("--no-fill-gaps", action="store_true",
                     help="Stop with an error for a star outside the grid, instead of taking the grid's edge")
    _add_json_option(php, "a record per star")


# ------------ Command handlers ------------
# Each takes the parsed arguments and its subcommand's parser (for .error)
# and returns the process exit status: 0 done, 1 failed, 2 usage error.
# With --json, main() sends what a handler prints to stderr; _print_json writes the result to stdout.

def _print_json(args, result) -> None:
    """With --json, ``result`` as JSON on the real stdout: NaN and infinities as null, numpy values as numbers,
    anything else (a path) as text."""
    if args.json:
        text = json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(json.dumps(json.loads(text, parse_constant=lambda _: None), indent=2), file=args.stdout)


def _range(values) -> Optional[Tuple[float, float]]:
    """A ``--NAME LOW HIGH`` cut as ``(low, high)``, or None when not given; reversed, ValueError."""
    return None if values is None else ordered_range(*values)


def _cmd_grids(args, parser):
    if args.models is None and isinstance(sys.stdin, _NoTerminal):  # before the sources are asked and listed
        raise NoAnswer("it asked a question with no terminal attached to answer it: which spectral grids to "
                       "download. Name them with --grids NAME ... (or --grids all), or run it in a terminal")
    run_spectra_flow(source=args.source, base_dir=args.base, models=args.models, workers=args.workers,
                     build_flux_cube=not args.no_cube, flux_unit=args.flux_unit,
                     teff_range=_range(args.teff), logg_range=_range(args.logg), meta_range=_range(args.meta),
                     wl_range=_range(args.wavelength))
    return 0


def _atmosphere_request(args) -> Optional[Dict]:
    """The ``atmosphere`` argument of Filters.fetch/compose, from --airmass, --pwv and --atmosphere-site."""
    if args.airmass is None:
        return None
    atmosphere = {"airmass": None if args.airmass == _UNSTATED else args.airmass, "pwv": args.pwv}
    if args.atmosphere_site:
        atmosphere["site"] = args.atmosphere_site
    return atmosphere


def _cmd_filters(args, parser):
    """``filters`` and ``filters-compose``: download (or browse) an instrument, optionally composing it."""
    if not args.target:
        return run_filters_flow(base_dir=args.base)
    options = dict(filter_root=args.base, components=args.components, atmosphere=_atmosphere_request(args),
                   bands=args.bands, detector_type=args.detector_type,
                   allow_heavy=args.allow_heavy, allow_partial=args.allow_partial)
    try:
        if args.cmd == "filters-compose":
            path = Filters.compose(args.target, **options)
        else:
            facility, instrument = args.target.strip("/").split("/")
            path = Filters.fetch(facility, instrument, **options)
            print(path)
    except (ComponentError, RequestException, OSError, RuntimeError) as exc:
        print(f"[filters] {exc}")
        return 1
    _print_json(args, {"path": path})
    return 0


def _cmd_filters_combine(args, parser):
    from ..filters.combine import combine_filter_sets

    out = combine_filter_sets(args.output, args.inputs, filter_root=args.base, facility=args.facility,
                              instrument=args.instrument, on_conflict=args.on_conflict)
    print(f"[filters] Combined filter set written to {out}")
    _print_mesa_inlist(out)
    _print_json(args, {"path": out})
    return 0


def _cmd_filters_detector(args, parser):
    if args.correct or args.convert:
        if args.dry_run:  # they edit in place: ignoring --dry-run would write what it was asked not to
            parser.error("--correct and --convert edit the files in place; they take no --dry-run")
        edit = Filters.convert_detector_type if args.convert else Filters.correct_detector_type
        rows = edit(args.path, args.convert or args.correct, bands=args.bands)
        print(f"\n[filters] {len(rows)} files, {sum(r['changed'] for r in rows)} changed")
        _print_json(args, rows)
        return 0
    # Each file is printed as it is tagged, so on failure main() has only the error left to say.
    rows = Filters.tag_detector_types(args.path, facility=args.facility, force=args.force, dry_run=args.dry_run)
    counts = Counter((r["detector_type"], r["source"]) for r in rows)
    changed = sum(r["changed"] for r in rows)
    migrated = sum(r["migrated"] for r in rows)
    verb, moved = ("would change", "would move") if args.dry_run else ("changed", "moved")
    print(f"\n[filters] {len(rows)} files, {changed} {verb}, {migrated} {moved} 0.3.0 '#' metadata to the column row")
    for (dtype, source), n in sorted(counts.items()):
        print(f"  {dtype:6s} [{source}]: {n}")
    kept = [r for r in rows if r["kept"]]
    if kept:
        differ = sum(r["resolved_type"] != r["detector_type"] for r in kept)
        print(f"[filters] {len(kept)} kept their DetectorType: the new resolution does not outrank "
              f"their DetectorTypeSource and was not written ({differ} of them resolve to the other type)")
        for r in kept:
            print(f"  {r['path']}: {r['note']}")
    _print_json(args, rows)
    return 0


def _cmd_filters_info(args, parser):
    facility, instrument = args.target.strip("/").split("/")
    info = Filters.available(facility, instrument, filter_root=args.base, include_remote=not args.offline)
    catalogue = _catalogue_entry(facility, instrument, args.base, offline=args.offline)
    if args.json:
        _print_json(args, dict(info, catalogue=catalogue))
    else:
        _print_filter_set(f"{facility}/{instrument}", info, catalogue)
    # NJM's catalogue (description, licence, band properties) is an extra: without it the
    # availability report still stands, so only an incomplete availability report fails.
    return 1 if _availability_errors(info) else 0


def _cmd_vega(args, parser):
    path = Filters.fetch_vega(args.out)
    print(f"[vega] Wrote {path}\n  MESA colors inlist: {_line('vega_sed', path)}")
    _print_json(args, {"path": path})
    return 0


def _cmd_filters_inventory(args, parser):
    result = Filters.inventory(filter_root=args.base, include_remote=not args.offline, facility=args.facility)
    failures = _listing_failures(result["errors"])  # NJM down leaves the listing complete; it is warned once
    if args.json:
        _print_json(args, result)
    else:
        for row in result["instruments"]:
            status = row["component_availability"]["status"]
            print(f"{row['facility']}/{row['instrument']}: {status} [{', '.join(row['sources'])}]")
        for error in failures:
            print(f"[filters] {error}")
    return 1 if failures else 0


def _cmd_filters_build_components(args, parser):
    options = (("raw", "--raw", args.raw), ("instrument", "--instrument", args.instrument),
               ("sites", "--sites", args.sites), ("airmasses", "--airmass", args.airmass),
               ("pwvs", "--pwv", args.pwv), ("archive_dir", "--archive", args.archive))
    kwargs = {key: value for key, _, value in options if value}
    if args.source != "all":
        builder = get_builder(args.source)
        parameters = inspect.signature(builder).parameters
        needed = [option for key, option, _ in options
                  if key not in kwargs and key in parameters and parameters[key].default is inspect.Parameter.empty]
        if needed:  # the source says what it needs, as --instrument's help promises
            parser.error(f"{args.source} needs {' and '.join(needed)}")
        _or_defaults({key: value for key, _, value in options if key in parameters},
                     {key: f"no {option}" if parameters[key].default is None else f"{option} {parameters[key].default}"
                      for key, option, _ in options if key in parameters})
        print(f"[filters] Built {builder(args.base, **kwargs)}")
        return 0
    if kwargs:
        parser.error("'all' runs every builder with its own defaults; give --raw, --instrument, --sites, "
                     "--airmass, --pwv or --archive with one named source")
    return _build_all_component_sources(args.base)


def _build_all_component_sources(base: str) -> int:
    """Run every automatic builder with its own defaults; report each failure and return 1 if any failed."""
    failed = []
    for name in AUTOMATIC_BUILDERS:
        print(f"[filters] === {name} ===")
        try:
            get_builder(name)(base)
        except (ValueError, RequestException, OSError, RuntimeError) as exc:
            failed.append(f"{name}: {exc}")
    return _failure_status("filters", failed)


def _or_defaults(given: Dict[str, object], defaults: Dict[str, str]) -> Dict[str, object]:
    """The options of ``given`` (keyword: value) that pass on a value: not those left out (None), and not those
    given as 0 or empty, which take their default. A given value is never replaced without a word: one line on
    stderr names each default taken, ``using defaults: 20 trials, 100 epochs`` (Niall, 10 Dec 2026)."""
    replaced = [defaults[key] for key, value in given.items() if value is not None and not value]
    if replaced:
        print("using defaults: " + ", ".join(replaced), file=sys.stderr)
    return {key: value for key, value in given.items() if value}


def _failure_status(tag: str, failed: List[str]) -> int:
    """Print ``[tag] FAILED <line>`` for each failure; the exit status, 1 if there were any."""
    for line in failed:
        print(f"[{tag}] FAILED {line}")
    return 1 if failed else 0


def _cmd_rebuild(args, parser):
    run_rebuild_flow(base_dir=args.base, models=args.models, rebuild_h5=not args.no_h5,
                     rebuild_flux_cube=not args.no_cube, flux_unit=args.flux_unit)
    return 0


def _cmd_combine(args, parser):
    run_combine_flow(base_dir=args.base, output_name=args.output,
                     interactive=not (args.non_interactive or args.models), models=args.models)
    return 0


def _models_dir(base, given=None) -> str:
    """The folder the ML menus keep trained models in: ``given`` (--models-dir) as it is, else ``<base>/models``,
    where SED.ml_completer() and SED.ml_generator() keep them. Up to 0.6.0 the default was ./models, so models
    left there are pointed out, unless ./models is that folder (the command was started in the grid folder)."""
    if given is not None:
        return given
    in_use = os.path.join(base, "models")
    if Path("models").resolve() != Path(in_use).resolve() and any(Path("models").glob("*/config.json")):
        print(f"{Path('models').resolve()} also holds trained models (SED_Tools 0.6.0 and earlier kept them in the "
              "folder it was run in): use them with --models-dir models")
    return in_use


#: What does each ML menu's tasks without a terminal: the Python interface, as docs/ml.md names it.
_ML_FROM_PYTHON = {
    "ml_completer": ("from sed_tools.api import SED",
                     "SED.ml_completer().train(...) trains a model, .load(...) opens a saved one and .extend(...) "
                     "extends a grid's spectra", "ML SED Completer"),
    "ml_generator": ("from sed_tools.api import SED, MLGenerator",
                     "SED.ml_generator().train(...) trains a model, .load(...) opens a saved one, .generate(...) and "
                     ".generate_with_outputs(...) make a spectrum and MLGenerator.list_models() lists the saved "
                     "models", "ML SED Generator"),
}


def _ml_menu(command: str, flow, args) -> int:
    """An ML menu. Its questions have no options, so without a terminal the stop (NoAnswer, exit 2) names the two
    ways that do its tasks: the Python interface and the sed-tools menu (Nill, 9 Dec 2026)."""
    try:
        return flow(base_dir=args.base, models_dir=_models_dir(args.base, args.models_dir)) or 0
    except NoAnswer:
        imports, python, entry = _ML_FROM_PYTHON[command]
        raise NoAnswer("it asks questions that no option answers, and no terminal is attached to answer them. "
                       f"Use the Python interface ({imports}): {python}. Or run sed-tools with no command, "
                       f"which opens the interactive menu, and choose {entry}") from None


def _cmd_ml_completer(args, parser):
    return _ml_menu("ml_completer", run_ml_completer_flow, args)


def _cmd_ml_generator(args, parser):
    if not args.auto:
        return _ml_menu("ml_generator", run_ml_generator_flow, args)
    if refused_without("torch", "sklearn", "optuna"):
        return 1
    from ..ml.generator import default_model_path
    from ..ml.tuning import AutoTrainer
    default = inspect.signature(AutoTrainer.train_best).parameters
    limits = _or_defaults({"n_trials": args.trials, "epochs": args.epochs},
                          {"n_trials": f"{default['n_trials'].default} trials",
                           "epochs": f"{default['epochs'].default} epochs"})
    output = args.output
    if output is None:  # as the menu's "Train new generator" names it, in the folder the menus keep models in
        output = default_model_path(_models_dir(args.base, args.models_dir), args.library)
    AutoTrainer().train_best(library_path=args.library, output_path=output, **limits)
    print(f"Generator saved to: {Path(output).resolve()}")
    return 0


def _cmd_densify(args, parser):
    """densify_grid fills each Teff gap with --ml-model inside the source grid's Teff range, and
    with a blackbody scaled to the nearest real spectrum otherwise."""
    from ..cube.densify import densify_grid

    densify_grid(src=args.flux_cube, dst=args.output, teff_spacing=args.teff_spacing, ml_model=args.ml_model)
    return 0


def _cmd_mesa_prepare(args, parser):
    run_mesa_prepare_flow(base_dir=args.base, model=args.model, output=args.output, variant=args.variant)
    return 0


def _cmd_mesa_path(args, parser):
    lines = mesa_inlist_lines(args.path)  # a folder MESA cannot read: ValueError, so exit status 1 and the reason
    _print_mesa_inlist(args.path, every=True)
    _print_json(args, {"path": args.path, "inlist_lines": lines})
    return 0


def _cmd_config(args, parser):
    if args.set:
        set_data_dir(args.set, move=args.move or None)
    else:
        show_config()
    _print_json(args, config_info())
    return 0


def _cmd_coverage(args, parser):
    names = args.models or local_grids(args.base)
    if not names:
        print(f"No local grids found under {args.base}")
        return 1
    failed, summaries = [], []
    for nm in names:
        try:
            summary = SED.coverage(nm, model_root=args.base, plot=not args.no_plot,
                                   out_path=args.out if len(names) == 1 else None, filters=args.filters)
        except (ValueError, OSError, RuntimeError) as exc:
            failed.append(f"{nm}: {exc}")
            continue
        summaries.append({key: value for key, value in summary.items() if not key.startswith("_")})
        if summary.get("bands_not_sampled"):
            failed.append(f"{nm}: does not sample {len(summary['bands_not_sampled'])} band(s): "
                          + ", ".join(summary["bands_not_sampled"]))
    _print_json(args, {"grids": summaries, "errors": failed})
    return _failure_status("coverage", failed)


def _cmd_import(args, parser):
    flux_unit = None if args.dry_run else _ask_import_flux_unit(args.path, args.name, args.flux_unit)
    result = SED.import_grid(args.path, name=args.name, model_root=args.base, move=args.move,
                             build_h5=not args.no_h5, build_cube=not args.no_cube, dry_run=args.dry_run,
                             flux_unit=flux_unit)
    if args.dry_run:
        _report_import_flux_unit(args.path, args.name, args.flux_unit)
    elif not args.no_cube:
        _print_mesa_inlist(result["dest"])
    _print_json(args, result)
    return 0


def _cmd_photometry(args, parser):
    table = photometry_table(pd.read_csv(args.stars), args.grid, args.filters, args.system, model_root=args.base,
                             filter_root=args.filter_base, vega_spectrum=args.vega_sed,
                             fill_gaps=not args.no_fill_gaps)
    if args.json:
        _print_json(args, table.to_dict("records"))
    else:
        table.to_csv(sys.stdout, index=False)
    return 0


_COMMANDS = {
    "grids": _cmd_grids,
    "spectra": _cmd_grids,
    "filters": _cmd_filters,
    "filters-compose": _cmd_filters,
    "filters-combine": _cmd_filters_combine,
    "filters-detector": _cmd_filters_detector,
    "filters-info": _cmd_filters_info,
    "filters-inventory": _cmd_filters_inventory,
    "vega": _cmd_vega,
    "filters-build-components": _cmd_filters_build_components,
    "rebuild": _cmd_rebuild,
    "combine": _cmd_combine,
    "ml_completer": _cmd_ml_completer,
    "ml_generator": _cmd_ml_generator,
    "densify": _cmd_densify,
    "mesa_prepare": _cmd_mesa_prepare,
    "mesa-path": _cmd_mesa_path,
    "config": _cmd_config,
    "coverage": _cmd_coverage,
    "import": _cmd_import,
    "photometry": _cmd_photometry,
}


# ------------ Interactive mode ------------

def _print_banner() -> None:
    """The three-line logo in red, green and blue, with the package version beside its bottom line."""
    from .. import __version__
    use_color = terminal_color_enabled("auto")
    BOLD, RESET = _ansi(use_color, "bold", "reset")
    banner = ("▄▖▄▖▄   ▄▖    ▜   ",
              "▚ ▙▖▌▌  ▐ ▛▌▛▌▐ ▛▘",
              "▄▌▙▖▙▘▄▖▐ ▙▌▙▌▐▖▄▌")
    print()
    print("\n" + BOLD + "=" * 50 + RESET)
    beside = ("", "", f"  {BOLD}v{__version__}{RESET}")  # bold, no colour; plain text when colour is off
    for line, color, right in zip(banner, _ansi(use_color, "red", "green", "blue"), beside):
        print(f"{BOLD}{color}{line}{RESET}{right}")


def _run_menu() -> int:
    """Run the workflows chosen from the menu until the user quits; 1 if any failed (each says why), else 0."""
    _print_banner()
    flows = {
        "grids": lambda: run_spectra_flow(source="all"),
        "filters": run_filters_flow,
        "filters_combine": run_filter_combine_flow,
        "filter_info": run_filter_info_flow,
        "filter_compose": run_filter_compose_flow,
        "rebuild": run_rebuild_flow,
        "combine": run_combine_flow,
        "ml_completer": lambda: run_ml_completer_flow(models_dir=_models_dir(STELLAR_DIR_DEFAULT)),
        "ml_generator": lambda: run_ml_generator_flow(models_dir=_models_dir(STELLAR_DIR_DEFAULT)),
        "grid_densifier": lambda: run_grid_densifier_flow(models_dir=_models_dir(STELLAR_DIR_DEFAULT)),
        "mesa_prepare": run_mesa_prepare_flow,
        "config": run_config_flow,
        "coverage": run_coverage_flow,
        "import": run_import_flow,
    }
    failed = False
    while True:
        try:
            choice = menu()
        except (EOFError, KeyboardInterrupt):  # input closed, or Ctrl-C at the menu: quit
            print()
            return int(failed)
        if choice == "quit":
            return int(failed)
        if choice not in flows:
            print("Unknown option: enter a number from the menu, or q to quit.")
            continue
        if not _run_menu_flow(flows[choice]):
            failed = True


def _run_menu_flow(flow) -> bool:
    """Run one menu workflow; say why if it fails (report_error: one line, whatever the error), and return whether
    it succeeded. Only the workflow ends: the menu goes on."""
    try:
        status = flow()
    except KeyboardInterrupt:
        print("\nInterrupted; back to the menu.")
        return True
    except SystemExit as exc:  # mesa_prepare stops with SystemExit(message)
        if exc.code in (None, 0):
            return True
        print(exc.code if isinstance(exc.code, str) else f"Stopped with status {exc.code}.", file=sys.stderr)
        return False
    except Exception as exc:
        report_error(exc)
        return False
    return status in (None, 0)


# ------------ Main CLI ------------

class NoAnswer(EOFError):
    """A subcommand asked a question with no terminal attached to answer it."""


class _NoTerminal(io.StringIO):
    """A subcommand's stdin without a terminal: input() raises NoAnswer at once instead of waiting."""

    def readline(self, *args):
        raise NoAnswer("it asked a question with no terminal attached to answer it; give the answer as an option "
                       "(see --help), or run it in a terminal")


@contextlib.contextmanager
def _unattended(args):
    """Run a subcommand as a pipeline runs it: without a terminal, a question fails at once (NoAnswer, exit 2);
    with --json, what it prints goes to stderr and ``args.stdout`` is the real stdout, for the result."""
    stdin, args.stdout = sys.stdin, sys.stdout
    if stdin is None or not stdin.isatty():  # closed (a shell's <&-) or not a terminal
        sys.stdin = _NoTerminal()
    try:
        with contextlib.redirect_stdout(sys.stderr if getattr(args, "json", False) else sys.stdout):
            yield
    finally:
        sys.stdin = stdin


def main():
    parser = _build_parser()
    args = parser.parse_args()

    def command():
        try:
            if args.cmd is None:
                return _run_menu()
            with _unattended(args):
                return _COMMANDS[args.cmd](args, args.command_parser)
        except NoAnswer as exc:
            print(f"sed-tools {args.cmd}: error: {exc}", file=sys.stderr)
            return 2

    return run_command(command)
