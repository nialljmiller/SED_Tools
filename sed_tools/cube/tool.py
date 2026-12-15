"""The flux cube tool (python -m sed_tools.cube.tool --flux-cube PATH): it prompts for what is missing,
evaluates the SED, its bolometric magnitude and its AB or Vega magnitude in every filter it finds under filters/
(or --filters), and saves a plot to plots/.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from . import model as _model
from .fileio import is_all_axes
from .fluxcube import FluxCube
from ..photometry import (
    FILTER_EXTENSIONS, PC_TO_M, RSUN_TO_M, FilterCurve, Spectrum, _band_magnitude, _warn_outside_sed,
    bolometric_magnitude, load_filter_curve, load_spectrum,
)

from ..ui_utils import ask, ask_choice, ask_yes, menu_choice, numbered, run_command

logger = logging.getLogger(__name__)

def _unattended() -> bool:
    """Without a terminal the tool runs unattended: a question that has a default is not asked and takes it."""
    return not sys.stdin.isatty()


def prompt_scale_choice() -> bool:
    return not _unattended() and ask_yes("\nScale flux for distance (apparent magnitudes)? [y/N]: ")

#: Metres in each unit a distance and a radius may be typed in, under the unit's usual spelling (any case is
#: taken); the first of each is the unit of a bare number. IAU values: the astronomical unit and the Julian light
#: year, and the nominal equatorial radii of Jupiter and Earth.
DISTANCE_UNITS = {"pc": PC_TO_M, "kpc": 1e3 * PC_TO_M, "Mpc": 1e6 * PC_TO_M, "ly": 9.4607304725808e15,
                  "AU": 1.495978707e11, "km": 1e3, "m": 1.0, "cm": 1e-2}
RADIUS_UNITS = {"Rsun": RSUN_TO_M, "Rjup": 7.1492e7, "Rearth": 6.3781e6, "km": 1e3, "m": 1.0, "cm": 1e-2}


def _prompt_length(what: str, units: Dict[str, float], **also: float) -> float:
    """The *what* typed, a number with one of *units* after it (the first when none is typed), in metres; *also*
    are further spellings. A unit that is not listed is not read as metres: the question is asked again."""
    names = list(units)
    metres = {**{name.lower(): factor for name, factor in units.items()}, **also}

    def read(raw):
        value, unit = (raw.split() + [names[0]])[:2]
        return float(value) * metres[unit.lower()]

    return ask(f"Enter {what} (units: {', '.join(names)}; default {names[0]}): ", read,
               f"Enter a number, then {', '.join(names[:-1])} or {names[-1]} (no unit: {names[0]}).")

def prompt_distance_m() -> float:
    return _prompt_length("distance", DISTANCE_UNITS)

def prompt_radius_m() -> float:
    return _prompt_length("stellar radius", RADIUS_UNITS, **{"r☉": RSUN_TO_M, "r_sun": RSUN_TO_M})


def plot_sed(
    wavelength: np.ndarray,
    flux: np.ndarray,
    filters: Dict[str, FilterCurve] | None = None,
    out_path: str | None = None,
    *,
    xlim: tuple[float, float] | None = None,   # manual override
    clip: str = "auto",                        # "auto" | "flux" | "filters" | "none"
    rel_cutoff: float = 1e-4,                  # keep λ where flux > rel_cutoff * peak
    margin_frac: float = 0.03,                 # pad the chosen window by this fraction
) -> None:
    """Plot the interpolated SED and optional filter curves, with sane x-limits."""
    plt.figure(figsize=(10, 6))
    plt.plot(wavelength, flux, label="Interpolated SED", color="C0")

    peak = np.nanmax(flux) if flux.size else 1.0

    if filters:
        for name, curve in filters.items():
            if curve.transmission.size == 0:
                continue
            scale = np.max(curve.transmission)
            scaled = curve.transmission / scale * peak if scale and scale > 0 else curve.transmission
            plt.plot(curve.wavelength, scaled, label=f"Filter {name}")

    if xlim is None and clip != "none":
        candidates: list[tuple[float, float]] = []

        if clip in ("auto", "flux") and flux.size:
            mask = np.isfinite(flux) & (flux > rel_cutoff * peak)
            if np.any(mask):
                candidates.append((np.nanmin(wavelength[mask]), np.nanmax(wavelength[mask])))

        if clip in ("auto", "filters") and filters:
            f_los = [np.min(fc.wavelength) for fc in filters.values() if fc.wavelength.size]
            f_his = [np.max(fc.wavelength) for fc in filters.values() if fc.wavelength.size]
            if f_los and f_his:
                candidates.append((min(f_los), max(f_his)))

        if candidates:
            lo = min(c[0] for c in candidates)
            hi = max(c[1] for c in candidates)
            span = hi - lo if hi > lo else 1.0
            plt.xlim(lo - span * margin_frac, hi + span * margin_frac)

    if xlim is not None:
        plt.xlim(*xlim)

    plt.xlabel("Wavelength")
    plt.ylabel("Flux")
    plt.title("Interpolated Spectral Energy Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if out_path:
        ensure_dir(os.path.dirname(out_path))
        plt.savefig(out_path, dpi=150)
    else:
        plt.show()
    plt.close()


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def save_sed(path: str, wavelength: np.ndarray, flux: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path))
    np.savetxt(path, np.column_stack((wavelength, flux)), header="wavelength flux")


def prompt_for_parameter(name: str, units: str, grid: np.ndarray, provided: float | None) -> float:
    """Return the requested parameter, prompting if ``provided`` is ``None``."""
    if provided is not None:
        return provided
    lower, upper = float(np.min(grid)), float(np.max(grid))
    return ask(f"Enter target {name} in {units} (range: {lower:g}–{upper:g} {units}): ", float, "Enter a number.")


def infer_filter_directories(flux_cube_path: str) -> List[Path]:
    """Return likely filter directories based on the flux cube location."""
    cube_path = Path(flux_cube_path).expanduser().resolve()
    candidates = [parent / "filters" for parent in [cube_path.parent, *cube_path.parents]]
    return [candidate for candidate in candidates if candidate.is_dir()]


def _is_auxiliary(path: Path, root: Path) -> bool:
    """Components/products sub-directories hold derived curves, not published ones."""
    return any(part in ("components", "products") for part in path.relative_to(root).parts)


def _unique_resolved(paths: Iterable[Path]) -> List[Path]:
    """Resolved *paths* in order, without duplicates."""
    return list(dict.fromkeys(path.resolve() for path in paths))


def collect_filter_files(
    entries: Sequence[str] | None, flux_cube_path: str
) -> Tuple[List[Tuple[str, Path]], List[Path]]:
    """Discover filter files from explicit paths or inferred directories."""
    discovered: List[Path] = []
    search_roots: List[Path] = []

    def add_file(file_path: Path) -> None:
        if file_path.suffix.lower() in FILTER_EXTENSIONS and file_path.is_file():
            discovered.append(file_path)

    def add_directory(directory: Path) -> None:
        search_roots.append(directory)
        for file_path in sorted(directory.rglob("*")):
            if not _is_auxiliary(file_path, directory):
                add_file(file_path)

    if entries:
        for item in entries:
            path = Path(item).expanduser().resolve()
            if path.is_dir():
                add_directory(path)
            elif path.is_file():
                add_file(path)
            else:
                raise FileNotFoundError(f"Filter path '{item}' does not exist")
    else:
        for directory in infer_filter_directories(flux_cube_path):
            add_directory(directory)

    unique_files = list(dict.fromkeys(discovered))
    if not unique_files:
        return [], _unique_resolved(search_roots)

    if not search_roots:
        search_roots = [Path(os.path.commonpath([str(p.parent) for p in unique_files])).resolve()]
    search_roots = _unique_resolved(search_roots)

    filter_entries: List[Tuple[str, Path]] = []
    for file_path in unique_files:
        # Name each filter by its path below the first search root holding it; a name two roots share is told
        # apart when photometry is printed (model.distinct_filter_names).
        name = file_path.stem
        for root in search_roots:
            if file_path.is_relative_to(root):
                name = file_path.relative_to(root).with_suffix("").as_posix()
                break
        filter_entries.append((name, file_path))

    return filter_entries, search_roots


def extract_filter_system(filter_name: str) -> str:
    """The folder a filter's name starts with; '' for a filter directly in a folder given (one system)."""
    return filter_name.split("/", 1)[0] if "/" in filter_name else ""


def prompt_for_filter_system(
    filter_entries: Sequence[Tuple[str, Path]], provided: str | None
) -> Tuple[str | None, Sequence[Tuple[str, Path]]]:
    systems: Dict[str, List[Tuple[str, Path]]] = {}
    for name, path in filter_entries:
        system = extract_filter_system(name)
        systems.setdefault(system, []).append((name, path))

    if provided:
        provided_key = provided.strip()
        if provided_key.lower() in {"all", "*"}:
            return None, filter_entries
        return provided_key, systems[provided_key]

    if len(systems) <= 1:
        return next(iter(systems), None), filter_entries

    print("\nDiscovered filter systems:")
    print("  1) All systems  [Enter]")
    ordered = [None, *sorted(systems)]  # None is all of them
    for idx, system in enumerate(ordered[1:], start=2):
        print(f"  {idx}) {system} ({len(systems[system])} filters)")

    if _unattended():
        return None, filter_entries
    picked = menu_choice(range(len(ordered)), default=0, also="all", leave=_QUIT,
                         read=lambda raw: 0 if raw.lower() in {"all", "a", "*"} else numbered(raw, range(len(ordered))))
    picked = _or_stop(picked, "filter system")
    return (None, filter_entries) if picked == 0 else (ordered[picked], systems[ordered[picked]])


#: What 0, q or b does at the tool's numbered lists, as their prompts say: the tool has no list before it to go back
#: to, so it stops.
_QUIT = "0/q/b = quit"


def _or_stop(answer, what: str):
    """``answer`` to one of the tool's numbered lists; SystemExit when the list was left (0, q or b gave None)."""
    if answer is None:
        raise SystemExit(f"No {what} selected; aborting.")
    return answer


def prompt_for_photometric_system(provided: str | None) -> str:
    if provided:
        return {"ab": "AB", "vega": "Vega"}[provided.strip().lower()]
    if _unattended():
        return "AB"
    print("Compute magnitudes in which system?")
    return ("AB", "Vega")[_or_stop(ask_choice(["AB", "Vega"], default=0, words=("AB", "Vega"), leave=_QUIT),
                                   "photometric system")]


def discover_vega_candidates(search_roots: Sequence[Path]) -> List[Path]:
    candidates: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        root = root.resolve()
        for suffix in (".dat", ".txt", ".csv", ".sed"):
            try:
                for path in root.rglob(f"*vega*{suffix}"):
                    if path.is_file():
                        candidates.append(path)
            except OSError as exc:
                logger.warning(
                    "Could not finish searching %s for Vega spectra (%s); "
                    "spectra there may be missing from the candidates.", root, exc,
                )
    return _unique_resolved(candidates)


def resolve_vega_spectrum_path(
    provided: str | None, flux_cube_path: Path, hints: Iterable[str | os.PathLike[str]] = ()
) -> Path:
    hint_paths = [Path(hint).expanduser() for hint in hints]
    env_hint = os.environ.get("SED_VEGA_SPECTRUM")
    if env_hint:
        hint_paths.append(Path(env_hint).expanduser())

    if provided:
        return Path(provided).expanduser().resolve()

    for hint in hint_paths:
        if hint.is_file() and "vega" in hint.name.lower():
            return hint.resolve()

    cube_dir = flux_cube_path.parent
    search_roots = [cube_dir, cube_dir.parent, Path.cwd(), Path.cwd() / "data"]
    for hint in hint_paths:
        if hint.is_dir():
            search_roots.append(hint)
        elif hint.is_file():
            search_roots.append(hint.parent)

    candidates = discover_vega_candidates(search_roots)
    if not candidates:
        raise FileNotFoundError("Could not locate a Vega reference spectrum.")
    if len(candidates) == 1:
        return candidates[0]

    print("\nDiscovered potential Vega spectra:")
    for idx, path in enumerate(candidates, start=1):
        print(f"  {idx}) {path}")

    return _or_stop(menu_choice(candidates, leave=_QUIT), "Vega spectrum")


def discover_flux_cube_files(hints: Sequence[str | os.PathLike[str]] | None = None) -> List[Path]:
    """Discover 3-axis ``flux_cube.bin`` files from common locations and hints."""
    hints = list(hints or [])
    for variable in ("SED_FLUX_CUBE", "SED_FLUX_CUBE_DIR"):
        if os.environ.get(variable):
            hints.append(os.environ[variable])

    found: set[Path] = set()
    search_dirs: List[Path] = []
    for hint in hints:
        path = Path(hint).expanduser()
        if path.is_file():
            found.add(path.resolve())
        elif path.is_dir():
            search_dirs.append(path)

    this_dir = Path(__file__).resolve().parents[1]
    default_roots = [
        Path.cwd(),
        Path.cwd() / "data",
        Path.cwd() / "data" / "stellar_models",
        _model.DATA_DIR_DEFAULT / "stellar_models",
        this_dir,
        this_dir / "data",
        this_dir / "data" / "stellar_models",
    ]
    for root in default_roots:
        if root not in search_dirs:
            search_dirs.append(root)

    for directory in search_dirs:
        directory = directory.expanduser().resolve()
        if not directory.is_dir():  # a hint naming a file was taken above; any other file is no folder to search
            continue
        try:
            for match in directory.rglob("flux_cube.bin"):
                if match.is_file() and not is_all_axes(match):  # an all-axes cube an earlier version named flux_cube.bin
                    found.add(match.resolve())
        except OSError as exc:
            logger.warning(
                "Could not finish searching %s for flux cubes (%s); "
                "cubes there may be missing from the candidates.", directory, exc,
            )
    return sorted(found)


def resolve_flux_cube_path(path: str) -> Path:
    """Return a concrete flux cube file path, from the file or a directory holding exactly one cube."""
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate

    if candidate.is_dir():
        matches = sorted(p for p in candidate.rglob("flux_cube.bin") if p.is_file() and not is_all_axes(p))
        if not matches:
            raise FileNotFoundError(
                f"No flux_cube.bin found under directory '{candidate}'. "
                "Provide a directory containing the cube or the explicit file path."
            )
        if len(matches) > 1:
            formatted = "\n  ".join(str(m) for m in matches[:10])
            more = "\n  ..." if len(matches) > 10 else ""
            raise FileNotFoundError(
                "Multiple flux_cube.bin files found; please specify one explicitly:\n  "
                f"{formatted}{more}"
            )
        return matches[0]

    raise FileNotFoundError(f"Flux cube path '{path}' does not exist")


def prompt_for_flux_cube_path(hints: Sequence[str | os.PathLike[str]] | None = None) -> Path:
    """Interactively determine which flux cube file to use.

    A listed number or a path (resolve_flux_cube_path) picks the cube; 0, q or b stops with SystemExit, as it
    leaves any numbered list; an unlisted number asks again, and so do Enter and a path with no cube, after saying
    what was found there. With no cube to list, the question is a path: a blank answer or q stops.
    """
    candidates = discover_flux_cube_files(hints)
    if len(candidates) == 1:
        print(f"Using flux cube: {candidates[0]}")
        return candidates[0]

    def path(raw):
        if raw.lower() in {"", "q", "quit", "exit"}:
            raise SystemExit("No flux cube selected; aborting.")
        try:
            return resolve_flux_cube_path(raw)
        except FileNotFoundError as exc:
            print(exc)
            raise ValueError(raw) from exc

    if not candidates:
        return ask("Enter path to flux_cube.bin (or 'q' to quit): ", path,
                   "Enter the path of a flux_cube.bin, or of the folder that holds one, or q to quit.")
    print("Discovered flux cube files:")
    for idx, candidate in enumerate(candidates, start=1):
        print(f"  {idx}. {candidate}")
    return _or_stop(menu_choice(candidates, also="a path", leave=_QUIT,
                                read=lambda raw: numbered(raw, candidates) if raw.isdigit() else path(raw)),
                    "flux cube")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect and interpolate a flux cube")
    parser.add_argument("--flux-cube", help="Path to flux_cube.bin")
    parser.add_argument("--model-dir", help="Model directory containing a flux cube (its one flux_cube.bin)",
                        default=None)
    parser.add_argument("--teff", type=float, help="Target effective temperature (K)")
    parser.add_argument("--logg", type=float, help="Target log g (dex)")
    parser.add_argument("--metallicity", type=float, help="Target metallicity [M/H] (dex)")
    parser.add_argument("--bolometric-reference-flux", type=float, default=1.0,
                        help="Reference flux for bolometric magnitude (default: 1)")
    parser.add_argument("--bolometric-reference-mag", type=float, default=0.0,
                        help="Reference magnitude for bolometric magnitude (default: 0)")
    parser.add_argument("--filters", nargs="*", help="Filter files or directories (all filters discovered are used)")
    parser.add_argument("--filter-system", help="Restrict photometry to a specific filter system")
    parser.add_argument("--photometric-system", choices=["AB", "Vega", "ab", "vega"],
                        help="Photometric system for synthetic magnitudes")
    parser.add_argument("--vega-sed", help="Path to a Vega reference spectrum for Vega magnitudes; it wins over the "
                                           "curves' zero points (header or properties.json). Without either, one is "
                                           "searched for near the cube")
    parser.add_argument("--plot", help="Write a diagnostic plot to this path (defaults to plots/)")
    parser.add_argument("--save-sed", help="Write interpolated SED (wavelength, flux) to a text file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tool; an error ends it as it ends a sed-tools command: one line, exit status 1 (run_command)."""
    args = _build_parser().parse_args(argv)
    return run_command(lambda: _run(args))


def _run(args: argparse.Namespace) -> int:
    if args.flux_cube or args.model_dir:
        flux_cube_path = resolve_flux_cube_path(args.flux_cube or args.model_dir)
        print(f"Using flux cube: {flux_cube_path.resolve()}")
    else:
        flux_cube_path = prompt_for_flux_cube_path()
    cube = FluxCube.from_file(str(flux_cube_path))

    teff = prompt_for_parameter("effective temperature", "K", cube.teff_grid, args.teff)
    logg = prompt_for_parameter("surface gravity (log g)", "dex", cube.logg_grid, args.logg)
    metallicity = prompt_for_parameter("metallicity [M/H]", "dex", cube.meta_grid, args.metallicity)

    wl, flux = cube.interpolate_spectrum(teff, logg, metallicity)

    if prompt_scale_choice():
        d_m = prompt_distance_m()
        r_m = prompt_radius_m()
        scale = (r_m / d_m) ** 2
        flux = flux * scale
        print(f"[scaling] Applied geometric dilution: (R/d)^2 = {scale:.3e}")

    fbol, mbol = bolometric_magnitude(
        wl, flux,
        reference_flux=args.bolometric_reference_flux,
        reference_magnitude=args.bolometric_reference_mag,
    )

    print(f"Interpolated SED at Teff={teff}, logg={logg}, [M/H]={metallicity}")
    print(f"Bolometric flux: {fbol:.6e}")
    if math.isfinite(mbol):
        print(f"Bolometric magnitude: {mbol:.4f}")
    else:
        print("Bolometric magnitude: undefined (non-positive flux or reference flux)")

    filters: Dict[str, FilterCurve] = {}
    failures: List[str] = []
    filter_entries, filter_roots = collect_filter_files(args.filters, str(flux_cube_path))
    if filter_entries:
        filters, failures = _print_filter_photometry(args, flux_cube_path, filter_entries, filter_roots, wl, flux)
    else:
        print("\nNo filter files found; skipping filter photometry.")

    if args.save_sed:
        save_sed(args.save_sed, wl, flux)
        print(f"Saved SED to {args.save_sed}")

    plot_path = args.plot or os.path.join("plots", f"sed_T{teff:.0f}_g{logg:.2f}_M{metallicity:.2f}.png")

    plot_sed(wl, flux, filters, out_path=plot_path)
    print(f"Saved plot to {plot_path}")

    if failures:
        print(f"\nPhotometry failed for {len(failures)} filter(s):")
        for failure in failures:
            print(f"  {failure}")
        return 1
    return 0


def _print_filter_photometry(
    args: argparse.Namespace,
    flux_cube_path: Path,
    filter_entries: Sequence[Tuple[str, Path]],
    filter_roots: Sequence[Path],
    wl: np.ndarray,
    flux: np.ndarray,
) -> Tuple[Dict[str, FilterCurve], List[str]]:
    """Print a magnitude for each selected filter; return the curves and "name: error" failures."""
    system_name, selected_entries = prompt_for_filter_system(filter_entries, args.filter_system)
    photometric_system = prompt_for_photometric_system(args.photometric_system)

    vega_spec: Spectrum | None = None

    def ensure_vega_spec() -> Spectrum:
        nonlocal vega_spec
        if vega_spec is None:
            spectrum_path = resolve_vega_spectrum_path(args.vega_sed, flux_cube_path, args.filters or [])
            print(f"Using Vega spectrum: {spectrum_path}")
            vega_spec = load_spectrum(str(spectrum_path))
        return vega_spec

    source_msg = ", ".join(str(path) for path in filter_roots)  # never empty: a filter found has its search root
    if system_name:
        source_msg = f"{source_msg} (system: {system_name})"

    print(
        f"\nFilter photometry (using {len(selected_entries)} filters from {source_msg})\n"
        f"Photometric system: {photometric_system}"
    )

    filters: Dict[str, FilterCurve] = {}
    failures: List[str] = []
    names = _model.distinct_filter_names(selected_entries)
    for name, (_, fpath) in zip(names, selected_entries):
        curve = load_filter_curve(str(fpath), name)
        filters[name] = curve
        try:
            flux_label, flux_density, magnitude = _band_magnitude(wl, flux, curve, photometric_system, ensure_vega_spec,
                                                                  given_vega=bool(args.vega_sed))
        except ValueError as exc:
            print(f"  {name:30s}  error: {exc}")
            failures.append(f"{name}: {exc}")
            continue

        mag_text = f"{magnitude:.4f}" if math.isfinite(magnitude) else "undefined"
        print(f"  {name:30s}  {flux_label}={flux_density:.6e}  mag={mag_text}")
    _warn_outside_sed(wl, filters.values())
    return filters, failures


if __name__ == "__main__":
    raise SystemExit(main())

