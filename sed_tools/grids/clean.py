#!/usr/bin/env python3
"""Standardize a grid's spectra for MESA: wavelength in Å, flux as F_lambda in erg/cm²/s/Å, a standard header.

A grid has one unit system, taken from a fixed sample of its spectra (no random draw), except that the flux unit
and the wavelength unit a spectrum's own header states apply to that spectrum (every header is read); an undeclared flux unit is never guessed (pass
flux_unit). Each file is tagged '# units_standardized = True'. units.py and hdf5_wavelengths.py hold the rest.
"""

from __future__ import annotations

import dataclasses
import glob
import logging
import os
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from .._constants import SIGMA, planck_flam
from .lookup import write_lookup_csv

from .hdf5_wavelengths import is_index_grid, recover_wavelengths_from_hdf5
from .spectrum_io import read_text_spectrum, write_atomically
from .units import (FLUX_UNITS, WAVELENGTH_FACTORS, SpectrumMeta, UnitInfo, _flux_unit_name, _load_header,
                    _with_flux_unit, convert_to_standard_units, detect_catalog_units, detect_units_from_header,
                    detect_units_single_file, own_flux_unit, validate_converted_spectrum)

logger = logging.getLogger(__name__)


# ---- Constants ----

# A spectrum whose integrated flux is more than 3 times a blackbody's at its
# Teff, over the same wavelengths, has a wrong absolute flux scale (SVO's NextGen
# T >= 5000 K entries are about 100x too large). It is only checked when those
# wavelengths hold at least 5 % of sigma*T^4. Spectra far below the blackbody are
# left alone: cool giants' optical flux really is 2-10 % of it.
_RENORM_MAX_RATIO = 3.0
_RENORM_MIN_COVERAGE = 0.05

# A spectrum that holds the Planck intensity B_lambda(Teff), as SVO's blackbodies do, where the surface flux
# pi*B_lambda is expected, is multiplied by pi (_holds_intensity): near the blackbody's peak every value is 1/pi of
# pi*B_lambda(Teff), to 1 %. Measured on spectra of the eight grids NJM serves, from NJM and from SVO, on BOSZ from
# MAST and on the golden inputs (15 Dec 2026): SVO's blackbodies are within 0.001 % of 1/pi at every such wavelength;
# of every other spectrum at most 1.5 % of those values are within 1 % of it, and they spread by a factor of 1.4 or
# more.
_INTENSITY_TOLERANCE = 0.01
# The header key of the line a spectrum multiplied by pi gets (bookkeeping: cube.collision never reads it as an axis).
TIMES_PI_KEY = "flux_times_pi"

STANDARD_HEADER_TEMPLATE = """\
# source = {source}
# teff = {teff}
# logg = {logg}
# metallicity = {metallicity}
# wavelength_unit = Angstrom
# flux_unit = erg/cm2/s/A
# units_standardized = True
# original_wavelength_unit = {orig_wl_unit}
# original_flux_unit = {orig_flux_unit}
# conversion_confidence = {confidence}
"""


# ---- File writing ----

def write_standardized_spectrum(
    filepath: str,
    wl: np.ndarray,
    flux: np.ndarray,
    meta: SpectrumMeta,
    unit_info: UnitInfo,
) -> None:
    """Write standardized spectrum with proper header."""
    header = STANDARD_HEADER_TEMPLATE.format(
        source=meta.source,
        teff=meta.teff if np.isfinite(meta.teff) else 'nan',
        logg=meta.logg if np.isfinite(meta.logg) else 'nan',
        metallicity=meta.metallicity if np.isfinite(meta.metallicity) else 'nan',
        orig_wl_unit=unit_info.wavelength_unit,
        orig_flux_unit=unit_info.flux_type,
        confidence=unit_info.confidence,
    )
    
    if meta.spec_group:  # for HDF5 wavelength recovery
        header += f"# spec_group = {meta.spec_group}\n"
    for key, value in meta.extra.items():
        if key not in ('wavelength_unit', 'flux_unit', 'units_standardized',
                       'original_wavelength_unit', 'original_flux_unit', 'conversion_confidence'):
            header += f"# {key} = {value}\n"
    
    data = np.column_stack([wl, flux])

    def write(part):
        with open(part, 'w', encoding='utf-8') as f:
            f.write(header)
        with open(part, 'ab') as f:
            np.savetxt(f, data, fmt='%.6f %.8e')
    write_atomically(filepath, write)


# ---- Main cleaning logic ----

def clean_spectrum_file(
    filepath: str,
    catalog_units: Optional[UnitInfo] = None,
    try_h5_recovery: bool = True,
) -> Tuple[str, str]:
    """
    Clean and standardize a single spectrum file.
    
    Args:
        filepath: Path to spectrum file
        catalog_units: Pre-determined units for the spectral grid (from the sample).
                       If None, detects units per-file; a flux unit the header
                       does not declare then raises ValueError.
        try_h5_recovery: Attempt HDF5 wavelength recovery for index grids
    
    Returns: (status, detail)
        status: 'skipped_already', 'skipped_index', 'skipped_invalid', 
                'converted', 'recovered', or 'converted_renormed' /
                'recovered_renormed' when the flux scale was also corrected
                (see _bolometric_renorm_ratio); detail then gives the factor.
                detail also says when the flux was multiplied by pi (see
                _holds_intensity).

    Raises RuntimeError if rewriting the file fails; the file is then unchanged.
    """
    status, detail, renorm_ratio, _ = _clean_spectrum(filepath, catalog_units, try_h5_recovery)
    if renorm_ratio is not None:
        status += '_renormed'
    return status, detail


def _clean_spectrum(
    filepath: str,
    catalog_units: Optional[UnitInfo],
    try_h5_recovery: bool,
    flux_unit: Optional[str] = None,
    units_read: Optional[List[Tuple[str, bool, str, bool]]] = None,
) -> Tuple[str, str, Optional[float], bool]:
    """clean_spectrum_file's work, plus the factor the flux was divided by (or None) and whether it was multiplied
    by pi; flux_unit is for per-file units. A converted spectrum adds to ``units_read`` the units it was converted
    from: (wavelength unit, whether its header states it, flux unit, whether its header states it)."""
    meta, header_text = _load_header(filepath)
    if meta.units_standardized:
        return 'skipped_already', 'already standardized', None, False
    wl, flux = read_text_spectrum(filepath)  # finite pairs only
    if wl.size == 0:
        return 'skipped_invalid', 'empty data', None, False
    wl, flux = wl[wl > 0], flux[wl > 0]
    
    if wl.size < 2:
        return 'skipped_invalid', 'no valid data points', None, False
    
    # Sort by wavelength and drop repeated wavelengths, keeping the first
    order = np.argsort(wl)
    wl, flux = wl[order], flux[order]
    unique_mask = np.concatenate([[True], np.diff(wl) > 0])
    wl, flux = wl[unique_mask], flux[unique_mask]
    
    if is_index_grid(wl):
        wl = None
        if try_h5_recovery and meta.spec_group and 'msg' in meta.source.lower():
            wl = recover_wavelengths_from_hdf5(os.path.dirname(filepath), meta.spec_group, len(flux))
        if wl is None:
            return 'skipped_index', 'index grid without HDF5 recovery', None, False
        status = 'recovered'
    else:
        status = 'converted'
    
    # The file has at least two valid points by now, so per-file detection always succeeds
    unit_info = catalog_units
    if unit_info is None:
        unit_info = _with_flux_unit("this spectrum", detect_units_single_file(filepath), flux_unit, report=False)
    else:
        # The units this file's own header states apply to this file; the grid's are for a file stating none.
        own = own_flux_unit(filepath, header_text)
        if own is not None:
            unit_info = dataclasses.replace(unit_info, flux_type=own[0], flux_factor=own[1])
        wavelength_unit = detect_units_from_header(header_text)['wavelength_unit']
        if wavelength_unit:
            unit_info = dataclasses.replace(unit_info, wavelength_unit=wavelength_unit,
                                            wavelength_factor=WAVELENGTH_FACTORS[wavelength_unit])
    wl_std, flux_std = convert_to_standard_units(wl, flux, unit_info)
    valid, msg = validate_converted_spectrum(wl_std, flux_std)
    if not valid:
        return 'skipped_invalid', f'validation failed: {msg}', None, False

    renorm_ratio = _bolometric_renorm_ratio(wl_std, flux_std, meta.teff)
    if renorm_ratio is not None:
        flux_std = flux_std / renorm_ratio
    times_pi = unit_info.flux_type != 'normalized' and _holds_intensity(wl_std, flux_std, meta.teff)
    if times_pi:
        flux_std = flux_std * np.pi
        meta.extra[TIMES_PI_KEY] = ("the file held a blackbody's intensity where surface flux is expected: near "
                                    "the peak every value was 1/pi of pi*B_lambda at its Teff")

    try:
        write_standardized_spectrum(filepath, wl_std, flux_std, meta, unit_info)
    except OSError as exc:
        raise RuntimeError(f"Failed while rewriting {filepath}: {exc}. The file is unchanged; fix the cause, "
                           "then run the cleaning again.") from exc
    
    if units_read is not None:
        stated = detect_units_from_header(header_text)
        units_read.append((unit_info.wavelength_unit, bool(stated['wavelength_unit']),
                           _flux_unit_name(unit_info), stated['flux_unit'] is not None))
    detail = f"{wl_std[0]:.0f}-{wl_std[-1]:.0f}Å, {unit_info.wavelength_unit}→Å, conf={unit_info.confidence}"
    if renorm_ratio is not None:
        detail += f", flux divided by {renorm_ratio:.4g} (bolometric renormalisation)"
    if times_pi:
        detail += ", flux multiplied by pi (it held intensity, not surface flux)"
    return status, detail, renorm_ratio, times_pi


def _bolometric_renorm_ratio(wl: np.ndarray, flux: np.ndarray, teff: float) -> Optional[float]:
    """The factor to divide the flux by when its absolute scale is wrong, else None.

    The factor is the integrated flux over pi*B_lambda(Teff) integrated on the same wavelengths: both
    integrals share one quadrature, so a correctly scaled spectrum gives about 1 however it is sampled.
    """
    if not (np.isfinite(teff) and teff > 0):
        return None
    expected = float(np.trapezoid(planck_flam(wl, teff), wl))
    if expected < _RENORM_MIN_COVERAGE * SIGMA * teff ** 4:
        return None
    ratio = float(np.trapezoid(np.maximum(flux, 0), wl)) / expected
    return ratio if ratio > _RENORM_MAX_RATIO else None


def _holds_intensity(wl: np.ndarray, flux: np.ndarray, teff: float) -> bool:
    """Whether a spectrum in erg/s/cm2/A holds a blackbody's intensity, B_lambda(Teff), where its surface flux,
    pi*B_lambda(Teff), is expected, so that it needs multiplying by pi.

    The spectrum is compared with pi*B_lambda(Teff) near the blackbody's peak: at the spectrum's wavelengths where
    pi*B_lambda is above half its largest value there. Intensity is 1/pi of it at every one of them (to
    _INTENSITY_TOLERANCE); a surface flux is not, and a star's own spectrum follows no blackbody that closely.
    Only the spectrum's own wavelengths are used, so one cut to a wavelength range is judged the same. No for a
    spectrum without a Teff.
    """
    if not (np.isfinite(teff) and teff > 0):
        return False
    blackbody = planck_flam(wl, teff)
    near_peak = blackbody > 0.5 * blackbody.max()
    return bool(near_peak.any() and np.all(np.abs(np.pi * flux[near_peak] / blackbody[near_peak] - 1.0)
                                           <= _INTENSITY_TOLERANCE))


def rebuild_lookup_table(model_dir: str) -> str:
    """Rebuild lookup_table.csv from spectrum file headers."""
    txt_files = sorted(glob.glob(os.path.join(model_dir, "*.[tT][xX][tT]")))  # .txt in any case
    if not txt_files:
        return ""
    
    rows = []
    all_keys = {'file_name'}
    
    for filepath in txt_files:
        meta, _ = _load_header(filepath)
        row = {'file_name': os.path.basename(filepath)}
        for param in ('teff', 'logg', 'metallicity'):
            if np.isfinite(getattr(meta, param)):
                row[param] = getattr(meta, param)
        row['source'] = meta.source
        row['units_standardized'] = str(meta.units_standardized)
        row.update(meta.extra)
        rows.append(row)
        all_keys.update(row.keys())
    
    out_path = os.path.join(model_dir, "lookup_table.csv")
    priority = ['file_name', 'teff', 'logg', 'metallicity', 'source', 'units_standardized']
    columns = [c for c in priority if c in all_keys]
    columns += sorted(k for k in all_keys if k not in priority)
    write_lookup_csv(rows, out_path, columns=columns)
    return out_path


# ---- Public API ----

def clean_model_dir(
    model_dir: str,
    try_h5_recovery: bool = True,
    rebuild_lookup: bool = True,
    sample_fraction: float = 0.10,
    flux_unit: Optional[str] = None,
) -> Dict:
    """
    Clean all spectra in a model directory.
    
    KEY: Detects units from a sample first (default 10%, evenly spaced through the
    sorted file names, so the same files on every run), then applies uniformly,
    except a unit a file's own header states: every file's header is read, and a file
    whose header states a flux unit or a wavelength unit is converted from that unit.
    Nothing depends on a random draw.
    
    Args:
        model_dir: Directory containing ``*.txt`` spectrum files
        try_h5_recovery: Attempt HDF5 wavelength recovery for index grids
        rebuild_lookup: Rebuild lookup_table.csv after cleaning
        sample_fraction: Fraction of files to sample for unit detection (default 10%)
        flux_unit: The spectra's flux unit, a name in FLUX_UNITS ('flam', 'fnu',
            'fnu_jy', 'flam_si', 'flam_si_nm', 'flam_si_um', 'normalized'),
            used only for spectra whose headers do not declare theirs, and
            required when any header declares none. A declared unit is
            never replaced; a warning says when flux_unit is not used.
    
    Returns:
        Summary dict with counts and file lists. When any spectrum's flux scale
        was corrected it also has 'renormed': {file name: factor its flux was
        divided by}; those files are listed under 'converted' or 'recovered' too.
        When any spectrum held intensity and was multiplied by pi
        (_holds_intensity) it also has 'times_pi': their file names.

    Raises:
        KeyError: before any file is changed, if flux_unit is not a FLUX_UNITS
            name (its conversion is looked up first).
        ValueError: before any file is changed, if flux_unit is None while the
            headers do not all declare the flux unit (the message gives the
            best guess), or if any header states a flux unit that cannot be
            converted, whether flux_unit is given or not.
        RuntimeError: if any spectrum is left unconverted (invalid, unrecoverable
            index grid, unreadable, or without a declared flux unit when no
            grid-wide units were found). Raised after every file has been tried
            and the lookup table rebuilt, listing each such file and why.
            Raised at once if rewriting a file fails.
    """
    if flux_unit is not None:
        FLUX_UNITS[flux_unit]  # the conversion, looked up before any file is rewritten
    txt_files = sorted(glob.glob(os.path.join(model_dir, "*.[tT][xX][tT]")))  # .txt in any case
    
    summary = {
        'total': len(txt_files),
        **{status: [] for status in ('converted', 'recovered', 'skipped_already', 'skipped_index',
                                     'skipped_invalid', 'error')},
        'lookup_updated': False,
        'lookup_path': '',
        'catalog_units': None,
        'detection_stats': {},
    }
    
    if not txt_files:
        return summary
    catalog_units, detection_stats = detect_catalog_units(txt_files, sample_fraction)
    summary['detection_stats'] = detection_stats
    if catalog_units is not None:
        catalog_units = _with_flux_unit(model_dir, catalog_units, flux_unit)
        summary['catalog_units'] = {'wavelength': catalog_units.wavelength_unit, 'flux': catalog_units.flux_type,
                                    'confidence': catalog_units.confidence}
    _print_detected_units(catalog_units, detection_stats)
    failures = _clean_all_files(txt_files, catalog_units, try_h5_recovery, summary, flux_unit)
    n_per_file = len(summary['converted']) + len(summary['recovered'])
    if catalog_units is None and n_per_file:
        logger.warning(
            "%s: the sampled files gave no grid-wide units (status: %s); %d spectra were "
            "converted using units detected file by file.",
            model_dir, detection_stats['status'], n_per_file,
        )
    elif catalog_units is None and detection_stats['status'] != 'already_standardized':
        print(f"[clean] Warning: Could not determine spectral grid units. "
              f"Status: {detection_stats['status']}")
    if 'renormed' in summary:
        ratios = list(summary['renormed'].values())
        logger.warning(
            "%s: %d spectra integrated to %.3g-%.3g times a blackbody at their Teff, so each "
            "one's flux was divided by its factor (bolometric renormalisation). The summary's "
            "'renormed' entry lists every file and factor.",
            model_dir, len(ratios), min(ratios), max(ratios),
        )
    if 'times_pi' in summary:
        logger.warning(
            "%s: %d spectra held a blackbody's intensity where surface flux is expected (near the peak every "
            "value was 1/pi of pi*B_lambda at its Teff), so each was multiplied by pi; its header says so (%s). "
            "The summary's 'times_pi' entry lists them.",
            model_dir, len(summary['times_pi']), TIMES_PI_KEY,
        )
    if rebuild_lookup:
        lookup_path = rebuild_lookup_table(model_dir)
        if lookup_path:
            summary['lookup_updated'] = True
            summary['lookup_path'] = lookup_path
    
    if failures:
        raise RuntimeError(_unconverted_report(model_dir, len(txt_files), failures, summary['lookup_updated']))
    return summary


# Outcomes that leave a spectrum in its original units.
_UNCONVERTED = ('skipped_invalid', 'skipped_index', 'error')


def _print_detected_units(catalog_units: Optional[UnitInfo], stats: Dict) -> None:
    """That the sample was already standardized. The units read are reported after cleaning, from every file
    converted (_units_read_line), and undetermined units after that."""
    if catalog_units is None and stats['status'] == 'already_standardized':
        print(f"[clean] Spectral grid already standardized (all {stats['sample_size']} samples)")


def _units_read_line(units_read: List[Tuple[str, bool, str, bool]]) -> str:
    """One line saying what the converted spectra were converted from: how many per wavelength unit and per flux
    unit, in name order, and how many headers state none (their unit is the folder's, or the one given)."""
    def counts(values):
        return ", ".join(f"{name} {n}" for name, n in sorted(Counter(values).items()))
    no_wavelength = sum(not stated for _, stated, _, _ in units_read)
    no_flux = sum(not stated for _, _, _, stated in units_read)
    return (f"[clean] Units of the {len(units_read)} spectra converted, read file by file: "
            f"wavelength {counts(unit for unit, _, _, _ in units_read)} ({no_wavelength} headers state none); "
            f"flux {counts(unit for _, _, unit, _ in units_read)} ({no_flux} headers state none)")


def _clean_all_files(txt_files: List[str], catalog_units: Optional[UnitInfo],
                     try_h5_recovery: bool, summary: Dict,
                     flux_unit: Optional[str]) -> List[Tuple[str, str]]:
    """Clean every file into its status list in *summary* (renormalised ones also in summary['renormed'], those
    multiplied by pi in summary['times_pi']).

    Returns (file name, reason) for every spectrum left unconverted. A file that
    cannot be read is recorded and the batch goes on; a failed rewrite raises.
    """
    failures = []
    renormed = {}
    times_pi = []
    units_read = []
    t_start = time.time()
    total = len(txt_files)
    for done, filepath in enumerate(txt_files, 1):
        filename = os.path.basename(filepath)
        try:
            status, detail, renorm_ratio, multiplied = _clean_spectrum(filepath, catalog_units, try_h5_recovery,
                                                                       flux_unit, units_read)
        except (OSError, ValueError) as exc:
            # Raised before the file is rewritten (rewrite failures raise RuntimeError).
            status, detail, renorm_ratio, multiplied = 'error', f'{type(exc).__name__}: {exc}', None, False
        summary[status].append(filename)
        if renorm_ratio is not None:
            renormed[filename] = renorm_ratio
        if multiplied:
            times_pi.append(filename)
        if status in _UNCONVERTED:
            failures.append((filename, detail))
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 1.0
        print(
            f"\r  [clean] {done}/{total} ({100*done/total:.1f}%)  "
            f"elapsed {elapsed:.0f}s  ETA {(total - done) / rate:.0f}s   ",
            end="", flush=True,
        )
    print()
    if units_read:
        print(_units_read_line(units_read))
    if renormed:
        summary['renormed'] = renormed
    if times_pi:
        summary['times_pi'] = times_pi
    return failures


def _unconverted_report(model_dir: str, n_total: int, failures: List[Tuple[str, str]],
                        lookup_rebuilt: bool) -> str:
    """Error text listing every unconverted spectrum, grouped by reason."""
    by_reason = defaultdict(list)
    for filename, reason in failures:
        by_reason[reason].append(filename)
    lines = [f"{len(failures)} of {n_total} spectra in {model_dir} were not converted "
             "and are still in their original units:"]
    for reason, filenames in by_reason.items():
        lines.append(f"  {reason} ({len(filenames)}): {', '.join(filenames)}")
    if len(failures) < n_total:
        rebuilt = " and lookup_table.csv was rebuilt" if lookup_rebuilt else ""
        lines.append(f"The other spectra were standardized in place{rebuilt}; a re-run skips them.")
    lines.append("Fix or remove the listed files, then clean the directory again.")
    return "\n".join(lines)
