"""Spectrum units for the cleaner: unit tables, detection from headers and data, the flux-unit decision and conversion.

The cleaner (clean.py) applies these to a whole grid.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random  # noqa: F401  (not used: a recorded star-import name of this module, tests/star_imports.py)
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .._constants import C
from .header_parser import parse_header as _parse_header_dict
from .spectrum_io import read_text_spectrum

logger = logging.getLogger(__name__)


SPEED_OF_LIGHT_ANGSTROM = C * 1e8  # c in Å/s — from _constants

# Wavelength conversion factors → Angstroms
WAVELENGTH_FACTORS = {
    'angstrom': 1.0,
    'nm': 10.0,
    'um': 1e4,
    'cm': 1e8,
    'm': 1e10,
}

# Wavelength unit names a header may give -> the WAVELENGTH_FACTORS name
_WAVELENGTH_NAMES = {
    **dict.fromkeys(['angstrom', 'ang', 'a', 'aa', 'å'], 'angstrom'),
    **dict.fromkeys(['nm', 'nanometer', 'nanometre'], 'nm'),
    **dict.fromkeys(['um', 'µm', 'micron', 'micrometer'], 'um'),
    **dict.fromkeys(['cm', 'centimeter'], 'cm'),
    **dict.fromkeys(['m', 'meter'], 'm'),
}

# The flux units a caller can give with flux_unit:
# name -> (flux type, factor applied first, description). The names are the
# ones detect_units_from_header gives a declared unit.
# 1 W/m² = 1e3 erg/s/cm², so W/m² per Å, nm and µm are 1e3, 1e2 and 0.1 erg/s/cm²/Å.
FLUX_UNITS = {
    'flam': ('flam', 1.0, 'erg/s/cm²/Å (F_λ)'),
    'fnu': ('fnu', 1.0, 'erg/s/cm²/Hz (F_ν)'),
    'fnu_jy': ('fnu', 1e-23, 'Jansky (F_ν)'),
    'flam_si': ('flam', 1e3, 'W/m²/Å'),
    'flam_si_nm': ('flam', 1e2, 'W/m²/nm'),
    'flam_si_um': ('flam', 0.1, 'W/m²/µm'),
    'normalized': ('normalized', 1.0, 'arbitrary scale, left as it is'),
}

# How detect_flux_unit_from_range guesses. Model-atmosphere surface fluxes in
# erg/s/cm²/Å are 'flam', but it reads them as Jansky or as normalised.
FLUX_GUESS_WHY = "guessed from the size of the flux values, assuming flux received at Earth"


# ---- Data classes ----

@dataclass
class UnitInfo:
    """Detected unit information."""
    wavelength_unit: str      # 'angstrom', 'nm', 'um', 'cm', 'm', 'index'
    wavelength_factor: float  # multiply raw values by this to get Angstroms
    flux_type: str            # 'flam', 'fnu', 'normalized'
    flux_factor: float        # scaling factor before F_nu→F_lambda conversion
    confidence: str           # 'high', 'medium', 'low', 'catalog'
    detection_source: str     # 'header', 'range', 'catalog_consensus'
    flux_declared: bool = True  # False when the flux unit was guessed from the data


@dataclass 
class SpectrumMeta:
    """Parsed spectrum metadata."""
    source: str = "unknown"
    teff: float = float('nan')
    logg: float = float('nan')
    metallicity: float = float('nan')
    spec_group: str = ""           # For MSG HDF5 recovery
    units_standardized: bool = False
    original_header: str = ""      # Preserve non-standard header lines
    extra: Dict[str, str] = None   # Any other key=value pairs
    
    def __post_init__(self):
        if self.extra is None:
            self.extra = {}


# ---- Header parsing ----

def _load_header(filepath: str) -> Tuple[SpectrumMeta, str]:
    """Internal adapter: calls header_parser and returns (SpectrumMeta, raw_header_text)."""
    d = _parse_header_dict(filepath)
    meta = SpectrumMeta(
        source=d.get("source", "unknown"),
        teff=d["teff"],
        logg=d["logg"],
        metallicity=d["metallicity"],
        spec_group=d.get("spec_group", ""),
        units_standardized=str(d.get("units_standardized", "")).lower() in ("true", "1", "yes"),
    )
    # everything not consumed above goes into extra
    skip = {"teff", "logg", "metallicity", "source", "spec_group",
            "units_standardized", "wavelength_unit", "flux_unit",
            "original_wavelength_unit", "original_flux_unit", "conversion_confidence"}
    meta.extra = {k: v for k, v in d.items() if k not in skip}

    # re-read raw header text for unit detection
    header_lines = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip().startswith("#"):
                break
            header_lines.append(line)

    return meta, "".join(header_lines)


# ---- The flux unit a header states ----
# A stated unit is read symbol by symbol and converted exactly, or it is reported as unreadable: it is never taken for
# a similar unit. It is an energy (erg, W) or Jy, with an SI prefix (mJy, µJy) and a leading factor (1e-17, 10^-16),
# then symbols joined by '/', '*', '.' or, with signed powers, spaces: erg/s/cm2/A, erg cm-2 s-1 nm-1, W m^-2 um^-1.
_FACTOR = r'(?:\d+(?:\.\d*)?e[-+]?\d+|10\s*(?:\^|\*\*)\s*\(?[-+]?\d+\)?)'
_STATED = re.compile(r'(?<![a-z])(?:(?P<factor>' + _FACTOR + r')\s*[x*×]?\s*)?(?P<prefix>[numkµ])??'
                     r'(?P<head>ergs?|watts?|w|jy|jansky|photons?)(?![a-z])', re.IGNORECASE)
_SYMBOL = re.compile(r'(?P<sep>\s*[/*]\s*|[.·]|\s+)'
                     r'(?P<symbol>angstroms?|angs|ang|aa|arcsec|a|å|nm|um|µm|microns?|cm|hz|sr|sec|s|m)(?![a-z])'
                     r'(?P<power>\^\s*\(?[-+]?\d\)?|[-+]?\d)?', re.IGNORECASE)
_RUNS_ON = re.compile(r'\s*(?:/\s*[a-z]+\d*|per\s+[a-z]+|[x*×]\s*' + _FACTOR + r')', re.IGNORECASE)
_SYMBOLS = {**dict.fromkeys(['angstrom', 'angstroms', 'angs', 'ang', 'aa', 'a', 'å'], 'a'),
            **dict.fromkeys(['um', 'µm', 'micron', 'microns'], 'um'), 'sec': 's'}
_PREFIXES = {'n': 1e-9, 'u': 1e-6, 'µ': 1e-6, 'm': 1e-3, 'k': 1e3, 'M': 1e6}
# erg/s/cm² in one of each: (energy, the powers it needs), (area), (per what: the flux type and Å or Hz in it)
_ENERGY = {'erg': ({'s': -1}, {'cm': 1.0, 'm': 1e-4}), 'w': ({}, {'cm': 1e7, 'm': 1e3})}
_PER = {'a': ('flam', 1.0), 'nm': ('flam', 0.1), 'um': ('flam', 1e-4), 'hz': ('fnu', 1.0)}
# where a header gives the flux its unit (flux_unit = ..., flux (...), F_lambda [...]), and the units of that place
# that are no flux per wavelength or frequency: detector counts and magnitudes
_FLUX_UNIT_PLACE = re.compile(r'flux[_ \t]*units?[ \t]*[=:][ \t]*(?P<value>[^\n]*)'
                              r'|(?<![a-z])(?:flux|f_?lambda|f_?nu|flam|fnu)[ \t]*[(\[](?P<bracket>[^)\]\n]*)[)\]]',
                              re.IGNORECASE)
_NO_FLUX = re.compile(r'(?<![a-z])(?:counts?|cts|adu|mags?|magnitudes?)(?![a-z])', re.IGNORECASE)
# quantity names with no unit, and no unit in brackets or after 'in' beside them
_ALONE = r'(?![a-z0-9_])(?!\s*(?:[(\[]|in\s))'
_FLUX_NAMES = [(r'normalized|norm\b', 'normalized'), (r'(?<![a-z0-9])(?:f_?lambda|flam)' + _ALONE, 'flam'),
               (r'(?<![a-z0-9])f_?nu' + _ALONE, 'fnu')]


def _stated_flux_units(header_text: str) -> List[Tuple[str, Optional[Tuple[str, float]]]]:
    """Each flux unit the header states: (its text, (flux type, factor to erg/s/cm² per Å or Hz)), the second None
    for one that cannot be converted (per steradian, photons, a factor after the unit, MJY in capitals, and counts or
    magnitudes where the header gives the flux its unit). Text with an energy but no area (erg/s, a lone W) is not a
    flux unit and is left out."""
    stated = [(text.strip(), None) for text in (match['value'] or match['bracket'] or ''
                                                for match in _FLUX_UNIT_PLACE.finditer(header_text))
              if _NO_FLUX.search(text)]
    for match in _STATED.finditer(header_text):
        powers, end = {}, match.end()
        for step in iter(lambda: _SYMBOL.match(header_text, end), None):
            per, power = step['sep'].strip(), re.sub(r'[\^\s()]', '', step['power'] or '1')
            if not per and power[0] not in '+-':
                break  # a word after the unit, not a part of it
            symbol = _SYMBOLS.get(step['symbol'].lower(), step['symbol'].lower())
            powers[symbol] = powers.get(symbol, 0) + (-abs(int(power)) if per == '/' else int(power))
            end = step.end()
        head = match['head'].lower()
        head = {'ergs': 'erg', 'watt': 'w', 'watts': 'w', 'jansky': 'jy'}.get(head, head)
        if head != 'jy' and not any(abs(powers.get(area, 0)) == 2 for area in ('cm', 'm')):
            continue
        runs_on = _RUNS_ON.match(header_text, end)
        text = header_text[match.start():runs_on.end() if runs_on else end]
        prefix, factor = match['prefix'] or '', re.sub(r'[\s()]', '', (match['factor'] or '1').lower())
        scale = (10.0 ** int(re.sub(r'10(\^|\*\*)', '', factor)) if factor.startswith('10') and 'e' not in factor
                 else float(factor)) * _PREFIXES.get(prefix if prefix == 'M' else prefix.lower(), 1.0)
        value = None
        if runs_on or (prefix and text.isupper()):  # MJY in capitals is milli or mega
            pass
        elif head == 'jy' and not powers:
            value = ('fnu', scale * 1e-23)
        elif head in _ENERGY:
            needs, areas = _ENERGY[head]
            value = next(((flux_type, scale * in_cgs * per) for area, in_cgs in areas.items()
                          for symbol, (flux_type, per) in _PER.items()
                          if powers == {**needs, area: -2, symbol: -1}), None)
        stated.append((text, value))
    return stated


def _flux_unit_and_scale(flux_type: str, factor: float) -> Tuple[str, float]:
    """A conversion as a FLUX_UNITS name and the factor on it: the name with exactly this conversion if there is
    one (W/m²/nm for mW/cm²/µm: the same unit), else erg/s/cm² per Å or Hz times the factor."""
    return next(((name, 1.0) for name, (unit_type, unit_factor, _) in FLUX_UNITS.items()
                 if unit_type == flux_type and math.isclose(unit_factor, factor, rel_tol=1e-12)), (flux_type, factor))


# ---- Unit detection from header ----

def detect_units_from_header(header_text: str) -> Dict[str, Optional[str]]:
    """The units a header states: 'wavelength_unit' and 'flux_unit' (a FLUX_UNITS name; None where unstated),
    'flux_scale' (the factor on that unit: 1e-3 for mJy, 0.1 for erg/s/cm²/nm) and 'flux_unreadable' (the text of a
    stated flux unit that cannot be converted, or of two that differ; else None, and then 'flux_unit' is None)."""
    result = {'wavelength_unit': None, 'flux_unit': None, 'flux_scale': 1.0, 'flux_unreadable': None}
    header_lower = header_text.lower()
    
    wl_patterns = [
        r'wavelength[_\s]*unit\s*[=:]\s*(\S+)',
        r'wavelength\s*\(\s*(\S+)\s*\)',
        r'wave\s*\(\s*(\S+)\s*\)',
        r'lambda\s*\(\s*(\S+)\s*\)',
        r'columns?\s*[=:].*wavelength[_\s]*\(?([aå]ngstrom|nm|um|µm|micron)\)?',
    ]
    
    for pattern in wl_patterns:
        match = re.search(pattern, header_lower)
        if match:
            result['wavelength_unit'] = _WAVELENGTH_NAMES.get(match.group(1).lower().strip('()[]'))
            break
    
    stated = _stated_flux_units(header_text)
    values = {value for _, value in stated}
    if None in values or len(values) > 1:
        result['flux_unreadable'] = ' and '.join(dict.fromkeys(text for text, _ in stated))
    elif values:
        result['flux_unit'], result['flux_scale'] = _flux_unit_and_scale(*values.pop())
    else:
        # no unit at all: a quantity name alone is erg/s/cm²/Å or erg/s/cm²/Hz
        result['flux_unit'] = next((name for pattern, name in _FLUX_NAMES if re.search(pattern, header_lower)), None)

    return result


# ---- Unit detection from data ----

def detect_wavelength_unit_from_range(wl: np.ndarray) -> Tuple[str, float, str]:
    """Infer the wavelength unit from the data range: (unit_name, conversion_factor, confidence)."""
    if wl.size < 2:
        return 'angstrom', 1.0, 'low'
    
    wl_min, wl_max = wl.min(), wl.max()
    wl_span = wl_max / max(wl_min, 1e-10)
    
    # Index grid detection: values are 0, 1, 2, ... N-1
    if wl_min < 1 and np.allclose(wl, np.arange(wl.size), atol=0.01):
        return 'index', 0.0, 'index_grid'
    
    # Near-index grid: starts at 0 or 1, uniform step ~1
    if wl_min < 10 and wl_max < len(wl) * 2 and np.allclose(np.diff(wl), 1.0, rtol=0.1):
        return 'index', 0.0, 'index_grid'
    
    # Angstroms: typical optical/IR range 100 - 1,000,000 Å
    if 500 <= wl_max <= 1e6 and wl_min >= 10:
        conf = 'high' if wl_min > 500 else 'medium'
        return 'angstrom', 1.0, conf
    
    # Nanometers: typical range 50 - 100,000 nm
    if 50 <= wl_max <= 1e5 and wl_min >= 5 and wl_max < 50000:
        return 'nm', 10.0, 'medium'
    
    # Micrometers: typical range 0.1 - 1000 µm
    if 0.05 <= wl_max <= 1000 and wl_min >= 0.01 and wl_max < 100:
        return 'um', 1e4, 'medium'
    
    # Centimeters: rare, radio wavelengths
    if 1e-5 <= wl_max <= 10 and wl_span < 1000:
        return 'cm', 1e8, 'low'
    
    # Meters: very rare
    if 1e-8 <= wl_max <= 0.1 and wl_span < 1000:
        return 'm', 1e10, 'low'
    
    # Default: assume Angstroms
    return 'angstrom', 1.0, 'low'


def detect_flux_unit_from_range(flux: np.ndarray) -> Tuple[str, float, str]:
    """Infer the flux unit from the data's magnitude: (flux_type, scaling_factor, confidence)."""
    flux_valid = flux[np.isfinite(flux) & (flux > 0)]
    if flux_valid.size == 0:
        return 'flam', 1.0, 'low'
    
    log_median = np.log10(np.median(flux_valid))
    
    # F_lambda in erg/cm²/s/Å: typical range 1e-17 to 1e-5 for stellar surfaces
    if -17 < log_median < -4:
        conf = 'high' if -15 < log_median < -6 else 'medium'
        return 'flam', 1.0, conf
    
    # F_nu in erg/cm²/s/Hz: typically 1e-30 to 1e-18
    if -32 < log_median < -18:
        return 'fnu', 1.0, 'low'
    
    # Jansky (1 Jy = 1e-23 erg/cm²/s/Hz): typically 1e-6 to 1e6 Jy
    if -6 < log_median < 6:
        if -1 < log_median < 2:
            return 'normalized', 1.0, 'low'
        return 'fnu', 1e-23, 'low'  # Assume Jansky
    
    # Very small values: possibly SI units (W/m²/Å)
    if log_median < -17:
        return 'flam', 1e3, 'low'  # W/m² to erg/cm²/s
    
    # Very large or normalized
    if log_median > 0:
        return 'normalized', 1.0, 'low'
    
    return 'flam', 1.0, 'low'


def own_flux_unit(filepath: str, header_text: str) -> Optional[Tuple[str, float]]:
    """The flux unit a spectrum's own header states, as (flux type, factor to erg/s/cm² per Å or Hz); None when it
    states none. ValueError naming the file when it states one that cannot be converted."""
    header_units = detect_units_from_header(header_text)
    if header_units['flux_unreadable']:
        raise ValueError(
            f"{filepath}: its header states a flux unit that cannot be converted: {header_units['flux_unreadable']}. "
            "The units read are erg/s/cm2 and W/m2 per A, nm, um or Hz, and Jy, each with an SI prefix (mJy) or a "
            "leading factor (1e-17 erg/s/cm2/A). Correct the header, or take the unit out of it and give the flux "
            "unit (flux_unit, --flux-unit).")
    if header_units['flux_unit'] is None:
        return None
    flux_type, flux_factor, _ = FLUX_UNITS[header_units['flux_unit']]
    return flux_type, flux_factor * header_units['flux_scale']


def every_header_states_flux_unit(txt_files: List[str]) -> bool:
    """Whether every spectrum still to standardize states its flux unit in its header. Every header is read, not a
    sample. ValueError (own_flux_unit) for the first one, in the order given, whose header states a unit that
    cannot be converted. As in a sample, a file with no spectrum to convert (no data, wavelengths that are only an
    index) does not count as stating none, and a file that cannot be opened is left for the cleaning to report.
    """
    every = True
    for filepath in txt_files:
        try:
            meta, header_text = _load_header(filepath)
        except OSError:
            continue
        if not meta.units_standardized and own_flux_unit(filepath, header_text) is None and every:
            unit_info = detect_units_single_file(filepath)  # reads the data; no more of them once one states none
            every = unit_info is None or unit_info.confidence == 'index_grid'
    return every


def detect_units_single_file(filepath: str) -> Optional[UnitInfo]:
    """Detect one file's units (for sampling); None if the file is invalid or already standardized."""
    meta, header_text = _load_header(filepath)
    
    if meta.units_standardized:
        return None
    
    wl, flux = read_text_spectrum(filepath)
    wl, flux = wl[wl > 0], flux[wl > 0]
    
    if wl.size < 2:
        return None
    
    header_units = detect_units_from_header(header_text)
    
    if header_units['wavelength_unit']:
        wl_unit = header_units['wavelength_unit']
        wl_factor = WAVELENGTH_FACTORS[wl_unit]
        wl_conf = 'high'
        wl_source = 'header'
    else:
        wl_unit, wl_factor, wl_conf = detect_wavelength_unit_from_range(wl)
        wl_source = 'range'
    
    own = own_flux_unit(filepath, header_text)
    if own is not None:
        flux_type, flux_factor = own
        flux_conf = 'high'
    else:
        flux_type, flux_factor, flux_conf = detect_flux_unit_from_range(flux)
    
    if wl_conf == 'high' and flux_conf == 'high':
        confidence = 'high'
    elif wl_conf in ('high', 'medium') and flux_conf in ('high', 'medium'):
        confidence = 'medium'
    elif wl_conf == 'index_grid':
        confidence = 'index_grid'
    else:
        confidence = 'low'
    
    return UnitInfo(
        wavelength_unit=wl_unit,
        wavelength_factor=wl_factor,
        flux_type=flux_type,
        flux_factor=flux_factor,
        confidence=confidence,
        detection_source=wl_source,
        flux_declared=header_units['flux_unit'] is not None,
    )


# ---- Spectral grid unit detection (sampled) ----

def detect_catalog_units(txt_files: List[str], sample_fraction: float = 0.10) -> Tuple[Optional[UnitInfo], Dict]:
    """Detect a grid's units from a sample of its spectrum files: (UnitInfo or None, stats_dict).

    Samples ``sample_fraction`` of the files (min 1, max 1000; _sample: evenly
    spaced through the sorted names, the same files on every run) and
    takes the most common wavelength unit and flux type as the grid's units.
    Whether the flux unit is declared (``flux_declared``) is read from every
    file's header instead (every_header_states_flux_unit, with its ValueError),
    so it is the same on every run; a spectrum whose own header states a flux
    unit or a wavelength unit is converted from that unit
    (clean._clean_spectrum), not the grid's.
    """
    if not txt_files:
        return None, {'error': 'no files'}
    flux_declared = every_header_states_flux_unit(txt_files)

    n_total = len(txt_files)
    n_sample = max(1, min(1000, int(n_total * sample_fraction)))
    
    sample_files = txt_files if n_sample >= n_total else _sample(txt_files, n_sample)
    detections, skipped_standardized, skipped_invalid, index_grids = _detect_sample(sample_files)
    stats = {
        'total_files': n_total,
        'sample_size': n_sample,
        'valid_detections': len(detections),
        'skipped_standardized': skipped_standardized,
        'skipped_invalid': skipped_invalid,
        'index_grids': index_grids,
    }
    
    if skipped_standardized == n_sample:
        stats['status'] = 'already_standardized'
        return None, stats
    
    if not detections:
        stats['status'] = 'no_valid_detections'
        return None, stats
    
    wl_units = Counter(d.wavelength_unit for d in detections)
    flux_types = Counter(d.flux_type for d in detections)
    consensus_wl = wl_units.most_common(1)[0][0]
    consensus_flux = flux_types.most_common(1)[0][0]
    
    wl_agreement = wl_units[consensus_wl] / len(detections)
    flux_agreement = flux_types[consensus_flux] / len(detections)
    
    stats.update(wavelength_consensus=consensus_wl, wavelength_agreement=f"{wl_agreement:.0%}",
                 flux_consensus=consensus_flux, flux_agreement=f"{flux_agreement:.0%}", status='success')
    
    if wl_agreement >= 0.9 and flux_agreement >= 0.9:
        confidence = 'catalog_high'
    elif wl_agreement >= 0.7 and flux_agreement >= 0.7:
        confidence = 'catalog_medium'
    else:
        confidence = 'catalog_low'
    
    catalog_units = UnitInfo(
        wavelength_unit=consensus_wl,
        wavelength_factor=WAVELENGTH_FACTORS[consensus_wl],
        flux_type=consensus_flux,
        flux_factor=_representative(detections, consensus_wl, consensus_flux).flux_factor,
        confidence=confidence,
        detection_source='catalog_consensus',
        flux_declared=flux_declared,
    )
    
    return catalog_units, stats


def _sample(txt_files: List[str], n: int) -> List[str]:
    """``n`` of the files, evenly spaced through their sorted names from the first: no draw, so the units found,
    and the best guess a stop message names, are the same on every run."""
    ordered = sorted(txt_files)
    return [ordered[i * len(ordered) // n] for i in range(n)]


def undeclared_flux_unit(txt_files: List[str], sample_fraction: float = 0.10) -> Optional[str]:
    """The best guess at the spectra's flux unit (a FLUX_UNITS name) when any of them
    does not declare it, as clean_model_dir would find; None when they all do, or have nothing to clean.
    ValueError when a header states a unit that cannot be converted (every_header_states_flux_unit).
    """
    catalog_units, _ = detect_catalog_units(txt_files, sample_fraction)
    if catalog_units is None or catalog_units.flux_declared:
        return None
    return _flux_unit_name(catalog_units)


def check_flux_unit(grid: str, txt_files: List[str], flux_unit: Optional[str] = None,
                    sample_fraction: float = 0.10) -> None:
    """Raise, before anything is copied, moved or cleaned, where clean_model_dir would stop on these spectra's flux
    unit: KeyError when flux_unit is not a FLUX_UNITS name (its conversion is looked up here), ValueError when any
    header states a unit that cannot be converted (with or without flux_unit), or when flux_unit is None while any
    of them does not declare theirs.
    """
    if flux_unit is not None:
        FLUX_UNITS[flux_unit]  # the conversion, looked up before any file is touched
    guess = undeclared_flux_unit(txt_files, sample_fraction)  # reads every header
    if guess is not None and flux_unit is None:
        raise ValueError(_undeclared_flux_unit_message(grid, guess))


def _undeclared_flux_unit_message(grid: str, guess: str) -> str:
    """The error for spectra that do not declare their flux unit: the best guess and how to pass one."""
    return (
        f"Flux unit of {grid} is not declared; best guess: '{guess}', {FLUX_UNITS[guess][2]} "
        f"({FLUX_GUESS_WHY}). Pass the unit as flux_unit='{guess}', or as another of "
        f"{', '.join(FLUX_UNITS)}, to clean_model_dir, SED.fetch or SED.import_grid; on the "
        f"command line, pass --flux-unit {guess} to sed-tools grids, rebuild or import. "
        "sed-tools asks for it when run in a terminal."
    )


def _flux_unit_name(unit_info: UnitInfo) -> str:
    """The FLUX_UNITS name of unit_info's flux unit; for a declared unit with a factor of its own, type and factor."""
    return next((name for name, (flux_type, factor, _) in FLUX_UNITS.items()
                 if (flux_type, factor) == (unit_info.flux_type, unit_info.flux_factor)),
                f"{unit_info.flux_type} x {unit_info.flux_factor:g}")


def _with_flux_unit(grid: str, unit_info: UnitInfo, flux_unit: Optional[str], *,
                    report: bool = True) -> UnitInfo:
    """unit_info with the caller's flux_unit if the spectra declare none; ValueError naming the best guess if none given.

    A declared unit is kept: a flux_unit given as well is not used, with a warning when report is True.
    """
    if unit_info.flux_declared:
        if flux_unit is not None and report:
            logger.warning("%s: the spectra declare their flux unit (%s); flux_unit=%r is not used",
                           grid, _flux_unit_name(unit_info), flux_unit)
        return unit_info
    if flux_unit is None:
        raise ValueError(_undeclared_flux_unit_message(grid, _flux_unit_name(unit_info)))
    flux_type, flux_factor, _ = FLUX_UNITS[flux_unit]
    return dataclasses.replace(unit_info, flux_type=flux_type, flux_factor=flux_factor, flux_declared=True)


def _detect_sample(sample_files: List[str]) -> Tuple[List[UnitInfo], int, int, int]:
    """Detect units in each sampled file: (detections, n_already_standardized, n_invalid, n_index_grids)."""
    detections = []
    skipped_standardized = skipped_invalid = index_grids = 0
    for filepath in sample_files:
        unit_info = detect_units_single_file(filepath)
        if unit_info is None:
            meta, _ = _load_header(filepath)
            if meta.units_standardized:
                skipped_standardized += 1
            else:
                skipped_invalid += 1
        elif unit_info.confidence == 'index_grid':
            index_grids += 1
        else:
            detections.append(unit_info)
    return detections, skipped_standardized, skipped_invalid, index_grids


def _representative(detections: List[UnitInfo], wl_unit: str, flux_type: str) -> UnitInfo:
    """The detection whose flux factor the grid uses: first with both consensus units, else with the wavelength one."""
    for d in detections:
        if d.wavelength_unit == wl_unit and d.flux_type == flux_type:
            return d
    return next(d for d in detections if d.wavelength_unit == wl_unit)


# ---- Unit conversion ----

def convert_to_standard_units(
    wl: np.ndarray,
    flux: np.ndarray,
    unit_info: UnitInfo
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert wavelength to Angstroms and flux to F_lambda (erg/cm²/s/Å)."""
    wl_ang = wl * unit_info.wavelength_factor
    flux_scaled = flux * unit_info.flux_factor
    
    if unit_info.flux_type in ('fnu', 'fnu_jy'):
        # F_nu (erg/cm²/s/Hz) → F_lambda (erg/cm²/s/Å)
        # F_lambda = F_nu * c / λ²
        with np.errstate(divide='ignore', invalid='ignore'):
            flux_flam = flux_scaled * SPEED_OF_LIGHT_ANGSTROM / (wl_ang ** 2)
            flux_flam = np.where(np.isfinite(flux_flam), flux_flam, 0.0)
    else:
        # Already F_lambda, or normalized (kept as it is: no physical conversion possible)
        flux_flam = flux_scaled
    
    return wl_ang, flux_flam


# ---- Validation ----

def validate_converted_spectrum(wl: np.ndarray, flux: np.ndarray) -> Tuple[bool, str]:
    """Whether a converted spectrum has sensible values: (ok, reason)."""
    if wl.size == 0 or flux.size == 0:
        return False, "empty arrays"
    
    if not np.all(np.isfinite(wl)):
        return False, "non-finite wavelengths"
    
    if wl.min() <= 0:
        return False, f"non-positive wavelength: {wl.min()}"
    
    # Flux can have some issues but shouldn't be all bad
    flux_valid = np.isfinite(flux)
    if np.sum(flux_valid) < len(flux) * 0.5:
        return False, f"too many non-finite flux values: {np.sum(~flux_valid)}/{len(flux)}"
    
    return True, "ok"
