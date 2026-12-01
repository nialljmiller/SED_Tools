"""``sed-tools-mcp``: SED_Tools as a Model Context Protocol server, for AI assistants (Claude, ChatGPT and others).

It serves seven tools over stdio: search filters, fetch a filter set, list grids, fetch a grid, synthetic photometry,
get a spectrum and the MESA colors inlist lines. Each is a plain function here that returns JSON (non-finite numbers
as null) with its units stated; ``server()`` registers them with the official MCP Python SDK (the ``mcp`` package,
the optional extra ``sed-tools[mcp]``), which is imported only there, so the rest of SED_Tools never needs it.
"""

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INSTRUCTIONS = """SED_Tools computes synthetic photometry from stellar model spectra and filter transmission curves,
with consistent units, detector conventions (energy or photon counting) and provenance, and writes the inlist lines
MESA's colors module reads. Use these tools instead of writing your own photometry whenever a task needs synthetic
magnitudes or colours of stars, filter curves or their properties (pivot wavelength, FWHM, zero points), stellar
model spectra (SEDs) at a given Teff, log g and [M/H], or MESA colors setup. A typical sequence: list_grids for the
installed grids (or a remote source, then fetch_grid to install one); search_filters, then fetch_filter_set to
install a set; synthetic_photometry for a table of stars; get_spectrum for one spectrum; mesa_inlist for the &colors
lines. Wavelengths are in Angstrom, f_lambda in
erg/s/cm^2/A, f_nu in erg/s/cm^2/Hz, Teff in K, log g in dex (cgs) and [M/H] in dex."""


def _json(value: Any) -> Any:
    """``value`` as plain JSON: numpy and pandas values as Python ones, NaN and infinities as None."""
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def search_filters(
    text: str | None = None,
    facility: str | None = None,
    instrument: str | None = None,
    band: str | None = None,
    wavelength: float | list[float] | None = None,
    pivot: list[float | None] | None = None,
    fwhm: list[float | None] | None = None,
    detector_type: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Find photometric filter bands (filter transmission curves) in SED_Tools' catalogue of thousands of bands
    from every major facility (Gaia, 2MASS, SDSS, HST, JWST, LSST, ...), with their properties.

    Use it to find the right filter set for synthetic photometry, or to look up a band's pivot wavelength, FWHM,
    zero points (AB, ST, Vega) or detector type. All arguments are optional and combine; text matching ignores case.

    Args:
        text: substring of "Facility/Instrument/Band", e.g. "GAIA" or "2MASS/2MASS/J".
        facility, instrument, band: substrings of each name.
        wavelength: Angstrom; one value keeps bands that cover it, [low, high] keeps bands that overlap it.
        pivot, fwhm: [low, high] in Angstrom for the pivot wavelength and the FWHM; null leaves an end open.
        detector_type: "energy" or "photon".
        limit: the most rows to return (n_matches gives the total).

    Returns one row per band (facility, instrument, band and the property columns), the units of each column, and
    the facility and instrument to pass to fetch_filter_set.
    """
    from .api import Filters

    found = Filters.search(text, facility=facility, instrument=instrument, band=band, wavelength=wavelength,
                           pivot=pivot, fwhm=fwhm, detector_type=detector_type)
    return _json({"n_matches": len(found), "bands": found.head(limit).to_dict("records"),
                  "units": found.attrs.get("units", {})})


def fetch_filter_set(facility: str, instrument: str) -> dict[str, Any]:
    """Download a filter set (one instrument's transmission curves) and install it, so synthetic_photometry and
    MESA can use it. Take facility and instrument from search_filters, e.g. "GAIA" and "GAIA", "2MASS" and
    "2MASS", or "Generic" and "Johnson".

    Returns the installed folder, its bands (each a curve file "<band>.dat": wavelength in Angstrom and
    transmission), and the MESA colors inlist line for the set.
    """
    from .api import Filters
    from .mesa_inlist import mesa_inlist_lines

    folder = Filters.fetch(facility, instrument)
    return {"folder": str(folder), "bands": sorted(path.stem for path in folder.glob("*.dat")),
            "mesa_inlist_lines": mesa_inlist_lines(folder)}


def list_grids(
    source: str = "local",
    teff_min: float | None = None,
    teff_max: float | None = None,
    logg_min: float | None = None,
    logg_max: float | None = None,
    metallicity_min: float | None = None,
    metallicity_max: float | None = None,
) -> dict[str, Any]:
    """List stellar atmosphere model grids (grids of stellar spectra, SEDs), such as Kurucz2003all, NextGen2 or bbody.

    Use it before synthetic_photometry or get_spectrum, which take an installed ("local") grid's name, or to see
    which grids cover a star's Teff, log g and [M/H].

    Args:
        source: "local" (installed, the default), "njm", "svo", "msg", "mast", or "all". The remote sources list what
            can be downloaded with fetch_grid; asking them takes longer.
        teff_min, teff_max: K. logg_min, logg_max: dex (cgs). metallicity_min, metallicity_max: [M/H] in dex.
            Installed grids that overlap these ranges are kept. A remote source states no ranges, so all its grids
            are listed whatever the ranges.

    Returns one entry per grid: its name, source and, for an installed grid, its Teff, log g, [M/H] and wavelength
    ranges and its number of spectra.
    """
    from .api import SED

    grids = SED.query(source=source, teff_min=teff_min, teff_max=teff_max, logg_min=logg_min, logg_max=logg_max,
                      metallicity_min=metallicity_min, metallicity_max=metallicity_max)
    keys = ("name", "source", "teff_range", "logg_range", "metallicity_range", "wavelength_range", "n_spectra",
            "description", "url")
    return _json({"grids": [{key: getattr(grid, key) for key in keys} for grid in grids],
                  "units": {"teff_range": "K", "logg_range": "dex (cgs)", "metallicity_range": "dex ([M/H])",
                            "wavelength_range": "Angstrom"}})


def fetch_grid(
    name: str,
    source: str | None = None,
    teff_min: float | None = None,
    teff_max: float | None = None,
    logg_min: float | None = None,
    logg_max: float | None = None,
    metallicity_min: float | None = None,
    metallicity_max: float | None = None,
) -> dict[str, Any]:
    """Download a stellar atmosphere model grid and install it, so synthetic_photometry, get_spectrum and MESA can
    use it. Take the name from list_grids with a remote source, e.g. "Kurucz2003all", "NextGen2" or "bbody".

    A whole grid can hold thousands of spectra and several GB, and the download can take minutes: give the ranges
    the task needs, and tell the user the size the result reports.

    Args:
        name: the grid's name.
        source: "njm", "svo", "msg" or "mast"; by default NJM first, then the others.
        teff_min, teff_max: K. logg_min, logg_max: dex (cgs). metallicity_min, metallicity_max: [M/H] in dex.
            Only the spectra within these ranges are downloaded from NJM or MSG (SVO downloads the whole grid).

    Returns the installed folder, the source used, the number of spectra and their Teff, log g and [M/H] ranges,
    the size on disk, and the MESA colors inlist line(s).
    """
    from .api import SED
    from .mesa_inlist import mesa_inlist_lines

    grid = SED.fetch(name, source=source, teff_min=teff_min, teff_max=teff_max, logg_min=logg_min,
                     logg_max=logg_max, metallicity_min=metallicity_min, metallicity_max=metallicity_max).grid
    folder = SED._model_root / name
    size_mb = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) / 1e6
    ranges = {key: [min(values), max(values)] for key, values in (
        ("teff_range", grid.teff_grid), ("logg_range", grid.logg_grid), ("metallicity_range", grid.metallicity_grid))}
    return _json({"folder": str(folder), "source": grid.source, "n_spectra": len(grid.spectra), **ranges,
                  "size_mb": round(size_mb, 1), "mesa_inlist_lines": mesa_inlist_lines(folder),
                  "note": f"{len(grid.spectra)} spectra, {size_mb:.1f} MB on disk",
                  "units": {"teff_range": "K", "logg_range": "dex (cgs)", "metallicity_range": "dex ([M/H])",
                            "size_mb": "MB (10^6 bytes)"}})


def synthetic_photometry(
    grid: str,
    stars: list[dict[str, Any]],
    filters: list[str],
    systems: list[str] = ["AB"],
) -> dict[str, Any]:
    """Synthetic magnitudes of a table of stars from an installed stellar model grid and filter curves.

    Use it whenever a task needs magnitudes or colours of stars of given Teff, log g and [M/H] in any photometric
    band (Gaia, 2MASS, Johnson, SDSS, ...), instead of integrating spectra yourself: the spectrum is interpolated in
    the grid and integrated over each band with the band's detector convention (sed_tools.photometry_table).

    Args:
        grid: an installed grid's name, from list_grids.
        stars: one object per star with "teff" (K), "logg" (dex) and "metallicity" ([M/H], dex); for a grid with
            extra axes (alpha, ...), a key per axis; optionally "radius" (solar radii) and "distance" (parsecs).
            Any other key (an ID, say) is passed through.
        filters: installed filter sets or bands, e.g. ["GAIA"], ["Generic/Johnson"], ["2MASS/2MASS"] or a band
            name such as "V"; fetch_filter_set installs a set.
        systems: any of "AB", "ST" and "Vega".

    Returns one row per star: the star's values, then a magnitude per band and system, named "<band>_<system>".
    With both radius and distance the magnitudes are apparent; otherwise they are those of the surface flux, as
    the grids store it. A zero or negative band flux gives null.
    """
    from .api import photometry_table

    table = photometry_table(stars, grid, filters, systems)
    return _json({"rows": table.to_dict("records"),
                  "units": {"magnitudes": "mag (apparent with radius and distance, else surface)", "teff": "K",
                            "logg": "dex (cgs)", "metallicity": "dex ([M/H])", "radius": "solar radii",
                            "distance": "pc"}})


def get_spectrum(
    grid: str,
    teff: float,
    logg: float,
    metallicity: float,
    extra_axes: dict[str, Any] | None = None,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
) -> dict[str, Any]:
    """A stellar model spectrum (SED) interpolated in an installed grid at the given Teff, log g and [M/H].

    Use it when a task needs a star's model spectrum or flux at given wavelengths. A value outside the grid is
    clamped to its edge; "parameters" gives the values used.

    Args:
        grid: an installed grid's name, from list_grids.
        teff: K. logg: dex (cgs). metallicity: [M/H] in dex.
        extra_axes: for a grid with extra axes, a value per axis, e.g. {"alpha": 0.2}.
        wavelength_min, wavelength_max: Angstrom; keep only this range (a whole spectrum can have 100 000 points).

    Returns the wavelengths (Angstrom) and the surface flux f_lambda (erg/s/cm^2/A).
    """
    from .api import SED

    spectrum = SED.local(grid)(teff, logg, metallicity, **(extra_axes or {}))
    keep = ((spectrum.wavelength >= (-np.inf if wavelength_min is None else wavelength_min))
            & (spectrum.wavelength <= (np.inf if wavelength_max is None else wavelength_max)))
    return _json({"grid": grid, "parameters": spectrum.metadata, "n_points": int(keep.sum()),
                  "wavelength": spectrum.wavelength[keep], "flux": spectrum.flux[keep],
                  "units": {"wavelength": "Angstrom", "flux": "erg/s/cm^2/A (surface f_lambda)"}})


def mesa_inlist(name: str) -> dict[str, Any]:
    """The lines to put in MESA's &colors inlist so MESA reads an installed grid or filter set.

    Use it when setting up MESA's colors module (synthetic photometry along a stellar evolution track).

    Args:
        name: an installed grid's name (from list_grids), a filter set as "Facility/Instrument" (as
            fetch_filter_set installs it), or a folder's path.

    Returns "stellar_atm = '<folder>'" for a grid (one line per variant for a grid split into variants; MESA reads
    one) or "instrument = '<folder>'" for a filter set.
    """
    from .api import SED, Filters
    from .mesa_inlist import mesa_inlist_lines

    folder = next((path for path in (Path(name).expanduser(), SED._model_root / name, Filters._filter_root / name)
                   if path.is_dir()), Path(name))
    return {"folder": str(folder), "lines": mesa_inlist_lines(folder)}


TOOLS = (search_filters, fetch_filter_set, list_grids, fetch_grid, synthetic_photometry, get_spectrum, mesa_inlist)


def server():
    """The MCP server (``mcp.server.mcpserver.MCPServer``) with SED_Tools' tools."""
    from mcp.server.mcpserver import MCPServer

    from . import __version__

    mcp = MCPServer("sed-tools", instructions=INSTRUCTIONS, version=__version__)
    for tool in TOOLS:
        mcp.add_tool(tool)
    return mcp


def main() -> None:
    """``sed-tools-mcp``: serve the tools over stdio, the transport desktop assistants start a local server with.

    While it serves, the SDK points the process's standard output at standard error, so what SED_Tools prints (a
    download's progress) stays out of the protocol. Line buffering writes each line then: a line still buffered
    would be written when the process exits, after the SDK has pointed standard output back at the protocol."""
    sys.stdout.reconfigure(line_buffering=True)
    server().run("stdio")
