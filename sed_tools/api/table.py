"""photometry_table: synthetic magnitudes for a table of stars in one call, for pipelines and for the MCP server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..cube.collision import _normalise_key
from ..photometry import (PC_TO_M, RSUN_TO_M, Spectrum, _warn_outside_sed, band_magnitude, load_spectrum,
                          photometric_system, vega_zero_point)


def photometry_table(
    stars: Any,
    grid: Union[str, os.PathLike],
    filters: Union[str, os.PathLike, Sequence[Any]],
    systems: Union[str, Sequence[str]] = ("AB",),
    *,
    model_root: Optional[Union[str, os.PathLike]] = None,
    filter_root: Optional[Union[str, os.PathLike]] = None,
    vega_spectrum: Union[None, Spectrum, str, os.PathLike] = None,
    fill_gaps: bool = True,
) -> pd.DataFrame:
    """Synthetic magnitudes of a table of stars, interpolated in one local spectral grid.

    Parameters
    ----------
    stars : DataFrame, list of dicts or dict of columns
        One row per star: ``teff`` (K), ``logg`` (dex) and ``metallicity`` ([M/H], dex); for a grid split by extra
        axes (alpha, ...), a column per axis, matched by name as ``SED.local`` matches its keywords; optionally
        ``radius`` (solar radii) and ``distance`` (parsecs). Every other column (an ID, say) is passed through.
    grid : str or path
        A local spectral grid: its name under ``model_root`` (``"Kurucz2003all"``, or ``"<grid>/<variant>"``), or
        its folder.
    filters : str, path or sequence
        What ``EvaluatedSED.photometry`` accepts: filter-set folders (``"GAIA"``, ``"Generic/Johnson"``), band
        names, curve files, ``FilterCurve`` objects or ``(name, path)`` pairs.
    systems : str or sequence of str
        "AB", "ST" and/or "Vega", ignoring case (``sed_tools.photometry.band_magnitude``).
    model_root, filter_root : path, optional
        The spectral-grid and filter directories (default: the configured ones).
    vega_spectrum : Spectrum or path, optional
        For "Vega": a Vega spectrum, which wins over the zero points the curves state.
    fill_gaps : bool
        True (the default) clamps a star outside the grid to its edge, as ``SED.local`` does; False raises
        ValueError.

    Returns
    -------
    DataFrame
        The input columns, then one column of magnitudes per band and system, named ``"<band>_<system>"``
        (``"G_AB"``, ``"Johnson/V_Vega"``), bands in the order the filters were given. With both ``radius`` and
        ``distance``, the magnitudes are apparent (``-5 log10(R/d)`` added); otherwise they are those of the
        surface flux, as the grids store it. A zero band flux gives ``inf``, a negative one NaN.
    """
    from . import SED

    table = pd.DataFrame(stars).copy()
    model = SED._grid_model(Path(model_root or SED._model_root) / grid, str(grid), filter_root, fill_gaps)
    curves = model._resolve_filters([filters] if isinstance(filters, (str, os.PathLike)) else list(filters))
    systems = [photometric_system(s) for s in ([systems] if isinstance(systems, str) else systems)]
    if vega_spectrum is not None and not isinstance(vega_spectrum, Spectrum):
        vega_spectrum = load_spectrum(os.fspath(vega_spectrum))
    zeros = {band: vega_zero_point(curve, vega_spectrum) for band, curve in curves.items()} if "Vega" in systems else {}
    axes = {_normalise_key(name) for name in model.extra_axes}
    extra = [column for column in table.columns if _normalise_key(str(column)) in axes]

    _warn_outside_sed(model.wavelengths, curves.values())
    rows = []
    for star in table.to_dict("records"):
        sed = model(star["teff"], star["logg"], star["metallicity"], **{str(c): star[c] for c in extra})
        rows.append({f"{band}_{system}": band_magnitude(sed.wavelength, sed.flux, curve, system, zeros.get(band))[1]
                     for band, curve in curves.items() for system in systems})
    magnitudes = pd.DataFrame(rows, index=table.index, columns=[f"{b}_{s}" for b in curves for s in systems])
    if {"radius", "distance"} <= set(table.columns):
        magnitudes = magnitudes.add(-5 * np.log10(table["radius"] * RSUN_TO_M / (table["distance"] * PC_TO_M)), axis=0)
    return pd.concat([table, magnitudes], axis=1)
