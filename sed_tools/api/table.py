"""photometry_table: synthetic magnitudes for a table of stars in one call, for pipelines."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..cube.collision import _normalise_key
from ..photometry import (PC_TO_M, RSUN_TO_M, Spectrum, _warn_outside_sed, band_magnitude, load_spectrum,
                          photometric_system, vega_zero_point)


#: the columns every table of stars needs
_STAR = ("teff", "logg", "metallicity")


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
        surface flux, as the grids store it. A zero band flux gives ``inf``, a negative one NaN. Inside its ranges
        a grid has no spectrum at some points (combinations of Teff, log g and [M/H]). A star whose interpolation
        would use such a point gets the linear interpolation over the filled corners of its cell, and NaN where
        they carry less than half of the cell's linear weight (as on the empty point itself), whatever
        ``fill_gaps`` is.

    Raises
    ------
    ValueError
        A table without one of the three columns, or with a column named as a magnitude column of the result; and
        a star whose ``teff``, ``logg`` or ``metallicity`` is blank or not a number, or that the grid refuses
        (``fill_gaps=False``), named by its place in the table (counted from 1). No table is returned.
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

    names = [f"{band}_{system}" for band in curves for system in systems]
    missing = [column for column in _STAR if column not in table.columns]
    if missing:
        raise ValueError(f"The table of stars has no {' or '.join(missing)} column: it needs {', '.join(_STAR)} "
                         f"(its columns: {', '.join(map(str, table.columns)) or 'none'})")
    given = {_normalise_key(str(column)) for column in extra}
    if len(given) < len(axes):  # a table has columns, not keywords: say what the table (or --grid) needs
        absent = ", ".join(name for name in model.extra_axes if _normalise_key(name) not in given)
        raise ValueError(f"The table of stars has no {absent} column, and {model.name} is split by "
                         f"{model._extra_axes_text()}: add a column of that name with each star's value, or give "
                         f"one variant as the grid ({grid}/<variant folder>)")
    repeated = [name for name in names if name in table.columns]
    if repeated:
        raise ValueError(f"The table of stars already has a column named {', '.join(repeated)}, which is the name "
                         "of a magnitude column of the result: rename it")

    _warn_outside_sed(model.wavelengths, curves.values())
    rows = []
    for number, star in enumerate(table.to_dict("records"), 1):
        try:
            point = [float(star[column]) for column in _STAR]
            if not np.isfinite(point).all():
                raise ValueError(f"{', '.join(_STAR)} must each be a number")
            sed = model(*point, **{str(c): star[c] for c in extra})
        except (TypeError, ValueError) as exc:
            given = ", ".join(f"{column}={star[column]!r}" for column in _STAR)
            raise ValueError(f"Star {number} of the table ({given}): {exc}") from exc
        rows.append({f"{band}_{system}": band_magnitude(sed.wavelength, sed.flux, curve, system, zeros.get(band))[1]
                     for band, curve in curves.items() for system in systems})
    magnitudes = pd.DataFrame(rows, index=table.index, columns=names)
    if {"radius", "distance"} <= set(table.columns):
        magnitudes = magnitudes.add(-5 * np.log10(table["radius"] * RSUN_TO_M / (table["distance"] * PC_TO_M)), axis=0)
    return pd.concat([table, magnitudes], axis=1)
