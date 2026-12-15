"""The MESA colors inlist lines that point MESA at a local spectral grid or filter set.

mesa_inlist_lines gives them; _print_mesa_inlist is the one place that prints them, after a download, a rebuild,
a combine, mesa_prepare and ``sed-tools mesa-path``. _line writes one line, also the ``vega_sed`` line of
``sed-tools vega``. MESA's ``&colors`` namelist reads a grid's folder as ``stellar_atm`` and a filter set's as
``instrument``. It reads a path that does not start with ``/`` relative to MESA_DIR, and opens
``<instrument>/<its last name>``, so the paths are absolute and have no trailing slash.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Union

from .cube.variants import _variant_paths
from .photometry import is_flam_csv


def _line(name: str, path) -> str:
    """``name = '<path>'``: the path absolute, and an apostrophe in it doubled, as a Fortran namelist string reads
    it."""
    quoted = os.path.abspath(os.path.expanduser(path)).replace("'", "''")
    return f"{name} = '{quoted}'"


def mesa_inlist_lines(path: Union[str, os.PathLike]) -> List[str]:
    """The MESA colors inlist line(s) for the spectral grid or filter set in folder ``path``.

    - A grid split into variants (``variants_index.csv``) gives ``stellar_atm = '<variant folder>'`` for each
      variant: MESA reads one variant, and cannot read the grid's own folder.
    - Any other grid (``lookup_table.csv``) gives ``stellar_atm = '<folder>'``.
    - A filter set (the MESA index file named after its folder) gives ``instrument = '<folder>'``.
    - A Vega spectrum, a file in the format of MESA's vega_flam.csv (known by its columns, not its name:
      :func:`sed_tools.photometry.is_flam_csv`), gives ``vega_sed = '<file>'``.

    Paths are absolute, as given (symlinks are not resolved), with no trailing slash; an apostrophe is doubled, as
    MESA's namelist reads it. ValueError for a path that is none of these, or that does not exist.
    """
    folder = Path(os.path.abspath(os.path.expanduser(path)))
    if not folder.exists():
        raise ValueError(f"{folder} does not exist, so MESA cannot read it")
    if folder.is_file() and is_flam_csv(folder):
        return [_line("vega_sed", folder)]
    if (folder / "variants_index.csv").is_file():
        return [_line("stellar_atm", folder / variant)
                for variant in _variant_paths(folder / "variants_index.csv")]
    if (folder / "lookup_table.csv").is_file():
        return [_line("stellar_atm", folder)]
    if (folder / folder.name).is_file():
        return [_line("instrument", folder)]
    raise ValueError(f"{folder} is neither a spectral grid (it has no lookup_table.csv) nor a filter set (it has "
                     f"no index file {folder.name}) nor a Vega spectrum (a file whose first line is "
                     "WAVELENGTH,FLUX), so MESA cannot read it")


def _print_mesa_inlist(path: Union[str, os.PathLike], every: bool = False) -> None:
    """Print ``The MESA colors inlist path for this is:`` and the lines; of four or more variants, the first two,
    ``…`` and the last, or with ``every`` (``sed-tools mesa-path``, which is asked for them) each one. Nothing for a
    folder MESA cannot read (a fetch whose bounds no spectrum meets leaves none)."""
    try:
        lines = mesa_inlist_lines(path)
    except ValueError:
        return
    print("\nThe MESA colors inlist path for this is:")
    for line in lines if every or len(lines) < 4 else [*lines[:2], "…", lines[-1]]:
        print(f"    {line}")
    if len(lines) > 1:
        print(f"  (one line per variant: MESA reads one, so use one of these {len(lines)}; "
              "variants_index.csv lists them)")
