"""lookup_table.csv: finding its columns, writing it, and rebuilding it from spectrum headers."""

import csv
import logging
import math
import os
from typing import Dict, Iterable, List, Optional, Union

from .header_parser import parse_header

logger = logging.getLogger(__name__)


# The column names find_*_column try, most preferred first
_TEFF_CANDIDATES  = ["teff", "t_eff", "t eff", "temperature", "temp"]
_LOGG_CANDIDATES  = ["logg", "log_g", "log(g)", "log g", "surface_gravity", "gravity"]
_META_CANDIDATES  = ["metallicity", "meta", "feh", "[fe/h]", "[m/h]", "m/h", "m_h", "mh",
                     "z", "zh", "zmet", "z/z0", "z/zo", "z/zsun"]
_FILE_CANDIDATES  = ["file_name", "filename", "file"]


def find_column(keys: "Iterable[str]", candidates: "List[str]") -> "Optional[str]":
    """The key in *keys* (column names, dict keys, ...) that matches the earliest of *candidates*.

    Matching ignores case; the key is returned as *keys* spells it, or None if none matches.
    """
    lc_map = {k.lower(): k for k in keys}
    return next((lc_map[c.lower()] for c in candidates if c.lower() in lc_map), None)


def find_teff_column(keys: "Iterable[str]") -> "Optional[str]":
    return find_column(keys, _TEFF_CANDIDATES)

def find_logg_column(keys: "Iterable[str]") -> "Optional[str]":
    return find_column(keys, _LOGG_CANDIDATES)

def find_metallicity_column(keys: "Iterable[str]") -> "Optional[str]":
    return find_column(keys, _META_CANDIDATES)

def find_file_column(keys: "Iterable[str]") -> "Optional[str]":
    return find_column(keys, _FILE_CANDIDATES)


# MESA splits each line of lookup_table.csv at every comma and knows no quotes, so no field may hold a comma or a
# line break; a double quote would open a quoted field for the readers that do know them.
_NOT_IN_A_FIELD = str.maketrans({",": ";", '"': "'", "\r": " ", "\n": " "})


def _field(value):
    """*value* as a table holds it: in text, a comma becomes a semicolon, a double quote an apostrophe and a line
    break a space, so that the line splits at its commas into one field per column."""
    return value.translate(_NOT_IN_A_FIELD) if isinstance(value, str) else value


def _fields(path, columns, rows, restval="") -> "List[list]":
    """Each of *rows* as its list of fields for *columns*. ValueError, naming *path*, for a spectrum's file name
    that MESA would split: the table cannot name the file differently from the folder."""
    file_column = find_file_column(columns)
    _refuse_names_mesa_would_split(path, (row.get(file_column) for row in rows))
    return [[_field(row.get(column, restval)) for column in columns] for row in rows]


def mesa_would_split(name) -> bool:
    """Whether *name* has a comma, a double quote or a line break, so that a table cannot hold it as it is."""
    return isinstance(name, str) and _field(name) != name


def _refuse_names_mesa_would_split(path, names) -> None:
    for name in names:
        if mesa_would_split(name):
            raise ValueError(f"{path} was not written: MESA cannot read the file name {name!r} from a lookup table "
                             "(it has a comma, a double quote or a line break). Rename the spectrum file.")


def _write_table(csv_file, header: str, fields) -> None:
    """The header line, then the rows of fields, none of them quoted (csv.Error for a field that would need it)."""
    csv_file.write(header)
    csv.writer(csv_file, quoting=csv.QUOTE_NONE, quotechar=None).writerows(fields)


def write_lookup_csv(
    records: "Union[Dict[str, List], List[Dict]]",
    path: "str",
    *,
    columns: "Optional[List[str]]" = None,
    comment: "bool" = True,
    restval="",
) -> "int":
    """Write a lookup table to *path* and return the number of data rows written.

    *records* is a column-major dict ``{column: [value, ...]}`` or a list of row dicts.
    The header row is '#'-prefixed, or a plain csv header with ``comment=False``.
    No field holds a comma, a double quote or a line break (see _field); ValueError
    for a spectrum's file name that does.
    *columns* gives the column order (default: the records' own), and *restval*
    is what a row without a column's key gets in that column.
    """
    if isinstance(records, dict):
        cols = columns or list(records.keys())
        n = len(records[cols[0]]) if cols else 0
        rows = [{c: records[c][i] for c in cols} for i in range(n)]
    else:
        rows = list(records)
        cols = columns or (list(rows[0].keys()) if rows else [])
        n = len(rows)

    fields = _fields(path, cols, rows, restval)
    with open(path, "w", newline="", encoding="utf-8") as f:
        header = ",".join(map(_field, cols))
        _write_table(f, f"#{header}\n" if comment else f"{header}\r\n", fields)

    logger.debug("Wrote lookup table: %s (%d rows)", path, n)
    return n


def write_lookup_frame(table, path, *, comment: "bool" = False) -> None:
    """Write the pandas *table* to *path* as a lookup table, under the rule of write_lookup_csv.

    Text in a column name or a value is written as _field gives it, after which pandas has nothing to quote;
    ValueError for a spectrum's file name MESA would split. Numbers and empty values are written as pandas
    writes them, so a table without such text is byte for byte what ``to_csv`` gave. The header row is
    '#'-prefixed with ``comment=True``.
    """
    file_column = find_file_column(table.columns)
    _refuse_names_mesa_would_split(path, table[file_column] if file_column else ())
    table = table.rename(columns=_field)
    text = table.select_dtypes(include=["object", "string"]).columns
    table[text] = table[text].map(_field)
    if not comment:
        table.to_csv(path, index=False)
        return
    with open(path, "w") as f:
        f.write("#" + ",".join(table.columns) + "\n")
        table.to_csv(f, index=False, header=False)


# parse_header gives these as NaN when a spectrum's header does not state them
_PARAMETERS = ("teff", "logg", "metallicity")


def _drop_unstated_parameter(rows, param, output_dir):
    """Remove *param* from every row if no spectrum states it; ValueError if only some do.

    A NaN column would make the flux-cube builder fail; a grid with no column for an axis is built with one node.
    """
    unstated = [row["file_name"] for row in rows if math.isnan(row[param])]
    if not unstated:
        return
    if len(unstated) < len(rows):
        raise ValueError(
            f"{len(unstated)} of {len(rows)} spectra in {output_dir} do not state {param} "
            f"in their headers: {', '.join(unstated)}. Fix or remove them, then rerun.")
    print(f"No spectrum in {output_dir} states {param}, so lookup_table.csv has no {param} column "
          f"(if the headers give it under a name SED_Tools does not read, name it {param} there, as in "
          f"'# {param} = <value>', and rerun).")
    for row in rows:
        del row[param]


def regenerate_lookup_table(
    model: Optional[str] = None,
    files: Optional[Iterable[str]] = None,
    output_dir: Optional[str] = None,
):
    """Write <output_dir>/lookup_table.csv from the headers of the given spectra.

    *files* defaults to every .txt in output_dir. A parameter (teff, logg,
    metallicity) that no spectrum states gets no column, e.g. logg and
    metallicity for a blackbody grid. A comma in a header's key or value is
    written as a semicolon (see _field), as MESA splits a line at every comma.
    Raises ValueError if only some spectra state a parameter or a file name
    has a comma, RuntimeError if there are no spectra, and OSError if
    one cannot be read.
    """
    if output_dir is None and isinstance(model, str) and os.path.isdir(model):
        output_dir = model
        model_name = os.path.basename(os.path.normpath(model))
    else:
        model_name = model if isinstance(model, str) else "unknown"

    if files is None:
        files = sorted(os.path.join(output_dir, name) for name in os.listdir(output_dir)
                       if name.lower().endswith(".txt"))
    files = list(files)
    if not files:
        raise RuntimeError(
            f"No spectra files found for model '{model_name}' in {output_dir}."
        )

    metadata_rows = []
    for file_path in files:
        row = parse_header(file_path)
        row["file_name"] = os.path.basename(file_path)
        metadata_rows.append(row)
    for param in _PARAMETERS:
        _drop_unstated_parameter(metadata_rows, param, output_dir)

    lookup_table_path = os.path.join(output_dir, "lookup_table.csv")
    header = ["file_name"] + sorted(set().union(*metadata_rows) - {"file_name"})
    fields = _fields(lookup_table_path, header, metadata_rows)
    with open(lookup_table_path, mode="w", newline="") as csv_file:
        _write_table(csv_file, "#" + ", ".join(map(_field, header)) + "\n", fields)
    print(f"Lookup table regenerated: {lookup_table_path}")
