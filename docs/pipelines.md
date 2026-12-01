# Synthetic photometry in pipelines

This page is for scripts, survey pipelines and batch jobs: a table of stars
in, a table of magnitudes out, with every command able to run unattended.
The same work is done by one Python call, `photometry_table`, and by one
command, `sed-tools photometry`. Both use the band integral, the zero points
and each curve's detector convention that the rest of SED_Tools uses
([Photometry and zero points](photometry.md)), so a pipeline does not need its
own.

## The data

A pipeline needs a local spectral grid with its flux cube, and the filter sets.
These are downloaded once (about 110 MB here):

```bash
sed-tools filters GAIA/GAIA
sed-tools filters Generic/Johnson
sed-tools vega
sed-tools grids --source njm --grids Kurucz2003all --teff 4000 8000 --logg 3 5
```

Without a terminal, `sed-tools grids` needs `--grids` and takes the whole grid
unless a cut is given ([Spectral grids](grids.md)).

## One call from Python

```python
import pandas as pd
from sed_tools import photometry_table

stars = pd.DataFrame({
    "name":        ["Sun", "K dwarf", "F star"],
    "teff":        [5777, 4500, 6500],      # K
    "logg":        [4.44, 4.6, 4.2],        # dex (cgs)
    "metallicity": [0.0, -0.5, 0.2],        # [M/H], dex
    "alpha":       [0.0, 0.2, 0.0],         # Kurucz2003all's extra axis, [alpha/M]
    "radius":      [1.0, 0.7, 1.4],         # solar radii
    "distance":    [10.0, 50.0, 120.0],     # parsecs
})
mags = photometry_table(stars, "Kurucz2003all", ["GAIA", "Generic/Johnson"], systems=["AB", "Vega"])
print(mags[["name", "G_Vega", "Gbp_Vega", "Grp_Vega", "V_Vega", "G_AB"]].round(3))
mags.to_csv("magnitudes.csv", index=False)
```

`photometry_table(stars, grid, filters, systems=("AB",), *, model_root=None,
filter_root=None, vega_spectrum=None, fill_gaps=True)` returns a pandas
DataFrame:

- **`stars`** is a DataFrame, a list of dicts or a dict of columns, with one
  row per star. It needs `teff` (K), `logg` (dex) and `metallicity` ([M/H],
  dex). A grid split by extra axes needs one column per axis, named as
  `SED.local` names its keywords (`alpha` for Kurucz2003all); a variant
  folder (`"Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s"`)
  needs none. Every other column (a name, an ID) is passed through unchanged.
- **`grid`** is a local grid's name under the grid directory, or its folder.
- **`filters`** are filter sets (`"GAIA"`, `"Generic/Johnson"`), band names,
  curve files or `FilterCurve` objects, as `photometry` accepts them
  ([Photometry and zero points](photometry.md)).
- **`systems`** are any of `"AB"` (3631 Jy, on the band-averaged f_ν),
  `"ST"` (3.631e-9 erg/s/cm²/Å, on f_λ) and `"Vega"` (the band's Vega zero
  point, on f_λ). For Vega, a `vega_spectrum` wins over the zero point the
  curve states, which in turn is taken from its header or from the
  `properties.json` that an NJM download saves; without any of them,
  ValueError.
- **The output** is the input columns, then one column of magnitudes per band
  and system, named `<band>_<system>` (`G_AB`, `V_Vega`). A band name that
  two of the given sets share is prefixed with its set (`Johnson/J_AB`).
- **Surface or apparent.** With both `radius` and `distance` columns, the
  magnitudes are apparent: `-5 log10(R/d)` is added to those of the surface
  flux. Without them, they are the magnitudes of the surface flux, as the
  grids store it (the Sun's is G ≈ −38.5).
- **Outside the grid**, a star is clamped to the grid's edge
  (`fill_gaps=True`, as `SED.local`). `fill_gaps=False` raises ValueError
  instead.
- A band flux of zero gives an infinite magnitude and a negative one NaN.

Hence, the Sun at 10 pc gives the absolute magnitude M_V ≈ 4.8:

```python
from sed_tools import photometry_table

sun = photometry_table([{"teff": 5777, "logg": 4.44, "metallicity": 0.0, "alpha": 0.0,
                         "radius": 1.0, "distance": 10.0}],
                       "Kurucz2003all", "Generic/Johnson", "Vega")
print(round(sun["V_Vega"][0], 2))
assert abs(sun["V_Vega"][0] - 4.8) < 0.1
```

## One command

`sed-tools photometry` does the same from a CSV file. It writes CSV to stdout,
or JSON with `--json`:

```bash
cat > stars.csv <<'EOF'
name,teff,logg,metallicity,alpha,radius,distance
Sun,5777,4.44,0.0,0.0,1.0,10.0
K dwarf,4500,4.6,-0.5,0.2,0.7,50.0
EOF
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA Generic/Johnson --system AB Vega > magnitudes.csv
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA --system Vega --json
```

| Option | Meaning |
|---|---|
| `STARS` | CSV file, one row per star, with the columns `photometry_table` reads |
| `--grid NAME` | Local grid: its name, `<grid>/<variant>` or its folder |
| `--filters F ...` | Filter sets, band names or curve files |
| `--system S ...` | `AB` (default), `ST` and/or `Vega`, case ignored |
| `--vega-sed PATH` | Vega spectrum for Vega magnitudes; it wins over the curves' zero points |
| `--base DIR`, `--filter-base DIR` | Grid and filter directories other than the configured ones |
| `--no-fill-gaps` | Stop with an error for a star outside the grid |
| `--json` | One JSON record per star on stdout |

## Running unattended

Every `sed-tools` command runs without a terminal (in a pipeline, a cron job
or a batch system), and its exit status says how it ended:

| Exit status | Meaning |
|---|---|
| 0 | Done |
| 1 | The command failed: `sed-tools: error: <message>` on stderr (a grid that is not installed, a download that failed, an unknown filter) |
| 2 | A usage error (an unknown option or value), or a command that would have asked a question with no terminal to answer it |

`SED_TOOLS_DEBUG=1` adds the Python traceback to an error.

```bash
sed-tools photometry stars.csv --grid NoSuchGrid --filters GAIA > /dev/null; echo "exit $?"
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA --system XY; echo "exit $?"
```

With `--json`, stdout holds only the result, as one JSON document, and the
progress lines go to stderr. NaN and infinite numbers (a band that the
spectrum does not reach) are written as `null`, so any JSON parser reads the
output. Every command that prints a result takes `--json`
([Command line](cli.md)): among them `photometry`, `filters`, `filters-info`,
`vega`, `mesa-path`, `coverage` and `config`.

```bash
sed-tools vega --json
sed-tools mesa-path ~/.sed_tools/data/filters/GAIA/GAIA --json
sed-tools config --json
```

In Python, the same data come from the calls in the
[Python API](python-api.md) table (`Filters.fetch_vega()`,
`sed_tools.mesa_inlist_lines(path)`, `SED.coverage(name)`).

## From an AI assistant

The MCP server's `synthetic_photometry` tool calls `photometry_table`, so an
assistant gets the same numbers ([AI assistants](ai-assistants.md)).
