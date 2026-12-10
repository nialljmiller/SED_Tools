# Synthetic photometry in pipelines

This page is for scripts, survey pipelines and batch jobs that turn a table
of stars into a table of magnitudes. Every `sed-tools` command except the two
ML menus can run unattended. One Python call, `photometry_table`, or one
command,
`sed-tools photometry`, does the work. Both use the band integral, the zero points and each curve's
detector convention that the rest of SED_Tools uses
([Photometry and zero points](photometry.md)), so a pipeline does not need its
own.

## The data

A pipeline needs a local spectral grid with its flux cube and the filter sets.
Download them once (about 110 MB here):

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
DataFrame.

- `stars` is a DataFrame, a list of dicts or a dict of columns, with one
  row per star. It needs `teff` (K), `logg` (dex) and `metallicity` ([M/H],
  dex). A grid split by extra axes needs one column per axis, named as
  `SED.local` names its keywords (`alpha` for Kurucz2003all). A variant
  folder (`"Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s"`)
  needs none. Every other column (a name, an ID) is passed through unchanged.
- `grid` is a local grid's name under the grid directory, or its folder.
- `filters` are filter sets (`"GAIA"`, `"Generic/Johnson"`), band names,
  curve files or `FilterCurve` objects, as `photometry` accepts them
  ([Photometry and zero points](photometry.md)).
- `systems` are any of `"AB"` (3631 Jy, on the band-averaged f_ν),
  `"ST"` (3.631e-9 erg/s/cm²/Å, on f_λ) and `"Vega"` (the band's Vega zero
  point, on f_λ). For Vega, a `vega_spectrum` wins over the zero point the
  curve states in its header or in the `properties.json` that an NJM download
  saves. With none of them, the call raises ValueError.

The output has the input columns, then one column of magnitudes per band and
system, named `<band>_<system>` (`G_AB`, `V_Vega`). A band name that two of
the given sets share is prefixed with its set (`Johnson/J_AB`).

- With both `radius` and `distance` columns, the magnitudes are apparent,
  with `-5 log10(R/d)` added to those of the surface flux.
- Without them, they are the magnitudes of the surface flux, as the grids
  store it (the Sun's is G ≈ −38.5).
- A star outside the grid is clamped to the grid's edge (`fill_gaps=True`, as
  `SED.local`). `fill_gaps=False` raises ValueError instead.
- Inside its ranges a grid has no spectrum at some points (43 % of
  Kurucz2003all's Teff, log g and [M/H] combinations, mostly low log g at
  high Teff). A star whose interpolation would use such an empty point is
  not interpolated with the cubic rule. It gets the linear interpolation
  inside its own cell (the grid points directly around it), over the
  corners of the cell that have a spectrum. Where those corners carry less
  than half of the cell's linear weight, which includes a star on an empty
  point, it gets no value: NaN in the table, an empty field in the CSV and
  `null` with `--json`, with exit status 0. Kurucz at 20,000 K, where
  log g 2.5 is empty, gives the log g 3.0 spectrum from log g 2.75 up and no
  value below 2.75. Every other star keeps the cubic interpolation.
  `fill_gaps` does not change this.
  `sed-tools coverage` gives a grid's fill fraction and plots where it
  has spectra ([Spectral grids](grids.md#coverage)).
- A band flux of zero gives an infinite magnitude and a negative one NaN.

The Sun at 10 pc, for example, gives the absolute magnitude M_V ≈ 4.8:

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
| `--vega-sed PATH` | Vega spectrum for Vega magnitudes, which wins over the curves' zero points |
| `--base DIR`, `--filter-base DIR` | Grid and filter directories other than the configured ones |
| `--no-fill-gaps` | Stop with an error for a star outside the grid |
| `--json` | One JSON record per star on stdout |

## Running unattended

Every `sed-tools` command except the two ML menus (`ml_completer`, and
`ml_generator` without `--auto`) runs without a terminal (in a pipeline, a
cron job or a batch system), and its exit status says how it ended. The two
ML menus ask questions that no option answers, so without a terminal they
stop with exit status 2. Their message names what to use instead: the
Python interface (`SED.ml_completer()` with `train`, `load` and `extend`;
`SED.ml_generator()` with `train`, `load`, `generate` and
`generate_with_outputs`; `MLGenerator.list_models()`) or the interactive
menu, which `sed-tools` with no command opens. For unattended ML work use
the Python interface or `ml_generator --auto`
([Machine learning](ml.md)); both keep trained models in
`~/.sed_tools/data/stellar_models/models/`, where the menus also keep them
(`--models-dir` names another folder).

| Exit status | Meaning |
|---|---|
| 0 | Done |
| 1 | The command failed: one line, `sed-tools: error: <message>`, on stderr, whatever the error (a grid that is not installed, a download that failed, an unknown filter) |
| 2 | A usage error (an unknown option or value), or a command that would have asked a question with no terminal to answer it |

`SED_TOOLS_DEBUG=1` adds the Python traceback to an error.

```bash
sed-tools photometry stars.csv --grid NoSuchGrid --filters GAIA > /dev/null; echo "exit $?"
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA --system XY; echo "exit $?"
```

With `--json`, stdout holds only the result, as one JSON document, and the
progress lines go to stderr. NaN and infinite numbers (a band that the
spectrum does not reach) are written as `null`, so any JSON parser reads the
output. The commands that take `--json` are listed on the
[Command line](cli.md) page, among them `photometry`, `filters`,
`filters-info`, `vega`, `mesa-path`, `coverage` and `config`.

```bash
sed-tools vega --json
sed-tools mesa-path ~/.sed_tools/data/filters/GAIA/GAIA --json
sed-tools config --json
```

In Python, the same data come from the calls in the
[Python API](python-api.md) table (`Filters.fetch_vega()`,
`sed_tools.mesa_inlist_lines(path)`, `SED.coverage(name)`).
