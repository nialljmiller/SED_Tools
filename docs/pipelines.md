# Synthetic photometry in pipelines

`photometry_table` and `sed-tools photometry` turn a table of stars into a
table of magnitudes by the rules of [Photometry and zero points](photometry.md).
They need a local grid with its flux cube and the filter sets installed.

## `photometry_table`

```text
sed_tools.photometry_table(stars, grid, filters, systems=("AB",), *, model_root=None, filter_root=None,
                           vega_spectrum=None, fill_gaps=True) -> pandas.DataFrame
```

- `stars`: a DataFrame, a list of dicts or a dict of columns with `teff` (K),
  `logg` (dex) and `metallicity` (dex). A split grid's top folder also needs
  each extra axis (`alpha`; case and punctuation ignored). Other columns pass
  through.
- `grid`: a local grid's name, `<grid>/<variant>` or folder.
- `filters`: as for [`photometry`](photometry.md#naming-the-filters).
- `systems`: `"AB"`, `"ST"`, `"Vega"`
  ([zero points](photometry.md#magnitudes-from-a-spectrum));
  `vega_spectrum` comes before the curves' Vega zero points.
- Result: the input columns, then `<band>_<system>` (`G_AB`); a band name two
  sets share is prefixed (`Johnson/J_AB`).
- `radius` (R☉) and `distance` (pc) columns give apparent magnitudes;
  otherwise surface flux.
- Outside the grid: clamped, or ValueError with `fill_gaps=False`. A star the
  grid cannot interpolate gets NaN (`null` in JSON).

## `sed-tools photometry`

```text
sed-tools photometry STARS --grid GRID --filters F [F ...] [--system {AB,ST,Vega} ...] [--vega-sed PATH]
                     [--base DIR] [--filter-base DIR] [--no-fill-gaps] [--json]
```

Runs `photometry_table` on the CSV file `STARS` and writes CSV to stdout, or
with `--json` one record per star. `--grid`, `--filters`, `--system` (default
AB), `--vega-sed`, `--base`, `--filter-base`: the arguments `grid`, `filters`,
`systems`, `vega_spectrum`, `model_root`, `filter_root`. `--no-fill-gaps`:
`fill_gaps=False`.

## Running unattended

Every command except the two machine-learning menus runs without a terminal.
A failed command, whatever the error (a grid not installed, a failed
download, an unknown filter or a table it cannot use), prints one line,
`sed-tools: error: <message>`, on stderr and exits with status 1
([exit codes](cli.md#errors-and-exit-codes)).
