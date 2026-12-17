# Synthetic photometry in pipelines

`photometry_table` and `sed-tools photometry` turn a table of stars into a
table of magnitudes in one call, with the band integral, zero points and
detector conventions of [Photometry and zero points](photometry.md). They need
a local grid with its flux cube and the filter sets installed.

## `photometry_table`

```text
sed_tools.photometry_table(stars, grid, filters, systems=("AB",), *, model_root=None, filter_root=None,
                           vega_spectrum=None, fill_gaps=True) -> pandas.DataFrame
```

- `stars`: a DataFrame, a list of dicts or a dict of columns, one row per
  star, with `teff` (K), `logg` (dex) and `metallicity` ([M/H], dex). A split
  grid's top folder needs one column per extra axis, named as `SED.local`'s
  keywords (`alpha` for Kurucz2003all), with case and punctuation ignored
  (`alpha_fe` finds `[alpha/Fe]`); a variant folder needs none. Every other
  column is passed through unchanged.
- `grid`: a local grid's name under the grid directory, `<grid>/<variant>`
  or its folder.
- `filters`: anything [`photometry` accepts](photometry.md#naming-the-filters),
  read once for the whole table.
- `systems`: any of `"AB"`, `"ST"` and `"Vega"`
  ([zero points](photometry.md#magnitudes-from-a-spectrum)); `vega_spectrum`
  wins over the zero points the curves state, and Vega without any raises
  ValueError.
- The result is the input columns followed by one column per band and system,
  `<band>_<system>` (`G_AB`, `V_Vega`); a band name two given sets share is
  prefixed with its set (`Johnson/J_AB`).
- With both `radius` (R☉) and `distance` (pc) columns the magnitudes are
  apparent (−5 log₁₀(R/d) added); otherwise they are those of the surface flux
  (the Sun's G ≈ −38.5; at 10 pc its M_V ≈ 4.8).
- A star outside the grid is clamped to its edge (`fill_gaps=True`, as
  `SED.local`); `fill_gaps=False` raises ValueError. A star the grid cannot
  interpolate around empty points
  ([rule](python-api.md#loading-and-interpolating)) gets NaN in the table, an
  empty field in the CSV and `null` in JSON, with exit status 0.
- A band flux of zero gives an infinite magnitude and a negative one NaN.

## `sed-tools photometry`

```text
sed-tools photometry STARS --grid GRID --filters F [F ...] [--system {AB,ST,Vega} ...] [--vega-sed PATH]
                     [--base DIR] [--filter-base DIR] [--no-fill-gaps] [--json]
```

Runs `photometry_table` on a CSV file and writes CSV to stdout, or with
`--json` one JSON record per star.

| Option | Meaning |
|---|---|
| `STARS` | CSV file, one row per star, with the columns `photometry_table` reads |
| `--grid` | Local grid: its name, `<grid>/<variant>` or its folder |
| `--filters` | Filter sets, band names or curve files |
| `--system` | `AB` (default), `ST` and/or `Vega`, case ignored |
| `--vega-sed` | Vega spectrum for Vega magnitudes; it wins over the curves' zero points |
| `--base`, `--filter-base` | Grid and filter directories other than the configured ones |
| `--no-fill-gaps` | Stop with an error for a star outside the grid |

## Running unattended

Every `sed-tools` command except the two machine-learning menus
([Machine learning](ml.md#the-menus)) runs without a terminal. A failed
command, whatever the error (a grid that is not installed, a failed download,
an unknown filter or a table it cannot use), prints one line,
`sed-tools: error: <message>`, on stderr and exits with status 1; the other
exit statuses and `--json` are under
[Command line](cli.md#errors-and-exit-codes).
