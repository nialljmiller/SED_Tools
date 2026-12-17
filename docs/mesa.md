# MESA

MESA's `colors` module reads grids, filter sets and the Vega spectrum where
SED_Tools writes them; nothing needs copying.

## The inlist lines

Every download, `rebuild`, `combine`, `import`, `filters-compose`,
`filters-combine` and `mesa_prepare` prints the `&colors` lines:

```text
The MESA colors inlist path for this is:
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s'
  (one line per variant: MESA reads one, so use one of these 2; variants_index.csv lists them)
```

- Keys: `instrument` (an instrument folder holding the index file named after
  it), `stellar_atm` (a folder with `flux_cube.bin` and `lookup_table.csv`)
  and `vega_sed` (for `mag_system = 'Vega'`), with `use_colors = .true.`.
- Paths are absolute, single-quoted, without a trailing slash, with an
  apostrophe doubled.
- With four or more variants, the first two and the last are printed.
- Limits: `stellar_atm` 239 characters; `instrument` 255 minus its longest
  curve file name.
- MESA's defaults: `distance` 10 pc (absolute magnitudes), `mag_system`
  `'Vega'`.

## `mesa-path`

```text
sed-tools mesa-path PATH [--json]
sed_tools.mesa_inlist_lines(path) -> list of lines
```

Prints the line(s) for a grid, each variant of a split grid, a filter set, a
product or a Vega spectrum (first line `WAVELENGTH,FLUX`). Anything else:
exit 1 (ValueError in Python).

## The Vega spectrum

```text
sed-tools vega [--out DIR] [--json]
```

Downloads NJM's `vega_flam.csv`, identical to MESA's, to
`~/.sed_tools/data/vega/` (or `--out`) and prints the `vega_sed` line; without
NJM, from SED_Tools' GitHub repository. `Filters.fetch_vega()` returns the
path.

## Grids split into variants

- `stellar_atm` names one variant folder of a
  [split grid](grids.md#split-grids-and-the-all-axes-cube), never its top
  folder (the one with `variants_index.csv`).
- Do not copy a split grid into `$MESA_DIR/data/colors_data/stellar_models/`.

## `mesa_prepare`

```text
sed-tools mesa_prepare [--grid NAME] [--variant FOLDER] [--output DIR] [--base DIR]
```

- Exports one variant as a self-contained folder (`flux_cube.bin`,
  `lookup_table.csv`, real copies of the spectra) and prints its
  `stellar_atm` line. An unsplit grid is not exported.
- `--grid` (also `--model`), `--variant` (a folder in `variants_index.csv`),
  `--output`: asked for if not given. Stops before writing if a file is
  missing or the cube is short or not 3-axis. Replaces files of the same name.

## Filter sets

- MESA names history columns after the curve file names without `.dat`, so
  two curves of one name cannot be used together; `filters-combine` renames
  them.
- MESA reads `DetectorType` from the curve's header row.

## Reading MESA's own data

`SED.local(name, model_root=..., filter_root=...)` with
`$MESA_DIR/data/colors_data/stellar_models` and `$MESA_DIR/data/colors_data/filters`.
