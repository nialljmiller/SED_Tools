# MESA

MESA's `colors` module reads a grid's flux cube and lookup table, a filter set
and the Vega spectrum from the folders SED_Tools writes; nothing needs to be
copied.

## The inlist lines

Every download, `rebuild`, `combine`, `import`, `filters-compose`,
`filters-combine` and `mesa_prepare` prints the `&colors` lines:

```text
The MESA colors inlist path for this is:
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s'
  (one line per variant: MESA reads one, so use one of these 2; variants_index.csv lists them)
```

- For a grid of four or more variants (Husfeld has seven) these commands print
  the first two and the last; `sed-tools mesa-path`, `mesa_inlist_lines` and
  `variants_index.csv` give them all.
- Each path is absolute, in single quotes, without a trailing slash, with an
  apostrophe doubled, as a Fortran namelist string requires. MESA reads a path
  starting with `./` or `../` relative to its run directory and any other path
  not starting with `/` relative to `$MESA_DIR`.
- The keys are `instrument` (an instrument folder, which holds the index file
  named after it), `stellar_atm` (a folder with `flux_cube.bin` and
  `lookup_table.csv`: for a split grid, one variant's folder) and `vega_sed`
  (the Vega spectrum, for `mag_system = 'Vega'`), with `use_colors = .true.`.
  MESA's defaults (`$MESA_DIR/colors/defaults/colors.defaults`) have
  `distance` 10 pc, so the magnitudes are absolute, and `mag_system` `'Vega'`.
- A `stellar_atm` path can be at most 239 characters: MESA appends
  `/lookup_table.csv` (17 characters) to it in a 256-character variable
  (`lookup_file`, `colors/public/colors_lib.f90`), and a longer path is cut
  short and its lookup table not found. An `instrument` path can be at most
  255 characters minus its longest curve file name (249 for 2MASS, whose
  longest is `Ks.dat`; `filter_filepath`, same file). The default data
  directory gives paths of about 100 characters.

## `mesa-path`

```text
sed-tools mesa-path PATH [--json]
sed_tools.mesa_inlist_lines(path) -> list of lines
```

- Prints the line(s) for a grid, a split grid (one per variant), a variant
  folder, a filter set, a composed product or a Vega spectrum (`vega_sed`),
  with relative and `~` paths made absolute.
- A Vega spectrum is known by its content (first line `WAVELENGTH,FLUX`, as in
  MESA's `vega_flam.csv`), not its name. A path that is neither a grid (no
  `lookup_table.csv`) nor a filter set (no index file named after it) nor a
  Vega spectrum is refused with exit 1 (ValueError in Python).

## The Vega spectrum

```text
sed-tools vega [--out DIR] [--json]
```

Downloads NJM's `vega_flam.csv`, the same file as MESA's
`data/colors_data/stellar_models/vega_flam.csv`, to `~/.sed_tools/data/vega/`
(or `--out`) and prints the `vega_sed` line; without NJM the file comes from
SED_Tools' repository on GitHub ([NJM mirror](njm.md#when-njm-does-not-answer)).
`Filters.fetch_vega()` does the same and returns the path.

## Grids split into variants

- MESA reads a cube with three axes (Teff × log g × [M/H]), so `stellar_atm`
  names one variant folder of a [split grid](grids.md#split-grids-and-the-all-axes-cube),
  never its top folder (the one with `variants_index.csv`). A `flux_cube.bin`
  in a top folder was left by an earlier version and is not the grid's cube,
  although MESA would read it
  ([upgrading](grids.md#split-grids-from-earlier-versions)).
- Pointed at a top folder without `flux_cube.bin`, MESA prints
  `colors: no flux_cube.bin found; using slower per-file SED loading` and
  loads spectra one by one from the top `lookup_table.csv`, which lists every
  variant, so the result is that of no one variant.
- A whole split grid must not be copied or linked into
  `$MESA_DIR/data/colors_data/stellar_models/`. MESA ships its own
  `Kurucz2003all` there (alpha 0, the folder its default `stellar_atm` names);
  SED_Tools' copy would mix the two grids' files and replace MESA's
  `lookup_table.csv` with one that lists both variants. A variant folder
  copied with `cp -r` holds links to spectra in its parent folder, which then
  point nowhere.

## `mesa_prepare`

```text
sed-tools mesa_prepare [--grid NAME] [--variant FOLDER] [--output DIR] [--base DIR]
```

Exports one variant as a self-contained folder (e.g. for MESA's tree or
another machine): its `flux_cube.bin`, `lookup_table.csv` and a real copy of
each spectrum (not links), then prints the new `stellar_atm` line.

- It asks for whatever is not given (grid, variant, output).
- It stops before writing anything if a spectrum or the cube is missing, or if
  the variant's cube is shorter than its header says or is not 3-axis; the
  error names the file.
- It writes into an existing folder without asking: files of the same name
  are replaced, others stay. `flux_cube.bin` is written under a temporary name
  and renamed when complete, so the folder never holds a partial cube.
- For a grid that is not split, it prints that the grid is already MESA-ready,
  exports nothing and prints the grid's `stellar_atm` line.

## Filter sets

- MESA opens the index file named after the `instrument` folder and loads the
  curves it lists. Composed products (`products/<recipe>/`) and combined sets
  (`filters/Combined/<name>/`) are instrument folders too.
- MESA names each history column after the curve's file name without `.dat`
  (`G.dat` gives `G`), so two curves with one file name cannot be used
  together; `filters-combine` renames such duplicates
  ([Filters](filters.md#combining-filter-sets)).
- Released MESA skips each curve's header row; its photon-counting branch
  reads the `DetectorType` from it.

## Reading MESA's own data

`SED.local(name, model_root=..., filter_root=...)` reads the data shipped with
MESA, with `model_root` = `$MESA_DIR/data/colors_data/stellar_models` and
`filter_root` = `$MESA_DIR/data/colors_data/filters`.
