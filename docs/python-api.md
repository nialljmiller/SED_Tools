# Python API

The Python application programming interface (API),
`from sed_tools.api import SED, Filters`, does what the command line does and
gives the parts for other pipelines. Every class and method has a docstring
(`help(SED.fetch)`), and the
[Sphinx sources](https://github.com/nialljmiller/SED_Tools/tree/main/docs/source)
build a reference from them. `model_root` and `filter_root` default to the
data directory's `stellar_models/` and `filters/`.

## `SED`: spectral grids

### Discovery

```text
SED.query(source=None, teff_min=None, teff_max=None, logg_min=None, logg_max=None, metallicity_min=None,
          metallicity_max=None, include_local=True, include_remote=True) -> list of SpectralGridInfo
```

Lists the grids of every source, or of one (`source="svo"`), that meet the
bounds. With `include_remote=False` it lists the installed grids and a split
grid's variants (`Husfeld/Husfeld_yhe_0p10`) rather than its top folder.

`SpectralGridInfo` describes a grid without loading it: `name`, `source`,
`teff_range`, `logg_range`, `metallicity_range`, `n_spectra`,
`wavelength_range`, `description`, `url`, `is_local`,
`covers(teff=, logg=, metallicity=)` and `covers_range(teff_min=, ...)`.

### Downloading

```text
SED.fetch(catalog, source=None, teff_min=None, teff_max=None, logg_min=None, logg_max=None, metallicity_min=None,
          metallicity_max=None, workers=5, clean=True, model_root=None, flux_unit=None) -> SED
```

Downloads the grid (NJM first, then the other sources), converts and builds
it, prints the MESA lines and returns a `SED`; `flux_unit` takes the
`--flux-unit` choices. The folder is the same whichever source supplied it
([partial downloads](grids.md#partial-downloads)); a split grid is then loaded
by variant or by its all-axes cube with `SED.local`.

### Loading and interpolating

```text
SED.local(catalog, model_root=None, filter_root=None, fill_gaps=True) -> SED
sed(teff, logg, metallicity, **extra_axes) -> EvaluatedSED
```

- `local` needs the grid's flux cube. `sed.parameter_ranges()` returns
  `{'teff': (min, max), 'logg': ..., 'metallicity': ...}`.
- Interpolation is cubic Hermite in every numeric axis; a text axis (such as a
  variant label) is matched exactly. A split grid's top folder takes each
  extra axis by keyword ([split grids](grids.md#split-grids-and-the-all-axes-cube)).
- A point outside the grid is clamped to its edge with `fill_gaps=True` and
  raises ValueError with `False`.
- Inside its ranges a grid can lack spectra at some points (43 % of
  Kurucz2003all's Teff, log g and [M/H] combinations, mostly low log g at high
  Teff). A point whose cubic interpolation would use such an empty point gets
  instead the linear interpolation inside its own cell over the corners that
  have a spectrum, and NaN at every wavelength where those corners carry less
  than half of the cell's linear weight, as on an empty point itself. For
  example, Kurucz2003all at 20,000 K, where log g 2.5 is empty, gives the
  log g 3.0 spectrum from log g 2.75 up and NaN below. Every other point keeps
  the cubic interpolation, and `fill_gaps` does not change this.
- The returned `EvaluatedSED` has `wavelength` (Å), `flux` (erg/s/cm²/Å at
  the stellar surface), `teff`, `logg`, `metallicity`,
  [`photometry(...)`](photometry.md#magnitudes-from-a-spectrum) and
  `save(path)`. `save` writes the format of
  a grid's spectra: `# key = value` lines for Teff, log g, [M/H], the units and
  any extra axis, then a wavelength (Å) and a flux (erg/s/cm²/Å) per line.
- `sed.available_grids()` lists the installed grids, `sed.grid` is the loaded
  `SpectralGrid` and `sed.model()` the underlying `SEDModel`.

### Coverage, import and combining

```text
SED.coverage(catalog, model_root=None, plot=True, out_path=None, filters=None) -> dict
SED.import_grid(src, name=None, model_root=None, move=False, build_cube=True, build_h5=True, dry_run=False, flux_unit=None) -> dict
SED.combine(catalogs, output="combined_models", model_root=None, visualization=True) -> SED
```

These do what `sed-tools coverage`, `import` and `combine` do
([Spectral grids](grids.md)); the coverage dict has `n_spectra`,
`n_distinct_nodes`, `fill_fraction` and `axes`. `SED.ml_completer()` and
`SED.ml_generator()` return the [machine-learning tools](ml.md).

## `SpectralGrid` and `Spectrum`

`sed.grid` holds the grid's spectra, read from its folder.

- `len(grid)`, `grid.teff_grid`, `grid.logg_grid`, `grid.metallicity_grid`,
  `grid.parameters` (a DataFrame: `file_name`, `teff`, `logg`,
  `metallicity`, ...); iteration and `grid[i]` give `Spectrum` objects.
- `grid.filter(teff_min=None, teff_max=None, logg_min=None, logg_max=None,
  metallicity_min=None, metallicity_max=None)` returns a new `SpectralGrid`.
- `Spectrum` has `wavelength`, `flux`, `teff`, `logg`, `metallicity`,
  `filename`, `source_catalog`, `extra`, `to_dict()` and `save(path)` (the
  format above).
- `grid.write(path=None, build_flux_cube=True, build_h5=True)` writes the
  spectra, a lookup table, an HDF5 bundle and a flux cube to `path`. Each
  spectrum keeps the other columns of its lookup row (alpha, yhe...), so a
  selection from a split grid is written split, with its variant folders and
  all-axes cube. An axis that no spectrum has (e.g. log g of bbody) is left out
  of the table.
- Without a path, `write` writes into the grid's own folder and replaces its
  spectra and lookup table with the selection. A selection of one variant
  written there turns a split grid into one grid with the selection's lookup
  table and `flux_cube.bin`, and removes `variants_index.csv`; the variant
  folders, `flux_cube_nd.bin` and the other spectra stay beside it.

## `Filters`: filter sets

All methods are class methods. Every method except `query` and
`tag_detector_types` takes `filter_root=`. Arguments after `*` must be given
by name.

| Method | What it does |
|---|---|
| `query(facility=None, include_local=True, include_remote=True)` | Installed and remote filter sets, as dicts |
| `fetch(facility, instrument, filter_root=None, components=None, atmosphere=None, *, bands=None, detector_type=None, allow_heavy=False, allow_partial=False, variants=None)` | Install a set or compose a product, and return its folder |
| `available(facility, instrument, filter_root=None, *, include_remote=True)` | What the set provides (components, recipes per band, missing files, `curve_detector_types`, `bands`, `expected_bands`) |
| `inventory(*, facility=None, include_remote=True)` | Every Spanish Virtual Observatory (SVO), NJM, local and registered instrument, and the discovery errors |
| `atmospheres(filter_root=None, *, include_remote=True)` | The atmosphere sites and their conditions |
| `compose(instrument, components, *, atmosphere=None, bands=None, detector_type=None, allow_partial=False, allow_heavy=False, variants=None)` | Compose components of an installed set |
| `combine(output, *inputs, facility=None, instrument=None, on_conflict="rename")` | Combine sets into one MESA instrument folder |
| `tag_detector_types(path=None, *, facility=None, force=False, dry_run=False, verbose=True)` | Tag `DetectorType` in place; one row per file |
| `correct_detector_type(path, detector_type, *, bands=None)` | Relabel curves |
| `convert_detector_type(path, detector_type, *, bands=None)` | Relabel and convert curves |
| `properties(facility, instrument, *, refresh=False, offline=False)`, `info(...)` | NJM's `properties.json` and `info.json` for the set; without NJM's file, `properties` computes the same quantities from the installed curves |
| `search(text=None, *, facility=None, instrument=None, band=None, wavelength=None, pivot=None, fwhm=None, detector_type=None, where=None, properties=True, refresh=False, offline=False)` | Bands matching the criteria, as a pandas DataFrame ([Filters](filters.md#search-citation-and-plots)) |
| `cite(*targets, format="text", refresh=False, offline=False)`, `citations(...)` | References and acknowledgements as text (`format="bibtex"`: a `.bib` file), or as a dict |
| `plot(*targets, normalize=None, vega=False, ax=None, legend=True, log_wavelength=None, fetch=True)` | Plot curves; returns the matplotlib Axes |
| `fetch_vega(out_dir=None, *, refresh=False)` | Download the Vega spectrum NJM serves (from NJM, else its identical copy on GitHub) and return its path |

`refresh=True` asks NJM again however recent the cached catalogue, and
`offline=True` never contacts it ([NJM mirror](njm.md#the-catalogue-cache)).

## Command line and Python

| Command | Python |
|---|---|
| `sed-tools filters F/I` | `Filters.fetch("F", "I")` |
| `sed-tools filters-combine X A B` | `Filters.combine("X", "A", "B")` |
| `sed-tools filters-info F/I` | `Filters.available("F", "I")`, `Filters.info("F", "I")`, `Filters.properties("F", "I")` |
| `sed-tools filters-compose F/I --components ...` | `Filters.fetch("F", "I", components=...)` |
| `sed-tools filters-detector PATH` | `Filters.tag_detector_types(PATH)` |
| `sed-tools filters-detector PATH --correct T` / `--convert T` | `Filters.correct_detector_type(...)` / `Filters.convert_detector_type(...)` |
| `sed-tools filters-inventory` | `Filters.inventory()` |
| `sed-tools vega` | `Filters.fetch_vega()` |
| `sed-tools grids` (the list) | `SED.query()` |
| `sed-tools grids --grids X` | `SED.fetch("X")` |
| `sed-tools grids --grids X --flux-unit flam` | `SED.fetch("X", flux_unit="flam")` |
| `sed-tools rebuild --grids X` | `sed_tools.precompute_flux_cube(folder, folder + "/flux_cube.bin")` builds the cubes, and `grid.write(path)` writes a copy with its own cubes |
| `sed-tools combine --grids A B --output C` | `SED.combine(["A", "B"], output="C")` |
| `sed-tools densify --flux-cube F --output O` | `sed_tools.cube.densify.densify_grid(F, O)` |
| `sed-tools import --path P --name N` | `SED.import_grid("P", name="N")` |
| `sed-tools coverage --grids X` | `SED.coverage("X")` |
| `sed-tools mesa-path PATH` | `sed_tools.mesa_inlist_lines(PATH)` |
| `sed-tools photometry STARS.csv --grid G --filters F --system AB` | `sed_tools.photometry_table(pd.read_csv("STARS.csv"), "G", ["F"], "AB")` |
| `sed-tools ml_completer` (menu: train, extend) | `SED.ml_completer().train(...)`, `.extend(...)` |
| `sed-tools ml_generator` (menu: train, generate) | `SED.ml_generator().train(...)`, `.generate(...)` |
| `sed-tools ml_generator --auto --library L --output O` | `sed_tools.ml.tuning.AutoTrainer().train_best(L, O, n_trials=20, epochs=100)` |
