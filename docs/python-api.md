# Python API

`from sed_tools.api import SED, Filters`. Every call has a docstring
(`help(SED.fetch)`). `model_root` and `filter_root` default to the
data directory's `stellar_models/` and `filters/` (`sed_tools.STELLAR_DIR_DEFAULT`,
`FILTER_DIR_DEFAULT`; the data directory is `DATA_DIR_DEFAULT`).

## `SED`: spectral grids

### Discovery

```text
SED.query(source=None, teff_min=None, teff_max=None, logg_min=None, logg_max=None, metallicity_min=None,
          metallicity_max=None, include_local=True, include_remote=True) -> list of SpectralGridInfo
```

- With `include_remote=False`: installed grids, and split grids by variant.
- `SpectralGridInfo`: `name`, `source`, `teff_range`, `logg_range`,
  `metallicity_range`, `n_spectra`, `wavelength_range`, `description`, `url`,
  `is_local`, `covers(teff=, logg=, metallicity=)`, `covers_range(...)`.

```text
SED(model_root=None).find_model(teff, logg, metallicity, limit=None) -> list of ModelMatch
sed_tools.find_grids(*, teff_range=None, logg_range=None, metallicity_range=None, limit=None, allow_partial=False,
                     model_root=None, filter_root=None) -> list of ModelMatch
```

- `find_model`: installed grids whose cube holds the point. `find_grids`
  (alias `find_atm`): those covering each `(min, max)` range given
  (`allow_partial=True`: overlapping it).
- Sorted by `distance`, from the point (or the ranges' centres) to the
  nearest grid values in units of each axis's span; at most `limit`.
- `ModelMatch`: `name`, `flux_cube`, `teff_range`, `logg_range`,
  `metallicity_range`, `distance`, `contains_point`, `covers_range`,
  `as_dict()`.

### Downloading

```text
SED.fetch(catalog, source=None, teff_min=None, teff_max=None, logg_min=None, logg_max=None, metallicity_min=None,
          metallicity_max=None, workers=5, clean=True, model_root=None, flux_unit=None) -> SED
```

As `sed-tools grids` ([Spectral grids](grids.md#downloading)).

- One downloader per source: `sed_tools.NJMSpectraGrabber(base_dir=None, max_workers=8)`,
  `SVOSpectraGrabber(base_dir="data/stellar_models/", max_workers=8)`,
  `MSGSpectraGrabber(base_dir="../data/stellar_models/", max_workers=6)`,
  `MASTSpectraGrabber(base_dir, max_workers=5, session=None)`.
- Each has `discover_models()` (grid names), `get_model_metadata(model_name)`
  (the download plan) and
  `download_model_spectra(model_name, <plan>, teff_range=None, logg_range=None, meta_range=None, wl_range=None)`,
  which downloads into `base_dir/<model_name>/` and returns the number of
  spectra; `SED.fetch` then cleans and builds them. NJM's also has
  `is_available()` and `get_grid_info(model_name, model_url=None)` (axis
  ranges).
- `sed_tools.NJMFilterGrabber(base_dir="../data/filters/")`: `is_available()`,
  `discover_facilities()`, `discover_instruments(facility)`,
  `list_atmosphere_sites()`; with `(facility, instrument)`:
  `discover_filters`, `download_filters(..., filters=None)` (curves,
  catalogue files, components), `download_catalogue_files`,
  `download_components`, `fetch_manifest`; and
  `download_atmosphere(atmosphere_root, site, filename=None)`.

### Loading and interpolating

```text
SED.local(catalog, model_root=None, filter_root=None, fill_gaps=True) -> SED
sed(teff, logg, metallicity, **extra_axes) -> EvaluatedSED
```

- `local` needs the flux cube. `sed.parameter_ranges()` gives
  `{'teff': (min, max), ...}`.
- Cubic Hermite interpolation; extra axes of a split grid's top folder by
  keyword ([split grids](grids.md#split-grids-and-the-all-axes-cube)).
- Outside the grid: clamped (`fill_gaps=True`) or ValueError. A missing log g
  or [M/H] axis (bbody, Husfeld) accepts any value.
- Near empty grid points (43 % of Kurucz2003all's nodes), the linear
  interpolation over the cell's filled corners is used instead; where they
  carry less than half the weight, the flux is NaN.
- `EvaluatedSED`: `wavelength` (Å), `flux` (erg/s/cm²/Å at the stellar
  surface), `teff`, `logg`, `metallicity`,
  [`photometry(...)`](photometry.md#magnitudes-from-a-spectrum), `save(path)`.
- `save` writes `# key = value` lines (Teff, log g, [M/H], units, extra axes),
  then wavelength (Å) and flux (erg/s/cm²/Å) per line.
- `sed.available_grids()`, `sed.grid` (`SpectralGrid`), `sed.model()`
  (`SEDModel`).
- `sed_tools.SEDModel(name, flux_cube_path, filters_dir=None, *, fill_gaps=True)`:
  one cube, called as `sed` is; `photometry` looks up filter names in
  `filters_dir`.

### Coverage, import and combining

```text
SED.coverage(catalog, model_root=None, plot=True, out_path=None, filters=None) -> dict
SED.import_grid(src, name=None, model_root=None, move=False, build_cube=True, build_h5=True, dry_run=False, flux_unit=None) -> dict
SED.combine(catalogs, output="combined_models", model_root=None, visualization=True) -> SED
SED.ml_completer(), SED.ml_generator()
```

As `sed-tools coverage`, `import` and `combine` ([Spectral grids](grids.md));
[machine learning](ml.md). `ml_completer(model_root=None, models_dir="models")`
returns `MLCompleter(base_dir, models_dir="models")` (`MLGenerator` alike):
`base_dir`, a `pathlib.Path`, holds the grids; `base_dir/models_dir` the
models.

## `SpectralGrid` and `Spectrum`

- `len(grid)`, `grid.teff_grid`, `grid.logg_grid`, `grid.metallicity_grid`,
  `grid.parameters` (DataFrame); iteration and `grid[i]` give `Spectrum`s.
- `grid.filter(teff_min=None, teff_max=None, logg_min=None, logg_max=None,
  metallicity_min=None, metallicity_max=None)` returns a new `SpectralGrid`.
- `Spectrum`: `wavelength`, `flux`, `teff`, `logg`, `metallicity`,
  `filename`, `source_catalog`, `extra`, `to_dict()`, `save(path)`.
- `grid.write(path=None, build_flux_cube=True, build_h5=True)` writes spectra,
  lookup table, bundle and cubes; a selection from a split grid is written
  split. Without a path it replaces the grid's own spectra and lookup table.

## `Filters`: filter sets

Class methods. All but `query` and `tag_detector_types` take `filter_root=`;
arguments after `*` are keywords.

- `query(facility=None, include_local=True, include_remote=True)`: dicts.
- `fetch(facility, instrument, filter_root=None, components=None, atmosphere=None, *, bands=None, detector_type=None, allow_heavy=False, allow_partial=False, variants=None)`:
  installs a set or composes a product; returns its folder.
- `available(facility, instrument, filter_root=None, *, include_remote=True)`: components,
  `recipes_by_band`, `missing_files`, `curve_detector_types`, `bands`,
  `expected_bands`.
- `inventory(*, facility=None, include_remote=True)`,
  `atmospheres(filter_root=None, *, include_remote=True)`.
- `compose(instrument, components, *, atmosphere=None, bands=None, detector_type=None, allow_partial=False, allow_heavy=False, variants=None)`.
- `combine(output, *inputs, facility=None, instrument=None, on_conflict="rename")`.
- `tag_detector_types(path=None, *, facility=None, force=False, dry_run=False, verbose=True)`:
  one row per file.
- `correct_detector_type(path, detector_type, *, bands=None)`,
  `convert_detector_type(path, detector_type, *, bands=None)`.
- `properties(facility, instrument, *, refresh=False, offline=False)`,
  `info(...)`.
- `search(text=None, *, facility=None, instrument=None, band=None, wavelength=None, pivot=None, fwhm=None, detector_type=None, where=None, properties=True, refresh=False, offline=False)`:
  a DataFrame.
- `cite(*targets, format="text", refresh=False, offline=False)`,
  `citations(...)` (a dict).
- `plot(*targets, normalize=None, vega=False, ax=None, legend=True, log_wavelength=None, fetch=True)`:
  matplotlib Axes.
- `fetch_vega(out_dir=None, *, refresh=False)`: the Vega spectrum's path.

`refresh=True` asks NJM again; `offline=True` never does
([cache](njm.md#the-catalogue-cache)).

## Other functions

- `sed_tools.photometry_table(...)` ([Pipelines](pipelines.md));
  `sed_tools.mesa_inlist_lines(path)` ([MESA](mesa.md#mesa-path)).
- `sed_tools.precompute_flux_cube(model_dir, output_file, root_dir=None, override_dict=None)`:
  the cubes, as `rebuild`; `output_file` is the 3-axis cube unless the grid
  is split. `override_dict` (`{"on_collision": {"strategy": "mean"}}`) sets
  what is done where extra axes vary: split (`split`, `all`, `all-warn`, the
  default), `mean` or `filter`. Highest first: `override_dict`,
  `<model_dir>/mesa_config.toml`, `<root_dir>/sed_tools.defaults` (copied
  into `model_dir`), the packaged defaults.
- `sed_tools.cube.densify.densify_grid(src, dst, *, teff_spacing=1000.0, ml_model=None)`:
  as `densify`.
- `sed_tools.run_spectra_flow(source, base_dir=STELLAR_DIR_DEFAULT, models=None, workers=5, build_flux_cube=True, *, flux_unit=None, teff_range=None, logg_range=None, meta_range=None, wl_range=None)`,
  `run_rebuild_flow(base_dir=STELLAR_DIR_DEFAULT, models=None, rebuild_h5=True, rebuild_flux_cube=True, *, flux_unit=None)`,
  `run_combine_flow(base_dir=STELLAR_DIR_DEFAULT, output_name="combined_models", interactive=True, *, models=None)`:
  `sed-tools grids` (`source`: `njm`, `svo`, `msg`, `mast` or `all`),
  `rebuild` and `combine`. Without `models` they ask (`interactive=False`:
  every grid but earlier combined ones). The first two do every grid they
  can, then raise RuntimeError listing the rest.
- `sed_tools.run_filters_flow(base_dir=FILTER_DIR_DEFAULT)`: the `filters`
  browser; returns 1 if a download or build failed, else 0.
  `sed_tools.menu()`: shows the main menu once and returns the chosen
  entry's key.
- `sed_tools.clean_model_dir(model_dir, try_h5_recovery=True, rebuild_lookup=True, sample_fraction=0.1, flux_unit=None)`:
  converts a folder's spectra to Å and erg/s/cm²/Å in place (units found in
  an evenly spaced sample unless a header states them; `flux_unit` as
  `--flux-unit`); returns a summary.
- `sed_tools.regenerate_lookup_table(model=None, files=None, output_dir=None)`:
  writes `<output_dir>/lookup_table.csv` from the headers of `files`
  (default: its `.txt` spectra); `model` alone, a folder, is `output_dir`.
- `sed_tools.build_h5_bundle_from_txt(model_dir, output_path)`: the
  Hierarchical Data Format (HDF5) bundle of a folder's `.txt` spectra; False
  if there are none. `list_txt_spectra(model_dir)`: their names.
  `load_txt_spectrum(path)`: wavelength and flux, the first two numeric
  columns. `ensure_dir(path)`: makes a folder and its parents.
- Aliases: `sed_tools.query`, `fetch`, `local` (the `SED` methods);
  `Catalog`, `CatalogInfo` (`SpectralGrid`, `SpectralGridInfo`); `sed.cat`
  (`sed.grid`).
- `sed_tools.ml`: `load_completer(model_path)`,
  `complete_sed(completer, wavelength, flux, teff, logg, meta, extension_range=(100.0, 100000.0))`
  (returns wavelength and flux), `list_models(models_dir="models")`,
  `model_info(model_path)` and `Completer(model_path=None)`: a trained
  completer applied to arrays, by model folder.
