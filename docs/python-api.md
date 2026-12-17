# Python API

`from sed_tools.api import SED, Filters`. Every call has a docstring
(`help(SED.fetch)`); the
[Sphinx sources](https://github.com/nialljmiller/SED_Tools/tree/main/docs/source)
build a reference from them. `model_root` and `filter_root` default to the
data directory's `stellar_models/` and `filters/`.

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

### Downloading

```text
SED.fetch(catalog, source=None, teff_min=None, teff_max=None, logg_min=None, logg_max=None, metallicity_min=None,
          metallicity_max=None, workers=5, clean=True, model_root=None, flux_unit=None) -> SED
```

As `sed-tools grids` ([Spectral grids](grids.md#downloading)).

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

### Coverage, import and combining

```text
SED.coverage(catalog, model_root=None, plot=True, out_path=None, filters=None) -> dict
SED.import_grid(src, name=None, model_root=None, move=False, build_cube=True, build_h5=True, dry_run=False, flux_unit=None) -> dict
SED.combine(catalogs, output="combined_models", model_root=None, visualization=True) -> SED
SED.ml_completer(), SED.ml_generator()
```

As `sed-tools coverage`, `import` and `combine` ([Spectral grids](grids.md));
[machine learning](ml.md).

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
- `sed_tools.precompute_flux_cube(folder, folder + "/flux_cube.bin")`: as
  `rebuild`.
- `sed_tools.cube.densify.densify_grid(flux_cube, output)`: as `densify`.
