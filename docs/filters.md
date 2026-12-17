# Filters

A filter set is one instrument's transmission curves, one `.dat` file per band,
and an index file naming the curves MESA loads. Every download prints the MESA
`instrument` line ([MESA](mesa.md)). Python calls:
[Python API](python-api.md#filters-filter-sets).

## Downloading

```text
sed-tools filters [Facility/Instrument] [--components ROLES] [--bands B ...] [--detector-type {energy,photon}]
                  [--airmass X] [--pwv MM] [--atmosphere-site SITE] [--allow-heavy] [--allow-partial] [--json] [--base DIR]
```

- The first source that has the set complete is used
  ([order of sources](njm.md#order-of-sources)).
- No argument, in a terminal: numbered pickers.
- Names follow NJM's spelling; old spellings (`PLANCK/HFI`) still work.
- The other options compose a product ([Composing](#composing)).

## Describing a filter set

```text
sed-tools filters-info Facility/Instrument [--offline] [--json] [--base DIR]
sed-tools filters-inventory [--facility F] [--offline] [--json] [--base DIR]
```

- `filters-info`: contents, components, sources, atmosphere sites, detector
  type, licence, references and bands.
- `filters-inventory`: every instrument of every source, and source errors;
  `--facility`: one facility.
- `--offline`: local data and the cached catalogue only.

## Search, citation and plots

These use NJM's catalogue ([signatures](python-api.md#filters-filter-sets)).

- `Filters.search`: one row per band. Ranges are `(min, max)`, `None` open;
  `where` maps any property to a range (`{"ABminusVega": (None, 0.2)}`). One
  `wavelength` keeps bands whose span (T ≥ 1 % of peak) covers it; a range
  keeps overlapping bands. A missing value never matches.
- `Filters.cite`: sets or bands (`"GAIA/GAIA/G"`), one reference per work,
  with acknowledgements. In `format="bibtex"`, references without BibTeX are
  `%` comments.
- `Filters.plot`: sets, bands or a search result; `normalize="peak"` or
  `"area"`; `vega=True` overlays Vega.
- `Filters.properties(F, I)["bands"][band]`:
  [properties](photometry.md#filter-properties-and-zero-points).

## Combining filter sets

```text
sed-tools filters-combine OUTPUT INPUT ... [--facility F] [--instrument I] [--on-conflict {rename,overwrite,error}] [--json] [--base DIR]
```

- Copies curves (sets, product folders or `.dat` files) into a new instrument
  folder with its index file. Run again, it adds nothing already there.
- Output: `filters/Combined/<OUTPUT>/` for a name, `filters/<OUTPUT>/` for
  `Facility/Instrument`, `OUTPUT` for an absolute path; `--facility` and
  `--instrument` replace the two levels except for an absolute path.
- `--on-conflict`, for two bands of one file name: `rename` (default,
  `SLOAN_SDSS_i.dat`), `overwrite` or `error`.

## How a filter set is stored

```text
filters/<Facility>/<Instrument>/
  <band>.dat            published curves
  <Instrument>          index file: the curves MESA loads, one per line
  manifest.json         contents and provenance
  properties.json       band properties (NJM downloads only)
  info.json             references, acknowledgements, licence (NJM downloads only)
  components/<role>/    separate factors: filter/, optics/, qe/ or composites (filter+optics+qe/)
  products/<recipe>/    composed sets, each a MESA instrument folder
atmospheres/<site>/     beside filters/: manifest.json and .dat curves
```

- `manifest.json` keys: `bands`, `published`, `published_bands`,
  `components`, `detector_type`, `detector_types`, `detector_type_sources`,
  `default_site`, `ground_based`, `sources`, `notes`, `outside_range`; when
  set, `variants`, `atmosphere_sites`, `archived_bands`.
- Product folders: `+<role>_<variant>`, `+atm_<label>`, `+detector_<type>`.
- `properties.json` and `info.json` beside the curves are preferred to NJM's.

### The header row

```text
Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo-curve-match;WavelengthUnit=Angstrom;Components=filter+qe+instrument;ComponentsSource=svo
3200.0,2.37366962e-08
```

- The third field: `;`-separated `Key=value`, no whitespace; `%`, space, tab,
  line break, `,`, `;`, `"` and `#` percent-escaped. Then one sample per line.
- MESA, pandas, `csv` and `np.loadtxt(skiprows=1)` see two columns.
- Metadata in `#` lines above the row (SED_Tools 0.3.0) are still read.
- Without `WavelengthUnit`: Å, unless the reddest point is below 1000 (nm, µm
  or m, with a warning); `load_filter_curve(path, wavelength_unit="nm")` sets
  it.

## Photon- and energy-counting curves

- Band integrals weight an energy-counting curve by T(λ) and a
  photon-counting one by T(λ)·λ (Bessell & Murphy 2012, eq. A9).
- `DetectorType` (`energy`, `photon`) and `DetectorTypeSource`, strongest
  first: `original` (the publisher), `inferred` (documented facts), `svo`
  (the record of the Spanish Virtual Observatory, SVO), `svo-curve-match`
  (curve matched to SVO's), `assumed`. `user`, `composed` and `component` are
  never replaced.
- No type means photon-counting, as in MESA.
- From SVO, a set keeps SVO's label, except where `catalog.py` records the
  team's (`2MASS/2MASS`: energy).

### Tagging existing files

```text
sed-tools filters-detector [PATH] [--facility F] [--force] [--dry-run] [--json]
```

- `PATH`: an installed set, the filter root (default), an instrument folder
  or a `.dat` file. `--facility`: SVO's facility name.
- Tags untagged files, retries `assumed` ones and completes missing
  `WavelengthUnit` or `Components`; `--force` redoes all; `--dry-run` writes
  nothing.
- Only an equal or stronger source replaces a type. Rows carry `kept`,
  `resolved_type`, `resolved_source`.

### Correcting or converting a set's type

```text
sed-tools filters-detector PATH {--correct,--convert} {energy,photon} [--bands B ...]
```

- `--correct` relabels: `DetectorTypeSource: user` and
  `DetectorTypeOriginal`.
- `--convert` also converts, T_E = T_P·λ or T_P = T_E/λ, at the same peak;
  MESA photometry is unchanged. The header records `DetectorTypeConversion`
  (`lambda`, `1/lambda`).
- Both update `info.json` and `properties.json` beside the curves;
  `--bands`: only these bands.

## Components and atmospheres

- `Components=` names the factors in a curve: `filter`, `optics`, `qe`
  (quantum efficiency, QE), `atmosphere` or an unresolved `instrument`.
- Separately published factors are kept in `components/`. Products use only
  the instrument's own factors and site.
- Component sources are listed in the code,
  [`component_sources/catalog.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/catalog.py).

### Composing

```text
sed-tools filters-compose TARGET [--components ROLES] [--bands B ...] [--detector-type {energy,photon}] [--airmass X]
                                 [--pwv MM] [--atmosphere-site SITE] [--allow-heavy] [--allow-partial] [--json] [--base DIR]
```

- `--components`: `filter`, `optics`, `qe`, `published`, joined by `,` or
  `+`. `--bands`: only these bands. `--airmass` adds the own-site atmosphere,
  `--pwv` its precipitable water vapour (PWV) in mm. `--allow-partial` takes zero
  outside a component's coverage. The product goes in `products/<recipe>/`.
- Python: `components=["filter", "qe"]` or `"filter+qe"`;
  `atmosphere={"airmass": 1.2, "pwv": 2.5, "site": ...}`.
- Refused: unpublished components, another site's atmosphere, a second
  atmosphere, an atmosphere on a space or airborne instrument.
- Products with QE are photon-counting, others inherit the type; a manifest
  `user` type is kept. `--detector-type` only labels, in a
  `+detector_<type>` folder.
- A product is replaced only when every band is built. Unreviewed components
  are marked in `Filters.available`.

### Atmospheres

- Only airmass and PWV are chosen. The site is
  the instrument's own (`default_site`; others with `--atmosphere-site`).
  `sed-tools filters-info` lists an instrument's sites;
  `Filters.atmospheres()` lists all.
- `atmospheres/<site>/manifest.json`: kind, conditions, model, citation,
  terms.
- `kind: team`: kept as published; with no stated airmass, use
  `--airmass unstated` (`airmass=None`).
- `kind: derived`: SkyCalc grids of the European Southern Observatory
  (`paranal`, `lasilla`), at R = 20000; they need a PWV.
- Grid points are never interpolated.

## Checking a filter tree: `label_check`

```text
python -m sed_tools.filters.label_check FILTERS_DIR [--against OLD_DIR]
```

- NJM runs it on every refresh. The rules are in the docstring of
  [`label_check.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/filters/label_check.py).
- `--against`: a changed `DetectorType` must come from a stronger source.
- Exit 0 clean, 1 a rule broken (each named), 2 a usage error.
