# Filters

A filter set is one instrument's photometric transmission curves: one `.dat`
file per band and an index file naming the curves MESA loads. Every download
prints the MESA `instrument` line ([MESA](mesa.md)). The Python calls are
listed in [Python API](python-api.md#filters-filter-sets).

## Downloading

```text
sed-tools filters [Facility/Instrument] [--components ROLES] [--bands B ...] [--detector-type {energy,photon}]
                  [--airmass X] [--pwv MM] [--atmosphere-site SITE] [--allow-heavy] [--allow-partial] [--json] [--base DIR]
```

- A set comes from the first source that has it complete
  ([order of sources](njm.md#order-of-sources)): an installed copy, NJM, the
  team's files through the original-source builders (instruments in
  [`component_sources/catalog.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/catalog.py)),
  the Spanish Virtual Observatory (SVO) Filter Profile Service.
- With no argument, in a terminal, it opens pickers listing each instrument of
  the four sources once, by name, in numbered columns. One facility number
  browses its instruments with one-line descriptions; several numbers or
  ranges (`1,3,5-7`) download all their instruments without further questions.
  A picked instrument shows its source and a short `filters-info` first.
- Names follow NJM's spelling; old spellings (`PLANCK/HFI`, `Gemini/GMOS-N`,
  `CTIO/S-PLUS`) still work.
- The other options compose a product ([Composing](#composing)).

## Describing a filter set

```text
sed-tools filters-info Facility/Instrument [--offline] [--json] [--base DIR]
sed-tools filters-inventory [--facility F] [--offline] [--json] [--base DIR]
```

- `filters-info`: what the published curves contain, the separate components
  and what can be built, the source review, atmosphere sites and default,
  detector type, description, licence, references and a table of bands.
- `filters-inventory`: every SVO, NJM, local and registered instrument and the
  source errors.
- `--offline` uses only local data and the cached catalogue.

## Search, citation and plots

`Filters.search`, `Filters.cite`, `Filters.citations` and `Filters.plot`
([signatures](python-api.md#filters-filter-sets)) use NJM's catalogue, not SVO.

- `search` gives one row per band (`facility`, `instrument`, `band`,
  `WavelengthPivot`, `FWHM`, `DetectorType`, ...). Ranges are `(min, max)`,
  `None` open; `where` maps any property to a range
  (`{"ABminusVega": (None, 0.2)}`). One `wavelength` keeps bands whose span
  (`WavelengthMin`–`WavelengthMax`, T ≥ 1 % of peak) covers it; a range keeps
  overlapping bands. Astropy quantities are accepted; a missing value never
  matches. Names are matched in `index.json`, then `properties.json` is
  fetched only for instruments that can still match, at most six at a time,
  retrying when NJM briefly blocks a burst.
- `cite` takes sets and bands (`"GAIA/GAIA/G"`), merges references across
  instruments (one per work; a band gets the instrument's and its own) and
  quotes acknowledgements as the providers ask. In `format="bibtex"`,
  references without BibTeX on NJM are `%` comments.
- `plot` takes sets, bands or a search result, downloads missing instruments
  and uses the [display colours](photometry.md#display-colours); `normalize`
  is `"peak"` or `"area"`, and `vega=True` overlays NJM's Vega spectrum scaled
  to the curves.
- `Filters.properties(F, I)["bands"][band]` holds the
  [properties](photometry.md#filter-properties-and-zero-points);
  `Filters.info(F, I)` the descriptions, references, acknowledgements and
  licence.

## Combining filter sets

```text
sed-tools filters-combine OUTPUT INPUT ... [--facility F] [--instrument I] [--on-conflict {rename,overwrite,error}] [--json] [--base DIR]
```

- Copies the inputs' curves (sets by name or folder, products by folder, or
  `.dat` files) into a new instrument folder with its index file; no spectra or
  cubes are rebuilt. Run again, it adds nothing already there.
- The folder is `filters/Combined/<OUTPUT>/` for a plain name,
  `filters/<OUTPUT>/` for a `Facility/Instrument` path and `OUTPUT` itself for
  an absolute path. `--facility` (default `Combined`) and `--instrument`
  (default the name) set the two levels instead, except for an absolute path.
- `--on-conflict`, for two band files of one name (`J.dat` in Generic/Johnson
  and 2MASS/2MASS): `rename` (default) names the later one from its facility
  and instrument (`SLOAN_SDSS_i.dat`), `overwrite` replaces the earlier,
  `error` stops.

## How a filter set is stored

```text
filters/<Facility>/<Instrument>/
  <band>.dat            published curves: what MESA reads
  <Instrument>          MESA index file: the curve files MESA loads, one per line
  manifest.json         what the instrument provides, with provenance
  properties.json       band properties computed by NJM (NJM downloads only)
  info.json             descriptions, references, acknowledgements, licence (NJM downloads only)
  components/<role>/    separate factors: filter/, optics/, qe/, or a composite such as filter+optics+qe/
  products/<recipe>/    composed sets, each a MESA instrument folder with its own <recipe> index file
atmospheres/<site>/     beside filters/: the site's manifest.json and its .dat curves
cache/njm/              beside filters/: NJM's index.json, properties.json and info.json
```

- MESA loads only the index file's curves, so NJM's superseded `<band>_svo`
  copies are not loaded.
- `manifest.json` keys (the last three only when set): `bands`; `published`,
  `published_bands` (each curve's contents, e.g. `filter+qe`); `components`
  (role, band or `*`, file); `detector_type`, `detector_types`,
  `detector_type_sources`; `default_site`, `ground_based`; `sources`, `notes`,
  `outside_range`; `variants` (alternative component curves, used only via
  `variants=`); `atmosphere_sites`; `archived_bands` (superseded copies, never
  in `bands` or the index).
- Product folders name the selection: `+<role>_<variant>`, `+atm_<label>`,
  `+detector_<type>` (`products/filter+qe+qe_single_layer/`).
- `properties.json` and `info.json` beside the curves describe exactly them and
  are preferred to NJM's current files; without `properties.json`,
  `Filters.properties` computes the values from the curves.

### The header row

```text
Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo-curve-match;WavelengthUnit=Angstrom;Components=filter+qe+instrument;ComponentsSource=svo
3200.0,2.37366962e-08
```

- The third field holds `;`-separated `Key=value` metadata without whitespace;
  `%`, spaces, tabs, line breaks, `,`, `;`, `"` and `#` in values are
  percent-escaped (`Atmosphere=site=ctio_des%20airmass=1.2`). One sample per
  line follows. A curve without metadata has the bare row.
- Released MESA (its photon-counting branch reads `DetectorType`), pandas,
  `csv`, `np.loadtxt(skiprows=1)` and astropy's csv reader see two columns;
  readers requiring exactly two names (`np.genfromtxt(names=True)`) see the
  extra field.
- Metadata in `#` lines above the column row (SED_Tools 0.3.0; released MESA
  25.12.1 and 26.4.1 misread them as samples) are read, and moved onto the row
  when the set is fetched from the cache, downloaded, tagged or combined. A
  curve whose first line is a sample stays without metadata.
- Without `WavelengthUnit` a file is in Å unless its reddest point is below
  1000 (then nm, µm or m), with a warning;
  `sed_tools.photometry.load_filter_curve(path, wavelength_unit="nm")` sets it.

## Photon- and energy-counting curves

- A curve is energy-counting (e.g. Bessell's Johnson–Cousins) or
  photon-counting (charge-coupled devices, CCDs: Gaia DR3, JWST), weighted in band integrals by T(λ)
  or T(λ)·λ ([Bessell & Murphy 2012](https://ui.adsabs.harvard.edu/abs/2012PASP..124..140B/abstract),
  eq. A9); the wrong one moves Gaia G by about 0.1 mag for a Sun-like star.
  The curve decides: 2MASS's detectors count photons, but its published curves
  include a λ factor and are energy-counting.
- Each file states `DetectorType` (`energy`, `photon`) and
  `DetectorTypeSource`, strongest first:
  1. `original`: stated by the curve's publisher;
  2. `inferred`: from documented facts (e.g. a filter-only curve and a
     documented photon-counting detector);
  3. `svo`: SVO's record for `FilterID`;
  4. `svo-curve-match`: the curve matched point by point against SVO;
  5. `assumed`: unverified; `photon` from `filters-detector` for an
     unidentifiable untagged file and from an SVO download whose record has no
     type. Builders write the instrument's convention (`photon` by default).
- `user`, `composed` and `component` types are outside this order and never
  replaced.
- From SVO, a set takes its team's type (as `original`) where its `catalog.py`
  entry records one, which it does only where SVO's curves are the team's:
  `2MASS/2MASS` alone, installed as energy-counting although SVO says photon
  (its builder makes only components, so without NJM its curves come from
  SVO). An instrument whose builder makes the published curves gets them from
  the team first; SVO's curves for it, and for instruments with no entry, keep
  SVO's label (SVO's energy-labelled `Generic/Bessell` are not Bessell &
  Murphy's photon-counting responses).
- `load_filter_curve` reads the type (`FilterCurve.detector_type`) and every
  band average uses it. No type means photon-counting, as in MESA, for files
  and for `FilterCurve`, `pivot_wavelength`, `band_share`,
  `band_average_flux_lambda_from_arrays` and `filter_properties`
  (`detector_type="photon"`).

### Tagging existing files

```text
sed-tools filters-detector [PATH] [--facility F] [--force] [--dry-run] [--json]
```

- Tags in place. `PATH`: an installed set (`Facility/Instrument`), the filter
  root (default), an instrument folder or a `.dat` file; a missing target is
  an error. `--facility` is SVO's facility name for an instrument folder or
  file.
- It resolves untagged files, retries `assumed` ones (except curves built
  from original sources) and completes tags lacking `WavelengthUnit` or
  `Components`; `--force` re-resolves all; `--dry-run` writes nothing.
- Only an equal or stronger source replaces a type, so SVO never overrides
  `original` or `inferred`. Kept files are listed with the reason
  (`kept photon [original]: original outranks svo; svo gives energy (Generic/Bessell.B)`);
  rows carry `kept`, `resolved_type` and `resolved_source`.
- Tagging or composing needs new photometry, not new cubes; a loaded `SED`
  rereads the curves at each `photometry` call.

### Correcting or converting a set's type

```text
sed-tools filters-detector PATH {--correct,--convert} {energy,photon} [--bands B ...]
```

- `--correct` relabels (the curves were always that type), writing
  `DetectorType`, `DetectorTypeSource: user` and `DetectorTypeOriginal` (the
  type before the first edit); the manifest keeps it for later products.
- `--convert` also converts, T_E(λ) = T_P(λ)·λ or T_P(λ) = T_E(λ)/λ, rescaled
  to the same peak, which leaves MESA photometry unchanged (MESA divides an
  energy-counting curve by λ and restores its peak). The header records
  `DetectorTypeConversion` (`lambda`, `1/lambda`, none after converting back);
  detector, manifest and composition (from the unconverted numbers) are
  unchanged. `filters-info` then shows `Detector : photon-counting (the curves
  were converted from energy-counting)`, or `energy-counting; r converted to
  photon-counting`; `Filters.available()` gives `curve_detector_types`.
- Both update the edited bands in the `info.json` and `properties.json` beside
  the curves: a conversion only the detector fields, a correction every
  property, with NJM's Vega and Sun spectra (cached after the first fetch);
  without NJM or cache the Vega- and Sun-based values stay unknown and the
  reason is printed.
- The menu's ‘Filter set information’ then asks, for an installed set (not
  after a download or build): keep the type (Enter), relabel or convert.

## Components and atmospheres

- Published passbands multiply varying throughputs (Gaia DR3: filter + CCD +
  instrument; SDSS, 2MASS, PS1: with atmosphere; Johnson: filter only).
  `Components=` names them: `filter`, `optics`, `qe` (the detector's quantum
  efficiency (QE), not its detector type), `atmosphere`, or an unresolved
  `instrument`.
- Separately published factors are kept in `components/` and composed with
  and without each, only from the instrument's own filter, optics and QE and
  its own site's atmosphere.

### Composing

```text
sed-tools filters-compose TARGET [--components ROLES] [--bands B ...] [--detector-type {energy,photon}] [--airmass X]
                                 [--pwv MM] [--atmosphere-site SITE] [--allow-heavy] [--allow-partial] [--json] [--base DIR]
```

- `--components`: roles joined by `,` or `+` (`filter`, `optics`, `qe`,
  `published`). `--airmass` (Python `atmosphere={"airmass": 1.2, ...}`) adds
  the own-site atmosphere. `--allow-partial` takes zero outside a component's
  coverage. `sed-tools filters TARGET --components ...` fetches and composes.
- The product, `products/<recipe>/`, is a MESA instrument folder. Published
  curves stay the default; lookups by name skip `components/` and
  `products/`.
- Refused, not approximated: unpublished components (Gaia's bare filters),
  another site's atmosphere, an atmosphere on a curve that has one or on a
  space or airborne instrument. A published bare-filter curve is the `filter`
  component.
- Products with QE are photon-counting, others inherit the instrument's type;
  a manifest's `user` type (Argus: energy-counting, per its team) is kept in
  every product. `--detector-type` only labels, in a separate
  `+detector_energy`/`+detector_photon` folder with `DetectorTypeSource: user`
  and `DetectorTypeOriginal`; replacing a detector's QE needs its QE
  component.
- `Filters.available` separates installed component files from registered
  support; `recipes_by_band` lists recipes for only some bands,
  `missing_files` what is absent. Unreviewed components are marked
  `unreviewed`; the published curves stay available.
- A product is replaced only once every selected band is built. Source
  failures stay visible in inventory and availability results. Published
  downloads are checked against the bands the manifests and index files
  expect (older installations without a catalogue declaration, against their
  contents). Unknown contents and `assumed` types stay marked.

### Atmospheres

- Only airmass and precipitable water vapour (PWV) are chosen. The site is
  the instrument's own: `default_site`, or another at the same location in
  `atmosphere_sites` or [`filters/sites.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/filters/sites.py)
  (`--atmosphere-site`). `atmospheres/<site>/manifest.json` records kind,
  conditions, model with version and parameters, citation and usage terms;
  `Filters.atmospheres()` lists the sites.
- Team sites (`kind: team`) are kept as published (wavelengths in Å) unless a
  `derivation` is recorded, whose curves carry `ComponentsSource=derived`.
  Those with no stated airmass (2MASS PLEXUS) take `airmass=None` or
  `--airmass unstated` and are never relabelled.
- Derived sites (`kind: derived`) are European Southern Observatory (ESO)
  [SkyCalc](https://www.eso.org/observing/etc/skycalc/) grids, `paranal` and
  `lasilla` (the builder's `--sites` also makes `armazones`, `highanddry`),
  for ESO facilities at Paranal and La Silla only; fetched at R = 200000 and
  bin-averaged to R = 20000 so unresolved lines integrate correctly. They need
  a PWV, and a grid with several PWV values an explicit choice.
- Per-site `outside_range` and `coverage_tolerance`: most team sites use
  `error` at 0.1 %, refusing composition when more of a band's throughput lies
  beyond the table and using the edge value below that.
- Installed grids come first, then NJM; in an NJM outage team sites are
  rebuilt from their original files and SkyCalc points generated through
  ESO's API, or its web form when the API host does not answer. Grid points
  are never interpolated.

| Site | Kind | Conditions | Model and source | Instruments |
|---|---|---|---|---|
| `lsst_std` | team | X = 1.0, 1.2 | Rubin MODTRAN, `lsst/throughputs` v1.9.2 | LSST |
| `ctio_des` | team | X = 1.2 | DES standard bandpass table | DECam |
| `maunakea_hsc` | team | X = 1.2, PWV 1.5 mm | MODTRAN (N. Yasuda), `lsst/obs_subaru` | HSC |
| `haleakala_ps1` | team | X = 1.2 | MODTRAN; Aero × Ray × Mol of Tonry et al. 2012, table 3 | PS1 |
| `paranal_vircam` | team | X = 1.0 / PWV 1 mm; X = 2.0 / PWV 3 mm | unnamed model in ESO's VIRCAM ETC curves (0.9–5.6 µm) | VISTA (beside SkyCalc `paranal`) |
| `hopkins_2mass`, `ctio_2mass` | team | airmass not stated | PLEXUS (Cohen et al. 2003; Explanatory Supplement III.1.b1, tables 15/16) | 2MASS |
| `apo_sdss` | team | X = 1.0; X = 1.3 derived (power 1.3) | DR7 imager tables, column 5 | SDSS |
| `lco_csp` | team | X = 1.2, derived | CSP filter package: one-airmass CTIO extinction ^1.2 × telluric lines | LCO/CSP |
| `kpno_bass` | team | X = 1.0, derived, in-band only | BASS `bass-g/r.txt` column 4 / column 3 | BOK/BASS |
| `maunakea_gemini` | team | X = 1.0, 1.5, 2.0 × PWV 1.0, 1.6, 3.0, 5.0 mm | Gemini ATRAN (Lord 1992), 0.9–5.6 µm | NIFS |
| `cpachon_gemini` | team | X = 1.0, 1.5, 2.0 × PWV 2.3, 4.3, 7.6, 10 mm | Gemini ATRAN (Lord 1992), 0.9–5.6 µm | GSAOI, Flamingos-2 |
| `paranal`, `lasilla` | derived | X = 1.0–3.0 × PWV 0.5–20 mm (9 × 9) | ESO SkyCalc 2.0.9 (Noll et al. 2012; Jones et al. 2013) | ESO instruments |

### Where the components come from

A component request uses installed files, then NJM (which runs the builders
ahead of time), then the instrument's original-source builder
([`filters-build-components`](njm.md#building-components-from-the-original-sources)).

| Instruments | Source of the separate factors |
|---|---|
| HST ACS (WFC/HRC/SBC), WFC3 (UVIS1/2, IR), WFPC2, NICMOS 1–3 | STScI synphot component tables (graph-table walk per obsmode); ACS/SBC's time-dependent sensitivity is pinned to the release (2021-04-25) its published curves were computed with |
| JWST NIRCam, NIRISS, MIRI imaging | STScI Pandeia reference data 2026.7 (in-flight; a 21.6 MB download without the PSF library) |
| Euclid NISP Y, J, H | ESA NISP-PHOTO-PASSBANDS V1.0: filter, telescope × NISP optics and QE, which multiply to ESA's T_TOTAL, the published Y/J/H (SVO's earlier copies are kept on NJM as `Y_svo`, `J_svo`, `H_svo`) |
| Roman WFI | Detector QE only: the mean of the 18 flight detectors (Roman technical information repository) |
| Rubin/LSST | `lsst/throughputs` release 1.5 for `LSST/LSST` (SVO's curves) and release 1.9 for `LSST/LSSTv19` (+ Rubin's standard atmosphere `lsst_std`) |
| CFHT MegaPrime/MegaCam | CFHT filter-database scans of each band's own filter (2002, 2007 and 2014–2015 sets kept apart), primary mirror × corrector, simulated E2V QE |
| ERIS/NIX | ESO `nix-filters.zip`: AO dichroic × the band's default NIX camera (no QE or telescope curve published) |
| 2MASS | Explanatory Supplement III.1.b1 filter, mirror, window, lens and dichroic tables and NICMOS3 QE (the published RSRs also include PLEXUS atmosphere and a λ factor) |
| Subaru HSC | NAOJ/Subaru curves (+ HSC pipeline's Maunakea atmosphere `maunakea_hsc`) |
| CTIO DECam | DES standard bandpasses ÷ DES atmosphere (+ `ctio_des`); the i and z quotients exceed 1 and are kept unclipped, flagged in the manifest notes |
| VISTA/VIRCAM | ESO VIRCAM ETC curves (+ SkyCalc `paranal`, ESO's own `paranal_vircam`) |
| HAWK-I, NACO, SPHERE/IRDIS | ESO filter scans (11, 33 and 24 independently named curves; filter-only, with optics and QE still unavailable) |
| Gemini GSAOI, NIFS | Gemini filter scans (22 GSAOI bands and six NIFS temperature variants; filter-only) |
| CAHA PANIC, WHT INGRID, IRTF NSFCam | Independently sourced in-band filter scans (7 PANIC, 20 INGRID warm/cold variants, 26 historical NSFCam); filter-only |
| Liverpool IO:O | Seven filter scans plus the separately published CCD QE and cryostat-window transmission from the IO:O efficiency model; other telescope optics remain unavailable |
| ZTF | `ztf_information` filters and CCD QE |
| SLOAN/SDSS | Response without atmosphere from Gunn's 2001 `filter_curves.fits` (default `filter+optics+qe`), Doi et al. (2010) camera-column responses as variants (+ `apo_sdss`) |
| Swift/UVOT | HEASARC CALDB: current ARFs (published), `ftrans`, mirror and instrumental effective areas (÷ 659 cm²) |
| LCO CSP, CSP2 | CSP filter package: final passbands, optical scans, telescope and camera curves (+ `lco_csp`); CSP2 totals only |
| Cassini ISS NAC/WAC | PDS: system transmission (published), CCD QE, optics, derived filter pairs |
| Gemini GMOS-N/S | Detector QE by epoch (variants, no default) |
| BOK/BASS, KPNO/MzLS | Legacy Surveys curves: BASS filter+qe and qe (+ `kpno_bass`); MzLS corrected z with the filter |
| Argus/DR280 | Chroma filters (variants `production`, `addem`), DR280 optics, IMX455 QE |
| SVO instrument groups with filter-only sibling curves (UKIRT/WFCAM, OmegaCAM, Suprime-Cam, ...) | SVO's own filter-only sibling curves (`g_filter`, `g_fil`) |
| Pan-STARRS1 | not yet built: PS1's Table 3 has the open (no filter) cross-section and the atmosphere |
| Gaia, WISE, Spitzer, GALEX, TESS, Kepler, Hipparcos/Tycho | none: only totals are published (`filters-info` gives the source review as `total-only`) |

## Checking a filter tree: `label_check`

```text
python -m sed_tools.filters.label_check FILTERS_DIR [--against OLD_DIR]
```

Checks the label rules every served tree keeps; NJM runs it on every refresh.
Its nine rules are listed in the docstring of
[`label_check.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/filters/label_check.py);
among them: `DetectorType` is `energy` or `photon` with a rankable source;
`Components` names known roles only; `<band>_filter` siblings are labelled
`filter`; curves with the same samples carry the same `DetectorType` and
components across the tree; every curve declares `WavelengthUnit`. With
`--against`, a changed `DetectorType` must come from a stronger source. Exit 0
clean, 1 a rule broken (each violation named), 2 a usage error.
