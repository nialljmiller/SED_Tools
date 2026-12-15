# Filters

A filter set holds one instrument's photometric transmission curves, with one
`.dat` file per band and an index file that tells MESA which curves to load.
Most of the time you only download a set and paste the MESA `instrument` line
that every download prints (see [MESA](mesa.md)).

## Downloading

```bash
sed-tools filters Generic/Johnson
sed-tools filters GAIA/GAIA
sed-tools filters 2MASS/2MASS
```

```python
from sed_tools.api import Filters

path = Filters.fetch("Generic", "Johnson")
path = Filters.fetch(facility="SLOAN", instrument="SDSS")
print(Filters.query(facility="HST")[:5])          # installed and remote filter sets, as dicts
```

A set is taken from the first of these sources that has it complete:

1. an installed copy
2. the NJM mirror
3. the instrument team's original files, through the original-source builders
   for the instruments registered in
   [`sed_tools/component_sources/catalog.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/catalog.py)
4. the Spanish Virtual Observatory (SVO) Filter Profile Service

What happens without NJM is described in [NJM mirror](njm.md).

Run in a terminal with no argument, `sed-tools filters` opens the pickers.
These merge the instruments from all four sources and show each one once, by
name, in numbered columns.

- Pick one facility number to browse its instruments, with their one-line
  descriptions.
- Enter several numbers or ranges, such as `1,3,5-7`, to download every
  instrument of those facilities without further questions.

Before the download question, picking an instrument shows where the download
will come from and a short version of what `filters-info` says about it
(below). Names follow NJM's spelling where NJM has the instrument. Old
spellings (`PLANCK/HFI`, `Gemini/GMOS-N`, `CTIO/S-PLUS`, ...) still work as
input.

## Describing a filter set

```bash
sed-tools filters-info 2MASS/2MASS
sed-tools filters-info LSST/LSST --offline --json
```

`filters-info` prints what the published curves contain, which components and
atmosphere sites exist and the detector type. It also prints the description,
licence and references, followed by a table of the bands. With `--offline` it
uses only installed files and the cached catalogue. Part of the output for
LSST is shown below.

```text
LSST/LSST  (12 bands)
  Published curves contain : filter+instrument+atmosphere [svo]
  Separate components      : filter, optics, qe
  Can be built             : filter, filter+optics, filter+qe, filter+optics+qe
  Source review            : supported (lsst)
  Atmosphere               : can be added at its own site: lsst_std (default) (in Python,
                             Filters.atmospheres() lists the conditions)
  Detector                 : photon-counting
```

In Python, `Filters.available`, `Filters.info` and `Filters.properties` give
the same information (see [Python API](python-api.md)).

## Search and citation

NJM serves a catalogue beside the curves, so finding a band, reading its
properties and citing it do not require SVO.

```python
from sed_tools.api import Filters

bands = Filters.search(wavelength=21500, fwhm=(1000, 5000))     # pandas DataFrame, one row per band
print(bands[["facility", "instrument", "band", "WavelengthPivot", "FWHM", "DetectorType"]])
print(Filters.search(facility="HST", pivot=(5000, 6000), where={"ABminusVega": (None, 0.2)}))

print(Filters.properties("2MASS", "2MASS")["bands"]["Ks"]["ZeroPointVega_Jy"])
print(Filters.info("2MASS", "2MASS")["acknowledgements"])
print(Filters.cite("2MASS/2MASS", "GAIA/GAIA/G"))             # or format="bibtex"

ax = Filters.plot("2MASS/2MASS", normalize="peak", vega=True)   # matplotlib Axes
ax = Filters.plot(Filters.search(facility="2MASS"))             # a search result
ax.figure.savefig("2mass.png")
```

- Search matches name criteria in NJM's `index.json` first. It then fetches an
  instrument's `properties.json` only if that instrument can still match, with
  at most six requests at a time, and retries when NJM briefly blocks a burst.
  A single `wavelength` keeps the bands whose span (`WavelengthMin` to
  `WavelengthMax`, where T is at least 1 % of its peak) covers it, whereas a
  range keeps the bands that overlap it. Astropy quantities are accepted. A
  band with a missing value never matches a criterion on that value.
- Citations merge references across instruments, one per work. For chosen
  bands, they give the instrument-wide references plus those bands' own.
  Acknowledgement texts are quoted as the providers ask. References for which
  NJM has no BibTeX appear in the `.bib` output as `%` comments, so nothing is
  fabricated.
- Plots colour the curves as described in [Photometry](photometry.md), and
  instruments not yet installed are downloaded first. `normalize` is `"peak"`
  or `"area"`, and `vega=True` overlays NJM's Vega spectrum, scaled to the
  curves.

The properties are defined in [Photometry and zero points](photometry.md).

## Combining filter sets

Sets can be combined without rebuilding any spectra or cubes.
`filters-combine` copies the selected curves into a new instrument folder and
writes its index file.

```bash
# Creates filters/Combined/Gaia2MASS/ with a Gaia2MASS index file
sed-tools filters-combine Gaia2MASS GAIA/GAIA 2MASS/2MASS

# Choose the facility and instrument names, and stop on a duplicate band name
sed-tools filters-combine optical_ir GAIA/GAIA 2MASS/2MASS \
  --facility Custom --instrument optical_ir --on-conflict error
```

```python
from sed_tools.api import Filters

combined = Filters.combine("Gaia2MASS", "GAIA/GAIA", "2MASS/2MASS")
print(combined)
```

`--on-conflict` decides what happens when two inputs have a band file of the
same name.

- `rename` (the default) gives the later copy a new name built from its
  facility and instrument, such as `SLOAN_SDSS_i.dat`.
- `overwrite` lets the later copy replace the earlier one.
- `error` stops. For example, Generic/Johnson and 2MASS/2MASS both have
  `J.dat`, so combining them with `--on-conflict error` stops on that file.

When run again, the command adds nothing that is already there. Composed
products can also be inputs, given by their folder.

## How a filter set is stored

The filter root is `~/.sed_tools/data/filters/`. An installed instrument looks
like this:

```text
filters/<Facility>/<Instrument>/
  <band>.dat            published curves: what MESA reads
  <Instrument>          MESA index file: the curve files MESA loads, one per line
  manifest.json         what the instrument provides, with provenance
  properties.json       band properties computed by NJM (NJM downloads only; without it
                        Filters.properties computes them from the curves)
  info.json             descriptions, references, acknowledgements, licence (NJM downloads only)
  components/<role>/    separate factors: filter/, optics/, qe/, or a composite such as filter+optics+qe/
  products/<recipe>/    composed sets; each is a MESA instrument folder with its own <recipe> index file
atmospheres/<site>/     beside filters/: the site's manifest.json and its .dat curves
cache/njm/              beside filters/: NJM's index.json, properties.json and info.json, cached
```

- MESA loads only the curves in the index file, so NJM's superseded
  `<band>_svo` copies beside them are not loaded.
- `manifest.json` holds these keys. `variants`, `atmosphere_sites` and
  `archived_bands` are written only when set.
  - `bands`
  - `published` and `published_bands` (what each published curve contains,
    e.g. `filter+qe`)
  - `components` (role, then band or `*`, then a file under `components/`)
  - `detector_type`, `detector_types` and `detector_type_sources`
  - `variants` (alternative component curves, used only when selected with
    `variants=` in Python)
  - `default_site`, `atmosphere_sites` and `ground_based`
  - `sources`, `notes` and `outside_range`
  - `archived_bands` (superseded copies kept beside the set, never part of
    `bands` or the MESA index)
- The name of a product folder records what was selected, with
  `+<role>_<variant>` for a variant, `+atm_<label>` for an atmosphere and
  `+detector_<type>` for a detector override (e.g.
  `products/filter+qe+qe_single_layer/`).
- `properties.json` and `info.json` beside the curves describe exactly those
  curves, so SED_Tools prefers them to NJM's current files.

### The header row

Each `<band>.dat` starts with a column row, `Wavelength,Transmission,Key=value;...`,
whose third field holds the metadata. One `wavelength,transmission` sample per
line then follows.

```text
Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo-curve-match;WavelengthUnit=Angstrom;Components=filter+qe+instrument;ComponentsSource=svo
3200.0,2.37366962e-08
...
```

The metadata field has no whitespace. In values, `%`, spaces, tabs, line
breaks, `,`, `;`, `"` and `#` are percent-escaped (e.g.
`Atmosphere=site=ctio_des%20airmass=1.2`). These readers therefore see the same
`Wavelength` and `Transmission` columns and samples as they would without it:

- released MESA, whose photon-counting branch also reads the `DetectorType`
- pandas, `csv` and `np.loadtxt(skiprows=1)`
- astropy's csv reader

Readers that require exactly two header names, such as
`np.genfromtxt(names=True)`, see the extra field. A curve without metadata
keeps the bare `Wavelength,Transmission` row.

SED_Tools 0.3.0 wrote these fields as `#` lines above the column row instead,
and released MESA (25.12.1, 26.4.1) misreads those lines as extra samples.
SED_Tools still reads such files. It moves their fields onto the column row
whenever it fetches a cached set, downloads, tags or combines them. A curve
with no column-name row (i.e. whose first line is a sample) is left as it is,
with no metadata.

`WavelengthUnit` is read from the same row. A file without it is taken to be
in Å unless its reddest point is below 1000 (then nm, µm or m), with a logged
warning. When a file is ambiguous, pass
`load_filter_curve(path, wavelength_unit="nm")` from `sed_tools.photometry`.

## Photon- and energy-counting curves

A transmission curve is defined either for an energy-counting detector (e.g.
Bessell's Johnson–Cousins curves) or for a photon-counting one (CCDs, e.g.
Gaia DR3, JWST). Synthetic photometry weights the integrand by `T(λ)` in the
first case and by `T(λ)·λ` in the second
([Bessell & Murphy 2012](https://ui.adsabs.harvard.edu/abs/2012PASP..124..140B/abstract),
eq. A9). Using the wrong one shifts Gaia G by about 0.1 mag for a Sun-like
star.

The detector and the curve are different things. The 2MASS detectors count
photons, but the published 2MASS curves include a λ factor and so are
energy-counting curves.

Each file records the convention in `DetectorType` (`energy` or `photon`), and
`DetectorTypeSource` records how it was established. The sources, from the
strongest evidence to the weakest, are:

1. `original`: stated by the curve's publisher (paper, instrument page or data file).
2. `inferred`: not stated by the publisher, but established from documented
   facts, such as a filter-only curve used with a documented photon-counting
   detector.
3. `svo`: taken from the SVO record for `FilterID`.
4. `svo-curve-match`: the file was identified by matching its curve point by
   point against SVO.
5. `assumed`: unverified. `filters-detector` writes `photon` with this source
   when a file has no `DetectorType` and cannot be identified, and an SVO
   download does the same when SVO's record gives no type; without the tag,
   such a file is read as `photon` anyway (0.6.0 wrote `energy`). The
   original-source builders write the convention set for the instrument
   (`photon` by default).

Types set by SED_Tools' own tools (`user` overrides, `composed` products and
`component` files) are outside this order and are never replaced.

A set installed from SVO takes the detector type its instrument's team
states, as `original`, where the instrument's entry in
[`catalog.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/catalog.py)
records one; SVO's own label is then not used. An entry records a type
only where SVO's curves are the team's published curves. `2MASS/2MASS` is
the only such entry: its builder supplies only the separate components, so
without NJM its published curves come from SVO, whose curves are the team's
(the same numbers) but whose record says photon-counting; they are installed
as energy-counting. An instrument whose builder makes the published curves
itself gets them from the team's files before SVO. SVO's curves for such an
instrument are often other curves (SVO's `Generic/Bessell` curves are not the
photon-counting responses of Bessell and Murphy 2012 that the builder
installs, and SVO labels them energy-counting), so when they are installed
from SVO they keep SVO's label (`svo`), as do the curves of an instrument
with no entry.

`load_filter_curve` reads the type (`FilterCurve.detector_type`), and every
band average uses it. A curve with no detector type stated is taken as
photon-counting, as MESA takes it: a file that states no `DetectorType`, and
a curve given to Python without one (`FilterCurve(...)`,
`pivot_wavelength`, `band_share`, `band_average_flux_lambda_from_arrays` and
`filter_properties` have `detector_type="photon"` as their default). Up to
0.6.0 it was energy-counting.

### Tagging existing files

Downloads write the header. Files installed by older versions, and your own
files, can be tagged in place with `filters-detector`. It takes an installed
set's name (`Facility/Instrument`, under the filter root) or a path to the
filter root, an instrument folder or a single `.dat` file. A target that does
not exist is an error.

```bash
sed-tools filters-detector --dry-run                                         # whole filter root
sed-tools filters-detector GAIA/GAIA --dry-run                                # one installed set, by name
sed-tools filters-detector ~/.sed_tools/data/filters/Generic/Johnson --force --dry-run   # or by path
```

```python
from sed_tools.api import Filters

rows = Filters.tag_detector_types(dry_run=True)    # one row per file
```

By default, `filters-detector`:

- resolves untagged files
- retries `assumed` ones, except curves built from original sources
- completes tags that lack `WavelengthUnit` or `Components`

`--force` re-resolves every file.

An existing type is replaced only by a resolution of equal or higher
precedence, so SVO's label never overrides an `original` or `inferred` type.
A file whose type is not replaced is listed as kept, with the SVO answer and
the reason
(`kept photon [original]: original outranks svo; svo gives energy (Generic/Bessell.B)`).
The returned rows carry `kept`, `resolved_type` and `resolved_source`.

To update an older collection:

1. Run `sed-tools filters-detector --dry-run`.
2. Run `sed-tools filters-detector`.
3. Review the entries marked `assumed`.

Existing flux cubes do not need rebuilding after tagging or composing. Only
the photometry needs recomputing.

### Correcting or converting a set's type

```bash
sed-tools filters-detector ~/.sed_tools/data/filters/SLOAN/SDSS --correct energy --bands g
sed-tools filters-detector ~/.sed_tools/data/filters/SLOAN/SDSS --convert energy --bands r
```

```python
from sed_tools.api import Filters

Filters.correct_detector_type("SLOAN/SDSS", "photon", bands=["g"])   # relabel only; the numbers are unchanged
Filters.convert_detector_type("SLOAN/SDSS", "photon", bands=["r"])   # relabel and convert the numbers
```

A correction states that the curves were always of that convention (e.g. a
set used with a different detector). It writes `DetectorType`,
`DetectorTypeSource: user` and `DetectorTypeOriginal` (the type before the
first edit). The manifest records it, so products composed later use it.

A conversion also converts the numbers, with T_E(λ) = T_P(λ)·λ to energy
counting or T_P(λ) = T_E(λ)/λ to photon counting, rescaled to the same peak.
MESA divides an energy-counting curve by λ and restores its peak, so the
converted curve gives the same MESA photometry. The header records
`DetectorTypeConversion` (`lambda` or `1/lambda`, and none after converting
back). The detector itself and the manifest are unchanged, and composition
starts from the unconverted numbers. ‘Filter set information’ and
`filters-info` then show what the installed curves are, with the detector's
type beside it: `Detector : photon-counting (the curves were converted from
energy-counting)`, or `energy-counting; r converted to photon-counting` when
only some bands were converted. In Python, `Filters.available()` gives the
curves' own labels as `curve_detector_types`.

Both update the `info.json` and `properties.json` beside the curves for the
edited bands. A conversion changes only their detector fields. A correction
recomputes every property as NJM does, with NJM's Vega and Sun spectra
(cached after the first fetch). If NJM cannot be reached and they are not
cached, the Vega- and Sun-based values are left unknown and the reason is
printed. Both take
`filter_root=`, as the other `Filters` methods do. In the interactive menu,
‘Filter set information’ asks about an installed set's detector type after
showing its information: keep it (Enter), change the label or convert the
curve values.
It is not asked after a download or a build.

A loaded `SED` reads the curves from disk at each `photometry` call, and so
uses the edited curves at once.

## Components and atmospheres

A published passband is usually the product of several throughputs, and which
ones varies. Gaia DR3 is filter + CCD + instrument. SDSS, 2MASS and PS1
include the atmosphere, and Johnson is the filter alone.

Every file records what its curve contains
(`Components=filter+qe+instrument`). The factors are `filter`, `optics`, `qe`
and `atmosphere`, or a source's unresolved `instrument` contribution.
Quantum efficiency (QE) is the detector's wavelength-dependent efficiency,
whereas the detector type is how the response is weighted in integration.
Tracking both prevents a factor being counted twice, or the wrong weighting
being applied.

Where an instrument's team publishes the factors separately, SED_Tools stores
them in `components/` and composes the instrument's throughput with and
without each one. An instrument is only composed from its own filter, optics
and QE, and only with its own site's atmosphere.

### Composing

```bash
sed-tools filters-compose LSST/LSST --components filter                         # bare filters
sed-tools filters-compose LSST/LSST --components filter,optics,qe --airmass 1.2  # full system at its own site
sed-tools filters LSST/LSST --components filter,optics,qe --bands g r           # fetch and compose in one step
sed-tools filters-compose LSST/LSST --components filter,optics,qe \
  --bands g r --detector-type energy                                            # label a product energy-counting
```

```python
from sed_tools.api import Filters

info = Filters.available("LSST", "LSST", include_remote=False)
print(info["recipes_by_band"], info["missing_files"])
Filters.fetch("LSST", "LSST", components=["filter"])
Filters.fetch("LSST", "LSST", components=["filter", "optics", "qe"], atmosphere={"airmass": 1.2})
product = Filters.fetch("LSST", "LSST", components="filter+optics+qe", bands=["g", "r"], detector_type="energy")
```

To use a product, give its folder under `products/<recipe>/` to MESA.
Published curves remain the default, and photometry lookups by name skip
`components/` and `products/`.

- These requests are refused with an explanation rather than approximated:
  - components the team never published (e.g. Gaia's bare filters)
  - an atmosphere from another site
  - adding an atmosphere to a curve that already includes one, or to a space
    or airborne instrument
- A published curve that is the bare filter counts as the `filter` component.
- Products containing QE are photon-counting, and all others inherit the
  instrument's detector type. A band whose manifest records a `user` detector
  type (Argus, whose team states its sensors are energy counting) keeps it in
  every product.
- `--detector-type` (`detector_type=`) only labels the product and does not
  convert the curves. The product goes in a separate `+detector_energy` or
  `+detector_photon` folder, with `DetectorTypeSource: user` and
  `DetectorTypeOriginal`. Replacing a physical detector's QE needs its actual
  QE component.
- `Filters.available` separates installed component files from registered
  source support, and `recipes_by_band` shows the recipes that are available
  for only part of the bands. Instruments whose components have not been
  reviewed are marked `unreviewed` and remain available as published curves.
- A product is replaced only after every selected band is built, so a failed
  composition keeps the previous result.
- Source failures remain visible in inventory and availability results.
  Published downloads are checked against the bands expected from the
  manifests and index files. Older installations without a catalogue
  declaration can only be checked against their existing contents.
- Unknown contents and assumed detector types remain marked as such in the
  metadata.

### Atmospheres

The location is always the instrument's own, so only the airmass and PWV are
yours to choose. Each site folder `atmospheres/<site>/` has a `manifest.json`
that records the site's kind and observing conditions, the model with its
version and parameters, the citation and any usage terms.
`Filters.atmospheres()` lists them.

- Team sites (`kind: team`) hold the standard atmosphere an instrument team
  published, kept as published (wavelengths converted to Å) unless the entry
  records a `derivation`. Curves from such an entry carry
  `ComponentsSource=derived`.
- Derived sites (`kind: derived`) are grids SED_Tools computes with the
  [ESO SkyCalc](https://www.eso.org/observing/etc/skycalc/) sky model
  (`paranal` and `lasilla`; the builder also makes `armazones` and `highanddry`
  when they are given to its `--sites`). These are fetched at
  R = 200000 and bin-averaged to R = 20000, so that unresolved lines are
  integrated correctly. SkyCalc models Cerro Paranal, so it is used only for
  ESO facilities there and at La Silla.

```bash
sed-tools filters-compose Paranal/VISTA --components filter,optics,qe --airmass 1.2 --pwv 2.5   # SkyCalc paranal
sed-tools filters-compose Paranal/VISTA --components filter,optics,qe --bands J H Ks \
  --atmosphere-site paranal_vircam --airmass 1.0                                            # ESO's own model, 0.9-5.6 µm
```

The default site is the manifest's `default_site`. Other sites at the same
location are listed in `atmosphere_sites` or registered in
[`sed_tools/filters/sites.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/filters/sites.py),
and are chosen by name (`--atmosphere-site`). Some sources do not state their
airmass (2MASS's PLEXUS models). Those atmospheres are kept as published and
selected with `airmass=None` or `--airmass unstated`, and are never relabelled
with an assumed airmass.

A site may set its own `outside_range` and `coverage_tolerance`. Most team
sites use `error` with a tolerance of 0.1 %. Composition is then refused when
more than 0.1 % of a band's throughput lies beyond the atmosphere's table.
Where less lies beyond it, such as a filter's faint leak wing, the
atmosphere's value at the edge of its table is used there.

Installed atmosphere grids are used first, then NJM. During an NJM outage,
team sites are rebuilt from their original files. SkyCalc sites generate the
requested point through ESO's API, or through its web form when the API host
does not answer. SkyCalc generation requires PWV, and an existing grid with
several PWV values requires an explicit choice. SED_Tools never interpolates
between grid points.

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

| Instruments | Source of the separate factors |
|---|---|
| HST ACS (WFC/HRC/SBC), WFC3 (UVIS1/2, IR), WFPC2, NICMOS 1–3 | STScI synphot component tables (graph-table walk per obsmode); ACS/SBC's time-dependent sensitivity is pinned to the release (2021-04-25) its published curves were computed with |
| JWST NIRCam, NIRISS, MIRI imaging | STScI Pandeia reference data 2026.7 (in-flight; a 21.6 MB download without the PSF library) |
| Euclid NISP Y, J, H | ESA NISP-PHOTO-PASSBANDS V1.0: filter, telescope × NISP optics, and QE, which multiply to ESA's T_TOTAL, the published Y/J/H (SVO's earlier copies are kept on NJM as `Y_svo`, `J_svo`, `H_svo`) |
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

The NJM mirror runs these builders ahead of time. A component request reuses
installed files first, then tries NJM, then runs the instrument's
original-source builder. Running the builders yourself
(`sed-tools filters-build-components`) is described in [NJM mirror](njm.md).

## Checking a filter tree: `label_check`

`python -m sed_tools.filters.label_check` checks the rules that a filter
tree's labels must keep. NJM runs it on every refresh. The rules include
these:

- `DetectorType` is `energy` or `photon`, and each label names a source
  SED_Tools can rank.
- `Components` names known roles only.
- A band's filter-only sibling (`<band>_filter`) is labelled `filter`.
- Curves with the same samples carry the same `DetectorType` and say the same
  about their components, across the whole tree.
- Every curve declares its `WavelengthUnit`.

With `--against OLD_TREE`, it also requires that a changed `DetectorType`
comes from a source that outranks the old one. The module docstring
([`label_check.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/filters/label_check.py))
lists all nine rules.

```bash
python -m sed_tools.filters.label_check ~/.sed_tools/data/filters
```

It exits 0 when the tree is clean, 1 when a rule is broken (each violation is
named) and 2 on a usage error.
