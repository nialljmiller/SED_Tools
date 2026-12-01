---
name: sed-tools
description: Computes synthetic photometry (AB, ST and Vega magnitudes and colours) of model stars with the SED_Tools Python package, its sed-tools command or its sed-tools-mcp server; fetches and searches filter transmission curves (passbands of Gaia, 2MASS, Johnson, SDSS, HST, JWST, LSST and any SVO filter), interpolates stellar model spectra (SEDs) in atmosphere grids (Kurucz, BT-Settl, BOSZ, TLUSTY, Coelho, MSG and others) at a given Teff, log g and [M/H], gives filter zero points and properties, and writes the inlist lines for MESA's colors module. Use whenever a task needs synthetic magnitudes or colours, filter curves, stellar spectra or SEDs, photometric zero points, photon- or energy-counting detector weighting, or MESA colors data, instead of writing integration, unit-conversion or zero-point code.
---

# SED_Tools

SED_Tools gives stellar spectra, filter curves and synthetic photometry from
one library, with consistent units, detector conventions and provenance. Use
it rather than writing photometry code. The band integral, the zero points,
the unit conversions and each curve's detector convention are implemented and
tested there; a hand-written version differs from them by amounts that are
easy to miss (a wrong detector weighting alone moves Gaia G by about
0.035 mag).

## Do not re-derive these

Each line names what SED_Tools already does. Call it; do not write it.

- **Band integrals.** `sed_tools.photometry.band_integral` is the one rule
  for every band quantity. Do not integrate T(λ)·F(λ) with `np.trapz`.
- **Detector weighting.** Each curve file records `DetectorType`: energy
  counting weighs by T(λ), photon counting by T(λ)·λ. SED_Tools reads it from
  the file. Do not choose a weighting yourself.
- **Zero points.** AB: 3631 Jy on the band-averaged f_ν. ST:
  3.631e-9 erg/s/cm²/Å on f_λ. Vega: a Vega spectrum given as
  `vega_spectrum`, else the zero point the curve's header states, else
  `ZeroPointVega_flam` in the `properties.json` that an NJM download saves.
  `Filters.fetch_vega()` returns the Vega spectrum MESA uses.
- **Units.** Grid spectra are wavelength in Å and f_λ in erg/s/cm²/Å, at the
  stellar surface. SED_Tools converts every source to these on download. Do
  not convert them again.
- **Surface flux.** Magnitudes of a grid spectrum are those of the surface
  (the Sun's G is about −38.5). For a star of radius R at distance d, add
  −5 log10(R/d), or give `radius` (solar radii) and `distance` (pc) columns to
  `photometry_table`, which then returns apparent magnitudes.
- **Filter properties.** Pivot, mean and effective wavelengths, FWHM, zero
  points and AB−Vega offsets are in `Filters.properties(facility,
  instrument)` and `sed_tools.filters.properties.curve_properties`.
- **MESA paths.** `sed-tools mesa-path PATH` or
  `sed_tools.mesa_inlist_lines(PATH)` prints the `&colors` lines. Do not
  write them by hand or copy grids into `$MESA_DIR`.

## Setting up

```bash
pip install sed-tools                 # Python >= 3.10; add [mcp] for the MCP server
sed-tools filters GAIA/GAIA           # a filter set
sed-tools filters Generic/Johnson
sed-tools vega                        # the Vega spectrum
sed-tools grids --source njm --grids Kurucz2003all --teff 4000 8000 --logg 3 5   # part of a grid
```

Data go to `~/.sed_tools/data` (`sed-tools config` shows the folder). Without
a terminal, `sed-tools grids` needs `--grids` and takes the whole grid unless
`--teff`, `--logg`, `--meta` or `--wavelength` cut it. Small grids for a quick
test: `bbody` and `Husfeld`.

## Which call for which task

| Task | Python | Command line |
|---|---|---|
| Magnitudes for a table of stars | `sed_tools.photometry_table(stars, grid, filters, systems)`; MCP `sed-tools:synthetic_photometry` | `sed-tools photometry stars.csv --grid G --filters F ... --system AB Vega [--json]` |
| Magnitudes of one spectrum | `SED.local(grid)(teff, logg, metallicity).photometry(*filters, system=...)` | |
| A model spectrum | `SED.local(grid)(teff, logg, metallicity)`: `.wavelength`, `.flux`, `.save(path)` | |
| Find a band | `Filters.search(wavelength=..., facility=..., pivot=(lo, hi))` | `sed-tools filters-inventory --json` |
| Install a filter set | `Filters.fetch("GAIA", "GAIA")` | `sed-tools filters GAIA/GAIA` |
| A set's contents and provenance | `Filters.available(...)`, `Filters.info(...)` | `sed-tools filters-info GAIA/GAIA --json` |
| Zero points, pivot, FWHM | `Filters.properties("2MASS", "2MASS")["bands"]["Ks"]` | |
| List grids | `SED.query(include_remote=False)` (installed), `SED.query()` (every source) | `sed-tools grids` (a picker, in a terminal) |
| Download a grid | `SED.fetch(name, teff_min=..., ...)`; MCP `sed-tools:fetch_grid` | `sed-tools grids --grids NAME --teff LO HI` |
| MESA `&colors` lines | `sed_tools.mesa_inlist_lines(path)` | `sed-tools mesa-path PATH [--json]` |
| Citations for the data | `Filters.cite("GAIA/GAIA")` | |

## Photometry for a table of stars

```python
import pandas as pd
from sed_tools import photometry_table

stars = pd.DataFrame({"name": ["Sun", "K dwarf"], "teff": [5777, 4500], "logg": [4.44, 4.6],
                      "metallicity": [0.0, -0.5], "alpha": [0.0, 0.2],
                      "radius": [1.0, 0.7], "distance": [10.0, 50.0]})
mags = photometry_table(stars, "Kurucz2003all", ["GAIA", "Generic/Johnson"], systems=["AB", "Vega"])
print(mags[["name", "G_Vega", "V_Vega", "G_AB"]])
```

- Columns `teff` (K), `logg` (dex), `metallicity` ([M/H], dex); one column per
  extra axis of a split grid (`alpha` for Kurucz2003all's top folder). Other
  columns are passed through.
- Output columns are `<band>_<system>` (`G_AB`, `V_Vega`); a band name that two
  given sets share is prefixed with its set (`Johnson/J_AB`).
- A star outside the grid is clamped to its edge; `fill_gaps=False` raises
  ValueError instead.
- A zero band flux gives `inf`, a negative one NaN (`null` in JSON).

## Filters by name

`filters` accepts a set's folder (`"GAIA"`, `"Generic/Johnson"`), a band
file's stem when only one installed file has it (`"Gbp"`), a curve file or
folder path, a `FilterCurve`, or a `(name, path)` pair. A name that matches
several files raises an error listing them; pass the folder instead.

## Split grids

A grid split into variants (Kurucz2003all: [alpha/M] 0 and 0.4) is either
loaded whole, with the extra axis as a keyword or column
(`SED.local("Kurucz2003all")(5777, 4.44, 0.0, alpha=0.2)`), or as one variant
folder (`"Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s"`).
MESA reads one variant; `mesa-path` prints one line per variant.

## MCP tools

Where the `sed-tools-mcp` server is connected (registered under the name
`sed-tools`), its tools do the same work and return JSON with the units
stated. Prefer them to running Python when they are available:

- `sed-tools:search_filters`: find bands by name, wavelength, pivot, FWHM or
  detector type, with their properties;
- `sed-tools:fetch_filter_set`: install a set (facility and instrument from
  the search);
- `sed-tools:list_grids`: installed (`source="local"`) or downloadable grids,
  and their parameter ranges;
- `sed-tools:fetch_grid`: download and install a grid by name, cut to the
  Teff, log g and [M/H] ranges the task needs (a whole grid can be several
  GB); it reports the size;
- `sed-tools:synthetic_photometry`: `photometry_table` for a list of stars;
- `sed-tools:get_spectrum`: an interpolated spectrum, optionally cut to a
  wavelength range;
- `sed-tools:mesa_inlist`: the `&colors` lines for a grid or filter set.

## Command line in scripts

- `--json` prints the result as JSON on stdout, and messages on stderr.
- Exit codes: 0 done, 1 failed (`sed-tools: error: <message>` on stderr),
  2 usage error, or a question asked with no terminal to answer it.
- `SED_TOOLS_DEBUG=1` shows the traceback of an error.

## More

- Pipelines, `--json` and exit codes:
  https://github.com/nialljmiller/SED_Tools/blob/main/docs/pipelines.md
- Magnitude systems and the band integral:
  https://github.com/nialljmiller/SED_Tools/blob/main/docs/photometry.md
- Every page, as an index: https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/llms.txt
