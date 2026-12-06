<p align="center">
  <img src="https://raw.githubusercontent.com/nialljmiller/SED_Tools/main/docs/SED_Tools_Logo.jpeg" alt="SED_Tools logo" width="200"/>
</p>

<h1 align="center">SED_Tools</h1>

<p align="center">
  <strong>Stellar spectral grids and photometric filter curves, ready for MESA and for Python</strong>
</p>

<p align="center">
  <a href="https://github.com/nialljmiller/SED_Tools/actions/workflows/tests.yml"><img src="https://github.com/nialljmiller/SED_Tools/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://pypi.org/project/sed-tools/"><img src="https://img.shields.io/pypi/v/sed-tools" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.18321943"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.18321943.svg" alt="DOI"></a>
</p>

SED_Tools fetches stellar model spectra and photometric filter curves from the
main archives, puts them in one set of units and computes synthetic photometry
from them. It also writes them in the form that the `colors` module of
[MESA](https://docs.mesastar.org/) reads. Everything can be done from the
command line (`sed-tools`) or from Python.

## Getting started

```bash
pip install sed-tools
```

Download the Gaia filters and part of the Kurucz grid, then see what the filter
set contains and where it came from:

```bash
sed-tools filters GAIA/GAIA
sed-tools grids --grids Kurucz2003all --teff 4000 8000 --logg 3 5    # about 110 MB
sed-tools filters-info GAIA/GAIA
```

Running `sed-tools` with no arguments opens an interactive menu instead, and
`sed-tools --help` lists every command.

The same in Python, with the Gaia magnitudes of a solar model:

```python
from sed_tools.api import SED, Filters

Filters.fetch("GAIA", "GAIA")
SED.fetch("Kurucz2003all", teff_min=4000, teff_max=8000, logg_min=3, logg_max=5)
sed = SED.local("Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s")
mags = sed(teff=5777, logg=4.44, metallicity=0.0).photometry("GAIA", system="AB")
print({name: round(result.magnitude, 2) for name, result in mags.items()})
```

These are magnitudes of the flux at the stellar surface, so G is about -38.5
for the Sun. For a star of radius R at distance d, scale the flux by (R/d)^2.

To use the same data in MESA, paste the lines that every download prints into
the `&colors` inlist:

```fortran
instrument  = '/home/you/.sed_tools/data/filters/GAIA/GAIA'
stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'
```

Everything is stored under `~/.sed_tools/data`. `sed-tools config` shows this
location and can move it.

## What it does

**Spectral grids**
- Fetched from the NJM mirror, SVO, MSG or MAST (BOSZ).
- A grid can be downloaded whole, or only the spectra within a range of Teff,
  log g, [M/H] or wavelength.
- Once on disk, grids can be rebuilt, combined, densified and interpolated, and
  spectra from other sources can be imported.

**Filter curves**
- Fetched from the NJM mirror, the instrument teams' own files or SVO.
- Each file records whether the detector counts photons or energy. Mixing the
  two up changes how the spectrum is weighted across the band.
- Where a team publishes the filter, optics, detector QE and site atmosphere
  separately, SED_Tools keeps them separate and multiplies them only when asked.

**Photometry**
- AB and Vega magnitudes of a spectrum through a filter set.
- The filter properties SVO lists (e.g. the pivot and other wavelengths, zero
  points, AB-Vega offsets and A(λ)/A(V)), computed with the same detector
  weighting.
- `Filters.cite("GAIA/GAIA")` prints the references and acknowledgements that
  each data provider asks for.

**Machine learning** (with `sed-tools[full]`)
- Extends spectra with incomplete wavelength coverage.
- Generates a spectrum from Teff, log g and [M/H].

**The NJM mirror** ([data.nialljmiller.com](https://data.nialljmiller.com/sed_tools/))
holds ready-made grids and filter sets. It is optional: without it SED_Tools
falls back on copies already installed, on builders that work from the original
sources and on SVO.

## Using the data in MESA

- MESA reads the absolute paths that each download prints, so nothing needs to
  be copied into MESA's own data folder.
- `sed-tools mesa-path PATH` prints the lines again for any installed grid or
  filter set.
- `sed-tools vega` downloads the Vega spectrum that MESA uses for Vega
  magnitudes.
- Some grids are split into ‘variants’ (e.g. Kurucz2003all has [alpha/M] of 0
  and 0.4), with one folder each. Point MESA at one variant. The grid's top
  folder is for SED_Tools only.
- Do not copy a whole split grid into
  `$MESA_DIR/data/colors_data/stellar_models/`. Its files would mix with MESA's
  own Kurucz2003all, and its lookup table would replace MESA's.

The [MESA guide](https://github.com/nialljmiller/SED_Tools/blob/main/docs/mesa.md)
gives the details.

## Install options

- Python 3.10 or newer.
- `pip install "sed-tools[full]"` adds scipy, scikit-learn, torch, xlrd and
  dust_extinction, for the machine learning tools and a few less common features.
- The [install guide](https://github.com/nialljmiller/SED_Tools/blob/main/docs/install.md)
  covers the other extras, installing from source and the data directory.

## Documentation

- [Quick start](https://github.com/nialljmiller/SED_Tools/blob/main/docs/quickstart.md): a filter set, part of a grid, a spectrum, its magnitudes and the MESA lines
- [Spectral grids](https://github.com/nialljmiller/SED_Tools/blob/main/docs/grids.md): sources, partial downloads, split grids, and rebuilding, combining, densifying and importing
- [Filters](https://github.com/nialljmiller/SED_Tools/blob/main/docs/filters.md): fetching, detector types, components and atmospheres
- [Photometry and zero points](https://github.com/nialljmiller/SED_Tools/blob/main/docs/photometry.md): how bands are integrated, filter properties and zero points
- [MESA](https://github.com/nialljmiller/SED_Tools/blob/main/docs/mesa.md): the inlist lines, Vega and what not to copy
- [Machine learning](https://github.com/nialljmiller/SED_Tools/blob/main/docs/ml.md): the spectrum completer and generator
- [Command line](https://github.com/nialljmiller/SED_Tools/blob/main/docs/cli.md) and [Python API](https://github.com/nialljmiller/SED_Tools/blob/main/docs/python-api.md): every command, the main classes and examples
- [NJM mirror](https://github.com/nialljmiller/SED_Tools/blob/main/docs/njm.md): what it serves and working without it
- [Developing](https://github.com/nialljmiller/SED_Tools/blob/main/docs/developing.md), [Citing](https://github.com/nialljmiller/SED_Tools/blob/main/docs/citing.md), the [changelog](https://github.com/nialljmiller/SED_Tools/blob/main/docs/source/changelog.rst) and the [example notebooks](https://github.com/nialljmiller/SED_Tools/tree/main/jupyter_notebooks)

## Citation

Please cite the archived release on Zenodo. The concept DOI,
[10.5281/zenodo.18321943](https://doi.org/10.5281/zenodo.18321943), covers
every version and resolves to the latest. The DOI of the current version is
below, and the metadata are in
[`CITATION.cff`](https://github.com/nialljmiller/SED_Tools/blob/main/CITATION.cff).

Version 0.6.0: [10.5281/zenodo.24117340](https://doi.org/10.5281/zenodo.24117340)

The filter curves and spectra belong to the teams that published them, so
please cite them as well (`Filters.cite` lists them).

## Contributing and licence

Bug reports and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md),
the [Code of Conduct](https://github.com/nialljmiller/SED_Tools/blob/main/CODE_OF_CONDUCT.md)
and the [Security Policy](https://github.com/nialljmiller/SED_Tools/blob/main/SECURITY.md).

We thank [@andysantarelli](https://github.com/andysantarelli),
[@tianzhijia](https://github.com/tianzhijia) and
[@rhdtownsend](https://github.com/rhdtownsend) for their issues and
suggestions, and MESA, the SVO Filter Profile Service, MAST and Rich Townsend's
MSG grids for the data and services SED_Tools relies on.

SED_Tools is released under the
[MIT License](https://github.com/nialljmiller/SED_Tools/blob/main/LICENSE).
