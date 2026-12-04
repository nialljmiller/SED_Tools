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

SED_Tools downloads stellar spectral grids (model spectra indexed by Teff,
log g and [M/H]) and photometric filter transmission curves, and converts them
to one set of units. It is the data-preparation pipeline for the `colors`
module of [MESA](https://docs.mesastar.org/)
([colors/README.rst](https://github.com/MESAHub/mesa/blob/main/colors/README.rst)),
and so it writes the flux cubes, lookup tables and filter folders that MESA
reads. [SED_Model](https://github.com/nialljmiller/SED_Model) reads the same
files. Everything can be done from the command line (`sed-tools`) or from
within Python.

The spectral grids come from the NJM mirror, SVO, MSG or MAST (in the case of
BOSZ). A grid does not have to be downloaded whole. Instead, the download can
be limited to the spectra within a given range of Teff, log g, [M/H] or
wavelength. Once on
disk a grid can be rebuilt, combined with others, densified and interpolated.

The filter curves come from the NJM mirror, the instrument teams' own files or
SVO. Care has been taken to record in each file whether the curve is for a
photon-counting or an energy-counting detector, as confusing the two changes
how the spectrum is weighted across the band. Where a team publishes the parts
of the optical path separately (i.e. the filter, the optics, the detector QE
and the site's atmosphere) SED_Tools keeps them separate and only multiplies
them together when asked to.

From these SED_Tools computes synthetic photometry, filter properties and zero
points. It can also search the filters and print the citations that each data
provider asks for. The machine learning tools extend spectra with incomplete
wavelength coverage, or generate a spectrum from its parameters.

The NJM mirror ([data.nialljmiller.com](https://data.nialljmiller.com/sed_tools/))
is optional. Without it SED_Tools falls back on copies that are already
installed, on builders that work from the original sources and on SVO.

## Install

```bash
pip install sed-tools
pip install "sed-tools[full]"
```

Python 3.10 or newer is needed. The `full` extra adds scipy, scikit-learn,
torch, xlrd and dust_extinction, which are needed for the machine learning
tools and a few less common features (these are listed on the
[install page](https://github.com/nialljmiller/SED_Tools/blob/main/docs/install.md)).
By default the data are stored under
`~/.sed_tools/data`, and `sed-tools config` shows this location and can change
it.

## Quick start: command line

Running `sed-tools` with no arguments opens an interactive menu. Each step can
also be run directly, for example:

```bash
sed-tools filters GAIA/GAIA
sed-tools grids --grids Kurucz2003all --teff 4000 8000 --logg 3 5
sed-tools filters-info GAIA/GAIA
```

The first line downloads the Gaia filter set. The second downloads the part of
Kurucz2003all between 4000 and 8000 K and log g of 3 to 5 (about 110 MB), and
the third shows what the filter set contains and where it came from.
`sed-tools --help` lists every command, and `sed-tools <command> --help` gives
the options of each.

## Quick start: Python

The same download from Python, followed by the Gaia magnitudes of a solar
model:

```python
from sed_tools.api import SED, Filters

Filters.fetch("GAIA", "GAIA")
SED.fetch("Kurucz2003all", teff_min=4000, teff_max=8000, logg_min=3, logg_max=5)
sed = SED.local("Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s")
mags = sed(teff=5777, logg=4.44, metallicity=0.0).photometry("GAIA", system="AB")
print({name: round(result.magnitude, 2) for name, result in mags.items()})
```

We note that these are magnitudes of the flux at the stellar surface, which is
why G comes out at about -38.5 for the Sun. For a star of radius R at a
distance d the flux has to be scaled by (R/d)^2.

## Using the data in MESA

Every download prints the lines that belong in the `&colors` inlist, for example:

```fortran
instrument  = '/home/you/.sed_tools/data/filters/GAIA/GAIA'
stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'
```

Paste them as printed. MESA reads these absolute paths directly, hence there is
no need to copy anything into MESA's own data folder. If the lines are needed
again, `sed-tools mesa-path PATH` prints them for any installed grid or filter
set. The Vega spectrum that MESA uses for Vega magnitudes is downloaded with
`sed-tools vega`.

Some grids are split into ‘variants’. Kurucz2003all, for example, comes with
[alpha/M] of 0 and 0.4, and each of these has its own folder. MESA reads one
variant at a time, and the top folder of the grid is only there for SED_Tools.
Caution should be taken not to copy a whole split grid into
`$MESA_DIR/data/colors_data/stellar_models/`, as its files would mix with
MESA's own Kurucz2003all and its lookup table would replace MESA's. The
[MESA guide](https://github.com/nialljmiller/SED_Tools/blob/main/docs/mesa.md)
gives the details.

## Documentation

The full documentation is in
[docs/](https://github.com/nialljmiller/SED_Tools/blob/main/docs/README.md).
There are pages on
[installing](https://github.com/nialljmiller/SED_Tools/blob/main/docs/install.md),
a [quick start](https://github.com/nialljmiller/SED_Tools/blob/main/docs/quickstart.md),
[spectral grids](https://github.com/nialljmiller/SED_Tools/blob/main/docs/grids.md),
[filters](https://github.com/nialljmiller/SED_Tools/blob/main/docs/filters.md),
[photometry and zero points](https://github.com/nialljmiller/SED_Tools/blob/main/docs/photometry.md),
[MESA](https://github.com/nialljmiller/SED_Tools/blob/main/docs/mesa.md),
the [machine learning tools](https://github.com/nialljmiller/SED_Tools/blob/main/docs/ml.md),
the [command line](https://github.com/nialljmiller/SED_Tools/blob/main/docs/cli.md),
the [Python API](https://github.com/nialljmiller/SED_Tools/blob/main/docs/python-api.md),
the [NJM mirror](https://github.com/nialljmiller/SED_Tools/blob/main/docs/njm.md),
[developing SED_Tools](https://github.com/nialljmiller/SED_Tools/blob/main/docs/developing.md)
and [citing it](https://github.com/nialljmiller/SED_Tools/blob/main/docs/citing.md).
The [changelog](https://github.com/nialljmiller/SED_Tools/blob/main/docs/source/changelog.rst)
records what changed in each release, and the
[notebooks](https://github.com/nialljmiller/SED_Tools/tree/main/jupyter_notebooks)
work through examples.

## Citation

If you use SED_Tools in published work, please cite the archived release on
Zenodo. The concept DOI,
[10.5281/zenodo.18321943](https://doi.org/10.5281/zenodo.18321943), covers
every version and always resolves to the latest one. The DOI of the current
version is given below, and the citation metadata are also given in
[`CITATION.cff`](https://github.com/nialljmiller/SED_Tools/blob/main/CITATION.cff).

Version 0.6.0: [10.5281/zenodo.24117340](https://doi.org/10.5281/zenodo.24117340)

The filter curves and spectra themselves belong to the teams that published
them, and they should be cited as well. `Filters.cite("GAIA/GAIA")` prints
their references, along with any acknowledgement the provider asks for.

## Contributing and licence

Bug reports and pull requests are welcome (see
[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md),
along with the [Code of Conduct](https://github.com/nialljmiller/SED_Tools/blob/main/CODE_OF_CONDUCT.md)
and the [Security Policy](https://github.com/nialljmiller/SED_Tools/blob/main/SECURITY.md)).
We thank [@andysantarelli](https://github.com/andysantarelli),
[@tianzhijia](https://github.com/tianzhijia) and
[@rhdtownsend](https://github.com/rhdtownsend) for the issues they raised and
their suggestions. We also thank MESA, the SVO Filter Profile Service, MAST and
Rich Townsend's MSG grids for the data and services that SED_Tools relies on.

SED_Tools is released under the
[MIT License](https://github.com/nialljmiller/SED_Tools/blob/main/LICENSE).
