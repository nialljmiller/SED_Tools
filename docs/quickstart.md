# Quick start

This page takes one filter set and part of one spectral grid from the
download through to magnitudes and the lines MESA needs. It downloads
about 110 MB in total, and every command prints where it wrote its files.

## 1. Download a filter set and the Vega spectrum

```bash
sed-tools filters Generic/Johnson
sed-tools vega
```

The first command installs the Johnson UBVRIJM curves under
`~/.sed_tools/data/filters/Generic/Johnson/`. The second writes NJM's Vega
spectrum to `~/.sed_tools/data/vega/vega_flam.csv`. Each prints the line MESA
needs (`instrument = '...'` and `vega_sed = '...'`).

## 2. Download part of a spectral grid

```bash
sed-tools grids --grids Kurucz2003all --teff 4000 8000 --logg 3 5
```

Only the spectra with 4000 K ≤ Teff ≤ 8000 K and 3 ≤ log g ≤ 5 are downloaded.
Kurucz2003all has two [alpha/M] values, 0 and 0.4, so SED_Tools splits it into
one folder per value. Each of these ‘variants’ has its own `flux_cube.bin` and
`lookup_table.csv`, and the download prints one `stellar_atm` line per variant.

## 3. Interpolate a spectrum and compute magnitudes

```python
from sed_tools.api import SED, Filters

sed = SED.local("Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s")
sun = sed(teff=5777, logg=4.44, metallicity=0.0)
print(sun.wavelength[:3], sun.flux[:3])            # Å, erg/s/cm²/Å at the stellar surface

ab = sun.photometry("Johnson", system="AB")
vega = sun.photometry("Johnson", system="Vega", vega_spectrum=Filters.fetch_vega())
print({band: round(r.magnitude, 3) for band, r in ab.items()})
print({band: round(r.magnitude, 3) for band, r in vega.items()})
```

These are magnitudes of the flux at the stellar surface. For a star of
radius R at distance d, add `-5 * log10(R / d)`, with R and d in the same unit.
[Photometry and zero points](photometry.md) explains the magnitude systems.

Loading the grid's top folder instead interpolates every axis, [alpha/M]
included:

```python
from sed_tools.api import SED

spectrum = SED.local("Kurucz2003all")(5777, 4.44, 0.0, alpha=0.2)
```

## 4. Hand the files to MESA

```bash
sed-tools mesa-path ~/.sed_tools/data/filters/Generic/Johnson
sed-tools mesa-path ~/.sed_tools/data/stellar_models/Kurucz2003all
```

Each prints the absolute, quoted line to paste into the `&colors` namelist.
For the split grid it prints one `stellar_atm` line per variant. Use one of
them. [MESA](mesa.md) gives the details.

## Next

- [Spectral grids](grids.md) for other grids and sources, and for building and combining them
- [Filters](filters.md) for other instruments, filter components and atmospheres
- [Command line](cli.md) and [Python API](python-api.md) for every command and class
