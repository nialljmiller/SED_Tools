# Photometry and zero points

This page shows how to get synthetic magnitudes, then how SED_Tools integrates
a band and computes filter properties.

## Magnitudes from a spectrum

An interpolated spectrum (`EvaluatedSED`, what `sed(teff, logg, metallicity)`
returns) computes synthetic magnitudes with `photometry`:

```python
from sed_tools.api import SED, Filters

sed = SED.local("Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s")
sun = sed(teff=5777, logg=4.44, metallicity=0.0)

ab = sun.photometry("GAIA", system="AB")
for name, result in ab.items():
    print(name, result.magnitude, result.flux_density, result.system)

vega = sun.photometry("Generic/Johnson", system="Vega", vega_spectrum=Filters.fetch_vega())
print(vega["V"].magnitude)
```

| `system` | Zero point | `flux_density` |
|---|---|---|
| `"AB"` (the default) | 3631 Jy | band-averaged f_ν in erg/s/cm²/Hz |
| `"ST"` | 3.631e-9 erg/s/cm²/Å (m_ST = −2.5 log₁₀ f_λ − 21.10) | band-averaged f_λ in erg/s/cm²/Å |
| `"Vega"` | the Vega zero point | band-averaged f_λ in erg/s/cm²/Å |

`system` is not case-sensitive, and all three come from
`sed_tools.photometry.band_magnitude`.

A Vega magnitude takes its zero point from the first of these that exists:

1. A Vega spectrum given as `vega_spectrum=` (a path or a loaded spectrum).
2. The zero point the filter file's header states.
3. The band's `ZeroPointVega_flam` in the `properties.json` beside the curve,
   which an NJM download saves with the set.

So `sun.photometry("Generic/Johnson", system="Vega")` needs no spectrum for an
NJM set. Without any of them it raises ValueError. `Filters.fetch_vega()`
downloads NJM's Vega spectrum, the one MESA uses, and returns its path. The
cube tool (`python -m sed_tools.cube.tool`) takes such a spectrum as
`--vega-sed`, and without it searches for one only for a curve that states no
zero point. A file in that format (first line `WAVELENGTH,FLUX`) is read in Å
as the format defines. A spectrum file of another format that states no
wavelength unit has it inferred from its values, with a warning. A line
`# WavelengthUnit: Angstrom` (or nm, um, mm, m) at the top of the file states
it.

The magnitudes are those of the surface flux, as the grids store it. For a
star of radius R at distance d, add `-5 * log10(R / d)` (R and d in the same
unit). The Sun's surface flux gives G ≈ −38.5 (AB).

A band flux of zero gives an infinite magnitude and a negative one gives NaN,
as computed, with no error. A band that reaches beyond the spectrum's
wavelengths gives one warning naming the filters, and the flux there counts as
zero.

### Naming the filters

`photometry` accepts any mix of:

- A filter set's folder name under the filter root. `"GAIA"` finds
  `filters/GAIA/GAIA/*.dat`, and `"Generic/Johnson"` finds that instrument's
  curves.
- A band file's stem, such as `"Gbp"`, when only one installed file has it.
- A path to a `.dat` file or to an instrument folder.
- A `FilterCurve` (from `sed_tools.photometry.load_filter_curve`) or a
  `(name, path)` tuple to rename a band.

A name that matches more than one file raises an error listing them. Pass a
full path or an instrument folder instead. Components and composed products
are not found by name, so give their folder.

```python
from pathlib import Path
from sed_tools.api import SED

sed = SED.local("Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s")
spec = sed(teff=6000, logg=4.0, metallicity=-1.0)
gaia = Path.home() / ".sed_tools/data/filters/GAIA/GAIA"
mags = {name: r.magnitude for name, r in spec.photometry(gaia / "Gbp.dat", gaia / "Grp.dat").items()}
print(mags["Gbp"] - mags["Grp"])
```

## Magnitudes for a table of stars

`photometry_table` returns the magnitudes of a table of stars in one call. It
is the call for pipelines, and `sed-tools photometry` runs it on a CSV file
([Command line](cli.md)).

```python
import pandas as pd
from sed_tools import photometry_table

# Kurucz2003all is split by [alpha/M], so each star needs an alpha column too
stars = pd.DataFrame({"id": ["Sun", "K dwarf"], "teff": [5777, 4500], "logg": [4.44, 4.6],
                      "metallicity": [0.0, -0.2], "alpha": [0.0, 0.0],
                      "radius": [1.0, 0.7], "distance": [10.0, 25.0]})
mags = photometry_table(stars, "Kurucz2003all", ["GAIA", "Generic/Johnson"], ["AB", "Vega"])
print(mags[["id", "G_AB", "V_Vega"]])
```

- `stars` is a DataFrame, a list of dicts or a dict of columns, with a row per
  star giving `teff` (K), `logg` and `metallicity` ([M/H]). A grid split by an
  extra axis (alpha, ...) needs a column for each, named as `SED.local`'s
  keywords are (`alpha_fe` finds `[alpha/Fe]`: case and punctuation are
  ignored).
- With both `radius` (R☉) and `distance` (pc), the magnitudes are apparent,
  with −5 log₁₀(R/d) added. Otherwise they are those of the surface flux.
- Every other column (an ID, a survey's own columns) is kept unchanged. The
  result is the input table followed by one column of magnitudes per band and
  system, named `<band>_<system>` such as `G_AB` and `V_Vega` (or
  `Johnson/J_AB` where two sets share a band name).
- `grid` is a local grid's name, `<grid>/<variant>` or its folder. `filters`
  takes what `photometry` takes (see ‘Naming the filters’ above), read once
  for the whole table.
- `vega_spectrum=` works as for `photometry`.
- A star outside the grid is clamped to its edge. With `fill_gaps=False` it
  raises ValueError instead. A star beside a point the grid has no spectrum
  for is interpolated linearly over the filled corners of its cell, or gets
  NaN where they carry less than half of the weight, whatever `fill_gaps`
  is ([Pipelines](pipelines.md)).

## How a band is integrated

Every band quantity (band averages, zero points, pivot and other wavelengths)
uses one rule, in `sed_tools.photometry.band_integral`:

1. The integral is taken on the curve's own samples, the spectrum's
   wavelengths inside the band and extra points that split any step longer
   than λ/R, with R = `BAND_RESOLVING_POWER`.
2. The spectrum is put onto those wavelengths by the rule SED_Tools uses
   everywhere between a spectrum's samples, in the cube builders too
   (`sed_tools.photometry.resample_to_grid`). Log F is linear in λ between two
   positive samples, and F is linear between two where either is zero or
   negative. On coarsely sampled continua the log rule is the closer of the
   two (Johnson M on a Husfeld-like sampling is 0.02 mag off instead of 0.10).
3. T and F are taken as linear between those wavelengths, and the integral of
   their product (times λ for a photon-counting curve) is exact. The linear
   form is exact for T. For F it follows the log rule to about 1e-6 on a
   smooth continuum and 1e-3 on a steep step longer than λ/R (a factor 5
   over 100 Å). Where a spectrum's own steps are shorter than λ/R, the
   wavelengths are its own samples and nothing is approximated.
4. An energy-counting curve is weighted by T(λ) and a photon-counting one by
   T(λ)·λ. [Filters](filters.md) explains `DetectorType`.

`sed_tools.photometry.band_sampling(wavelengths, curve)` reports how well a
spectrum's or a cube's wavelengths sample a band, as the share of the band's
weight that lies outside them and in coarse stretches. `sed-tools
coverage --filters` uses it ([Spectral grids](grids.md)).

## Filter properties and zero points

`sed_tools.filters.properties` computes the values the Spanish Virtual
Observatory (SVO) Filter Profile Service lists for a curve:

- Mean, pivot, peak, central, minimum and maximum wavelengths.
- FWHM and effective width.
- The Vega-weighted effective and photon wavelengths.
- Vega, AB and ST zero points, in f_λ and in Jy.
- The AB−Vega and ST−Vega magnitude offsets (m_AB − m_Vega ≈ 1.86 for 2MASS
  Ks).
- `Fsun`, the Sun's band-averaged f_λ at 1 AU (erg s⁻¹ cm⁻² Å⁻¹), when a solar
  spectrum is given.
- `AfAv`, the extinction ratio A(λ)/A(V) at the pivot wavelength, from the
  [Fitzpatrick (1999)](https://ui.adsabs.harvard.edu/abs/1999PASP..111...63F)
  law with R_V = 3.1.

The pivot, zero points and `Fsun` use the same detector-aware weights as the
photometry above, so band-averaged f_λ and f_ν convert exactly. The module
docstring gives the definitions.

```python
from pathlib import Path
from sed_tools.api import Filters
from sed_tools.filters.properties import curve_properties, load_vega

vega = load_vega(Filters.fetch_vega())                          # wavelength in Å, f_λ in erg/s/cm²/Å
ks = curve_properties(Path.home() / ".sed_tools/data/filters/2MASS/2MASS/Ks.dat", vega)
print(ks["WavelengthPivot"], ks["ZeroPointVega_Jy"], ks["ABminusVega"], ks["AfAv"])
```

Without a Vega spectrum the Vega-based values are `None`, as is `Fsun` without
a solar spectrum. `load_sun(path)` reads a solar spectrum at 1 AU in the same
two-column format. NJM serves the one it uses, CALSPEC's
`sun_reference_stis_002` below 9600 Å and `sun_mod_001` above (the composite
the SVO Filter Profile Service uses), at
`https://data.nialljmiller.com/sed_tools/sun/sun_flam.csv`:

```bash
curl -sSfo ~/sun_flam.csv https://data.nialljmiller.com/sed_tools/sun/sun_flam.csv
```

```python
from pathlib import Path
from sed_tools.api import Filters
from sed_tools.filters.properties import curve_properties, load_sun, load_vega

vega = load_vega(Filters.fetch_vega())
sun = load_sun(Path.home() / "sun_flam.csv")
ks = curve_properties(Path.home() / ".sed_tools/data/filters/2MASS/2MASS/Ks.dat", vega, sun)
print(ks["Fsun"])
```

NJM serves these values precomputed for every instrument in its
`properties.json`, and `Filters.properties("2MASS", "2MASS")` reads them. They
are computed with MESA's `vega_flam.csv`, so they agree with MESA's `colors`
module.

`AfAv` is computed by the `F99` class of
[dust_extinction](https://github.com/karllark/dust_extinction) (Gordon 2024,
[JOSS 9(100), 7023](https://doi.org/10.21105/joss.07023)), an optional
dependency installed with `pip install "sed-tools[extinction]"`.

- Without dust_extinction, `AfAv` is `None` and a warning says why.
- `AfAv` is also `None` where the pivot lies outside the range dust_extinction
  defines for the law (1000 Å to 3.33 µm), as the law is never extrapolated.
- A(V) is the law's own normalisation (V-band averaged), so `AfAv` is 1 at
  5414 Å, not at 5500 Å.
- SVO's `Af/AV` uses a different law, so the two differ.

## Display colours

`sed_tools.filters.display` gives each band a colour for plotting, computed
from the band's curve rather than guessed from its name:

- Mostly visible bands (at least half the throughput between 380 and 750 nm)
  get their true colour, daylight (CIE D65) seen through the curve with the
  CIE 1931 colour-matching functions shipped with the package.
- Ultraviolet and infrared bands get false colours in wavelength order. Next
  to visible bands, they continue bluer or redder. In an all-infrared or
  all-ultraviolet instrument, they span a rainbow shifted towards that regime.

```python
from pathlib import Path
from sed_tools.filters.display import instrument_colors

folder = Path.home() / ".sed_tools/data/filters/2MASS/2MASS"
colors = instrument_colors(sorted(folder.glob("*.dat")))
print(colors["J"]["DisplayColor"])                # "#6cee2b"
```

NJM serves the colours in `properties.json` (`DisplayColor`), and both its
website and `Filters.plot` use them. One instrument's bands keep their own
colours, whereas a plot across instruments colours the selection as one set.
