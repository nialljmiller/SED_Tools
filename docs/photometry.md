# Photometry and zero points

## Magnitudes from a spectrum

```text
EvaluatedSED.photometry(*filters, system="AB", vega_spectrum=None) -> {band: PhotometryResult(magnitude, flux_density, system, filter_name)}
```

`photometry` is a method of the spectrum `sed(teff, logg, metallicity)`
returns ([Python API](python-api.md#loading-and-interpolating)); for a table
of stars use [`photometry_table`](pipelines.md). All systems come from
`sed_tools.photometry.band_magnitude`, and `system` is not case-sensitive.

| `system` | Zero point | `flux_density` |
|---|---|---|
| `"AB"` (default) | 3631 Jy | band-averaged f_ν in erg/s/cm²/Hz |
| `"ST"` | 3.631e-9 erg/s/cm²/Å (m_ST = −2.5 log₁₀ f_λ − 21.10) | band-averaged f_λ in erg/s/cm²/Å |
| `"Vega"` | the band's Vega zero point | band-averaged f_λ in erg/s/cm²/Å |

- The Vega zero point comes from the first of: `vega_spectrum=` (a path or a
  loaded spectrum); the zero point the curve's header states; the band's
  `ZeroPointVega_flam` in the `properties.json` beside the curve, which an NJM
  download saves. An NJM set therefore needs no Vega spectrum; with none of the
  three, ValueError. `Filters.fetch_vega()` downloads NJM's Vega spectrum, the
  one MESA uses, and returns its path ([MESA](mesa.md#the-vega-spectrum)).
- A Vega spectrum whose first line is `WAVELENGTH,FLUX` is read in Å, as that
  format defines. Another spectrum file without a stated wavelength unit has it
  inferred from its values, with a warning; a first line
  `# WavelengthUnit: Angstrom` (or nm, um, mm, m) states it. The flux cube tool
  takes one as `--vega-sed` and otherwise searches for one only for a curve
  that states no zero point.
- Magnitudes are those of the surface flux, as the grids store it (the Sun's
  G ≈ −38.5 AB). For a star of radius R at distance d, add −5 log₁₀(R/d), with
  R and d in the same unit.
- A band flux of zero gives an infinite magnitude and a negative one NaN, with
  no error. A band reaching beyond the spectrum's wavelengths gives one
  warning naming the filters, and the flux there counts as zero.

### Naming the filters

`photometry`, `photometry_table` and `sed-tools photometry --filters` take any
mix of:

- a filter set's folder name under the filter root (`"GAIA"` finds
  `filters/GAIA/GAIA/*.dat`; `"Generic/Johnson"` that instrument's curves);
- a band file's stem (`"Gbp"`) when only one installed file has it;
- a path to a `.dat` file or an instrument folder;
- a `FilterCurve` (`sed_tools.photometry.load_filter_curve`) or a
  `(name, path)` tuple that renames a band.

A name matching several files raises an error listing them. Components and
composed products are not found by name; give their folder.

## How a band is integrated

Every band quantity (band averages, zero points, pivot and other wavelengths)
uses one rule, `sed_tools.photometry.band_integral`:

1. The wavelengths are the curve's own samples, the spectrum's samples inside
   the band and extra points that split any step longer than λ/R, with
   R = `BAND_RESOLVING_POWER`.
2. The spectrum is put onto them by the rule used everywhere between a
   spectrum's samples, in the cube builders too
   (`sed_tools.photometry.resample_to_grid`): log F linear in λ between two
   positive samples, F linear where either is zero or negative. On coarsely
   sampled continua the log rule is the closer (Johnson M on a Husfeld-like
   sampling: 0.02 mag off instead of 0.10).
3. T and F are linear between those wavelengths and the integral of their
   product is exact. The linear form is exact for T and follows the log rule
   for F to about 1e-6 on a smooth continuum and 1e-3 on a steep step longer
   than λ/R (a factor 5 over 100 Å); where the spectrum's own steps are
   shorter than λ/R nothing is approximated.
4. An energy-counting curve is weighted by T(λ), a photon-counting one by
   T(λ)·λ ([detector types](filters.md#photon--and-energy-counting-curves)).

`sed_tools.photometry.band_sampling(wavelengths, curve)` gives the share of a
band's weight that lies outside the wavelengths and in coarse stretches;
`sed-tools coverage --filters` uses it.

## Filter properties and zero points

```text
sed_tools.filters.properties.curve_properties(path, vega=None, sun=None) -> dict
load_vega(path, wavelength_unit="angstrom"), load_sun(...) -> (wavelength in Å, f_λ in erg/s/cm²/Å)
Filters.properties(facility, instrument, *, filter_root=None, refresh=False, offline=False)
```

`sed_tools.filters.properties` computes what the Spanish Virtual Observatory
(SVO) Filter Profile Service lists for a curve; its module docstring gives the
definitions.

| Key | Quantity |
|---|---|
| `WavelengthMean`, `WavelengthPivot`, `WavelengthPeak`, `WavelengthCen`, `WavelengthMin`, `WavelengthMax` | Mean, pivot, peak, central, minimum and maximum wavelengths (Å; minimum and maximum where T is at least 1 % of its peak) |
| `FWHM`, `WidthEff` | Full width at half maximum (FWHM) and effective width (Å) |
| `WavelengthEff`, `WavelengthPhot` | Vega-weighted effective and photon wavelengths (Å) |
| `ZeroPointVega_flam`, `ZeroPointAB_flam`, `ZeroPointST_flam` | Zero points in f_λ (erg s⁻¹ cm⁻² Å⁻¹) |
| `ZeroPointVega_Jy`, `ZeroPointAB_Jy`, `ZeroPointST_Jy` | Zero points in f_ν (Jy) |
| `ABminusVega`, `STminusVega` | m_AB − m_Vega and m_ST − m_Vega (≈ 1.86 for 2MASS Ks) |
| `Fsun` | The Sun's band-averaged f_λ at 1 astronomical unit (AU; erg s⁻¹ cm⁻² Å⁻¹), when a solar spectrum is given |
| `AfAv` | A(λ)/A(V) at the pivot for the [Fitzpatrick (1999)](https://ui.adsabs.harvard.edu/abs/1999PASP..111...63F) law with R_V = 3.1 |

Rules:

- The pivot, zero points and `Fsun` use the photometry's detector-aware
  weights, so band-averaged f_λ and f_ν convert exactly.
- Without a Vega spectrum the Vega-based values are `None`, as is `Fsun`
  without a solar spectrum (`load_sun` reads one at 1 AU).
- NJM's solar spectrum is CALSPEC's `sun_reference_stis_002` below 9600 Å and
  `sun_mod_001` above (the composite the SVO Filter Profile Service uses), at
  `https://data.nialljmiller.com/sed_tools/sun/sun_flam.csv`.
- NJM serves the values precomputed in each instrument's `properties.json`,
  computed with MESA's `vega_flam.csv` so they agree with MESA's `colors`
  module; `Filters.properties` reads them (keyed `["bands"][band]`) from the
  file beside the curves or from NJM. For a set not from NJM it computes them
  from the installed curves, `definitions["source"]` reading
  `computed by SED_Tools from the curves in <folder>`, with `Fsun` empty, as
  only NJM serves the solar spectrum. A set from SVO keeps SVO's detector
  label except where SED_Tools records its team's
  ([Filters](filters.md#photon--and-energy-counting-curves)), so its
  properties can differ from NJM's.
- `AfAv` uses the `F99` class of
  [dust_extinction](https://github.com/karllark/dust_extinction) (Gordon 2024,
  [JOSS 9(100), 7023](https://doi.org/10.21105/joss.07023)), installed with
  the `extinction` or `full` extra. Without it `AfAv` is `None` with a warning
  saying why. It is also `None` where the pivot lies outside the law's range
  (1000 Å to 3.33 µm); the law is never extrapolated. A(V) is the law's own
  (V-band averaged) normalisation, so `AfAv` is 1 at 5414 Å, not 5500 Å.
  SVO's `Af/AV` uses another law, so the two differ.

## Display colours

```text
sed_tools.filters.display.instrument_colors(curve_paths) -> {band: {"DisplayColor": "#rrggbb", ...}}
```

- Colours are computed from each band's curve. Mostly visible bands (at least
  half the throughput between 380 and 750 nm) get their true colour: daylight
  (D65 of the International Commission on Illumination, CIE) seen through the curve with the CIE 1931 colour-matching functions
  shipped with the package.
- Ultraviolet and infrared bands get false colours in wavelength order,
  continuing bluer or redder next to visible bands; an all-infrared or
  all-ultraviolet instrument spans a rainbow shifted towards that regime.
- NJM serves them in `properties.json` (`DisplayColor`), for its website and
  `Filters.plot`. One instrument's bands keep their own colours; a plot across
  instruments colours the selection as one set.
