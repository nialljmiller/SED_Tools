# Photometry and zero points

## Magnitudes from a spectrum

```text
EvaluatedSED.photometry(*filters, system="AB", vega_spectrum=None) -> {band: PhotometryResult(magnitude, flux_density, system, filter_name)}
```

A method of what `sed(teff, logg, metallicity)` returns
([Python API](python-api.md#loading-and-interpolating)). `system` is not
case-sensitive.

| `system` | Zero point | `flux_density` |
|---|---|---|
| `"AB"` (default) | 3631 Jy | band-averaged f_ν in erg/s/cm²/Hz |
| `"ST"` | 3.631e-9 erg/s/cm²/Å (m_ST = −2.5 log₁₀ f_λ − 21.10) | band-averaged f_λ in erg/s/cm²/Å |
| `"Vega"` | the band's Vega zero point | band-averaged f_λ in erg/s/cm²/Å |

- The Vega zero point comes from the first of: `vega_spectrum=` (a path or a
  spectrum); the curve header's zero point; `ZeroPointVega_flam` in the
  `properties.json` beside the curve. With none, ValueError.
- A Vega file starting `WAVELENGTH,FLUX` is in Å; other files state
  `# WavelengthUnit: Angstrom` (or nm, um, mm, m), else the unit is inferred
  with a warning.
- Magnitudes are of the surface flux (the Sun's G ≈ −38.5 AB). For radius R
  at distance d, add −5 log₁₀(R/d), R and d in one unit.
- Zero band flux gives an infinite magnitude, negative flux NaN. Where a band
  reaches beyond the spectrum the flux counts as zero, with a warning.

### Naming the filters

`photometry`, `photometry_table` and `sed-tools photometry --filters` take a
mix of set names (`"GAIA"`, `"Generic/Johnson"`), unique band stems
(`"Gbp"`), paths to `.dat` files or instrument folders, `FilterCurve`s
(`sed_tools.photometry.load_filter_curve`) and `(name, path)` tuples. An
ambiguous name is an error. Components and products are given by folder.

## How a band is integrated

One rule, `sed_tools.photometry.band_integral`, for every band quantity:

1. Wavelengths: the curve's samples, the spectrum's samples in the band and
   points splitting steps longer than λ/R (R = `BAND_RESOLVING_POWER`).
2. The spectrum is resampled by `sed_tools.photometry.resample_to_grid`: log F
   linear between positive samples, else F linear.
3. T and F are linear between those wavelengths; the integral is exact.
4. Weight T(λ) (energy-counting) or T(λ)·λ (photon-counting)
   ([detector types](filters.md#photon--and-energy-counting-curves)).

`sed_tools.photometry.band_sampling(wavelengths, curve)` gives the share of a
band's weight outside the wavelengths or in coarse stretches.

## Filter properties and zero points

```text
sed_tools.filters.properties.curve_properties(path, vega=None, sun=None) -> dict
load_vega(path, wavelength_unit="angstrom"), load_sun(...) -> (wavelength in Å, f_λ in erg/s/cm²/Å)
Filters.properties(facility, instrument, *, filter_root=None, refresh=False, offline=False)
```

The quantities of the Spanish Virtual Observatory (SVO) Filter Profile
Service (definitions in the module docstring):

- `WavelengthMean`, `WavelengthPivot`, `WavelengthPeak`, `WavelengthCen`,
  `WavelengthMin`, `WavelengthMax` (Å; min and max where T ≥ 1 % of peak);
- `FWHM` (full width at half maximum), `WidthEff` (Å);
- `WavelengthEff`, `WavelengthPhot`: Vega-weighted (Å);
- `ZeroPointVega_flam`, `ZeroPointAB_flam`, `ZeroPointST_flam`
  (erg s⁻¹ cm⁻² Å⁻¹) and `ZeroPointVega_Jy`, `ZeroPointAB_Jy`,
  `ZeroPointST_Jy`;
- `ABminusVega`, `STminusVega`: m_AB − m_Vega, m_ST − m_Vega;
- `Fsun`: the Sun's band-averaged f_λ at 1 astronomical unit, given a solar
  spectrum;
- `AfAv`: A(λ)/A(V) at the pivot, Fitzpatrick (1999), R_V = 3.1.

Rules:

- Detector-aware weights throughout. Vega-based values need a Vega spectrum
  and `Fsun` a solar one, else `None`.
- NJM's `properties.json` values use MESA's `vega_flam.csv` and NJM's Sun
  (CALSPEC `sun_reference_stis_002` below 9600 Å, `sun_mod_001` above). For
  other sets `Filters.properties` computes them from the curves, without
  `Fsun`.
- `AfAv` uses dust_extinction's `F99` (the `extinction` or `full` extra;
  without it `None`). `None` outside 1000 Å–3.33 µm. It is 1 at 5414 Å.

## Display colours

```text
sed_tools.filters.display.instrument_colors(curve_paths) -> {band: {"DisplayColor": "#rrggbb", ...}}
```

Bands with at least half their throughput in 380–750 nm get their true
colour; others false colours in wavelength order. NJM serves them as
`DisplayColor` in `properties.json`.
