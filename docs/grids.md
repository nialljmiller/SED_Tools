# Spectral grids

A spectral grid is a set of model spectra indexed by effective temperature
(Teff, K), surface gravity (log g, dex) and metallicity ([M/H], dex). Every
spectrum is stored with wavelength in Å and surface flux in erg/s/cm²/Å.

## Downloading

```text
sed-tools grids [--source {njm,svo,msg,mast,all}] [--grids NAME ...] [--teff LOW HIGH] [--logg LOW HIGH]
                [--meta LOW HIGH] [--wavelength LOW HIGH] [--workers N] [--no-cube] [--flux-unit UNIT] [--base DIR]
```

- Sources:
  - `njm`: the [NJM mirror](https://data.nialljmiller.com/sed_tools/), cut on
    the server;
  - `svo`: the [Spanish Virtual Observatory (SVO) Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/);
  - `msg`: [Multidimensional Spectral Grids (MSG)](https://madstar.richtownsend.dev/static.php?ref=msg-grids);
  - `mast`: [BOSZ](https://archive.stsci.edu/prepds/bosz/), including BOSZ
    2024, at the Mikulski Archive for Space Telescopes;
  - `all`. Without `--source`, NJM first
    ([order of sources](njm.md#order-of-sources)).
- Python: `SED.fetch` ([Python API](python-api.md#downloading)).
- Without a terminal it needs `--grids`; in one, with no options, it asks.
- Writes `stellar_models/<grid>/` ([Rebuilding](#rebuilding)), the same
  whatever the source, and prints the MESA `stellar_atm` line(s).
- `--teff`, `--logg`, `--meta`, `--wavelength`: cuts in K, dex, dex and Å;
  one bound leaves the other side open. `--workers N`: parallel downloads.
- Fetched again, a complete folder is used as it is; wider bounds download
  the rest. Separate selections in one folder leave empty nodes (flux 0).

### Flux units

- A declared unit is converted ([forms read](#importing-your-own-spectra)).
  Undeclared: asks in a terminal, else stops unless `--flux-unit` is `flam`,
  `fnu`, `fnu_jy`, `flam_si`, `flam_si_nm`, `flam_si_um` or `normalized`.
- A spectrum holding the Planck intensity B_λ (1/π of the surface flux, to
  1 % near the peak; SVO's `bbody`) is multiplied by π (`flux_times_pi`).
- BOSZ files hold the Eddington flux H_λ (surface flux / 4π) with no declared
  unit: `--flux-unit flam` gives flux 4π too low.

## Split grids and the all-axes cube

An ‘extra axis’ is a lookup column that distinguishes spectra at one (Teff,
log g, [M/H]) node ([alpha/M] in Kurucz2003all). A grid with extra axes is
split into one folder per combination, a ‘variant’:

```text
stellar_models/Kurucz2003all/
  flux_cube_nd.bin          all-axes cube (alpha as a fourth axis)
  lookup_table.csv          every spectrum, with its alpha
  lookup_table_full.csv     the table before the first split
  variants_index.csv        one row per variant
  Kurucz2003all.h5, *.txt
  Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s/
    flux_cube.bin           3-axis cube: what MESA reads
    lookup_table.csv, *.txt (links)
```

- Each variant folder is a complete grid for MESA and `SED.local`.
- `SED.local` on the top folder reads `flux_cube_nd.bin`, which MESA cannot.
  Extra axes are keywords (`SED.local("Kurucz2003all")(5777, 4.44, 0.0, alpha=0.2)`),
  interpolated cubic Hermite; a text axis is matched exactly; a missing or
  unknown keyword raises ValueError.

### Split grids from earlier versions

- A `flux_cube.bin` at the top of a split grid (SED_Tools 0.6.0 and earlier,
  or builds of 19–24 Nov 2026) is kept, and `SED.local` refuses the top folder
  while it is there. Rename or remove it, then
  `sed-tools rebuild --grids NAME`.
- A `flux_cube_nd.bin` of header version 1 or 2 is read; the next rebuild or
  download rewrites it as version 3.

## Rebuilding

```text
sed-tools rebuild [--grids NAME ...] [--no-h5] [--no-cube] [--flux-unit UNIT] [--base DIR]
```

Builds `lookup_table.csv` (file name and parameters per spectrum),
`<grid>.h5` (HDF5 bundle) and the cubes from a grid folder's `.txt` spectra.
Without `--grids` it asks. `flux_cube.bin` (Teff × log g × [M/H]) is read by
MESA and `SED.local`.

## Combining grids

```text
sed-tools combine [--grids NAME ...] [--output NAME] [--non-interactive] [--base DIR]
```

- Wavelengths: the union. Flux is not scaled; it is resampled by the
  [photometry rule](photometry.md#how-a-band-is-integrated). Negative samples
  and unfilled nodes are 0 in the cubes.
- A grid lacking an axis is used at every value of it. Varying extra axes
  split the result. The output may not be an input.
- `--output NAME`: the new grid (default `combined_models`).
  `--non-interactive` without `--grids` combines every local grid except
  earlier combined ones.

## Densifying a flux cube

```text
sed-tools densify --flux-cube PATH --output PATH [--teff-spacing K] [--ml-model PATH]
```

- Adds Teff planes at multiples of `--teff-spacing` K (default 1000) to the
  3-axis cube `--flux-cube`, writing `--output` with the source's
  `lookup_table.csv`.
- New nodes: a blackbody scaled to the nearest spectrum's bolometric flux.
  `--ml-model`: a trained [generator](ml.md) fills points inside its
  training range.
- Works on cubes larger than memory.
- The all-axes cube cannot be densified, so densify a variant's cube.

## Importing your own spectra

```text
sed-tools import --path DIR [--name NAME] [--move] [--no-h5] [--no-cube] [--dry-run] [--flux-unit UNIT] [--base DIR]
```

Copies (`--move`: moves) the `.txt` spectra at `--path` (a folder or one file)
into the grid `--name` (default: the folder's name) and builds them as a
download does. `--dry-run` reports what parses and
which files declare a flux unit. Each file needs a header:

```text
# teff = 5750.0
# logg = 4.5
# metallicity = 0.0
# wavelength_unit = Angstrom
# flux_unit = erg/cm2/s/A
3000.0  1.234e+06
```

Flux units read (here, in downloads and in rebuilds):

- erg/s/cm² (or /m²) and W/m² (or /cm²) per Å, nm, µm or Hz, and Jy; SI
  prefixes (`mJy`) and leading factors (`1e-17 erg/s/cm2/A`); `/` or powers
  (`erg cm-2 s-1 A-1`). `F_lambda` or `Fnu` alone means erg/s/cm²/Å or /Hz.
- `--flux-unit` applies only to files that state none.
- A stated unit that cannot be converted (per steradian or pixel, counts,
  magnitudes) stops before any file changes, naming the file.

## Coverage

```text
sed-tools coverage [--grids NAME ...] [--no-plot] [--out PNG] [--filters CURVE ...] [--json] [--base DIR]
```

- Prints each axis's range, the numbers of spectra and nodes and the ‘fill
  fraction’ of the full axis product; plots unless `--no-plot`
  (`--out`: the PNG, for one grid).
- `--filters`: exits 1 if the wavelengths do not sample a band.
- `SED.coverage(...)` returns `n_spectra`, `n_distinct_nodes`,
  `fill_fraction` and `axes`.
