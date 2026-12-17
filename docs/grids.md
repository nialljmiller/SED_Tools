# Spectral grids

A stellar spectral grid is a set of model spectra indexed by effective
temperature (Teff), surface gravity (log g) and metallicity ([M/H]). Menus and
commands say ‘spectral grid’; ‘spectral library’ is the broader term (observed
templates, planetary and stellar population spectra). Models of Earth's
atmosphere belong to the [filter curves](filters.md#atmospheres).

## Downloading

```text
sed-tools grids [--source {njm,svo,msg,mast,all}] [--grids NAME ...] [--teff LOW HIGH] [--logg LOW HIGH]
                [--meta LOW HIGH] [--wavelength LOW HIGH] [--workers N] [--no-cube] [--flux-unit UNIT] [--base DIR]
```

`SED.fetch` takes the same choices ([Python API](python-api.md#downloading)).
`spectra` is an alias of `grids`, and `--models` of `--grids` on every
command. `--workers N` sets the parallel downloads and `--no-cube` skips the
cubes; a bundle that holds every spectrum is kept and any other rebuilt.

- In a terminal with no options it asks for sources, grids and, for an NJM
  grid, cuts. Without a terminal it needs `--grids` and takes the whole grid
  unless a cut is given.
- A download fetches the spectra (only those within the cuts: Teff in K,
  wavelength in Å), converts them to wavelength in Å and flux in erg/s/cm²/Å,
  writes `lookup_table.csv`, `<grid>.h5` and the flux cube(s)
  ([Rebuilding](#rebuilding)) and prints the MESA `stellar_atm` line(s)
  ([MESA](mesa.md)).

### Flux units

- A declared flux unit is converted
  ([forms read](#importing-your-own-spectra)). For an undeclared one,
  SED_Tools asks in a terminal and otherwise stops unless `--flux-unit` is
  `flam`, `fnu`, `fnu_jy`, `flam_si`, `flam_si_nm`, `flam_si_um` or
  `normalized`.
- Spectra hold the surface flux, πB_λ for a blackbody. A spectrum whose values
  near the peak of its Teff's blackbody are all 1/π of πB_λ(Teff), to 1 %,
  holds the Planck intensity B_λ (as the `bbody` grid of the Spanish Virtual
  Observatory (SVO) does): it is multiplied by π, its header gets a
  `flux_times_pi` line and one warning counts such spectra. This applies to
  every source, `rebuild` and import, in any unit and wavelength cut, so
  `bbody` is the same numbers from SVO as from NJM. Spectra with no Teff, in
  `normalized` units or failing the test are left alone.

### Partial downloads

- Only spectra within the bounds are downloaded. A bound of 0 is a bound like
  any other; an axis with one bound is open on the other side. The grid folder
  (`stellar_models/<grid>`) then holds that selection with its lookup table,
  bundle and cubes, which `SED.local` and MESA use.
- NJM cuts on the server; its whole-grid cube and bundle are not downloaded.
  A whole NJM grid comes with its cube, or each variant's folder and cube.
- Multidimensional Spectral Grids (MSG): the grid's one HDF5 file is
  downloaded whole and the selection extracted.
- SVO lists every spectrum with its Teff, log g and [M/H]; only those within
  the bounds are downloaded. An axis the list gives no value for is not cut.
- SVO and MSG spectra arrive without a cube, which is then built, so the
  folder is the same whatever the source, and a fetch naming no source gives a
  usable grid when NJM does not answer.

### Repeated fetches

- A folder that holds every spectrum within the bounds, and a cube holding
  them all, is used as it is: nothing is downloaded or rewritten (from SVO the
  lookup table is rewritten). This is judged from the cube and lookup table,
  not file times, so copies made with `cp -R` or `scp` count as complete.
- A fetch without bounds or with wider ones downloads the rest and rebuilds
  from every spectrum in the folder.
- Separate selections fetched into one folder (e.g. Teff ≤ 5800 K with
  log g ≤ 4.2, then Teff ≥ 6200 K with log g ≥ 4.3) leave cube nodes without a
  spectrum; their flux is zero and pulls nearby interpolation towards zero.

## Sources

| Source | `--source` | Offers |
|---|---|---|
| [NJM mirror](https://data.nialljmiller.com/sed_tools/) | `njm` | Grids standardised and built, cut on the server |
| [SVO Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/) | `svo` | Many model grids, cut by the parameters SVO lists per spectrum |
| [MSG](https://madstar.richtownsend.dev/static.php?ref=msg-grids) | `msg` | Rich Townsend's MSG grids, one HDF5 file per grid |
| Mikulski Archive for Space Telescopes (MAST), [BOSZ](https://archive.stsci.edu/prepds/bosz/) | `mast` | BOSZ, including the BOSZ 2024 fixed- and original-resolution grids |

- `--source all` uses every source; without `--source`, NJM is tried first
  ([order of sources](njm.md#order-of-sources)).
- `BOSZ-2024-r500` to `BOSZ-2024-r50000` are resampled; their wavelengths come
  from the archive's `bosz2024/wavelength_grids/` files, never from row
  counts, and the download fails without them. `BOSZ-2024-rorig` has a
  wavelength column in each file.
- BOSZ files hold the Eddington flux H_λ (surface flux / 4π) in erg/s/cm²/Å
  and declare no unit: with `--flux-unit flam` the shapes are right but the
  flux is 4π (12.57 times) too low. No accepted unit corrects this, and the
  π rule above does not apply.

## Local grids

- `SED.query(include_remote=False)` lists installed grids and variants;
  `SED.local(name)` loads an unsplit grid by its folder name
  ([Python API](python-api.md#loading-and-interpolating)).
- A grid without a log g or [M/H] axis (bbody has neither, Husfeld no [M/H])
  accepts any value for it.
- Python names: `SpectralGrid`, `SpectralGridInfo`, `sed.grid`,
  `sed.available_grids()`, `find_grids`; `Catalog`, `CatalogInfo` and
  `sed.cat` are aliases. The keywords `catalog` and `model_root` and the
  folder `stellar_models/` keep their names.

## Split grids and the all-axes cube

An ‘extra axis’ is a lookup column that distinguishes spectra at one (Teff,
log g, [M/H]) node: [alpha/M] in Kurucz2003all (0 and 0.4), seven helium
abundances `yhe` in Husfeld, [alpha/Fe] in some MSG grids. Columns SED_Tools
writes to describe a file (units, source, provenance of combined and
machine-learning (ML) extended grids) never are, and a column that changes
only between nodes labels spectra without splitting. A grid with extra axes
is split into one folder per combination of values, a ‘variant’:

```text
stellar_models/Kurucz2003all/
  flux_cube_nd.bin          the all-axes cube: every variant, alpha as a fourth axis
  lookup_table.csv          every spectrum, with its alpha
  lookup_table_full.csv     the full grid's table as it was before the first split
  variants_index.csv        one row per variant: its values, number of spectra, folder
  Kurucz2003all.h5, Kurucz2003all_fid*.txt
  Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s/
    flux_cube.bin           this variant's 3-axis cube: what MESA reads
    lookup_table.csv, *.txt (links to the grid's spectra)
```

- The top folder has no `flux_cube.bin`. Each variant folder is a complete
  grid for MESA and `SED.local` (`SED.local("Husfeld/Husfeld_yhe_0p10")`).
- The top folder loads `flux_cube_nd.bin`, which MESA cannot read. Each extra
  axis is a keyword (`SED.local("Kurucz2003all")(5777, 4.44, 0.0, alpha=0.2)`),
  interpolated like the others (cubic Hermite); a text axis is matched exactly,
  and a missing or unknown keyword raises ValueError naming the axes.
- Each node's spectrum is stored in one piece, so an evaluation reads only the
  nodes around the point.

### Split grids from earlier versions

- Grids split by SED_Tools 0.6.0 or earlier, or by builds of 19–24 Nov 2026,
  can have a `flux_cube.bin` at the top (a copy of one variant's cube, or the
  all-axes cube under its old name). It is never moved or deleted. While it is
  there, `SED.local` on the top folder refuses the grid, naming its variants
  and saying to rename or remove the file;
  `rebuild` and downloads leave it, and `SED.fetch` raises the same error
  after downloading; MESA reads it if `stellar_atm` names the top folder.
  Renaming or removing it and running `sed-tools rebuild --grids NAME` writes
  `flux_cube_nd.bin`; a split grid with neither file needs only the rebuild.
- A `flux_cube_nd.bin` with header version 1 or 2 is read with the same
  values, but stores one wavelength at a time, so an evaluation reads much of
  the file (up to 190 GB for the largest MSG grids). The next rebuild,
  download or `SED.fetch` rewrites it as version 3, identical to the bit,
  written beside the old file and then swapped in.

## Rebuilding

```text
sed-tools rebuild [--grids NAME ...] [--no-h5] [--no-cube] [--flux-unit UNIT] [--base DIR]
```

Builds these files from the `.txt` spectra in a grid folder (`--no-h5` and
`--no-cube` skip the bundle and the cubes). Without `--grids` it lists the
local grids and asks (`all`, or numbers and ranges such as `1,3-6`).

| File | Contents |
|---|---|
| `lookup_table.csv` | one row per spectrum: file name and parameters |
| `<grid>.h5` | HDF5 bundle of every spectrum |
| `flux_cube.bin` | flux cube on Teff × log g × [M/H], read by MESA, [SED_Model](https://github.com/nialljmiller/SED_Model) and `SED.local`; one per variant folder of a split grid |
| `flux_cube_nd.bin` | the all-axes cube at the top of a split grid |
| `variants_index.csv` | the variants of a split grid |

## Combining grids

```text
sed-tools combine [--grids NAME ...] [--output NAME] [--non-interactive] [--base DIR]
```

- The combined wavelengths are the union of the grids', keeping each grid's
  coverage. Spectra keep their own flux (no scaling between grids) and are
  resampled by the [photometry rule](photometry.md#how-a-band-is-integrated).
- Every `flux_cube.bin` holds 0 for a negative sample and every other sample
  as in its file (the files are unchanged); a node no spectrum fills stays 0.
- A grid lacking an axis the others have (bbody: log g) is used at every value
  of it. If extra axes vary, the result is split and the command names the
  variant folders for MESA.
- Combining again into the same output replaces the spectrum copies and
  `variants_index.csv`; earlier variant folders and `flux_cube_nd.bin` stay,
  and the new index (or `flux_cube.bin`) is read.
- The output may not be one of the inputs. With no options, `combine` asks;
  `--non-interactive` without `--grids` combines every local grid except
  earlier combined ones.

## Densifying a flux cube

```text
sed-tools densify --flux-cube PATH --output PATH [--teff-spacing K] [--ml-model PATH]
```

Coarse Teff steps give step-like colours in MESA. `densify` adds Teff planes to
a 3-axis `flux_cube.bin` and writes a new cube with the source's
`lookup_table.csv` beside it.

- New nodes hold a Planck blackbody scaled to the bolometric flux of the
  nearest real spectrum; where that Teff has no spectrum at some log g and
  [M/H], neither does the new one.
- `--ml-model PATH`: a trained [ML generator](ml.md) fills points inside its
  training range. It spans 100–100,000 Å; beyond that the plane holds the
  Teff blackbody scaled to the generated spectrum.
- The source is memory-mapped and the new cube built in wavelength blocks
  sized to half the available RAM, so cubes larger than memory work.
- The all-axes cube cannot be densified, so densify a variant's cube instead.
  The menu's Grid Densifier lists each grid's cube and each variant's as
  `<grid>/<variant>`.

## Importing your own spectra

```text
sed-tools import --path DIR [--name NAME] [--move] [--no-h5] [--no-cube] [--dry-run] [--flux-unit UNIT] [--base DIR]
```

`import` copies (with `--move`, moves) a folder of `.txt` spectra, or one
file, into the grid folder, then cleans and builds them as a download does.
`--dry-run` reports what it can parse and whether each spectrum declares its
flux unit. Each file needs a header:

```text
# teff = 5750.0
# logg = 4.5
# metallicity = 0.0
# wavelength_unit = Angstrom
# flux_unit = erg/cm2/s/A
3000.0  1.234e+06
```

Stated flux units, here and in downloads and rebuilds, are converted exactly:

- erg/s/cm² (or /m²) and W/m² (or /cm²) per Å, nm, µm or Hz, and Jy; with SI
  prefixes (`mJy`, `uJy`, `MJy`, `mW`) and leading factors (`1e-17 erg/s/cm2/A`,
  `10^-16 erg/s/cm2/A`); written with `/` or powers (`erg cm-2 s-1 A-1`,
  `W m-2 um-1`). A quantity name alone (`F_lambda`, `Fnu`) means erg/s/cm²/Å
  or erg/s/cm²/Hz.
- Every header is read, so a folder may mix units; `--flux-unit` applies only
  to spectra that state none. Nothing is random: a folder gives the same result
  each run, and the undeclared-unit error names the same best guess.
- A stated unit that cannot be converted stops cleaning before any file
  changes (an import, before any copy or move), naming the file and the text,
  with or without `--flux-unit`: per steradian, arcsec² or pixel, photons,
  counts or magnitudes (`flux_unit = counts/s`, `flux (mag)`), a factor after
  the unit, two units in one header. Correct the header, or remove the unit
  and give `--flux-unit`.

## Coverage

```text
sed-tools coverage [--grids NAME ...] [--no-plot] [--out PNG] [--filters CURVE ...] [--json] [--base DIR]
```

- Prints each axis's range and number of values, the numbers of spectra and
  distinct nodes, and the ‘fill fraction’ of the full product of the axes, for
  every local grid unless `--grids` names some.
- Writes a Teff–log g and 3-D scatter plot unless `--no-plot` (`--out` names
  it, for one grid).
- `--filters` (curve files or instrument folders) checks that the grid's
  wavelengths sample each band and exits 1 if one is not sampled.
- `SED.coverage(...)` returns `n_spectra`, `n_distinct_nodes`,
  `fill_fraction` and `axes`.
