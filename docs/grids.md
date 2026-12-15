# Spectral grids

A stellar spectral grid is a set of model spectra indexed by parameters such
as effective temperature (Teff), surface gravity (log g) and metallicity
([M/H]). This page shows how to download and load a grid, then covers the
tools for grids on disk. SED_Tools uses ‘spectral grid’ in its menus and
commands. ‘Spectral library’ is the broader term that also covers observed
templates, planetary spectra and stellar population spectra. Transmission
models of Earth's atmosphere, used for ground-based filter curves, are a
separate matter (see [Filters](filters.md)).

## Downloading

```bash
sed-tools grids --grids bbody                                       # a whole grid
sed-tools grids --grids Husfeld --workers 8                         # parallel downloads
sed-tools grids --source njm --grids Kurucz2003all --teff 4000 8000 --logg 3 5   # part of a grid
```

Run in a terminal with no options, `sed-tools grids` lets you pick sources and
grids, and for an NJM grid it asks for cuts. Without a
terminal it needs `--grids`, and takes the whole grid unless a cut option
is given.

Each download:

1. Fetches the spectrum files, or only those within `--teff`, `--logg`,
   `--meta` and `--wavelength` when given.
2. Converts every spectrum to wavelength in Å and flux in erg/s/cm²/Å.
3. Writes `lookup_table.csv`, an HDF5 bundle (`<grid>.h5`) and the flux cube
   (see Rebuilding below).
4. Prints the MESA `stellar_atm` line or lines.

Spectra that declare their flux unit are converted from it (the forms a
header may use are listed under
[Importing your own spectra](#importing-your-own-spectra)). For those that do
not, SED_Tools asks in a terminal. Otherwise it stops unless
`--flux-unit` gives the unit (`flam`, `fnu`, `fnu_jy`, `flam_si`,
`flam_si_nm`, `flam_si_um` or `normalized`).

The spectra SED_Tools writes hold the surface flux, which for a blackbody is
πB_λ. The `bbody` grid of the Spanish Virtual Observatory (SVO) holds the
Planck intensity B_λ instead, π times less. The conversion of step 2
multiplies such a spectrum by π. It recognises one by its values near the
peak of the blackbody of its Teff, which are all 1/π of πB_λ(Teff), to 1 %.
It adds a `flux_times_pi` line to the file's header, and one warning gives
the number of spectra changed. This holds for every source, for `rebuild`
and for an import, in any unit and for a spectrum cut in wavelength; `bbody`
is therefore the same numbers from SVO as from NJM. A spectrum with no Teff
or in a relative unit (`normalized`) is left alone, as is every spectrum that
fails the test: a star's spectrum follows no blackbody that closely.

Before 0.5.0, `sed-tools grids` and `--grids` were called `spectra` and
`--models`. The old names still work.

### Partial downloads

The same cuts are available from Python:

```python
from sed_tools.api import SED

SED.fetch("Kurucz2003all", teff_min=4000, teff_max=8000, logg_min=3.0, logg_max=5.0)
SED.fetch("bbody", source="njm", teff_min=3000, teff_max=12000)
```

Only the spectra within the bounds are downloaded. A bound of 0 is applied
like any other, and an axis given only a lower or only an upper bound is open
on the other side. The grid's folder
(`~/.sed_tools/data/stellar_models/<grid>`) then holds those spectra with their
lookup table, HDF5 bundle and flux cubes, so `SED.local` and MESA use that
selection.

Each source cuts differently:

- NJM cuts on the server, so NJM's cube and bundle of the whole grid are not
  downloaded.
- From Multidimensional Spectral Grids (MSG), SED_Tools downloads the grid's
  single HDF5 file whole and extracts the spectra within the bounds.
- SVO lists every spectrum of a grid with its Teff, log g and [M/H]. SED_Tools
  selects from that list and downloads only the spectra within the bounds. An
  axis the list gives no value for is not cut.

A whole grid from NJM comes with NJM's flux cube or, for a grid split into
‘variants’, with each variant's folder and cube. From SVO or MSG the spectra
arrive without a cube, and `SED.fetch` and `sed-tools grids` build the lookup
table, HDF5 bundle and cube(s) from them. So the folder is the same whichever
source supplied it, and a fetch that names no source gives a usable grid when
NJM does not answer.

Repeated fetches:

- A folder that already holds every spectrum within the bounds, with a flux
  cube that holds every spectrum there, is used as it stands. Nothing is
  downloaded or rewritten (from SVO, only the lookup table is written again).
  SED_Tools judges this from the cube and the lookup
  table, not from file times, so a grid copied without its times (`cp -R`,
  `scp`) still counts as complete.
- A later fetch without bounds, or with wider ones, downloads the rest and
  rebuilds the lookup table, bundle and cube from every spectrum in the folder.
- Be careful with separate selections fetched into one folder (e.g.
  Teff ≤ 5800 with log g ≤ 4.2, then Teff ≥ 6200 with log g ≥ 4.3). They leave
  points of the cube's Teff × log g × [M/H] grid without a spectrum. The flux
  at such points is zero and pulls interpolation near them towards zero.

## Local grids

```python
from sed_tools.api import SED

print(SED.query(include_remote=False))          # installed grids and variants
sed = SED.local("bbody")
print(sed.parameter_ranges())
spectrum = sed(teff=5777, logg=0.0, metallicity=0.0)
```

A grid that is not split is loaded by its folder name. A grid without a log g
or [M/H] axis (bbody has neither, and Husfeld has no [M/H]) accepts any value
for the missing axis.

In Python the preferred names are `SpectralGrid`, `SpectralGridInfo`,
`sed.grid`, `sed.available_grids()` and `find_grids`. `Catalog`,
`CatalogInfo` and `sed.cat` remain as aliases. Keyword arguments such as
`catalog` and `model_root` keep their names, as does the `stellar_models/`
folder.

## Sources

| Source | `--source` | What it offers |
|---|---|---|
| [NJM mirror](https://data.nialljmiller.com/sed_tools/) | `njm` | Grids already standardised and built, cut on the server |
| [SVO Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/) | `svo` | Many model grids, cut by the parameters SVO lists for each spectrum |
| [MSG](https://madstar.richtownsend.dev/static.php?ref=msg-grids) | `msg` | Rich Townsend's MSG grids, with one HDF5 file per grid from which the selection is extracted |
| Mikulski Archive for Space Telescopes (MAST), [BOSZ](https://archive.stsci.edu/prepds/bosz/) | `mast` | The BOSZ library, including the BOSZ 2024 fixed-resolution and original-resolution grids |

`--source all` uses every source. Without `--source`, NJM is tried first and
then the others. When NJM does not answer, only the other sources' grids are
offered (see [NJM mirror](njm.md)).

The BOSZ 2024 fixed-resolution products (`BOSZ-2024-r500` to
`BOSZ-2024-r50000`) are resampled spectra. SED_Tools reads their wavelengths
from the official STScI files in the archive's `bosz2024/wavelength_grids/`
folder, and never constructs a wavelength axis from row counts. If those files
cannot be reached, the download fails. `BOSZ-2024-rorig` carries its
wavelength column in each file and does not need them.

BOSZ files hold the Eddington flux H_λ in erg/s/cm²/Å, which is the surface
flux divided by 4π, and declare no flux unit, so a BOSZ grid cleaned with
`--flux-unit flam` keeps the shape of its spectra but its flux is 4π (12.57
times) too low; no accepted unit corrects this, and the multiplication by π
described under [Downloading](#downloading) does not apply to it (a BOSZ
spectrum is no blackbody).

## Split grids and the all-axes cube

Some grids have more parameters than Teff, log g and [M/H]. Kurucz2003all
has two [alpha/M] values, Husfeld has seven helium abundances (`yhe`) and MSG
grids may have [alpha/Fe]. A lookup column is such an ‘extra axis’ when it
distinguishes spectra at one (Teff, log g, [M/H]) node. The columns SED_Tools
writes to describe a file (units, source, the provenance of combined and
ML-extended grids) are never extra axes. A column whose value changes only
from one node to another, never within a node, labels the spectra and does
not split the grid.

SED_Tools splits a grid with extra axes into one folder per combination of
their values, called a ‘variant’:

```text
~/.sed_tools/data/stellar_models/Kurucz2003all/
  flux_cube_nd.bin          the all-axes cube: every variant, alpha as a fourth axis
  lookup_table.csv          every spectrum, with its alpha
  lookup_table_full.csv     the full grid's table as it was before the first split
  variants_index.csv        one row per variant: its values, number of spectra, folder
  Kurucz2003all.h5
  Kurucz2003all_fid*.txt    the spectra
  Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s/
    flux_cube.bin           this variant's 3-axis cube: what MESA reads
    lookup_table.csv
    *.txt                   links to the grid's spectra
  Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s/
    ...
```

The top folder holds no `flux_cube.bin`, unless an earlier version left one
(see below). Each variant folder is a complete grid, which MESA and
`SED.local` read:

```python
from sed_tools.api import SED

sed = SED.local("Husfeld/Husfeld_yhe_0p10")
spectrum = sed(teff=40000, logg=4.0, metallicity=0.0)
```

Loading the top folder loads the all-axes cube, `flux_cube_nd.bin`. It takes
each extra axis by keyword and interpolates it as it does Teff, log g and
[M/H] (cubic Hermite). A text-valued axis is matched exactly, and a missing or
unknown keyword raises ValueError naming the axes. The file stores each node's
spectrum in one piece, so an evaluation reads only the spectra of the nodes
around the point. Even for the largest grids, that is a small part of the file.

```python
from sed_tools.api import SED

spectrum = SED.local("Husfeld")(40000, 4.0, 0.0, yhe=0.3)
spectrum = SED.local("Kurucz2003all")(5777, 4.44, 0.0, alpha=0.2)
```

MESA cannot read `flux_cube_nd.bin`, so give it a variant folder instead
([MESA](mesa.md)).

### Split grids from earlier versions

A grid split or downloaded with SED_Tools 0.6.0 or earlier, or with a build
from 19–24 Nov 2026, can have a `flux_cube.bin` at its top. That file is
either a copy of one variant's cube or the all-axes cube under its old name.
SED_Tools does not move or delete it. While it is there:

- `SED.local` on the top folder refuses the grid, names its variants and says
  to remove or rename the file.
- `sed-tools rebuild` and a new download leave it in place. `SED.fetch`
  finishes the download and then raises the same error.
- MESA reads it if `stellar_atm` names the top folder.

To upgrade such a grid, rename (or remove) the old file, then rebuild:

```bash
mv ~/.sed_tools/data/stellar_models/Husfeld/flux_cube.bin ~/Husfeld_old_top_flux_cube.bin
sed-tools rebuild --grids Husfeld
```

The rebuild writes `flux_cube_nd.bin`. A split grid that has neither file
(i.e. one split before the all-axes cube existed) needs only the rebuild or a
new download.

A `flux_cube_nd.bin` written by an earlier build (header version 1 or 2) is
still read and gives the same values. It stores the spectra one wavelength at
a time, though, so an evaluation reads much of the file, up to 190 GB for the
largest MSG grids. The next `sed-tools rebuild --grids NAME`, download or
`SED.fetch` of the grid rewrites it in the current layout (version 3), with
the same values to the bit. The new file is written in full beside the old one
and then swapped in. This applies to `flux_cube_nd.bin` only. An old top
`flux_cube.bin` stays where it is.

## Rebuilding

`sed-tools rebuild` builds the lookup table, the HDF5 bundle and the flux
cubes from the `.txt` spectra in a grid's folder:

```bash
sed-tools rebuild --grids bbody
sed-tools rebuild --grids Husfeld --no-h5
```

| File | What it is |
|---|---|
| `lookup_table.csv` | one row per spectrum (file name and parameters) |
| `<grid>.h5` | HDF5 bundle with every spectrum (`--no-h5` skips it) |
| `flux_cube.bin` | binary flux cube on the Teff × log g × [M/H] grid, read by MESA, [SED_Model](https://github.com/nialljmiller/SED_Model) and `SED.local`. A split grid has one in each variant folder |
| `flux_cube_nd.bin` | the all-axes cube at the top of a split grid |
| `variants_index.csv` | the variants of a split grid |

`--no-cube` skips the cubes. Without `--grids`, `sed-tools rebuild` lists the
local grids and asks which of them to rebuild (`all`, or numbers and ranges
such as `1,3-6`).

## Combining grids

Typical uses are extending the Teff coverage with a hot and a cool grid and
filling gaps in parameter space with complementary grids.

```bash
sed-tools combine --grids bbody Husfeld --output hot_and_bb
```

```python
from sed_tools.api import SED

combined = SED.combine(["bbody", "Husfeld"], output="hot_and_bb_py")
```

The combined cube's wavelengths are the union of the grids' own, so it keeps
each grid's whole coverage. Each spectrum keeps the flux in its file and is
not scaled to match another grid. Between its samples it follows the rule
photometry uses, with log F linear in λ between positive samples and F
linear next to a zero or negative one (see [Photometry](photometry.md)).
Every `flux_cube.bin` holds 0 where a spectrum's sample is negative and every
other sample at its value in the file (the spectrum files keep their
values), and a node that no spectrum fills stays at zero.

- A grid that lacks an axis the others have (bbody has no log g) is used at
  every value of that axis.
- A combination whose extra axes vary is split into variants, and the command
  names the variant folders to give MESA.
- Combining again into the same output folder replaces the earlier
  combination's spectrum copies and its `variants_index.csv`. The earlier
  variant folders and `flux_cube_nd.bin` stay beside the new grid, which is
  read from the new `variants_index.csv` (or the new `flux_cube.bin`).
- The output may not be one of the grids combined.
- `sed-tools combine` with no options asks which grids to combine. With
  `--non-interactive` and no `--grids`, it combines every local grid except
  earlier combined ones.

## Densifying a flux cube

A cube with coarse Teff steps gives step-like colours in MESA. `sed-tools
densify` adds Teff planes to a 3-axis `flux_cube.bin` and writes a new cube,
with the source's `lookup_table.csv` beside it:

```bash
sed-tools densify \
  --flux-cube ~/.sed_tools/data/stellar_models/Husfeld/Husfeld_yhe_0p10/flux_cube.bin \
  --output ~/.sed_tools/data/stellar_models/Husfeld_yhe_0p10_dense/flux_cube.bin \
  --teff-spacing 2500
```

New Teff nodes are filled with a Planck blackbody, scaled to the bolometric
flux of the nearest real spectrum. Where the nearest Teff has no spectrum at
some log g and [M/H], the new Teff has none there either. With
`--ml-model PATH`, a trained ML generator
([ML](ml.md)) fills the points inside its training range instead. The
generator reaches from 100 to 100,000 Å: where the cube's wavelengths go
beyond that, the added plane holds the blackbody of its Teff, scaled to the
generated spectrum.

The source cube is read through a memory map, and the new one is built one
block of wavelengths at a time, sized to half the available RAM. Cubes larger
than memory therefore work. The all-axes cube cannot be densified, so densify
a variant's cube instead. The menu's Grid Densifier lists every cube it can
densify: each grid's, and for a split grid the cube of each variant folder, as
`<grid>/<variant>`.

## Importing your own spectra

`sed-tools import` copies a folder of `.txt` spectra into the grid folder, or
moves them with `--move`. It then cleans them and builds the lookup table,
HDF5 bundle and flux cube, as a download does. Each file needs a header that
gives its parameters, for example:

```text
# teff = 5750.0
# logg = 4.5
# metallicity = 0.0
# wavelength_unit = Angstrom
# flux_unit = erg/cm2/s/A
3000.0  1.234e+06
3001.0  1.236e+06
...
```

To try it, copy a few spectra from an installed grid:

```bash
mkdir -p ~/my_spectra
cp ~/.sed_tools/data/stellar_models/Husfeld/Husfeld_yhe_0p10/*.txt ~/my_spectra/
sed-tools import --path ~/my_spectra --name MyGrid --dry-run     # report what it can parse
sed-tools import --path ~/my_spectra --name MyGrid --no-h5
```

```python
from sed_tools.api import SED

result = SED.import_grid("~/my_spectra", name="MyGridPy", dry_run=True)
```

`--flux-unit` gives the flux unit of spectra that do not declare one, and
`--dry-run` says whether they do.

A flux unit stated in a header is converted exactly, here and after a
download or a `rebuild`:

- The units read are erg/s/cm² (or erg/s/m²) and W/m² (or W/cm²) per Å, nm,
  µm or Hz, and Jy.
- Each may have an SI prefix (`mJy`, `uJy`, `MJy`, `mW`) or a leading factor
  written in scientific notation or as a power of ten (`1e-17 erg/s/cm2/A`,
  `10^-16 erg/s/cm2/A`).
- A unit may be written with `/` (`erg/s/cm2/A`) or with powers
  (`erg cm-2 s-1 A-1`, `W m-2 um-1`).
- A quantity name alone (`F_lambda`, `Fnu`) means erg/s/cm²/Å or
  erg/s/cm²/Hz.

Every spectrum's header is read. A folder may mix stated units: each spectrum
is converted from the flux unit and the wavelength unit its own header
states, and `--flux-unit` applies only to the spectra that state none.
Nothing depends on a random draw, so a folder gives the same result on every
run, and the error for an undeclared flux unit names the same best guess.

A stated flux unit that cannot be converted stops the cleaning before any
file is changed, and an import before any file is copied or moved, with an
error that names the file and the text, whether `--flux-unit` is given or
not. This holds
for a unit per steradian, per arcsec² or per pixel, for photons, for counts
and magnitudes where the header gives the flux its unit (`flux_unit =
counts/s`, `flux (mag)`), for a factor written after the unit, and for two
different units in one header. Correct the
header, or take the unit out of it and give `--flux-unit`.

## Coverage

```bash
sed-tools coverage --grids Husfeld/Husfeld_yhe_0p10 --no-plot
sed-tools coverage --grids bbody --out bbody_coverage.png
sed-tools coverage --grids Husfeld/Husfeld_yhe_0p10 --no-plot --filters ~/.sed_tools/data/filters/Generic/Johnson/V.dat
```

`coverage` prints:

- Each axis's range and number of values.
- The number of spectra and of distinct nodes.
- The fill fraction of the full product of the axes.

Without `--no-plot`, it also writes a Teff–log g and 3-D scatter plot.
`--filters` checks that the grid's wavelengths sample each band, and exits 1
if one is not sampled. In Python:

```python
from sed_tools.api import SED

report = SED.coverage("bbody", plot=False)
print(report["n_spectra"], report["n_distinct_nodes"], report["fill_fraction"])
```
