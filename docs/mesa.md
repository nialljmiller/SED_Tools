# MESA

MESA's `colors` module reads a spectral grid's flux cube and lookup table, a
filter set and the Vega spectrum from the folders SED_Tools writes, so nothing
needs to be copied. Paste the lines that each download prints into your
`&colors` inlist.

## The inlist lines

Every download, `rebuild`, `combine`, `import`, `filters-compose`,
`filters-combine` and `mesa_prepare` prints the lines for the `&colors`
namelist, for example:

```text
The MESA colors inlist path for this is:
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s'
  (one line per variant: MESA reads one, so use one of these 2; variants_index.csv lists them)
```

For a grid of four or more variants (Husfeld has seven), these commands print
the first two and the last. `sed-tools mesa-path PATH` prints every line, and
`mesa_inlist_lines(PATH)` and `variants_index.csv` give them all too.

Each line can be pasted as it is. Its path is absolute, in single quotes and
without a trailing slash, and an apostrophe in it is doubled, as a Fortran
namelist string requires. The paths are absolute because MESA reads a path
that starts with `./` or `../` relative to the directory it runs in, and any
other path that does not start with `/` relative to `$MESA_DIR`. A complete
`&colors` section looks like this:

```fortran
&colors
    use_colors = .true.

    ! Filter set: the instrument folder, which holds the index file named after it
    instrument = '/home/you/.sed_tools/data/filters/Generic/Johnson'

    ! Spectral grid: a folder with flux_cube.bin and lookup_table.csv;
    ! for a grid split into variants, one variant's folder
    stellar_atm = '/home/you/.sed_tools/data/stellar_models/Kurucz2003all/Kurucz2003all_alpha_0p00_lh_1p25_vtur_2_km_s'

    ! Vega spectrum, for mag_system = 'Vega'
    vega_sed = '/home/you/.sed_tools/data/vega/vega_flam.csv'
/
```

MESA's own defaults are in `$MESA_DIR/colors/defaults/colors.defaults`.
There `distance` is 10 pc, so the magnitudes are absolute, and `mag_system` is
`'Vega'`.

A `stellar_atm` path can be at most 239 characters long. MESA declares
`stellar_atm` with 256 characters, but appends `/lookup_table.csv`
(17 characters) to it in a variable that also holds 256
(`lookup_file`, `colors/public/colors_lib.f90`). A longer path is cut short
and the lookup table is not found. An `instrument` path can be at most 255
characters minus the longest curve file name (249 for 2MASS, whose longest
is `Ks.dat`): MESA joins the path, `/` and the file name in a 256-character
variable (`filter_filepath`, in the same file). The default data directory
gives paths of about 100 characters.

## Printing the lines again

```bash
sed-tools mesa-path ~/.sed_tools/data/stellar_models/Kurucz2003all
sed-tools mesa-path ~/.sed_tools/data/stellar_models/bbody
sed-tools mesa-path ~/.sed_tools/data/filters/GAIA/GAIA
sed-tools mesa-path ~/.sed_tools/data/filters/LSST/LSST/products/filter
```

```python
from pathlib import Path
from sed_tools import mesa_inlist_lines

print(mesa_inlist_lines(Path.home() / ".sed_tools/data/stellar_models/Husfeld"))
```

`mesa-path` works for a grid, a split grid (one line per variant), a variant
folder, a filter set, a composed product and a Vega spectrum (`vega_sed`). It
prints relative and `~` paths as absolute ones. A Vega spectrum is known by
its content, a file whose first line is `WAVELENGTH,FLUX` as in MESA's
`vega_flam.csv`, not by its name. A path that is neither a grid (no
`lookup_table.csv`) nor a filter set (no index file named after it) nor a
Vega spectrum is refused with exit 1.

## The Vega spectrum

```bash
sed-tools vega
```

```python
from sed_tools.api import Filters

print(Filters.fetch_vega())
```

Both download NJM's `vega_flam.csv`, the same file as MESA's own
`data/colors_data/stellar_models/vega_flam.csv`, to `~/.sed_tools/data/vega/`.
When NJM does not answer, the same file comes from SED_Tools' repository on
GitHub.
The command (with `--out DIR` for another folder) prints the `vega_sed` line,
and the Python call returns the file's path. `sed-tools mesa-path` on the file
prints the line again.

## Grids split into variants

MESA reads a cube with three axes (Teff × log g × [M/H]). A grid with more
parameters, such as Kurucz2003all ([alpha/M] 0 and 0.4) or Husfeld (seven
helium abundances), is split into one folder per ‘variant’
([Spectral grids](grids.md) shows the layout). Point `stellar_atm` at one
variant folder, never at the grid's top folder.

The top folder holds `flux_cube_nd.bin`, the all-axes cube that SED_Tools
reads and MESA cannot, and no `flux_cube.bin`. A `flux_cube.bin` found there
was left by an earlier version. It is not the grid's cube, although MESA would
read it. [Split grids from earlier versions](grids.md#split-grids-from-earlier-versions)
in Spectral grids says how to upgrade such a grid.

Pointed at a top folder without a `flux_cube.bin`, MESA prints
`colors: no flux_cube.bin found; using slower per-file SED loading`. It then
loads spectra one by one from the top-level `lookup_table.csv`, which lists
every variant, so the result is not that of any one variant.

## Keeping a copy for MESA

MESA reads the printed paths wherever they are. To keep one variant as a
self-contained folder (e.g. inside MESA's tree or on another machine), export it
with `mesa_prepare`:

```bash
sed-tools mesa_prepare --grid Kurucz2003all \
    --variant Kurucz2003all_alpha_0p40_lh_1p25_vtur_2_km_s \
    --output ~/mesa_grids/Kurucz2003all_alpha04
```

It writes that variant's `flux_cube.bin`, its `lookup_table.csv` and a copy of
each of its spectra (real files, not links), and prints the `stellar_atm` line
for the new folder.

- It stops before writing anything if a spectrum or the cube is missing.
- It writes into an existing output folder without asking. Files of the same
  name are replaced and the folder's other files stay.
- Without options, it asks for the grid, the variant and the output folder.
- It stops, before writing anything, on a variant cube that is shorter than
  its header says (a cube cut short) or is not a 3-axis cube. The error
  names the file. `flux_cube.bin` is written under a temporary name and
  renamed when complete, so the output folder never holds a partial cube.
- A grid that is not split is already MESA-ready. `mesa_prepare` prints that
  it is and exports nothing, then prints the grid's `stellar_atm` line.

Do not copy or link a whole split grid into
`$MESA_DIR/data/colors_data/stellar_models/`. MESA ships its own
`Kurucz2003all` there (alpha 0, the folder its default `stellar_atm` names).
Copying SED_Tools' `Kurucz2003all` over it mixes the two grids' files and
replaces MESA's `lookup_table.csv` with one that lists both variants. A
variant folder copied with `cp -r` holds links to spectra in its parent
folder, which then point nowhere, so `mesa_prepare` writes real files.

## Filter sets

`instrument` names an instrument folder. MESA opens the index file named
after the folder and loads the curves it lists. A composed product
(`products/<recipe>/`) and a combined set (`filters/Combined/<name>/`) are
instrument folders too.

MESA names each history column after the curve's file name without `.dat`
(`G.dat` gives the column `G`), so two curves with the same file name cannot
be used together. `filters-combine` renames such duplicates
([Filters](filters.md)).

Released MESA skips each curve's header row. MESA's photon-counting branch
reads the curve's `DetectorType` from it.

## When MESA cannot find the cube

The folder `stellar_atm` names must hold both files:

```text
<stellar_atm>/
  flux_cube.bin       must exist
  lookup_table.csv    must exist
```

If it has `variants_index.csv`, it is a split grid's top folder. Use one of
its variant folders instead ([Grids split into variants](#grids-split-into-variants) above).
`sed-tools mesa-path <grid folder>` prints the right lines.

## Reading MESA's own data from Python

SED_Tools can also read the data shipped with MESA directly:

```python
import os
from pathlib import Path
from sed_tools.api import SED

colors_data = Path(os.path.expandvars("$MESA_DIR")) / "data/colors_data"
sed = SED.local("Kurucz2003all", model_root=colors_data / "stellar_models",
                filter_root=colors_data / "filters")
mags = sed(teff=6000, logg=2.0, metallicity=-1.0).photometry("GAIA", system="AB")
print(mags["Gbp"].magnitude - mags["Grp"].magnitude)
```
