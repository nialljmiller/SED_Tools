# Command line

`sed-tools` is installed with the package. `sed-tools --help` lists the
commands and `sed-tools <command> --help` gives the options of each.

```bash
sed-tools --help
sed-tools grids --help
```

## The interactive menu

`sed-tools` with no command opens a menu:

```text
-- Filters ---------------------------------------
  1) Download Filters (NJM / SVO)
  2) Combine filter sets
  3) Filter set information
  4) Build a filter curve from its parts (filter, optics, camera, atmosphere)

-- Spectral grids --------------------------------
  5) Download spectral grids (NJM / SVO / MSG / MAST)
  6) Rebuild (lookup + HDF5 + flux cube)
  7) Combine grids into omni grid

-- ML --------------------------------------------
  8) ML SED Completer (train/extend incomplete SEDs)
  9) ML SED Generator (generate SEDs from parameters)
 10) Grid Densifier (fill coarse Teff gaps)

-- Tools -----------------------------------------
 11) Coverage (parameter-space summary + plot)
 12) Import a local spectral grid
 13) Prepare a spectral grid for MESA
 14) Config (data directory)

--------------------------------------------------
  0/q) Quit
```

Option 3 shows what `sed-tools filters-info` shows, for an instrument picked
from the lists. Option 4 asks the composition questions that follow a
download.

The menu is shown again once a workflow ends or fails, and Ctrl-C during a
workflow returns to it.

## Commands

| Command | What it does | Guide |
|---|---|---|
| `grids` (alias `spectra`) | Download spectral grids, whole or cut by `--teff`, `--logg`, `--meta`, `--wavelength`, and build them | [Spectral grids](grids.md) |
| `rebuild` | Build the lookup table, HDF5 bundle and flux cubes from a grid's spectra | [Spectral grids](grids.md) |
| `combine` | Combine local grids into one | [Spectral grids](grids.md) |
| `densify` | Add Teff planes to a 3-axis flux cube | [Spectral grids](grids.md) |
| `import` | Bring a folder of your own `.txt` spectra into the data directory and build it | [Spectral grids](grids.md) |
| `coverage` | Report a grid's parameter-space coverage, optionally against filter bands | [Spectral grids](grids.md) |
| `filters` | Download a filter set, or browse the pickers; with `--components`, compose | [Filters](filters.md) |
| `filters-info` | Show what a filter set contains, its components, atmosphere sites, licence and bands | [Filters](filters.md) |
| `filters-combine` | Combine filter sets into one MESA instrument folder | [Filters](filters.md) |
| `filters-compose` | Compose an instrument's components and atmosphere into a product | [Filters](filters.md) |
| `filters-detector` | Tag curves' detector type, or correct or convert it in place | [Filters](filters.md) |
| `filters-inventory` | List every SVO, NJM, local and registered instrument | [Filters](filters.md) |
| `filters-build-components` | Build components and atmospheres from their original sources (mirror curation) | [NJM mirror](njm.md) |
| `vega` | Download NJM's Vega spectrum and print the `vega_sed` line | [MESA](mesa.md) |
| `mesa-path` | Print the MESA inlist line(s) for a local grid or filter set | [MESA](mesa.md) |
| `mesa_prepare` | Export one variant of a split grid as a self-contained MESA folder | [MESA](mesa.md) |
| `ml_completer` | Train and use the ML completer (in a terminal) | [Machine learning](ml.md) |
| `ml_generator` | Train and use the ML generator; `--auto` for a hyperparameter search | [Machine learning](ml.md) |
| `photometry` | Synthetic magnitudes for a CSV table of stars, in AB, ST and Vega | [Photometry](photometry.md) |
| `config` | Show or set the data directory | [Install](install.md) |

Two modules also run as commands: `python -m sed_tools.filters.label_check`
([Filters](filters.md)) and `python -m sed_tools.cube.tool --flux-cube PATH`.
The latter evaluates a spectrum from a flux cube, together with its bolometric
magnitude and its magnitudes in the installed filters. It asks for anything
not given and saves a plot to `plots/`.

Commands that ask questions (the pickers, `combine`, `rebuild` without
`--grids`, `mesa_prepare` without options and the flux-unit prompt) ask
only in a terminal. Without one, the options must be given. We note that `grids`
then needs `--grids`, and takes the whole grid unless a cut is given. A
command that still reaches a question without a terminal (in a pipeline, a
cron job or a script) stops at once with exit status 2 and says to give the
answer as an option; it does not wait on stdin.

```bash
sed-tools filters-inventory --facility Generic
sed-tools filters-inventory --offline --json > inventory.json
```

## Common options

| Option | Commands | Meaning |
|---|---|---|
| `--base DIR` | grid and filter commands | Use this folder instead of the data directory's `stellar_models/` or `filters/` |
| `--grids NAME ...` (`--models`) | `grids`, `rebuild`, `combine`, `coverage` | The grids to work on |
| `--flux-unit UNIT` | `grids`, `rebuild`, `import` | Flux unit of spectra whose headers do not declare one: `flam`, `fnu`, `fnu_jy`, `flam_si`, `flam_si_nm`, `flam_si_um`, `normalized` |
| `--no-cube` | `grids`, `rebuild`, `import` | Skip the flux cube |
| `--no-h5` | `rebuild`, `import` | Skip the HDF5 bundle (`grids` keeps a bundle that holds every spectrum and rebuilds any other) |
| `--workers N` | `grids` | Parallel downloads |
| `--components`, `--bands`, `--airmass`, `--pwv`, `--atmosphere-site`, `--detector-type` | `filters`, `filters-compose` | What to compose ([Filters](filters.md)) |
| `--offline` | `filters-info`, `filters-inventory` | Use only local data and the cached catalogue |
| `--json` | `photometry`, `filters`, `filters-compose`, `filters-combine`, `filters-detector`, `filters-info`, `filters-inventory`, `vega`, `mesa-path`, `coverage`, `import`, `config` | Print the result as JSON on stdout, and everything else on stderr |

## Pipelines and JSON

Every command runs without a terminal, and its exit status says how it ended
(below). With `--json`, stdout holds only the result, as one JSON document;
the progress lines go to stderr. NaN and infinite numbers (a band the
spectrum does not reach has an infinite magnitude) are written as `null`, so
any JSON parser reads the output.

```bash
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA Generic/Johnson \
    --system AB Vega > magnitudes.csv
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA --json > magnitudes.json
sed-tools mesa-path ~/.sed_tools/data/filters/GAIA/GAIA --json
sed-tools coverage --grids Kurucz2003all --no-plot --json
```

`sed-tools photometry` reads a CSV with a row per star (`teff`, `logg`,
`metallicity`, a column per extra axis of a split grid, and optionally
`radius` in R☉ and `distance` in pc), and prints the same table with a
magnitude column per band and system, `<band>_<system>`. It is
`sed_tools.photometry_table` ([Photometry](photometry.md)).

## Errors and exit codes

- A usage error prints the command's usage line and a plain message, and exits 2.
- A command that asks a question with no terminal to answer it exits 2, with
  `sed-tools <command>: error: it asked a question with no terminal attached`.
- A failed command prints `sed-tools: error: <message>` on stderr and exits 1.
- The interactive menu exits 1 at quit if any workflow failed.
- Ctrl-C prints `sed-tools: interrupted`.
- Set `SED_TOOLS_DEBUG=1` to see the Python traceback of an error.

```bash
SED_TOOLS_DEBUG=1 sed-tools config
```

## Environment variables

These are read when `sed_tools` is imported. Hence, they must be set before
starting Python or the command.

| Variable | Effect |
|---|---|
| `SED_DATA_DIR` | Use this data directory instead of the configured one |
| `SED_STELLAR_DIR` | Use this folder for spectral grids instead of `<data dir>/stellar_models` (the default of `--base` and of `model_root`) |
| `SED_FILTER_DIR` | Use this folder for filter sets instead of `<data dir>/filters` (the default of `--base` and of `filter_root`) |
| `SED_SVO_FPS_URL` | Use another SVO Filter Profile Service endpoint (`fps.php`) |
| `SED_TOOLS_DEBUG=1` | Show tracebacks |

SVO filter requests give up after a 10 s connect timeout. If the service is
unreachable, either the NJM mirror or the original-source builders can be used
instead, or SED_Tools can be pointed at another endpoint:

```bash
export SED_SVO_FPS_URL=https://svo2.cab.inta-csic.es/theory/fps/fps.php
sed-tools filters-info Generic/Johnson --offline
```
