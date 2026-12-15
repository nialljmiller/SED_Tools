# Command line

`sed-tools` is installed with the package. This page covers each of its
commands. `sed-tools --help` lists them, and `sed-tools <command> --help` gives
the options of each:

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

Option 3 gives the `sed-tools filters-info` output for an instrument picked
from the lists. For an installed set it then asks about the detector type its
curves are labelled with: keep it (Enter), change the label, or convert the
curve values ([Filters](filters.md)). Option 4 asks the composition questions
that follow a download. The menu comes back when a workflow ends or fails, and
Ctrl-C in a workflow returns to it.

Every question in the menu and its workflows is answered the same way:

- choices are numbered from 1, and the number is typed;
- `0`, `q` or `b` goes back from every numbered list, to the list or menu
  before it. At the main menu, which has nothing before it, `0` or `q` quits;
- Enter takes the default, which a list marks `[Enter]` and any other
  question shows in brackets. A list that marks no default asks again after
  Enter, and a picker shows its list again;
- the prompt of a numbered list says what it takes, always in the same form:
  `[1-5, Enter = 1, 0/q/b = back] >`. A list that also takes something else
  names it there, such as a grid's name, a path or several numbers
  (`1,3-6`, `all`);
- the pickers (the paged lists of names) also take the commands printed
  under them: `/text`, `!text` and `//regex` search, `n`, `p` and `g <page>`
  turn pages, and `clear` ends a search. A word typed on its own searches
  too, except those commands and `0`, `q` and `b` (also `quit`, `exit` and
  `back`);
- an answer that is not valid prints one line listing the valid answers, and
  the same question is asked again. Nothing answered before it is lost.

The flux cube tool (`python -m sed_tools.cube.tool`) follows the same rule. It
has no menu to go back to, so `0`, `q` or `b` at one of its lists quits it,
and its prompts say `0/q/b = quit`.

When the input ends (Ctrl-D, or a closed stdin) the question is not repeated:
the workflow stops and the menu quits.

## Commands

| Command | What it does | Guide |
|---|---|---|
| `grids` (alias `spectra`) | Download spectral grids, whole or cut by `--teff`, `--logg`, `--meta`, `--wavelength`, and build them | [Spectral grids](grids.md) |
| `rebuild` | Build the lookup table, HDF5 bundle and flux cubes from a grid's spectra | [Spectral grids](grids.md) |
| `combine` | Combine local grids into one | [Spectral grids](grids.md) |
| `densify` | Add Teff planes to a 3-axis flux cube | [Spectral grids](grids.md) |
| `import` | Bring a folder of your own `.txt` spectra into the data directory and build it | [Spectral grids](grids.md) |
| `coverage` | Report a grid's parameter-space coverage, optionally against filter bands | [Spectral grids](grids.md) |
| `filters` | Download a filter set or browse the pickers, or compose with `--components` | [Filters](filters.md) |
| `filters-info` | Show what a filter set contains, its components, atmosphere sites, licence and bands | [Filters](filters.md) |
| `filters-combine` | Combine filter sets into one MESA instrument folder | [Filters](filters.md) |
| `filters-compose` | Compose an instrument's components and atmosphere into a product | [Filters](filters.md) |
| `filters-detector` | Tag curves' detector type, or correct or convert it in place | [Filters](filters.md) |
| `filters-inventory` | List every Spanish Virtual Observatory (SVO), NJM, local and registered instrument | [Filters](filters.md) |
| `filters-build-components` | Build components and atmospheres from their original sources (mirror curation) | [NJM mirror](njm.md) |
| `vega` | Download NJM's Vega spectrum and print the `vega_sed` line | [MESA](mesa.md) |
| `mesa-path` | Print the MESA inlist line(s) for a local grid or filter set | [MESA](mesa.md) |
| `mesa_prepare` | Export one variant of a split grid as a self-contained MESA folder | [MESA](mesa.md) |
| `ml_completer` | Train and use the ML completer (in a terminal) | [Machine learning](ml.md) |
| `ml_generator` | Train and use the ML generator, with `--auto` for a hyperparameter search | [Machine learning](ml.md) |
| `photometry` | Synthetic magnitudes for a CSV table of stars, in AB, ST and Vega | [Photometry](photometry.md) |
| `config` | Show or set the data directory | [Install](install.md) |

Two modules also run as commands.

- `python -m sed_tools.filters.label_check` ([Filters](filters.md)).
- `python -m sed_tools.cube.tool --flux-cube PATH` evaluates a spectrum from a
  flux cube, with its bolometric magnitude and its magnitudes in the installed
  filters. It asks for anything not given and saves a plot to `plots/`. Its
  distance question takes pc, kpc, Mpc, ly, AU, km, m or cm, and its radius
  question Rsun, Rjup, Rearth, km, m or cm. A number alone is in pc or Rsun,
  and any other unit asks again.

The following ask questions, but only in a terminal:

- the pickers
- the two ML menus (`ml_completer`, and `ml_generator` without `--auto`),
  which have no options to answer them with, so without a terminal they stop
  with exit status 2 and a message that names the two ways that do their
  tasks: the Python interface (`SED.ml_completer()`, `SED.ml_generator()`;
  [Machine learning](ml.md)) and the interactive menu (`sed-tools` with no
  command)
- `combine`
- `rebuild` without `--grids`
- `mesa_prepare` without options
- the flux-unit prompt

Without a terminal the options must be given, so `grids` needs `--grids` and
takes the whole grid unless a cut is given. A command that still reaches a
question (in a pipeline, a cron job or a script) stops at once, says to give
the answer as an option and does not wait on stdin.

```bash
sed-tools filters-inventory --facility Generic
sed-tools filters-inventory --offline --json > inventory.json
```

## Common options

| Option | Commands | Meaning |
|---|---|---|
| `--base DIR` | grid and filter commands | Use this folder instead of the data directory's `stellar_models/` or `filters/` |
| `--grids NAME ...` (`--models`) | `grids`, `rebuild`, `combine`, `coverage` | The grids to work on |
| `--flux-unit UNIT` | `grids`, `rebuild`, `import` | Flux unit of spectra whose headers do not declare one (`flam`, `fnu`, `fnu_jy`, `flam_si`, `flam_si_nm`, `flam_si_um` or `normalized`) |
| `--models-dir DIR` | `ml_completer`, `ml_generator` | Folder of trained models. Default: `models` in the `--base` folder (`~/.sed_tools/data/stellar_models/models/`), as the Python API. `--models-dir models` uses the `./models` that 0.6.0 and earlier kept ([Machine learning](ml.md)) |
| `--no-cube` | `grids`, `rebuild`, `import` | Skip the flux cube |
| `--no-h5` | `rebuild`, `import` | Skip the HDF5 bundle (`grids` keeps a bundle that holds every spectrum and rebuilds any other) |
| `--workers N` | `grids` | Parallel downloads |
| `--components`, `--bands`, `--airmass`, `--pwv`, `--atmosphere-site`, `--detector-type` | `filters`, `filters-compose` | What to compose ([Filters](filters.md)) |
| `--offline` | `filters-info`, `filters-inventory` | Use only local data and the cached catalogue |
| `--json` | `photometry`, `filters`, `filters-compose`, `filters-combine`, `filters-detector`, `filters-info`, `filters-inventory`, `vega`, `mesa-path`, `coverage`, `import`, `config` | Print the result as JSON on stdout, and everything else on stderr |

## Pipelines and JSON

Every command except the two ML menus runs without a terminal, and its exit
status says how it ended (below). With `--json`, stdout holds only the result
as one JSON document,
and the progress lines go to stderr. NaN and infinite numbers, such as the
magnitude in a band the spectrum does not reach, are written as `null`, so any
JSON parser reads the output.

```bash
cat > stars.csv <<'EOF'
name,teff,logg,metallicity,alpha,radius,distance
Sun,5777,4.44,0.0,0.0,1.0,10.0
EOF
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA Generic/Johnson \
    --system AB Vega > magnitudes.csv
sed-tools photometry stars.csv --grid Kurucz2003all --filters GAIA --json > magnitudes.json
sed-tools mesa-path ~/.sed_tools/data/filters/GAIA/GAIA --json
sed-tools coverage --grids Kurucz2003all --no-plot --json
```

`sed-tools photometry` reads a CSV with a row per star and these columns:

- `teff`, `logg` and `metallicity`
- one per extra axis of a split grid (`alpha` for Kurucz2003all)
- optionally `radius` in R☉ and `distance` in pc

It prints the same table with a magnitude column, `<band>_<system>`, per band
and system. It runs `sed_tools.photometry_table`
([Photometry](photometry.md)).

## Errors and exit codes

- A usage error prints the command's usage line and a plain message, and exits 2.
- A command that asks a question with no terminal to answer it exits 2, with
  `sed-tools <command>: error: it asked a question with no terminal attached`.
  The two ML menus exit 2 with `sed-tools ml_completer: error: it asks
  questions that no option answers, and no terminal is attached to answer
  them`, followed by the Python calls and the menu entry to use instead.
- A failed command prints one line, `sed-tools: error: <message>`, on stderr
  and exits 1. This holds for an error of any kind: none ends in a Python
  traceback. A missing optional package is named with the `pip install` line
  that provides it. `python -m sed_tools.cube.tool` follows the same rule.
- In the interactive menu an error ends only the task that raised it. The menu
  goes on, and exits 1 at quit if any task failed.
- Ctrl-C prints `sed-tools: interrupted` (exit status 130). In the menu it
  ends the task and returns to the menu.
- Set `SED_TOOLS_DEBUG=1` to see the Python traceback before the error line.
- An option given as 0 or empty takes its default, and one line on stderr
  names each default taken: `using defaults: 20 trials, 100 epochs`.

```bash
SED_TOOLS_DEBUG=1 sed-tools config
```

## Environment variables

Set them before starting Python or the command: the three directories are
read when `sed_tools` is imported.

| Variable | Effect |
|---|---|
| `SED_DATA_DIR` | Use this data directory instead of the configured one |
| `SED_STELLAR_DIR` | Use this folder for spectral grids instead of `<data dir>/stellar_models` (the default of `--base` and of `model_root`) |
| `SED_FILTER_DIR` | Use this folder for filter sets instead of `<data dir>/filters` (the default of `--base` and of `filter_root`) |
| `SED_SVO_FPS_URL` | Use another SVO Filter Profile Service endpoint (`fps.php`) |
| `SED_TOOLS_DEBUG=1` | Show tracebacks |
| `SED_VEGA_SPECTRUM`, `SED_FLUX_CUBE`, `SED_FLUX_CUBE_DIR` | Where `python -m sed_tools.cube.tool` looks first for a Vega spectrum and for flux cubes |

SVO filter requests give up after a 10 s connect timeout. If the service is
unreachable, use the NJM mirror or the original-source builders instead, or
point SED_Tools at another endpoint:

```bash
export SED_SVO_FPS_URL=https://svo2.cab.inta-csic.es/theory/fps/fps.php
sed-tools filters-info Generic/Johnson --offline
```
