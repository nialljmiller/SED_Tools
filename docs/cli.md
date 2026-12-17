# Command line

`sed-tools` is installed with the package. `sed-tools --help` lists the
commands and `sed-tools <command> --help` gives each one's options.

## Commands

| Command | What it does | Reference |
|---|---|---|
| `grids` (alias `spectra`) | Download spectral grids, whole or cut by `--teff`, `--logg`, `--meta` or `--wavelength`, and build them | [Spectral grids](grids.md#downloading) |
| `rebuild` | Build the lookup table, HDF5 bundle and flux cubes from a grid's spectra | [Spectral grids](grids.md#rebuilding) |
| `combine` | Combine local grids into one | [Spectral grids](grids.md#combining-grids) |
| `densify` | Add Teff planes to a 3-axis flux cube | [Spectral grids](grids.md#densifying-a-flux-cube) |
| `import` | Bring a folder of your own `.txt` spectra into the data directory and build it | [Spectral grids](grids.md#importing-your-own-spectra) |
| `coverage` | Report a grid's parameter-space coverage, optionally against filter bands | [Spectral grids](grids.md#coverage) |
| `filters` | Download a filter set or browse the pickers, or compose with `--components` | [Filters](filters.md#downloading) |
| `filters-info` | Show what a filter set contains, its components, atmosphere sites, licence and bands | [Filters](filters.md#describing-a-filter-set) |
| `filters-combine` | Combine filter sets into one MESA instrument folder | [Filters](filters.md#combining-filter-sets) |
| `filters-compose` | Compose an instrument's components and atmosphere into a product | [Filters](filters.md#composing) |
| `filters-detector` | Tag curves' detector type, or correct or convert it in place | [Filters](filters.md#tagging-existing-files) |
| `filters-inventory` | List every Spanish Virtual Observatory (SVO), NJM, local and registered instrument | [Filters](filters.md#describing-a-filter-set) |
| `filters-build-components` | Build components and atmospheres from their original sources (mirror curation) | [NJM mirror](njm.md#building-components-from-the-original-sources) |
| `vega` | Download NJM's Vega spectrum and print the `vega_sed` line | [MESA](mesa.md#the-vega-spectrum) |
| `mesa-path` | Print the MESA inlist line(s) for a local grid, filter set or Vega spectrum | [MESA](mesa.md#mesa-path) |
| `mesa_prepare` | Export one variant of a split grid as a self-contained MESA folder | [MESA](mesa.md#mesa_prepare) |
| `ml_completer` | Train and use the machine-learning (ML) completer (in a terminal) | [Machine learning](ml.md#the-menus) |
| `ml_generator` | Train and use the ML generator, with `--auto` for a hyperparameter search | [Machine learning](ml.md#the-menus) |
| `photometry` | Synthetic magnitudes for a CSV table of stars, in AB, ST and Vega | [Pipelines](pipelines.md#sed-tools-photometry) |
| `config` | Show or set the data directory (`--set PATH`, `--move`, `--json`) | [Install](install.md#the-data-directory) |

Two modules also run as commands:

- `python -m sed_tools.filters.label_check` ([Filters](filters.md#checking-a-filter-tree-label_check));
- `python -m sed_tools.cube.tool --flux-cube PATH` evaluates a spectrum from a
  flux cube, with its bolometric magnitude and its magnitudes in the installed
  filters, asks for anything not given and saves a plot to `plots/`. Its
  distance question takes pc, kpc, Mpc, ly, AU, km, m or cm, and its radius
  question Rsun, Rjup, Rearth, km, m or cm; a number alone is in pc or Rsun,
  and any other unit asks again. It takes a Vega spectrum as `--vega-sed`
  ([Photometry](photometry.md#magnitudes-from-a-spectrum)).

## Options shared by several commands

Each command's options are in the synopsis on its page; these work the same
everywhere.

- `--base DIR`: this folder instead of the data directory's `stellar_models/`
  or `filters/` (every grid and filter command).
- `--json` (`photometry`, `filters`, `filters-compose`, `filters-combine`,
  `filters-detector`, `filters-info`, `filters-inventory`, `vega`,
  `mesa-path`, `coverage`, `import`, `config`): stdout holds only the result,
  as one JSON document, and everything else goes to stderr; NaN and infinite
  numbers (e.g. a band the spectrum does not reach) are written as `null`.
- An option given as 0 or empty takes its default, and one line on stderr
  names each default taken (`using defaults: 20 trials, 100 epochs`).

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

- Entry 3 gives the `filters-info` output for an instrument picked from the
  lists and, for an installed set, asks about its curves' detector type
  ([Filters](filters.md#correcting-or-converting-a-sets-type)). Entry 4 asks
  the composition questions that follow a download.
- The menu comes back when a workflow ends or fails; Ctrl-C in a workflow
  returns to it.
- Choices are numbered from 1 and the number is typed. `0`, `q` or `b` goes
  back from every numbered list to the one before it; at the main menu `0` or
  `q` quits.
- Enter takes the default, which a list marks `[Enter]` and any other
  question shows in brackets. A list that marks no default asks again after
  Enter, and a picker shows its list again.
- A numbered list's prompt says what it takes, always as
  `[1-5, Enter = 1, 0/q/b = back] >`, naming anything else it accepts (a
  grid's name, a path, several numbers `1,3-6`, `all`).
- The pickers (paged lists of names) also take the commands printed under
  them: `/text`, `!text` and `//regex` search, `n`, `p` and `g <page>` turn
  pages and `clear` ends a search. A word typed on its own searches too,
  except those commands and `0`, `q`, `b`, `quit`, `exit` and `back`.
- An answer that is not valid prints one line listing the valid answers, and
  the question is asked again; nothing answered before it is lost.
- The flux cube tool follows the same rules, but `0`, `q` or `b` at one of its
  lists quits it, and its prompts say `0/q/b = quit`.
- When the input ends (Ctrl-D, or a closed stdin) the question is not
  repeated: the workflow stops and the menu quits.

## Questions and terminals

Only these ask questions, and only in a terminal: the pickers, the two ML
menus (`ml_completer`, and `ml_generator` without `--auto`), `combine`,
`rebuild` without `--grids`, `mesa_prepare` without options and the flux-unit
prompt. Without a terminal the options must be given (`grids` needs `--grids`
and takes the whole grid unless a cut is given); a command that still reaches
a question stops at once, says to give the answer as an option and does not
wait on stdin.

## Errors and exit codes

| Exit status | Meaning |
|---|---|
| 0 | Done |
| 1 | The command failed |
| 2 | A usage error, or a question with no terminal to answer it |
| 130 | Interrupted (Ctrl-C) |

- A usage error prints the command's usage line and a plain message.
- A question with no terminal ends with
  `sed-tools <command>: error: it asked a question with no terminal attached`.
  The two ML menus end with `sed-tools ml_completer: error: it asks
  questions that no option answers, and no terminal is attached to answer
  them`, followed by the Python calls and the menu entry to use instead.
- A failed command prints one line, `sed-tools: error: <message>`, on stderr,
  for an error of any kind; none ends in a Python traceback. A missing
  optional package is named with the `pip install` line that provides it.
  `python -m sed_tools.cube.tool` follows the same rule.
- In the interactive menu an error ends only its task; the menu goes on and
  exits 1 at quit if any task failed.
- Ctrl-C prints `sed-tools: interrupted`; in the menu it ends the task and
  returns to the menu.

## Environment variables

The three directories are read when `sed_tools` is imported, so they must be
set before Python or the command starts.

| Variable | Effect |
|---|---|
| `SED_DATA_DIR` | Use this data directory instead of the configured one |
| `SED_STELLAR_DIR` | Use this folder for spectral grids instead of `<data dir>/stellar_models` (the default of `--base` and of `model_root`) |
| `SED_FILTER_DIR` | Use this folder for filter sets instead of `<data dir>/filters` (the default of `--base` and of `filter_root`) |
| `SED_SVO_FPS_URL` | Use another SVO Filter Profile Service endpoint (`fps.php`, e.g. `https://svo2.cab.inta-csic.es/theory/fps/fps.php`) |
| `SED_TOOLS_DEBUG=1` | Print the Python traceback before the error line |
| `SED_VEGA_SPECTRUM`, `SED_FLUX_CUBE`, `SED_FLUX_CUBE_DIR` | Where `python -m sed_tools.cube.tool` looks first for a Vega spectrum and for flux cubes |

SVO filter requests give up after a 10 s connect timeout; NJM, the
original-source builders or another `SED_SVO_FPS_URL` are the alternatives.
