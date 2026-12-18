# Command line

`sed-tools --help` lists the commands and `sed-tools <command> --help` the
options; with no command, `sed-tools` opens a menu.

## Commands

- [Spectral grids](grids.md): `grids` (alias `spectra`), `rebuild`,
  `combine`, `densify`, `import`, `coverage`;
- [Filters](filters.md): `filters`, `filters-info`, `filters-inventory`,
  `filters-combine`, `filters-compose`, `filters-detector`;
- [NJM mirror](njm.md#building-components-from-the-original-sources):
  `filters-build-components`;
- [MESA](mesa.md): `vega`, `mesa-path`, `mesa_prepare`;
- [Machine learning](ml.md#the-menus): `ml_completer`, `ml_generator`;
- [Pipelines](pipelines.md#sed-tools-photometry): `photometry`;
- [Install](install.md#the-data-directory): `config [--set PATH] [--move] [--json]`;
- [Filters](filters.md#checking-a-filter-tree-label_check):
  `python -m sed_tools.filters.label_check`;
- [The flux-cube tool](#the-flux-cube-tool):
  `python -m sed_tools.cube.tool`.

## The flux-cube tool

```text
python -m sed_tools.cube.tool [--flux-cube PATH] [--model-dir DIR] [--teff K] [--logg DEX] [--metallicity DEX]
                              [--bolometric-reference-flux F] [--bolometric-reference-mag M] [--filters PATH ...]
                              [--filter-system NAME] [--photometric-system {AB,Vega}] [--vega-sed PATH]
                              [--plot PNG] [--save-sed PATH]
```

A spectrum from a 3-axis flux cube, its bolometric magnitude and its
magnitude in each filter, plotted. It asks for what is not given, and whether
to scale to a distance and radius: distances in pc (default), kpc, Mpc, ly,
AU, km, m or cm; radii in Rsun (default), Rjup, Rearth, km, m or cm. It exits
1 if a filter fails.

- `--flux-cube PATH`, `--model-dir DIR`: the cube, or a folder holding
  exactly one.
- `--teff`, `--logg`, `--metallicity`: K, dex, dex.
- `--bolometric-reference-flux F`, `--bolometric-reference-mag M` (defaults
  1 and 0): m_bol = M − 2.5 log₁₀(F_bol/F).
- `--filters PATH ...`: curve files or folders; default: each `filters/`
  folder beside the cube or above it.
- `--filter-system NAME`: only the filters in the folder NAME directly
  below a searched folder (`all` or `*`: every one).
- `--photometric-system`: `AB` or `Vega` (also `ab`, `vega`).
- `--vega-sed PATH`: the Vega spectrum; it wins over a curve's zero point.
  Without either, a `*vega*` file near the cube is used.
- `--plot PNG`: default `plots/sed_T<Teff>_g<log g>_M<[M/H]>.png`.
- `--save-sed PATH`: also writes wavelength and flux as text.

## Shared options

- `--base DIR`: this folder instead of the data directory's `stellar_models/`
  or `filters/`.
- `--grids NAME ...` (also `--models`): grids by folder name. `--no-cube`,
  `--no-h5`: no flux cubes, no HDF5 bundle.
- `--json`: stdout holds only the result, one JSON document; everything else
  goes to stderr. NaN and infinities are `null`.
- An option given as 0 or empty takes its default; stderr names it
  (`using defaults: 20 trials, 100 epochs`).

## The menu and questions

- Choices are numbered; Enter takes the default; `0`, `q` or `b` goes back
  (quits at the main menu). An invalid answer lists the valid ones and asks
  again. End of input (Ctrl-D) quits.
- Pickers also take `/text`, `!text` and `//regex` (search), `n`, `p`,
  `g <page>` and `clear`.
- Only the pickers, the two machine-learning menus, `combine`, `rebuild`
  without `--grids`, `mesa_prepare` without options and the flux-unit prompt
  ask questions, and only in a terminal. Without one, a command reaching a
  question stops at once.

## Errors and exit codes

| Exit status | Meaning |
|---|---|
| 0 | Done |
| 1 | The command failed |
| 2 | A usage error, or a question with no terminal to answer it |
| 130 | Interrupted (Ctrl-C) |

- A failure prints one line on stderr, `sed-tools: error: <message>`, never
  a traceback. A missing optional package is named with its `pip install`
  line.
- In the menu an error ends only its task; the menu exits 1 at quit if any
  task failed.

## Environment variables

Set before Python or the command starts.

- `SED_DATA_DIR`: the data directory instead of the configured one.
- `SED_STELLAR_DIR`, `SED_FILTER_DIR`: the grid or filter folder instead of
  `<data dir>/stellar_models` or `<data dir>/filters`.
- `SED_SVO_FPS_URL`: another Filter Profile Service endpoint (`fps.php`) of
  the Spanish Virtual Observatory (SVO); its requests time out after 10 s.
- `SED_TOOLS_DEBUG=1`: print the traceback before the error line.
- `SED_VEGA_SPECTRUM`, `SED_FLUX_CUBE`, `SED_FLUX_CUBE_DIR`: where the flux
  cube tool looks first.
