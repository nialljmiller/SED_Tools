# Install

`pip install sed-tools` installs the package and the `sed-tools` command. It
needs Python 3.10 or newer and installs numpy, pandas, tqdm, requests,
beautifulsoup4, h5py, astropy and matplotlib, plus `tomli` on Python 3.10.
Every dependency is listed in `pyproject.toml`. From a clone of the
repository, `pip install .` (or `pip install -e .`) installs the same;
[Developing](developing.md) covers the tests.

## Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `full` | scipy, xlrd, scikit-learn, torch, dust_extinction | the machine-learning (ML) completer and generator, `AfAv` and the Keck filter workbooks of the original-source builders |
| `extinction` | dust_extinction | only `AfAv`, the extinction ratio in the filter properties |
| `ml-tune` | optuna | `sed-tools ml_generator --auto` (together with `full`) |

Extras are installed as `pip install "sed-tools[full,ml-tune]"`.

## The data directory

Everything SED_Tools downloads or builds goes into one data directory,
`~/.sed_tools/data` by default:

```text
~/.sed_tools/data/
  stellar_models/     spectral grids, one folder per grid
  filters/            filter sets, filters/<Facility>/<Instrument>/
  atmospheres/        atmosphere sites used in composing filter curves
  cache/njm/          the NJM mirror's catalogue, cached
  vega/               vega_flam.csv, from `sed-tools vega`
```

- `sed-tools config` shows the data directory and the configuration file,
  `~/.sed_tools/config.toml`.
- `sed-tools config --set DIR` sets it, and `--move` moves the existing data
  there.
- The environment variable `SED_DATA_DIR` overrides the configured directory;
  `sed-tools config` then shows `[environment variable SED_DATA_DIR]` beside
  it. `SED_STELLAR_DIR` and `SED_FILTER_DIR` move only the grids' or only the
  filters' folder ([Command line](cli.md#environment-variables)).

## Network access

SED_Tools reads from the NJM mirror, the Spanish Virtual Observatory (SVO),
Multidimensional Spectral Grids (MSG), the Mikulski Archive for Space
Telescopes (MAST) and the instrument teams' own sites. None of them is needed
for data that are already installed; [NJM mirror](njm.md) gives the order of
sources and what happens when one does not answer. Downloads that fail or time
out can be retried with fewer parallel workers (`--workers`) or with one named
source (`--source`).
