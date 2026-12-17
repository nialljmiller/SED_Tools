# Install

`pip install sed-tools` (Python 3.10 or newer) installs the package and the
`sed-tools` command, with numpy, pandas, tqdm, requests, beautifulsoup4, h5py,
astropy and matplotlib (plus `tomli` on 3.10). From a clone: `pip install .`
or `pip install -e .`. Tests: [Developing](developing.md).

## Optional extras

`pip install "sed-tools[full,ml-tune]"`:

- `full`: scipy, xlrd, scikit-learn, torch, dust_extinction, for the
  machine-learning tools, `AfAv` and the Keck filter workbooks;
- `extinction`: dust_extinction, for `AfAv` only;
- `ml-tune`: optuna, for `sed-tools ml_generator --auto` (with `full`).

## The data directory

```text
~/.sed_tools/data/
  stellar_models/     spectral grids, one folder per grid
  filters/            filter sets, filters/<Facility>/<Instrument>/
  atmospheres/        atmosphere sites
  cache/njm/          the NJM mirror's catalogue
  vega/               vega_flam.csv
```

- `sed-tools config` shows it and the configuration file,
  `~/.sed_tools/config.toml`; `--set DIR` sets it; `--move` moves the data.
- `SED_DATA_DIR` overrides it (`config` shows
  `[environment variable SED_DATA_DIR]`); `SED_STELLAR_DIR` and
  `SED_FILTER_DIR` move only grids or filters
  ([Command line](cli.md#environment-variables)).

## Network access

Installed data need no network. [NJM mirror](njm.md) gives the order of
sources. Failing downloads can be retried with fewer `--workers` or one
`--source`.
