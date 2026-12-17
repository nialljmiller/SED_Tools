# SED_Tools documentation

SED_Tools downloads stellar spectral grids and photometric filter curves,
converts them to one set of units and writes the files that MESA's `colors`
module and SED_Model read. These pages are the reference for the command line
(`sed-tools`) and the Python application programming interface (API). The worked examples are the
[notebooks](https://github.com/nialljmiller/SED_Tools/tree/main/jupyter_notebooks).

| Page | Contents |
|---|---|
| [Install](install.md) | Requirements, extras, the data directory |
| [Spectral grids](grids.md) | Sources, downloads and cuts, units, split grids and the all-axes cube, rebuild, combine, densify, import, coverage |
| [Filters](filters.md) | Sources, storage, the header row, detector types, components and atmospheres, combining, `label_check` |
| [Photometry and zero points](photometry.md) | Magnitude systems, filter names, band integration, filter properties, display colours |
| [MESA](mesa.md) | Inlist lines, `mesa-path`, `mesa_prepare`, Vega, split grids |
| [Machine learning](ml.md) | The spectral energy distribution (SED) completer and generator |
| [Command line](cli.md) | Every `sed-tools` command, the menu, options, exit codes, environment variables |
| [Pipelines](pipelines.md) | `photometry_table` and `sed-tools photometry` |
| [Python API](python-api.md) | `SED`, `SpectralGrid`, `Spectrum`, `Filters` and the command-to-API table |
| [NJM mirror](njm.md) | What the mirror serves, the order of sources, the catalogue cache, working without it, the builders |
| [AI assistants](ai-assistants.md) | Files for artificial-intelligence (AI) assistants: the Claude skill, `AGENTS.md`, `CLAUDE.md` and `llms.txt` |
| [Developing](developing.md) | Tests, coverage, golden tests, these pages, releases |
| [Citing](citing.md) | SED_Tools, the data providers, `Filters.cite` |

The [changelog](https://github.com/nialljmiller/SED_Tools/blob/main/docs/source/changelog.rst)
lists each release's changes. Throughout these pages, `~/.sed_tools/data`
stands for the data directory shown by `sed-tools config`.
