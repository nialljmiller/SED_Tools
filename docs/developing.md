# Developing

This page is for working on SED_Tools itself.
[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md)
explains how to report a bug and open a pull request, and describes the
package layout (`api/`, `cli/`, `filters/`, `component_sources/`, `grids/`,
`cube/`, `ml/` and the top-level modules).

## Setting up

```bash
git clone https://github.com/nialljmiller/SED_Tools.git
cd SED_Tools
pip install -e ".[full,ml-tune]" "pytest>=9"
```

The tests use pytest's built-in subtests, which need pytest 9 or newer.
`ml-tune` adds optuna; without it two rows skip and 22 lines go unrun.

## Running the tests

From the top of the clone:

```bash
python -m pytest tests/
python -m pytest tests/test_filters.py -q
```

The tests run offline. The files they need are in `tests/fixtures/`, and
`tests/fixtures/builders/README.md` records where each comes from.

Most tests are table-driven. One test function runs many rows, and a new case
is added as a new row in an existing table.

GitHub Actions runs the suite on Python 3.10 to 3.14 for every push to
`main` and every pull request, and fails below 100 % line coverage
([`.github/workflows/tests.yml`](https://github.com/nialljmiller/SED_Tools/blob/main/.github/workflows/tests.yml)).

## Line coverage

Every line of `sed_tools/` is run by the suite. Code that no input can reach
is removed, not exempted. A new line gets a row in an existing table, not a
new test function.

To check this, install coverage.py yourself, since it is not a dependency of
SED_Tools (on Python 3.10, install `coverage[toml]`). Then run, from the top
of the clone:

```bash
pip install coverage
coverage run -m pytest tests/
coverage combine
coverage report -m --skip-covered
```

`[tool.coverage.run]` in `pyproject.toml` sets the package as the source and
follows the subprocesses that some rows start (`sed-tools`, `python -m`).

## Golden tests

`tests/test_golden.py` reruns every case in `tests/golden/cases.py` on fixed
inputs and compares the outputs with `tests/golden/expected/`.
`expected/environment.json` records the platform and the Python, numpy and
scipy versions they were recorded with. On that environment every file must
match byte for byte, so any change that alters a result fails, even in the
last digit.

Everywhere else, including CI on Linux, every file must still match byte for
byte except those in `TOLERANT` in `tests/test_golden.py`. These are the flux
cubes, the interpolated spectra and the band quantities, whose last bits
differ between platforms. Their headers and text must be identical, and their
numbers must agree to within a relative 1e-9 (`RTOL`).

The `public_interface` case records Python's own text (argparse help and
`inspect` signatures), which differs between Python versions. It therefore
runs only on the recorded version, Python 3.14. CI's 3.14 job runs it on every
pull request.

A failure means the code now gives a different answer. Find the cause and
do not edit `expected/`. Re-recording is the maintainer's decision.
[tests/golden/README.md](https://github.com/nialljmiller/SED_Tools/blob/main/tests/golden/README.md)
has the details, including why that tolerance is safe.

## Filter labels

`python -m sed_tools.filters.label_check FILTERS_DIR [--against OLD_DIR]`
checks the label rules that every served filter tree must keep
([Filters](filters.md)). The NJM mirror runs it on every refresh.

## The documentation

The pages are plain Markdown under `docs/`, one page per topic, and link to
each other with relative links. The README uses absolute GitHub URLs instead,
because PyPI shows the README and cannot follow relative links. Every `bash`
and `python` block should run as written, in page order, under a fresh `HOME`.

`docs/source/` holds a Sphinx project with the API reference (autodoc) and the
changelog:

```bash
pip install sphinx
sphinx-build -b html docs/source docs/build/html
```

## Releases

`scripts/bump_version.py major|minor|patch` sets the version in
`pyproject.toml`, `sed_tools/__init__.py` and `CITATION.cff`. It also dates
the changelog's heading and turns the README's version DOI line into a
placeholder until Zenodo archives the release. `scripts/bump_version.py
--check` confirms that the versions agree, and the publish workflow runs it.
