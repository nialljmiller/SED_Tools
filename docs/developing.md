# Developing

[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md)
describes how to report a bug and open a pull request, as well as the package
layout (`api/`, `cli/`, `filters/`, `component_sources/`, `grids/`, `cube/`,
`ml/` and the top-level modules).

## Setting up

```bash
git clone https://github.com/nialljmiller/SED_Tools.git
cd SED_Tools
pip install -e ".[full]" "pytest>=9"
```

The tests use pytest's built-in subtests, which require pytest 9 or newer.

## Running the tests

From the top of the clone:

```bash
cd SED_Tools
python -m pytest tests/
python -m pytest tests/test_filters.py -q
```

The tests run offline. The files they need are kept in `tests/fixtures/`, and
`tests/fixtures/builders/README.md` records where each comes from.

Most tests are table-driven: one test function runs many rows, and a new case
is added as a new row in an existing table.

GitHub Actions runs the suite on Python 3.10, 3.12 and 3.14 for every push to
`main` and every pull request
([`.github/workflows/tests.yml`](https://github.com/nialljmiller/SED_Tools/blob/main/.github/workflows/tests.yml)).

## Line coverage

Every line of `sed_tools/` is run by the suite (Nill, 24 Nov 2026). Code that
no input can reach is removed, not exempted. A new line gets a row in an
existing table, not a new test function.

To check this, install coverage.py yourself (it is not a dependency of
SED_Tools; on Python 3.10 install `coverage[toml]`) and run, from the top of
the clone:

```bash
pip install coverage
coverage run -m pytest tests/
coverage combine
coverage report -m --skip-covered
```

`[tool.coverage.run]` in `pyproject.toml` sets the package as the source, and
follows the subprocesses that some rows start (`sed-tools`, `python -m`).

## Golden tests

`tests/test_golden.py` reruns every case in `tests/golden/cases.py` on fixed
inputs and compares the outputs with `tests/golden/expected/`. On the
environment on which the outputs were recorded (`expected/environment.json`:
the platform and the Python, numpy and scipy versions), every file must match
byte for byte. Thus, any change that alters a result, even in the last digit,
fails.

Golden also runs everywhere else, including CI on Linux. There, every file must
still match byte for byte, except the files listed in `TOLERANT` in
`tests/test_golden.py` (the flux cubes, the interpolated spectra and the band
quantities), whose last bits differ between platforms. Their headers and text
must be identical, and their numbers equal to within a relative 1e-9 (`RTOL`).
Linux differs from the recording by at most 1.7e-14, whereas the smallest error
golden must catch (the AB zero point 3631 Jy read as 3630 Jy) moves a
magnitude by 8e-6.

The `public_interface` case records Python's own text (argparse help and
`inspect` signatures), which differs between Python versions. Hence, it runs
only on the recorded Python version, 3.14; CI's 3.14 job runs it on every pull
request.

A failure means that the code now gives a different answer. The cause must be
found, and `expected/` must not be edited. Re-recording is the maintainer's
decision.
[tests/golden/README.md](https://github.com/nialljmiller/SED_Tools/blob/main/tests/golden/README.md)
has the details.

## Filter labels

`python -m sed_tools.filters.label_check FILTERS_DIR [--against OLD_DIR]`
checks the label rules that every served filter tree must keep
([Filters](filters.md)). The NJM mirror runs it on every refresh.

## The documentation

These pages are plain Markdown under `docs/`, one page per topic, linked to
each other by relative links. The README links to them with absolute GitHub
URLs, as PyPI shows the README and cannot follow relative links. Every `bash`
and `python` block is meant to run as written, under a fresh `HOME`, in page
order.

`docs/source/` holds a Sphinx project with the API reference (autodoc) and the
changelog:

```bash
pip install sphinx
sphinx-build -b html docs/source docs/build/html
```

## Releases

`scripts/bump_version.py major|minor|patch` sets the version in
`pyproject.toml`, `sed_tools/__init__.py` and `CITATION.cff`, dates the
changelog's heading and turns the README's version DOI line into a
placeholder until Zenodo archives the release. `scripts/bump_version.py
--check` confirms that the versions agree; the publish workflow runs it.
