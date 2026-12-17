# Developing

[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md)
covers bug reports, pull requests and the package layout (`api/`, `cli/`,
`filters/`, `component_sources/`, `grids/`, `cube/`, `ml/` and the top-level
modules).

## Tests

```bash
pip install -e ".[full,ml-tune]" "pytest>=9"
python -m pytest tests/
```

- The tests use pytest's built-in subtests (pytest 9 or newer). Without
  `ml-tune` (optuna) two rows skip and 22 lines go unrun.
- They run offline. Their files are in `tests/fixtures/`, and
  `tests/fixtures/builders/README.md` records where each comes from.
- Most tests are table-driven: one test function runs many rows, and a new
  case is a new row in an existing table.
- GitHub Actions runs the suite on Python 3.10 to 3.14 for every push to
  `main` and every pull request, and fails below 100 % line coverage
  ([`.github/workflows/tests.yml`](https://github.com/nialljmiller/SED_Tools/blob/main/.github/workflows/tests.yml)).

## Line coverage

```bash
pip install coverage            # coverage[toml] on Python 3.10; not a dependency of SED_Tools
coverage run -m pytest tests/
coverage combine
coverage report -m --skip-covered
```

Every line of `sed_tools/` is run by the suite. Code that no input can reach
is removed, not exempted, and a new line gets a row in an existing table.
`[tool.coverage.run]` in `pyproject.toml` sets the package as the source and
follows the subprocesses some rows start (`sed-tools`, `python -m`).

## Golden tests

- `tests/test_golden.py` reruns every case in `tests/golden/cases.py` on fixed
  inputs and compares the outputs with `tests/golden/expected/`.
- `expected/environment.json` records the platform and the Python, numpy and
  scipy versions of the recording. There every file must match byte for byte.
- Elsewhere, including CI on Linux, every file must still match byte for byte
  except those in `TOLERANT` in `tests/test_golden.py` (the flux cubes, the
  interpolated spectra and the band quantities, whose last bits differ between
  platforms): their headers and text must be identical and their numbers agree
  to a relative 1e-9 (`RTOL`).
- The `public_interface` case records Python's own text (argparse help,
  `inspect` signatures), so it runs only on the recorded version, Python 3.14;
  CI's 3.14 job runs it on every pull request.
- A failure means the code now gives a different answer: the cause is to be
  found, and `expected/` is not edited. Re-recording is the maintainer's
  decision.
  [tests/golden/README.md](https://github.com/nialljmiller/SED_Tools/blob/main/tests/golden/README.md)
  has the details, including why the tolerance is safe.

## The documentation

- The pages are plain Markdown under `docs/`, one page per topic, linked with
  relative links. They are reference pages; the notebooks in
  `jupyter_notebooks/` are the walkthroughs. The README uses absolute GitHub
  URLs, because PyPI shows the README and cannot follow relative links.
- `docs/source/` holds a Sphinx project with the API reference (autodoc) and
  the changelog: `pip install sphinx`, then
  `sphinx-build -b html docs/source docs/build/html`.

## Releases

`scripts/bump_version.py major|minor|patch` sets the version in
`pyproject.toml`, `sed_tools/__init__.py` and `CITATION.cff`, dates the
changelog's unreleased heading and turns the README's version DOI line into a
placeholder until Zenodo archives the release. `scripts/bump_version.py
--check` confirms that the versions agree; the publish workflow runs it.
