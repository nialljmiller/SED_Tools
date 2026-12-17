# Developing

Bug reports, pull requests and the package layout:
[CONTRIBUTING.md](https://github.com/nialljmiller/SED_Tools/blob/main/CONTRIBUTING.md).

## Tests

```bash
pip install -e ".[full,ml-tune]" "pytest>=9" coverage    # coverage[toml] on Python 3.10
python -m pytest tests/
coverage run -m pytest tests/ && coverage combine && coverage report -m --skip-covered
```

- pytest 9 or newer (built-in subtests). Without `ml-tune` two rows skip and
  22 lines go unrun.
- Offline; fixtures in `tests/fixtures/`. A new case is a new row in an
  existing table.
- Every line of `sed_tools/` is run; unreachable code is removed, not
  exempted. GitHub Actions (Python 3.10 to 3.14, every push to `main` and
  every pull request) fails below 100 %.

## Golden tests

- `tests/test_golden.py` reruns `tests/golden/cases.py` and compares with
  `tests/golden/expected/`.
- On the recorded environment (`expected/environment.json`) every file
  matches byte for byte; elsewhere too, except `TOLERANT` files, whose numbers
  match to a relative 1e-9 (`RTOL`). `public_interface` runs only on Python
  3.14.
- A failure is a changed answer: find the cause; do not edit `expected/`
  ([tests/golden/README.md](https://github.com/nialljmiller/SED_Tools/blob/main/tests/golden/README.md)).

## Documentation and releases

- `docs/` holds Markdown reference pages with relative links; the README uses
  absolute URLs for PyPI. The notebooks are the walkthroughs.
- `docs/source/`: Sphinx (docstrings and changelog),
  `sphinx-build -b html docs/source docs/build/html`.
- `scripts/bump_version.py major|minor|patch` sets the version in
  `pyproject.toml`, `sed_tools/__init__.py` and `CITATION.cff` and dates the
  changelog; `--check` confirms they agree.
