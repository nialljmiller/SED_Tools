# SED_Tools: notes for coding agents

SED_Tools provides stellar spectra, filter curves and synthetic photometry from
one library, with consistent units, detector conventions and provenance. This
file is read by coding agents (Codex, Claude Code, Cursor, Copilot and others)
that work in this repository. It has two parts: using SED_Tools from other code,
and changing SED_Tools itself.

## Using SED_Tools from other code

Where a task needs synthetic photometry, filter curves, stellar spectra (SEDs)
or the files MESA's `colors` module reads, use SED_Tools rather than writing
the integration, unit conversions, zero points or detector weighting again.
These are the places to start:

- [`skills/sed-tools/SKILL.md`](skills/sed-tools/SKILL.md): what to call for
  each task, and the conventions that must not be re-derived;
- [`docs/pipelines.md`](docs/pipelines.md): table photometry, `--json` output
  and exit codes, for scripts and pipelines;
- [`docs/ai-assistants.md`](docs/ai-assistants.md): the MCP server
  (`pip install "sed-tools[mcp]"`), the skill and these files;
- [`docs/llms.txt`](docs/llms.txt): an index of the documentation.

## Changing SED_Tools

### Layout

`sed_tools/` is grouped by the data it handles: `api/` (the Python API),
`cli/` (the `sed-tools` command), `filters/`, `component_sources/` (the
original-source builders), `grids/`, `cube/` (flux cubes and MESA export) and
`ml/`. [CONTRIBUTING.md](CONTRIBUTING.md) describes each. The documentation is
plain Markdown under `docs/`; the changelog is `docs/source/changelog.rst`.

### Setting up and testing

```bash
pip install -e ".[full,mcp]" "pytest>=9" coverage
python -m pytest tests/
coverage run -m pytest tests/ && coverage combine && coverage report -m --skip-covered
```

- The tests run offline, in a scratch `HOME`. Never point them at a real
  `~/.sed_tools`.
- Every line of `sed_tools/` is run by the suite, and this must stay at
  100 %. The suite is a few table-driven test functions. A new check is a new
  row in an existing table, named in its assertion message, not a new test
  function.
- Golden (`tests/test_golden.py`) must pass. On the recorded environment
  every output matches byte for byte. A failure means the code now gives a
  different answer: find the cause, and do not edit `tests/golden/expected/`.
  Re-recording is the maintainer's decision.
- [docs/developing.md](docs/developing.md) gives the details.

### Rules

- **No new required dependencies.** The standard library comes first. A
  third-party package goes in an optional extra (`[full]`, `[extinction]`,
  `[ml-tune]`, `[mcp]`) and is imported where it is used.
- **One generic rule, never a special case.** No code path, exception or
  fetch for one named instrument, grid or source. A bug is fixed at its root
  cause, for the whole class of cases, with a suite row that guards it.
- **Checks are for our own correctness.** Check what SED_Tools writes, builds,
  serves and reads (including external files and network replies). Do not
  add warnings, stops or friendly messages for a user's own choices; let
  Python fail naturally.
- **Smaller and clearer.** One responsibility per module, plain functions, no
  repeated checks across layers, no retries around retries. Never remove
  functionality while simplifying.
- **Units have one authority.** `sed_tools/grids/clean.py` and
  `sed_tools/grids/units.py` convert every spectrum to Å and
  erg/s/cm²/Å. Band integrals have one rule,
  `sed_tools.photometry.band_integral`. Do not add a second.
- **Prose** (documentation, changelog) is British English, plain and precise,
  without a serial comma. Each change gets a line in the changelog's
  unreleased section.
- **Commits and pull requests** carry no AI attribution: no
  `Co-Authored-By` trailer for an assistant and no "Generated with" line.
