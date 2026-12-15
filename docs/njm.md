# The NJM mirror

The NJM mirror, [data.nialljmiller.com/sed_tools](https://data.nialljmiller.com/sed_tools/),
serves data that SED_Tools has already prepared. It is optional. This page
lists what it serves and what SED_Tools falls back on without it.

It serves:

- Spectral grids, standardised and built (flux cubes, lookup tables, HDF5
  bundles), with cuts made on the server.
- Filter sets, with their components, atmosphere sites and the files
  `manifest.json`, `properties.json` and `info.json`.
- A catalogue, made of `index.json` (listing every facility, instrument and
  band) and each instrument's `properties.json` and `info.json`.
- The reference spectra its properties use, `vega/vega_flam.csv` (the same
  file as MESA's) and `sun/sun_flam.csv`.

Its website lists the served grids and filter sets, with each instrument's
band properties, references and licence. How to use them is described in
these documentation pages, not on the website. The mirror is a single server,
so please do not script large repeated downloads from it.

## Order of sources

- **Filters:** an installed copy, then NJM, then the instrument team's original
  files (the original-source builders), then the Spanish Virtual Observatory
  (SVO) Filter Profile Service.
  NJM and the builders are asked under their own spelling of a name, matched
  without regard to case or punctuation, so `CTIO/S-PLUS` fetches NJM's
  `CTIO/S_PLUS`.
- **Spectral grids:** NJM, then SVO, Multidimensional Spectral Grids (MSG) and
  the Mikulski Archive for Space Telescopes (MAST).
- **Atmospheres:** installed grids, then NJM, then the team's original files or
  ESO SkyCalc.

Facility and instrument names, their one-line descriptions and which SVO
entries are the same product as an NJM instrument come from a catalogue
shipped with the package
([`sed_tools/instrument_catalogue.json`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/instrument_catalogue.json)).
A reachable NJM adds to it, so the pickers show the same names with or without
NJM.

## The catalogue cache

Catalogue files are cached in `~/.sed_tools/data/cache/njm/`. `index.json` is
checked again daily, and the other files are revalidated (by ETag) only when
it changes. Without the mirror, the cached copies are used.
`filters-info --offline` and `offline=True` in Python never contact it, and
`refresh=True` asks NJM again, however recent the cached copy.

```bash
sed-tools filters-info GAIA/GAIA --offline
```

```python
from sed_tools.api import Filters

print(Filters.properties("GAIA", "GAIA", refresh=True)["bands"]["G"]["WavelengthPivot"])
```

A downloaded instrument keeps its own `properties.json` and `info.json`
beside the curves. These copies are preferred, as they describe exactly those
curves.

## When NJM does not answer

- Its requests give up after a 5 s connect timeout. One warning per command
  names the sources used instead, and NJM is not asked again during that run
  (for up to five minutes). The next command tries again.
- Filter sets come from SVO or the original-source builders. An NJM set that
  SVO holds under other names (NJM's `GAIA/GAIA` is SVO's `GAIA/GAIA3`) is
  installed from SVO under NJM's names.
- If SVO has only some of a set's bands, those are installed and a warning
  names the missing ones. `filters-info` and the picker summary then mark the
  set ‘Incomplete’, and `Filters.available()` gives the installed `bands` and
  all `expected_bands`. Fetching the set again once NJM is back completes it.
- `sed-tools grids` states that NJM's grids are not offered and lists the
  others. `SED.fetch` with no `source` goes on to the next source that lists
  the grid. All eight grids NJM serves are also on SVO, from which the same
  cuts select the same spectra, and the grid's folder is built as NJM's
  download leaves it (lookup table, HDF5 bundle and flux cubes). SVO's
  `bbody` holds the intensity B, where NJM's holds the surface flux πB; a
  fetch from SVO multiplies it by π (see [Spectral grids](grids.md)), so
  `bbody` is the same numbers from both. SVO's files are the originals, and
  NJM's copies are not always the same numbers: a few NJM spectra have
  repaired points (in the Husfeld cut of the notebooks, 10 of 84 spectra,
  where SVO's flux is negative). The 204 Kurucz2003all spectra of that cut
  are the same numbers from both.
- `Filters.properties` gives an installed set's band properties without NJM.
  It reads the `properties.json` beside the curves or, for a set that did not
  come from NJM, computes the same quantities from the curves (its
  `definitions["source"]` then reads
  `computed by SED_Tools from the curves in <folder>`). `Fsun` is left empty,
  since only NJM serves the solar spectrum. A set installed from SVO takes
  the detector type its team states where SED_Tools records one (`2MASS/2MASS` is
  energy-counting from both sources, though SVO's record says
  photon-counting; see [Filters](filters.md)). Elsewhere SVO's label is kept,
  and it is not always NJM's, so the properties can differ.
- The catalogue search, `info.json` (descriptions, licences, citations) and
  `SED.query(source="njm")` exist only on NJM. Without it and without a cached
  copy they raise `CatalogueError` (`RuntimeError` for the query).
- `filters-info` says there is no catalogue description and uses the cached
  catalogue.
- Team atmosphere sites are rebuilt from their original files, and SkyCalc
  sites generate the requested point.
- `sed-tools vega` and `Filters.fetch_vega()` take the Vega spectrum from
  the cache or, failing that, from SED_Tools' repository on GitHub
  (`tests/golden/inputs/reference/vega_flam.csv` at the tag `v0.6.0`), which
  holds the same file byte for byte. Its SHA-256 is checked before it is used.

If downloads from any source fail or time out, see [Install](install.md).

## Building components from the original sources

The NJM mirror runs the original-source builders ahead of time
(`sed-tools filters-build-components all`), but anyone can run them. They
write into the filter root, putting an instrument's components in its
installed folder (fetch the instrument first) and an atmosphere in
`atmospheres/<site>/`:

```bash
sed-tools filters-build-components team_atmospheres --sites apo_sdss --archive ~/evidence
```

- `sed-tools filters-build-components --help` lists the builders, and `all`
  runs those that need no input.
- `--archive DIR` keeps every raw download with its URL, time and SHA-256.
- `--raw DIR` reads saved official files when a source is unavailable.
- For the table-based sets, `--instrument` names the instrument, e.g.
  `sed-tools filters-build-components tabular --instrument PANIC` (or
  `INGRID`, `NSFCam`, `IOO`, `HAWKI`, `NACO`, `SPHERE`, `GSAOI`, `NIFS`).
  Their root curves are measured filters, not the full system throughput.
- Builders marked as large downloads need `--allow-heavy` (`allow_heavy=True`
  in Python). None is marked at present.

Builders register a team atmosphere as a
`component_sources._common.SiteAtmosphere` (written by `write_site`) in
`SimpleSource.site`/`sites`, or in `Instrument.sites` for original-source
recipes.
[`component_sources/team_atmospheres.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/team_atmospheres.py)
holds the registered ones.
[Developing](developing.md) covers the label rules the mirror checks.
