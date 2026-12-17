# The NJM mirror

The NJM mirror, [data.nialljmiller.com/sed_tools](https://data.nialljmiller.com/sed_tools/),
serves data SED_Tools has already prepared. It is optional. It is a single
server, so large repeated scripted downloads should be avoided. It serves:

- spectral grids, standardised and built (flux cubes, lookup tables, HDF5
  bundles), cut on the server;
- filter sets with their components, atmosphere sites and `manifest.json`,
  `properties.json` and `info.json`;
- a catalogue: `index.json` (every facility, instrument and band) and each
  instrument's `properties.json` and `info.json`;
- the reference spectra its properties use, `vega/vega_flam.csv` (the same
  file as MESA's) and `sun/sun_flam.csv`.

Its website lists the grids and filter sets, with each instrument's band
properties, references and licence; these pages document their use.

## Order of sources

- **Filters:** an installed copy, NJM, the instrument team's original files
  (the original-source builders), then the Spanish Virtual Observatory (SVO)
  Filter Profile Service. NJM and the builders are asked under their own
  spelling of a name, matched without regard to case or punctuation
  (`CTIO/S-PLUS` fetches NJM's `CTIO/S_PLUS`).
- **Spectral grids:** NJM, then SVO, Multidimensional Spectral Grids (MSG) and
  the Mikulski Archive for Space Telescopes (MAST).
- **Atmospheres:** installed grids, NJM, then the team's original files or the
  European Southern Observatory's (ESO) SkyCalc.
- Facility and instrument names, their one-line descriptions and which SVO
  entries are the same product as an NJM instrument come from
  [`sed_tools/instrument_catalogue.json`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/instrument_catalogue.json),
  shipped with the package. A reachable NJM adds to it, so the pickers show
  the same names with or without NJM.

## The catalogue cache

- Catalogue files are cached in `~/.sed_tools/data/cache/njm/`. `index.json`
  is checked again daily and the other files are revalidated (by ETag) only
  when it changes. Without the mirror the cached copies are used.
- `filters-info --offline` and `offline=True` never contact NJM;
  `refresh=True` asks again, however recent the cache.
- A downloaded instrument's own `properties.json` and `info.json`, beside its
  curves, are preferred, as they describe exactly those curves.

## When NJM does not answer

- Requests give up after a 5 s connect timeout. One warning per command names
  the sources used instead, and NJM is not asked again during that run (for up
  to five minutes); the next command tries again.
- Filter sets come from SVO or the builders. An NJM set that SVO holds under
  other names (NJM's `GAIA/GAIA` is SVO's `GAIA/GAIA3`) is installed under
  NJM's names.
- If SVO has only some of a set's bands, those are installed and a warning
  names the missing ones; `filters-info` and the picker mark the set
  ‘Incomplete’, and `Filters.available()` gives the installed `bands` and all
  `expected_bands`. Fetching it again once NJM answers completes it.
- `sed-tools grids` states that NJM's grids are not offered and lists the
  others; `SED.fetch` with no `source` goes on to the next source that lists
  the grid. All eight grids NJM serves are also on SVO, the same cuts select
  the same spectra and the folder is built as NJM's download leaves it
  ([flux units](grids.md#flux-units) for `bbody`). SVO's files are the originals and a few NJM spectra have repaired points (in
  the Husfeld cut of the notebooks, 10 of 84, where SVO's flux is negative);
  the 204 Kurucz2003all spectra of that cut are identical.
- `Filters.properties` computes a set's properties from its curves
  ([Photometry](photometry.md#filter-properties-and-zero-points)).
- The catalogue search, `info.json` (descriptions, licences, citations) and
  `SED.query(source="njm")` exist only on NJM: without it and without a cached
  copy they raise `CatalogueError` (`RuntimeError` for the query).
  `filters-info` says there is no catalogue description and uses the cached
  catalogue.
- Team atmosphere sites are rebuilt from their original files, and SkyCalc
  sites generate the requested point.
- `sed-tools vega` and `Filters.fetch_vega()` take the Vega spectrum from the
  cache or else from SED_Tools' repository on GitHub
  (`tests/golden/inputs/reference/vega_flam.csv` at the tag `v0.6.0`, the same
  file byte for byte), checking its SHA-256 before use.

## Building components from the original sources

```text
sed-tools filters-build-components SOURCE [--instrument NAME] [--sites SITE ...] [--archive DIR] [--raw DIR]
                                          [--airmass X ...] [--pwv MM ...] [--base DIR]
```

- NJM runs `filters-build-components all` ahead of time; anyone can run the
  builders. `--help` lists the sources; `all` runs those that need no input.
- They write into the filter root: an instrument's components into its
  installed folder (so the instrument must be fetched first) and an
  atmosphere into `atmospheres/<site>/`.
- `--archive DIR` keeps every raw download with its URL, time and SHA-256;
  `--raw DIR` reads saved official files when a source is unavailable.
  `--sites`, `--airmass` and `--pwv` choose the SkyCalc or team sites and the
  SkyCalc grid.
- `--instrument` names the instrument of a source that holds several, e.g.
  `tabular` (`PANIC`, `INGRID`, `NSFCam`, `IOO`, `HAWKI`, `NACO`, `SPHERE`,
  `GSAOI`, `NIFS`), whose root curves are measured filters, not the full
  system throughput.
- A component request (`filters`, `filters-compose`) runs a builder marked as
  a large download only with `--allow-heavy` (`allow_heavy=True` in Python);
  none is marked at present.
- A team atmosphere is registered as a
  `component_sources._common.SiteAtmosphere` (written by `write_site`) in
  `SimpleSource.site`/`sites`, or in `Instrument.sites` for original-source
  recipes;
  [`component_sources/team_atmospheres.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/team_atmospheres.py)
  holds the registered ones. The label rules NJM checks are under
  [`label_check`](filters.md#checking-a-filter-tree-label_check).
