# The NJM mirror

[data.nialljmiller.com/sed_tools](https://data.nialljmiller.com/sed_tools/)
serves prepared data. It is optional and a single server, so avoid large
repeated scripted downloads. It serves:

- spectral grids, built and cut on the server;
- filter sets with their components, atmosphere sites and JSON files;
- a catalogue, `index.json` (every facility, instrument and band);
- `vega/vega_flam.csv` and `sun/sun_flam.csv`.

## Order of sources

- **Filters:** an installed copy, NJM, the team's original files (the
  original-source builders), the Spanish Virtual Observatory (SVO) Filter
  Profile Service. Names are matched without regard to case or punctuation
  (`CTIO/S-PLUS` fetches `CTIO/S_PLUS`).
- **Spectral grids:** NJM, then SVO, Multidimensional Spectral Grids (MSG)
  and the Mikulski Archive for Space Telescopes (MAST).
- **Atmospheres:** installed, NJM, then the team's files or SkyCalc.
- **Components:** installed, NJM, then the instrument's builder.
- Instrument names and descriptions:
  [`sed_tools/instrument_catalogue.json`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/instrument_catalogue.json),
  extended by NJM.

## The catalogue cache

- `~/.sed_tools/data/cache/njm/`. `index.json` is checked daily; the other
  files are revalidated (ETag) when it changes.
- `--offline` and `offline=True` never contact NJM; `refresh=True` always
  does.

## When NJM does not answer

- Connect timeout 5 s; one warning per command; NJM is not asked again in
  that run.
- Filter sets come from SVO or the builders, under NJM's names
  (`GAIA/GAIA`, SVO's `GAIA/GAIA3`). If SVO lacks some bands, the set is
  marked ‘Incomplete’; fetching it again once NJM answers completes it.
- Grids come from the next source; all eight NJM grids are also on SVO.
- Catalogue search, `info.json` and `SED.query(source="njm")` raise
  `CatalogueError` (`RuntimeError` for the query) without NJM or a cache.
- The Vega spectrum comes from the cache or SED_Tools' GitHub repository
  (`tests/golden/inputs/reference/vega_flam.csv` at `v0.6.0`), checked by
  SHA-256.

## Building components from the original sources

```text
sed-tools filters-build-components SOURCE [--instrument NAME] [--sites SITE ...] [--archive DIR] [--raw DIR]
                                          [--airmass X ...] [--pwv MM ...] [--base DIR]
```

- NJM runs `filters-build-components all` (the sources that need no input);
  `--help` lists the sources.
- Components go into the installed instrument folder (fetch it first);
  atmospheres into `atmospheres/<site>/`.
- `--archive DIR` keeps raw downloads with URL, time and SHA-256; `--raw DIR`
  reads saved files. `--sites`, `--airmass` and `--pwv` choose sites and the
  SkyCalc grid; `--instrument`, one instrument of a source.
- `--allow-heavy` (`allow_heavy=True`) permits builders marked as large
  downloads; none is marked.
- Team atmospheres are registered in
  [`component_sources/team_atmospheres.py`](https://github.com/nialljmiller/SED_Tools/blob/main/sed_tools/component_sources/team_atmospheres.py).
