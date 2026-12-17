# Citing

Work that uses SED_Tools should cite both SED_Tools and the teams whose filter
curves and spectra it used.

## SED_Tools

- The concept digital object identifier (DOI) of the archived software on Zenodo,
  [10.5281/zenodo.18321943](https://doi.org/10.5281/zenodo.18321943), covers
  every version and resolves to the latest release.
- Each release has its own DOI, listed on the Zenodo record under ‘Versions’;
  the current one is in the
  [README](https://github.com/nialljmiller/SED_Tools#citation). It names the
  exact version used.
- [`CITATION.cff`](https://github.com/nialljmiller/SED_Tools/blob/main/CITATION.cff)
  holds the metadata, which GitHub shows as ‘Cite this repository’.
- SED_Tools is the data-preparation pipeline for MESA's `colors` module
  ([colors/README.rst](https://github.com/MESAHub/mesa/blob/main/colors/README.rst)
  in the MESA repository).

## The data

The filter curves and spectral grids belong to the teams that published them,
to be cited with the acknowledgements each asks for. NJM's catalogue holds
each instrument's references, acknowledgement texts and licence:

- `Filters.cite(*targets, format="text")` gives the acknowledgements,
  licences and references as text, `format="bibtex"` as a `.bib` file, and
  `Filters.citations(*targets)` as a dict
  ([Filters](filters.md#search-citation-and-plots));
- `sed-tools filters-info` shows a set's licence and number of references.

The services and grids SED_Tools reads are cited as:

- the [Spanish Virtual Observatory (SVO) Filter Profile Service](https://svo2.cab.inta-csic.es/theory/fps/)
  (Rodrigo et al. 2012, 2020; Rodrigo & Solano 2024), for filters from SVO;
- the [SVO Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/) and
  each grid's own paper, for SVO grids;
- Rich Townsend's [Multidimensional Spectral Grids (MSG)](https://madstar.richtownsend.dev/static.php?ref=msg-grids)
  and the papers of the underlying models;
- the [BOSZ](https://archive.stsci.edu/prepds/bosz/) library of the Mikulski
  Archive for Space Telescopes (MAST), for BOSZ grids;
- [dust_extinction](https://doi.org/10.21105/joss.07023) (Gordon 2024) and
  Fitzpatrick (1999), for `AfAv`.
