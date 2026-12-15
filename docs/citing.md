# Citing

If you use SED_Tools in your work, please cite both SED_Tools and the teams
whose filter curves and spectra you used.

## SED_Tools

Cite the archived software on Zenodo. The concept DOI,
[10.5281/zenodo.18321943](https://doi.org/10.5281/zenodo.18321943), covers
every version and always resolves to the latest release.

Each release also has its own DOI, listed on the Zenodo record under
‘Versions’ and, for the current version, in the
[README](https://github.com/nialljmiller/SED_Tools#citation). Cite that one
to name the exact version you used.
Machine-readable metadata are in
[`CITATION.cff`](https://github.com/nialljmiller/SED_Tools/blob/main/CITATION.cff),
which GitHub turns into a ‘Cite this repository’ entry.

SED_Tools is the data-preparation pipeline for MESA's `colors` module (see
[colors/README.rst](https://github.com/MESAHub/mesa/blob/main/colors/README.rst)
in the MESA repository).

## The data

The filter curves and spectral grids belong to the teams that published them.
Cite them with the acknowledgements each team asks for. For filters, NJM's
catalogue holds each instrument's references, acknowledgement texts and
licence:

```python
from sed_tools.api import Filters

print(Filters.cite("GAIA/GAIA", "2MASS/2MASS"))                 # text: acknowledgements, licences, references
print(Filters.cite("GAIA/GAIA", format="bibtex"))              # a .bib file
refs = Filters.citations("Generic/Johnson")                     # the same as a dict
```

```bash
sed-tools filters-info GAIA/GAIA        # licence and the number of references
```

For the services and grids that SED_Tools reads, please cite

- the [Spanish Virtual Observatory (SVO) Filter Profile Service](https://svo2.cab.inta-csic.es/theory/fps/)
  (Rodrigo et al. 2012, 2020; Rodrigo & Solano 2024) for filters from SVO
- the [SVO Theory Server](https://svo2.cab.inta-csic.es/theory/newov2/) and
  each grid's own paper for SVO grids
- Rich Townsend's [Multidimensional Spectral Grids (MSG)](https://madstar.richtownsend.dev/static.php?ref=msg-grids)
  and the papers of the underlying models
- the [BOSZ](https://archive.stsci.edu/prepds/bosz/) library of the Mikulski
  Archive for Space Telescopes (MAST) for BOSZ grids
- [dust_extinction](https://doi.org/10.21105/joss.07023) (Gordon 2024) and
  Fitzpatrick (1999) when you use `AfAv`
