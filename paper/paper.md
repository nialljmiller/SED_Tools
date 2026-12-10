---
title: 'SED_Tools: A Unified Pipeline for Acquiring, Standardizing, and Interpolating Stellar Spectral Grids'
tags:
  - Python
  - astronomy
  - stellar astrophysics
  - spectral energy distributions
  - stellar atmospheres
  - synthetic photometry
  - MESA
authors:
  - name: Niall J. Miller
    orcid: 0000-0002-3780-0592
    affiliation: 1
affiliations:
  - name: "University of Wyoming, 1000 E University Ave, Laramie, WY, United States"
    index: 1
date: 8 December 2026
bibliography: paper.bib
---

# Summary

Stellar models predict the temperature, surface gravity and composition of a star, whereas telescopes measure its brightness through filters.
Comparing the two requires synthetic photometry: a model spectrum of the star, its spectral energy distribution (SED), is multiplied by the response curve of each filter and integrated to give a magnitude.
The model spectra and the filter curves are published by many archives and instrument teams, each with its own file formats, units and conventions.

`SED_Tools` is a Python package that fetches stellar model spectra and filter curves from these sources, puts them in one set of units and computes synthetic photometry from them.
It builds grids of spectra that are ready for interpolation, and records in every filter file what the curve contains and how its detector counts light.
It also writes these data in the form read by the `colors` module of the stellar-evolution code Modules for Experiments in Stellar Astrophysics (MESA) [@paxton2011; @jermyn2023; @miller2026colors].
Every operation is available from the command line and from Python.

# Statement of need

Stellar-evolution, population-synthesis and SED-fitting codes need grids of model spectra that span effective temperature ($T_\mathrm{eff}$), surface gravity ($\log g$) and metallicity ([M/H]).
These grids are distributed across independent archives (the Spanish Virtual Observatory theory server, the MSG grids of @townsend2023, the BOSZ library at MAST of @meszaros2024bosz...) and include families such as ATLAS9 [@castelli2003].
They differ in format, header keywords, units, sampling and axis order.
Some encode further parameters, such as alpha enhancement or helium fraction, as separate files and not as grid dimensions, so that several spectra collide at one ($T_\mathrm{eff}$, $\log g$, [M/H]) node.

Filter curves carry two further ambiguities.
First, a published curve may describe a bare filter, or may already include the optics, the detector quantum efficiency (QE) and the atmosphere, and combining curves without this knowledge counts a factor twice.
Second, a curve is tabulated for either a photon-counting or an energy-counting detector, and the band integral must be weighted accordingly [@bessell2012].
A curve read in the wrong convention is tilted, by as much as 20 per cent across SDSS ‘g’ (0.04 mag for a 3500 K blackbody).

Each research group writes its own parsers, unit conversions and zero points, and an error in any of them propagates unseen into the photometry.
`SED_Tools` does this work once, with its provenance recorded and its results tested.
It is intended for astronomers who need synthetic magnitudes of model stars, for developers of stellar-evolution and population-synthesis codes and for survey pipelines that turn a table of stars into a table of magnitudes.

# State of the field

The Spanish Virtual Observatory (SVO) Filter Profile Service is the largest public collection of filter curves and states a detector type for each [@rodrigo2012; @rodrigo2020; @rodrigo2024], and `astroquery` gives access to it from Python [@ginsburg2019].
Preparing its curves for a particular code remains a task for the user, and the metadata are held beside the curve and not in the file that a code reads.

Several Python packages compute synthetic photometry from a spectrum that the user supplies: `synphot` and `stsynphot` for arbitrary bandpasses and for the observing modes of the Hubble and James Webb space telescopes [@synphot; @stsynphot].
`pyphot`, `speclite` and `sedpy` each provide a library of filter curves with magnitude calculations, and `pyphot` also distinguishes photon-counting from energy-counting curves [@fouesneau2026; @speclite; @sedpy].
None of them acquires model spectra or builds grids.

MSG interpolates spectra and photometric colours in grids stored in its own HDF5 format, through Fortran, C and Python interfaces [@townsend2023].
`gollum` gives programmatic access to selected high-resolution grids for comparison with observed spectra [@shankar2024], and `species` manages model grids and filters for directly imaged planets and substellar objects [@stolker2020].

The gap is the path from the archives to the files that a stellar-evolution code reads.
The MESA `colors` module reads a binary flux cube, a lookup table and a folder of filter curves with an index file.
No package above writes these, and none combines acquisition across archives, unit standardisation, the handling of colliding spectra and per-curve provenance. These lie outside the scope of a photometry library or of an interpolator tied to one data model.
We therefore built `SED_Tools` as a separate package and not as a contribution to one of them.
It reads the MSG grids and the SVO curves, and its products are plain text and HDF5 files that the packages above can read.

# Software design

**One representation.**
Each spectrum is converted once, on ingestion, to wavelengths in Å and fluxes in erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$, and a single header parser resolves the keyword variants of every archive.
No later stage therefore carries unit logic.

**Grids with more than three parameters.**
MESA reads a cube with three axes.
Hence, a grid with further parameters is split into one folder per combination of their values, each a complete three-axis grid that MESA reads unchanged.
A second cube beside these folders holds every axis, and `SED_Tools` interpolates in all of them.
This all-axes cube stores the spectrum of each node in one piece, so that an evaluation reads only the neighbouring nodes.
On a 2.3 GB test cube the first evaluation takes 0.07 s and reads 21 MiB, against 5.6 s and $\approx 1400$ MiB for a file ordered by wavelength.

**Provenance in the file.**
The first line of every curve file records the detector type and its source, the components that the curve includes and the wavelength unit, so the metadata cannot be separated from the data.
For a throughput $T(\lambda)$, band averages are weighted by $T(\lambda)$ for an energy-counting curve and by $\lambda T(\lambda)$ for a photon-counting curve [@bessell2012], and a single function computes AB, ST and Vega magnitudes.
Where an instrument team publishes the filter, optics, QE and site atmosphere separately, they are kept separate and multiplied only on request.
A composition that would repeat a factor is refused, and the published curves remain the default.

**An optional mirror.**
A data mirror, NJM (<https://data.nialljmiller.com/sed_tools/>), serves products prepared in advance.
On 8 December 2026 these comprised 12,430 current filter curves from 228 facilities, every one with a detector type and its provenance, and eight spectral grids holding 24,625 spectra.
A single server is fast and consistent, at the expense of availability.
The mirror is therefore optional: without it, the package works from the instrument teams' own files, SVO, MSG and MAST.

**Interfaces.**
The Python API and the `sed-tools` command line expose the same operations.
The commands run unattended and can print their result as JSON, one call (`photometry_table`) turns a table of stars into a table of magnitudes, and every download prints the lines to paste into the MESA input file.
Two neural networks, which extend spectra of incomplete wavelength coverage or generate a spectrum from its parameters, are an optional extra.
A skill file and an `llms.txt` index direct AI assistants to the tested functions.

**Verification.**
The test suite is table-driven: nine `pytest` functions run many rows each, and between them run every line of the package.
A further 16 reference cases are compared byte for byte with recorded outputs, or to a relative $10^{-9}$ where the last bits differ between platforms.
We also compare the products with what MESA itself reads.
In checks made during development, the Vega zero points agreed with those from MESA's compiled routines to a median of $2 \times 10^{-5}$ mag over 10,998 curves, and a curve converted between detector conventions matched the native one to $4 \times 10^{-16}$ when loaded with MESA's own filter reader.

# Research impact statement

`SED_Tools` is the data-preparation tool of the MESA `colors` module.
The module first appeared in the release candidate r25.10.1-rc1 [@mesa_release_r25101rc1], and its documentation in the stable releases 25.12.1 and 26.4.1 names `SED_Tools` as the package that prepares its input data [@mesa_colors_readme].
The Kurucz grids distributed for the module were prepared with `SED_Tools`.
MESA is used across stellar astrophysics [@paxton2011; @paxton2013; @paxton2015; @paxton2018; @paxton2019; @jermyn2023], and users of the module's standard data rely on products of this package even when they do not run it themselves.

The paper that introduces the module used `SED_Tools` to prepare the atmosphere grids and filter sets of its six demonstrations [@miller2026colors].

The package is released on PyPI (12 releases before 0.7.0, the first in May 2026) and archived on Zenodo [@sedtools_zenodo].
Its commit history begins in July 2025, and users outside the project have raised issues and suggestions that led to changes.

# AI usage disclosure

Generative AI was used in the software, the documentation and this paper.
The development of the 0.7.0 release was done largely through Anthropic's Claude Code agents, using the models Claude Opus 5.5 and Claude Fable 5.2, working under the author's direction: they wrote code changes, tests, reviews and documentation.
In earlier releases, Claude assisted with parts of the test suite, and OpenAI Codex assisted with parts of this manuscript and of the documentation.
This manuscript was redrafted with Claude Code for the 0.7.0 release.

The author made the design decisions and merged every change.
Each change was checked before merging by the automated test suite, which runs every line of the package, by the byte-for-byte reference outputs and by comparisons with MESA's own readers.
The author has reviewed this manuscript and is responsible for its content.

# Acknowledgements

Computations were performed using the University of Wyoming (UW) Advanced Research Computing Center MedicineBow HPC, a UW managed computational resource available to UW researchers including faculty, staff, students, and collaborators (<https://doi.org/10.15786/M2FY47>).
This research has made use of the SVO Filter Profile Service "Carlos Rodrigo", funded by MCIN/AEI/10.13039/501100011033/ through grant PID2023-146210NB-I00 [@rodrigo2020].
This research has also made use of theoretical stellar spectra provided through the Spanish Virtual Observatory (<https://svo.cab.inta-csic.es>).
This work has made use of data obtained from the Mikulski Archive for Space Telescopes (MAST), operated by the Space Telescope Science Institute (STScI), which is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5-26555.
This work makes use of stellar spectral grids packaged and distributed by the MSG project [@townsend2023], and we thank R. H. D. Townsend for maintaining this resource.
The `SED_Tools` data mirror is currently hosted on computing infrastructure operated by N. J. Miller.

# References
