=========
Changelog
=========

Version 0.7.1 (December 2026)
-----------------------------

- The pages in ``docs/`` are reference pages; the walkthroughs are the
  notebooks in ``jupyter_notebooks/``.
- Argus/DR280's default filter curves (variant ``production``) are now the
  mean of the measured Chroma production-lot curves (order SO448371; 8 beta
  and 14 rho lots, each averaged over the DR280 beam), as NJM serves them.
  The vendor design curves, the old default, are the variant ``design``. The
  lot curves are not public and are read from ``raw``.
- Changed behaviour: Argus/DR280 curves built by SED_Tools change, so
  magnitudes change by up to 0.031 mag in beta and 0.009 mag in rho
  (3000 K blackbody; less for hotter stars).
- While NJM is down and a set's original source fails too, SED_Tools now
  finds SVO's copy of 8 more of the 53 sets a builder can make: those whose
  bands SVO holds in a larger instrument or under another name
  (Generic/MKO, Magellan/MegaCam, LasCumbres/Sinistro and Spectral,
  Subaru/SuprimeCam) and, with a warning that the curves differ, those for
  which SVO has its own record of the same bands (ATLAS/ATLAS,
  Hipparcos/Tycho, OGLE/OGLE-IV). The bundled catalogue gives these SVO
  names (``svo_bands``, new ``svo_differs``) for any SVO instrument, not
  only the ones that are the whole product. For the 4 sets of which SVO has
  no copy (Argus/DR280, Generic/USNO, Keck/DEIMOS, Keck/MOSFIRE) the error
  says so.

Version 0.7.0 (December 2026)
-----------------------------

For MESA users, 0.7.0:

- prints the exact ``&colors`` inlist lines after every download and with
  ``sed-tools mesa-path`` (PR #71);
- keeps a split grid's all-axes cube at its top as ``flux_cube_nd.bin``,
  which SED_Tools reads and MESA does not, and leaves each variant folder's
  ``flux_cube.bin`` unchanged (PR #72 and the review; a rebuild writes 0
  where it wrote 1e-300 for a zero or negative sample, Changed behaviour);
- computes every band quantity by one integration rule (PR #73).

A ``flux_cube.bin`` an earlier version left at a split grid's top is not
moved. Rename it and rebuild (Upgrading from 0.6.0).

0.7.0 also:

- removes what nothing needs any more (parameters and functions that did
  nothing or that only the tests used, the 36 old import paths, the modules'
  own command lines and the 0.4.1 aliases listed below). ``sed-tools
  spectra``, ``--models``, ``Catalog``, ``CatalogInfo``, ``sed.cat`` and
  ``find_atm`` stay;
- adds checks that a served filter tree and a grid are consistent with what
  MESA reads (PR #66);
- drops checks that only reworded a user's mistake (PR #67);
- reads MSG grids as MSG defines them;
- stops combine from scaling one grid's spectra to another's and from placing
  or overwriting spectra wrongly;
- fixes four other defects and those a review of the release found
  (combine's wavelength axis and empty nodes, band averages on coarsely
  sampled curves, split grids from NJM and others below).

Valid use of the current API and the files MESA reads are unchanged, except
where stated below.

Upgrading from 0.6.0
~~~~~~~~~~~~~~~~~~~~

0.7.0 reads what earlier versions wrote. Four kinds of earlier data stay
wrong or unusable until you act:

- **A split grid with a** ``flux_cube.bin`` **at its top** (Kurucz2003all or
  Husfeld downloaded with 0.6.0 or earlier while NJM served that file, or a
  grid split 19–24 Nov 2026). ``SED.local``, ``SED().model`` and
  ``SED.fetch`` raise on it, and MESA pointed at the top folder still reads
  it. Rename the file, then run ``sed-tools rebuild --grids NAME``.
- **An MSG grid extracted earlier.** Its spectra are kept as they are (24 of
  the 25 grids extracted nothing, and SPHINX's fluxes are π too low). Delete
  the grid's folder and run ``sed-tools grids --source msg --grids NAME``
  again.
- **A grid combined earlier.** Its spectra are scaled to another grid's, its
  cube covers 3000–25000 Å only and its empty nodes hold a neighbour's
  spectrum. Combine again, into a new folder.
- **A cube densified earlier.** It has no ``lookup_table.csv`` beside it,
  which MESA needs, and holds an unscaled blackbody beside each empty node.
  Densify again.

Three results change without any action, as described under Changed
behaviour: a filter curve that states no detector type (in a file or in a
Python call) is photon-counting, where it was energy-counting (write
``DetectorType=energy`` in its first line, or pass
``detector_type="energy"``, to keep the old result); a star whose
interpolation touches an empty grid point gets a value from the real models
around it, or an empty magnitude; and a negative flux sample is written to a
cube as 0.

Removed: the old import paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Since 0.5.0, the modules below have only forwarded to their new home. They
and ``sed_tools._old_path`` are gone. Import from the current path:

=========================================  ============================================================
Old path                                   Current path
=========================================  ============================================================
``sed_tools._flux``                        ``sed_tools.photometry`` (``FluxCube``: ``sed_tools.cube.fluxcube``)
``sed_tools._lookup_io``                   ``sed_tools.grids.lookup``
``sed_tools._resample``                    ``sed_tools.cube.build``
``sed_tools.collision_config``             ``sed_tools.cube.collision``
``sed_tools.combine_filters``              ``sed_tools.filters.combine``
``sed_tools.combine_stellar_atm``          ``sed_tools.cube.combine``
``sed_tools.component_sources._attach``    ``sed_tools.component_sources._common``
``sed_tools.facility_sites``               ``sed_tools.filters.sites``
``sed_tools.filter_catalogue``             ``sed_tools.filters.njm_catalogue``
``sed_tools.filter_colors``                ``sed_tools.filters.display``
``sed_tools.filter_components``            ``sed_tools.filters.compose`` (the folder model: ``sed_tools.filters.manifest``)
``sed_tools.filter_library``               ``sed_tools.filters.library`` (the catalogue: ``sed_tools.filters.names``)
``sed_tools.filter_metadata``              ``sed_tools.filters.curve_metadata``
``sed_tools.filter_plot``                  ``sed_tools.filters.display``
``sed_tools.filter_properties``            ``sed_tools.filters.properties``
``sed_tools.flux_cube_tool``               ``sed_tools.cube.tool`` (photometry: ``sed_tools.photometry``)
``sed_tools.grid_coverage``                ``sed_tools.grids.coverage``
``sed_tools.grid_densifier``               ``sed_tools.cube.densify``
``sed_tools.header_parser``                ``sed_tools.grids.header_parser``
``sed_tools.mast_spectra_grabber``         ``sed_tools.grids.mast``
``sed_tools.mesa_prepare``                 ``sed_tools.cube.mesa_export``
``sed_tools.ml_optimized``                 ``sed_tools.ml.tuning``
``sed_tools.ml_sed_completer``             ``sed_tools.ml.completer``
``sed_tools.ml_sed_generator``             ``sed_tools.ml.generator``
``sed_tools.ml_utils``                     ``sed_tools.ml.common``
``sed_tools.models``                       ``sed_tools.cube.model``
``sed_tools.msg_spectra_grabber``          ``sed_tools.grids.msg``
``sed_tools.njm_filter_grabber``           ``sed_tools.filters.njm``
``sed_tools.njm_spectra_grabber``          ``sed_tools.grids.njm``
``sed_tools.parsing``                      ``sed_tools.ui_utils``
``sed_tools.precompute_flux_cube``         ``sed_tools.cube.build`` (``sed_tools.precompute_flux_cube`` is still the function)
``sed_tools.spectra_cleaner``              ``sed_tools.grids.clean`` (units: ``sed_tools.grids.units``)
``sed_tools.spectrum_io``                  ``sed_tools.grids.spectrum_io``
``sed_tools.svo_filter_grabber``           ``sed_tools.filters.svo``
``sed_tools.svo_regen_spectra_lookup``     ``sed_tools.grids.lookup``
``sed_tools.svo_spectra_grabber``          ``sed_tools.grids.svo``
=========================================  ============================================================

- ``python -m sed_tools.flux_cube_tool`` (and running ``sed_tools/flux_cube_tool.py``
  as a script) is now ``python -m sed_tools.cube.tool``.
- A name is importable only from the module that defines it or uses it. The
  imports that modules kept only so that old code could reach a name through
  them are gone, with the 0.4.1 and 0.5.0 ``from <module> import *`` extras
  (``csv`` and ``math`` from ``sed_tools.api``, ``glob``, ``re`` and ``numpy``
  from ``sed_tools.cli``, and the like). For example: the cli flows' helpers
  are in ``sed_tools.cli.filters`` and ``sed_tools.cli.grids``, not
  ``sed_tools.cli``; the photometry functions are in ``sed_tools.photometry``,
  not ``sed_tools.cube.tool``; the folder model's names (``TEAM``,
  ``archived_bands``, ...) are in ``sed_tools.filters.manifest``, not
  ``sed_tools.filters.compose``; the unit tables and detectors are in
  ``sed_tools.grids.units``, not ``sed_tools.grids.clean``; ``CONNECT_TIMEOUT``
  is in ``sed_tools.component_sources._original``; ``NJMFilterGrabber`` is in
  ``sed_tools.filters.njm``.
- The loggers that were named after an old path (``sed_tools.spectra_cleaner``,
  ``sed_tools.flux_cube_tool``, ...) are named after their own module
  (``sed_tools.grids.clean``, ``sed_tools.photometry``, ...). Configuring the
  ``sed_tools`` logger still covers them all.

Removed: aliases, command lines, parameters and functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- The 0.4.1 aliases:

  - ``SED.available_models`` and the core ``cube.model.SED.available_models``
    (use ``available_grids``), ``sed_tools.find_atmospheres`` and
    ``cube.model.SED.find_atmospheres`` (use ``find_grids``), ``Spectrum.wl``/``.fl`` and ``EvaluatedSED.wl``/``.fl``
    (use ``.wavelength``/``.flux``);
  - ``find_atm``'s ``Z_range``, ``z_range`` and ``log_g_range`` (use
    ``metallicity_range`` and ``logg_range``);
  - ``load_sed`` in ``cube.build`` and ``cube.combine``, and
    ``read_spectrum_data`` (use ``sed_tools.grids.spectrum_io.read_text_spectrum``);
    ``sed_tools.cli.load_txt_spectrum`` (use ``sed_tools.load_txt_spectrum``);
  - ``Spectrum.save(format=)``;
  - ``sed-tools grids --source both`` and comma-separated sources (name one
    source, or ``all``).

- The modules' own command lines. Use ``sed-tools`` instead:

  - ``python -m sed_tools.filters.njm`` (``njm_filter_grabber``) and
    ``NJMFilterGrabber.download_all_filters``, and ``python -m
    sed_tools.filters.svo`` (``svo_filter_grabber``, the interactive SVO
    browser, ``svo.run_interactive``): ``sed-tools filters``;
  - ``python -m sed_tools.filters.combine`` (``combine_filters``):
    ``sed-tools filters-combine``;
  - ``python -m`` on ``cube.build`` (``precompute_flux_cube``),
    ``cube.combine`` (``combine_stellar_atm``, with ``--interactive``),
    ``cube.densify`` (``grid_densifier``), ``grids.lookup``
    (``svo_regen_spectra_lookup``) and ``grids.msg`` (``msg_spectra_grabber``,
    with ``MSGSpectraGrabber.discover_and_run``): ``sed-tools rebuild``,
    ``combine``, ``densify`` and ``grids --source msg``;
  - ``python -m sed_tools.ml.completer`` (``ml_sed_completer``) and
    ``ml.generator`` (``ml_sed_generator``): the ``sed-tools ml_completer``
    and ``ml_generator`` menus.

  ``python -m sed_tools.cube.tool`` and ``python -m
  sed_tools.filters.label_check`` remain.

- ML training has one route per model: ``SED.ml_completer()`` and
  ``SED.ml_generator()`` (``api.MLCompleter``, ``api.MLGenerator``), the
  ``sed-tools ml_completer`` and ``ml_generator`` menus (``--auto`` for the
  optuna search), or the engines' ``SEDCompleter.train`` and
  ``SEDGenerator.train``. Removed: ``sed_tools.ml.train_completer``,
  ``Completer.train``, ``sed_tools.ml.auto_train_generator`` and the 0.4.1 functions
  ``ml_sed_completer.train_model``, ``load_model`` and ``extend_catalog``
  functions. ``AutoTrainer()`` takes no arguments. Models saved by earlier
  versions load and give the same results.
- ``sed-tools densify`` loses ``--method``, ``--ml-gap-threshold`` and
  ``--no-lookup``, which were refused or had no effect.
- Parameters that did nothing: ``NJMFilterGrabber(max_workers=)``,
  ``FilterCatalogue.instrument_file(prefer_installed=)`` (the copy beside the
  installed curves is read first, unless ``refresh=True``),
  ``SEDModel(interpolation=)`` and the core ``SED(interpolation=)``, ``teff``
  of ``resample_to_grid`` and of ``cube.combine.prepare_sed``,
  ``SVOSpectraGrabber.expand_window``, ``ui_utils.ask_number(positive=)``,
  ``lsst.build(tag=)``, ``hst.build(svo_client=)``, ``euclid.build(bands=)``
  (all three NISP bands are built) and ``SkyCalcClient(interface=)`` (the
  API is tried first, then the web form, as before).
- Functions only the tests used: ``NJMFilterGrabber.find_facility``,
  ``get_exclusive_facilities``, ``find_instrument`` and ``get_filter_info``;
  ``build_all_products`` (``build_product`` builds each recipe);
  ``AtmosphereGrid.select`` (``AtmosphereGrid.find``); ``instrument_properties``
  (``curve_properties``); ``collision.write_default_config``;
  ``lsst.validate`` and ``twomass.validate``; and
  ``SkyCalcClient.transmission`` (a client passed to ``skycalc.build`` needs
  ``fetch``). ``released_mesa_reads`` stays.
- ``cube.combine.identify_reference_model`` and
  ``compute_normalization_factors`` (public since 0.4.1, as
  ``combine_stellar_atm``'s), with the scaling they served: combine scales no
  spectrum (below).
- Unused names: ``grids.lookup.scan_existing_files``,
  ``filters.display.NORMALIZATIONS`` (``filter_plot.NORMALIZATIONS``),
  ``catalog.BLOCKED``, ``swift.CALDB_PAGE``, ``team_atmospheres.VISTA_PAGE``
  and ``twomass.TOTAL_TABLE``.
- ``sed-tools mesa_prepare`` no longer reads the ``fluxcube_library/`` layout
  of grids split by SED_Tools before 0.5.0; ``sed-tools rebuild`` writes the
  current one (``variants_index.csv`` and one subgrid per variant).
- ``sed_tools.photometry.filter_weight`` and ``FilterCurve.weight`` (compute
  the weight from the curve's transmission and ``DetectorType``), and
  ``sed-tools grids --no-h5`` (also on ``spectra``) with
  ``run_spectra_flow(force_bundle_h5=)``, which had no effect. ``--no-h5``
  stays on ``rebuild`` and ``import``.

Added
~~~~~

- **Photometry for a table of stars in one call.**
  ``sed_tools.photometry_table(stars, grid, filters, systems=("AB",), *,
  model_root=None, filter_root=None, vega_spectrum=None, fill_gaps=True)``
  takes a DataFrame, a list of dicts or a dict of columns (``teff``,
  ``logg``, ``metallicity``, a column per extra axis of a split grid, and
  optionally ``radius`` in R☉ and ``distance`` in pc) and returns the same
  table with a magnitude column per band and system, ``<band>_<system>``.
  Other columns are kept, the filters are read once for the whole table, and
  with both ``radius`` and ``distance`` the magnitudes are apparent.
  ``sed-tools photometry STARS.csv --grid G --filters F ... [--system AB ST
  Vega] [--json]`` runs it on a CSV file and prints CSV or JSON.
  Interpolating a star takes about 4 ms on a 62 MB cube. A table with a
  missing ``teff``, ``logg`` or ``metallicity`` column, a star with a blank
  or non-numeric value (named by its place in the table) or a column named
  as a magnitude column of the result is refused with one
  ``sed-tools: error:`` line and exit status 1.
- **ST magnitudes.** ``EvaluatedSED.photometry(system="ST")`` and
  ``photometry_table`` give ST magnitudes (f_λ against 3.631e-9
  erg/s/cm²/Å); the system is matched ignoring case. AB, ST and Vega
  magnitudes now come from one function,
  ``sed_tools.photometry.band_magnitude``, which the flux cube tool also
  uses; the AB and Vega numbers are unchanged (golden).
- **JSON output for pipelines.** ``--json`` on ``photometry``, ``filters``,
  ``filters-compose``, ``filters-combine``, ``filters-detector``, ``vega``,
  ``mesa-path``, ``coverage``, ``import`` and ``config`` (beside
  ``filters-info`` and ``filters-inventory``, which had it) prints the result
  as one JSON document on stdout and every progress line on stderr. NaN and
  infinite numbers are written as ``null``, so a strict JSON parser reads
  them; ``filters-info --json`` and ``filters-inventory --json`` wrote them as
  ``NaN`` and ``Infinity`` before.
- **NJM's Vega spectrum for MESA.** ``sed-tools vega [--out DIR]`` and
  ``Filters.fetch_vega(out_dir=None, *, filter_root=None, refresh=False)``
  download NJM's ``vega/vega_flam.csv`` (Å, f_λ in erg/s/cm²/Å), the file
  MESA's colors module needs for Vega magnitudes, to ``vega/`` in the data
  directory (or the folder given) and return or print its path, with the
  ``vega_sed`` inlist line. They use the catalogue's cached download, as the
  Vega-based properties and ``Filters.plot(vega=True)`` do.
- **MESA colors inlist paths.** Every download (``sed-tools grids``,
  ``sed-tools filters``, ``SED.fetch``, ``Filters.fetch`` and
  ``Filters.compose``) ends with "The MESA colors inlist path for this is:"
  and the line to put in the ``&colors`` inlist: ``stellar_atm = '<folder>'``
  for a grid, one line per variant folder for a split grid (MESA cannot read
  its top folder; of four or more variants, the first two, "…" and the last),
  and ``instrument = '<folder>'`` for a filter set, each absolute and without
  a trailing slash. ``sed-tools mesa-path PATH`` prints the lines for any local
  grid or filter set (every variant's line), and
  ``sed_tools.mesa_inlist_lines(path)`` returns the lines. For a Vega
  spectrum, a file in the format of MESA's ``vega_flam.csv`` (known by its
  first line, ``WAVELENGTH,FLUX``, not by its name), both give ``vega_sed =
  '<file>'``. ``sed-tools
  rebuild``, ``combine``, ``filters-combine`` and ``mesa_prepare`` print the
  same lines in place of their own advice.
- **The all-axes flux cube of a split grid is** ``flux_cube_nd.bin``. A split
  (``sed-tools rebuild``, a split combination or a whole split grid from NJM)
  writes it at the grid's top, and the top folder holds no ``flux_cube.bin``:
  MESA opens ``<stellar_atm>/flux_cube.bin`` by that name, so no MESA release
  meets the all-axes file. MESA 25.12.1 used to spin on it, and copying a
  whole split grid into MESA's data folder replaced MESA's own cube. The
  all-axes cube holds every variant on shared axes, Teff, log g and [M/H] (the
  union of the variants') and then each ``variants_index.csv`` column whose
  value differs between the variants (a column with one value, such as
  Kurucz's ``lh`` and ``vtur``, is no axis). It is assembled from the variant
  cubes in parts of wavelengths, reads no spectrum, and equals each variant
  cube at that variant's nodes; a node no variant fills is zero. Its first
  int32 is -1, then ``FLUXCUBE`` and a version, so every reader tells it from
  a 3-axis cube. Its header (``sed_tools/cube/fileio.py``, version 3) stores
  how many bytes each axis name and text value takes, so names of any length
  are kept, and its flux holds each node's spectrum in one piece, so one
  evaluation reads only its neighbouring nodes' spectra. By computation, that
  is about 0.6 GB of CAP18-large's 339 GB and 3.2 GB of
  Goettingen-HiRes-alpha's 321 GB; version 2, which stored the spectra one
  wavelength at a time as a 3-axis cube does, read 21–35 GB and 112–190 GB.
  On a 2.3 GB test cube the first evaluation from disk takes 0.07 s and reads
  21 MiB (version 2: 5.6 s and about 1,400 MiB); on a grid of random spectra
  with two extra axes, its values at and between nodes are those of version 2
  to the last bit. Version 2 files (24 Nov 2026) and version 1 files (19–24
  Nov 2026, written as ``flux_cube.bin``; rename one to
  ``flux_cube_nd.bin``) are still read. The next rebuild,
  download or ``SED.fetch`` of a split grid whose ``flux_cube_nd.bin`` is
  version 1 or 2 rewrites it as version 3, with the same values to the bit,
  written in full beside the old file and then swapped in (Nill, 25 Nov
  2026). ``SED.local("<grid>")`` and
  ``SED().model("<grid>")`` open it,
  and take each extra axis by keyword, ``sed(5800, 4.4, 0.0, alpha=0.2)``:
  cubic Hermite on every numeric axis, as the 3-axis cube, with the same rule
  beside empty nodes and values beyond an axis clamped; a text-valued axis is
  matched exactly. The variant cubes, and what MESA reads from the variant
  folders, are unchanged. The flux cube tool, the densifier, the ML trainers
  and the cube checks read only 3-axis cubes and leave it alone;
  ``spectra_not_in_cube``, ``FluxCube.from_file`` and ``cube.fileio.load``
  stop with ``ValueError`` on it.
- **EvaluatedSED.save(path).** An interpolated spectrum (``sed(teff, logg,
  [M/H])``) saves in the text format a grid stores its spectra in: ``# key =
  value`` lines for Teff, log g, [M/H], the units and any extra axis, then
  wavelength (Å) and flux (erg/s/cm²/Å). ``Spectrum.save`` writes the same
  format, through the same writer (``sed_tools.photometry.save_spectrum``).
- ``sed-tools mesa_prepare --variant NAME`` exports the variant whose subgrid
  folder is NAME (as ``variants_index.csv`` lists it) without asking; a name
  the grid has none of exits with status 1 and lists the names.
- **Files for AI assistants and coding agents.** A Claude skill,
  ``skills/sed-tools/SKILL.md`` in Anthropic's skill format, whose
  description makes Claude use SED_Tools for synthetic photometry, filter
  curves, stellar spectra and MESA colours, and whose instructions name the
  call for each task and the conventions (units, zero points, detector
  weighting, surface flux) not to re-derive. ``AGENTS.md`` and ``CLAUDE.md``
  at the top of the repository say where to start when using SED_Tools and
  give the rules for changing it; ``docs/llms.txt`` indexes the documentation
  in the llms.txt format.
- The interactive menu shows the version beside the logo.
- **‘Filter set information’ asks about an installed set's detector type**,
  after showing its information: ``1) Keep it as it is  [Enter]``, ``2) The
  label is wrong: change the label to <type>-counting, keep the curve
  values`` or ``3) Convert the curve values to <type>-counting, and relabel``.
  The line above the choices says what the curves' headers record: the type,
  its source and, for an edited set, the type it was labelled with before. A
  set with mixed or no stated types offers both target types as numbered
  choices (Niall, 10 Dec 2026).

Changed behaviour
~~~~~~~~~~~~~~~~~

- **Downloads from SVO can be cut.** ``SED.fetch(..., teff_min= …
  metallicity_max=)`` and ``sed-tools grids --teff --logg --meta
  --wavelength`` select from SVO the spectra NJM's cut selects: SVO's list of
  a grid (its SSAP service) gives each spectrum's Teff, log g and [M/H], and
  only the spectra within the cuts are requested (a spectrum with no value on
  a cut axis is kept, as from NJM). Before, ``SED.fetch`` downloaded the whole
  grid from SVO with a warning and ``sed-tools grids --source svo`` refused
  the cut options. ``Kurucz2003all`` cut to Teff 4000–8000 K, log g 4–5 and
  [M/H] −0.5 to 0 is 204 requests in place of 8,092. A cut is refused, before
  anything is downloaded, only when SVO's list cannot be read and the
  spectra were found another way, which gives no parameters. A list of a
  grid's spectra cached by an earlier version holds no parameters and is
  fetched again.
- **A spectrum that holds a blackbody's intensity is multiplied by π**
  (Niall, 15 Dec 2026). SVO's ``bbody`` grid holds the Planck intensity
  B_λ, and the surface flux every other grid gives is πB_λ, so ``bbody``
  fetched from SVO was π times (1.24 mag) fainter than NJM's copy of it. The
  cleaning now finds such a spectrum once it is in erg/s/cm²/Å: near the peak
  of the blackbody of its Teff, every one of its values is 1/π of πB_λ(Teff),
  to 1 %. It multiplies the spectrum by π, adds a ``flux_times_pi`` line to
  its header (a column of the lookup table, never an extra axis) and logs one
  warning per grid; ``clean_model_dir`` lists the files in
  ``summary['times_pi']``. One rule for every spectrum cleaned, from any
  source, after a download, a ``rebuild`` or an import, in any unit and for a
  spectrum cut in wavelength. A spectrum with no Teff or in a relative unit
  is never changed, and a spectrum already standardised is not cleaned again.
  Measured on spectra of the eight grids NJM serves, from NJM and from SVO,
  on BOSZ from MAST and on the golden inputs: SVO's blackbodies are within
  0.001 % of 1/π at every such wavelength, and of any other spectrum at most
  1.5 % of those values are within 1 % of it. BOSZ's Eddington flux (4π too
  low with ``--flux-unit flam``) is not changed. A ``bbody`` folder fetched from SVO by an earlier
  version stays as it is until it is downloaded again.
- **A filter set installed from SVO takes the detector type its team
  states** (Niall, 15 Dec 2026), where the instrument's entry in
  ``component_sources/catalog.py`` records one (``BuilderRef.detector_type``,
  read by ``team_detector_type``): its curves are labelled with that type,
  ``DetectorTypeSource=original``, and SVO's own label is not used. An entry
  records a type only where SVO's curves are the team's published curves.
  ``2MASS/2MASS`` is the only such entry: its builder makes only the separate
  components, so with NJM offline its published curves come from SVO. They
  are the team's responses already multiplied by wavelength, the same numbers
  as NJM's, which NJM labels energy-counting; SVO's record says
  photon-counting, so with NJM offline the 2MASS zero points were 0.3 to
  0.5 % lower and solar magnitudes moved by up to 0.005 mag. They are now the
  same from both sources. ``Filters.available`` describes the set as it will
  be installed. An instrument whose entry records no type, or that has no
  entry, keeps SVO's label. The entries of builders that make the published
  curves themselves record none: SVO's curves for those instruments are
  often not the team's.
- **``SED.fetch`` from SVO or MSG leaves the grid as NJM and ``sed-tools
  grids`` leave it**: lookup table, HDF5 bundle, flux cube and, for a split
  grid, its variant folders and ``flux_cube_nd.bin``. Before, a whole grid
  fetched from either had no flux cube until ``sed-tools rebuild``, so
  ``SED.local()`` and MESA could not use it as fetched.
- **The Vega spectrum can be had without NJM.** When NJM does not answer and
  no copy is cached, ``Filters.fetch_vega()``, ``sed-tools vega`` and every
  Vega zero point computed from the spectrum fetch the identical file (same
  364,632 bytes) from SED_Tools' own repository on GitHub at the ``v0.6.0``
  tag, where it is a test input, check it against its SHA-256 and cache it
  where NJM's copy goes; a warning names the address. ``offline=True`` still
  asks nothing. The solar spectrum has no such copy.
- **``Filters.properties`` works without NJM for an installed set.** A set
  from NJM has ``properties.json`` beside its curves, as before. For a set
  that has none (installed from SVO or an original source) the same
  quantities are computed from the installed curves with the Vega spectrum
  and, when NJM or its cache gives it, the solar spectrum, and ``definitions["source"]`` says so;
  nothing is saved. Before, it raised ``CatalogueError`` whenever NJM could
  not be asked. An instrument that is not installed still needs NJM.

- **A filter curve with no detector type stated is taken as
  photon-counting**, where it was energy-counting (Nill, 9 Dec 2026): a file
  that states no ``DetectorType``, and a curve given to Python without one
  (the default ``detector_type`` of ``FilterCurve``, ``pivot_wavelength``,
  ``band_share``, ``band_average_flux_lambda_from_arrays`` and
  ``filter_properties``).
  Magnitudes from such curves change from 0.6.0 by an amount that grows
  with the band's width and with how much the star's spectrum changes
  across it: 0.057 mag in APASS g, 0.064 in TESS Red and 0.028 in Johnson V
  on untagged copies with the stars of the 8 Dec usage test, and 0.13 mag
  in GAIA G for a 10,000 K blackbody. They now agree with MESA, which reads
  them as photon-counting. Its
  ``DetectorTypeSource`` is still ``assumed``. A curve that states a type is
  read as before, whatever the type's source; NJM serves no untagged curve.
  What SED_Tools writes for a curve of unknown type follows: an SVO download
  whose SVO record gives no type, and ``filters-detector`` on a file it
  cannot identify, write ``DetectorType=photon`` with the source ``assumed``,
  where they wrote ``energy``. Files already tagged are not changed.
- **A star beside an empty grid point is no longer mixed with zeros.** Where
  the cubic interpolation of a star would use a grid point that has no
  spectrum, ``SED.local``, ``photometry_table``, ``sed-tools photometry`` and
  the flux cube tool now give the linear interpolation inside the star's own
  cell over the cell's filled corners, and no value (NaN) where those corners
  carry less than half of the cell's linear weight, on every axis of a split
  grid's all-axes cube too. Such a star came out too faint (by 1.2 to 1.4 mag
  at the 90th percentile of the test stars on Kurucz and TLUSTY; those that
  keep a value are now within 0.1 mag at that percentile) and a star on an empty point got ``inf``. Every other star is
  unchanged to the bit, and so are the cube files and what MESA reads (Nill,
  9 Dec 2026).
- **A command never waits for an answer without a terminal.** A
  subcommand that reaches a question with no terminal attached (a pipeline, a
  cron job, ``subprocess`` with stdin left open) now stops at once with exit
  status 2 and ``sed-tools <command>: error: it asked a question with no
  terminal attached ...``. Before, it waited on stdin for ever (``filters``
  with no set, ``grids`` with no ``--grids``, ``ml_completer`` and
  ``ml_generator``), or ended with ``sed-tools: error: input ended before a
  question was answered ...`` and exit status 1 when stdin was closed. It follows that a subcommand no longer
  reads answers piped to it (``printf 'q\n' | sed-tools ml_completer``); the
  menu (``sed-tools`` alone) still does. ``sed-tools grids`` with no
  ``--grids`` stops before any source is asked for its list, and its message
  names ``--grids`` (0.6.0 exited 1 after listing the sources' grids). The two
  ML menus (``ml_completer``, and ``ml_generator`` without ``--auto``), whose
  questions have no options, stop with a message of their own, which names
  the Python calls that do their tasks (``SED.ml_completer()``,
  ``SED.ml_generator()`` and their methods) and the interactive menu
  (``sed-tools`` with no command) (Nill, 9 Dec 2026).
- **The photometric-system error** now reads "Photometric system must be
  'AB', 'ST' or 'Vega'" (it was "must be either 'AB' or 'Vega'").
- **Misuse is not pre-checked (PR #67).** SED_Tools no longer checks
  arguments only to word a user's mistake. A misused name or value now fails
  where Python or the library fails (``KeyError``, ``ValueError``,
  ``TypeError``, ``FileNotFoundError``). This covers the Python API and the
  command options, not the interactive questions (see ‘Every interactive
  question’ below). An option that applies only with another now
  has no effect without it, with no message: ``--pwv`` and
  ``--atmosphere-site`` without ``--airmass`` (``filters``,
  ``filters-compose``), ``filters-detector --bands`` without ``--correct`` or
  ``--convert``, and ``ml_generator --trials`` and ``--epochs`` without
  ``--auto`` (``--trials 0`` or ``--epochs 0`` means the default, and the
  command says so: see ‘A given value replaced by a default’ below). Further
  results of dropping those checks: ``SED().model()`` returns ``None`` until a
  grid is loaded, where it raised ``RuntimeError``; the interactive menu
  quits when its input ends, and with standard input closed it stops with
  Python's own ``sed-tools: error: lost sys.stdin`` and exit status 1 (a
  subcommand without a terminal stops before asking, with exit status 2);
  and the builders' ``facility=`` argument, which
  only checked the caller's facility, is gone. Valid use behaves as before, and the checks
  of SED_Tools' own and upstream data stay. ``Filters.compose`` with an
  unknown band, or with bands for which the manifest declares none of the
  requested components, now asks NJM and the builder before it fails.
- **Unknown builder keywords raise ``TypeError``.** Every builder in
  ``component_sources`` takes only its own parameters; before, eleven of
  them silently ignored any other keyword (``sed-tools filters-build-components
  sdss --archive DIR`` ignored ``--archive``). A removed parameter therefore
  raises ``TypeError`` too.
- **GAIA/GAIA in the shipped catalogue is G, Gbp, Grp and Grvs**, SVO's
  GAIA/GAIA3 curves, as NJM serves it. ``Gbp_bright`` and ``Gbp_faint`` (Maíz
  Apellániz & Weiler's DR2 split of BP) belong to ``GAIA/Gaia2m``. Without NJM,
  ``filters GAIA/GAIA`` now expects those four bands, where 0.6.0 expected six
  and installed the set as incomplete.
- **combine scales no spectrum.** Each spectrum keeps the absolute flux in
  its file, which the cleaner ties to its own sigma T^4. Before, combine
  multiplied every spectrum of every grid but one by its ratio to the nearest
  spectrum of a reference grid, however far away in (Teff, log g, [M/H]), so
  a spectrum took another star's flux: an 800 K spectrum scaled to a 3500 K
  one's came out 7 mag too bright. Over NJM's 84 combinations of two or three
  grids, 156,460 spectra were scaled to another star, and 26 % of the
  combined cubes' nodes held a flux off by more than 1 %. Every node a
  spectrum fills now integrates to within 1 % of that spectrum, resampled as
  the cube is built.
- **combine fills a missing axis with every value.** A grid that does not
  state log g or [M/H] (``bbody`` has neither, ``Husfeld`` no [M/H]) used to
  be placed at log g 0 and [M/H] 0, as stars of that log g. It holds the same
  spectrum at every value of that axis, so each of its spectra is now copied
  to every value the other grids give the axis; an axis no grid states is 0
  alone, as the cube builder reads it, so a lone grid is unchanged. Where
  spectra meet at a node, the one placed by more of its grid's own values
  wins (a blackbody never replaces a star placed by its own log g), and
  between equals the grid named later, as before. A grid without a Teff
  column is refused, as the cube builder refuses it.
- **combine splits extra axes per variant.** Extra axes (``alpha``,
  ``[alpha/Fe]``, ``C/O``, helium ``yhe``, ...) used to be dropped, so spectra
  that differ only in them met on one node and the later overwrote the
  earlier. A combination is now split as ``sed-tools rebuild`` splits one
  grid: one subgrid per variant, each with its own lookup table and
  ``flux_cube.bin``, listed in ``variants_index.csv``, and the combined
  folder keeps the spectra and every variant's rows. A grid without an extra
  axis is in every variant of it, as for log g. Values match as numbers
  (``0`` and ``0.0`` agree); axes match by name, so ``alpha`` and
  ``[alpha/Fe]`` are two axes. A split combination's own flux cube is its
  all-axes cube (Added), which ``SED.combine`` returns as the model. A
  combination with no varying extra axis is written as before.
- **A combined grid's lookup table lists what its cube holds:** one row per
  node a spectrum fills, at the spectrum's own values and, for an axis its
  grid does not state, the node's. A spectrum that fills no node (one
  overwritten by a later grid) is neither listed nor copied.
- Golden ``combine_models``: the golden pair (alpha 0 and alpha 0.4) is now
  two variant subgrids. The alpha 0 cube holds Kurucz2003all's own spectra,
  which were overwritten before, and each cube is byte-identical to the cube
  builder's cube of its source grid, on the golden Kurucz grids' own 1199
  wavelengths (147-1,600,000 Å) instead of 439 steps over 3010-24950 Å.
  Golden ``densify_grid`` gains ``lookup_table.csv``, a copy of the input's;
  its cube is unchanged.
- **ML lookup columns are found as everywhere else.**
  ``Completer.extend_catalog`` (and ``MLCompleter.extend`` and the extend
  menu) finds a lookup table's file, Teff, logg and [M/H] columns with
  ``sed_tools.grids.lookup``'s ``find_*_column``, ignoring case. File columns
  named ``sed_file`` or ``spectrum`` are no longer found; ``temp``,
  ``temperature``, ``surface_gravity``, ``mh``, ``z`` and the like now are.
  When a table has two candidates, the one ``find_*_column`` prefers is used
  (``filename`` over ``file``, ``metallicity`` over ``meta``).
- The ML menus share one "Start ...? [Y/n]" question: the generator's now
  starts on y or Enter, and prints "Cancelled" on n.
- The original-source modules' ``RECIPES`` map each instrument to its
  recipe, without the facility.
- KPNO/Mosaic's k1044 band is ``Us`` (``Us.dat``), NOIRLab's name for it, not
  ``U``.
- A filter curve whose ``Components`` header names an unknown component now
  stops the description of its set with an error naming the set, the band and
  the component (``InstrumentManifest.from_headers``). Before, it was logged
  and the set described as of unknown contents. For an installed set,
  ``Filters.available``, composing and describing it stop; for NJM's or SVO's
  description, ``Filters.available`` records the error as that source's
  failure and asks the next source.
- **combine leaves a node no spectrum fills at zero.** It used to fill every
  empty node with the nearest filled node's spectrum, unscaled, so a 3500 K
  node at log g 4.5 could hold a 900 K star's spectrum; the 1 % guard checks
  only the nodes the lookup table lists and never saw them. Such a node now
  stays at zero, as in the cube builder, and combine no longer needs scipy.
- **combine's wavelength axis is the union of the grids' own.** It was at most
  5000 even steps over 3000-25000 Å, set by spectra drawn at random, so MESA's
  UV and mid-IR bands read zero in every combined cube (a 30,000 K star 2.4 mag
  too faint in its bolometric magnitude) and two runs could write different
  cubes. Each grid's wavelengths are now taken as the cube builder takes them,
  and their union is the axis: deterministic, and every grid's whole coverage
  is kept. The cube grows with the number of distinct wavelengths, so combine
  now builds each cube on disk (a hidden folder beside the output, removed at
  the end) and writes it in parts of wavelengths: memory holds about one
  spectrum and one part (256 MiB) at a time, where it held every variant's
  cube and a copy of each. The files are byte-identical. The cube builder's
  writer makes one copy per part instead of three.
- **combine compares axis values exactly**, as the cube builder does. It
  merged Teff values within 1 K and log g and [M/H] values within 0.01, so
  MSG's OSTAR2002 (Z/Z☉ 0, 0.001 and 0.01) lost two spectra per node.
- **Combining again into a folder copies every spectrum anew.** combine
  removes the spectrum copies the earlier combination listed before it
  writes, and copies every spectrum (a rerun used to keep a copy under a
  reused name holding another star's spectrum). Its earlier variant folders
  and cubes are kept (below).
- **A split grid's top folder holds no** ``flux_cube.bin``. A split, a split
  combination or an NJM download writes none there. One that an earlier
  version or download left is kept, and ``SED.local`` and ``SED().model``
  refuse the grid while it is there, naming its variants and saying to remove
  or rename that file (it is not the grid's cube, and MESA would read it).
  ``SED.fetch`` of such a grid finishes the download and then raises the same
  error; in 0.6.0 it returned the grid.

  ``SED.local("<grid>")`` and ``SED().model("<grid>")`` open
  ``flux_cube_nd.bin``. A split grid without one (split before it existed, or
  with the all-axes cube still named ``flux_cube.bin``) stops with
  ``FileNotFoundError`` naming its variants. ``sed-tools rebuild``,
  ``sed-tools grids`` and ``SED.fetch`` of that grid write it, and leave an
  old ``flux_cube.bin`` there as it is.

  The NJM client downloads neither top cube of a split grid. It builds
  ``flux_cube_nd.bin`` from the variant cubes, and rebuilds it only when a
  variant's files were newly downloaded or the file is missing or version 1
  or 2. MESA reads a variant's folder
  (``stellar_atm = '.../<grid>/<variant>/'``), as before, and the variant
  cubes are byte for byte unchanged. The README's examples point at a
  Kurucz2003all variant.

- **A rebuild or combine keeps a grid's earlier variant folders and cubes.**
  A grid rebuilt as one cube after a split, or a combination written over an
  earlier one, keeps the earlier variant folders and ``flux_cube_nd.bin``
  beside the new grid; only ``variants_index.csv`` goes, so the folder is
  read as the new grid. A combine still removes the spectrum copies the
  earlier combination listed.
- **A split grid from NJM comes with its variant folders.** The NJM client
  downloads each variant folder's cube and lookup table of a whole split grid
  and links its spectra, so neither ``SED.fetch`` nor ``sed-tools grids``
  rebuilds it. ``sed-tools grids`` keeps a downloaded cube that holds every
  spectrum beside it, as it keeps such an HDF5 bundle; it rebuilt the cube
  after every download.
- **SED.combine refuses an output that is one of its grids**, as
  ``sed-tools combine`` did: it used to overwrite that grid's lookup table and
  cube. One rule in ``grids.pipeline._build_combined_grid`` serves both, and
  compares the folders.
- **Which lookup columns are extra axes: one generic rule.** Bookkeeping is
  what SED_Tools itself writes to describe a file (the cleaner's units and
  source, the MSG and MAST grabbers' provenance, combine's and
  ``extend_catalog``'s columns). Every other column states something about the
  model: it is an extra axis where it tells apart rows at one (Teff, log g,
  [M/H]) node, or where it has one value (it names the variants); a column that
  varies only between nodes labels the spectra and splits nothing (``hres``'s
  model atmosphere code). BOSZ's ``am``, ``cm``, ``vturb`` and ``atmos`` were
  bookkeeping by name, so a node's BOSZ variants were averaged (cube builder)
  or overwritten (combine); they now split the grid. A column that varies only
  between nodes, which used to split a grid when it was not on the
  bookkeeping list (alpha tied to [M/H], for example), now leaves it one cube.
  The extra axes of NJM's eight served grids and of MSG's 25 are unchanged.
- **A parameter column under any name ``grids.lookup`` accepts is no extra
  axis.** A Teff column named ``temperature``, or [M/H] named ``Z/Zo``, was
  read as its axis and also split on, one subgrid per value.
- **Split grids are listed by their variants.** ``SED.query`` (local),
  ``SED().available_grids()``, ``find_grids``, ``find_model``,
  ``sed_tools.find_grids`` and ``find_atm`` list each variant of a grid split
  into variants as ``<grid>/<variant>``, the name ``SED.local`` takes. They
  left out a split grid with no ``flux_cube.bin`` at its top, and listed one
  that had it (an NJM download) by its own name, which is no longer listed.
- **The three-number call on a split grid's top folder raises.** It needs
  each extra axis by keyword, so 0.6.0's README example
  ``SED.local('Kurucz2003all')(5777, 4.44, 0.0)`` raises ``ValueError``
  naming the axes. Add ``alpha=0.0``, or load one variant
  (``SED.local('Kurucz2003all/<variant>')``). In 0.6.0 the call read the
  ``flux_cube.bin`` NJM then served at the top.
- Signatures changed in modules behind the API:
  ``cube.combine.build_combined_flux_cube`` takes a required ``path``;
  ``cube.combine.create_common_wavelength_grid`` loses ``sample_size``;
  ``cube.collision.discover_extra_axes(lookup_columns)`` is ``(columns,
  nodes)``; ``component_sources._original.make_builder`` takes recipes
  without the facility; and the fifth positional argument of
  ``run_spectra_flow`` is now ``build_flux_cube`` (it was
  ``force_bundle_h5``).
- ``sed-tools combine`` names the variant folders to give MESA when the
  combination is split; it used to print ``stellar_atm = '<output>/'``, a
  folder with no flux cube.
- **densify** leaves a Teff beside an empty node empty (it wrote an unscaled
  blackbody there), and copies the source grid's ``lookup_table.csv``, which
  MESA requires, beside the dense cube.
- ``sed-tools mesa_prepare`` counts and copies each spectrum file of a variant
  once; a combined grid lists a spectrum at every node it fills.
- **Every interactive question is asked again after an answer that is not
  valid** (Niall, 10 Dec 2026). This covers the ``sed-tools`` menu and its
  workflows, the ML menus, the densifier, ``mesa_prepare`` and the flux cube
  tool (``python -m sed_tools.cube.tool``). One line lists the valid answers
  and the same question follows; nothing answered before it is lost. Enter
  takes the default a question shows. Choices are numbered. Three were words
  to type: the duplicate-band rule of ‘Combine filter sets’ (rename, overwrite
  or error), the flux unit of a
  grid that declares none (a list of the units, with no default, so the guess
  is never taken by Enter) and the magnitude system of the flux cube tool. A
  [y/N] or [Y/n] question takes y, yes, n, no or Enter; 0.6.0 took any other
  answer as one of the two. 0.6.0 asked most questions again already. It
  ended the task on these, which now ask again: a number not listed in the ML
  menus ("Invalid choice", "Invalid selection") or in the densifier's list of
  cubes, a grid or variant not listed in ``mesa_prepare`` (exit status 1), a
  distance or radius that is no number in the flux cube tool
  (``ValueError``), a metallicity that is no number in the MAST download
  (``ValueError``) and the question before a grid is split into many
  variants (anything but ``s`` was abort; it is now a numbered choice with no
  default). How a numbered list is left is one rule, described next. When
  the input ends, a question is not repeated: the menu quits,
  and a subcommand without a terminal exits with status 2 as before. The
  Python API and the command options are unchanged.
- **Every numbered list is answered and left the same way** (Niall, 15 Dec
  2026). Items are numbered from 1. ``0``, ``q`` or ``b`` goes back from every
  list, to the list or menu before it; at the main menu ``0`` and ``q`` quit
  as before. Enter takes a default only where the list marks one ``[Enter]``;
  elsewhere it asks again, and a picker shows its list again. The prompt of
  every list says what it takes in one form, such as ``[1-5, Enter = 1,
  0/q/b = back] >``, and a picker's line of commands ends ``0/q/b = back``.
  Before, ``0`` went back in the ML menus and the densifier only, ``q`` or
  ``b`` in the pickers and ‘Combine grids’ and Enter in ‘Rebuild’; the other
  lists could be left only with Ctrl-C. These lists change with it:

  - ‘none’ in the atmosphere list of ‘Build a filter curve from its parts’
    and ‘All systems’ in the flux cube tool were an extra entry ``0``. Each
    is item 1, marked ``[Enter]``, so Enter gives what it gave. The sites and
    the filter systems are numbered from 2, and ``0`` leaves the list.
  - In a picker with no list before it (facilities, local filter sets) ``b``
    was a search for names containing ``b``. It goes back. Searches are typed as
    ``/text``, ``!text`` or ``//regex`` as before, and any other word typed on
    its own still searches. ``q`` in the list of instruments goes back to the
    facilities, as ``b`` does; it returned to the menu.
  - ‘Rebuild’ took Enter as "nothing selected". Enter asks again, and ``0``,
    ``q`` or ``b`` leaves.
  - The flux cube tool's list of cubes stopped the tool on Enter. Enter asks
    again, and ``0``, ``q`` or ``b`` stops the tool, there and at its lists of
    filter systems, magnitude systems and Vega spectra, which had no way out.
    Its prompts say ``0/q/b = quit``, as the tool has no menu to go back to.
    With no cube to list, the question is a path, and a blank answer or ``q``
    stops as before.
  - These could be left only with Ctrl-C, and now go back: the lists of grids
    and variants of ‘Prepare a spectral grid for MESA’ (nothing is exported),
    the duplicate-band question of ‘Combine filter sets’ (nothing is
    combined), the detector-type question (the curves stay as they are), the
    recipe and atmosphere lists (nothing is built), the flux unit of a grid
    that declares none (the grid is left uncleaned, as by the list's last
    item) and the question before a grid is split into many variants (no cube
    is built, as by ‘Abort’).
  - The ML menus no longer print a line "0) Back": the prompt says it.

  The command options are unchanged. Three helpers of
  ``sed_tools.ui_utils``, which the menus share, change. ``prompt_choice``
  loses ``allow_back``: it returned -1 for ``b``, and every picker now goes
  back with None. ``ask_choice`` loses ``prompt`` and returns None when the
  list is left. ``menu_choice`` takes ``default``, ``read``, ``also`` and
  ``leave`` in place of ``prompt``. ``list_keys`` gives the prompt's text
  and ``BACK`` the answers that leave a list.
- **The menu's Grid Densifier lists the variant folders of a split grid**
  (Niall, 15 Dec 2026). It listed only ``<grid>/flux_cube.bin``, so a grid
  split into variants (Kurucz2003all) offered nothing to densify. The list now
  holds each grid's 3-axis cube and, for a split grid, the cube of each
  variant folder ``variants_index.csv`` lists, shown as ``<grid>/<variant>``;
  a grid's own cube is shown as ``<grid>``. All-axes cubes are still left out.
  The output path offered is ``<name>_dense/flux_cube.bin`` in the grids
  folder, as before; for a variant ``<name>`` is the variant folder's name.
- **The Grid Densifier of the menu lists the trained ML generators** (Niall,
  14 Dec 2026). It asked for a model path to type, blank for blackbodies. It
  now asks "Fill the new Teff planes with:" and numbers the choices:
  blackbodies first, which Enter takes, then each generator saved in the
  models folder (``~/.sed_tools/data/stellar_models/models/``, where the
  menu's ‘ML SED Generator’ saves them) with its Teff range. With no generator
  saved there it asks nothing and says that blackbodies are used. A model in
  any other folder is given to ``sed-tools densify --ml-model PATH``, which is
  unchanged.
- **The detector-type question is not asked after a download or a build.**
  0.6.0 asked "Do you wish to edit/correct this?" after every downloaded set
  and every product built from parts. It is asked only under the menu's
  ‘Filter set information’ (Added). ``sed-tools filters-detector`` is
  unchanged.
- **A reversed range raises ``ValueError``, in one place.**
  ``ui_utils.ordered_range`` is the one rule for a range given as a CLI flag
  or given to the API: a range whose first end is above its
  second raises ``ValueError``; equal ends are a range of one value. A
  reversed range typed at a menu question is asked for again; the
  grids menu's axis-cut question swapped the two
  values. ``SEDCompleter.complete_sed``, ``ml.Completer.extend`` and
  ``extend_catalog`` (and ``api.MLCompleter.extend`` through it) raise before
  anything is read or written; before, ``complete_sed`` returned a spectrum
  whose wavelengths were out of order, and ``extend_catalog`` copied every
  spectrum unchanged and reported it as already covering the range. The same
  rule now covers ``sed-tools grids --teff/--logg/--meta/--wavelength``
  (passed on as given), ``SED.fetch``'s bounds (raises before anything is
  made or downloaded), ``SpectralGrid.filter`` (returned an empty grid),
  ``find_grids`` and ``find_model`` (swapped), and the MAST grabber's cuts
  (swapped).
- A path typed at the flux cube tool's flux-cube question that holds no cube
  is asked for again, but is no longer added to the places searched. When the
  tool finds no cube to list, a blank answer to that question stops like
  ``q``.
- **``filters-build-components all`` runs every builder with its own
  defaults.** SkyCalc's own default sites are now ``paranal`` and ``lasilla``,
  the two that ``all`` gave it by name, so ``all`` builds what it built
  before; ``filters-build-components skycalc`` without ``--sites`` now builds
  both sites (it built ``paranal`` only). An option given with ``all``
  (``--raw``, ``--instrument``, ``--sites``, ``--airmass``, ``--pwv``,
  ``--archive``) is refused with exit status 2; before, ``--sites`` reached
  SkyCalc alone and the others were ignored.
- ``MLGenerator.list_models()`` takes a relative ``models_dir`` (the default
  ``"models"``) under the stellar-model folder, as
  ``SED.ml_generator(models_dir=...)`` does, so it lists the models
  ``SED.ml_generator().train()`` saves. It read ``./models`` in the current
  working directory, which listed none of them. An absolute path is used as
  given.
- **A combination names its variants only by the columns that vary.** A
  column with one value across every grid combined is no variant axis: it no
  longer names the variant folders or fills the combined lookup tables.
  Combining Kurucz2003all's variants gives ``<output>_alpha_0p00`` instead of
  ``<output>_alpha_0p00_lh_1p25_vtur_2p00``, and NJM's bbody no longer puts
  its ``conversion`` note into the folder names and onto other grids' rows.
  The cubes and spectra are byte for byte unchanged; the folder names are the
  MESA ``stellar_atm`` paths, which are printed as before.
- The NJM outage warning says the run continues without NJM for 5 minutes
  (each new run asks again). The completer menu heads its list "trained
  completer models".
- ``MASTSpectraGrabber.get_model_metadata`` no longer asks anything; it plans
  every metallicity, and ``download_model_spectra`` narrows them.
- ``sed-tools mesa_prepare`` and ``export_variant`` write into an existing
  output folder without asking: the exported files replace theirs and the
  folder's other files stay. ``mesa_prepare``'s "Overwrite? [y/N]" question
  and ``export_variant``'s ``overwrite`` parameter (and the
  ``FileExistsError`` without it) are gone.
- ``sed-tools mesa_prepare`` and ``export_variant`` stop, before writing
  anything, on a variant cube that is shorter than its own header says (a
  cube cut short), with one line that names the file; such a cube was copied
  as it was. ``flux_cube.bin`` is written under a temporary name in the
  output folder and renamed when complete, so a stopped export leaves no
  partial or empty cube.
- **A given Vega spectrum sets the Vega zero point.** Vega magnitudes
  (``EvaluatedSED.photometry(system="Vega", vega_spectrum=...)``, the flux
  cube tool's ``--vega-sed``) use the Vega spectrum given; without one, the
  zero point the curve's header states (``zp_vega``), then
  ``ZeroPointVega_flam`` in the ``properties.json`` beside the curve (NJM's),
  else ``ValueError``. Before, a header ``zp_vega`` won over a given
  spectrum, and ``properties.json`` was not read. One rule,
  ``sed_tools.photometry.vega_zero_point``, serves all of them.
- **One interpolation rule for a spectrum between its samples**
  (``sed_tools.photometry.resample_to_grid``), for band averages, every band
  quantity and every flux cube builder: log flux is linear in wavelength
  between two positive samples, and flux is linear between two where either
  is zero or negative. Band integrals used a straight line in flux, which is
  further off on coarsely sampled continua. Band quantities change by up to
  about 0.014 mag, in SDSS u′ for cool Kurucz stars, whose near-UV samples
  are coarse: 0.0139 mag AB at 3750 K, log g 3.5, [M/H] 0 on Kurucz2003all
  spectra, and 0.0017 mag in Gaia Gbp (measured 27 Nov 2026), and by more
  where a grid has few samples in a band (0.03 mag in Gaia Grvs and 0.08 mag
  in Johnson M on Husfeld). A ``flux_cube.bin`` holds 0
  for a spectrum's zero or negative sample, where it held 1e-300; every other
  cube value is unchanged (next entry).
- **Every writer of a ``flux_cube.bin`` writes 0 for a negative flux
  value** (the build, ``combine``, ``densify`` and the ``mesa_prepare``
  export; Nill, 9 Dec 2026). The spectrum files keep their values, and a cube
  with no negative value is written to the same bytes. A cube holding
  negative samples above 0.1 % of a spectrum stops MESA's development version
  and its photon-counting branch (``MESA_ERROR linear_interp.f90:230``);
  released MESA 26.4.1 sets negative flux to zero itself. A band flux from
  such a spectrum's cube rises by its negative part.
- The ML generator's training keeps a spectrum with zero flux samples and
  skips only a spectrum with negative or non-finite flux; it skipped any
  spectrum with a flux of zero or below.
- **The flux cube tool names a shared band as photometry does.** A band that
  two folders given to ``python -m sed_tools.cube.tool --filters`` share is
  named with its folder, ``Johnson/J`` and ``2MASS/J``, as
  ``EvaluatedSED.photometry`` names it; the tool printed ``J`` and ``J_1``.
  One rule, ``sed_tools.cube.model.distinct_filter_names``, serves both. The
  filter-system menu groups the bands as before (Nill, 27 Nov 2026).
- **The ML train menus offer a split grid's variants.** ``sed-tools
  ml_generator`` and ``ml_completer`` list each variant of a split grid for
  training, as ``<grid>/<variant>``, the names ``SED.local`` takes
  (``cube.model.SED.available_grids``); they listed only grids with a
  ``flux_cube.bin`` at their top, so a variant could be trained on only
  through the API. The default model name takes the variant's folder name
  (Nill, 27 Nov 2026).
- **The question before a grid is split into more than 25 variants follows
  the rule for every question.** Without a terminal the command now exits with
  status 2 and ``sed-tools <command>: error: it asked a question with no
  terminal attached to answer it: ...``, which still says to set
  ``strategy = "filter"`` or ``"mean"`` under ``[on_collision]``; it exited 1.
  From Python, ``precompute_flux_cube`` now raises ``EOFError`` where it raised
  ``RuntimeError`` (no terminal and stdin at its end), and asks the question
  where ``input()`` works without a terminal, as in a notebook.
- **The ML menus keep models where the Python API does.** ``sed-tools
  ml_completer`` and ``ml_generator``, and the menu's entries for them, now
  save and list trained models in ``models`` in the grid folder
  (``~/.sed_tools/data/stellar_models/models/`` by default), as
  ``SED.ml_completer()``, ``SED.ml_generator()`` and
  ``MLGenerator.list_models()`` do. Before, they used ``./models`` in the
  folder the command was run in, so a model trained from Python was not
  listed and opening a menu left an empty ``./models`` behind. Models saved
  in ``./models`` are not moved: ``--models-dir models`` uses them as before,
  and the menus say so when that folder holds trained models. The functions
  behind the two commands, ``sed_tools.cli.grids.run_ml_completer_flow`` and
  ``run_ml_generator_flow``, have the same default when called without
  ``models_dir``.
- ``sed-tools mesa-path`` prints the line of every variant of a split grid.
  It printed the first two, ``…`` and the last, so the others could not be
  copied. The short form after a download, a rebuild, a combine, an import
  and ``mesa_prepare`` is unchanged.
- The ML completer extends a spectrum that does not fill the network's input
  window (796 to 12,563 Å) with the network's prediction at each added
  wavelength. Before, every added wavelength inside the window took the one
  prediction at the window's edge, so an optical spectrum (3,000 to 10,000 Å)
  gained ultraviolet flux 0.2 % to 62 % of the right value even from a
  perfect network. Spectra extended earlier inside that window differ from
  ones extended now.
- **Every error ends in one line** (Niall, 10 Dec 2026). An error a command
  or a menu task raises prints ``sed-tools: error: <message>`` on stderr,
  whatever its type, and the traceback only with ``SED_TOOLS_DEBUG=1``. A
  command exits 1. In the menu only the task ends and the menu goes on.
  0.6.0 did this for a list of error types (``RuntimeError``, ``ValueError``,
  ``OSError`` and four more) and ended in a Python traceback for any other.
  With the misuse checks dropped (PR #67) more errors are of another type:
  ``KeyError`` for ``filters-build-components nosuch``, ``ZeroDivisionError``
  for a batch size of 0 in the ML menus, ``TypeError`` for ``ml_generator
  --auto`` without ``--library``. The message is still Python's own. A
  missing optional package is named with its ``pip install`` line as before,
  and one that is not optional now prints the one line too. The flux cube
  tool (``python -m sed_tools.cube.tool``) follows the same rule, with exit
  status 130 for Ctrl-C: it ended in a traceback for a temperature outside the
  grid, a distance of 0, a file an option named that does not exist, Ctrl-C
  and the end of the input. An error with no message is named by its kind:
  the end of the input at a question reads ``sed-tools: error: no more
  input`` (it read ``sed-tools: error: EOFError``). ``sed_tools.cli`` no
  longer has ``EXPECTED_ERRORS``.
- **A given value replaced by a default is announced** (Niall, 10 Dec 2026).
  ``ml_generator --auto --trials 0`` and ``--epochs 0`` run the default 20
  trials and 100 epochs as before, and now print ``using defaults: 20 trials,
  100 epochs`` on stderr, naming only the values replaced.
  ``filters-build-components`` does the same for ``--raw``, ``--instrument``
  and ``--archive`` given empty (``using defaults: no --raw``).
- ``sed-tools ml_generator --auto`` **no longer needs** ``--output``. Without
  it the generator is saved where the menu's ‘Train new generator’ saves by
  default, ``sed_generator_<library folder>`` in the models folder
  (``--models-dir``, else ``<--base>/models``), and the command prints
  ``Generator saved to: <folder>``. ``--output`` is used as given. 0.6.0
  refused the command with a usage error.
- **The atmosphere named as a component without its conditions** (``filters
  <set> --components atmosphere`` or ``filter,atmosphere`` without
  ``--airmass``, and the menu's recipe ``atmosphere`` with no atmosphere
  chosen) is refused with "<set>: the components name the atmosphere, but no
  atmosphere was chosen. Give its airmass, with the PWV and the site where
  the instrument's atmospheres have them". 0.6.0 said "Including the
  atmosphere needs the observing conditions: an airmass, and a PWV where the
  site models it". With an airmass the atmosphere alone is built.
- **Messages that named internals are reworded.** A value ``--airmass`` or
  ``--system`` cannot read gives "argument --airmass: 'high' is not a number
  or 'unstated'" and "argument --system: 'Johnson' is not a photometric
  system: choose from AB, ST, Vega" (they named the functions
  ``_airmass_arg`` and ``photometric_system``). An MSG grid that MSG's list
  lacks gives "MSG's list of grids, as read, has no grid named <name>; check
  the name" (it said to call ``discover_models()``). A grid whose spectra
  state no log g or [M/H] is told to name the value ``logg`` or
  ``metallicity`` in the headers (it said to add the name to
  ``header_parser.ALIASES``). ``photometry_table`` and ``sed-tools
  photometry`` on a split grid, with no column for an extra axis, give "The
  table of stars has no alpha column, and <grid> is split by alpha (0 to
  0.4): add a column of that name with each star's value, or give one variant
  as the grid (<grid>/<variant folder>)" (it said "by keyword", which a table
  and a command do not have). ``filters-compose 2MASS`` gives "2MASS is not a
  filter set: give its facility and instrument, as Facility/Instrument, or
  the folder of an installed set" (it said "SVO facility not found: filters").
  The warning for a curve or spectrum file that states no wavelength unit
  says how to state one, ``# WavelengthUnit: Angstrom`` at the top of the
  file, where it named an internal function.

Fixed
~~~~~

- **The flux cube tool reads the unit typed with a distance or a radius.**
  Any unit other than ``pc`` or ``Rsun`` was read as metres, so ``10 kpc``
  was 10 m. A distance takes pc, kpc, Mpc, ly, AU, km, m or cm and a radius
  Rsun, Rjup, Rearth, km, m or cm, in any case. A number alone is in pc or
  Rsun as before. Any other unit asks again and lists the units.
- **‘Filter set information’ shows the type the installed curves have after a
  conversion.** After ``filters-detector --convert``,
  ``Filters.convert_detector_type`` or the menu's ‘Convert the curve values’,
  the ``Detector`` line still read the type before the conversion, beside a
  band table that gave the new one: the line showed the
  detector's own type, which a conversion leaves alone so that later products
  are built from it. It now reads ``photon-counting (the curves were
  converted from energy-counting)``, or ``energy-counting; r converted to
  photon-counting`` when only some bands were converted.
  ``Filters.available()`` gives the installed curves' labels as
  ``curve_detector_types``. ``info.json`` and ``properties.json`` beside the
  curves follow each edit, as in 0.6.0.
- **The Vega spectrum SED_Tools downloads is read without a warning.**
  Given as a path (``--vega-sed``, ``vega_spectrum=``), ``vega_flam.csv``
  brought the warning that it "declares no wavelength unit". A file in the
  format of MESA's ``vega_flam.csv`` (first line ``WAVELENGTH,FLUX``, further
  columns allowed) is in Å by that format's definition and is read so. A file
  of another format that states no unit is still warned about.
- **A component source that needs** ``--instrument`` **says so.**
  ``sed-tools filters-build-components tabular`` (or ``cassini``, ``csp``,
  ``gmos``, ``observatories``, ``space``, ``standards``, ``surveys``,
  ``swift``) without ``--instrument`` now stops with "tabular needs
  --instrument" and exit status 2, as the option's help says; it ended in a
  Python ``TypeError`` traceback. The check reads each builder's required
  parameters, so it holds for any source.
- ``export_variant`` (and ``mesa_prepare``) finds a grid's file column by
  any recognised name (``file_name``, ``filename``, ``file``), as
  ``list_variants`` and MESA do; a grid listed by ``filename`` was listed but
  its export raised ``KeyError``.
- The flux cube tool's search for cubes skips a file where it looks for
  folders: a file named like a default search folder (``./data``) was offered
  as a flux cube.
- **MSG grids are read as MSG defines them.** Before, no MSG spectrum had
  parameters: the reader looked for the vgrid's axes from ``axes[0]``, and MSG
  numbers them from 1. 24 of the 25 grids extracted nothing, and SPHINX wrote
  fluxes π too low at the bins' left edges. Now:

  - Teff, log g and [M/H] are decoded from the vgrid as MSG writes it
    (revisions 1–3, ``v_lin_seq`` or ``mask``, 1-based and in Fortran order),
    and each axis's role comes from its label (``Teff``, ``log(g)``,
    ``[Fe/H]``, ``Z/Zo``, ...). The value-range guess and the C3K override
    (``AXIS_ROLE_OVERRIDES``) are gone.
  - Spectra come from MSG's wavelength ranges (``lin``, ``log``, ``tab`` and
    ``comp``) at the bins' centres, with the flux from the limb-darkening
    law's flux basis.
  - Every other axis (``[alpha/Fe]``, ``C/O``, ``log(xi)``) is written to the
    headers and the lookup table, so the cube builder splits such a grid into
    variants instead of averaging them.
  - A grid fails, naming each spectrum, when its spectra lack a finite Teff,
    log g or (where the grid has that axis) [M/H], or a spectrum has
    wavelengths that are not finite and positive, fluxes that are not
    finite, or no positive flux. Zero fluxes are kept
    (MSG stores fluxes below float32's range as 0). Negative fluxes are kept
    as MSG gives them while their integral is below 0.1 % of the integral of
    the spectrum's absolute flux, and the spectrum's header then gives that
    fraction (``negative_flux_fraction``); otherwise the grid fails. Six of
    Coelho14-SED's spectra hold one negative bin each, at most 3.5e-21 of
    their flux.
  - Spectra extracted by an earlier version are not rewritten: delete the
    grid's folder to extract it again.

- OSTAR2002 and BSTAR2006 (the CLARET limb-darkening grids) are extracted
  exactly as MSG defines them. Their flux, as MSG stores it, is 2–8 % below
  SVO's copies of the same TLUSTY models in the optical, and up to 5 times
  below in the far ultraviolet.
- MSG and SVO downloads write ``lookup_table.csv`` rows in file-name order,
  as cleaning does; before, the order of the finished downloads, so the same
  download could write a different file.
- ``SED.fetch(flux_unit=...)`` looks the unit up before anything is
  downloaded: an unknown unit raises ``KeyError`` with nothing downloaded and
  no folder made.
- Builders download each URL once per build: VISTA reused a download across
  builds in one process, DECam fetched the DES table six times per build, and
  PAN-STARRS/PS1 downloaded ``table3.dat`` a second time for its team site
  (``haleakala_ps1``). A builder's ``Fetcher`` now shares one cache with the
  sites it writes.
- ``sed-tools rebuild``, ``SpectralGrid.write()`` and ``SED.import_grid()``
  no longer write the HDF5 bundle over an MSG grid's downloaded ``<grid>.h5``:
  a file there that is not a bundle is left alone and the bundle is
  ``<grid>_bundle.h5``, as downloads already named it.
- ``SpectralGrid.parameters`` names a spectrum without a file name as
  ``write()`` saves it, so the ``lookup_table.csv`` that ``write()`` saves
  lists files that exist.
- The MESA index file is named after its folder, where MESA opens it:
  ``combine_filter_sets(output, ..., instrument=...)`` with an absolute
  ``output`` wrote it under ``instrument``, and ``write_filter_index`` now
  takes the folder's name when given none. An SVO download's index leaves
  out ``archived_bands``.
- A curve written from an SVO record labels only what the record states. An
  SVO filter-only curve (``<band>_filter``, ``<band>_fil``) whose components
  string names more than the filter, such as ``LSST/LSST.g_filter`` listed as
  ‘Filter + Instrument + Atmosphere’, gets no ``Components`` label. Before,
  it got the total band's label. The LSST and SVO-published builders record a
  ``DetectorType`` that SVO does not give as ``assumed``. Before, they
  recorded it as ``svo``.
- An NJM download with a wavelength range no longer first asks NJM for a
  server-side cut, which it never made; the spectra are trimmed after
  download, as before.
- **A component fetch from NJM keeps the installed set's own records.** It
  saved NJM's ``manifest.json`` over the installed one, so a user's detector
  correction was undone (products composed afterwards, e.g. after a
  ``Filters.compose`` of a recipe NJM cannot build, took the old type while
  the curves kept the new one) and the ``archived_bands`` record of copies
  kept beside the set was lost. NJM's manifest now replaces the installed one
  except for the bands whose ``DetectorTypeSource`` is ``user`` (while the
  curve still says so) and the archived copies of bands NJM does not list.
- **Converting a set's detector type is all or nothing.** One unreadable curve
  left the earlier curves converted and the rest not, with ``info.json`` and
  ``properties.json`` not updated, while the menu said "Not changed". Every
  curve is now read before any is written.
- **Running the same filter combine again adds no band twice.** In the
  default ``rename`` mode a file the previous run left counted as a name
  clash, so a rerun added ``SLOAN_SDSS_g`` beside ``g`` (and ``_2`` copies for
  inputs sharing band names). A file an earlier run left with the same samples
  is now the curve's own copy and is written again. A first run, name clashes
  included, is unchanged.
- The filter-combine wizard shows the folder it will write and prints the
  index file it wrote, named after the folder as MESA opens it. Before, with
  an absolute output and an instrument name typed, it named an index file
  that does not exist. ``sed-tools filters-combine --instrument`` is described
  as the output folder's name, which an absolute output path ignores.
- The README's MESA inlist example sets ``instrument`` and ``stellar_atm`` in
  ``&colors`` (it said ``&controls``) and points ``stellar_atm`` at a split
  grid's variant subfolder, as the download advises.
- Published curves fetched from SVO by an original-source builder
  (``ensure_published``) cite SVO's record at its own address in ``Sources``,
  whichever FPS endpoint ``SED_SVO_FPS_URL`` pointed at, so ``set_problems``
  recognises them as copies of SVO's record. Nothing changes with the default
  endpoint.
- **Band averages see the whole spectrum in the band.** Synthetic photometry
  (``band_average_flux_lambda``, ``band_average_flux_nu``, so
  ``EvaluatedSED.photometry`` and the flux-cube tool) and the Vega and Sun
  quantities of ``filter_properties`` interpolated the spectrum onto the
  filter curve's own samples, so a coarsely tabulated curve saw it at a few
  points: Generic/Johnson U (13 rows) was 0.19 mag off for a 3750 K star, and
  its Vega zero point 0.09 mag. They now integrate on the curve's samples and
  the spectrum's within the band (``sed_tools.photometry.on_band_grid``), as
  MESA does; Johnson U, B and V now agree with MESA to 0.006 mag. Curves
  sampled every 5 Å or finer change by less than 0.001 mag (99.9 % of NJM's).
  The detector weighting is unchanged. NJM's served ``properties.json``
  values follow this rule and the next (since 24 Nov 2026), and the one
  interpolation rule (Changed behaviour; since 25 Nov 2026).
- **One rule for every band quantity.** The pivot wavelength, and with it
  ``ZeroPointAB_flam``, ``ZeroPointVega_Jy``, ``ABminusVega`` and ``AfAv``,
  still integrated on the curve's own samples, while band averages used the
  combined grid above, so m_AB - m_Vega and f_nu / f_lambda disagreed by up
  to 0.18 mag on curves with long steps between samples (ESO/ESO/0539: one
  sample at 3000 A, one at 12000 A). Every band integral (band averages,
  zero points, pivot, mean, effective and photon wavelengths, the shares of a
  band beyond a grid, the coverage tolerance of composing, the display order)
  is now ``sed_tools.photometry.band_integral`` on ``band_grid``: the curve
  linear between its samples, a spectrum by the one interpolation rule
  (Changed behaviour), and the integral of their product exact for the curve
  (steps split to lambda/100, so the lambda^-2 of the pivot is exact to
  1e-9). ``band_average_flux_nu`` is the
  band-averaged f_lambda times pivot^2 / c for every spectrum. Over NJM's
  10,982 curves the pivot moves by less than 1e-4 mag (as the AB zero point)
  for 91.5 % and by more than 0.01 mag for 52; Vega zero points (f_lambda)
  move by at most 0.011 mag from the combined grid above. MESA's own
  compiled routines give the same Vega zero points to a median 2e-5 mag
  over 10,998 curves. SVO's pivots follow the trapezoid on the curve's own
  samples, and so differ on those 52 curves. The figures in this bullet and
  the one above were measured on 24 Nov 2026 with a spectrum linear between
  its samples, before the one interpolation rule; the pivot figures do not
  depend on the spectrum.
- **A split grid is checked by its variants.** NJM serves Kurucz2003all and
  Husfeld split. Its top-level ``flux_cube.bin`` copied the default variant's
  cube until 19 Nov 2026 and has been the all-axes cube since; NJM moves it to
  ``flux_cube_nd.bin`` in a separate step. The client compared NJM's top-level
  cube with every variant's rows, so
  ``SED.fetch("Kurucz2003all")`` rebuilt the grid on every call, and it passed
  Husfeld although its variant cubes had not been downloaded
  (``mesa_prepare`` then failed). ``variants_index.csv`` now decides, and the
  client downloads the variant folders (above).
- **Variants are told apart by value** (``0`` and ``0.0`` are one variant) and get
  folders of their own: an axis's values are written with two decimals, or as
  many more as keep them apart (0.001 and 0.004). Two variants used to share a
  folder, the second overwriting the first.
- **Every downloaded or rewritten spectrum is written whole or not at all**
  (``grids.spectrum_io.write_atomically``): SVO's and NJM's downloads, MSG's
  extraction and HDF5 download, MAST's spectra and the cleaner's rewrite. An
  MSG extraction stopped part way used to be reused as complete; a failed
  rewrite in the cleaner now leaves the file unchanged.
- ``scripts/audit_pipeline.py`` audits a split grid variant by variant; it
  read the removed ``fluxcube_library/`` layout and reported every such grid's
  ``flux_cube.bin`` missing.
- ``SED.fetch`` returns the grid with its model, so ``sed(teff, logg, [M/H])``
  works on what it returns. It had no model, for any grid.
- ``sed-tools densify`` and ``densify_grid`` write the dense cube completely
  or not at all. When an ML node failed, they stopped but left the
  part already written at the output, where MESA could read it. The cube is
  now built in a temporary folder beside the output and renamed into place
  only when complete; a file already at the output is left as it was.
- A variant column that mixes numbers and text (``0.5``, ``h-rich``), or that
  holds ``nan``, is a text axis of the all-axes cube. Before, it stopped the
  split after the variant cubes were written, or gave an axis ``[0, nan]`` on
  which nothing could be evaluated.
- A variant column name or text value over 32 bytes no longer stops the split
  at its last step.
- ``SED.fetch`` of an installed split grid no longer rewrites its all-axes
  cube on every call.
- The band sampling report (``sed-tools coverage --filters``) no longer lists
  a split grid's all-axes cube as one more cube.
- ``SpectralGrid.write()`` (``sed.grid.write()``) keeps the other columns of
  each spectrum's lookup row (``Spectrum.extra``: alpha, yhe, ...), so a split
  grid is written split, a folder per variant, instead of one cube averaging
  its variants. A parameter that is unknown for every spectrum (log g of a
  blackbody) is left out, so bbody and Husfeld can be written. Writing the
  spectra of one variant into a folder that holds a split makes that folder
  one grid (its lookup table and ``flux_cube.bin``, with
  ``variants_index.csv`` removed); the variant folders, ``flux_cube_nd.bin``
  and the other spectra stay beside it.
- A loaded ``SED`` reads its filter curves at each photometry call, so a curve
  edited on disk (``Filters.correct_detector_type``) is the one used; it kept
  the old curve before.
- ``SED.coverage`` and ``sed-tools coverage`` count the nodes of a grid
  without log g or [M/H] (bbody: 588 nodes, 100 % fill, not 0).
- The MESA inlist lines double an apostrophe in a path
  (``'/x/O''Brien/grid'``), as MESA's namelist reads it.
- A spectrum that ends inside a band stops there: the flux beyond its last
  sample is zero, not a line falling to zero over up to λ/100.
- ``Filters.search`` returns only the bands of each served set, so
  ``Filters.plot(Filters.search(...))`` no longer stops on a superseded copy
  NJM keeps beside a set (``JWST/NIRCam F200W_old``).
- The ``SED.fetch`` docstring described what a fetch from SVO left on disk
  (nothing cut, no flux cube); it now describes the behaviour under ‘Changed
  behaviour’ above (SVO cuts, and the grid's products are built).
- ``photometry()`` keeps apart bands of different sets that share a name:
  ``photometry("Johnson", "2MASS")`` gives ``Johnson/J`` and ``2MASS/J``,
  where 2MASS J silently replaced Johnson J before.
- ``sed-tools filters-detector`` and ``Filters.tag_detector_types`` take an
  installed set's name (``GAIA/GAIA``) under the filter root, as ``--correct``
  and ``--convert`` do; a target that does not exist is an error, not 0 files.
- ``sed-tools grids`` no longer rewrites an HDF5 bundle that holds every
  spectrum beside it.
- **ML output is never infinite.** A training grid with one value throughout
  an axis (log g and [M/H] of ``bbody``) stored a spread of 1e-8 for it, so
  any other value of that axis overflowed the prediction to ``inf``.
  ``sed-tools densify --ml-model`` and the completer wrote it and reported
  success. That axis is now ignored, also by models saved before this
  release, and ``SEDGenerator.generate`` and ``SEDCompleter.complete_sed``
  raise ``ValueError`` on flux that is not finite: ``densify`` stops, and
  ``extend_catalog`` lists the spectrum as failed and does not write it.
- **ML-extended spectra keep their parameters.** ``extend_catalog`` (menu 8,
  ``sed-tools ml_completer``) wrote its spectra without a header, so a later
  ``sed-tools rebuild`` set Teff, log g and [M/H] to nan and the grid lost its
  lookup table. Each written spectrum now carries the input's header, the
  lookup table's parameters and ``extended_by_ml``.
- ``sed-tools filters-inventory`` exits 0 when NJM is down and the other
  sources list every instrument, as the other commands do.
- **MAST (BOSZ) downloads run unattended.** The metallicity question came
  before any cut was known, so ``--meta`` did not stop it, and without a
  terminal the download failed and left an empty grid folder. It is now asked
  only at a terminal, and only when no [M/H] range is given.
- **A failed** ``filters-combine`` **writes nothing.** The output folder was
  made and curves copied before a name conflict or a missing input stopped
  it, leaving a set with no MESA index file. The set is now assembled beside
  the output and put in place only when complete; an existing set is left as
  it was.
- **Composing a recipe that only some bands have** (``SLOAN/SDSS`` as
  ``filter+optics+qe`` without ``--bands``) no longer downloads NJM's
  components again and re-runs the original-source builder on every call,
  and no longer says NJM lacks the components. The error names the bands
  that have the recipe, and the compose menu lists such a recipe with those
  bands.
- The double-count error names the band and the curve that already holds the
  part ("band g: the published curve already includes ['atmosphere']; adding
  am1.30.dat would count it twice").
- ``sed-tools import`` and the menu import print the MESA colors inlist path,
  as every other build does.
- ``sed-tools vega`` with NJM down and nothing cached names the Vega file
  (``vega/vega_flam.csv``), not ``index.json``.
- ``python -m sed_tools.cube.tool`` runs without a terminal when the cube and
  the star (``--teff``, ``--logg``, ``--metallicity``) are given: the distance,
  filter-system and photometric-system questions take their defaults.
  ``--model-dir`` selects the cube in that folder, and a folder of curves
  given with ``--filters`` is one filter system.
- An original-source builder's connection failure is reported in plain words,
  as NJM's are.
- ``scripts/audit_pipeline.py`` no longer fails an exact Planck grid: its
  expected blackbody flux is integrated on a logarithmic grid.
- ``scripts/bump_version.py`` replaces a ``Version X.Y.Z`` heading marked
  unreleased with the release heading, instead of adding a second one above
  it.
- MSG's grid index is read from its current address,
  ``https://madstar.richtownsend.dev/static.php?ref=msg-grids``; the old
  address only redirects there.
- MSG downloads take the newest version of each grid. MSG's index links a
  grid's old versions beside its current one, and the last link won, so
  seven grids came as an older version (CAP18 v1, Goettingen v2).
- A filter set that NJM's catalogue does not list (``UKIRT/UKIDSS``, say) is
  downloaded from SVO with no "NJM cannot provide" warning, ``Filters.plot``
  fetches it with no "NJM does not serve" warning, and the picker's summary,
  which already names SVO as its source, no longer adds "Licence: not known
  (NJM does not serve ...)". An NJM failure on a set NJM lists is still
  reported once.
- **A lookup table never holds a field MESA would split.** MESA splits each
  line of ``lookup_table.csv`` at every comma and knows no quotes. A comma in
  a spectrum header's value (``# comment = grid A, version 2``) was written
  inside double quotes, so MESA 26.4.1 read Teff 0 for every row and MESA
  25.12.1 stopped. In a column name and in a text value a comma is now
  written as a semicolon, a double quote as an apostrophe and a line break as
  a space, and nothing is quoted. A spectrum file whose name has one of these
  characters is refused with an error naming it. Tables without them are
  written as before. Every writer follows the one rule: a download, a
  rebuild and an import, and also ``combine``, the variant export of
  ``mesa_prepare``, the ML completer's extended grid and
  ``SpectralGrid.write``, which passed on a quoted value from a table that
  0.6.0 wrote or a user edited.
  ``combine`` names each copied spectrum after its grid's folder, and each
  variant folder of a split combination after the output folder: a folder
  whose name has one of these characters is refused before anything is built
  or written, with an error naming the folder to rename.
- ``sed-tools vega`` prints its ``vega_sed`` line as ``mesa-path`` prints its
  lines: the path absolute and an apostrophe doubled. A relative ``--out``
  gave a path MESA looked for under ``MESA_DIR``, and an apostrophe in the
  folder name stopped MESA's namelist read. ``sed-tools vega --json`` and
  ``Filters.fetch_vega`` give the same absolute path; they gave it as
  ``--out`` or ``out_dir`` did.
- A subcommand run with standard input closed (``sed-tools config <&-``)
  works again: it ended with ``AttributeError: 'NoneType' object has no
  attribute 'isatty'``. A closed standard input counts as no terminal, so a
  command that reaches a question stops with exit status 2.
- **Names NJM lists stay inside the folder they are saved in.** A grid's
  spectrum and auxiliary file names (from NJM's directory listing or its
  ``lookup_table.csv``), the variant folders of ``variants_index.csv``, the
  spectra linked into a variant's folder and a filter set's curve names were
  joined onto the local folder unchecked, so a name such as ``../x`` or an
  absolute path was written outside it. One rule now covers all of them, and
  the grid, facility, instrument and atmosphere site names a download uses as
  folders: an absolute name or one with a ``..`` is refused with a
  ``ValueError`` naming the entry and the listing, before anything is written,
  and so is a path separator where only a file or folder name belongs. Links
  are not followed, so a variant folder linked from another disk still works.
  A ``variants_index.csv`` from NJM refused so is renamed
  ``variants_index.csv.refused``; the next download fetches it again.
- A grid whose ``lookup_table.csv`` names spectra in a sub-folder
  (``sub/a.txt``) and which is split into variants now gets each spectrum
  linked in the same sub-folder of the variant's folder; the link failed with
  a warning.
- Two processes downloading the same file no longer share one temporary file:
  each write goes through its own ``<name>.<random>.part`` beside the file.
  Before, both used ``<name>.part`` and one could fail or corrupt the other.
- **A repeated wavelength keeps its order.** A curve file with a vertical
  edge (one wavelength twice) could be loaded with the two samples swapped,
  differently from one machine to another: the loader, the filter properties
  and the display colours now sort stably.
- ``normalize_sources`` keeps a URL whose path ends in ``x`` or ``and``; it
  took them for joining words and cut them off.
- **Header values keep every white-space and control character.** A
  non-breaking space, form feed, vertical tab, U+0085, U+2028 and the like
  are percent-escaped like a space; one ending a value was lost, and one
  inside a value split the column row for some readers.
- A curve file or spectrum that starts with a byte-order mark and has no
  column-name row no longer loses its first sample.
- A ``properties.json`` of another layout than NJM's beside a curve states no
  Vega zero point: Vega photometry raises the documented ``ValueError``, not
  ``KeyError``, ``TypeError`` or ``JSONDecodeError``. The message names both
  ways to give a Vega spectrum (``vega_spectrum=`` in Python, ``--vega-sed``
  on the command line).
- **Combining filter sets decides clashes on the band name MESA uses,** the
  file name up to its first dot: ``g.x.dat`` and ``g.y.dat`` were both kept,
  and MESA read both as band ``g``.
- ``combine_filter_sets`` raises ``ValueError`` again for an ``on_conflict``
  other than ``rename``, ``overwrite`` or ``error``, as 0.6.0 did.
- ``WavelengthUnit`` accepts the plural of every unit written out
  (``nanometers``, ``micrometres``), as it did ``angstroms`` and ``microns``.
- A filter curve with a wavelength of zero is refused with "A filter curve's
  wavelengths must be positive" (it ended in a numpy size error), and is not
  converted to photon counting (the conversion wrote ``nan``).
- A spectrum passed as arrays with its wavelengths decreasing or in no order
  is read in order of wavelength; its band flux was 0 and its magnitude
  ``inf``, with no error.
- ``sed-tools densify --ml-model`` no longer writes zero flux where the cube's
  wavelengths reach beyond the generator's 100 to 100,000 Å. Those
  wavelengths of each added Teff plane now hold the blackbody of that Teff,
  scaled to the generated spectrum. Before, MESA read no flux beyond 10 µm at
  the added planes and under half of it beside them.
- ``sed-tools densify`` on a cube with one Teff no longer stops with "zero-size
  array to reduction operation maximum".
- ``sed-tools combine --grids`` with a name that is not a local grid says so in
  one line; it ended in a ``KeyError`` traceback.
- **A flux unit stated in a spectrum's header is converted exactly, or the
  cleaning stops.** Units beside a quantity name that the reader did not know
  (``F_lambda (erg/s/cm2/nm)``, ``Fnu (mJy)``), units with a factor
  (``1e-17 erg/s/cm2/A``) and units per steradian were read as erg/s/cm²/Å,
  erg/s/cm²/Hz or Jansky, 10 to 1e26 times wrong before the bolometric check.
  Now:

  - erg/s/cm² and W/m² per Å, nm, µm or Hz, and Jy, are read with an SI
    prefix (``mJy``, ``uJy``, ``MJy``, ``mW``) or a leading factor
    (``1e-17``, ``10^-16``), written with ``/`` or with powers
    (``erg cm-2 s-1 A-1``, ``W m-2 um-1``);
  - a stated flux unit that cannot be converted (per steradian, per arcsec²,
    per pixel, photons, counts or magnitudes given as the flux's unit, a
    factor after the unit, two units that differ) stops
    the cleaning with an error that names the file and the text, and no file
    is changed. ``sed-tools import`` and ``SED.import_grid`` stop on it
    before any file is copied or moved, with ``--flux-unit`` or without, so
    no grid folder is left behind;
  - a header that states no flux unit is treated as before: the unit is asked
    for, or taken from ``--flux-unit``;
  - every header is read, and each spectrum is converted from the unit its
    own header states, so a folder that mixes stated units (``erg/s/cm2/A``
    in some files, ``1e-17 erg/s/cm2/A`` in others) gives the same, correct
    result on every run. ``--flux-unit`` applies only to the spectra that
    state none. A stated wavelength unit is taken per spectrum in the same
    way, and the sample that gives the units of spectra stating none, and
    the best guess a stop message names, is no longer drawn at random: it is
    evenly spaced through the sorted file names, the same on every run. The
    cleaning's progress line counts the units the converted spectra were
    read as, file by file, and how many headers state none.
- The ML completer works with scipy 1.14.0 and 1.14.1, the oldest scipy the
  ``[full]`` extra allows: it failed there with "simpson() takes 1 positional
  argument but 2 were given".
- ``sed-tools import --dry-run`` and ``SED.import_grid`` count a spectrum as
  readable by the parameters its grid has: Teff, and log g and [M/H] where
  any spectrum states them. A blackbody grid, whose spectra state Teff
  alone, was reported with ``n_parseable`` 0 although every spectrum imports.
- ``sed-tools mesa-path`` on a folder that does not exist says that it does
  not exist; it said the folder was neither a spectral grid nor a filter set.

Checks and guards
~~~~~~~~~~~~~~~~~
- ``sed-tools coverage --filters ...`` (and ``SED.coverage(filters=...)``)
  lists the bands a grid's wavelengths do not sample
  (``sed_tools.photometry.band_sampling``), and exits 1 if there are any. A
  band is *sampled* when two or more grid wavelengths lie where it transmits
  and at most 1 % of its weight lies beyond the grid or where
  lambda/delta-lambda < 16; otherwise a band average, MESA's or SED_Tools',
  is not determined by the grid. ATLAS9 (Kurucz, Kurucz2003all), for
  example, has no wavelengths between 10.02 and 20 µm, so in MESA MIRI
  F1130W–F1550C and F2550W come back as its ‘no data’ placeholder.
  Photometry and band averages are unchanged.
- Building a flux cube prints how many spectra had wavelengths off the
  cube's axis and so were interpolated onto it.
- ``python -m sed_tools.filters.label_check FILTERS_DIR [--against OLD_DIR]``
  checks the label rules every served filter tree must keep, and exits 1 on
  any problem:

  - detector types and their sources, and components and their sources
    (``ComponentsSource``), use SED_Tools' words;
  - components use known roles;
  - an SVO filter-only curve is labelled ``filter``;
  - a curve equal to a registered component carries that component's role;
  - ``Sources`` is written as below;
  - curves with the same samples (after peak normalisation, to float32
    precision) carry the same ``DetectorType`` across the whole tree. On NJM
    it finds 31 groups (68 curves) served with both tags, e.g. SDSS g as
    photon in ``SLOAN/SDSS`` and as energy in ``Misc/APASS``;
  - curves with the same samples say the same about what they include: where
    the strongest ``ComponentsSource`` among them gives one ``Components``, a
    curve with a weaker source gives it too, so APASS's copy of SDSS g cannot
    be ``filter (assumed)`` while SDSS's is ``filter+instrument+atmosphere
    (svo)``. When the strongest sources disagree, nothing is reported;
  - every curve declares its ``WavelengthUnit``, since a curve without one is
    read by a guess. On NJM's filters of 13 Nov 2026 this rule and the
    ``ComponentsSource`` words flagged 63 curves (29 under
    ``ComponentsSource=eso-original``, 34 without a unit); NJM's data were
    fixed before this release, and its tree now passes.

  With ``--against``, it also checks that a changed ``DetectorType`` rests on
  stronger evidence than the old one, or on ``user``. A rebuild then cannot
  undo a correction, nor follow SVO reclassifying a curve, without a report.
  Run against the shipped ``colors_data``, it catches TESS returning from
  MESA's hand-set ``photon`` to SVO's ``energy``. An ``--against`` tree that
  is not a directory stops it with a usage error (exit 2), as for
  ``FILTERS_DIR``.
- Every curve's ``Sources`` is written as one list of distinct references
  separated by ``" | "`` (``sed_tools.filters.curve_metadata.normalize_sources``),
  the form most served curves already had. An item that runs references
  together (two or more URLs outside its parentheses) is split, and an item
  that only credits a reference another item gives is dropped, such as the
  Internet Archive ingest's sentence crediting the record a Wayback URL
  already archives. Composed products list their components with ``" | "``;
  before, with ``"; "``.
- A filter set's folder holds one instrument's curves. An SVO download stops,
  before saving anything, when the folder already holds curves whose
  ``FilterID`` names another SVO instrument, or would receive the curves of
  two (SED_Tools 0.2.0 and earlier filed every Gaia release in ``GAIA/GAIA``).
  When NJM no longer lists a band of a set, a re-download keeps its installed
  curve beside the set under ``archived_bands`` instead of declaring it.
- A ``manifest.json`` that names another folder (the set was renamed or
  copied, e.g. ``SLOAN/SDSS`` to ``SLOAN/SDSS_E``) stops, with the fix, instead
  of describing the folder as the set it came from.
- ``sed_tools.filters.manifest.set_problems`` and ``check_sets`` say where a set
  folder's records disagree: no index named after the folder, an index and
  curves that differ, a manifest naming another set or declaring bands the
  index does not list, and, for a set whose source instruments are known
  (NJM's claims), a curve of another set's instrument or a copy of any other
  source's record (its ``Sources`` cite SVO, or it has none) unless the set is
  named after that source (``copied_from_source``): NJM's ingests had filed
  SVO's NOT/NOT filter list in NOT/ALFOSC. A publisher's curve may name an
  unclaimed source in its ``FilterID`` as a cross-reference. It also reports
  an index that lists a band its manifest archives (MESA would load the
  superseded copy) or lists a curve twice. NJM runs it on every refresh; on
  NJM's filters of 13 Nov 2026 it finds nothing in 809 sets.
- The bundled instrument catalogue (``sed_tools/instrument_catalogue.json``)
  is regenerated from NJM's index of 13 Nov 2026: 809 instruments in 221
  facilities, with the 16 folders NJM's misfiled curves moved to, KPNO/Mosaic's
  ``Us``, and NJM's removals (CFHT/WFC, BOK/90prime's copies of BOK/BASS's
  curves, Lick ``6570_70`` and the WIYN/Hydra and IRTF/NSFCam curves of other
  filters). 691 instruments now name their SVO equivalents (336 before), so
  they can be filled from SVO under NJM's band names while NJM is down.
- The label checker (``python -m sed_tools.filters.label_check``) reports a
  ``manifest.json`` that is not JSON, an unknown component key in it and a
  registered component file it cannot read as problems, one line each; it
  stopped with a traceback. ``set_problems`` reports a manifest whose
  ``archived_bands`` is a number.
- **Tests.** An ST magnitude is checked against its definition; the label
  checker's "neither energy nor photon" message, the ``--json`` output of
  ``filters``, ``filters-compose``, ``filters-combine``, ``filters-detector``,
  ``vega`` and ``import``, an all-axes cube written in several parts and the
  original-source builders' default detector type are asserted. The suite no
  longer depends on ``SED_DATA_DIR``, ``SED_STELLAR_DIR``, ``SED_FILTER_DIR``,
  ``FORCE_COLOR``, ``PYTHON_COLORS`` or ``COLUMNS``, and golden prints whether
  it compared byte for byte or with tolerance.

Packaging and scripts
~~~~~~~~~~~~~~~~~~~~~

- Installing sed-tools no longer pulls in astroquery and lxml (nor html5lib,
  keyring and pyvo); nothing imports them.
- The minimum versions of pandas, h5py and matplotlib are the first built
  for numpy 2: ``pandas>=2.2.2``, ``h5py>=3.11`` and ``matplotlib>=3.8.4``
  (they were 1.5, 3.10 and 3.7). An older copy already installed satisfied
  the old minimum and was kept beside ``numpy>=2.0``, and ``import
  sed_tools`` then failed with ``numpy.dtype size changed``. The suite
  passes on Python 3.10 at exactly these versions.
- The licence is declared in the SPDX form (``license = "MIT"``, with
  ``license-files``) in place of the deprecated licence classifier, so the
  build no longer warns. The metadata give ``License-Expression: MIT`` and
  the wheel and sdist still hold ``LICENSE``. Building needs setuptools
  77.0.1 or newer (it was 68), which ``pip install`` fetches by itself.
- Dependabot proposes a new minimum version only when the newest release
  falls outside the allowed range (``versioning-strategy:
  increase-if-necessary``).
- The sdist no longer includes ``tests/``, which could not run from it.
- The Las Cumbres builders' manifest note maps each filter code as
  ``U=bssl-ux-022.txt (band U)``.
- ``scripts/audit_pipeline.py`` runs every check on every grid (the
  ``grams_*`` and ``bbody`` grids were exempt by name) and uses the package's
  Planck function and flux cube layout.
- ``build(..., raw=...)`` for PANIC, INGRID, NSFCam and IO:O reads the saved
  research inventory from ``round3/ground-1`` and ``round3/ground-2``, the
  folders' new names.
- The API documentation has sections for ``sed_tools.filters.detector_edit``
  and ``sed_tools.filters.label_check``.
- ``sed_tools.ml.tuning`` imports optuna when the search runs, as the package
  imports its other optional packages, so every module imports without
  optuna. ``from sed_tools.ml.tuning import *`` no longer gives the name
  ``optuna``.
- The suite's packaging rows import every module of the package (they
  imported 51 of 90), and every builder row checks that each URL is
  downloaded once (PS1 was exempt by name).
- Golden runs in CI. On the environment the outputs were recorded
  on, every file still matches byte for byte. Elsewhere every file must match
  byte for byte except the flux cubes, interpolated spectra and band
  quantities whose last bits differ between platforms (``TOLERANT`` in
  ``tests/test_golden.py``): their numbers must agree to a relative 1e-9.
  Linux differs by at most 1.7e-14; the AB zero point read as 3630 Jy, a
  0.1 % error in ``ZeroPointAB_flam`` and a 3-axis cube with log g and [M/H]
  swapped each fail golden on Linux CI. ``public_interface`` (argparse help
  and signatures, which are Python's own text) runs only on the recorded
  Python version, 3.14, which CI now also tests (with 3.10 to 3.13).
- The suite runs every line of ``sed_tools/``, with rows added to
  the existing tables and no new test functions (1092 rows, from 987); six
  lines no input could reach are removed (an unreachable unit-guess branch,
  and guards for cases their callers already exclude); ``pyproject.toml`` holds the
  coverage.py settings, and coverage.py is not a dependency.
- CI enforces that rule: a ``coverage`` job installs ``.[full,ml-tune]``
  and fails below 100 % (``coverage report --fail-under=100``). Without
  optuna two rows skipped and 22 lines of ``sed_tools/ml/tuning.py`` were
  run by nothing, in CI or with the install line ``AGENTS.md`` and the
  developing page gave, which now includes ``ml-tune``. CI also tests
  Python 3.11 and 3.13.

Documentation
~~~~~~~~~~~~~

- **The eight notebooks run with NJM offline** (Niall, 15 Dec 2026). Every
  download asks NJM first and names no source, so the same cells take their
  spectra from SVO, their filter sets from SVO or the original sources and
  the Vega spectrum from its copy on GitHub when NJM does not answer. The
  cells that show what only NJM has (its list of grids, the filter catalogue
  search, descriptions, terms and citations) print one line saying NJM is
  needed and the notebook goes on. The grids are cut so that such a run asks
  SVO for 319 spectra, about 12 MB: ``bbody`` at Teff 5000–6500 K (31),
  ``Husfeld`` up to 60000 K at log g 5–5.5 (84) and ``Kurucz2003all`` at Teff
  4000–8000 K, log g 4–5 and [M/H] −0.5 to 0 (204, both alpha variants), where
  they were 588, 448 and 850 from NJM, about 150 MB. Notebook 07 trains on
  102 spectra, the completer for at most 800 epochs with another seed;
  notebook 08 gives ``Filters.fetch_vega()`` to its Vega magnitudes, which a
  set installed from SVO needs. ``docs/njm.md``, ``docs/grids.md``,
  ``docs/filters.md``, ``docs/python-api.md`` and ``docs/mesa.md`` describe
  the fallbacks above.
- ``docs/ml.md`` states the completer's measured accuracy for an input that
  fills its window (J, H and Ks off by a median of 0.36 mag with the default
  100 epochs, up to 2.3 mag for single stars), and its example trains for 200
  epochs instead of 50. Notebook 07 says its 35 % check covers only the three
  stars it prints.
- The README is short (about 150 lines: what SED_Tools does, getting
  started on the command line, in Python and in MESA, what it does, install
  options, a list of guides, citation and licence). The rest is in topic pages under ``docs/``:
  ``install``, ``quickstart``, ``grids``, ``filters``, ``photometry``,
  ``mesa``, ``ml``, ``cli``, ``python-api``, ``njm``, ``developing`` and
  ``citing``, with ``docs/README.md`` as their index. They are plain Markdown
  that a later Sphinx build with ``myst-parser`` can include unchanged. PyPI
  shows the short README and a ‘Documentation’ link to ``docs/``
  (``[project.urls]``).
- Corrected examples: paths use the default data directory
  (``~/.sed_tools/data/...``) instead of a relative ``data/...`` that did not
  exist; the batch example writes each spectrum with ``EvaluatedSED.save``
  (Added); the command-to-API table names commands
  that exist; the ``filters-combine --on-conflict error`` example combines
  sets without a shared band name; ``filters-detector`` is given a path;
  2MASS is no longer given as a photon-counting curve; the ``filters-info``
  sample and the header-row sample are current; ``load_vega`` and
  ``load_sun`` read files whose source is named; the MESA filter section says
  that history columns are named after the file stem; the MSG link is MSG's
  current address; the citation gives the concept DOI and the current version
  DOI instead of 0.4.1's.
- The MESA install step no longer copies a whole split grid into
  ``$MESA_DIR/data/colors_data/stellar_models/``, where it replaced MESA's own
  Kurucz2003all: paste the printed absolute lines, or export one variant with
  ``sed-tools mesa_prepare``.
- The 12 notebooks in ``jupyter_notebooks/`` are replaced by seven current
  ones: ``01_discovery_and_download`` (NJM optional),
  ``02_filters`` (search, properties, components, detector types,
  ``label_check``), ``03_photometry_and_zero_points`` (AB, ST and Vega;
  photon- vs energy-counting), ``04_grids_and_interpolation`` (split grids,
  the all-axes cube ``flux_cube_nd.bin`` and its extra-axis keywords),
  ``05_combine_coverage_densify``, ``06_mesa`` (inlist paths, ``mesa-path``,
  ``mesa_prepare``) and ``07_ml_generation_and_completion``. Each ends with
  its command-line equivalents. They use small grids (bbody, Husfeld, part of
  Kurucz2003all) and two filter sets, and check their physics with assertions.
- ``scripts/run_notebooks.py`` runs every notebook against the checkout in a
  scratch HOME and exits 1 if any cell fails: a manual check before a release
  (needs ``nbclient`` and ``ipykernel``, which are not dependencies).
- Two pages: ``pipelines`` (‘Synthetic photometry in pipelines’:
  ``photometry_table``, ``sed-tools photometry``, ``--json`` and exit codes)
  and ``ai-assistants`` (‘Using SED_Tools with AI assistants’: the skill
  and the files above), with the notebook
  ``08_pipeline_photometry`` (a table of stars to magnitudes, checked against
  the spectrum-by-spectrum route, NJM's offsets and the command line).
- The README opens with one sentence on what SED_Tools is for: stellar
  spectra, filter curves and synthetic photometry from one library, with
  consistent units, detector conventions and provenance, ready for pipelines
  and MESA.
- The MESA page gives the usable length of a ``stellar_atm`` path as 239
  characters, not 256: MESA appends ``/lookup_table.csv`` to it in a
  256-character variable (``lookup_file`` in ``colors_lib.f90``), so a longer
  path is cut short.
- Authorship: Niall J. Miller is the sole author of SED_Tools, with his ORCID
  (0000-0002-3780-0592) in ``CITATION.cff``; ``paper/paper.md`` no longer
  lists Meridith Joyce.
- The README, the pages under ``docs/`` and the notebooks' text are rewritten
  in the author's own voice for a tool: each page opens with what it is for
  and its most common use, lists are used where the content is a list, and
  repeated text is cut. Code, commands and numbers are unchanged.
- Corrected in that rewrite: the ``Filters`` table gives each method's
  argument order and which arguments are keyword-only, and names the two
  methods without ``filter_root``; interpolation is cubic Hermite on numeric
  axes and exact on a text axis; SkyCalc sites built by default are
  ``paranal`` and ``lasilla``; the completer predicts the whole spectrum from
  a window and fades into a blackbody only beyond the data; the test commands
  run from the top of the clone; ``Filters.fetch_vega`` returns the path
  (``sed-tools vega`` prints the ``vega_sed`` line); ``import`` and
  ``filters-compose`` also print the inlist lines; notebook 03 notes
  ``system="ST"`` and the folder labels of a shared band name.
- The ``sed_tools.filters.properties`` docstring says a reference spectrum is
  log-linear between its positive samples, as the code is.
- Corrected after the final review:

  - a table column or keyword ``alpha_fe`` finds the axis ``[alpha/Fe]``;
    ``alpha`` does not;
  - the skill and ``llms.txt`` install ``sed-tools>=0.7``, which the skill's
    calls need, and the skill's one-spectrum rows say that a split grid needs
    each extra axis by keyword;
  - every command runs without a terminal except the two ML menus, which
    stop with exit status 2, and the Command line page lists the commands
    that take ``--json``;
  - the ML, Command line and pipelines pages give the ML menus' models
    folder (``models`` in the grid folder, or ``--models-dir``) and say how
    to use models that 0.6.0 left in ``./models``;
  - the wrong detector weighting moves Gaia G by about 0.1 mag for a
    Sun-like star (0.035 mag is Vega's own spectrum in AB);
  - a download prints the first two and the last ``stellar_atm`` lines of
    four or more variants, and ``sed-tools mesa-path`` prints every line;
  - the MESA page gives the usable length of an ``instrument`` path: 255
    characters minus the longest curve file name;
  - ``SED.fetch`` raises on a split grid with an old top ``flux_cube.bin``;
  - the environment-variable table names the flux cube tool's three, and
    the Command line page's ``photometry`` example writes its ``stars.csv``;
  - the Python API page claims docstrings for ``SED``, ``Filters`` and
    their methods, and the skill says that ``filters-inventory`` lists
    instruments, not bands;
  - the citing page points to the README for the current version's DOI;
  - the pipelines, photometry and Python API pages say what a star beside a
    grid point with no spectrum gets (Changed behaviour), with exit status
    0 and whatever ``fill_gaps`` is;
  - the ML page says that the completer reads its input between 796 and
    12,563 Å and is unreliable for an input that leaves part of that window
    empty, and its example extends spectra that fill the window (700 Å to
    1.3 µm) instead of optical ones (3,000 to 10,000 Å);
  - the grids page says that ``densify --ml-model`` fills the cube's
    wavelengths beyond the generator's 100 to 100,000 Å with the scaled
    blackbody, and lists the flux units a header may state and those that
    stop the cleaning;
  - ``tests/golden/README.md`` says that CI runs Python 3.10 to 3.14;
  - notebook 07 says that a spectrum to be extended should cover the
    completer's whole input window, not 80 % of it.

Version 0.6.0 (November 2026)
-----------------------------

A filter set's ``DetectorType`` tag tells MESA how to read its curves. Changing
only the tag (what ``--detector-type`` on ``filters-compose`` does) leaves the
numbers in the other convention, so MESA reads a tilted curve: up to 20 % across
SDSS g and 0.04 mag in g for a 3500 K blackbody. 0.6.0 adds *convert*, which
rewrites the curve with the tag, and *correct*, for a set that was mislabelled.
Loaded with MESA's own ``load_filter``, a converted file reads identically to the
native one (to 4e-16); a relabelled one does not:

.. figure:: _static/detector_convert_check.png
   :width: 100%
   :alt: SDSS g and 2MASS J, native, converted and relabel-only, as MESA reads them

   SDSS g (photon to energy) and 2MASS J (energy to photon). Left: the files as
   stored. Middle: what MESA's detector-branch ``load_filter`` reads. Right: the
   shape difference from the native file, with blackbody AB magnitudes.


Correcting or converting a detector type
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``Filters.correct_detector_type(path, detector_type, bands=None,
  filter_root=None)`` relabels installed curves in place: a ``.dat`` file, a
  set or a product folder. The numbers are unchanged. The header gets
  ``DetectorTypeSource=user`` and ``DetectorTypeOriginal``, and the manifest
  records the correction for products composed later.
- ``Filters.convert_detector_type(path, detector_type, bands=None,
  filter_root=None)`` also converts the numbers: T_E(λ) = T_P(λ)·λ to energy
  counting, T_P(λ) = T_E(λ)/λ to photon counting, rescaled to the same peak,
  so MESA's photometry is unchanged. The header records
  ``DetectorTypeConversion=lambda`` (or ``1/lambda``; none after converting
  back). The manifest keeps the detector's type, and composition starts from
  a curve's unconverted numbers.
- Both update the ``info.json`` and ``properties.json`` saved beside the
  curves for the edited bands. A conversion keeps the instrument, so only the
  detector fields change. A correction recomputes every property in
  ``properties.json`` as NJM computes it, with NJM's Vega and Sun spectra
  (cached under ``<filter root>/../cache/njm/``); if NJM cannot be reached and
  they are not cached, the Vega- and Sun-based values are left unknown and
  the reason is printed.
- ``sed-tools filters-detector PATH --correct TYPE`` or ``--convert TYPE``
  (with ``--bands``) does the same from the command line.
- The interactive menu reports the detector type of each downloaded set and
  each new product ("This filter set is known to be used with
  photon-counting detectors (svo). Do you wish to edit/correct this?
  [y/N]"). The default is no; yes asks whether to correct or convert. This
  replaces the compose menu's "Detector convention [inherit], energy or
  photon" question. ``Filters.compose(detector_type=...)`` and
  ``filters-compose --detector-type`` still write a relabelled
  ``+detector_<type>`` product, as in 0.5.1; their help now says that they
  only relabel.
- New helpers: ``FilterCatalogue.spectrum(rel)``, the cached copy of a
  reference spectrum NJM serves, and
  ``sed_tools.filters.properties.properties_record(path, vega, sun)``, a
  curve's ``properties.json`` record as NJM computes it.

Changed
~~~~~~~

- **A flux cube build stops when the grid has no ``lookup_table.csv``**
  (``FileNotFoundError``), instead of using any other ``lookup_table*.csv``
  in the folder, such as a split grid's ``lookup_table_full.csv``, after a
  warning.
- **One rule finds a lookup table's Teff, logg and [M/H] columns
  everywhere**: ``find_teff_column``, ``find_logg_column`` and
  ``find_metallicity_column`` (exact names, any case, in a preferred order).
  The NJM grabber's parameter cuts, ``grid_coverage``, the grid combiner and
  ``mesa_prepare``'s variant table each had a rule of their own, so a table
  with e.g. ``T_eff``, ``[Fe/H]``, ``temperature`` or ``teff_err`` columns
  could be read differently by each.
- A ``ui.*`` setting in ``~/.sed_tools/config.toml`` other than ``auto``,
  ``always`` or ``never`` now stops with an error naming the setting and the
  three values; it was replaced by ``auto`` after a warning.
- A wavelength unit a filter curve or spectrum declares that SED_Tools does
  not know (e.g. ``WavelengthUnit=nm (air)``) now stops with an error naming
  it; it was guessed from the values after a warning.
- SkyCalc retries at one layer: an output that is not a FITS file reruns the
  model, up to ``SkyCalcClient(retries=4)`` times like any other failure,
  instead of also being polled 5 times within each attempt (at most 4
  downloads per request, not 20).

Fixed
~~~~~

- A curve row such as ``4500,abc`` put SVO matching and detector conversion out
  of step; it now stops with ``<file>, line N: expected two numbers``.
- A ``#`` line in NJM's index of a set (``#g_old.dat``) no longer becomes a
  band of the manifest an NJM download writes.
- **A spectrum named ``*.TXT`` was never cleaned,** yet it went into the
  lookup table, the HDF5 bundle and the flux cube in its original units
  (e.g. ``SED.import_grid('x.TXT')`` with wavelengths in nm). The cleaner
  now takes ``.txt`` in any case, as the lookup table, bundle and cube do.
- **python -m sed_tools.svo_regen_spectra_lookup** crashed on a grid split
  into subgrids (``FileNotFoundError`` for ``<stellar models>/<subgrid>/``):
  it looked for each subgrid at the top level. Each folder's table is now
  written in that folder, subgrids included.
- **A flux cube built from a lookup table whose file column has another
  name** (e.g. ``spectrum``; the first column is taken) came out as one
  subgrid per spectrum, because that column was read as a varying extra
  axis. It is now one cube.
- ``SED.query()`` described NJM's grids as from an "NJM pre-processed
  mirror". They are cleaned like any other source's; the description is now
  "NJM mirror".

Version 0.5.1 (November 2026)
-----------------------------

- Removed: ``AtmosphereGrid.files()`` (``sed_tools.filters.manifest``, also
  reached as ``sed_tools.filter_components.AtmosphereGrid``), new in 0.5.0.
  Nothing called it. The files a site lists are the ``file`` keys of its
  ``entries`` and ``unstated`` records.

Fixed
~~~~~

- **ML training crashed when the last training batch held one spectrum**
  ("Expected more than 1 value per channel when training"), e.g. the
  completer on a 42-spectrum grid at its default batch size of 32, or the
  generator on an 82-spectrum grid at 64. That one-spectrum batch is now
  left out of each epoch. Training that ran before is unchanged, and so are
  the models it makes.
- **python -m sed_tools.svo_regen_spectra_lookup --help** rewrote every
  ``lookup_table.csv`` under the stellar-models folder instead of printing
  help, because the command read no arguments. ``--help`` now prints its
  usage (naming that folder) and changes nothing, and an unknown argument is
  a usage error (exit 2). Run without arguments, it rewrites the tables as
  before.
- **The flux cube tool's stellar-radius prompt** (``python -m
  sed_tools.flux_cube_tool``, when scaling for distance) took a number typed
  without a unit as metres, so ``1.5`` meant 1.5 m, not 1.5 R☉. A bare number
  is now in R☉, as the prompt says; type ``m`` after it for metres.
  ``Rsun`` and ``m`` work as before, and so does the distance prompt.
- **python -m sed_tools.precompute_flux_cube** without ``--model_dir``
  listed each grid twice, as ``./data/stellar_models/<grid>`` and
  ``data/stellar_models/<grid>``. Each grid is now listed once, as
  ``data/stellar_models/<grid>``.
- **python -m sed_tools.svo_filter_grabber** took any argument but ``-h`` or
  ``--help`` as its base directory, so ``--bogus`` created a folder named
  ``--bogus`` and started browsing SVO. An unknown option is now a usage
  error (exit 2), and ``--help`` prints the usage. The first positional
  argument is still the base directory, and any after it are still ignored.
- **SED.model("Loose")** (``sed_tools.models.SED``) for a flux cube saved
  as ``Loose.bin`` directly in the model root named the model after the
  model root's folder (e.g. ``stellar_models``). It is now named ``Loose``,
  after the file. A ``flux_cube.bin`` is still named after its folder.
- **NJMFilterGrabber.discover_filters** gave band names as an instrument's
  index file lists them (``g.dat``, as in 0.4.1) but without ``.dat``
  (``g``) when NJM has no readable index file and the directory listing is
  used instead. Both now give ``g.dat``, and so do ``get_filter_info`` and
  the download error messages. Downloads are unchanged.
- **SVO grids found only by probing FIDs** (when neither SSAP nor the
  grid's index page lists its spectra) could miss spectra. Probing around
  each FID found started 12 FIDs away from it, so a short run of spectra
  beside it was never requested: FIDs 100-105 gave only 100. It now starts
  with the FIDs next to it and stops, as before, after 20 misses in a row.
  ``SVOSpectraGrabber.expand_window`` no longer has any effect.

Version 0.5.0 (November 2026)
-----------------------------

This release holds everything since 0.4.1, including the changes prepared for
0.4.2, which was not released. Several results change (see "Wrong results
fixed" and "Behaviour changes"), and some grids and flux cubes made with
earlier versions must be downloaded or built again (next section).

Download or build again
~~~~~~~~~~~~~~~~~~~~~~~

.. note::

   Cleaning skips spectra already marked ``units_standardized``, so cleaning
   an old download again repairs nothing. Download the raw files again, clean
   them with 0.5.0, then rebuild every flux cube, combined grid and densified
   cube made from them.

- NextGen grids from SVO cleaned with SED_Tools 0.2.0 to 0.4.1 (July to
  October 2026) hold fluxes about 100 times too large at Teff 5000 K and
  above (99.5 to 100.7 times a blackbody at their Teff over 5000-10000 K; the
  cooler spectra are right). The renormalisation that corrects them had not
  run since 0.2.0 (see "Wrong results fixed").
- Grids cleaned with the releases of April to June 2026, before 0.2.0, went
  through the first version of that renormalisation, which could also
  rescale correct spectra: hot stars over a wide wavelength range divided by
  3 to 13, and 3000-3500 K giants observed only in the optical multiplied by
  10 to 50. Download and clean those grids again too.
- MSG grids whose name ends in ``.``, ``h`` or ``5`` (every ``...-high``
  grid) were saved by every earlier release under a cut name, e.g.
  ``sg-OSTAR2002-hig``. 0.5.0 downloads such a grid again, into a folder with
  its full name. The old folder is not moved or deleted; if it holds a flux
  cube it is still listed as a local grid under the cut name, so remove it
  yourself. MSG no longer answers to the cut name.
- BOSZ grids (MAST) whose files carry their own wavelengths
  (``BOSZ-2024-rorig``), downloaded with earlier releases: the first spectrum
  of each download has only 51 rows. Cleaning does not repair it; download
  the grid again. Fixed-resolution BOSZ grids, read with MAST's separate
  wavelength files, were written in full. Cleaning a BOSZ grid now stops and
  asks for its flux unit (see "Flux units").
- Flux cubes made by the densifier (menu option 8 in earlier releases, 10 now, or
  ``grid_densifier.densify_grid``) with any earlier release are scrambled
  (see "Wrong results fixed"). Densify the source cube again.

Wrong results fixed
~~~~~~~~~~~~~~~~~~~

- **Densified flux cubes were scrambled.** ``grid_densifier`` read and wrote
  ``flux_cube.bin`` as ``(nt, nl, nm, nw)``, but the file, MESA and every
  other reader and writer (``precompute_flux_cube``, ``combine_stellar_atm``,
  ``FluxCube.from_file``) store it as ``(nw, nm, nl, nt)``, with Teff varying
  fastest. On a Kurucz test grid every node of the densified cube integrated
  to 64-89 times σT⁴, and the rows copied from the source differed from it.
  The densifier now uses the file's order: copied rows equal the source
  exactly and every node integrates to σT⁴ within 0.1 %.
- **The bolometric renormalisation had not run since 0.2.0.** It is the
  ``spectra_cleaner`` step that corrects SVO NextGen spectra at Teff ≥ 5000 K,
  whose fluxes are about 100 times too large. It referred to a constant that
  had been removed, and the resulting ``NameError`` was logged at debug level
  only. It runs again, with two changes from the original version: the
  blackbody is integrated on the spectrum's own wavelengths (the old
  2000-point linear grid missed a hot star's peak, so correct hot spectra
  were rescaled), and only spectra that are too bright are rescaled (the old
  version also rescaled spectra below 0.1 times the blackbody, which
  multiplied correct cool giants by 10 to 50). A spectrum with
  a Teff whose wavelengths hold at least 5 % of σT⁴ is divided by the ratio of
  its integrated flux to π·B_λ(Teff) integrated over the same wavelengths
  when that ratio is above 3. Its status is ``converted_renormed`` or
  ``recovered_renormed``; ``clean_model_dir`` counts it as converted or
  recovered, lists it with its factor in ``summary['renormed']`` and logs one
  warning. (The ``_renormed`` suffix handling described under 0.1.0 was never
  committed: the releases before 0.2.0 counted such files as errors, although
  they were written renormalised.) The step is not
  specific to NextGen; of the grids checked (NextGen, NextGen2, BT-Settl,
  BT-NextGen, BT-Cond, Cond00, Dusty00, TLUSTY, Kurucz, HRES) only NextGen at
  5000-10000 K is rescaled.
- **The ML completer's** ``extend_catalog`` (also ``api.MLCompleter.extend``
  and the completer menu) read ``lookup_table.csv`` with ``comment='#'``,
  which drops the ``#file_name,teff,...`` header SED_Tools writes. The first
  spectrum became the header and was lost, and every other spectrum was
  extended as Teff 5000 K, log g 4.5, [M/H] 0. The header is now read, and
  each spectrum is extended with its own Teff, log g and [M/H]. The ML menus
  counted one spectrum too few for the same reason; they count every row.
- **MAST (BOSZ) downloads were cut short.** When a grid's files carry their
  own wavelengths (``rorig``), the first spectrum of the download was
  written from the 51 rows read to detect them; with two-column wavelength
  and flux files every later file was cut to 51 rows too, with its wavelength
  column written as flux. Every file is now read in full. ``lookup_table.csv`` was parsed from the written file names,
  in which ``+`` becomes ``_``, so a row whose name had a ``+`` held only the
  file name; the parameters now come from the original BOSZ names. (Through
  ``sed-tools grids`` the table was complete, because cleaning rebuilds it
  from the spectrum headers.)
- **MSG grid names lost their last characters.** ``rstrip(".h5")`` removes
  any trailing ``.``, ``h`` and ``5``, so ``sg-OSTAR2002-high.h5`` was listed
  as ``sg-OSTAR2002-hig`` and saved in a folder of that name. Only the
  ``.h5`` suffix is removed now.
- **A bound of 0 was ignored** by ``SED.query`` and ``SED.fetch``: when every
  bound given was 0 or 0.0 no parameter filter was applied, so
  ``SED.query(metallicity_max=0.0)`` listed metal-rich grids and
  ``SED.fetch(..., logg_min=0)`` kept spectra with negative log g. Every bound
  given is now applied.
- **photometry(("V", path))** unpacked the tuple into two filters, ``"V"``
  and ``path``. A lone two-item tuple is now one ``(name, path)`` filter when
  its second item is a path object or a string naming an existing file;
  ``("V", "B")`` is still two filter names.
- **ML on Apple silicon** crashed: every training, ``complete_sed`` and
  ``generate`` raised "Tensor for argument weight is on cpu but expected on
  mps". The networks now use the device their inputs use
  (``ml_utils.get_device()``: CUDA, else MPS, else the CPU).
- **sed-tools ml_generator --auto** trained on scrambled data (its dataset
  read ``flux_cube.bin`` in the wrong axis order, mixing stars and
  wavelengths), needed the undeclared ``optuna``, and saved models that
  ``SEDGenerator`` and ``api.MLGenerator`` could not load. It now tunes
  ``SEDGenerator`` itself (each trial trains for 10 epochs on its own training
  data) and trains the best parameters with ``SEDGenerator.train``, which
  writes ``model.pt`` and ``config.json`` in the usual format. ``optuna`` is
  the optional extra ``ml-tune``.

Other results that change:

- Headers declaring W/m²/nm or W/m²/µm were converted with the W/m²/Å factor,
  so those fluxes came out 10 and 10⁴ times too bright. The new unit names
  ``flam_si_nm`` (factor 1e2) and ``flam_si_um`` (0.1) carry the right
  factors.
- Some flux-unit headers were read as the wrong unit, with no error: text
  such as "low mass" matched the SI unit (×1e3), ``erg/s/cm2/arcsec2``
  matched erg/s/cm²/Å, ``F_nu (Jy)`` was read as cgs F_ν (wrong by 1e23) and
  ``Flambda (W/m2/um)`` as erg/s/cm²/Å. Units are now matched before the bare
  quantity names, and a unit must not run into other letters.
- The ML completer's extend step (``complete_sed``) resampled the SED onto
  1,000 log-spaced points inside the requested range, replacing its own
  samples and dropping everything outside (a 147 Å - 1.6e6 Å Kurucz spectrum
  came back as 100 Å - 1e5 Å). It now returns the SED's samples unchanged and
  adds only the points beyond its ends; their values are as before.
- ``sed-tools combine --non-interactive`` (and "all" in the combine menu)
  folded the previous ``combined_models`` back in, so a second run combined
  each spectrum twice.
- ``regenerate_lookup_table`` gave a parameter no spectrum states (log g and
  [M/H] of a blackbody grid) a column of ``nan``, from which
  ``precompute_flux_cube`` built an all-zero cube with NaN axes and reported
  success.
- ``sed-tools mesa_prepare`` could not list or export the variants that
  ``sed-tools rebuild`` writes: it looked only in ``fluxcube_library/``,
  which nothing writes any more, and stopped with "No flux_cube.bin found".
- ``sed-tools densify`` always failed with ``TypeError``.
- ``sed-tools rebuild`` split a combined or ML-extended grid into one
  "variant" per spectrum, with no flux cube for the grid; it builds one cube.
- ``MLGenerator.generate_with_outputs`` wrote to ``./output/SED`` instead of
  the documented ``<model>/SED``.

Flux units
~~~~~~~~~~

- Cleaning stops and asks when spectra do not declare their flux unit.
  0.4.1 guessed the unit from the size of the values, assuming flux received
  at Earth, and converted silently: a surface-flux grid was read as Jansky,
  and a 3500 K π·B_λ spectrum came out scaled by 3e-13 to 3e-12 and tilted 11
  times over 3000-10000 Å. A grid's flux unit counts as declared when every
  sampled spectrum not yet standardised declares it in its header. Grids
  whose headers declare their units (SVO, MSG) and standardised grids (NJM)
  clean exactly as before.
- Python: ``clean_model_dir``, ``SED.fetch`` and ``SED.import_grid`` take
  ``flux_unit=``, the unit of spectra that do not declare one: ``flam``
  (erg/s/cm²/Å), ``fnu`` (erg/s/cm²/Hz), ``fnu_jy`` (Jansky), ``flam_si``
  (W/m²/Å), ``flam_si_nm`` (W/m²/nm), ``flam_si_um`` (W/m²/µm) or
  ``normalized`` (left as it is). With none given and none declared, they
  raise ``ValueError`` before any file is changed, naming the grid, the best
  guess and how to pass a unit; ``import_grid`` checks before copying or
  moving files. An unknown name raises ``ValueError`` too.
  ``spectra_cleaner`` adds ``FLUX_UNITS``, ``FLUX_GUESS_WHY``,
  ``undeclared_flux_unit`` and ``check_flux_unit``.
- Command line: ``--flux-unit`` on ``grids`` (``spectra``), ``rebuild`` and
  ``import`` gives the unit of spectra that do not declare one; spectra that
  declare theirs keep it. Without it, in a terminal, sed-tools asks once per
  grid, listing the accepted units and the best guess. A unit name must be
  typed: Enter does not take the guess, and ``n`` leaves the grid uncleaned,
  reported as failed. Without a terminal the grid fails with a message naming
  ``--flux-unit``. ``import --dry-run`` reports whether the unit is declared.
- BOSZ 2024 files hold the Eddington flux H_λ in erg/s/cm²/Å, and the surface
  flux is F_λ = 4πH_λ (MAST BOSZ README; Mészáros et al. 2024, eq. 2).
  SED_Tools has no unit for H_λ, so the MAST writer declares none and
  cleaning a BOSZ grid stops and asks. None of the accepted names is right
  for it: ``flam`` and ``normalized`` keep the shape but leave the flux 4π
  too low.

Filters from their original sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- 37 more instruments can be rebuilt from their teams' original files when
  the NJM mirror is unavailable (``component_sources`` modules ``surveys``,
  ``space``, ``observatories`` and ``standards``, registered in
  ``catalog.BUILDERS_FOR``): ATLAS, PAN-STARRS, OGLE-IV, UKIRT/WFCAM, LCO,
  Gaia DR2, Herschel, Hipparcos/Tycho, IRAS, MSX, Planck, Spitzer, XMM-OM,
  FORS1/2, OmegaCAM, Keck NIRC2/LRIS/MOSFIRE/DEIMOS, KPNO Mosaic, Magellan
  FourStar/MegaCam, NOT/ALFOSC, Subaru Suprime-Cam/FOCAS, WIYN/ODI and the
  Bessell, MKO and USNO standard systems. ``FilterLibrary.published`` tries
  an installed copy, NJM, then these builders, then SVO. Keck spreadsheets
  need ``xlrd`` (``full`` extra).
- Paranal/NACO bands are published as ``IB_2p00`` etc. instead of
  ``IB_2.00``, matching the NJM mirror: MESA names history columns by the
  text before the first dot.
- New component builders (``sed-tools filters-build-components <source>``),
  each writing the factors the team publishes:

  - ``euclid``: Euclid NISP Y, J, H from ESA's NISP-PHOTO-PASSBANDS V1.0
    (filter, telescope × NISP optics, QE). ESA's T_TOTAL is written as the
    published Y, J and H where none is installed; NJM keeps SVO's earlier
    copies as ``Y_svo``, ``J_svo``, ``H_svo``.
  - ``roman``: Roman WFI, the mean measured QE of the 18 detectors as a
    shared ``qe`` component.
  - ``cfht``: CFHT MegaPrime and MegaCam, each band's own filter scan (the
    2002, 2007 and 2014-2015 filters kept apart), primary mirror × corrector
    and window, and CFHT's simulated E2V CCD42-90 QE. They reproduce SVO's
    MegaPrime totals to 0.005 mag.
  - ``eris``: ERIS/NIX, the AO dichroic × the band's default NIX camera.
  - ``twomass``: 2MASS filter, per-band optics and NICMOS3 QE from the
    Explanatory Supplement III.1.b1. With its PLEXUS atmosphere they
    reproduce the Cohen et al. relative spectral responses to 0.006 mag.
  - ``swift``: Swift/UVOT from the HEASARC CALDB: the current ARFs as the
    published curves, and ``ftrans`` and the mirror and instrumental
    effective areas (divided by the primary mirror's 659 cm² geometric area)
    as components. The sensitivity-loss correction is recorded in the notes,
    not applied. Files are tried on HEASARC, then its AWS Open Data mirror;
    once the mirror has served a file, the rest of the build asks it first.
  - ``csp``: LCO/CSP from the CSP filter package (final passbands at airmass
    1.2, with the three V and two J filters as separate bands, plus the
    optical scans and telescope and camera curves), and LCO/CSP2 (totals
    only).
  - ``cassini``: Cassini ISS NAC and WAC, the PDS system transmission as the
    published curve where none is installed, with the CCD QE, the optics and
    derived filter pairs as components; SVO's copies (``<band>_svo``) are left
    out of the manifest.
  - ``legacy_surveys``: BOK/BASS (filter+qe and qe) and KPNO/MzLS (the
    corrected z curve with the filter).
  - ``gmos``: Gemini GMOS-N and GMOS-S, the detector QE by epoch, with no
    default.
  - ``sdss``: SLOAN/SDSS, the response without atmosphere from Gunn's 2001
    ``filter_curves.fits`` as the default ``filter+optics+qe`` composite, and
    the Doi et al. (2010) responses of the six camera columns as variants.
    SVO's primed filters (USNO 40-inch, in air) are no longer taken as the
    2.5 m camera's filters.
  - ``argus``: Argus/DR280, bands beta and rho with separate filter, optics
    and QE (the IMX455 QE standing in for the deployed IMX461); filter
    variants ``production`` (default) and ``addem``. Inputs are pinned by
    SHA-256; the non-public ones are read from the raw directory, and
    without them the builder says to install the instrument from NJM.
    It makes only the components: the published curves come from NJM.
    Argus/System, the earlier curves, is no longer in the bundled
    catalogue or the component registry, as NJM withdraws it;
    ``filters-build-components argus`` still builds its components as in
    0.4.1.

- Rubin/LSST is split by release: ``LSST/LSST`` takes its components from
  release 1.5, which its SVO curves equal, and release 1.9 is
  ``LSST/LSSTv19``, published from the v1.9.2 totals.
- ZTF's QE has variants: the multi-layer QE is the default (it reproduces
  SVO's g, r and i); the single-layer QE and their mean are variants. Subaru
  HSC's r and i components are the r2 and i2 filters its published curves
  use, with the first r and i as a variant; HSC's user filters are published
  as filter-only bands.
- HST: ACS/SBC's time-dependent sensitivity is pinned to release 004
  (2021-04-25), which reproduces the published SBC curves; negative noise in
  throughput tables is set to 0; manifests say how far composed products
  extend beyond the published curves. JWST uses Pandeia reference data
  2026.7 (21.6 MB without the PSFs), checked against STScI's SHA-1, and is no
  longer marked as a large download.
- DECam's instrument-only quotients above 1 are kept unclipped and recorded
  in the manifest notes.
- Band components cite their own source file, and repeated wavelengths in
  source tables are averaged instead of picked by sort order.

Component variants, team atmospheres and SkyCalc
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Component variants: a manifest can list alternative curves for a
  component (a QE per detector coating or epoch, a filter generation,
  per-CCD responses). The default stays in ``components``; a variant is used
  only when selected in Python (``Filters.fetch(..., variants={"qe":
  "single_layer"})``, ``Filters.compose``), and its name becomes part of the
  product's directory name (``filter+qe+qe_single_layer``). NJM downloads
  fetch the variant files too. ``filters-info`` lists the variants, default
  first, as "Variants (API only)"; the command line does not select them.
- Team atmospheres are registered as named sites: ``haleakala_ps1`` (PS1),
  ``paranal_vircam`` (VISTA, ESO's model), ``hopkins_2mass`` and
  ``ctio_2mass`` (2MASS PLEXUS), ``apo_sdss`` (SDSS DR7), ``lco_csp`` (CSP),
  ``kpno_bass`` (BASS), ``maunakea_gemini`` and ``cpachon_gemini`` (Gemini
  ATRAN) and ``maunakea_hsc`` (HSC). Each site's manifest records its kind
  (``team`` or ``derived``), model, model version, parameters, citation and
  usage terms; the new fields are written only when set.
  ``filters-build-components --archive DIR`` keeps every raw download of the
  ``skycalc`` and ``team_atmospheres`` builders with its URL, time and
  SHA-256.
- An instrument may use further sites at its own location (the manifest's
  ``atmosphere_sites``, or the registry in ``facility_sites``), chosen by
  name: ``--atmosphere-site`` on the command line.
- Atmospheres whose source states no airmass (2MASS's PLEXUS models) are kept
  as published and selected with ``airmass=None`` or ``--airmass unstated``.
- A site may set ``coverage_tolerance`` next to ``outside_range="error"``:
  composition is refused only when more than that fraction of a band's
  throughput lies beyond the atmosphere's table. The team sites use 0.1 %, so
  VISTA's ESO atmosphere composes Y, J, H and Ks and refuses Z.
- SkyCalc grids are labelled ``derived``. The SkyCalc client falls back to
  ESO's web form when the API host does not answer (the API connect timeout
  is now 10 s instead of 600 s), checks the inputs SkyCalc echoes, and
  records the SkyCalc version. A resumed grid build keeps the grid's recorded
  settings when it has nothing to fetch, refuses to add points made with
  other settings, and checks the SkyCalc version before writing a new point.
- ``Filters.atmospheres()`` lists the atmosphere sites with the airmasses
  and PWVs each one has. (The ``filters-atmospheres`` command and menu entry
  added during this release cycle were removed before release.)

SVO fails fast
~~~~~~~~~~~~~~

- SVO Filter Profile Service requests use a 10 s connect timeout (read
  timeouts unchanged), so an unreachable SVO host is reported within seconds
  instead of after 120-300 s per request. The first connection failure raises
  ``filter_metadata.SVOUnreachableError`` with the URL tried and the
  alternatives (the NJM mirror, the original-source builders); later requests
  from the same client and the rest of an SVO download stop at once.
- The FPS endpoint can be overridden with ``SED_SVO_FPS_URL`` (default
  ``https://svo2.cab.inta-csic.es/theory/fps/fps.php``); the browse index is
  taken from the same location.
- An SVO that cannot be connected to, or does not answer its browse index in
  time, is not asked for its browse index again for five minutes by anything
  in the process, as for NJM: the facility list and each instrument list
  after it fail at once with the same error, which the pickers print once.
- Spectral grid discovery (``grids``, ``SED.query``) asks the SVO and MSG
  grid indexes once, with a 5 s connect and 10 s read timeout, instead of
  retrying for up to 200 s; a failure is one line ("did not answer within
  5+10 s", "answered HTTP 403"). NJM's spectra client does not ask a mirror
  NJM's filter client found down in the same process.

Filter properties and colours
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Add ``sed_tools.filter_properties`` to compute the characteristics the SVO
  Filter Profile Service lists for a curve:

  - mean, pivot, peak, central, minimum and maximum wavelengths;
  - FWHM and effective width;
  - Vega-weighted effective and photon wavelengths;
  - Vega, AB and ST zero points, in f_lambda and Jy;
  - AB-Vega and ST-Vega magnitude offsets;
  - ``Fsun``, the Sun's band-averaged f_lambda at 1 AU, from a supplied solar
    spectrum (``load_sun()``);
  - ``AfAv``, A(lambda)/A(V) at the pivot wavelength from the Fitzpatrick
    (1999, PASP 111, 63) law with R_V = 3.1.

  The pivot, zero points and ``Fsun`` share the detector-aware weights of
  SED_Tools photometry. ``curve_properties()`` and ``instrument_properties()``
  read filter files with their metadata. The NJM mirror serves the values
  precomputed in each instrument's ``properties.json``.
- ``AfAv`` is evaluated by ``dust_extinction`` (Gordon 2024, JOSS 9, 7023), a
  new optional dependency: ``pip install "sed-tools[extinction]"`` (also in
  ``full``). Without it ``AfAv`` is ``None``, with a warning. It is also
  ``None`` outside the range the package defines for the law (1000 Angstrom to
  3.33 micron); the law is not extrapolated.
- Add ``sed_tools.filter_colors`` to give each band a plotting colour from its
  curve. Mostly-visible bands get their true colour (CIE 1931 2-degree observer
  and illuminant D65, from the CIE's published tables, now shipped in
  ``sed_tools/cie``). Ultraviolet and infrared bands get false colours in
  wavelength order.

NJM catalogue: search, descriptions and citations without SVO
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Add ``Filters.search()`` to find bands in NJM's catalogue by facility, instrument or band name, by wavelength (bands
  covering a wavelength or overlapping a range), by pivot or FWHM range, by
  detector type, or by any column of ``properties.json``. The result is a
  pandas DataFrame with one row per band. Names are matched in
  ``index.json`` first, so ``properties.json`` is fetched only for
  instruments that can still match, at most six requests at a time.
  Instruments NJM serves no ``properties.json`` for are listed in
  ``attrs["gaps"]``, apart from fetch failures in ``attrs["errors"]``.
- Add ``Filters.properties()`` and ``Filters.info()`` for an instrument's
  ``properties.json`` and ``info.json``. Files are cached in
  ``cache/njm/`` beside the filter root and revalidated by ETag when
  ``index.json`` changes; cached copies are used when the mirror is
  unreachable or with ``offline=True``.
- ``sed-tools filters-info`` also prints the instrument's description,
  licence and a per-band table of pivot, FWHM, detector type and photometric
  system; ``--json`` adds them under ``catalogue``.
- Add ``Filters.citations()`` and ``Filters.cite()`` to list the references (with BibTeX), the providers'
  acknowledgement texts and the licences for chosen instruments or bands, or
  for everything installed. References are merged across instruments by work.
  Entries with no BibTeX on NJM are given as ``%`` comments rather than
  invented.
- Add ``Filters.plot()`` (``sed_tools.filter_plot``) to draw an
  instrument's or a selection's curves in their ``filter_colors`` colours,
  optionally normalised and with NJM's Vega spectrum overlaid.
- NJM downloads keep ``properties.json`` and ``info.json`` beside the curves
  they describe. The MESA index file still lists only the curves.
- The NJM availability check no longer reports the mirror as down during
  NJM's temporary 403 block on a burst of requests from one address (or a
  429/5xx). It confirms by fetching ``index.json`` with the usual retries,
  which wait out the block (up to about a minute). No answer, or a 404, still
  means the mirror is down. ``Filters.fetch()`` therefore keeps using NJM
  instead of falling back to SVO, and the catalogue keeps working.

Detector-type precedence
~~~~~~~~~~~~~~~~~~~~~~~~

- ``DetectorTypeSource`` values now have an order of precedence, strongest
  evidence first: ``original`` > ``inferred`` > ``svo`` > ``svo-curve-match``
  > ``assumed`` (``filter_metadata.DETECTOR_SOURCE_PRECEDENCE``).
  ``sed-tools filters-detector`` and ``Filters.tag_detector_types()`` replace
  an existing type only with a resolution of equal or higher precedence, with
  or without ``--force``. Previously ``--force`` replaced a type stated by the
  curve's publisher (``original``) or established from documented facts
  (``inferred``) with SVO's label. For example, Generic/Bessell B (Bessell &
  Murphy 2012 photon-counting passband, ``FilterID=Generic/Bessell.B``) would
  have taken SVO's ``energy``. A weaker resolution is now reported and not
  written: the command lists each kept file with SVO's answer and the
  reason, and the returned rows carry ``kept``, ``resolved_type`` and
  ``resolved_source``. ``user``, ``composed`` and ``component`` types are
  never replaced.
- Default runs re-resolve the same files as before. The one difference: an
  ``original`` or ``inferred`` tag (or a ``user``, ``composed`` or
  ``component`` one) with a ``FilterID`` but no ``WavelengthUnit`` or
  ``Components`` is now left as it is instead of taking SVO's type and
  fields.
- Documented ``original`` and ``inferred``, and corrected the description of
  ``assumed``: it marks an unverified type, which is ``energy`` only for files
  that had none (the original-source builders write the convention set for
  the instrument, ``photon`` by default).
- Argus/System and Argus/DR280 are labelled ``DetectorType=energy`` with
  ``DetectorTypeSource=user``, as the Argus team states. A band whose manifest
  records a ``user`` detector type keeps it in every composed product, with
  or without the QE.

Filter pickers, instrument names and NJM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- NJM is optional. Facility and instrument names, descriptions and NJM's
  map of SVO instruments to its own come from a catalogue bundled with the
  package (``sed_tools/instrument_catalogue.json``, regenerated by
  ``scripts/make_instrument_catalogue.py``), which a reachable NJM extends.
  Without NJM the other sources are listed, named and described as when it
  is reachable.
- ``FilterLibrary.published`` (``Filters.fetch``, ``Filters.compose``) tries,
  in order, an installed complete copy, NJM, the instrument's original-source
  builder and SVO. NJM and the builder are asked under their own spelling of
  the name, matched ignoring case and punctuation (``CTIO/S-PLUS`` is NJM's
  ``CTIO/S_PLUS``). Each source that cannot give a complete set is reported
  with a warning naming the next one tried (an unreachable NJM by its one
  outage warning); when none can, ``ComponentError`` carries every source's
  reason.
- NJM requests use a 5 s connect timeout. A mirror that stops answering is
  not asked again for five minutes by anything in the process, with one
  warning naming the sources used instead (installed copies, the
  original-source builders and SVO).
- NJM is now reached at ``https://data.nialljmiller.com/sed_tools``, served
  through Cloudflare. ``nillmill.ddns.net`` serves the same files and keeps
  working for earlier releases; files over 100 MB still come from it by
  redirect.
- NJM's instruments are read from its ``index.json``; its directory listing
  is a last resort, keeps directories only, and is announced.
- Picker entries from ``FilterLibrary.facilities()`` and ``instruments()``
  gain ``description`` and ``fetch_key``. Labels and fetch keys use NJM's
  spelling, else the original builder's, else the installed directory's,
  else SVO's instrument name, never the text of SVO's link, which can be a
  filter ID (0.4.1 showed labels such as ``Swift/UVOT.UVW2_f``). ``key``
  equals ``fetch_key``.
- An SVO instrument that NJM lists as the same product (``svo_instruments``
  in ``index.json``) is shown once, under NJM's name and description, whether
  or not NJM is reachable: with NJM down, SVO's GAIA2, GAIA2r and GAIA3 are
  listed as DR2, DR2r and GAIA, and Euclid's NISP0 is part of NISP. An entry
  only SVO lists takes NJM's name and description from the bundled catalogue
  only when NJM says it is the same product.
- Builders that make only an instrument's separate components (30 of 83,
  e.g. 2MASS, HST, JWST, Euclid/NISP) are no longer listed (``sources``,
  the pickers) as a source of its curves.
- With NJM down, a product of NJM's is filled from the SVO instruments that
  hold its bands, under NJM's facility, instrument and band names
  (``Filters.fetch("GAIA", "GAIA")`` installs SVO's GAIA/GAIA3 curves in
  ``GAIA/GAIA``; SVO's ``GAIA/GAIA2.Gbp`` becomes ``GAIA/DR2/BP.dat``). Each
  curve's header names the SVO filter it came from. The bundled catalogue
  records each instrument's bands and which SVO filter holds which band.
- An instrument installed under another spelling (``Gemini/GMOS-N``, or
  ``PLANCK/HFI`` from 0.4.1 on a case-sensitive disk) is used, or completed,
  in that folder; no second copy is made beside it.
- ``Filters.info`` and ``Filters.properties`` list the superseded copies NJM
  keeps beside a set (``BP_svo``) under ``archived_bands``, not ``bands``;
  ``filters-info`` no longer shows them as bands. ``Filters.cite`` prints
  each title on one line and a reference known only by its address as the
  address.
- The pickers keep 0.4.1's numbered columns of names, but show the longest
  names in full (0.4.1 cut every label to 2 characters fewer than the
  longest, so with SVO down GAIA's instruments showed as ``DR2 DR2 GAI
  GAI``); a name is cut with an ellipsis only when the terminal is too
  narrow for it, and pages fit the terminal.
  Downloading several facilities at once asks for confirmation with a count
  at a terminal; piped or scripted input downloads without asking, as in
  0.4.1.
- Picking a facility first lists its instruments, each with its one-line
  description (NJM's, from the bundled catalogue when NJM cannot be
  reached, else SVO's), then shows the columns of names.
- Picking an instrument in ``sed-tools filters`` shows a short summary before
  the download question, from what ``filters-info`` reports: the
  description, where the download comes from (the installed copy, or NJM,
  the original source and SVO in download order), the bands, what each
  curve contains, the separate components and variants, the atmosphere
  sites and the licence. Declining the download returns to the instrument
  list (in 0.4.1 it asked "Download another instrument?").
- The interactive menu gains two filter options, 3 (filter set information,
  as ``filters-info``, for an instrument picked from the lists) and 4 (build
  a filter curve from an instrument's own parts, with the questions asked
  after a download). The options after them are renumbered so the menu reads
  in order: 0.4.1's options 3-12 are now 5-14 (spectral grids 5-7, ML 8-10,
  tools 11-14). Options 1 and 2 and 0/q are unchanged.
- The browser downloads with the library it lists from, so NJM is checked and
  reported once per session; each listing error is printed once; an
  unreachable NJM does not count as an incomplete instrument list. The
  composition prompt reads a site's conditions from the cached atmosphere
  grid and asks NJM only for a site not cached yet.
- ``builder_for``, ``status_for`` and SVO lookups match names ignoring case
  and punctuation.
- ``Filters.compose`` refuses an unknown band before asking any source.
- ``Filters.available`` describes an NJM instrument without a component
  manifest instead of reporting an error.
- Downloaded curves are written atomically.

Command line
~~~~~~~~~~~~

- Expected errors are printed as ``sed-tools: error: <message>`` on stderr,
  with the traceback only when ``SED_TOOLS_DEBUG=1``. Ctrl-C during a
  command prints ``sed-tools: interrupted`` instead of a traceback, and
  during a menu workflow returns to the menu.
- The interactive menu shows itself again after a workflow fails, is
  interrupted or exits, and says "Unknown option" for a choice it does not
  know. The session exits 1 if any workflow failed.
- Usage errors print the subcommand's own usage line and a plain message
  (no Python names or syntax) and exit 2.
- New options: ``--flux-unit`` (``grids``, ``rebuild``, ``import``);
  ``grids --teff``, ``--logg``, ``--meta`` and ``--wavelength`` (each
  ``LOW HIGH``; NJM, MSG and MAST cut downloads, SVO refuses cuts);
  ``combine --grids NAME ...``; ``ml_generator --trials`` and ``--epochs``
  (with ``--auto``; defaults 20 and 100). From the 0.4.2 work: ``--atmosphere-site`` and ``--airmass
  unstated`` (``filters``, ``filters-compose``) and
  ``filters-build-components --archive``. The ``filters-search`` and
  ``filters-cite`` commands of the 0.4.2 work were not released; use
  ``Filters.search()`` and ``Filters.cite()``.
- ``grids`` without a terminal no longer asks: it needs ``--grids``, and
  takes the whole grid unless a cut option is given. In a terminal an
  unparseable range is asked again (0.4.1 took it as no cut).
- ``filters-info`` shows the variants and every atmosphere site, puts long
  band descriptions under their row, and summarises the licence;
  its output fits the terminal.
  NJM's catalogue never makes ``filters-info`` fail.
- The composition prompt offers the atmosphere as a numbered choice: 0
  (none, what Enter gives, as the old "Fold in the atmosphere? [y/N]" did),
  then the instrument's own sites with their kind and source, the default
  site marked and generic (model-derived) sites last. It asks again on a bad recipe,
  detector type, airmass or PWV, defaults the airmass to the site's first
  condition, and offers the bands that can be built when coverage fails.
- Atmosphere and coverage errors name the band and say what the site has,
  e.g. "Site ctio_2mass has no atmosphere for airmass 1.2; it has unstated
  airmass (the atmosphere as published)".
- ``sed-tools densify`` runs (it always failed with ``TypeError``). Options
  ``densify_grid`` cannot honour are refused as usage errors: ``--method
  interp``, ``--method ml`` without ``--ml-model``, ``--method blackbody``
  with ``--ml-model``, and ``--ml-gap-threshold`` other than its default.
- ``coverage`` says why the Anderson-Darling test was skipped (too few
  distinct values, with the count, or scipy not installed).
  ``filters-build-components --help`` lists every registered source.

Spectral grids, flux cubes and ML
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``mesa_prepare`` reads ``variants_index.csv`` first: ``sed-tools rebuild``
  (strategy ``split``) writes one subgrid per variant, ``<grid>/<path>/``
  with its own flux cube and lookup table, and lists them there.
  ``fluxcube_library/`` is still read when present. Variants are named and
  counted by the axes that vary; columns with one value throughout are not
  variants, and nor are the provenance columns of combined and ML-extended
  grids. A uniform grid with its flux cube is reported as MESA-ready. The
  default output folder name replaces characters such as ``/`` and spaces
  in the variant label.
- ``combine`` leaves out earlier combine outputs: a grid whose lookup table
  has the ``source_model`` and ``original_file`` columns (which only a
  combine writes, so 0.4.x outputs under any name are found), or a folder
  named ``combined_models``. ``--grids`` may still name one, and
  ``SED.combine(catalogs=[...])`` combines any grid it is given. The menu's
  spectrum count is no longer one short.
- The ML completer's interactive extend step asks for the wavelength range,
  defaulting to the model's own (it was fixed at 100 Å - 1e5 Å).
  ``SEDCompleter.list_models`` no longer lists generator models (choosing
  one raised ``KeyError``).
- The densifier assembles the dense cube one block of wavelengths at a time
  and writes each block sequentially, with blocks sized to half the
  available RAM.
- New warnings, with no number changed: ``complete_sed`` when the input
  covers less than 80 % of the network's input window; photometry
  (``EvaluatedSED.photometry``, ``python -m sed_tools.flux_cube_tool``) with
  filters whose transmission lies partly outside the SED's wavelength range
  (counted as zero, so biased low), once per call, naming each such band and
  its share; and a flux-cube build that averages several lookup rows onto one
  (Teff, log g, [M/H]) node, naming the columns that differ.

Correct or stop
~~~~~~~~~~~~~~~

The whole package was reviewed so that a run either gives a correct result or
stops and says why. Tests that compare the outputs of fixed inputs byte for
byte (``tests/test_golden.py``) guard against unintended changes.

- Exception handlers catch only the errors they expect, so a programming
  error is no longer reported as a missing file, an unavailable source or "no
  answer".
- No placeholder results: a value or file that cannot be read raises instead
  of becoming 0, NaN, an empty array, a normalisation factor of 1 or default
  stellar parameters.
- Fallbacks are visible: falling back to another source, method or cached
  copy is logged as a warning naming what failed and what is used instead
  (they were printed, logged at debug level, or silent).
- Batch operations (downloads, cleaning, tagging, ``grids``, ``rebuild``,
  ``coverage``, ``combine``, ML extension) finish what they can, then raise
  one error listing every failure.
- Commands exit non-zero when anything failed.
- Long functions are split into named steps.

Packaging
~~~~~~~~~

- No new required dependency. psutil is not a dependency: available RAM is
  measured by psutil if it is installed, else from ``/proc/meminfo``
  (Linux), else as half the physical RAM (macOS); only if all three fail is
  2 GiB assumed, with a warning. It sizes memory use only; no result depends
  on it.
- New extras: ``extinction`` (``dust_extinction>=1.6``, for ``AfAv``) and
  ``ml-tune`` (``optuna>=3``, for ``ml_generator --auto``; not in ``full``).
  ``full`` gains ``xlrd>=2.0`` (Keck workbooks) and ``dust_extinction>=1.6``.
- ``combine_stellar_atm`` imports scipy only where it uses it, so the module
  imports without scipy (scipy is in ``full``).
- The CIE tables (``sed_tools/cie/*.csv``) and the instrument catalogue
  (``sed_tools/instrument_catalogue.json``, NJM's ``index.json`` of
  2026-10-28T02:36:36) are package data.
- Internal: modules moved into packages (``filters/``, ``grids/``, ``cube/``,
  ``ml/``, ``cli/``, ``api/``); every old import path still works.
- Internal names moved with them, so code that patches them (``monkeypatch``
  or ``mock``) must patch the new module paths, e.g. ``sed_tools.cli.grids``
  rather than ``sed_tools.cli``.

Behaviour changes
~~~~~~~~~~~~~~~~~

Each item says what 0.4.1 did, what 0.5.0 does, and when it happens.

**Command line**

- ``combine --non-interactive`` used to combine every local grid, including
  earlier combine outputs; now it leaves out the output grid and every
  earlier combine output (and ``--grids`` names the grids to combine).
- The interactive menu used to end the session on a failed workflow (with a
  traceback and exit 1) and exit 0 on an unknown choice or Enter; now it
  prints the error, shows the menu again, says "Unknown option", and the
  session exits 1 at quit if any workflow failed.
- Usage errors that used to exit 1 now exit 2: ``ml_generator --auto``
  without ``--library`` or ``--output``, ``filters-build-components`` with an
  unknown source, ``filters-build-components tabular`` without
  ``--instrument`` or with an unknown one, and the ``densify`` options listed
  under "Command line".
- ``python -m sed_tools.cli`` always exited 0; it now exits with the
  command's status. Every command handler returns 0 on success.
- ``sed-tools filters`` (the browser) printed "Cannot fetch" or "Cannot build"
  and exited 0; it now lists every failed download or build when browsing
  ends and exits 1. In a multi-facility download an instrument list left
  incomplete by a source error counts as a failure (an unreachable NJM does
  not).
- A non-numeric airmass or PWV in the composition prompt printed a message
  and built nothing; now the question is asked again.
- ``grids`` printed a message for a grid it could not complete and carried
  on to "Done." (exit 0); now it processes every other grid, then exits 1
  listing each grid not completed and every source's error. Triggers: grid
  not found, no source with metadata, nothing downloaded, nothing left after
  cleaning, missing files, no flux cube built, or a download, cleaning or
  build error. With nothing discovered from any source it fails.
- ``grids`` without a terminal stopped at the axis-cut question (EOFError);
  now it asks nothing, takes the whole grid unless a cut option is given, and
  without ``--grids`` says to name the grids.
- The axis-cut question of ``grids`` (NJM, in a terminal) printed the answers
  again under "Applied cuts:", and, when NJM's lookup table could not be
  read, "(Could not fetch grid info — cuts will still work if
  lookup_table.csv is available)". Neither is printed now: the NJM client
  prints each range as it applies it, and a warning says why the lookup
  table could not be read (cuts then stop the download).
- ``rebuild`` stopped at the first grid that raised, and grids skipped for
  having no spectra still ended "Rebuild complete." (exit 0); now every grid
  that can be rebuilt is, then it exits 1 listing each one that was not
  (including ``--grids`` names that are not local grids). With no local grids
  it fails. Its interactive selection asks again on a bad answer (out-of-range
  numbers were dropped), and the selection is sorted with duplicates removed.
- ``combine`` with no local grids exited 0; it now fails.
- The combine menu combined every grid on an empty answer, a trailing comma
  or a non-number, dropped out-of-range numbers and combined a repeated
  number twice; now it asks again until the answer is ``all`` or distinct
  grid numbers. Grids are combined in the order typed.
- ``coverage`` with no local grids exited 0, and with several grids stopped
  at the first that raised; now it exits 1, covering every grid and printing
  each failure.
- ``mesa_prepare`` printed and exited 0 when there were no grids, a grid or
  variant choice was invalid, the lookup table or flux cube was missing, a
  grid without its cube offered a single variant, or the user declined to
  overwrite the output; each now exits 1 with "Error: ...". A uniform grid
  with its flux cube exits 0 and is reported as MESA-ready.
- ``filters-info`` exited 1 only when no source answered; now it also exits
  1 when an answering source reported errors (NJM failing while another
  source answered does not count).
- ``filters-detector`` printed a traceback and no summary when tagging
  raised; it now prints each file as it is tagged, then the error, and exits 1.
- ``python -m sed_tools.flux_cube_tool`` exited 0 when a filter's photometry
  failed; it now lists the failed filters at the end and exits 1.
- ``ml_generator --auto`` without optuna failed inside ``ml_optimized`` with
  ``ModuleNotFoundError``; it now stops before training with the one-line
  refusal of the other ML actions, naming ``pip install "sed-tools[ml-tune]"``.
- The picker showed the whole list when a ``//regex`` filter was invalid;
  now it says so and keeps the previous filter.
- The picker's columns are wider, so labels are shown in full; occasionally
  one fewer column fits.
- ``run_combine_flow`` prints the same progress lines as ``SED.combine``.
- The filter-set combination menu counts, for each set, the curves it would
  combine (those its MESA index file lists, less ``archived_bands``), not
  every ``.dat`` file beside them.
- The interactive number questions of the command line, the ML menus and the
  densifier are one (``ui_utils.ask_number``): the airmass and PWV questions
  no longer accept ``nan`` or ``inf``, a blank answer where one is needed says
  "Please enter a number.", and a bad one "'x' is not a number; try again."
- ``combine --grids`` may name an earlier combine output, and
  ``--non-interactive`` judges earlier outputs as the combine menu does (the
  ``source_model`` and ``original_file`` columns, or the folder name
  ``combined_models``).
- Typing ``q`` at the config menu's "Enter new data directory path" saved
  ``data_dir = "q"`` (a folder in the current directory); ``q`` and ``b`` now
  keep the setting, as Enter does. Any other answer is still a path.
- The grid selection of the combine menu (7) could be left only with Ctrl-C;
  ``q`` or ``b`` now go back to the menu.
- A one-column picker (the filter-set combination menu) kept a 10-column
  margin and cut labels that fit the terminal; a label is now cut, with "…",
  only when the terminal is narrower than it.
- Without scipy, torch or scikit-learn (they come with ``[full]``), menu 8
  and ``ml_completer`` ended with a ``ModuleNotFoundError`` traceback, as did
  the actions of menu 9, ``ml_generator`` and ``ml_generator --auto`` at
  their first torch or scikit-learn import. Each menu still opens, and an
  action that needs a missing package is refused when it is chosen, before
  its questions, with one line such as ``Error: missing torch, scikit-learn:
  pip install "sed-tools[full]"`` (exit 1, or back to the menu). Training
  needs torch and scikit-learn, extending SEDs torch and scipy, generating
  torch; listing models or generators needs none of them (the completer
  imported scipy on opening, so in 0.4.1 it needed scipy for everything).
  The densifier menu refuses an ML model without torch once the model is
  named. ``densify --ml-model`` without torch, and combining grids without
  scipy, print the same line instead of a traceback.
- Three menu lines wider than 80 columns were wrapped: the introduction of
  the filter-set combination menu, the densifier's list of flux cubes (each
  cube's Teff range goes on its own line), and mesa_prepare's message for an
  invalid grid choice.

**Filters, NJM and SVO**

- ``FilterLibrary.facilities()`` and ``instruments()`` entries' ``key`` and
  ``fetch_key`` used SVO's spelling; they now use NJM's (``PLANCK`` ->
  ``Planck``, ``GMOS-N`` -> ``GMOS_N``, ``Pacs`` -> ``PACS``, ``S-PLUS`` ->
  ``S_PLUS``). The old spellings still work as input to ``Filters.fetch``,
  ``Filters.compose`` and the commands.
- An instrument requested under SVO's spelling skipped NJM and the original
  builder and was downloaded from SVO; it is now downloaded from NJM or built
  by the builder, into the directory named by NJM's or the builder's spelling
  (``Filters.fetch("CTIO", "S-PLUS")`` installs ``CTIO/S_PLUS``). A complete
  set already installed under the old name is used as it is.
- ``FilterLibrary.published``: when NJM gave only part of a set, the SVO
  fallback could write SVO's curves over NJM's under the same names; SVO is
  now never run into a set NJM wrote or confirmed curves in during the call,
  and ``ComponentError`` says to run again. Completeness is judged by NJM's
  index file; superseded copies NJM keeps beside a set are not expected.
- ``FilterLibrary.published`` used to try only ``tabular`` builders between
  NJM and SVO; every registered original-source builder that can publish
  curves is now tried.
- When no source gives a complete set, ``FilterLibrary.published`` raised
  whatever SVO raised (``RuntimeError``, ``SVOUnreachableError`` or
  ``ComponentError``); it now raises ``ComponentError`` (a ``ValueError``)
  giving every source's reason, and warns at each fallback (for an
  unreachable NJM, with the one outage warning).
- ``FilterLibrary.published`` ignored a failure after NJM's curves arrived
  (its components, say); it now returns the complete set with a warning.
- ``FilterLibrary.published``, SVO step: a failed row now raises
  ``ComponentError`` even when the requested directory is complete (the row
  was filed under another directory); it used to return that directory.
- ``FilterLibrary.published`` with NJM down: a product of NJM's that SVO
  holds under other names (GAIA/GAIA is SVO's GAIA/GAIA3) raised "SVO
  instrument not found"; it is now installed from those SVO instruments under
  NJM's names. When SVO has only some of its bands, those are installed and
  the call succeeds (``sed-tools filters`` exits 0), with one warning naming
  the set, how many bands came from SVO and the bands missing, and saying to
  fetch it again when NJM is reachable: ``filters GAIA/GAIA`` installs 4 of
  its 6 bands, without Gbp_bright and Gbp_faint, which only NJM has. The set
  stays incomplete: its manifest declares every band, so the next fetch asks
  NJM again, which keeps the curves that are its own and replaces the others
  with a warning. ``filters-info`` and the summary in the browser show an
  "Incomplete" line naming the missing bands, and in Python
  ``Filters.available`` gives the installed ``bands`` beside every
  ``expected_bands`` (``missing_files`` names the others' files). An SVO
  curve that could not be saved still raises ``ComponentError``, after the
  others are saved.
- ``Filters.atmospheres()`` downloaded only sites not installed yet, so an
  installed site never took NJM's newer manifest (citation, terms); an
  installed site's manifest is now checked against NJM's once a day and
  updated, keeping its grid files and any point NJM does not list; an
  installed point NJM describes otherwise keeps its installed description,
  with a warning naming its file. ``download_atmosphere`` no longer
  overwrites an installed manifest's own points. With NJM unreachable the
  installed sites are listed after NJM's outage warning (an error before).
- ``FilterLibrary.published`` downloaded into a new folder spelled as NJM
  spells the instrument when it was installed under another spelling; it now
  completes the installed folder (the MESA index file takes that folder's
  name). Two installed spellings of one instrument raise ``ComponentError``
  naming both, unless one is spelled exactly as asked.
- When NJM provides every curve its index lists, bands the local
  ``manifest.json`` declares that the index does not list and that are not
  installed are removed from it, with a warning (they made the set look
  incomplete on every fetch).
- An unavailable NJM mirror was silent; it is now a warning with the reason,
  naming the sources used instead. The SSL "verification disabled" note is a
  warning instead of a print.
- NJM listings (``discover_instruments``, ``discover_filters``,
  ``discover_facilities``, ``list_atmosphere_sites``) returned ``[]`` on any
  failure; they now raise unless NJM answered 404. A fallback from
  ``index.json`` or an instrument index to the directory listing is a
  warning.
- ``NJMFilterGrabber.download_filters`` printed failures and returned a
  count; it now saves everything else, then raises ``RuntimeError`` naming
  each curve or component file that failed. ``download_components`` does the
  same. ``download_all_filters`` finishes every facility and instrument,
  including past failed listings and requests, then lists the incomplete
  ones.
- When NJM's MESA index file of a set could not be fetched,
  ``NJMFilterGrabber.download_filters`` warned that completeness could not be
  verified and installed the curves without it, which MESA cannot read; it
  now saves the curves, then raises ``RuntimeError`` naming the folder and
  saying to run again.
- ``NJMFilterGrabber.fetch_manifest`` returned ``None`` on any failure; now
  only for 404. Other failures raise, and an unreadable manifest, or one
  naming another instrument, raises ``ValueError``.
- ``NJMFilterGrabber.download_atmosphere`` returned ``False`` for any failure;
  now only for 404, and it retries a 403 burst block like other requests.
- An SVO failure while checking a mirror curve's header during an NJM
  download was hidden (an untagged curve was written energy/assumed); the
  mirror's header is now kept, with one warning per set naming those curves.
- ``FilterLibrary.instruments()`` reports "NJM unavailable" in its errors as
  ``facilities()`` did; ``inventory`` lists each error once.
- ``FilterLibrary.prepare_components`` and ``prepare_atmosphere`` warn, with
  the reason, when NJM cannot provide the components or the atmosphere,
  before trying the original source; an unreachable NJM is announced by its
  one outage warning instead.
- ``FilterLibrary.atmospheres(remote=True)`` listed fewer sites silently when
  an NJM listing or site manifest failed (other than 404); it now raises.
- ``SVOFilterBrowser.download_filters`` printed each failure and returned; it
  now saves what it can, writes the index and manifest, then raises
  ``RuntimeError`` listing every filter not saved. The interactive bulk mode
  downloads every selected instrument, then raises one error listing the
  failed ones; a partial single-instrument download ends the session with
  exit 1.
- Detector tagging (``filters-detector``, ``Filters.tag_detector_types``,
  ``tag_filter_file``, ``resolve_detector_type``) treated an SVO timeout,
  HTTP error or unreadable answer as "SVO has no record" and wrote an
  untagged file as ``energy``/``assumed``; it now raises and leaves the file
  unchanged. "SVO has no such ID" still gives ``assumed``.
- ``Filters.tag_detector_types(facility=...)`` stopped at the first file SVO
  could not resolve; it, and ``tag_filter_tree``, now tag every file they
  can, printing each as it is tagged, then raise ``RuntimeError`` listing the
  files left unchanged. An unreachable SVO still stops at once.
- ``SVOMetadataClient.facility_filter_ids`` cached ``[]`` for the session on
  failure; it now raises.
- ``InstrumentManifest.from_headers`` warns, naming the band and the token,
  when a ``Components`` header cannot be parsed.
- ``Filters.query`` logged source discovery errors at info level; they are
  warnings.
- Composed products that include the QE were always labelled
  photon-counting; a band whose manifest records a ``user`` detector type
  now keeps it (only Argus does: its products are energy-counting).
- NJM's availability, its five-minute pause and the certificate fallback are
  now shared by the whole process: every ``FilterLibrary`` and
  ``FilterCatalogue`` used to check NJM again (5 s each with NJM silently
  down) and repeat the warning; now NJM is checked once, asked again only
  after the pause, and an outage is warned about once. The warning says NJM
  is not used for 5 minutes (it said "not used").
- An NJM download fetched every installed curve of the set again to check it
  was NJM's. It now records which installed curves it found to be NJM's
  (``<filter root>/../cache/njm/filters/<F>/<I>/verified_curves.json``, with
  each file's size and NJM's ``index.json`` record of the instrument), and
  skips those while neither has changed: a retry after a partial download
  fetches only the missing curves. A set installed by an earlier release is
  checked once.
- ``Filters.compose`` (``filters-compose``) refuses, before any download,
  bands for which the instrument's manifest declares none of the requested
  components while declaring them for other bands, naming both: composing
  Euclid/NISP from ``filter,optics,qe`` without ``--bands`` used to download
  ESA's tables and then fail on the grisms Blue and Red.
- Manifests keep ``archived_bands`` (superseded copies NJM keeps beside a set,
  such as Euclid/NISP's ``H_svo``): ``InstrumentManifest`` reads and saves it
  (saved only when set), so a rebuild by the JWST or Roman builder no longer
  drops it. ``InstrumentManifest.from_published`` takes as bands only the
  curves the MESA index file lists (when there is one), never an archived
  band, so the Euclid, HSC, GMOS and other builders no longer put archive
  copies back into ``bands``, and ``write_filter_index`` leaves archived bands
  out of the MESA index.
- ``Filters.query()``'s ``facility_key`` is the spelling to download with
  (NJM's where NJM has the facility); in 0.4.1 it was SVO's. Rows gain
  ``svo_facility_key`` (SVO's own spelling, or ``None``), and the
  ``facility`` argument matches any source's spelling, ignoring case. Picker
  entries gain ``names``, each source's own spelling.
- ``FilterLibrary.available()`` (``Filters.available``) gains
  ``sources_failed`` (failures by source) and ``fallback_from`` (the sources
  whose failure only made a later one answer); ``errors`` is unchanged.
  ``filters-info`` decides its exit status from them instead of matching
  ``"NJM"`` in the messages.
- ``FilterCatalogue.origin()`` says whether NJM catalogue data came from the
  copy installed beside the curves, the cache or NJM, and when NJM last
  confirmed it; ``filters-info`` prints "Catalogue: from the cached copy,
  checked <date> UTC; NJM could not be asked" when that happened, and
  ``--json`` gives the origin.
- Atmosphere site errors list sites as plain text ("observes from paranal,
  here_team; atmospheres from other sites (lsst_std) are not mixed in")
  instead of Python lists.
- ``combine_filter_sets`` (``Filters.combine``, ``filters-combine``): a
  file renamed for a name clash took the prefix ``<facility>_<instrument>_``
  as it was, so ``Cameras/Sony.A200`` gave ``Old_Sony.A200_V.dat``, which
  MESA reads as the band ``Old_Sony``. Dots in a renamed file's name now
  become ``p`` (``Old_SonypA200_V.dat``), as in builders' band names. Files
  that need no renaming keep their names.
- ``combine_filter_sets`` copied and indexed every ``.dat`` file of an input
  directory, including the superseded copies NJM keeps beside some sets
  (``H_svo.dat``, ``F062_old.dat``). A directory now gives the curves its
  MESA index file lists (every ``.dat`` file without one), less its
  manifest's ``archived_bands``. Other files left out are named in a
  warning, and an index file listing a missing curve raises
  ``FileNotFoundError``.
- ``filter_metadata.released_mesa_reads()`` returned True for a curve with
  no column row (line 1 a sample), although released MESA skips that line
  and so loses the curve's first sample; it now returns False. A curve whose
  first line is blank, followed by samples, still passes: MESA skips the
  blank line and reads every sample. No curve NJM serves has either layout.
- ``filters-info`` for an instrument not installed while no source answers
  described it from the catalogue bundled with SED_Tools as
  energy-counting (marked unverified), although the curves then installed
  may be photon-counting (GAIA/DR2's builder writes photon). It now says the
  detector is not known until the curves are installed; ``Filters.available``
  gives ``detector_type`` None and each band's source ``unknown``.
- ``filters-info`` beside an installed copy whose band names differ from
  NJM's (0.4.1's ``PLANCK/HFI`` from SVO, ``100GHz`` …) listed NJM's archived
  copies (``100_svo`` …) with the set. Its band table now describes the
  installed curves: NJM's records of the curve with the same FilterID
  (``100_svo`` for ``100GHz`` …) are listed under the installed names, and
  NJM's other bands are archived. Without such a match NJM's set decides
  which bands are archived.

**Old SVO spellings on a fresh install: what to update**

An instrument asked for under SVO's spelling installs NJM's product (see
above). Compared with 0.4.1 on a fresh install, for the 16 such spellings
checked (curves paired by band name, or by nearest pivot wavelength where
the names differ):

- ``PLANCK/HFI`` installs NJM's Planck HFI curves, from the RIMO R2.00 file
  each curve's ``Sources`` names, in ``Planck/HFI``, with bands ``100``,
  ``143``, ``217``, ``353``, ``545`` and ``857``. 0.4.1 installed SVO's
  curves in ``PLANCK/HFI``, with bands ``100GHz`` … ``857GHz``. The curves
  differ: on SVO's wavelengths, each normalised to its peak, by up to 0.18 of
  the peak (353 GHz; 0.007 to 0.11 for the others), and their pivot
  wavelengths by −0.16 % to +0.02 %. NJM's curves have 12,200-16,800 rows over
  1.7×10⁵-9.9×10⁷ Å; SVO's 196-4,460 rows around each band.
- ``PLANCK/LFI`` installs to ``Planck/LFI``, with bands ``30``, ``44`` and
  ``70`` instead of ``030GHz``, ``044GHz`` and ``070GHz``. At SVO's
  wavelengths the values are the same; ``30`` and ``44`` extend further
  (188 and 151 rows against 125 and 118), and ``70`` has SVO's 251 rows.
  Pivots agree within 0.002 %.
- ``Herschel/Pacs`` installs to ``Herschel/PACS``, with bands ``70``, ``100``
  and ``160`` instead of ``blue``, ``green`` and ``red``: the same data at
  SVO's wavelengths, in about 15,900 rows against 235-405 (pivots within
  0.03 %). Its MESA index file lists ``100.dat``, ``160.dat``, ``70.dat``, in
  that order, so the bands come in the order 100, 160, 70 µm; 0.4.1's index
  listed ``blue``, ``green``, ``red`` (70, 100, 160 µm).
- For these three, each curve's header now records NJM's provenance
  (``Components``, ``ComponentsSource=original``,
  ``DetectorTypeSource=original``, ``Sources``); ``DetectorType`` is
  unchanged.
- The other spellings install the same folder, bands and data as 0.4.1, and
  differ at most in the header's ``DetectorTypeSource`` and ``Sources``:
  ``JWST/NIRSpec`` (in ``JWST/NIRSPEC``, as in 0.4.1), ``Gemini/GMOS-N``,
  ``Gemini/GMOS-S``, ``Gemini/AcqCam-N``, ``Gemini/AcqCam-S``,
  ``CTIO/S-PLUS``, ``BLAST/BLAST-TNG``, ``Bepi-Colombo/HRIC``,
  ``Bepi-Colombo/STC``, ``DeepImpact/HRI-VIS``, ``DeepImpact/ITS-VIS``,
  ``DeepImpact/MRI-VIS`` and ``GCOM-C/SGLI`` (in ``Gemini/GMOS_N``,
  ``CTIO/S_PLUS`` and so on, as in 0.4.1). One exception: in
  ``Gemini/AcqCam-S`` band ``I``, 63 of the 1,693 values were negative and
  are now 0 (at most 0.10 of the peak; pivot +0.03 %).
- Sets already installed are reused unchanged: 0.4.1's ``PLANCK/HFI`` or
  ``Herschel/Pacs`` is used as it is, on a case-sensitive disk too, and no
  second copy is made beside it.
- MESA: an inlist written for a 0.4.1 install of ``PLANCK/HFI``,
  ``PLANCK/LFI`` or ``Herschel/Pacs`` needs, with a fresh install, the new
  instrument path (``Planck/HFI``, ``Planck/LFI``, ``Herschel/PACS``) and the
  new history column names (the band names above). On a case-insensitive
  disk (the macOS default) the old path still finds the new folder, but the
  column names still change.
- To get exactly 0.4.1's SVO curves, download them from SVO directly, into a
  filter directory of their own::

      from sed_tools.svo_filter_grabber import SVOFilterBrowser
      svo = SVOFilterBrowser(base_dir="/path/to/svo_filters"); svo.download_filters(svo.list_filters("PLANCK", "HFI"))

  This writes ``PLANCK/HFI`` (index file, manifest and curves) byte for byte
  as 0.4.1 did; so do ``("PLANCK", "LFI")`` and ``("Herschel", "Pacs")``.
  Do not point it at the filter directory where NJM's ``Planck/HFI`` is
  installed: on a case-insensitive disk ``PLANCK/HFI`` is that same folder,
  whose index file and manifest would be replaced and whose curves would be
  mixed with SVO's.

**Original-source builders**

- ``LSST/LSST`` took its components from lsst/throughputs v1.9.2; they now
  come from release 1.5, which its published (SVO) curves equal, and v1.9.2
  is the new ``LSST/LSSTv19``. Products composed for ``LSST/LSST`` change.
- SVO's ``uprime_filter`` ... ``zprime_filter`` were taken as the
  filter-only components of SDSS ``u`` ... ``z``; they are the USNO 40-inch
  filters of the primed system, in air, and are no longer used so. SDSS
  components come from the ``sdss`` builder.
- The primed filters are therefore bands of their own, so SDSS's
  ``filter+optics+qe`` covers ``u`` ... ``z`` only and ``build_all_products``
  no longer builds it (0.4.1 did). ``build_product(sdss_dir,
  "filter+optics+qe", bands=["g", "i", "r", "u", "z"])`` builds 0.4.1's
  product, byte for byte. ``build_all_products`` used to skip silently any
  recipe that only some bands have; it now warns, for each recipe with
  optics or QE, naming the bands and that call.
- Paranal/NACO bands built from the original source are named ``IB_2p00``
  etc. instead of ``IB_2.00``, as on NJM.
- ``_common.ensure_published`` (DECam, VISTA, HSC, ZTF): when SVO had
  no record for one of a builder's IDs it warned, carried on and wrote a MESA
  index listing only the curves it had; it now writes those curves and raises
  ``RuntimeError`` naming the missing IDs, writing no index.
- ``_common.build_simple``: a filter or composite band without a published
  curve was skipped and the manifest saved; it now raises
  ``FileNotFoundError`` naming the bands before writing any component.
- ``hst.build`` and ``jwst.build`` skipped an instrument with no published
  curves with a warning and returned normally (``hst`` left an empty
  directory); they now build the others, then raise ``FileNotFoundError``
  listing those not built. ``filters-build-components hst``, ``jwst`` or
  ``all`` on a library lacking any of their instruments therefore fails, and
  ``FilterLibrary.prepare_components`` raises instead of returning ``False``
  for such an empty directory.
- ``hst.build`` ignored a published curve it could not read; it now raises
  ``ValueError`` naming the file.
- ``tabular.build(raw=...)`` silently downloaded a file missing from the
  saved inventory; it still downloads it, with a warning naming it.
- SkyCalc: a failed request to delete ESO's temporary directory is a warning
  instead of a debug message, and "not a FITS file" names the URL.
- Original-source downloads (``Table``, ``Fetcher``, the team atmospheres,
  DECam, HSC, HST, LSST, JWST, SDSS, VISTA) wait 10 s for a connection, as
  SVO requests do; they used a single 120-600 s timeout or a 30 s connect
  timeout. ``SkyCalcClient``'s ``connect_timeout`` default is 10 s (was 30 s).
  Read timeouts are unchanged.
- ``tabular.build`` raised ``KeyError`` for an unknown instrument; it raises
  ``ValueError`` naming the instruments it has.

**Spectral grid downloads**

- ``SED.fetch`` with any of ``teff_min`` … ``metallicity_max`` downloads
  only the spectra within them, as ``sed-tools grids --teff … --logg …
  --meta …`` does. 0.4.1 downloaded the whole grid (from NJM also NJM's flux
  cube and HDF5 bundle of the whole grid), left it all in the grid's folder,
  and returned only the spectra within the bounds; ``bt-cond`` on NJM is
  6,028 spectra, about 96 GB. The grid returned is the same as before. What
  is on disk changes: the folder now holds only the selected spectra (byte
  for byte the copies a whole download makes), with a ``lookup_table.csv``,
  HDF5 bundle and ``flux_cube.bin`` built from them as ``grids`` builds
  them, and NJM's whole-grid cube and bundle are not downloaded. So
  ``SED.local()`` on that folder, and MESA, use the selection.
- MSG still downloads its grid's single HDF5 file whole and extracts only the
  selected spectra. SVO cannot select spectra: from SVO the whole grid is
  downloaded, with a warning saying so, then cut, as in 0.4.1.
- A folder that already holds every spectrum within the bounds with a flux
  cube holding every spectrum there (the whole grid, or a wider selection)
  is cut as it stands: no spectrum is downloaded and no file in it is
  rewritten (cleaning used to rewrite its lookup table). Whether the cube
  holds them is read from the cube and the lookup table, not from file
  times, so a grid copied without its times (``cp -R``, ``scp``) counts as
  complete.
- A later ``SED.fetch`` into the folder without bounds, or with wider ones,
  downloads the rest and rebuilds the lookup table, bundle and flux cube from
  every spectrum there, since a flux cube that lacks spectra beside it was
  built without them. 0.4.1's ``SED.fetch`` kept the flux cube and bundle of
  a selection made with the ``grids`` axis-cut prompt after downloading the
  rest, because NJM's whole-grid copies are not downloaded over files
  already there.
- ``sed-tools grids`` after a selection: with ``--no-h5`` a bundle that lacks
  spectra beside it is rebuilt, and with ``--no-cube`` such a flux cube is
  reported and the command exits 1, naming ``sed-tools rebuild`` (with
  ``--base`` when the grid is not in the default folder). Both used to be
  kept as if they were the whole grid's.
- Separate selections fetched into one folder (say Teff ≤ 5800 with
  log g ≤ 4.2, then Teff ≥ 6200 with log g ≥ 4.3) leave points of the flux
  cube's Teff × log g × [M/H] grid without a spectrum, whose flux is zero
  and pulls interpolation near them toward zero, as in the cube 0.4.1's
  ``rebuild`` made from such a folder.
- Bounds that no spectrum meets return an empty grid, as before, now without
  downloading the grid, and leave no empty grid folder behind. With Teff,
  log g or [M/H] cuts, NJM's whole-grid
  ``lookup_table.csv`` is no longer downloaded either (cleaning rebuilt it
  from the selected spectra anyway).
- ``SED.fetch`` stopped, or carried on with an empty or stale directory, when
  a source's metadata or download failed or downloaded nothing; it now
  reports that source and tries the next. When every source fails it raises
  ``ValueError`` giving each source's error. If a failed attempt has already
  changed the grid directory, no other source is tried: ``RuntimeError``
  says why. The ``grids`` command does the same.
- ``SED.fetch`` and ``SED.query`` caught every exception from a source and
  logged it at debug level; a failing source is now a warning, and
  ``SED.fetch`` catches only the errors a remote source raises. A source
  ``SED.query`` cannot ask lists no grids, after its client's warning, and the
  other sources are still listed; ``SED.query(source="njm")`` with the mirror
  unreachable raises ``RuntimeError``, and an unknown source raises
  ``ValueError`` (it returned ``[]``).
- ``SED.fetch`` from MAST blocked on the MAST grabber's metallicity prompt;
  that source now fails, saying to use ``sed-tools grids --source mast``.
- ``SED.fetch(source="msg")`` found no metadata; it now reads the MSG index
  first.
- ``SED.fetch(...).grid.source`` was ``None`` when the source was chosen
  automatically; it is the source the spectra came from.
- NJM spectra: an unreachable mirror, a grid with no files, or a grid whose
  listing and lookup table both fail made ``get_model_metadata`` return an
  empty result; it now raises ``RuntimeError``. ``download_model_spectra``
  raises when the mirror is unreachable; with Teff, log g or [M/H] cuts and
  an unreadable lookup table it downloaded the whole grid and now raises;
  failed downloads or trims are listed in one ``RuntimeError`` after the rest
  are downloaded (it returned the full count). ``get_grid_info`` warns why it
  returns ``None``.
- SVO spectra: ``get_model_metadata`` returned ``[]`` when no method found a
  spectrum, silently truncated the FID list when the SSAP response reached
  its 50 MB cap (and cached it), and treated a failed probe as an absent FID;
  each now raises, and only a complete FID list is cached.
  ``download_model_spectra`` ignored Teff, log g, [M/H] and wavelength ranges
  and now raises ``ValueError`` for them; when a spectrum fails it now writes
  no ``lookup_table.csv`` (it wrote one for the partial grid) and raises
  listing each FID. A spectrum whose transfer breaks, or that comes back as
  an error page or a 404, is no longer tried up to five times, 2-16 s apart:
  it is listed at once, and a rerun downloads only the failed FIDs.
  Connection errors, timeouts, 429 and 5xx answers are still retried by the
  session.
- MSG: ``get_model_metadata`` returned ``[]`` for an unknown grid, a failed or
  unreadable HDF5 file or one without spectra; it now raises. Spectra that
  failed to extract were dropped silently; now the rest are written, no
  lookup table is written, and ``RuntimeError`` lists them. A wavelength
  segment that could not be decoded truncated the spectrum; that layout is
  now abandoned for the others. ``discover_and_run`` finishes the other grids
  before raising. An axis role past the last axis raises instead of giving
  NaN.
- MAST (BOSZ): an unreadable download script dropped that metallicity from
  the grid, scripts listing no spectra and a missing wavelength grid gave 0
  spectra, and an unrecognised metallicity token was dropped (all of them
  dropped fetched every metallicity); each now raises. A failed spectrum is
  listed in one ``RuntimeError`` after the rest are written, with no lookup
  table written. URLs whose names cannot be parsed are kept, so their
  failure is reported. A failed first spectrum is fetched again with the
  rest instead of being skipped.
- Every grabber's ``discover_models`` reports failures and empty results as
  warnings (they were prints or silent).
- Progress lines that repeated another count are no longer printed: SVO's
  "SSAP: N fids", "index: N fids" and "probe+expand: N fids", and NJM's
  "Downloading N spectrum files...", "Downloading M auxiliary files..." and
  "N → M spectra after cuts".
- The NJM spectra grabber tried three ways (HTTPS, HEAD, plain HTTP) before
  reporting NJM down, about 26 s on a silent outage; no answer now means down
  at once (5 s). A certificate failure is still retried without verification,
  and plain HTTP is used only when the TLS handshake fails both ways. One
  warning, "NJM mirror is unreachable (...), so its spectral grids are not
  offered", replaces 0.4.1's "[njm] All connection attempts failed" and
  "[njm] Mirror unavailable, using other sources" lines.

**Reading and cleaning spectra**

- ``clean_model_dir``, ``SED.fetch``, ``SED.import_grid`` and the CLI
  converted spectra without a flux-unit header using a guess; they now raise
  ``ValueError`` before changing any file, or ask in a terminal (see "Flux
  units"). ``clean_spectrum_file`` on such a file raises ``ValueError``.
- Headers with text such as "low mass", or ``erg/s/cm2/arcsec2``, no longer
  count as declaring a unit, so cleaning stops and asks. Headers giving a
  quantity name and a unit use the unit (``F_nu (Jy)`` is Jansky). Headers
  declaring erg/s/cm²/Å as ``Ångström``, ``Angström`` or ``Angstroem``, or an
  SI unit with a prefix (``mW``, ``kW``, ``uW``), now stop and ask.
  W/m²/nm and W/m²/µm are converted with 1e2 and 0.1 instead of 1e3.
- ``clean_model_dir`` returned its summary as if the grid were clean when
  files were skipped as invalid, as index grids without recovery, or after an
  error, leaving them in their original units beside the converted ones; it
  now tries every file, rebuilds the lookup table, then raises
  ``RuntimeError`` listing each unconverted file by reason. ``SED.fetch``,
  ``SED.import_grid``, ``rebuild`` and ``grids`` receive it.
- A failed rewrite of a spectrum (an ``OSError``, e.g. disk full) was
  recorded and the batch carried on; it now stops at once. A wavelength and
  flux length mismatch truncated the file to its header; the file is now left
  intact and listed.
- An unreadable ``*.txt`` (a permission error, a directory) was treated as an
  empty spectrum; it now raises. A non-numeric wavelength dataset in an
  ``.h5`` file made the whole file be skipped; it is now listed per spectrum.
  An unreadable ``.h5`` during wavelength recovery is a warning instead of a
  debug message. ``clean_spectrum_file`` no longer returns ``'error'``.
- A spectrum whose integrated flux is more than 3 times a blackbody at its
  Teff (with at least 5 % of σT⁴ in range) is divided by that ratio and
  reported (see "Wrong results fixed").
- ``parse_header`` returned NaN parameters, and ``read_text_spectrum`` empty
  arrays, for a file that could not be opened; both now raise ``OSError``.
- ``regenerate_lookup_table`` wrote a ``nan`` column for a parameter no
  spectrum states; it now writes no column, with a note. If only some spectra
  state a parameter it raises ``ValueError`` naming those that do not, and
  writes no table.
- Grids converted file by file because the sample gave no grid-wide units
  now get one warning saying so, in place of the line "[clean] Warning: Could
  not determine spectral grid units" that 0.4.1 printed before cleaning (the
  line is still printed, after cleaning, when no file was converted that
  way).
- ``flux_unit=`` (``SED.fetch``, ``SED.import_grid``, ``clean_model_dir``) is
  used only for spectra that do not declare their flux unit, as
  ``--flux-unit`` is; a declared unit is never replaced, and a warning says
  when the given unit is not used.

**Flux cubes, combine, densify and mesa_prepare**

- ``precompute_flux_cube``: a NaN, infinite, blank or non-numeric Teff, log g
  or [M/H] became 0.0 or skipped every spectrum at that node; it now raises
  ``ValueError`` before writing. A lookup table with no Teff column put every
  spectrum on one node; it now raises (missing log g or [M/H] columns still
  read as one 0.0 node). Spectra missing from disk or holding no numeric data
  were skipped, leaving zero nodes; each now raises, listing them. ``split``
  with more than 25 variants in a non-interactive session returned as if it
  had succeeded; it now raises ``RuntimeError``.
- Callers printed "Built flux_cube.bin" whether or not one was written;
  ``SpectralGrid.write``, ``SED.import_grid``, ``grids`` and ``rebuild`` now
  raise ``RuntimeError`` when neither ``flux_cube.bin`` nor
  ``variants_index.csv`` was written.
- ``combine_stellar_atm``: a listed spectrum that was missing, empty or
  unreadable got a normalisation factor of 1 or left its node to be filled
  from a neighbour, and a row with a non-finite Teff, log g or [M/H]
  overwrote node 0; both now raise one ``ValueError`` listing them before any
  output is written. Copy failures were printed while the run reported
  success; they now raise one ``OSError`` after the cube and lookup table are
  written. With no sampled spectrum covering 3000-25000 Å it raised
  ``OverflowError``; now ``ValueError`` saying what to check. Spectra that
  keep their native scale are counted in a warning.
- ``combine`` (menu and ``--non-interactive``) leaves out earlier combine
  outputs; see "Command line" above.
- The densifier replaced a node whose ML generation failed with a scaled
  blackbody, logging a warning; it now raises ``RuntimeError`` naming the
  node. It holds one block of wavelengths in memory (up to half the
  available RAM) instead of using only memory maps; the output is no longer
  zero-filled first, so a failed run leaves the header and the finished
  blocks; progress is printed per block. Its menu rejects 0 and negative
  numbers (they picked from the end of the list).
- ``mesa_prepare.list_variants`` showed an unreadable cube header's
  wavelengths as "n/a"; it now raises. ``export_variant`` skipped missing
  spectra and still reported a MESA-ready folder; it now raises
  ``FileNotFoundError`` listing them, and refuses a variant without its flux
  cube, before writing anything. A uniform grid is no longer noted as
  averaging variants.
- ``sed-tools rebuild`` (``precompute_flux_cube``) took the provenance
  columns of a combined grid (``source_model``, ``original_file``) and of an
  ML-extended grid (``extended_by_ml``, ``wl_min``, ``wl_max``) as extra
  physical axes, so such a grid was split into one "variant" per spectrum and
  got no ``flux_cube.bin`` of its own; they are now bookkeeping columns and
  the grid is built as one cube.
- The rebuild's "Extra physical axis detected" message named every extra
  column (``alpha, lh, vtur`` for Kurucz); it now names only the columns that
  vary. Subgrid directory names are unchanged.

**Photometry and magnitudes**

- ``photometry(("a.dat", "b.dat"))`` with ``b.dat`` an existing file used to
  be two filters; it is now one filter, ``b.dat`` under the name ``a.dat``.
  Pass two arguments or a list for two filters.
- Vega magnitudes (``EvaluatedSED.photometry``, ``flux_cube_tool``) raised
  ``ValueError`` for zero or negative band flux or zero point; they now
  return ``inf`` for zero flux and NaN for negative flux (``-inf`` or NaN for a
  zero or negative zero point), with no warning. AB and bolometric magnitudes
  of negative flux were ``inf``; they are NaN. ``bolometric_magnitude`` with a
  zero or negative reference flux raised; it returns ``-inf`` or NaN.
  Positive-flux magnitudes are unchanged.
- A Vega zero-point key in filter metadata whose value is not a number was
  skipped (the magnitude then came from another key or the Vega spectrum);
  it now raises ``ValueError``. The first key present decides.
- ``load_filter_curve`` and ``load_spectrum`` skipped a non-numeric line
  inside the data, losing a point; it now raises ``ValueError`` naming the
  file and line. Lines before the first data row are still skipped.
- ``flux_cube_tool`` skipped directories it could not search for Vega
  spectra or flux cubes silently; it now warns.

**ML**

- On a Mac with MPS, ML trains and runs on MPS (float32 on the GPU), so
  results differ from a CPU run at float32 rounding level; before, it
  crashed.
- ``extend_catalog``: no ``lookup_table.csv`` now raises
  ``FileNotFoundError`` (it extended every file as Teff 5000, log g 4.5, [M/H]
  0); a missing file, Teff, log g or [M/H] column raises ``ValueError`` (it
  defaulted them, or matched rows to files by position); a row with an
  unusable value or a missing, malformed or rejected spectrum is listed in one
  ``RuntimeError`` after the others are written (it was counted as failed and
  printed only with ``verbose``); any other error stops the run at once.
  ``MLCompleter.extend`` raises ``RuntimeError`` when any spectrum failed and
  ``FileNotFoundError`` when there was nothing to extend (it discarded the
  summary).
- ``complete_sed`` returns the SED's own samples plus points beyond its ends,
  instead of 1,000 resampled points within the range.
- ``auto_train_generator`` returns the trained ``SEDGenerator`` (it returned
  the network module); ``AutoTrainer.train_best`` returns ``(SEDGenerator,
  best_params)``; ``AutoTrainer.objective`` lost its unused ``input_dim``
  parameter. The output directory holds ``model.pt`` and a ``config.json``
  ``SEDGenerator`` reads (it held ``model_best.pt``), is created only when
  training succeeds, and the best parameters are printed. A trial in which
  every batch has a NaN loss stops the search with ``RuntimeError``.
- Removed: ``ml_optimized.ResidualBlock`` and ``SEDModel``,
  ``ml_utils.create_dataloaders`` and ``ml_utils.FluxCubeDataset``, and the
  unused ``SEDCompleter._check_combined_grid`` and ``_build_coverage_map``.
- ``train_model`` ignored keywords other than ``learning_rate``,
  ``hidden_layers``, ``dropout``, ``val_split`` and ``patience``; all now go to
  ``SEDCompleter.train``, so an unknown one raises ``TypeError``.
- A model or grid folder without ``config.json``, ``model.pt`` or
  ``flux_cube.bin`` (``SEDCompleter.load``, ``SEDCompleter.train``,
  ``SEDGenerator.train``, ``ml.model_info``) raises Python's own
  ``FileNotFoundError`` naming the missing file, instead of "Config not
  found: ...", "Model weights not found: ...", "flux_cube.bin not found in
  ..." or "Model config not found: ...". ``MLCompleter.train`` and
  ``MLGenerator.train`` given a grid folder that does not exist say "No
  flux_cube.bin found in <dir>. Run 'sed-tools rebuild' first." (it was
  "Grid not found: <dir>"), before anything is written. A failed
  ``train_model`` (``MLCompleter.train``) creates no model folder, and
  ``extend_catalog`` (``MLCompleter.extend``) creates no output folder when
  the lookup table or the model cannot be read.
- ``SEDCompleter.train`` and ``SEDGenerator.train`` saved a model when no
  epoch gave a usable loss (then crashed while plotting); they now raise
  ``RuntimeError`` before saving. ``SEDGenerator.train`` with no flux above
  1e-25 saved a NaN scaler; it now raises ``ValueError``. Non-finite grid
  parameters raise ``ValueError`` instead of ``AssertionError``. Dropped
  training samples are counted in a warning.
- The generator's menus took 0 or a negative number as an index from the end;
  they now say "Invalid selection". The ML menus warn when a lookup table
  cannot be read (a grid used to vanish from the list).
- ``list_models`` (both) catches only ``OSError`` and ``ValueError``; a
  ``config.json`` that is valid JSON but not an object raises.
- ``MLGenerator.parameter_ranges`` returned ``(0, 0)`` for ranges missing from
  a model's config; it now raises ``KeyError``.
- ``MLGenerator.generate_with_outputs`` writes to ``<model>/SED`` (it wrote
  to ``./output/SED``).

**Python API**

- ``SED.query``: a local grid whose flux cube header or lookup table cannot be
  read was listed with unknown ranges, which passed every filter; it now
  raises ``ValueError`` naming the grid.
- ``SED.local`` and ``SED.fetch``: a spectrum listed in ``lookup_table.csv``
  that cannot be read was dropped at debug level; it now raises
  ``ValueError`` naming the file.
- ``SED.fetch`` returned the grid without spectra that cleaning left
  unusable; it now raises ``RuntimeError`` listing them. Its cleaning message
  reports the converted count (it always said 0).
- ``SpectralGrid.write`` printed a failed flux cube or HDF5 build as a
  warning and returned; the error now propagates, and an HDF5 bundle with no
  ``.txt`` spectra raises ``RuntimeError``.
- ``SED.import_grid`` reported files lacking Teff, log g or [M/H], or unusable
  after cleaning, and then said "done". Spectra that cleaning cannot convert
  now stop it with ``RuntimeError`` listing them, and a parameter that only
  some headers state stops it with ``ValueError`` naming the files that lack
  it; a parameter no header states gets no column (see
  ``regenerate_lookup_table``). Its "Load with" hint names ``model_root``
  when the grid went elsewhere than the default root.
- ``SED.query`` and ``SED.fetch`` ignored the parameter bounds when every
  bound given was 0 or 0.0; they now apply them.
- ``clean_model_dir``, ``SED.fetch`` and ``SED.import_grid`` gain
  ``flux_unit=None`` as their last parameter.

**Configuration, memory and packaging**

- A malformed ``~/.sed_tools/config.toml`` was ignored (``data_dir`` fell back
  to the default); it now raises ``ValueError`` naming the file at
  ``import sed_tools``, until the file is fixed or removed. A config path that
  exists but cannot be read raises ``OSError``. On Python 3.10 without
  ``tomli`` (a declared dependency) every config file was ignored; the import
  now fails with ``ModuleNotFoundError``. ``load_toml(strict=True)`` raises
  ``ValueError`` with the path. ``config._load_toml`` is removed. A failing
  ``rmdir`` of an emptied directory when moving the data directory raises.
- Without psutil, available RAM was taken as 2 GiB on macOS, and on Linux
  without a ``MemAvailable`` line; it is now half the physical RAM, with no
  warning. This changes only memory use and chunk counts.
- An error while importing ``flux_cube_tool`` (at ``import sed_tools``) now
  surfaces as itself; 0.4.1 reported any such error as the bundled module
  missing from ``PYTHONPATH``. An error other than ``ImportError`` while
  importing matplotlib surfaces as itself too (it disabled plotting).
- ``import sed_tools.combine_stellar_atm`` works without scipy; the functions
  that need it raise ``ImportError`` naming scipy.
- ``grid_coverage`` lists the representative spectra its terminal preview
  could not plot (they were left out silently).

Version 0.4.1 (October 2026)
----------------------------

Filter metadata robustness
~~~~~~~~~~~~~~~~~~~~~~~~~~

- Keep metadata keys this version does not know. 0.4.0 treated a column-row
  field containing any unknown key as a column name, so a file written by a
  newer SED_Tools read as untagged and re-tagging appended a second field.
  Unknown keys now read normally and are written back after the known ones.
- Remove the ``filters-migrate`` command and ``Filters.migrate_metadata()``.
  Converting a whole tree of 0.3.0 files is mirror maintenance and lives with
  the NJM server tooling; SED_Tools still converts a 0.3.0 file whenever it
  fetches a cached set, downloads, tags or combines it.
- Warn when a converted curve keeps comment or blank lines that released MESA
  counts as samples, instead of treating it as repaired; the lines are left
  for the user to remove. ``filter_metadata.released_mesa_reads()`` runs the
  same check.

Version 0.4.0 (October 2026)
----------------------------

Legacy-safe filter metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Filter metadata (``FilterID``, ``DetectorType``, ``Components`` and the
  rest) is written as a third field of the ``Wavelength,Transmission`` column
  row, e.g. ``Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon``,
  with no whitespace and percent-escaped values. Version 0.3.0 wrote it as
  leading ``#`` lines; released MESA (25.12.1, 26.4.1) sizes its arrays from
  every line after the first, so each of those lines left an uninitialised
  sample at the end of the curve and corrupted zero points without a nonzero
  exit. MESA discards the column row, so curves now load exactly as before.
- Files written by 0.3.0 are still read. Downloading, tagging, combining or
  fetching a cached set moves their metadata onto the column row, keeping
  every sample row byte for byte. ``sed-tools filters-migrate`` /
  ``Filters.migrate_metadata()`` repairs a whole tree offline. A curve with
  no column row is left as it is (or restored, if 0.3.0 tagged it), since
  MESA would otherwise read a sample it has always discarded.
- Regression tests transcribe MESA 26.4.1's ``load_filter`` and its
  ``plot_unit_test`` loader and check the output of every writer against them
  and against pandas, ``csv``, ``np.loadtxt`` and astropy.

Public terminology
~~~~~~~~~~~~~~~~~~

Use "spectral grids" for parameterised collections and "model spectrum"
for an individual synthetic spectrum across documentation, CLI help,
menus and API descriptions. Add ``sed-tools grids``, ``--grids`` and
``--grid`` as preferred CLI names, with the existing commands and options
retained as aliases. Python exposes ``SpectralGrid``, ``SpectralGridInfo``,
``sed.grid``, ``sed.available_grids()`` and ``find_grids`` alongside the existing names. Storage paths
and established keyword arguments remain compatible.

Filter availability and composition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Accept comma-separated facility numbers and ranges directly in the facility
  picker. Multiple facilities download all their instruments without further
  selection, confirmation or component prompts; one facility opens its instruments.
- Remove duplicate validation and blanket exception wrappers. Handle network
  failures at source boundaries and let programming and file-write errors
  reach the caller. Atmosphere cache lookup no longer uses exceptions for
  ordinary cache misses.
- Consolidate source selection, component recovery and atmosphere recovery
  in a shared filter-library workflow used by the CLI and Python API.
- Add ``Filters.inventory()`` / ``sed-tools filters-inventory`` to discover
  the union of SVO, NJM, installed and registered instruments, retaining
  source errors and explicit ``unreviewed`` component status.
- Report missing component files and recipes available for individual bands;
  inspect SVO metadata when NJM availability information is unavailable.
- Support direct CLI instrument requests, selected bands, explicit detector
  conventions and opt-in large original-source downloads through both interfaces.
  Detector overrides create derived copies and preserve the original convention.
- Validate component contents, reject additions to unresolved instrument
  throughput, record physical factors separately from recipe selections, and
  preserve existing products when a replacement cannot be completed.
- Recover missing atmosphere data from registered original sources; restrict
  SkyCalc recovery to the requested site and conditions and reject ambiguous
  PWV selection. Track expected SVO bands across partial downloads.

Version 0.3.0 (October 2026)
----------------------------

Optical Path and Detector Awareness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Passbands now track the physical elements included along the optical path:
the site's atmosphere, telescope/instrument optics, filter transmission and
detector quantum efficiency (QE). Previously, downloaded curves were used
as a single throughput and photometric integration treated every detector
as energy-counting. The new metadata distinguishes the curve's included
components from its photon- or energy-counting response convention.

``Components`` headers and instrument manifests describe published contents,
available factors and provenance; ``DetectorType`` and
``DetectorTypeSource`` record the integration convention and how it was
identified. Separate factors are available only where supported by the
source data; unresolved instrument contributions and unknown contents are
not presented as independently recoverable elements.

Existing collections can be inspected with
``sed-tools filters-detector --dry-run`` and tagged with
``sed-tools filters-detector``. Unidentified curves remain explicitly
``assumed`` energy-counting. Published passbands remain the default;
automatic discovery skips component and product subdirectories, and a
composed product must be selected explicitly. Tagging and composition do
not require rebuilding flux cubes, but photometry must be recomputed to
use corrected detector weights.

New Features
~~~~~~~~~~~~

**Photon- vs energy-counting filters** (``filter_metadata.py``, ``flux_cube_tool.py``)
   Filter files now carry a ``# DetectorType: energy|photon`` header (with
   ``FilterID``, ``DetectorTypeSource`` and ``WavelengthUnit``). SVO and NJM
   downloads write it; ``sed-tools filters-detector`` /
   ``Filters.tag_detector_types()`` backfill existing files by SVO filter ID or
   by matching the curve against SVO records. Band averages and computed Vega
   zero points weight photon-counting curves by ``T·λ`` (Bessell & Murphy 2012,
   eq. A9). Previously every curve was treated as energy-counting, e.g. a
   0.035 mag error in Gaia DR3 G. Synthetic Vega zero points now reproduce
   SVO's to <1e-4 mag for Gaia G/BP/RP, JWST NIRCam, Johnson U/V and TESS.

**Separable filter components** (``filter_components.py``, ``component_sources/``)
   Filter bandpass, optics, detector QE and telluric atmosphere can now be
   requested separately or combined (``Filters.fetch(..., components=...,
   atmosphere=...)``, ``sed-tools filters-info`` / ``filters-compose``).
   Published curves stay where MESA reads them; components live in
   ``components/``, composed sets in ``products/<recipe>/`` (each a MESA
   instrument directory), tellurics in ``atmospheres/<site>/``. Published
   curves record their contents from SVO (``# Components:``). Builders:
   Argus (reproduces ArgusSim to 2e-4 mag), Rubin/LSST (reproduces Rubin's
   hardware and total curves exactly) and an ESO SkyCalc telluric grid.
   Each instrument is composed only from its own components and its own
   site's atmosphere (never another instrument's or site's); composition
   also refuses to double count, to extrapolate components, and to add an
   atmosphere to space/airborne instruments. ``build_all_products`` writes
   every with/without variant.

**Component sources** (``component_sources/``)
   Builders for HST (synphot graph tables; ~340 bands), JWST NIRCam/NIRISS/
   MIRI (Pandeia 4.0), Subaru HSC, DECam (DES), VISTA (ESO) and ZTF, plus
   automatic use of SVO's filter-only sibling curves (57 instrument groups)
   and an explicit record of instruments whose teams publish totals only.
   Validated against SVO's curves (synthetic photometry of hot and cool
   black bodies); differences are documented (e.g. SVO truncates HST UV red
   leaks). Components are guarded against percent-scaled inputs, and each
   source's own out-of-range convention ("zero"/"edge") is recorded.

Bug Fixes
~~~~~~~~~

**Wavelength unit mis-inference** (``flux_cube_tool.py``)
   Files without a unit header were read as nanometres whenever their largest
   wavelength was below 50,000, so essentially every optical/NIR filter curve
   in Angstrom (Gaia, Johnson, 2MASS, TESS, ...) and any spectrum ending below
   5 microns was stretched by 10x in wavelength. Angstrom is now assumed
   unless the reddest point lies below 1000 (then nm, um, m). Unit headers
   accept common spellings (``Angstroms``, ``Å``, ``microns``, ``µm``); an
   unrecognised unit falls back to inference instead of being silently
   treated as Angstrom. ``load_filter_curve`` and ``load_spectrum`` take a
   ``wavelength_unit=`` override, and a warning is logged whenever the unit
   has to be guessed.

Version 0.1.0 (March–April 2026)
----------------------------------

Initial development sprint covering core pipeline construction, bug fixes,
audit infrastructure, and data quality corrections across all installed
stellar spectral grids.

Bug Fixes
~~~~~~~~~

**Flux cube axis mismatch** (``flux_cube_tool.py``)
   ``FluxCube.from_file`` was reshaping the flat binary buffer as
   ``(nt, nl, nm, nw)`` — the exact inverse of the ``(nw, nm, nl, nt)``
   layout written by ``precompute_flux_cube.py`` and ``combine_stellar_atm.py``.
   Every interpolation result in the codebase was operating on scrambled axes,
   producing wild oscillations and negative flux values at runtime.
   Fixed by reshaping as ``(nw, nm, nl, nt)`` and transposing back to
   ``(nt, nl, nm, nw)``.

**Double normalisation** (``combine_stellar_atm.py``)
   ``renorm_to_sigmaT4`` was being called on spectra already standardised by
   ``spectra_cleaner.py``, causing flux to be rescaled a second time.
   Removed the redundant call; ``spectra_cleaner.py`` is now the sole
   authority for unit standardisation.

**Grid index snapping** (``combine_stellar_atm.py``)
   Three uses of ``np.searchsorted`` (floor behaviour) replaced with
   ``np.argmin(np.abs(...))`` for correct nearest-neighbour snapping to
   grid points.

**Divergent unit conversion path** (``sed_unit_converter.py``)
   A ``/ wl_factor`` step absent from ``spectra_cleaner.py`` was incorrectly
   rescaling flux by factors of 10 or more depending on wavelength unit.
   Removed to align both conversion paths.

**``EvaluatedSED`` missing attribute properties** (``models.py``)
   Parameters were stored in a ``metadata`` dict rather than as direct
   attributes, causing ``AttributeError`` when accessing ``teff``, ``logg``,
   ``metallicity``, ``wl``, or ``fl`` on an interpolated spectrum.
   Added these as properties reading from ``self.metadata``.

**NextGen T ≥ 5000 K flux 100× too large** (``spectra_cleaner.py``)
   Confirmed as a bug in the SVO NextGen catalogue: hot-star entries were
   submitted with flux 100× too large relative to cool stars.
   Fixed by a post-conversion bolometric renormalisation step: if the
   bolometric ratio deviates more than 3× from the expected blackbody
   integral over the file's wavelength range — and that range covers ≥ 5 %
   of the total σT⁴ — the flux is rescaled by the measured ratio.

**``spectra_cleaner.py`` status accounting** (``spectra_cleaner.py``)
   The ``converted_renormed`` status produced by the renorm step was not
   present in the summary dictionary, causing renormed files to be counted
   as errors. Fixed by stripping the ``_renormed`` suffix before routing
   to the summary counter.

**MSG wavelength recovery accepting index sequences** (``msg_spectra_grabber.py``)
   ``_recover_wavelengths`` was falling through to a global HDF5 dataset
   scan and accepting integer index sequences (0, 1, 2, …) as wavelength
   arrays, producing pixel-index wavelength grids for ``sg-BSTAR2006-low``.
   Fixed by introducing ``_is_physical_wavelength()`` validation applied at
   every step of the recovery chain.  A new step 3 searches top-level HDF5
   datasets, where MSG sometimes stores the shared wavelength grid.  The
   global fallback scan now only accepts arrays that pass physical validation.

**Memory crash on large flux cubes** (``grid_densifier.py``)
   Full in-memory allocation of BT-Settl-scale flux cubes (~174 GiB) caused
   system lockups on RHEL.  Fixed by switching to ``np.memmap`` for both
   source and destination arrays, computing blackbody scale factors
   row-by-row, and writing the output file header first then memory-mapping
   the flux region directly on disk.

New Modules
~~~~~~~~~~~

**``sed_tools/_resample.py``**
   Single authoritative resampling function used by ``precompute_flux_cube.py``,
   ``combine_stellar_atm.py``, and ``grid_densifier.py``.  Replaces three
   separate ad-hoc ``np.interp`` calls with inconsistent edge behaviour.
   Within wavelength coverage: log-linear interpolation.
   Outside coverage: zero-fill (no invented flux).

**``sed_tools/grid_densifier.py``**
   Solves stair-stepping artefacts in MESA photometry caused by large Teff
   gaps between grid points (e.g. ~9 000 K in the tmap grid).  Acts as a
   thin wrapper around ``SEDGenerator``, iterating over new Teff values and
   calling ``generator.generate(teff, logg, meta)`` at each node.
   A blackbody fallback (Planck function normalised to the nearest real
   SED's bolometric flux) is used when no ML model is available or the
   requested Teff falls outside the generator's training range.

**``scripts/audit_pipeline.py``**
   Comprehensive pipeline audit script.  For every installed spectral grid, checks:

   - ``units_standardized = True`` header flag on raw files
   - Correct wavelength unit (Å) and flux unit (erg cm⁻² s⁻¹ Å⁻¹)
   - Bolometric ratio of raw files against the blackbody integral over the
     file's actual wavelength coverage (coverage-aware, not full σT⁴)
   - Wien peak position sanity, with exemptions for UV/EUV opacity-dominated
     hot compact objects (``WIEN_UV_OPACITY_WL_THRESHOLD = 1500 Å``) and
     band-dominated cool stars (Teff < 1 500 K)
   - Negative flux counts
   - Wavelength coverage
   - Raw vs cube consistency using a tight-tolerance matched-pair comparison:
     for each raw wavelength the nearest cube grid point is found via
     ``np.searchsorted``; the pair is only included if the distance is less
     than 1 % of the minimum raw grid spacing — no interpolation on either
     side, eliminating false positives from molecular band features
   - Collision detection and ``fluxcube_library/`` strategy reporting
   - Sparse-grid detection (cube bolometric check skipped if < 50 % of
     sampled nodes are populated)

   Exempt sets: ``BOL_CHECK_EXEMPT = {grams_cgrid, grams_ogrid, bbody}``,
   ``WIEN_CHECK_EXEMPT = {grams_cgrid, grams_ogrid}``.

   Also generates ``make_raw_cube_diag_plots()``: a 3-panel diagnostic figure
   (SED overlay with bad points marked, relative error, distance from raw to
   nearest cube grid point) for any spectral grid with genuine raw-vs-cube failures.

Pipeline Changes
~~~~~~~~~~~~~~~~

**``precompute_flux_cube.py``**
   Rewritten to support extra axes.  With no extra axes: behaviour is
   identical to the original.  With extra axes present: groups files by
   unique combination, builds a mean cube, per-variant ``fluxcube_library/``
   cubes, and ``index.csv``.  Uses a running sum/count accumulator for the
   mean — single-pass and RAM-efficient.

Audit Results
~~~~~~~~~~~~~

All installed stellar spectral grids pass the full audit suite
(12 PASS / 0 FAIL).  Key findings from the audit process:

- **Husfeld and tmap2 Wien failures** confirmed as false positives:
  UV/EUV atmospheric opacity in hot compact objects physically shifts the
  apparent SED peak redward of the Planck prediction.  Not a unit error.
  Resolved by ``WIEN_UV_OPACITY_WL_THRESHOLD``.

- **NextGen2 raw vs cube mismatch** confirmed as an audit methodology
  artefact: interpolating onto a union wavelength grid caused disagreement
  at molecular band features.  Resolved by the tight-tolerance matched-pair
  comparison described above.

Outstanding Issues
~~~~~~~~~~~~~~~~~~

- **bbody**: Raw files store B\ :sub:`λ` (specific intensity) instead of
  π × B\ :sub:`λ` (surface flux).  Bolometric ratio is off by 1/π.
  Fix requires changes to the bbody generation code.

- **sg-BSTAR2006-low**: HDF5 file has no ``specsource`` group; the grabber
  returns no metadata.  Structure must be inspected before the grabber can
  be fixed.

- **``sed_tools/_resample.py`` docstring**: The module-level docstring
  incorrectly states that extrapolation outside wavelength coverage uses
  a blackbody-scaled fill.  The actual implementation uses zero-fill.
  Docstring needs correcting.
