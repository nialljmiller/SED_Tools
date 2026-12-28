"""Filters, as one test that walks named rows: the filter API and pickers, NJM's catalogue,
display colours, components and atmosphere sites, detector types, the filter library with NJM or SVO down or
failing, the SVO browser, the curve format released MESA reads, and wavelength units.

Each row is one old test, or one case of a parametrized one, under the old name without ``test_``, in the old
order within its table. ``@row`` adds a scenario as the row named after it; a ``name: data`` table runs through
its check. NJM, SVO and the original sources are stand-ins: no row uses the network.
"""

from __future__ import annotations

import colorsys
import csv
import hashlib
import json
import logging
import math
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
import requests
from astropy.io import ascii
from numpy.testing import assert_allclose

import sed_tools.filters.properties as fp
from sed_tools import cli
from sed_tools.api import Filters
from sed_tools.cli.filters import _fetch_instrument, review_detector_types
from sed_tools.component_sources import catalog
from sed_tools.component_sources._common import DerivedCurve, SiteAtmosphere, write_site
from sed_tools.component_sources.catalog import name_key
from sed_tools.filters import curve_metadata as fm, library as filters_library, njm as filters_njm, svo as filters_svo
from sed_tools.filters.combine import combine_filter_sets, write_filter_index
from sed_tools.filters.compose import (ATMOSPHERE, FILTER, OPTICS, QE, AtmosphereGrid, AtmosphereSpec,
                                       ComponentCoverageError, ComponentError, Curve, InstrumentManifest, add_component,
                                       atmosphere_file, build_product, compose_band, multiply_curves, parse_components,
                                       read_curve, resolve_atmosphere)
from sed_tools.filters.curve_metadata import (ENERGY, PHOTON, SOURCE_ASSUMED, SOURCE_INFERRED, SOURCE_SVO,
                                              SOURCE_SVO_MATCH, SVOFilterRecord, SVOUnreachableError,
                                              format_metadata_field, has_column_row, migrate_filter_file,
                                              migrate_filter_tree, normalize_detector_type, read_filter_header,
                                              released_mesa_reads, tag_filter_file, tag_filter_tree, write_filter_file,
                                              write_filter_header)
from sed_tools.filters.display import display_colors, instrument_colors, true_color, visible_fraction
from sed_tools.filters.library import FilterLibrary
from sed_tools.filters.manifest import check_sets, set_problems
from sed_tools.filters.names import instrument_catalogue, load_instrument_catalogue
from sed_tools.filters.njm import NJMFilterGrabber, SetDownload, drop_unlisted_bands
from sed_tools.filters.njm_catalogue import (SPECTRUM_COPIES, CatalogueError, FilterCatalogue, cache_root,
                                             format_citations)
from sed_tools.filters.properties import (AB_JY, curve_properties, extinction_law, extinction_ratio, filter_properties,
                                          load_vega, properties_record)
from sed_tools.filters.svo import Facility, FilterRow, Instrument, SVOFilterBrowser
from sed_tools.photometry import infer_unit_from_values, load_filter_curve, load_spectrum, load_two_column_file
from sed_tools.ui_utils import prompt_choice

from support import (CURVE, NJM, STALE, WL, Resp, Session, answer, atmosphere_site, derived, gauss, narrow_terminal,
                     njm_index, published_set, run_cli, scenarios, team_site)

SCENARIOS, row = scenarios()
NJM_OFFLINE, njm_offline_row = scenarios()
DEFAULT_SVO, default_svo_row = scenarios()

def test_filters(rows):
    rows(SCENARIOS)
    rows(SOURCES, _sources)
    rows(NJM_OFFLINE, _offline_then)
    rows(DEFAULT_SVO, _default_svo_then)
    rows(QUERY_LOCAL, _query_local)
    rows(BULK_DOWNLOAD, _bulk_download)
    rows(PICKER, _picker)
    rows(PUBLISHED_WITH_ATMOSPHERE, _published_with_atmosphere)
    rows(CONVERT_TO_ENERGY, _convert_to_energy)
    rows(COVERAGE_ERROR, _coverage_error)
    rows(COMPONENTS_WITHOUT_A_BUILDER, _components_without_a_builder)
    rows(OUTAGE_ANNOUNCED_ONCE, _outage_announced_once)
    rows(FETCH_INFO_AND_COMPOSE, _fetch_info_and_compose)
    rows(CLI_OLD_SPELLING, _cli_old_spelling)
    rows(BUNDLED_AVAILABILITY, _bundled_availability)
    rows(ARCHIVED_COPIES_APART, _archived_copies_apart)
    rows(RELEASED_MESA_CHECK, _released_mesa_check)
    rows(MIRROR_DOWNLOAD, _mirror_download)
    rows(INFER_UNIT, _infer_unit)
    rows(FILTER_CURVE_UNIT, _filter_curve_unit)
    rows(VEGA_PROPERTIES_STATING_NONE, _vega_properties_stating_none)


# ======================================================================
# What the rows share: files, NJM, SVO, the bundled catalogue
# ======================================================================
def put(directory, files):
    """Write ``files`` {name: text} into ``directory``, made if missing; return the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text)
    return directory


def write_set(directory, bands, *, index=None, manifest_bands=None, archived=None, text=CURVE):
    """An installed set: a curve per band, the MESA index (``index``, or the bands) and a manifest."""
    put(directory, {f"{band}.dat": text for band in bands})
    (directory / directory.name).write_text("".join(f"{b}.dat\n" for b in (index if index is not None else bands)))
    data = asdict(InstrumentManifest(directory.parent.name, directory.name, list(manifest_bands or bands)))
    if archived is not None:
        data["archived_bands"] = archived
    (directory / "manifest.json").write_text(json.dumps(data))
    return directory


def njm_up(t, tags=False):
    """NJM answers, and its grabber neither pauses nor, unless ``tags``, tags the curves it saves."""
    t.mp.setattr(NJMFilterGrabber, "_check_availability", lambda self: True)
    t.mp.setattr("sed_tools.filters.njm.time.sleep", lambda seconds: None)
    if not tags:
        t.mp.setattr("sed_tools.filters.njm.tag_filter_file", lambda *a, **k: None)


def njm_filters(t, root, files, tags=False):
    """An NJMFilterGrabber under ``root`` (NJM up, see njm_up) whose NJM serves ``files``, paths under the mirror."""
    njm_up(t, tags)
    grabber = NJMFilterGrabber(base_dir=str(root))
    grabber.session = Session(files, base=NJM)
    return grabber


#: An NJMFilterGrabber that found NJM down: it asks nothing and lists nothing.
NJM_DOWN = SimpleNamespace(is_available=lambda: False, fetch_manifest=lambda f, i: None,
                           discover_filters=lambda f, i: [])


def mirror(get, available=True):
    """NJM's client as FilterCatalogue uses it: ``get(url, **kwargs)`` answers each request."""
    return SimpleNamespace(base_url=NJM, is_available=lambda: available, _get=get)


def library_with(root, mirror=None, svo=None):
    """A FilterLibrary under ``root`` asking these NJM and SVO clients (its own where None)."""
    library = FilterLibrary(root)
    if mirror is not None:
        library.mirror = mirror
    if svo is not None:
        library.svo = svo
    return library


def raising(exc):
    """A stand-in that raises ``exc`` whatever it is given."""
    def fail(*args, **kwargs):
        raise exc
    return fail


def bundled(t, catalogue=None):
    """Make ``catalogue`` {facility: {instrument: entry}} the instrument catalogue bundled with sed_tools."""
    facilities = {fac: {"instruments": insts} for fac, insts in (catalogue or {}).items()}
    t.mp.setattr(filters_library, "load_instrument_catalogue", lambda: instrument_catalogue(facilities))


DR2 = {"svo_instruments": ["GAIA/GAIA2"], "bands": ["BP", "G", "RP"],
       "svo_bands": {"GAIA/GAIA2": ["G", "Gbp=BP", "Grp=RP"]}}
GAIA = {"DR2": {"description": "Gaia DR2 passbands (Evans et al. 2018)", **DR2},
        "GAIA": {"description": "Gaia DR3 passbands", "svo_instruments": ["GAIA/GAIA3"],
                 "bands": ["G", "Gbp", "Gbp_bright", "Gbp_faint", "Grp", "Grvs"],
                 "svo_bands": {"GAIA/GAIA3": ["G", "Gbp", "Grp", "Grvs"]}},
        "GAIA0": {"svo_instruments": ["GAIA/GAIA0"], "bands": ["G"], "svo_bands": {"GAIA/GAIA0": ["G"]}}}


def svo_stub(facilities, instruments, *, down=False):
    """An SVO stand-in: ``facilities`` {key: text}; ``instruments`` {facility: {key: text}}."""
    def check():
        if down:
            raise RuntimeError("Failed to fetch SVO index: connection refused")

    def list_facilities():
        check()
        return [Facility(key, key, text) for key, text in facilities.items()]

    def list_instruments(key):
        check()
        return [Instrument(key, name, name, text) for name, text in instruments.get(key, {}).items()]

    return SimpleNamespace(list_facilities=list_facilities, list_instruments=list_instruments)


def svo_browser(root, filters, *, detector="photon"):
    """A real SVOFilterBrowser whose listings and curves come from ``filters`` {(facility, instrument): [band]}."""
    browser = SVOFilterBrowser(base_dir=str(root))
    browser.list_facilities = lambda: [Facility(f, f) for f in sorted({f for f, _ in filters})]
    browser.list_instruments = lambda fac: [Instrument(fac, i, i) for f, i in filters if f == fac]
    browser.list_filters = lambda fac, inst: [FilterRow(f"{fac}/{inst}.{b}", b, fac, inst, "")
                                              for b in filters[(fac, inst)]]
    curve = SimpleNamespace(wavelength=np.array([4000.0, 5000.0, 6000.0]), transmission=np.array([0.0, 1.0, 0.0]),
                            detector_type=detector, wavelength_unit="Angstrom", components="Filter")
    browser.saved = []
    browser.metadata_client = SimpleNamespace(get_filter=lambda fid: browser.saved.append(fid) or curve)
    return browser


def svo_record(filter_id, detector_type, wl, tr, components=None):
    return SVOFilterRecord(filter_id, detector_type, np.asarray(wl), np.asarray(tr), "Angstrom", components)


class SVOClient:
    """An offline SVOMetadataClient: ``records`` {filter ID: record}, ``fail`` {filter ID: exception to raise},
    and ``listing``, what every facility lists."""

    def __init__(self, records=None, fail=None, listing=()):
        self.records, self.fail, self.listing = records or {}, fail or {}, list(listing)

    def get_filter(self, filter_id):
        if filter_id in self.fail:
            raise self.fail[filter_id]
        return self.records.get(filter_id)

    def facility_filter_ids(self, facility):
        return self.listing


class SVOSession:
    """A requests session for SVOMetadataClient: every answer is ``content`` with ``status``, or ``error`` raised.
    ``calls`` lists (url, keyword arguments)."""

    def __init__(self, content=b"", status=200, error=None):
        self.content, self.status, self.error, self.headers, self.calls = content, status, error, {}, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error is not None:
            raise self.error
        return Resp(self.content, self.status)


def labels(result, *more):
    """Each picker entry's label and sources, and the ``more`` fields named."""
    return [(e["label"], e["sources"], *(e[key] for key in more)) for e in result["entries"]]


def components_camera(root, ground_based=False):
    """Test/Camera: published g and r (filter+optics+qe), a filter component per band and a shared QE."""
    directory = root / "Test" / "Camera"
    directory.mkdir(parents=True)
    for band in ("g", "r"):
        write_filter_file(directory / f"{band}.dat", [4000., 5000., 6000.], [0.2, 0.8, 0.2],
                          detector_type=PHOTON, source="svo", wavelength_unit="Angstrom",
                          extra={"Components": "filter+optics+qe"})
    manifest = InstrumentManifest.load(directory)
    if ground_based:
        manifest.ground_based = True
    for band in ("g", "r"):
        add_component(directory, "filter", [4000., 5000., 6000.], [0.1, 1., 0.1], band=band, manifest=manifest)
    add_component(directory, "qe", [3000., 7000.], [0.8, 0.6], manifest=manifest)
    manifest.save(directory)
    return directory


# ======================================================================
# The filter API: installed sets and combined sets
# ======================================================================
QUERY_LOCAL = {
    "filters_query_local_ignores_empty_filter_dirs": ({"WISE": "W1.dat\nW2.dat\n"}, []),
    "filters_query_local_reports_dat_filter_dirs": (
        {"W1.dat": "Wavelength,Transmission\n1,1\n", "W2.dat": "Wavelength,Transmission\n2,1\n"},
        [{"facility": "WISE", "instrument": "WISE", "n_filters": 2, "is_local": True}]),
}


def _query_local(t, files, expected):
    """An installed set is a folder of curves; an index file alone is none."""
    put(t.tmp / "WISE" / "WISE", files)
    put(t.tmp, {"README": ""}), put(t.tmp / "WISE", {"notes.txt": ""})  # files beside the sets are no sets
    t.mp.setattr(Filters, "_filter_root", t.tmp)
    assert Filters.query(include_local=True, include_remote=False) == expected
    assert Filters.query(facility="wise", include_local=True, include_remote=False) == expected
    assert Filters.query(facility="Other", include_local=True, include_remote=False) == []
    t.mp.setattr(Filters, "_filter_root", t.tmp / "missing")
    assert Filters.query(include_local=True, include_remote=False) == []


@row
def combine_renamed_band_has_no_dot_before_dat(t):
    # MESA names a band after the text before the first dot of its file name:
    # Old_Sony.A200_V.dat would become the column "Old_Sony".
    for facility in ("Cameras", "Old"):
        put(t.tmp / facility / "Sony.A200", {"V.dat": f"Wavelength,Transmission\n{len(facility)},1\n"})
    out = Filters.combine("Combined/Sony", t.tmp / "Cameras/Sony.A200", t.tmp / "Old/Sony.A200", filter_root=t.tmp)
    names = sorted(p.name for p in out.glob("*.dat"))
    assert names == ["Old_SonypA200_V.dat", "V.dat"]
    assert all("." not in name[: -len(".dat")] for name in names)
    assert (out / "Sony").read_text().splitlines() == names
    assert (out / "Old_SonypA200_V.dat").read_text() == "Wavelength,Transmission\n3,1\n"
    # Run again, each curve finds its own earlier copy: no band is added twice.
    Filters.combine("Combined/Sony", t.tmp / "Cameras/Sony.A200", t.tmp / "Old/Sony.A200", filter_root=t.tmp)
    assert sorted(p.name for p in out.glob("*.dat")) == names and (out / "Sony").read_text().splitlines() == names
    # A third V from another Old/Sony.A200, given as its curve: the made name is taken too, so it gets _2. A folder
    # holding one set is that set; a facility or instrument names the output folder under the filter root.
    third = put(t.tmp / "x" / "Old" / "Sony.A200", {"V.dat": "Wavelength,Transmission\n9,1\n"}) / "V.dat"
    out = Filters.combine("Sony", t.tmp / "Cameras", t.tmp / "Old/Sony.A200", third, filter_root=t.tmp,
                          facility="Mine")
    assert out == t.tmp / "Mine" / "Sony"
    assert sorted(p.name for p in out.glob("*.dat")) == ["Old_SonypA200_V.dat", "Old_SonypA200_V_2.dat", "V.dat"]
    assert (out / "Old_SonypA200_V_2.dat").read_text() == "Wavelength,Transmission\n9,1\n"


@row
def combine_leaves_out_archived_and_unlisted_copies(t):
    # As NJM serves Euclid/NISP: H_svo is under archived_bands. Y_old is a copy
    # the index does not list and the manifest does not archive.
    nisp = put(t.tmp / "Euclid" / "NISP", {
        **{f"{band}.dat": "Wavelength,Transmission\n1,1\n" for band in ("H", "Y", "H_svo", "Y_old")},
        "NISP": "H.dat\nY.dat\n", "manifest.json": json.dumps(
            {"facility": "Euclid", "instrument": "NISP", "bands": ["H", "Y"], "archived_bands": {"H_svo": {}}})})
    # Without an index file, every curve but the archived ones.
    bessell = put(t.tmp / "Generic" / "Bessell", {
        **{f"{band}.dat": "Wavelength,Transmission\n2,1\n" for band in ("B", "B_svo")}, "manifest.json": json.dumps(
            {"facility": "Generic", "instrument": "Bessell", "bands": ["B"], "archived_bands": ["B_svo"]})})
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.filters.combine"):
        out = Filters.combine("Combined/NISPB", nisp, bessell, filter_root=t.tmp)
    assert sorted(p.name for p in out.glob("*.dat")) == ["B.dat", "H.dat", "Y.dat"]
    assert (out / "NISPB").read_text().splitlines() == ["B.dat", "H.dat", "Y.dat"]
    assert "leaving out Y_old.dat, which its index file NISP does not list" in t.caplog.text
    assert "H_svo" not in t.caplog.text and "B_svo" not in t.caplog.text


@row
def a_failed_combine_writes_nothing(t):
    # The folder was made and curves copied before the checks: a failure left a set with no MESA index file.
    inst = put(t.tmp / "Generic" / "Johnson", {"B.dat": "Wavelength,Transmission\n1,1\n", "Johnson": "B.dat\nV.dat\n"})
    good = put(t.tmp / "Generic" / "Good", {"U.dat": "Wavelength,Transmission\n1,1\n"})
    other = put(t.tmp / "Generic" / "Other", {"U.dat": "Wavelength,Transmission\n2,1\n"})
    with pytest.raises(FileNotFoundError, match="lists V.dat, not found in"):
        Filters.combine("Combined/J", good, inst, filter_root=t.tmp)
    with pytest.raises(FileNotFoundError, match="Could not find .dat filters for input: nope"):
        Filters.combine("Combined/J", good, "nope", filter_root=t.tmp)
    with pytest.raises(FileExistsError, match="conflict while combining: U.dat"):
        Filters.combine("Combined/J", good, other, on_conflict="error", filter_root=t.tmp)
    assert list((t.tmp / "Combined").iterdir()) == []
    out = Filters.combine("Combined/J", good, filter_root=t.tmp)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileNotFoundError):  # an existing set is left as it was
        Filters.combine("Combined/J", other, inst, filter_root=t.tmp)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before == {
        "U.dat": b"Wavelength,Transmission\n1,1\n", "J": b"U.dat\n"}
    with pytest.raises(ValueError, match="No .dat filter files were found"):
        combine_filter_sets("Combined/J", [], filter_root=t.tmp)
    # Putting the finished set in place fails: the set that was there is put back.
    rename = Path.rename
    t.mp.setattr(Path, "rename", lambda self, target: raising(OSError("disk full"))()
                 if self.parent.name.startswith(".combine-") and self.name == "J" else rename(self, target))
    with pytest.raises(OSError, match="disk full"):
        Filters.combine("Combined/J", other, on_conflict="overwrite", filter_root=t.tmp)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


# ======================================================================
# Choosing several facilities, and the picker's input
# ======================================================================
BULK_DOWNLOAD = {
    "multiple_facilities_download_every_instrument_piped_without_prompts": (False, ["1-3"]),  # as in 0.4.1
    "multiple_facilities_download_every_instrument_terminal_after_one_confirmation": (True, ["1-3", "y"]),
}


def _bulk_download(t, terminal, answers):
    """Several facilities chosen: every instrument of each is downloaded, after one confirmation at most."""
    cameras = [{"key": "Camera1", "label": "Camera1"}, {"key": "Camera2", "label": "Camera2"}]
    t.mp.setattr(FilterLibrary, "facilities", lambda self: {
        "entries": [{"key": name, "label": name} for name in ("A", "B", "C")], "errors": []})
    t.mp.setattr(FilterLibrary, "instruments", lambda self, facility: {"entries": cameras, "errors": []})
    fetched, offered = [], []
    # The browser downloads with its own library.
    t.mp.setattr(FilterLibrary, "published", lambda self, f, i: fetched.append((f, i)) or t.tmp / f / i)
    t.mp.setattr(cli.filters, "_offer_composition", offered.append)
    # What the browser describes before asking to download (Filters.available, NJM's catalogue entry).
    t.mp.setattr(FilterLibrary, "available", lambda self, facility, instrument, remote=True: {
        "facility": facility, "instrument": instrument, "bands": ["V"], "published": "filter",
        "published_bands": {}, "components": [], "partial_components": {}, "component_status": None,
        "errors": [], "atmosphere": False, "platform": "ground", "variants": {}})
    t.mp.setattr(cli.filters, "_catalogue_entry", lambda *a, **k: {"info": None, "properties": None, "errors": []})
    t.mp.setattr("sys.stdin", SimpleNamespace(isatty=lambda: terminal))
    answers = iter(answers)  # Any further confirmation, instrument or component prompt would fail.
    t.mp.setattr("builtins.input", lambda prompt="": next(answers))
    cli.run_filters_flow(str(t.tmp))
    assert next(answers, None) is None  # every answer was asked for
    assert fetched == [(facility, instrument) for facility in ("A", "B", "C") for instrument in ("Camera1", "Camera2")]
    assert offered == []


PICKER = {"picker_reprompts_on_out_of_range_selection": (["1,99", "1,3"], [0, 2]),
          "picker_id_command_returns_a_multi_selection": (["id 2"], [1])}


def _picker(t, replies, chosen):
    answer(t.mp, *replies)
    assert prompt_choice(["A", "B", "C"], "Facilities", multi=True) == chosen


# ======================================================================
# NJM's catalogue: search, the cache, citations, filters-info, plots
# ======================================================================
def band(pivot, fwhm, detector="photon", ab=0.1):
    return {"WavelengthPivot": pivot, "FWHM": fwhm,
            "WavelengthMin": pivot - 0.75 * fwhm, "WavelengthMax": pivot + 0.75 * fwhm,
            "DetectorType": detector, "ABminusVega": ab, "DisplayColor": "#123456"}


SVO_ACK = {"for": "SVO Filter Profile Service", "text": "This research has made use of the SVO FPS.",
           "references": ["bibcode:2012ivoa.rept.1015R"], "applies_to": "curves and metadata"}


def catalogue_files(generated="2026-10-26T10:00:00"):
    """NJM's index.json, Fac/Cam's and Other/IR's properties.json and info.json, and Vega; Fac/Old has none."""
    index = {"generated": generated, "filters": {
        "facilities": ["Fac", "Other"],
        "properties_definitions": {"units": {"WavelengthPivot": "Angstrom", "FWHM": "Angstrom"},
                                   "vega_spectrum": {"url": "vega/vega_flam.csv"}},
        "facilities_detailed": {
            "Fac": {"instruments": {
                "Cam": {"filters": ["g", "r", "i"], "detector_types": {"photon": 3},
                        "properties": "properties.json", "info": "info.json"},
                "Old": {"filters": ["U"], "detector_types": {"energy": 1}, "properties": None, "info": None},
            }},
            "Other": {"instruments": {
                "IR": {"filters": ["J", "K"], "detector_types": {"energy": 2},
                       "properties": "properties.json", "info": "info.json"},
            }},
        }}}
    cam_props = {"bands": {"g": band(4800, 1200), "r": band(6200, 1300, ab=None), "i": band(7600, 1500, ab=0.4)},
                 "definitions": {}}
    ir_props = {"bands": {"J": band(12400, 2100, "energy", 0.9), "K": band(21600, 2800, "energy", 1.85)},
                "definitions": {}}
    cam_info = {
        "schema": 1, "facility": "Fac", "instrument": "Cam", "description": "A camera.",
        "licence": {"redistribution": "public", "terms": "Free to use.", "url": "https://fac.invalid/terms"},
        "references": ["bibcode:2020Cam.....1A", "bibcode:2021gband...2B", "bibcode:2012ivoa.rept.1015R"],
        "acknowledgements": [{"for": "Fac", "text": "We thank   Fac.", "references": [], "applies_to": "all bands"},
                             SVO_ACK],
        "bands": {"g": {"Description": "Cam g", "MagSys": "AB", "references": ["bibcode:2021gband...2B"]},
                  "r": {"Description": "Cam r", "MagSys": "AB", "references": []},
                  "i": {"Description": "Cam i", "MagSys": "AB", "references": []}},
        "bibliography": {
            "bibcode:2020Cam.....1A": {"short": "Author 2020", "title": "The camera", "bibcode": "2020Cam.....1A",
                                       "bibtex": "@article{2020Cam.....1A, title={The camera}}"},
            "bibcode:2021gband...2B": {"short": "Band 2021", "title": "The g band",
                                       "bibtex": "@article{2021gband...2B, title={The g band}}"},
            "bibcode:2012ivoa.rept.1015R": {"short": "Rodrigo et al. 2012", "title": "SVO FPS",
                                            "url": "https://ui.adsabs.harvard.edu/abs/2012ivoa.rept.1015R"},
        }}
    ir_info = {
        "schema": 1, "facility": "Other", "instrument": "IR", "description": "An infrared imager.",
        "licence": {"redistribution": "attribution", "terms": "Cite us."},
        "references": ["arxiv:2001.00001", "bibcode:2012ivoa.rept.1015R"],
        "acknowledgements": [SVO_ACK],
        "bands": {"J": {"references": []}, "K": {"references": []}},
        "bibliography": {
            "arxiv:2001.00001": {"short": "Author 2020", "same_as": "bibcode:2020Cam.....1A"},
            "bibcode:2020Cam.....1A": {"short": "Author 2020", "title": "The camera",
                                       "bibtex": "@article{2020Cam.....1A, title={The camera}}"},
            "bibcode:2012ivoa.rept.1015R": {"short": "Rodrigo et al. 2012", "title": "SVO FPS"},
        }}
    vega = "WAVELENGTH,FLUX\n" + "".join(f"{w:.1f},{1e-9 * (5000.0 / w) ** 2:.6e}\n"
                                          for w in np.arange(3000.0, 30000.0, 100.0))
    return {
        "index.json": json.dumps(index),
        "filters/Fac/Cam/properties.json": json.dumps(cam_props),
        "filters/Fac/Cam/info.json": json.dumps(cam_info),
        "filters/Other/IR/properties.json": json.dumps(ir_props),
        "filters/Other/IR/info.json": json.dumps(ir_info),
        "vega/vega_flam.csv": vega,
    }


class EtagNJM:
    """NJM serving ``files`` with ETags (a matching If-None-Match gets 304); ``requests`` lists each (path,
    headers). With ``fail`` set it does not answer."""

    def __init__(self, files):
        self.files, self.requests, self.fail = dict(files), [], False

    def etag(self, rel):
        return f'"{abs(hash(self.files[rel]))}"'

    def get(self, url, timeout=None, headers=None, **kwargs):
        rel, headers = url[len(NJM) + 1:], dict(headers or {})
        self.requests.append((rel, headers))
        if self.fail:
            raise requests.ConnectionError("mirror down")
        if rel not in self.files:
            return Resp(b"", 404)
        tag = self.etag(rel)
        fresh = headers.get("If-None-Match") != tag
        response = Resp(self.files[rel] if fresh else b"", 200 if fresh else 304)
        response.headers = {"ETag": tag, "Last-Modified": "Mon, 26 Oct 2026 04:45:30 GMT"} if fresh else {"ETag": tag}
        return response

    def fetched(self, rel):
        return [h for r, h in self.requests if r == rel]


def grabber_for(root, server):
    grabber = NJMFilterGrabber(base_dir=str(root))
    grabber.session = SimpleNamespace(get=server.get)
    return grabber


def njm_catalogue(t):
    """A filter root whose Filters catalogue asks an EtagNJM serving catalogue_files(); returns (root, njm)."""
    t.mp.setattr(NJMFilterGrabber, "_check_availability", lambda self: True)
    t.mp.setattr("sed_tools.filters.njm.time", SimpleNamespace(sleep=lambda s: None))
    t.mp.setattr(Filters, "_catalogues", {})
    root, njm = t.tmp / "filters", EtagNJM(catalogue_files())
    root.mkdir()
    key = (str(root.resolve()), False)
    Filters._catalogues[key] = FilterCatalogue(key[0], mirror=grabber_for(root, njm))
    return root, njm


def write_curve(path, centre, width, header="Wavelength,Transmission"):
    path.parent.mkdir(parents=True, exist_ok=True)
    lam = np.linspace(centre - 2 * width, centre + 2 * width, 81)
    t = np.exp(-0.5 * ((lam - centre) / (width / 2.355)) ** 2)
    path.write_text(header + "\n" + "".join(f"{w:.3f},{v:.6f}\n" for w, v in zip(lam, t)))


@row
def search_matches_names_in_the_index_before_fetching_properties(t):
    root, njm = njm_catalogue(t)
    result = Filters.search(facility="other", filter_root=root)
    assert list(result["band"]) == ["J", "K"]
    assert list(result.columns[:5]) == ["facility", "instrument", "band", "WavelengthPivot", "WavelengthMin"]
    assert njm.fetched("filters/Other/IR/properties.json")
    assert not njm.fetched("filters/Fac/Cam/properties.json")
    assert list(Filters.search("cam/r", filter_root=root)["band"]) == ["r"]


@row
def search_leaves_out_the_bands_kept_beside_a_set(t):
    # NJM's index.json also lists JWST/NIRCam's F200W_old, which its MESA index leaves out and a fetch does not
    # install, so Filters.plot(Filters.search(...)) stopped on it (review 24 Nov 2026).
    root, njm = njm_catalogue(t)
    index, props = json.loads(njm.files["index.json"]), json.loads(njm.files["filters/Fac/Cam/properties.json"])
    index["filters"]["facilities_detailed"]["Fac"]["instruments"]["Cam"]["filters"].append("g_old")
    props["bands"]["g_old"] = props["bands"]["g"]
    njm.files.update({"index.json": json.dumps(index), "filters/Fac/Cam/properties.json": json.dumps(props),
                      "filters/Fac/Cam/Cam": "g.dat\nr.dat\ni.dat\n"})
    assert list(Filters.search(pivot=(4000, 5000), filter_root=root)["band"]) == ["g"]
    assert list(Filters.search("cam/g", properties=False, filter_root=root)["band"]) == ["g"]


@row
def search_by_wavelength_pivot_fwhm_detector_and_any_property(t):
    root, njm = njm_catalogue(t)
    covers = Filters.search(wavelength=6200, filter_root=root)
    assert list(covers["band"]) == ["r"]
    assert list(Filters.search(wavelength=(7200, 13000), filter_root=root)["band"]) == ["i", "J"]
    assert list(Filters.search(pivot=(4000, 7000), filter_root=root)["band"]) == ["g", "r"]
    assert list(Filters.search(fwhm=(None, 1250), filter_root=root)["band"]) == ["g"]
    # A null Vega quantity never matches, and never raises.
    assert list(Filters.search(where={"ABminusVega": (None, 0.5)}, filter_root=root)["band"]) == ["g", "i"]
    assert list(Filters.search(where={"DetectorType": "ENERGY"}, filter_root=root)["band"]) == ["J", "K"]
    assert list(Filters.search(where={"ABminusVega": 0.4}, filter_root=root)["band"]) == ["i"]  # an exact value
    for absent in ((1, 2), "x"):  # a property NJM does not give matches nothing
        assert Filters.search(where={"Colour": absent}, filter_root=root).empty
    # A permanent catalogue gap is reported apart from fetch failures.
    assert covers.attrs["gaps"] == ["Fac/Old: NJM has no properties file"] and covers.attrs["errors"] == []
    assert covers.attrs["units"]["FWHM"] == "Angstrom"

    njm.requests.clear()
    Filters._catalogues.clear()
    key = (str(root.resolve()), False)
    Filters._catalogues[key] = FilterCatalogue(key[0], mirror=grabber_for(root, njm))
    photon = Filters.search(detector_type="photon", refresh=True, filter_root=root)
    assert list(photon["band"]) == ["g", "r", "i"]
    assert not njm.fetched("filters/Other/IR/properties.json")  # excluded by index.json's detector types


@row
def search_accepts_quantities_and_names_only(t):
    from astropy import units as u

    root, njm = njm_catalogue(t)
    assert list(Filters.search(wavelength=620 * u.nm, filter_root=root)["band"]) == ["r"]
    assert list(Filters.search(pivot=(1, 2) * u.um, filter_root=root)["band"]) == ["J"]
    njm.requests.clear()
    names = Filters.search(band="K", properties=False, filter_root=root)
    assert list(names.columns) == ["facility", "instrument", "band"] and list(names["band"]) == ["K"]
    assert not [r for r, _ in njm.requests if r.endswith("properties.json")]


@row
def files_are_cached_beside_the_filter_root_and_revalidated_when_the_index_changes(t):
    root, njm = njm_catalogue(t)
    props = Filters.properties("fac", "CAM", filter_root=root)  # names resolve ignoring case
    assert props["bands"]["g"]["WavelengthPivot"] == 4800
    cached = cache_root(root) / "filters" / "Fac" / "Cam" / "properties.json"
    assert cached.is_file() and not (root / "Fac").exists()

    Filters.properties("Fac", "Cam", filter_root=root)
    assert len(njm.fetched("filters/Fac/Cam/properties.json")) == 1  # same index generation: no request

    njm.files["index.json"] = catalogue_files(generated="2026-10-27T10:00:00")["index.json"]
    Filters.search(facility="nothing", filter_root=root, refresh=True)  # rereads index.json
    Filters.properties("Fac", "Cam", filter_root=root)
    second = njm.fetched("filters/Fac/Cam/properties.json")
    assert len(second) == 2 and second[1]["If-None-Match"] == njm.etag("filters/Fac/Cam/properties.json")
    assert json.loads(cached.read_text())["bands"]["g"]["WavelengthPivot"] == 4800  # 304 kept the copy

    with pytest.raises(CatalogueError, match="no properties file"):
        Filters.properties("Fac", "Old", filter_root=root)
    with pytest.raises(CatalogueError, match="does not serve"):
        Filters.info("Nope", "Cam", filter_root=root)
    # The client is built only when a file is asked for; nothing is cached outside the cache folder.
    catalogue = FilterCatalogue(root, mirror=lambda: grabber_for(root, njm))
    assert catalogue.info("Fac", "Cam")["description"] == "A camera."
    with pytest.raises(CatalogueError, match="catalogue path outside the cache: ../index.json"):
        catalogue._cache_path("../index.json")


@row
def offline_and_unreachable_mirror_use_cached_copies(t):
    root, njm = njm_catalogue(t)
    Filters.info("Fac", "Cam", filter_root=root)
    offline = FilterCatalogue(root, offline=True, mirror=lambda: pytest.fail("offline must not build a client"))
    assert offline.info("Fac", "Cam")["description"] == "A camera."
    with pytest.raises(CatalogueError):
        offline.info("Other", "IR")

    njm.fail = True
    catalogue = FilterCatalogue(root, mirror=grabber_for(root, njm), index_max_age=0)
    assert catalogue.info("Fac", "Cam", refresh=True)["description"] == "A camera."
    with pytest.raises(CatalogueError, match="unreachable"):
        catalogue.info("Other", "IR")


@row
def citations_for_chosen_bands(t):
    root, _ = njm_catalogue(t)
    r_only = Filters.citations("Fac/Cam/r", filter_root=root)
    assert [r["key"] for r in r_only["references"]] == ["bibcode:2020Cam.....1A", "bibcode:2012ivoa.rept.1015R"]
    g_too = Filters.citations("Fac/Cam/r", ("Fac", "Cam", "g"), filter_root=root)
    assert "bibcode:2021gband...2B" in [r["key"] for r in g_too["references"]]
    missing = Filters.citations("Fac/Cam/z", "Fac/Old", filter_root=root)
    assert any("no band 'z'" in e for e in missing["errors"]) and any("Fac/Old" in e for e in missing["errors"])
    assert not missing["references"]


@row
def citations_default_to_installed_instruments(t):
    root, _ = njm_catalogue(t)
    write_curve(root / "Fac" / "Cam" / "g.dat", 4800, 1200)
    text = Filters.cite(filter_root=root)
    assert "Citations for Fac/Cam" in text and "We thank Fac." in text and "Free to use." in text
    assert "@article{2020Cam.....1A" in text
    # The set's own info.json (as saved beside its curves) is read before NJM's.
    info = json.loads(catalogue_files()["filters/Fac/Cam/info.json"])
    info["acknowledgements"] = [{"for": "Blank", "text": "  "},
                                {"for": "Fac", "text": "We thank the installed Fac.", "url": "https://fac.invalid/a"}]
    info["bibliography"]["bibcode:2020Cam.....1A"].update(journal="PASP", volume=1, page=2)
    put(root / "Fac" / "Cam", {"info.json": json.dumps(info)})
    for target in (root / "Fac" / "Cam", str(root / "Fac" / "Cam" / "g.dat")):
        text = Filters.cite(target, filter_root=root)
        assert "We thank the installed Fac.\n  https://fac.invalid/a" in text and "Blank" not in text
        assert '[1] Author 2020, PASP 1, 2. "The camera"' in text
    assert "Citations for Fac/Cam (g)" in Filters.cite(str(root / "Fac" / "Cam" / "g.dat"), filter_root=root)
    ir = put(root / "Other" / "IR", {"info.json": json.dumps({"bands": ["J", "K"]})})  # not NJM's form
    assert Filters.citations(ir, filter_root=root)["errors"] == ["Other/IR: not an NJM catalogue file"]


@row
def search_and_cite_in_python(t):
    # The filters-search and filters-cite commands were dropped before release; the API stays.
    root, _ = njm_catalogue(t)
    result = Filters.search(pivot=(4000, None), fwhm=(None, 1400), where={"ABminusVega": (None, 0.5)},
                            filter_root=root)
    assert list(result["band"]) == ["g"]
    # Fac/Old has no properties file: a gap, reported, but not a failure.
    assert result.attrs["errors"] == [] and result.attrs["gaps"] == ["Fac/Old: NJM has no properties file"]
    assert list(Filters.search(wavelength=21000, filter_root=root)["band"]) == ["K"]
    bibtex = Filters.cite("Other/IR", format="bibtex", filter_root=root)
    assert bibtex.startswith("% No BibTeX served") and "@article{2020Cam.....1A" in bibtex
    with pytest.raises(ValueError, match="format must be 'text' or 'bibtex'"):
        Filters.cite("Other/IR", format="xml", filter_root=root)


@row
def cli_info(t):
    root, njm = njm_catalogue(t)
    Filters.search(filter_root=root, properties=False)  # index.json is cached; no info.json yet
    write_curve(root / "Fac" / "Cam" / "g.dat", 4800, 1200,
                header="Wavelength,Transmission,DetectorType=photon;DetectorTypeSource=svo")
    code, out = run_cli(t.mp, "filters-info", "Fac/Cam", "--base", str(root), "--offline"), t.capsys.readouterr().out
    assert code == 0 and "info.json is not cached and working offline" in out  # the catalogue is an extra
    assert not njm.fetched("filters/Fac/Cam/info.json")
    code, out = run_cli(t.mp, "filters-info", "Fac/Cam", "--base", str(root)), t.capsys.readouterr().out
    assert code == 0 and "A camera." in out and "Free to use." in out and "Cam g" in out
    run_cli(t.mp, "filters-info", "Fac/Cam", "--base", str(root), "--offline", "--json")
    assert json.loads(t.capsys.readouterr().out)["catalogue"]["info"]["description"] == "A camera."


@row
def plot_uses_filter_colors_and_overlays_vega(t):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    root, _ = njm_catalogue(t)
    for name, centre in (("g", 4800), ("r", 6200), ("i", 7600)):
        write_curve(root / "Fac" / "Cam" / f"{name}.dat", centre, 1200)
    for name, centre in (("J", 12400), ("K", 21600)):
        write_curve(root / "Other" / "IR" / f"{name}.dat", centre, 2500)

    ax = Filters.plot("Fac/Cam/r", normalize="peak", vega=True, filter_root=root)
    expected = instrument_colors(sorted((root / "Fac" / "Cam").glob("*.dat")))
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert to_hex(lines["r"].get_color()) == expected["r"]["DisplayColor"]
    assert "Vega f$_\\lambda$ (scaled)" in lines
    assert max(lines["r"].get_ydata()) == pytest.approx(1.0)
    plt.close(ax.figure)


    selection = Filters.search(pivot=(6000, 13000), filter_root=root)
    ax = Filters.plot(selection, filter_root=root)
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert set(lines) == {"Fac/Cam r", "Fac/Cam i", "Other/IR J"}
    union = {}
    for key in ("Fac/Cam/r", "Fac/Cam/i", "Other/IR/J"):
        curve = load_filter_curve(str(root / f"{key}.dat"))
        union[key] = (curve.wavelength, curve.transmission)
    colors = display_colors(union)
    assert to_hex(lines["Other/IR J"].get_color()) == colors["Other/IR/J"]["DisplayColor"]
    plt.close(ax.figure)

    with pytest.raises(FileNotFoundError):
        Filters.plot("Fac/Missing", filter_root=root, fetch=False)
    with pytest.raises(ValueError):
        Filters.plot(filter_root=root)

    vega = put(t.tmp, {"vega.csv": catalogue_files()["vega/vega_flam.csv"]}) / "vega.csv"
    for spectrum in (vega, load_vega(vega)):
        ax = Filters.plot("Fac/Cam/g", "Other/IR/K", normalize="area", vega=spectrum, log_wavelength=True,
                          filter_root=root)
        lines = {line.get_label(): line for line in ax.get_lines()}
        assert "Vega f$_\\lambda$ (scaled)" in lines and ax.get_xscale() == "log"
        assert np.trapezoid(lines["Fac/Cam g"].get_ydata(), lines["Fac/Cam g"].get_xdata()) == pytest.approx(1.0)
        plain = ax.xaxis.get_major_formatter()
        assert [plain(value, 0) for value in (2000.0, 3000.0, 5000.0, 10000.0, 0.0)] == ["2000", "", "5000", "10000", ""]
        plt.close(ax.figure)
    # An instrument NJM serves that is not installed is fetched under NJM's name, then plotted.
    fetched = []
    t.mp.setattr(Filters, "_fetch_published", lambda fac, inst, filter_root=None: fetched.append((fac, inst)) or
                 write_curve(root / fac / inst / "U.dat", 3600, 600) or root / fac / inst)
    ax = Filters.plot("fac/old", filter_root=root)
    assert fetched == [("Fac", "Old")] and [line.get_label() for line in ax.get_lines()] == ["U"]
    plt.close(ax.figure)


@row
def vega_is_downloaded_from_njm_where_mesa_can_read_it(t):
    # Only the plot and the properties fetched NJM's Vega; MESA's colors module needs the file (vega_sed).
    root, njm = njm_catalogue(t)
    t.mp.setattr(Filters, "_filter_root", root)  # as the data directory's filters/ is by default
    served = catalogue_files()["vega/vega_flam.csv"]
    path = Filters.fetch_vega()
    assert path == t.tmp / "vega" / "vega_flam.csv" and path.read_text() == served
    wavelength, flam = load_vega(path)  # Å and f_λ, as MESA reads them
    assert wavelength[0] == 3000.0 and flam[0] == pytest.approx(1e-9 * (5000.0 / 3000.0) ** 2)
    assert run_cli(t.mp, "vega", "--out", str(t.tmp / "mesa")) == 0
    written = t.tmp / "mesa" / "vega_flam.csv"
    assert written.read_text() == served
    assert t.capsys.readouterr().out.endswith(f"MESA colors inlist: vega_sed = '{written}'\n")
    assert run_cli(t.mp, "vega", "--out", str(t.tmp / "mesa"), "--json") == 0  # --json: the path alone on stdout
    captured = t.capsys.readouterr()
    assert json.loads(captured.out) == {"path": str(written)} and f"[vega] Wrote {written}" in captured.err
    # A relative --out was printed as given, which MESA reads from MESA_DIR, and an apostrophe was not doubled,
    # which stops MESA's namelist read (review 8 Dec 2026, R3 S2): the line is absolute and quoted as mesa-path's.
    t.mp.chdir(t.tmp)
    assert run_cli(t.mp, "vega", "--out", "it's") == 0
    assert t.capsys.readouterr().out.endswith(f"MESA colors inlist: vega_sed = '{t.tmp}/it''s/vega_flam.csv'\n")
    # --json and the Python call gave the path as --out gave it; both give the absolute path the line holds
    assert run_cli(t.mp, "vega", "--out", "it's", "--json") == 0
    captured = t.capsys.readouterr()
    absolute = f"{t.tmp}/it's/vega_flam.csv"
    assert json.loads(captured.out) == {"path": absolute} and f"[vega] Wrote {absolute}\n" in captured.err
    assert Filters.fetch_vega("it's") == Path(absolute)
    assert len(njm.fetched("vega/vega_flam.csv")) == 1  # the second copy came from the catalogue's cache
    njm.fail = True  # NJM down, nothing cached: the error named index.json, not the Vega file
    down = t.tmp / "down" / "filters"
    with pytest.raises(CatalogueError, match="^vega/vega_flam.csv is not cached and working offline$"):
        FilterCatalogue(down, mirror=grabber_for(down, njm), offline=True).vega()
    # Without NJM and its cache the Vega spectrum could not be had at all. SED_Tools' repository on GitHub holds
    # the same file byte for byte (a golden input), so it is fetched from there and checked against its SHA-256.
    url, sha256 = SPECTRUM_COPIES["vega/vega_flam.csv"]
    vega = (REFERENCE / "vega_flam.csv").read_bytes()
    assert url.startswith("https://raw.githubusercontent.com/nialljmiller/SED_Tools/v0.6.0/tests/golden/")
    assert hashlib.sha256(vega).hexdigest() == sha256
    replies, asked = [requests.ConnectionError("no route"), Resp(b"", 404), Resp(vega[:-1]), Resp(vega)], []

    def get(url, timeout=None):
        asked.append(url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    t.mp.setattr(requests, "get", get)
    not_cached = "^vega/vega_flam.csv is not cached and NJM is unreachable; "
    for why in ("its copy at https://raw.*vega_flam.csv could not be fetched either: no route$",
                "its copy at https://raw.*vega_flam.csv could not be fetched either: 404$",
                "https://raw.*vega_flam.csv does not hold the same file \\(its SHA-256 differs\\)$"):
        with pytest.raises(CatalogueError, match=not_cached + why):
            FilterCatalogue(down, mirror=grabber_for(down, njm)).vega()
    assert not (cache_root(down) / "vega").exists()  # nothing unchecked is cached
    t.mp.setattr(Filters, "_catalogues", {
        (str(down.resolve()), False): FilterCatalogue(down, mirror=grabber_for(down, njm))})
    with t.caplog.at_level(logging.WARNING):
        path = Filters.fetch_vega(filter_root=down)
    assert path == t.tmp / "down" / "vega" / "vega_flam.csv" and path.read_bytes() == vega
    assert f"NJM is unreachable; fetched the identical file from {url}" in t.caplog.text
    assert Filters.fetch_vega(filter_root=down).read_bytes() == vega and asked == [url] * 4  # then from the cache
    # A spectrum with no copy elsewhere (the Sun's) still needs NJM.
    with pytest.raises(CatalogueError, match="^sun/sun_flam.csv is not cached and NJM is unreachable$"):
        FilterCatalogue(down, mirror=grabber_for(down, njm)).spectrum("sun/sun_flam.csv")


@row
def properties_of_a_set_that_has_none_are_computed_from_its_curves_without_njm(t):
    # A set from SVO or an original-source builder has no properties.json, and NJM's could not be asked for:
    # Filters.properties raised CatalogueError, so the zero points and AB-Vega offsets of an installed set needed
    # NJM. They are computed from the installed curves, as NJM computes its file.
    def unreachable(self, method, url, **kwargs):
        raise requests.ConnectionError("no route")

    t.mp.setattr(requests.Session, "request", unreachable)  # NJM, and GitHub
    t.mp.setattr("time.sleep", lambda seconds: None)  # the client's retries
    t.mp.setattr(Filters, "_catalogues", {})
    root = spectra_cached(t)
    inst = sdss(root)
    (inst / "properties.json").unlink()
    write_filter_file(inst / "extra.dat", WL, G, detector_type=PHOTON, source="svo", wavelength_unit="Angstrom")
    props = Filters.properties("SLOAN", "SDSS")
    vega, sun = (fp.load_vega(REFERENCE / name) for name in ("vega_flam.csv", "sun_flam.csv"))
    colours = instrument_colors([inst / "g.dat", inst / "r.dat"])
    assert props["bands"] == {band: {**properties_record(inst / f"{band}.dat", vega, sun), **colours[band]}
                              for band in ("g", "r")}  # the bands of the MESA index file: not extra.dat
    assert props["bands"]["g"]["ABminusVega"] is not None and props["bands"]["g"]["Fsun"] is not None
    assert props["definitions"] == {"units": fp.UNITS, "source": f"computed by SED_Tools from the curves in {inst}"}
    assert Filters._catalogue().origin("SLOAN", "SDSS", "properties")["source"] == "computed"
    assert not (inst / "properties.json").exists()  # nothing is saved beside the curves
    # Without the reference spectra too, the quantities that need them are None; without an index file every
    # curve in the folder is a band.
    elsewhere = t.tmp / "elsewhere" / "filters"  # a root whose catalogue cache holds no spectra
    shutil.copytree(inst, elsewhere / "SLOAN" / "SDSS")
    (elsewhere / "SLOAN" / "SDSS" / "SDSS").unlink()
    bare = Filters.properties("SLOAN", "SDSS", filter_root=elsewhere)["bands"]
    assert sorted(bare) == ["extra", "g", "r"]
    assert bare["g"]["ZeroPointVega_flam"] is None and bare["g"]["Fsun"] is None
    assert bare["g"]["WavelengthPivot"] == props["bands"]["g"]["WavelengthPivot"]
    # An instrument that is not installed has no curves to compute from, and an unreadable copy is still reported.
    with pytest.raises(CatalogueError, match="index.json is not cached and NJM is unreachable"):
        Filters.properties("Fac", "Cam")
    (inst / "properties.json").write_text("{not json")
    with pytest.raises(CatalogueError, match="properties.json is unreadable"):
        Filters.properties("SLOAN", "SDSS")


# ======================================================================
# Display colours
# ======================================================================
def top_hat(lo, hi, step=10.0):
    """A top-hat curve from lo to hi Angstrom with zero edges."""
    lam = np.arange(lo - step, hi + 2 * step, step)
    return lam, ((lam >= lo) & (lam <= hi)).astype(float)


def hue(color):
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 360.0 * colorsys.rgb_to_hls(r, g, b)[0]


@row
def all_ultraviolet_set_runs_purple_to_sky_blue(t):
    colors = display_colors({"FUV": top_hat(1350, 1750), "NUV": top_hat(1750, 2800)})
    assert hue(colors["NUV"]["DisplayColor"]) < hue(colors["FUV"]["DisplayColor"])
    assert 180 < hue(colors["NUV"]["DisplayColor"]) < 210 and 280 < hue(colors["FUV"]["DisplayColor"]) < 300
    # One band alone outside the visible is red (infrared) or violet (ultraviolet); a dark curve has no colour.
    assert hue(display_colors({"K": top_hat(20000, 24000)})["K"]["DisplayColor"]) == pytest.approx(0.0)
    assert hue(display_colors({"NUV": top_hat(1750, 2800)})["NUV"]["DisplayColor"]) == pytest.approx(275, abs=1)
    lam, dark = top_hat(5000, 6000)[0], np.zeros(top_hat(5000, 6000)[0].size)
    assert visible_fraction(lam, dark) == 0.0 and true_color(lam, dark) == "#000000"
    assert true_color(*top_hat(20000, 24000)) == "#000000"  # beyond the colour-matching functions


# ======================================================================
# Separable components: filter, optics, QE, atmosphere
# ======================================================================
ATM = {"airmass": 1.2, "pwv": 2.5}


def svo_published(directory, band, tr, components):
    """SVO's photon-counting curve of ``band`` on WL, saying what it contains; returns the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    write_filter_file(directory / f"{band}.dat", WL, tr, detector_type=PHOTON, source="svo",
                      wavelength_unit="Angstrom", extra={"Components": components, "ComponentsSource": "svo"})
    return directory


def argus_system(root):
    """Argus/System: published b1 and b2, a filter component per band, shared optics and QE components."""
    inst = root / "Argus" / "System"
    svo_published(inst, "b1", gauss(4800, 150) * 0.8 * 0.6, "filter+optics+qe")
    svo_published(inst, "b2", gauss(5300, 150) * 0.8 * 0.6, "filter+optics+qe")
    write_filter_index(inst, "System")
    manifest = InstrumentManifest.load(inst)
    manifest.components = {}
    add_component(inst, FILTER, WL, gauss(4800, 150), band="b1", manifest=manifest)
    add_component(inst, FILTER, WL, gauss(5300, 150), band="b2", manifest=manifest)
    add_component(inst, OPTICS, [3000.0, 7000.0], [0.8, 0.8], name="optics", manifest=manifest)
    add_component(inst, QE, [3000.0, 7000.0], [0.6, 0.6], name="ccd", manifest=manifest)
    manifest.detector_type = ENERGY
    manifest.detector_types = {}  # legacy manifest with one instrument-wide convention
    manifest.save(inst)
    return inst


def with_site(inst, site="paranal"):
    m = InstrumentManifest.load(inst)
    m.default_site = site
    m.save(inst)
    return inst


def paranal(root, airmass=1.2, pwv=2.5, value=0.9):
    """An atmosphere grid of one condition at paranal; returns ``root``."""
    site_dir = root / "paranal"
    site_dir.mkdir(parents=True, exist_ok=True)
    name = f"am{airmass:.2f}_pwv{pwv:g}.dat"
    write_filter_file(site_dir / name, [1000.0, 3000.0, 3001.0, 300000.0], [0.0, 0.0, value, value],
                      detector_type=ENERGY, source="component", wavelength_unit="Angstrom",
                      extra={"Role": ATMOSPHERE, "Components": ATMOSPHERE})
    AtmosphereGrid(site="paranal", entries=[{"airmass": airmass, "pwv": pwv, "file": name}]).save(site_dir)
    return root


@row
def parse_components_of_an_empty_string(t):
    assert parse_components("") == ()


@row
def multiply_curves_refuses_to_extrapolate(t):
    band = Curve(WL, gauss(5000, 300), {})
    short = Curve(np.array([4500.0, 7000.0]), np.array([1.0, 1.0]), {})
    with pytest.raises(ComponentCoverageError):
        multiply_curves([band, short])
    grid, product = multiply_curves([band, short], allow_partial=True)
    assert np.all(product[grid < 4500.0] == 0.0)
    with pytest.raises(ComponentError, match="Unknown outside-range policy 'sideways'"):
        multiply_curves([band, short], outside="sideways")
    with pytest.raises(ComponentError, match="transmission is zero everywhere"):
        multiply_curves([Curve(WL, np.zeros(WL.size), {}), short])


PUBLISHED_WITH_ATMOSPHERE = {
    "published_with_atmosphere_is_not_double_counted": (lambda root: with_site(svo_published(
        root / "2MASS" / "2MASS", "J", gauss(5000, 300), "filter+instrument+atmosphere")),
        r"band J: the published curve already includes \['atmosphere'\]; adding \S+\.dat would count it twice"),
    "space_instrument_refuses_atmosphere": (lambda root: svo_published(
        root / "TESS" / "TESS", "Red", gauss(5000, 300), "filter+instrument"), "no atmosphere site of its own"),
    "published_requires_known_contents": (lambda root: with_site(put(
        root / "Generic" / "Mystery", {"X.dat": "Wavelength,Transmission\n4000,1\n5000,1\n"})),
        "does not say what it contains"),
}


def _published_with_atmosphere(t, instrument, refusal):
    """What a published curve holds, and where its instrument observes, decide whether an atmosphere is added."""
    inst = instrument(t.tmp)
    with pytest.raises(ComponentError, match=refusal):
        build_product(inst, ["published"], atmosphere=ATM, atmosphere_root=paranal(t.tmp / "atm"))


@row
def instrument_without_own_site_gets_no_atmosphere(t):
    inst = argus_system(t.tmp / "filters")  # ground-based, no site assigned
    with pytest.raises(ComponentError, match="no atmosphere site of its own"):
        build_product(inst, ["filter"], atmosphere=ATM, atmosphere_root=paranal(t.tmp / "atm"))
    assert InstrumentManifest.load(inst).describe()["atmosphere"] is False


@row
def skycalc_build_writes_grid_and_resumes(t):
    from sed_tools.component_sources.skycalc import SkyCalcResult, build

    def fetch(site, airmass, pwv, lo, hi, resolution):
        calls.append(site)
        lam = lo * np.exp(np.arange(0, np.log(hi / lo), 1 / 2000.0))
        return SkyCalcResult(lam, np.full_like(lam, 0.8 ** airmass))

    calls, fake = [], SimpleNamespace(fetch=fetch)
    root = build(t.tmp / "filters", sites=["paranal"], airmasses=[1.0, 2.0], pwvs=[2.5],
                 fetch_resolution=2000, store_resolution=500, chunks=2, client=fake)
    grid = AtmosphereGrid.load(root / "paranal")
    assert [e["file"] for e in grid.entries] == ["am1.00_pwv2.5.dat", "am2.00_pwv2.5.dat"]
    curve = load_filter_curve(str(root / "paranal" / "am2.00_pwv2.5.dat"))
    assert curve.transmission[curve.wavelength > 4000].mean() == pytest.approx(0.64)
    assert curve.transmission[curve.wavelength < 2999].max() == 0.0  # opaque below 300 nm
    asked = len(calls)
    build(t.tmp / "filters", sites=["paranal"], airmasses=[1.0, 2.0], pwvs=[2.5], client=fake)
    assert len(calls) == asked  # nothing refetched


# ======================================================================
# Correcting or converting installed curves' detector type
# ======================================================================
G, R, I = gauss(4800.0, 300.0) * 0.9, gauss(5300.0, 300.0) * 0.7, gauss(5600.0, 200.0) * 0.8  # noqa: E741
REFERENCE = Path(__file__).parent / "golden" / "inputs" / "reference"  # NJM's vega_flam.csv and sun_flam.csv
SPECTRA = {"vega_spectrum": "vega/vega_flam.csv", "sun_spectrum": "sun/sun_flam.csv"}
QUESTION = ("This filter set is labelled photon-counting (from SVO).\n"
            "  1) Keep it as it is  [Enter]\n"
            "  2) The label is wrong: change the label to energy-counting, keep the curve\n"
            "     values\n"
            "  3) Convert the curve values to energy-counting, and relabel\n")  # on an 80-column terminal


def spectra_cached(t):
    """The filter root, with NJM's Vega and Sun spectra in its catalogue cache as if fetched just now."""
    root = t.tmp / "filters"
    t.mp.setattr(Filters, "_filter_root", root)
    for rel in SPECTRA.values():
        cached = cache_root(root) / rel
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REFERENCE / Path(rel).name, cached)
        cached.with_name(cached.name + ".http.json").write_text(json.dumps({"checked": time.time()}))
    return root


def sdss(root, *, manifest=True, energy_band=False):
    """SLOAN/SDSS: photon-counting filter curves g and r (and an energy-counting i), with NJM's catalogue files."""
    inst = root / "SLOAN" / "SDSS"
    inst.mkdir(parents=True)
    curves = {"g": (G, PHOTON), "r": (R, PHOTON), **({"i": (I, ENERGY)} if energy_band else {})}
    for band, (tr, detector) in curves.items():
        write_filter_file(inst / f"{band}.dat", WL, tr, detector_type=detector, source="svo",
                          filter_id=f"SLOAN/SDSS.{band}", wavelength_unit="Angstrom",
                          extra={"Components": "filter", "ComponentsSource": "svo",
                                 "Sources": f"https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=SLOAN/SDSS.{band}"})
    write_filter_index(inst, "SDSS")
    record = {band: {"DetectorType": d, "DetectorTypeSource": "svo", "WavelengthPivot": 1.0, "DisplayColor": "#000"}
              for band, (_, d) in curves.items()}
    definitions = {key: {"url": url} for key, url in SPECTRA.items()}
    (inst / "properties.json").write_text(json.dumps({"bands": record, "definitions": definitions}))
    (inst / "info.json").write_text(json.dumps({"bands": {b: {"curve": {"DetectorType": d, "DetectorTypeSource": "svo"}}
                                                          for b, (_, d) in curves.items()}}))
    if manifest:
        m = InstrumentManifest.load(inst)
        add_component(inst, OPTICS, [3000.0, 7000.0], [0.8, 0.8], name="optics", manifest=m)
        add_component(inst, QE, [3000.0, 7000.0], [0.6, 0.6], name="ccd", manifest=m)
        m.save(inst)
    return inst


def samples(path):
    return path.read_bytes().split(b"\n", 1)[1]


def mesa_weights(path):
    """What MESA integrates: an energy-counting curve as T/lambda at the same peak, a photon-counting one as is."""
    curve = read_curve(path)
    if read_filter_header(path)["DetectorType"] != ENERGY:
        return curve.transmission
    weights = curve.transmission / curve.wavelength
    return weights * curve.transmission.max() / weights.max()


@row
def correct_changes_only_the_label(t):
    inst = sdss(spectra_cached(t))
    before = samples(inst / "g.dat")
    rows = Filters.correct_detector_type(inst, "energy", bands=["g"])
    assert [(r["band"], r["previous"], r["changed"]) for r in rows] == [("g", PHOTON, True)]
    assert samples(inst / "g.dat") == before
    header = read_filter_header(inst / "g.dat")
    assert (header["DetectorType"], header["DetectorTypeSource"], header["DetectorTypeOriginal"]) == (
        ENERGY, "user", PHOTON)
    assert "DetectorTypeConversion" not in header
    assert read_filter_header(inst / "r.dat")["DetectorType"] == PHOTON  # not asked for
    # The records beside the curves follow, and a correction is the detector's type from now on.
    manifest = InstrumentManifest.load(inst)
    assert (manifest.detector_types["g"], manifest.detector_type_sources["g"]) == (ENERGY, "user")
    assert json.loads((inst / "info.json").read_text())["bands"]["g"]["curve"]["DetectorType"] == ENERGY
    # Its properties are recomputed exactly as NJM computes them, Vega and Sun values included; colours are kept.
    props = json.loads((inst / "properties.json").read_text())["bands"]["g"]
    vega, sun = load_vega(REFERENCE / "vega_flam.csv"), load_vega(REFERENCE / "sun_flam.csv")
    assert props == {**properties_record(inst / "g.dat", vega, sun), "DisplayColor": "#000"}
    assert props["DetectorType"] == ENERGY and None not in (props["ZeroPointVega_flam"], props["Fsun"])
    assert read_filter_header(build_product(inst, ["filter", "optics", "qe"], bands=["g"]) / "g.dat")[
        "DetectorType"] == ENERGY


CONVERT_TO_ENERGY = {"convert_to_energy_keeps_mesa_photometry_and_products_with_manifest": True,
                     "convert_to_energy_keeps_mesa_photometry_and_products_without_manifest": False}


def _convert_to_energy(t, manifest):
    inst = sdss(spectra_cached(t), manifest=manifest)
    manifest_before = (inst / "manifest.json").read_bytes() if manifest else None
    first_lines = {band: (inst / f"{band}.dat").read_text().split("\n", 1)[0] for band in "gr"}
    Filters.convert_detector_type(inst, "energy")
    for band, native in (("g", G), ("r", R)):
        # Line 1 keeps all its metadata and gains the conversion record.
        assert (inst / f"{band}.dat").read_text().split("\n", 1)[0] == first_lines[band].replace(
            "DetectorType=photon;DetectorTypeSource=svo", "DetectorType=energy;DetectorTypeSource=user"
        ) + ";DetectorTypeOriginal=photon;DetectorTypeConversion=lambda"
        curve = read_curve(inst / f"{band}.dat").transmission
        assert np.isclose(curve.max(), native.max())
        assert_allclose(curve, native * WL * native.max() / (native * WL).max(), rtol=1e-12)
        assert_allclose(mesa_weights(inst / f"{band}.dat"), native, rtol=1e-12)
        # SED_Tools' own weighting agrees: the same pivot and AB zero point as the native curve, to the difference
        # between a curve linear in T*lambda between its 10 A steps and one linear in T, ~(10 A / lambda)^2.
        props, native_props = curve_properties(inst / f"{band}.dat"), filter_properties(WL, native, PHOTON)
        for key in ("WavelengthPivot", "ZeroPointAB_flam"):
            assert np.isclose(props[key], native_props[key], rtol=2e-6)
    # The same instrument in the other convention: only the detector fields of NJM's records change.
    assert json.loads((inst / "properties.json").read_text())["bands"]["g"] == {
        "DetectorType": ENERGY, "DetectorTypeSource": "user", "WavelengthPivot": 1.0, "DisplayColor": "#000"}
    assert json.loads((inst / "info.json").read_text())["bands"]["g"]["curve"] == {
        "DetectorType": ENERGY, "DetectorTypeSource": "user", "DetectorTypeOriginal": PHOTON,
        "DetectorTypeConversion": "lambda"}
    if manifest:
        assert (inst / "manifest.json").read_bytes() == manifest_before  # the detector is unchanged
    inferred = InstrumentManifest.load(inst)
    assert inferred.detector_types["g"] == PHOTON
    assert manifest or inferred.detector_type_sources["g"] == "converted"
    # Products composed afterwards are as they were: own numbers, the detector's type.
    recipes = [["published"], ["filter"]] + ([["filter", "optics", "qe"]] if manifest else [])
    for recipe in recipes:
        product = build_product(inst, recipe)
        assert read_filter_header(product / "g.dat")["DetectorType"] == PHOTON
        factor = 0.48 if "qe" in recipe else 1.0
        assert_allclose(read_curve(product / "g.dat").transmission, G * factor, rtol=1e-12)


@row
def convert_to_photon_and_back(t):
    inst = sdss(spectra_cached(t), energy_band=True)
    rows = Filters.convert_detector_type(inst, "photon")
    assert [r["band"] for r in rows if r["changed"]] == ["i"]  # g and r are photon-counting already
    header = read_filter_header(inst / "i.dat")
    assert (header["DetectorType"], header["DetectorTypeOriginal"], header["DetectorTypeConversion"]) == (
        PHOTON, ENERGY, "1/lambda")
    photon = read_curve(inst / "i.dat").transmission
    mesa_native = I / WL * I.max() / (I / WL).max()  # MESA's weights for the energy-counting original
    assert_allclose(photon, mesa_native, rtol=1e-12)
    assert np.isclose(photon.max(), I.max())

    Filters.convert_detector_type(inst / "i.dat", "energy")
    header = read_filter_header(inst / "i.dat")
    assert header["DetectorType"] == ENERGY and "DetectorTypeConversion" not in header
    assert header["DetectorTypeOriginal"] == ENERGY
    assert_allclose(read_curve(inst / "i.dat").transmission, I, rtol=1e-12)


@row
def correct_then_convert_records_the_net_factor(t):
    inst = sdss(spectra_cached(t), manifest=False)
    Filters.correct_detector_type(inst / "g.dat", "energy")
    Filters.convert_detector_type(inst / "g.dat", "photon")
    header = read_filter_header(inst / "g.dat")
    assert (header["DetectorType"], header["DetectorTypeOriginal"], header["DetectorTypeConversion"]) == (
        PHOTON, PHOTON, "1/lambda")
    assert_allclose(read_curve(inst / "g.dat").transmission, G / WL * G.max() / (G / WL).max(), rtol=1e-12)
    # Without a manifest, the headers still say the detector is the user's energy-counting one.
    inferred = InstrumentManifest.load(inst)
    assert (inferred.detector_types["g"], inferred.detector_type_sources["g"]) == (ENERGY, "user")


@row
def correct_without_njm_leaves_the_vega_and_sun_values_unknown(t):
    def unreachable(self, method, url, **kwargs):
        raise requests.ConnectionError("NJM is down")

    t.mp.setattr(requests.Session, "request", unreachable)
    t.mp.setattr("time.sleep", lambda seconds: None)  # the client's retries
    root = t.tmp / "elsewhere"  # nothing cached under this filter root
    inst = sdss(root)
    Filters.correct_detector_type(inst, "energy", bands=["g"], filter_root=root)
    props = json.loads((inst / "properties.json").read_text())["bands"]["g"]
    assert props == {**properties_record(inst / "g.dat"), "DisplayColor": "#000"}
    assert props["DetectorType"] == ENERGY and props["ZeroPointVega_flam"] is None and props["Fsun"] is None
    out = t.capsys.readouterr().out
    # (the Vega spectrum's copy on GitHub is asked for next, and is as unreachable here)
    assert ("vega/vega_flam.csv is not cached and NJM is unreachable; its copy at https://raw.githubusercontent.com/"
            "nialljmiller/SED_Tools/v0.6.0/tests/golden/inputs/reference/vega_flam.csv could not be fetched either: "
            "NJM is down: the Vega-based properties") in out
    assert "sun/sun_flam.csv is not cached and NJM is unreachable: the Sun-based properties" in out


@row
def edit_refuses_unknown_bands_types_and_untagged_conversions(t):
    root = spectra_cached(t)
    inst = sdss(root)
    with pytest.raises(ValueError, match="no band z"):
        Filters.correct_detector_type(inst, "energy", bands=["z"])
    with pytest.raises(FileNotFoundError):
        Filters.correct_detector_type(root / "SLOAN" / "SDS", "energy")
    with pytest.raises(ValueError, match="Unknown detector type"):
        Filters.convert_detector_type(inst, "bolometer")
    (inst / "u.dat").write_text("Wavelength,Transmission\n4000.0,0.1\n5000.0,0.5\n")
    with pytest.raises(ValueError, match="No DetectorType"):
        Filters.convert_detector_type(inst / "u.dat", "energy")
    (inst / "u.dat").write_text("Wavelength,Transmission,DetectorType=photon\n4000.0,0.1\n4500.0,abc\n5000.0,0.5\n")
    with pytest.raises(ValueError, match=r"u\.dat, line 3: expected two numbers, found '4500\.0,abc'"):
        Filters.convert_detector_type(inst / "u.dat", "energy")
    with pytest.raises(FileNotFoundError, match="No filter curves in"):
        Filters.correct_detector_type(put(root / "Empty" / "Set", {}), "energy", filter_root=root)
    # A curve tagged by 0.3.0 that has no column row gets one to hold what the conversion records.
    old = put(root / "Old" / "Cam", {"u.dat": "# DetectorType: photon\n4000.0,0.1\n5000.0,0.5\n6000.0,0.1\n"})
    Filters.convert_detector_type(old / "u.dat", "energy", filter_root=root)
    assert (old / "u.dat").read_text().splitlines() == [
        "Wavelength,Transmission,DetectorType=energy;DetectorTypeSource=user;DetectorTypeOriginal=photon;"
        "DetectorTypeConversion=lambda", "4000.0,0.08", "5000.0,0.5", "6000.0,0.12000000000000001"]


@row
def a_set_with_an_unreadable_curve_is_not_converted_at_all(t):
    inst = sdss(spectra_cached(t))
    with open(inst / "r.dat", "a") as fh:
        fh.write("8000.0,abc\n")
    before = {p.name: p.read_bytes() for p in inst.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match=r"r\.dat, line"):
        Filters.convert_detector_type(inst, "energy")
    assert {p.name: p.read_bytes() for p in inst.iterdir() if p.is_file()} == before  # g.dat is not converted


@row
def retagging_keeps_edited_types(t):
    inst = sdss(spectra_cached(t))
    Filters.convert_detector_type(inst, "energy", bands=["g"])
    Filters.correct_detector_type(inst, "energy", bands=["r"])
    before = {band: (inst / f"{band}.dat").read_bytes() for band in "gr"}
    tag_filter_tree(inst, client=SVOClient(), force=True)
    assert {band: (inst / f"{band}.dat").read_bytes() for band in "gr"} == before


@row
def build_product_detector_type_still_only_relabels(t):
    out = build_product(sdss(t.tmp), ["published"], detector_type="energy")
    assert out.name == "published+detector_energy"
    assert read_filter_header(out / "g.dat")["DetectorType"] == ENERGY
    assert_allclose(read_curve(out / "g.dat").transmission, G, rtol=0, atol=0)


# The interactive review after a download or a compose
@row
def review_default_changes_nothing(t):
    inst = sdss(root := spectra_cached(t))
    before = (inst / "g.dat").read_bytes()
    narrow_terminal(t)
    prompts = answer(t.mp, "")
    review_detector_types(inst, root)
    assert prompts == ["[1-3, Enter = 1, 0/q/b = back] > "] and (inst / "g.dat").read_bytes() == before
    assert t.capsys.readouterr().out == QUESTION
    for back in "0qb":  # leaving the question keeps the curves as they are, as Enter does
        answer(t.mp, back)
        review_detector_types(inst, root)
        assert (inst / "g.dat").read_bytes() == before


@row
def review_correct(t):
    inst = sdss(root := spectra_cached(t))
    before = samples(inst / "g.dat")
    narrow_terminal(t)
    prompts = answer(t.mp, "2")
    review_detector_types(inst, root)
    assert prompts == ["[1-3, Enter = 1, 0/q/b = back] > "] and t.capsys.readouterr().out.startswith(QUESTION)
    assert read_filter_header(inst / "g.dat")["DetectorType"] == ENERGY and samples(inst / "g.dat") == before


@row
def review_convert(t):
    inst = sdss(root := spectra_cached(t))
    answer(t.mp, "3")
    review_detector_types(inst, root)
    assert ("Converting to energy-counting with T_E(λ) = T_P(λ)·λ, rescaled to the same peak."
            in t.capsys.readouterr().out)
    assert read_filter_header(inst / "r.dat")["DetectorTypeConversion"] == "lambda"


#: After an edit of the detector type by each of its four routes, "Filter set information" (filters-info) and
#: every record beside the curves say what the curves say. It showed "Detector : photon-counting" after a
#: conversion to energy-counting: the line was the detector's type, which a conversion leaves as it was.
DETECTOR_EDITS = {
    "the_menu": lambda t, inst, root, convert: (answer(t.mp, "3" if convert else "2"),
                                                 review_detector_types(inst, root)),
    "filters-detector": lambda t, inst, root, convert: run_cli(
        t.mp, "filters-detector", str(inst), "--convert" if convert else "--correct", "energy"),
    "the_api": lambda t, inst, root, convert: (Filters.convert_detector_type if convert
                                               else Filters.correct_detector_type)(inst, "energy"),
}


@row
def after_any_edit_of_the_detector_type_the_set_information_agrees_with_the_curves(t):
    root = spectra_cached(t)
    for convert in (True, False):
        for route, edit in DETECTOR_EDITS.items():
            inst = sdss(root)
            edit(t, inst, root, convert)
            what = f"{'converted' if convert else 'relabelled'} by {route}"
            labels = {band: read_filter_header(inst / f"{band}.dat")["DetectorType"] for band in "gr"}
            assert labels == dict.fromkeys("gr", ENERGY), what
            info = Filters.available("SLOAN", "SDSS", filter_root=root, include_remote=False)
            assert info["curve_detector_types"] == labels, f"{what}: the report gives the curves' own label"
            for name in ("info.json", "properties.json"):
                bands = json.loads((inst / name).read_text())["bands"]
                assert {b: (bands[b].get("curve") or bands[b])["DetectorType"] for b in "gr"} == labels, \
                    f"{what}: {name} agrees with the curves"
            line = next(line for line in _filters_info_text(t, root).splitlines() if line.startswith("  Detector  "))
            assert line.split(": ", 1)[1] == (
                "energy-counting (the curves were converted from photon-counting)" if convert
                else "energy-counting"), f"{what}: the information block says what the curves are"
            shutil.rmtree(inst)
    # Some bands converted: each is named. An unedited set reads as before.
    inst = sdss(root)
    assert "  Detector                 : photon-counting\n" in _filters_info_text(t, root)
    Filters.convert_detector_type(inst, "energy", bands=["r"])
    assert "  : photon-counting; r converted to energy-counting\n" in _filters_info_text(t, root).replace(
        "Detector                 ", "")


def _filters_info_text(t, root):
    t.capsys.readouterr()
    t.mp.setenv("COLUMNS", "120")
    assert run_cli(t.mp, "filters-info", "SLOAN/SDSS", "--base", str(root), "--offline") == 0
    return t.capsys.readouterr().out


@row
def review_of_a_mixed_set_asks_for_the_type(t):
    inst = sdss(root := spectra_cached(t), energy_band=True)
    narrow_terminal(t)
    prompts = answer(t.mp, "4")  # the target type is a numbered choice too: convert to energy
    review_detector_types(inst, root, "This product")
    assert prompts == ["[1-5, Enter = 1, 0/q/b = back] > "]
    assert t.capsys.readouterr().out.startswith(
        "This product is labelled photon-counting (from SVO) for g, r and is labelled\n"
        "energy-counting (from SVO) for i.\n"
        "  1) Keep it as it is  [Enter]\n"
        "  2) The label is wrong: change the label to energy-counting, keep the curve\n"
        "     values\n"
        "  3) The label is wrong: change the label to photon-counting, keep the curve\n"
        "     values\n"
        "  4) Convert the curve values to energy-counting, and relabel\n"
        "  5) Convert the curve values to photon-counting, and relabel\n")
    assert {b: read_filter_header(inst / f"{b}.dat")["DetectorType"] for b in "gri"} == dict.fromkeys("gri", ENERGY)
    assert "DetectorTypeConversion" not in read_filter_header(inst / "i.dat")


@row
def filters_detector_correct_and_convert_options(t):
    inst = sdss(spectra_cached(t))
    run_cli(t.mp, "filters-detector", str(inst), "--convert", "energy", "--bands", "g")
    assert "1 files, 1 changed" in t.capsys.readouterr().out
    assert read_filter_header(inst / "g.dat")["DetectorTypeConversion"] == "lambda"
    run_cli(t.mp, "filters-detector", str(inst / "r.dat"), "--correct", "energy")
    assert read_filter_header(inst / "r.dat")["DetectorType"] == ENERGY
    t.capsys.readouterr()
    assert run_cli(t.mp, "filters-detector", str(inst / "r.dat"), "--correct", "photon", "--json") == 0
    captured = t.capsys.readouterr()  # --json: one record per file on stdout, the summary on stderr
    assert json.loads(captured.out) == [{"path": str(inst / "r.dat"), "band": "r", "detector_type": "photon",
                                         "previous": "energy", "changed": True}]
    assert "1 files, 1 changed" in captured.err


@row
def download_flow_does_not_ask_about_the_detector_type(t):
    # It asked "Do you wish to edit/correct this?" after every download; the question is now asked only under
    # "Filter set information" (Niall, 10 Dec 2026). answer() fails the row on any further prompt.
    inst = sdss(root := spectra_cached(t))
    before = (inst / "g.dat").read_bytes()
    prompts = answer(t.mp, "")  # decline the composed version
    failures = []
    _fetch_instrument(SimpleNamespace(published=lambda f, i: inst, root=root), "SLOAN", "SDSS", failures, offer=True)
    assert len(prompts) == 1 and prompts[0].startswith("Build a composed version") and not failures
    assert "is labelled" not in t.capsys.readouterr().out and (inst / "g.dat").read_bytes() == before


# ======================================================================
# Photon- and energy-counting curves, and how a curve's type is resolved
# ======================================================================
NACO_URL = "https://www.eso.org/sci/facilities/paranal/instruments/naco/inst/filters/H_CONICA.dat"


def write_plain(path, wl, tr):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Wavelength,Transmission\n" + "".join(f"{float(w)!r},{float(t)!r}\n" for w, t in zip(wl, tr)))


def naco_h(root, wl, tr, detector_type, source):
    """NACO's H_CONICA, tagged the way the NJM mirror tags evidence-based bands; returns its bytes and path."""
    path = root / "Paranal" / "NACO" / "H_CONICA.dat"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_filter_file(path, wl, tr, detector_type=detector_type, source=source, wavelength_unit="Angstrom",
                      extra={"Components": "filter", "ComponentsSource": "original", "Sources": NACO_URL})
    return path.read_bytes(), path


@row
def normalize_detector_type_of_an_unknown_code(t):
    assert normalize_detector_type(2) is None


@row
def tag_resolves_by_filter_id(t):
    wl, tr = [5000.0, 6000.0], [0.5, 0.6]
    path = t.tmp / "GAIA" / "GAIA" / "G.dat"
    path.parent.mkdir(parents=True)
    write_filter_file(path, wl, tr, detector_type=ENERGY, source=SOURCE_ASSUMED, filter_id="GAIA/GAIA3.G")
    result = tag_filter_file(path, client=SVOClient({"GAIA/GAIA3.G": svo_record("GAIA/GAIA3.G", PHOTON, wl, tr)}))
    assert (result.detector_type, result.source, result.changed) == (PHOTON, SOURCE_SVO, True)
    assert read_filter_header(path)["DetectorType"] == PHOTON
    assert load_filter_curve(str(path)).detector_type == PHOTON
    # A FilterID found by matching the curve keeps that provenance when SVO is asked by the ID again.
    write_filter_header(path, {**read_filter_header(path), "DetectorTypeSource": SOURCE_SVO_MATCH})
    client = SVOClient({"GAIA/GAIA3.G": svo_record("GAIA/GAIA3.G", PHOTON, wl, tr)})
    assert tag_filter_file(path, client=client, force=True).source == SOURCE_SVO_MATCH
    # Without a client, SVO's own client is asked; Filters tags one file of a facility the same way.
    t.mp.setattr(fm, "SVOMetadataClient", lambda: client)
    assert fm.resolve_detector_type(path) == (PHOTON, "GAIA/GAIA3.G", SOURCE_SVO, "")
    [tagged] = Filters.tag_detector_types(path, facility="GAIA", force=True)
    assert (tagged["path"], tagged["detector_type"], tagged["source"]) == (str(path), PHOTON, SOURCE_SVO_MATCH)


@row
def tag_matches_svo_id_embedded_in_filename(t):
    wl, tr = [4000.0, 5000.0, 6000.0], [0.1, 0.9, 0.2]
    write_plain(t.tmp / "Argus" / "raw" / "SLOAN_SDSS.g.dat", wl, tr)
    client = SVOClient({"SLOAN/SDSS.g": svo_record("SLOAN/SDSS.g", PHOTON, wl, tr)})
    result = tag_filter_tree(t.tmp, client=client)[0]
    assert (result.detector_type, result.filter_id) == (PHOTON, "SLOAN/SDSS.g")


@row
def curve_mismatch_is_not_accepted(t):
    path = t.tmp / "GAIA" / "GAIA" / "G.dat"
    write_plain(path, [5000.0, 6000.0], [0.5, 0.6])
    client = SVOClient({"GAIA/GAIA.G": svo_record("GAIA/GAIA.G", PHOTON, [5000.0, 6000.0], [0.5, 0.7])})
    assert tag_filter_file(path, client=client).source == SOURCE_ASSUMED
    # The same curve under two SVO IDs with different types names neither; one of another length is no match.
    client = SVOClient({"GAIA/GAIA2.G": svo_record("GAIA/GAIA2.G", PHOTON, [5000.0, 6000.0], [0.5, 0.6]),
                        "GAIA/GAIA3.G": svo_record("GAIA/GAIA3.G", ENERGY, [5000.0, 6000.0], [0.5, 0.6]),
                        "GAIA/GAIA0.G": svo_record("GAIA/GAIA0.G", PHOTON, [5000.0, 5500.0, 6000.0], [0.5, 1, 0.6])},
                       listing=["GAIA/GAIA2.G", "GAIA/GAIA3.G", "GAIA/GAIA0.G"])
    result = tag_filter_file(path, client=client)
    assert (result.detector_type, result.source) == (PHOTON, SOURCE_ASSUMED)  # as it is read untagged; was energy
    assert result.note == "curve matches SVO filters with conflicting detector types (GAIA/GAIA2.G, GAIA/GAIA3.G)"


# Source precedence: evidence outranks SVO, with or without --force
@row
def force_does_not_replace_user_override(t):
    wl, tr = [4000.0, 5000.0, 6000.0], [0.1, 0.9, 0.2]
    path = t.tmp / "SLOAN" / "SDSS+detector_energy" / "g.dat"
    path.parent.mkdir(parents=True)
    write_filter_file(path, wl, tr, detector_type=ENERGY, source="user", wavelength_unit="Angstrom",
                      extra={"DetectorTypeOriginal": PHOTON})
    before = path.read_bytes()
    client = SVOClient({"SLOAN/SDSS+detector_energy.g": svo_record("SLOAN/SDSS+detector_energy.g", PHOTON, wl, tr)})
    result = tag_filter_tree(t.tmp, client=client, force=True)[0]
    assert (result.detector_type, result.source, result.kept) == (ENERGY, "user", True)
    assert path.read_bytes() == before


@row
def force_keeps_assumed_type_when_nothing_matches(t):
    before, path = naco_h(t.tmp, [15000.0, 16000.0, 17000.0], [0.1, 0.9, 0.1], PHOTON, SOURCE_ASSUMED)
    result = tag_filter_tree(t.tmp, client=SVOClient(), force=True)[0]
    assert (result.detector_type, result.source, result.changed, result.kept) == (
        PHOTON, SOURCE_ASSUMED, False, False)
    assert path.read_bytes() == before


@row
def cli_reports_kept_types(t):
    wl, tr = [15000.0, 16000.0, 17000.0, 18000.0], [0.0, 0.9, 0.95, 0.0]
    before, path = naco_h(t.tmp, wl, tr, PHOTON, SOURCE_INFERRED)
    client = SVOClient({"Paranal/NACO.H_CONICA": svo_record("Paranal/NACO.H_CONICA", ENERGY, wl, tr)})
    t.mp.setattr("sed_tools.filters.curve_metadata.SVOMetadataClient", lambda *a, **k: client)
    run_cli(t.mp, "filters-detector", str(t.tmp), "--force")
    out = t.capsys.readouterr().out
    assert "1 files, 0 changed" in out
    assert "1 kept their DetectorType" in out and "1 of them resolve to the other type" in out
    assert "kept photon [inferred]: inferred outranks svo-curve-match; svo-curve-match gives energy" in out
    assert path.read_bytes() == before


@row
def cli_tags_an_installed_set_by_its_name(t):
    # "filters-detector GAIA/GAIA --dry-run" took the name for a path and reported 0 files (notebooks review,
    # 24 Nov 2026); --correct and --convert already took a set's name under the filter root.
    wl, tr = [15000.0, 16000.0, 17000.0, 18000.0], [0.0, 0.9, 0.95, 0.0]
    naco_h(t.tmp / "filters", wl, tr, PHOTON, SOURCE_INFERRED)
    t.mp.setattr(Filters, "_filter_root", t.tmp / "filters")
    t.mp.setattr("sed_tools.filters.curve_metadata.SVOMetadataClient", lambda *a, **k: SVOClient())
    t.mp.chdir(t.tmp)
    run_cli(t.mp, "filters-detector", "Paranal/NACO", "--dry-run")
    assert "1 files, 0 would change" in t.capsys.readouterr().out
    assert run_cli(t.mp, "filters-detector", "Paranal/NACO", "--dry-run", "--json") == 0
    captured = t.capsys.readouterr()  # --json: one record per file on stdout, the summary on stderr
    [record] = json.loads(captured.out)
    assert Path(record["path"]).name == "H_CONICA.dat" and "1 files, 0 would change" in captured.err
    assert (record["detector_type"], record["source"], record["changed"], record["kept"]) == (
        PHOTON, SOURCE_INFERRED, False, False)
    with pytest.raises(FileNotFoundError, match="No filter file or set at"):
        Filters.tag_detector_types("Paranal/Nothing", dry_run=True)


# ======================================================================
# The filter library offline: compose, atmospheres, SVO, NJM's burst block
# ======================================================================
REAL_AVAILABILITY_CHECK = NJMFilterGrabber._check_availability
TEST_INDEX = njm_index({"Test": {"Camera": {"filters": ["g", "r"], "detector_types": {"photon": 2},
                                            "properties": "properties.json", "info": "info.json"}}})


def njm_offline(t):
    """Every NJM client of the filter library finds NJM down."""
    t.mp.setattr(filters_library.NJMFilterGrabber, "_check_availability", lambda self: False)


def _offline_then(t, scenario):
    """A row of the offline filter-library table, run with NJM down."""
    njm_offline(t)
    scenario(t)


def skycalc_paranal(directory):
    """What SkyCalc builds for paranal: one energy-counting grid point, airmass 1.2 and PWV 2.5."""
    directory.mkdir(parents=True)
    write_filter_file(directory / "a.dat", [3000., 7000.], [0.8, 0.8], detector_type="energy",
                      source="component", wavelength_unit="Angstrom", extra={"Components": "atmosphere"})
    AtmosphereGrid("paranal", [{"airmass": 1.2, "pwv": 2.5, "file": "a.dat"}]).save(directory)


def new_camera_svo(**more):
    """SVO listing NewFacility/NewCamera, with band g."""
    return SimpleNamespace(list_facilities=lambda: [Facility("NewFacility", "New facility")],
                           list_instruments=lambda facility: [Instrument(facility, "NewCamera", "New camera")],
                           list_filters=lambda f, i: [FilterRow("NewFacility/NewCamera.g", "g", f, i, "")], **more)


def flat_record(filter_id):
    return svo_record(filter_id, PHOTON, [4000., 6000.], np.ones(2), "Filter")


class BurstBlockedNJM:
    """NJM answering the first ``blocked`` requests with 403, as Apache's burst block does; ``calls`` lists
    (method, path)."""

    def __init__(self, files, blocked=0, head_error=None, head_status=301):
        self.files, self.blocked, self.head_error, self.head_status = files, blocked, head_error, head_status
        self.headers, self.verify, self.calls = {}, True, []

    def _answer(self, method, url, status, text=""):
        self.calls.append((method, url[len(NJM):]))
        if self.blocked:
            self.blocked -= 1
            status, text = 403, "Forbidden"
        return Resp(text, status)

    def head(self, url, timeout=None, verify=None):
        if self.head_error is not None:
            self.calls.append(("HEAD", url[len(NJM):]))
            raise self.head_error
        return self._answer("HEAD", url, self.head_status)

    def get(self, url, timeout=None, headers=None, **kwargs):
        rel = url[len(NJM) + 1:]
        return self._answer("GET", url, 200 if rel in self.files else 404, self.files.get(rel, ""))


def blocked_grabber(t, session):
    """An NJMFilterGrabber on ``session`` whose waits are recorded, not waited; returns it and the waits."""
    delays = []
    t.mp.setattr("sed_tools.filters.njm.time", SimpleNamespace(sleep=delays.append))
    grabber = NJMFilterGrabber(base_dir=str(t.tmp))  # its availability is patched off by the row's setup
    grabber.session = session
    return grabber, delays


@njm_offline_row
def weighting_override_accepts_unknown_published_contents(t):
    directory = t.tmp / "Mystery" / "Camera"
    directory.mkdir(parents=True)
    write_filter_file(directory / "g.dat", [4000., 6000.], [1., 1.],
                      detector_type=PHOTON, source="svo", wavelength_unit="Angstrom")
    out = Filters.compose(directory, "published", detector_type="energy", filter_root=t.tmp)
    assert read_filter_header(out / "g.dat")["DetectorType"] == "energy"


@njm_offline_row
def unresolved_instrument_rejects_extra_detector_or_optics(t):
    instrument = components_camera(t.tmp / "filters", ground_based=True)
    manifest = InstrumentManifest.load(instrument)
    manifest.published_bands["g"] = "filter+instrument"
    manifest.save(instrument)
    with pytest.raises(ComponentError, match="unresolved"):
        build_product(instrument, "published+qe", bands=["g"])


@njm_offline_row
def manifest_role_must_match_component_header(t):
    instrument = components_camera(t.tmp / "filters", ground_based=True)
    path = instrument / InstrumentManifest.load(instrument).component_file("filter", "g")
    path.write_text(path.read_text().replace("Components=filter", "Components=filter+qe"))
    with pytest.raises(ComponentError, match="disagree"):
        build_product(instrument, "filter", bands=["g"])


@njm_offline_row
def atmosphere_requires_pwv_when_grid_is_ambiguous(t):
    grid = AtmosphereGrid("paranal", [{"airmass": 1.2, "pwv": 1., "file": "a.dat"},
                                      {"airmass": 1.2, "pwv": 3., "file": "b.dat"}])
    with pytest.raises(ComponentError, match="choose pwv"):
        grid.find(AtmosphereSpec("paranal", 1.2))
    assert grid.find(AtmosphereSpec("paranal", 1.2, 3)) == "b.dat"


@njm_offline_row
def skycalc_fallback_requests_only_the_instruments_site(t):
    instrument = with_site(components_camera(t.tmp / "filters", ground_based=True))
    library, calls = FilterLibrary(instrument.parent.parent), []
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kw: calls.append(kw) or skycalc_paranal(
        library.atmosphere_root / "paranal"))
    library.compose(instrument, "filter", atmosphere={"airmass": 1.2, "pwv": 2.5})
    assert calls[0]["sites"] == ["paranal"]
    assert calls[0]["airmasses"] == [1.2]
    assert calls[0]["pwvs"] == [2.5]
    library.compose(instrument, "filter", atmosphere={"airmass": 1.2, "pwv": 2.5})
    assert len(calls) == 1  # installed grid needs no source requests


@njm_offline_row
def svo_availability_works_without_njm_or_downloads(t):
    library = FilterLibrary(t.tmp)
    library.svo = new_camera_svo(metadata_client=SimpleNamespace(get_filter=flat_record))
    info = library.available("NewFacility", "NewCamera")
    assert info["availability_source"] == "svo"
    assert info["buildable"] == ["filter"]
    assert info["atmosphere"] is False
    assert not list(t.tmp.rglob("*.dat"))


@njm_offline_row
def undeclared_partial_download_is_not_accepted(t):
    # A legacy index may have been built after failures.
    directory = put(t.tmp / "Test" / "Camera", {"g.dat": "4000 1\n6000 1\n", "Camera": "g.dat\n"})
    assert not FilterLibrary.published_complete(directory)


@njm_offline_row
def burst_block_403_is_not_reported_as_an_outage(t):
    session = BurstBlockedNJM({"index.json": TEST_INDEX}, blocked=2)  # HEAD and the first index GET
    grabber, delays = blocked_grabber(t, session)
    assert REAL_AVAILABILITY_CHECK(grabber) is True
    assert session.calls == [("HEAD", ""), ("GET", "/index.json"), ("GET", "/index.json")]
    assert delays == [1]  # the grabber's usual wait before retrying a 403

    grabber._available = True
    assert grabber.discover_facilities() == ["Test"]  # reuses the index fetched by the check
    assert len(session.calls) == 3
    # A 429 is waited out for as long as NJM's Retry-After asks.
    answers = [Resp("", 429), Resp(TEST_INDEX)]
    answers[0].headers = {"Retry-After": "7"}
    grabber.session = SimpleNamespace(get=lambda url, **kwargs: answers.pop(0))
    assert grabber._get(f"{NJM}/index.json").text == TEST_INDEX and delays == [1, 7]
    # A transient 503 with an index.json that is not JSON, or has no filters, is still NJM answering.
    for index in ("<html>busy</html>", json.dumps({"generated": "2026-11-25"})):
        filters_njm._STATE.reset()
        grabber, _ = blocked_grabber(t, BurstBlockedNJM({"index.json": index}, head_status=503))
        assert REAL_AVAILABILITY_CHECK(grabber) is True and grabber._index_data is None
    grabber._available = True
    with t.caplog.at_level(logging.WARNING):
        assert grabber.discover_facilities() == []  # nor does the directory listing (404) list any
    assert "Cannot read NJM's index.json (it has no 'filters' section); listing the filters directory" in t.caplog.text
    # A facility described in an unexpected form lists no instruments.
    grabber = njm_filters(t, t.tmp, {"index.json": json.dumps(
        {"filters": {"facilities_detailed": {"Fac": {"instruments": ["Cam"]}}}})})
    with t.caplog.at_level(logging.WARNING):
        assert grabber.discover_instruments("Fac") == []
    assert "NJM's index.json describes Fac in an unexpected form" in t.caplog.text


@njm_offline_row
def outages_and_refusals_are_still_reported_as_down(t):
    down = BurstBlockedNJM({}, head_error=requests.ConnectionError("no route to host"))
    grabber, delays = blocked_grabber(t, down)
    assert REAL_AVAILABILITY_CHECK(grabber) is False
    assert down.calls == [("HEAD", "")] and delays == []

    filters_njm._STATE.reset()  # each case as in a new process: an outage pauses NJM process-wide
    missing = BurstBlockedNJM({"index.json": TEST_INDEX}, head_status=404)
    grabber, delays = blocked_grabber(t, missing)
    assert REAL_AVAILABILITY_CHECK(grabber) is False and missing.calls == [("HEAD", "")]

    filters_njm._STATE.reset()
    blocked = BurstBlockedNJM({"index.json": TEST_INDEX}, blocked=10)  # still blocked after the retries
    grabber, delays = blocked_grabber(t, blocked)
    assert REAL_AVAILABILITY_CHECK(grabber) is False
    assert delays == [1, 60] and len(blocked.calls) == 4


@njm_offline_row
def svo_fallback_tracks_and_recovers_partial_downloads(t):
    browser = SVOFilterBrowser(base_dir=str(t.tmp))
    listing = new_camera_svo()
    browser.list_facilities, browser.list_instruments = listing.list_facilities, listing.list_instruments
    browser.list_filters = lambda f, i: [FilterRow(f"NewFacility/NewCamera.{b}", b, "NewFacility", "NewCamera", "")
                                         for b in ("g", "r")]
    browser.metadata_client.get_filter = lambda fid: None if fid.endswith(".r") else flat_record(fid)
    library = FilterLibrary(t.tmp)
    library.svo = browser
    with pytest.raises(ComponentError, match="Incomplete passband"):
        library.published("NewFacility", "NewCamera")
    directory = t.tmp / "NewFacility" / "NewCamera"
    assert InstrumentManifest.load(directory).missing_files(directory) == ["r.dat"]
    browser.metadata_client.get_filter = flat_record
    assert library.published("NewFacility", "NewCamera") == directory
    assert FilterLibrary.published_complete(directory)


@njm_offline_row
def original_source_failure_falls_back_to_svo(t):
    def download_svo(rows):
        write_filter_file(t.tmp / "Paranal" / "HAWKI" / "J.dat", [4000., 5000.], [0.5, 0.9],
                          detector_type=PHOTON, source="svo", extra={"Components": "filter"})
        InstrumentManifest("Paranal", "HAWKI", ["J"]).save(t.tmp / "Paranal" / "HAWKI")

    bundled(t)  # no SVO equivalent recorded for HAWKI (NJM's claims of 13 Nov 2026 give it one): SVO's own lists
    library = FilterLibrary(t.tmp)
    library.svo = SimpleNamespace(
        list_facilities=lambda: [Facility("Paranal", "Paranal")],
        list_instruments=lambda f: [Instrument("Paranal", "HAWKI", "HAWKI")],
        list_filters=lambda f, i: [FilterRow("Paranal/HAWKI.J", "J", "Paranal", "HAWKI", "")],
        download_filters=download_svo)
    # Before anything is installed, its bands are those of its tabular source.
    info = library.available("Paranal", "HAWKI", remote=False)
    assert info["availability_source"] == "original" and "J" in info["bands"]
    # The builder fails for another reason, and SVO lists nothing: every source says why.
    listed, library.svo.list_filters = library.svo.list_filters, lambda f, i: []
    t.mp.setattr(filters_library, "get_builder", lambda name: raising(RuntimeError("the ESO page moved")))
    with pytest.raises(ComponentError, match="No source can provide Paranal/HAWKI: .*original source: the ESO "
                                             "page moved; SVO: SVO returned no filters for Paranal/HAWKI"):
        library.published("Paranal", "HAWKI")
    library.svo.list_filters = listed
    t.mp.setattr(filters_library, "get_builder", lambda name: raising(requests.ConnectionError("ESO offline")))
    directory = t.tmp / "Paranal" / "HAWKI"
    directory.mkdir(parents=True)
    assert library.published("Paranal", "HAWKI") == directory
    assert read_filter_header(directory / "J.dat")["DetectorTypeSource"] == "svo"


@njm_offline_row
def inventory_offline_cli_emits_clean_json(t):
    assert run_cli(t.mp, "filters-inventory", "--offline", "--json", "--base", str(t.tmp)) == 0
    report = json.loads(t.capsys.readouterr().out)
    assert report["instruments"]
    assert report["errors"] == []


# ======================================================================
# Filter properties: definitions, Vega and Sun quantities, A_f/A_V
# ======================================================================
def box(lo=4000.0, hi=6000.0, ramp=1e-3, n=4001):
    """A top-hat filter with near-vertical edges (zero just outside lo..hi)."""
    inner = np.linspace(lo, hi, n)
    return np.concatenate([[lo - ramp], inner, [hi + ramp]]), np.concatenate([[0.0], np.ones(n), [0.0]])


def gaussian(center=5500.0, sigma=300.0):
    lam = np.linspace(center - 6 * sigma, center + 6 * sigma, 6001)
    return lam, np.exp(-0.5 * ((lam - center) / sigma) ** 2)


@row
def box_filter_definitions(t):
    lo, hi = 4000.0, 6000.0
    p = filter_properties(*box(lo, hi), detector_type="photon")
    assert p["WavelengthMean"] == pytest.approx((lo + hi) / 2, rel=1e-6)
    assert p["WidthEff"] == pytest.approx(hi - lo, rel=1e-5)
    assert p["FWHM"] == pytest.approx(hi - lo, rel=1e-5)
    assert p["WavelengthCen"] == pytest.approx((lo + hi) / 2, rel=1e-6)
    assert (p["WavelengthMin"], p["WavelengthMax"]) == (pytest.approx(lo), pytest.approx(hi))
    # photon-counting pivot: λp² = ∫ λ T dλ / ∫ T/λ dλ
    assert p["WavelengthPivot"] == pytest.approx(math.sqrt((hi**2 - lo**2) / 2 / math.log(hi / lo)), rel=1e-6)


@row
def vega_quantities_need_coverage_where_the_filter_transmits(t):
    lam, tr = gaussian(50000.0, 3000.0)
    p = filter_properties(lam, tr, "photon", vega=(np.array([900.0, 30000.0]), np.array([1e-9, 1e-12])))
    assert p["ZeroPointVega_Jy"] is None and p["WavelengthEff"] is None
    assert p["ABminusVega"] is None and p["STminusVega"] is None
    assert p["ZeroPointAB_Jy"] == AB_JY
    # A negligible tail beyond the spectrum counts as zero flux, as in SED_Tools photometry.
    vega = (np.linspace(900.0, 7400.0, 2000), np.full(2000, 1e-9))
    lam, tr = gaussian(5500.0, 300.0)  # tabulated out to 7300 A; above 1 % of peak only to ~6400 A
    tail = np.concatenate([lam, [8000.0]]), np.concatenate([tr, [0.0]])
    assert filter_properties(*tail, "photon", vega=vega)["ZeroPointVega_flam"] == pytest.approx(1e-9, rel=1e-6)


@row
def a_coarse_curve_sees_the_spectrum_between_its_samples(t):
    from sed_tools.photometry import FilterCurve, band_average_flux_lambda

    # A flat band tabulated at three points, and a flat spectrum with a line between them (height 11 from 4401 to
    # 4599 Å, 1 Å edges): (2000 + 1980 + 10) / 2000 = 1.995, where the curve's own samples see 1.0. The spectrum's
    # steps in the band are flat or shorter than lambda/100, so the band grid holds only its samples: exact.
    curve = FilterCurve("c", np.array([4000.0, 5000.0, 6000.0]), np.ones(3), {}, detector_type=ENERGY)
    spectrum = (np.array([3000.0, 4400.0, 4401.0, 4599.0, 4600.0, 7000.0]),
                np.array([1.0, 1.0, 11.0, 11.0, 1.0, 1.0]))
    assert band_average_flux_lambda(*spectrum, curve) == pytest.approx(1.995, rel=1e-12)
    p = filter_properties(curve.wavelength, curve.transmission, ENERGY, vega=spectrum, sun=spectrum)
    assert p["ZeroPointVega_flam"] == pytest.approx(1.995, rel=1e-12) and p["Fsun"] == pytest.approx(1.995, rel=1e-12)


@row
def a_long_gap_between_samples_is_one_line_for_every_band_quantity(t):
    from sed_tools.photometry import SPEED_OF_LIGHT_ANG_PER_S, FilterCurve, band_average_flux_lambda, band_average_flux_nu

    # Two samples 8000 A apart, T falling linearly from 1 to 0: pivot^2 = int T / int T/lambda^2 = 4000 / ((2 - ln 3) / 8000),
    # 5958 A (the trapezoid on the two samples gave 4000 A, as if T/lambda^2 were the line).
    lam, tr = np.array([4000.0, 12000.0]), np.array([1.0, 0.0])
    pivot = math.sqrt(4000.0 * 8000.0 / (2.0 - math.log(3.0)))
    curve = FilterCurve("gap", lam, tr, {}, detector_type=ENERGY)
    # The spectra follow the log rule between their samples (Q12); the band grid's steps of lambda/100 follow that
    # curve to 1.6e-6 on the smooth spectrum and to 1.2e-3 on the steep one (x5 in 100 A, two grid steps).
    spectra = [(np.array([3000.0, 6000.0, 6100.0, 13000.0]), np.array([2.0, 1.0, 5.0, 0.5]), 2e-3),
               (np.array([3000.0, 13000.0]), np.array([1.0, 3.0]), 1e-5)]
    fine = np.linspace(4000.0, 12000.0, 400001)  # the same curves, resolved: the reference f_nu
    for sl, sf, tolerance in spectra:
        f, w = 10.0 ** np.interp(fine, sl, np.log10(sf)), np.interp(fine, lam, tr)
        f_nu = np.trapezoid(f * w, fine) / np.trapezoid(w * SPEED_OF_LIGHT_ANG_PER_S / fine**2, fine)
        assert band_average_flux_nu(sl, sf, curve) == pytest.approx(f_nu, rel=tolerance)
        assert band_average_flux_nu(sl, sf, curve) / band_average_flux_lambda(sl, sf, curve) == pytest.approx(
            pivot**2 / SPEED_OF_LIGHT_ANG_PER_S, rel=1e-8)
    p = filter_properties(lam, tr, ENERGY, vega=spectra[0][:2])
    assert p["WavelengthPivot"] == pytest.approx(pivot, rel=1e-8)
    assert p["ZeroPointVega_Jy"] == pytest.approx(band_average_flux_nu(*spectra[0][:2], curve) / 1e-23, rel=1e-12)


@row
def a_spectrum_is_log_linear_between_positive_samples_and_linear_next_to_others(t):
    # Cubes were built log-linear, with a zero or negative sample stored as 1e-300 and the steps beside it emptied,
    # and photometry was linear: one rule for both now (Nill, 25 Nov 2026, Q12: "log, straight line where needed").
    from sed_tools.cube.build import resample_to_grid as cube_rule
    from sed_tools.photometry import FilterCurve, band_average_flux_lambda, resample_to_grid

    assert cube_rule is resample_to_grid
    wl, flux = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0]), np.array([1.0, 4.0, 0.0, -2.0, 6.0])
    out = resample_to_grid(wl, flux, [500.0, 1500.0, 2500.0, 3000.0, 3500.0, 4000.0, 4500.0, 6000.0])
    assert out[0] == out[-1] == 0.0 and out[1] == pytest.approx(2.0, rel=1e-12)  # outside; the geometric midpoint
    assert list(out[2:7]) == [2.0, 0.0, -1.0, -2.0, 2.0]  # straight lines beside a zero or negative sample
    # Photometry follows it: a box band over one step beside a zero sample sees that step's straight line.
    box = FilterCurve("box", np.array([2000.0, 3000.0]), np.ones(2), {}, detector_type=ENERGY)
    assert band_average_flux_lambda(wl, flux, box) == pytest.approx(2.0, rel=1e-12)


@row
def a_spectrum_ending_inside_a_band_stops_there(t):
    # Flux used to ramp down linearly from the spectrum's last sample to the next band-grid point, up to lambda/100
    # beyond it: 2.5 % too high here (review 24 Nov 2026, code.md L1).
    from sed_tools.photometry import FilterCurve, band_average_flux_lambda

    curve = FilterCurve("box", np.array([4000.0, 6000.0]), np.array([1.0, 1.0]), {}, detector_type=ENERGY)
    for sl in (np.linspace(3000.0, 5000.5, 2001), np.linspace(4999.5, 7000.0, 2001)):
        assert band_average_flux_lambda(sl, np.ones_like(sl), curve) == pytest.approx(1000.5 / 2000.0, rel=1e-12)


@row
def ab_zero_points_from_first_principles(t):
    # Computed here from the definitions, not by the package: a box curve's pivot is sqrt(a b), its AB zero point
    # 3631 Jy c / pivot^2, and a flat 3631 Jy spectrum is AB magnitude 0. A 0.03 % error in 3631 Jy or 0.1 % in the
    # zero point passed every row but golden, which CI does not run (review 24 Nov 2026, tests.md R2).
    from sed_tools.photometry import FilterCurve, _band_magnitude

    c, a, b = 2.99792458e18, 4000.0, 6000.0  # Å/s; the box's edges
    lam, tr = np.array([a, a, b, b]), np.array([0.0, 1.0, 1.0, 0.0])
    assert filter_properties(lam, tr, ENERGY)["ZeroPointAB_flam"] == pytest.approx(3631e-23 * c / (a * b), rel=1e-9)
    wl = np.linspace(3000.0, 7000.0, 40001)
    magnitude = _band_magnitude(wl, 3631e-23 * c / wl**2, FilterCurve("box", lam, tr, {}), "AB", None)[2]
    assert magnitude == pytest.approx(0.0, abs=1e-6)
    # ST, also from its definition: m_ST = -2.5 log10(f_lambda / 3.631e-9 erg/s/cm2/A), f_lambda the band's average
    # over wavelength. A flat spectrum of 3.631e-9 is magnitude 0 and one of twice that -2.5 log10 2; averaged over
    # frequency instead, the flux is of order 1e-20 and the magnitude about +28 (review 8 Dec 2026, tests S4).
    from sed_tools.photometry import band_magnitude

    flat = np.full(wl.size, 3.631e-9)
    assert band_magnitude(wl, flat, FilterCurve("box", lam, tr, {}), "ST") == (
        pytest.approx(3.631e-9, rel=1e-12), pytest.approx(0.0, abs=1e-12)), "ST magnitude of the ST zero-point flux"
    assert band_magnitude(wl, 2 * flat, FilterCurve("box", lam, tr, {}), "ST")[1] == pytest.approx(
        -2.5 * math.log10(2.0), abs=1e-12), "ST magnitude of twice the ST zero-point flux"


@row
def rejects_unusable_curves(t):
    with pytest.raises(ValueError):
        filter_properties([5000.0], [1.0])
    with pytest.raises(ValueError):
        filter_properties([4000.0, 5000.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        filter_properties([4000.0, 5000.0], [1.0, 1.0], detector_type="quantum")


@row
def afav_is_none_outside_the_laws_range(t):
    pytest.importorskip("dust_extinction")
    from dust_extinction.parameter_averages import F99

    lo, hi = F99.x_range  # inverse microns: 1000 A to 33333 A
    assert extinction_ratio(1e4 / hi * 1.001) is not None
    assert extinction_ratio(1e4 / hi * 0.999) is None
    assert extinction_ratio(1e4 / lo * 0.999) is not None
    assert extinction_ratio(1e4 / lo * 1.001) is None
    assert filter_properties(*gaussian(50000.0, 3000.0), "photon")["AfAv"] is None  # WISE W2-like
    law = extinction_law()
    assert law["valid_range_angstrom"] == pytest.approx([1000.0, 1e5 / 3])
    assert law["dust_extinction_version"] and law["R_V"] == 3.1


@row
def afav_is_none_without_dust_extinction(t):
    t.mp.setitem(sys.modules, "dust_extinction", None)  # makes the import fail
    t.mp.setitem(sys.modules, "dust_extinction.parameter_averages", None)
    t.mp.setattr(fp, "_f99_model", None)  # forget a model built by an earlier row
    with pytest.warns(UserWarning, match="dust_extinction"):
        p = filter_properties(*gaussian(5500.0, 300.0), "photon")
    assert p["AfAv"] is None and p["WavelengthPivot"] > 0
    assert extinction_ratio(5500.0) is None
    assert "valid_range_angstrom" not in extinction_law()
    t.mp.setattr(fp.metadata, "version", raising(fp.metadata.PackageNotFoundError("dust_extinction")))
    assert extinction_law()["dust_extinction_version"] is None


@row
def helpers_pass_the_sun_through(t):
    inst = t.tmp / "Test" / "Camera"
    inst.mkdir(parents=True)
    write_filter_file(inst / "V.dat", *gaussian(5500.0, 300.0), detector_type="photon", source="svo")
    sun = (np.linspace(1000.0, 30000.0, 100), np.full(100, 185.0))
    assert curve_properties(inst / "V.dat", sun=sun)["Fsun"] == pytest.approx(185.0)
    # A curve with no properties is recorded with why, and with its header's labels.
    write_filter_file(inst / "X.dat", [5000.0, 6000.0], [0.0, 0.0], detector_type="photon", source="svo")
    assert properties_record(inst / "X.dat") == {"error": "the filter curve has no positive transmission",
                                                 "DetectorType": "photon", "DetectorTypeSource": "svo"}


# ======================================================================
# Atmosphere sites: legacy and team sites, provenance, unstated airmass, and errors that say what to choose
# ======================================================================
LEGACY_SITE = {"altitude_m": 2207.0, "entries": [{"airmass": 1.2, "file": "am1.20.dat", "pwv": None}],
               "notes": "", "schema": 1, "site": "ctio_des", "source": "DES standard atmosphere"}


def site_camera(root, facility="Test", instrument="Camera", *, default_site=None, sites=(), outside="error"):
    """A ground-based instrument with one band g (a Gaussian at 5000 Å) and the given atmosphere sites."""
    inst = root / facility / instrument
    inst.mkdir(parents=True)
    write_filter_file(inst / "g.dat", WL, gauss(5000, 200), detector_type=PHOTON,
                      source="svo", wavelength_unit="Angstrom", extra={"Components": "filter"})
    manifest = InstrumentManifest.load(inst)
    manifest.facility, manifest.instrument = facility, instrument
    manifest.ground_based = True
    manifest.default_site = default_site
    manifest.atmosphere_sites = list(sites)
    manifest.outside_range = outside
    manifest.save(inst)
    return inst


def team_curve(wavelength, transmission):
    """An atmosphere table as a team publishes it."""
    return DerivedCurve("u", lambda session: (np.array(wavelength), np.array(transmission)), "")


def team_atmosphere(root, name, entries, **kw):
    """A team atmosphere site; ``entries`` are (airmass, pwv, (wavelengths, transmission))."""
    write_site(root, team_site(name, [(am, pwv, team_curve(*curve)) for am, pwv, curve in entries], **kw), None)


@row
def legacy_site_manifest_round_trips_unchanged(t):
    text = json.dumps(LEGACY_SITE, indent=2, sort_keys=True) + "\n"
    put(t.tmp / "ctio_des", {"manifest.json": text})
    AtmosphereGrid.load(t.tmp / "ctio_des").save(t.tmp / "ctio_des")
    assert (t.tmp / "ctio_des" / "manifest.json").read_text() == text


@row
def instrument_manifest_without_extra_sites_has_no_new_key(t):
    inst = site_camera(t.tmp, default_site="lsst_std")
    assert "atmosphere_sites" not in json.loads((inst / "manifest.json").read_text())


@row
def grid_entries_need_a_numeric_airmass(t):
    with pytest.raises(ComponentError, match="unstated"):
        AtmosphereGrid("s", [{"airmass": None, "pwv": None, "file": "a.dat"}])
    with pytest.raises(ComponentError, match="s: atmosphere kind must be one of"):
        AtmosphereGrid("s", [], kind="guessed")
    with pytest.raises(ComponentError, match="s: unknown outside-range policy 'wrap'"):
        AtmosphereGrid("s", [], outside_range="wrap")
    two = AtmosphereGrid("s", [], unstated=[{"file": "a.dat"}, {"file": "b.dat"}])
    with pytest.raises(ComponentError, match="s: 2 atmospheres of unstated airmass; the site manifest must name one"):
        two.find(AtmosphereSpec("s", None))


# Registering a team atmosphere as a site
@row
def write_site_records_provenance_and_derivation(t):
    verbatim = DerivedCurve("https://team/atm10.dat", derived([0.4, 0.7, 0.8]), derivation="", note="as published")
    site = team_site(entries=[(1.0, 1.5, verbatim),
                              (1.2, None, DerivedCurve("https://team/a | https://team/b", derived([0.5, 0.8, 0.9]),
                                                       "a / b"))],
                     terms="Cite us.", outside_range="error")
    site_dir = write_site(t.tmp, site, None)

    raw = json.loads((site_dir / "manifest.json").read_text())
    assert raw["kind"] == "team" and raw["model"] == "MODTRAN" and raw["terms"] == "Cite us."
    assert raw["entries"][0] == {"airmass": 1.0, "pwv": 1.5, "file": "am1.00_pwv1.5.dat",
                                 "source": "https://team/atm10.dat", "note": "as published"}
    assert raw["entries"][1]["derivation"] == "a / b"
    assert "unstated" not in raw
    original, computed = (read_filter_header(site_dir / e["file"]) for e in raw["entries"])
    assert original["ComponentsSource"] == "original" and computed["ComponentsSource"] == "derived"
    assert computed["Atmosphere"] == "site=here_team airmass=1.2"
    assert all(released_mesa_reads(site_dir / e["file"]) for e in raw["entries"])


@row
def write_site_without_provenance_keeps_the_legacy_layout(t):
    site = SiteAtmosphere("ctio_des", 2207.0, [(1.2, None, DerivedCurve("u", derived([0.5, 0.8, 0.9]), ""))],
                          "DES standard atmosphere")
    write_site(t.tmp, site, None)
    assert json.loads((t.tmp / "ctio_des" / "manifest.json").read_text()) == LEGACY_SITE
    assert "ComponentsSource" not in read_filter_header(t.tmp / "ctio_des" / "am1.20.dat")


@row
def unstated_airmass_is_listed_apart_and_selected_explicitly(t):
    write_site(t.tmp, team_site("plexus_team", entries=[(None, None, DerivedCurve("u", derived([0.5, 0.8, 0.9]), ""))]),
               None)
    raw = json.loads((t.tmp / "plexus_team" / "manifest.json").read_text())
    assert raw["entries"] == [] and raw["unstated"][0]["file"] == "am_unstated.dat"
    # Released SED_Tools lists every served site with float(e["airmass"]).
    assert sorted({float(e["airmass"]) for e in raw["entries"]}) == []

    grid = AtmosphereGrid.load(t.tmp / "plexus_team")
    assert grid.find(AtmosphereSpec("plexus_team", None)) == "am_unstated.dat"
    assert grid.find(AtmosphereSpec("plexus_team", 1.0)) is None
    assert AtmosphereSpec.coerce({"site": "plexus_team", "airmass": None}).label == "plexus_team_amunstated"
    with pytest.raises(ComponentError, match="no pwv"):
        AtmosphereSpec("plexus_team", None, 2.0)


# Which sites an instrument may use
@row
def existing_single_site_instruments_are_unchanged(t):
    manifest = InstrumentManifest.load(site_camera(t.tmp / "filters", "LSST", "LSST", default_site="lsst_std"))
    assert manifest.sites() == ["lsst_std"]
    with pytest.raises(ComponentError,
                       match=r"observes from lsst_std; atmospheres from other sites \(.*\) are not mixed in"):
        resolve_atmosphere(manifest, AtmosphereSpec("paranal", 1.2, 2.5))


# Composition with team atmospheres
@row
def site_outside_range_overrides_the_instruments_policy(t):
    short = team_curve([4500.0, 5500.0], [0.9, 0.9])
    inst = site_camera(t.tmp / "filters", default_site="short_team", outside="edge")
    write_site(t.tmp / "atm", team_site("short_team", entries=[(1.2, None, short)], outside_range="error"), None)
    with pytest.raises(ComponentCoverageError):
        compose_band(inst, "g", [FILTER], atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "atm")
    # Unset on the site: the instrument's own convention (here edge) applies, as before.
    write_site(t.tmp / "atm2", team_site("short_team", entries=[(1.2, None, short)]), None)
    curve = compose_band(inst, "g", [FILTER], atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "atm2")
    assert curve.transmission.max() == pytest.approx(0.9 * 1.0, rel=1e-3)


@row
def add_component_points_atmospheres_to_sites(t):
    with pytest.raises(ComponentError, match="site of its own"):
        add_component(t.tmp, "atmosphere", [4000.0, 5000.0], [0.9, 0.9])


@row
def library_rebuilds_a_missing_team_site(t):
    njm_offline(t)
    inst = site_camera(t.tmp / "filters", "PAN-STARRS", "PS1")
    library, calls = FilterLibrary(t.tmp / "filters"), []

    def build(root, **kw):
        calls.append(kw)
        write_site(kw["atmosphere_root"], team_site("haleakala_ps1"), None)

    t.mp.setattr(filters_library, "get_builder", lambda name: calls.append(name) or build)
    path = library.prepare_atmosphere(InstrumentManifest.load(inst), AtmosphereSpec(None, 1.2))
    assert path.name == "am1.20.dat"
    assert calls[0] == "team_atmospheres" and calls[1]["sites"] == ["haleakala_ps1"]
    listing = library.atmospheres(remote=False)["haleakala_ps1"]
    assert listing["kind"] == "team" and listing["airmass"] == [1.2]


@row
def coverage_tolerance_allows_faint_wings_only(t):
    # Band: a Gaussian at 5000 A (sigma 200); atmosphere table from 4500 A.
    inst = site_camera(t.tmp / "filters", default_site="short_team")
    for name, tolerance in (("loose", 1e-2), ("tight", 1e-4)):
        team_atmosphere(t.tmp / name, "short_team", [(1.2, None, ([4500.0, 7000.0], [0.8, 0.8]))],
                        outside_range="error", coverage_tolerance=tolerance)
    curve = compose_band(inst, "g", [FILTER], atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "loose")
    assert curve.transmission[curve.wavelength < 4500].max() > 0  # the wing holds the edge value
    with pytest.raises(ComponentCoverageError, match="lies beyond it"):
        compose_band(inst, "g", [FILTER], atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "tight")


# Atmosphere and coverage errors say what to choose, not Python syntax
COVERAGE_ERROR = {
    "coverage_error_names_the_band_and_its_span": (
        {}, r"^Test/Camera band g: .* covers 4500-7000 A but the band spans"),
    "coverage_error_names_the_band_beyond_the_tolerance": (
        {"outside_range": "error", "coverage_tolerance": 1e-4}, r"^Test/Camera band g: .* lies beyond it"),
}


def _coverage_error(t, site_kw, match):
    # Used to be "am1.00_pwv1.dat covers 9000-56000 A but 70.25% of the band lies beyond it".
    inst = site_camera(t.tmp / "filters", default_site="short_team")
    team_atmosphere(t.tmp / "atm", "short_team", [(1.2, None, ([4500.0, 7000.0], [0.8, 0.8]))], **site_kw)
    with pytest.raises(ComponentCoverageError, match=match):
        compose_band(inst, "g", [FILTER], atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "atm")


@row
def the_atmosphere_named_as_a_component_without_conditions_is_refused_in_words(t):
    # The recipe "atmosphere" alone ended as "[Errno 17] File exists: '.../.compose-xxxxxxxx'" (the product had no
    # name, so its staging folder was the temporary folder itself), and filter,atmosphere as "AttributeError:
    # 'NoneType' object has no attribute 'site'". One cause: the role without an atmosphere chosen.
    inst = site_camera(t.tmp / "filters", default_site="short_team")
    team_atmosphere(t.tmp / "atm", "short_team", [(1.2, None, ([3000.0, 9000.0], [0.8, 0.8]))])
    said = ("Test/Camera: the components name the atmosphere, but no atmosphere was chosen. Give its airmass, with "
            "the PWV and the site where the instrument's atmospheres have them")
    for components in ("atmosphere", "filter,atmosphere", ["published", "atmosphere"]):
        with pytest.raises(ComponentError) as refused:
            build_product(inst, components, atmosphere_root=t.tmp / "atm")
        assert str(refused.value) == said, components
        with pytest.raises(ComponentError) as refused:
            compose_band(inst, "g", components, atmosphere_root=t.tmp / "atm")
        assert str(refused.value) == said, components
    assert not (inst / "products").exists() or not any((inst / "products").iterdir()), "nothing is left behind"
    assert not list(inst.glob(".compose-*"))
    # With its conditions the atmosphere alone is built, as before.
    out = build_product(inst, "atmosphere", atmosphere={"airmass": 1.2}, atmosphere_root=t.tmp / "atm")
    assert out.name == "+atm_short_team_am1.2" and read_filter_header(out / "g.dat")["Components"] == "atmosphere"


@row
def several_sites_error_lists_the_sites_to_choose_from(t):
    # Used to be "... sites ['hopkins_2mass', 'ctio_2mass']; choose one with atmosphere={'site': ..., ...}".
    twomass = InstrumentManifest(facility="2MASS", instrument="2MASS", bands=["J"], ground_based=True)
    with pytest.raises(ComponentError) as excinfo:
        resolve_atmosphere(twomass, AtmosphereSpec(None, None))
    assert str(excinfo.value) == "2MASS/2MASS has several atmosphere sites; choose a site: hopkins_2mass, ctio_2mass"


@row
def missing_conditions_error_says_what_the_site_has(t):
    # Used to be "No cached atmosphere for hopkins_2mass_am1.2; fetch or generate the requested conditions".
    flat = ([3000.0, 7000.0], [0.9, 0.9])
    team_atmosphere(t.tmp, "plexus_team", [(None, None, flat)])
    team_atmosphere(t.tmp, "grid_team", [(1.0, 2.5, flat), (1.2, 2.5, flat), (1.2, 5.0, flat)])
    messages = [
        (AtmosphereSpec("plexus_team", 1.2),
         "Site plexus_team has no atmosphere for airmass 1.2; it has unstated airmass (the atmosphere as published)"),
        (AtmosphereSpec("grid_team", 1.5, 2.5),
         "Site grid_team has no atmosphere for airmass 1.5 and PWV 2.5 mm; it has airmass 1, 1.2 with PWV 2.5, 5 mm"),
        (AtmosphereSpec("nowhere", 1.2), "No atmosphere of site nowhere is cached; fetch or generate the site first"),
        (AtmosphereSpec("grid_team", None),
         "Site grid_team has no atmosphere for unstated airmass; it has airmass 1, 1.2 with PWV 2.5, 5 mm"),
        (AtmosphereSpec("lost", 1.2), "The lost atmosphere for airmass 1.2 is listed but its file is not cached; "
                                      "fetch it first"),
        (AtmosphereSpec("moved", 1.2), "Atmosphere manifest site 'lost' does not match 'moved'"),
        (AtmosphereSpec("linked", 1.2), "Atmosphere file resolves outside its site directory"),
    ]
    lost = AtmosphereGrid("lost", [{"airmass": 1.2, "pwv": None, "file": "am1.2.dat"}])
    for site in ("lost", "moved", "linked"):
        (t.tmp / site).mkdir()
    lost.save(t.tmp / "lost")
    lost.save(t.tmp / "moved")  # a site folder renamed or copied: its manifest names another site
    put(t.tmp / "outside", {"am1.2.dat": "Wavelength,Transmission\n3000,0.9\n7000,0.9\n"})
    (t.tmp / "linked" / "am1.2.dat").symlink_to(t.tmp / "outside" / "am1.2.dat")
    AtmosphereGrid("linked", lost.entries).save(t.tmp / "linked")
    for spec, message in messages:
        with pytest.raises(ComponentError) as excinfo:
            atmosphere_file(t.tmp, spec)
        assert str(excinfo.value) == message


# ======================================================================
# A catalogue gap apart from a fetch failure
# ======================================================================
@row
def search_reports_gaps_apart_from_fetch_failures(t):
    def instrument(bands, properties):
        return {"filters": bands, "detector_types": {}, "properties": properties, "info": None}

    # Fac/Cam is served whole; Fac/Old has no properties file (a gap); Other/IR's is missing (a failure).
    index = {"generated": "2026-10-27T00:00:00", "filters": {"facilities_detailed": {
        "Fac": {"instruments": {"Cam": instrument(["g"], "properties.json"), "Old": instrument(["U"], None)}},
        "Other": {"instruments": {"IR": instrument(["K"], "properties.json")}},
    }}}
    njm = Session({"index.json": json.dumps(index),
                   "filters/Fac/Cam/properties.json": json.dumps({"bands": {"g": {"WavelengthPivot": 4800.0}}}),
                   "filters/Other/IR/properties.json": requests.HTTPError("404", response=Resp(b"", 404))}, base=NJM)
    result = FilterCatalogue(t.tmp / "filters", mirror=mirror(njm.get)).search()
    assert list(result["band"]) == ["g", "U", "K"]
    assert result.attrs["gaps"] == ["Fac/Old: NJM has no properties file"]
    assert result.attrs["errors"] == ["Other/IR: NJM does not serve filters/Other/IR/properties.json"]


# ======================================================================
# Component variants, and a component's files from NJM
# ======================================================================
def qe_variants(t):
    """Fac/Cam: band g, and QE variants a (the default) and b (from 2017)."""
    inst = t.tmp / "Fac" / "Cam"
    published_set(inst, "g", WL, gauss(5000, 300), "filter")
    m = InstrumentManifest.load(inst)
    add_component(inst, QE, WL, np.full(WL.size, 0.9), name="qe_a", source="a", manifest=m)
    add_component(inst, QE, WL, np.full(WL.size, 0.5), name="qe_b", source="b", manifest=m,
                  variant="b", variant_info={"epoch": "from 2017", "description": "B"})
    m.variants["qe"]["a"] = {"files": {"*": "components/qe/qe_a.dat"}, "default": True}
    m.save(inst)
    return inst


@row
def variant_is_selected_only_on_request(t):
    inst = qe_variants(t)
    default = compose_band(inst, "g", "filter+qe")
    chosen = compose_band(inst, "g", "filter+qe", variants={"qe": "b"})
    assert default.transmission.max() == pytest.approx(0.9)
    assert chosen.transmission.max() == pytest.approx(0.5)
    assert "[qe=b]" in chosen.header["Recipe"]


@row
def variants_round_trip_and_are_listed(t):
    inst = qe_variants(t)
    m = InstrumentManifest.load(inst)
    assert m.variants["qe"]["b"]["epoch"] == "from 2017"
    assert m.variants["qe"]["b"]["sources"] == {"*": "b"}
    assert "components/qe/qe_b.dat" in m.variant_files()
    assert m.describe(inst)["variants"]["qe"]["b"]["bands"] == ["*"]
    (inst / "components/qe/qe_b.dat").unlink()
    assert m.missing_files(inst) == ["components/qe/qe_b.dat"]
    assert m.local(inst).variants["qe"]["b"]["files"] == {}


@row
def manifest_without_variants_is_written_unchanged(t):
    inst = t.tmp / "Fac" / "Cam"
    published_set(inst, "g", WL, gauss(5000, 300), "filter")
    InstrumentManifest.load(inst).save(inst)
    assert "variants" not in json.loads((inst / "manifest.json").read_text())


@row
def variant_paths_must_stay_inside_the_instrument(t):
    with pytest.raises(ComponentError):
        InstrumentManifest("F", "I", ["g"], variants={"qe": {"x": {"files": {"*": "../other/qe.dat"}}}})
    with pytest.raises(ComponentError):
        InstrumentManifest("F", "I", ["g"], variants={"qe": {"bad/name": {"files": {}}}})
    with pytest.raises(ComponentError, match="Invalid band name in manifest: '../g'"):
        InstrumentManifest("F", "I", ["../g"])
    with pytest.raises(ComponentError, match="Invalid variant name: 'bad/name'"):
        add_component(t.tmp, QE, WL, np.full(WL.size, 0.5), variant="bad/name")
    # A component file that is a link to a curve elsewhere is refused where it is read, as a path with ".." is.
    inst = qe_variants(t)
    put(t.tmp / "elsewhere", {"qe.dat": (inst / "components/qe/qe_a.dat").read_text()})
    (inst / "components/qe/qe_a.dat").unlink()
    (inst / "components/qe/qe_a.dat").symlink_to(t.tmp / "elsewhere" / "qe.dat")
    with pytest.raises(ComponentError, match="qe_a.dat: component resolves outside its instrument directory"):
        compose_band(inst, "g", "filter+qe")
    with pytest.raises(ComponentError, match="components/qe/qe_a.dat: component resolves outside its instrument"):
        InstrumentManifest.load(inst).local(inst)


@row
def a_product_that_cannot_be_built_is_refused_and_the_previous_one_kept(t):
    inst = qe_variants(t)
    with pytest.raises(ComponentError, match="'instrument' describes published curves; request 'optics' and/or 'qe'"):
        compose_band(inst, "g", "instrument")
    with pytest.raises(ComponentError, match="Unknown detector type: 'ccd'; choose energy or photon"):
        build_product(inst, "filter+qe", detector_type="ccd")
    with pytest.raises(ComponentError, match="No bands selected for composition"):
        build_product(inst, "filter+qe", bands=[])
    product = build_product(inst, "filter+qe")
    before = (product / "g.dat").read_bytes()
    assert build_product(inst, "filter+qe", overwrite=False) == product
    # Putting the finished product in place fails: the product that was there is put back.
    rename = Path.rename
    t.mp.setattr(Path, "rename", lambda self, target: raising(OSError("disk full"))()
                 if self.parent.name.startswith(".compose-") and self.name == "filter+qe" else rename(self, target))
    with pytest.raises(OSError, match="disk full"):
        build_product(inst, "filter+qe")
    assert (product / "g.dat").read_bytes() == before


@row
def njm_downloads_variant_files(t):
    manifest = {"facility": "F", "instrument": "I", "bands": ["g"], "components": {},
                "variants": {"qe": {"a": {"files": {"*": "components/qe/qe_a.dat"}}}}}
    njm = njm_filters(t, t.tmp, {"filters/F/I/manifest.json": json.dumps(manifest),
                                 "filters/F/I/components/qe/qe_a.dat": "Wavelength,Transmission\n4000,0.5\n5000,0.5\n"})
    assert njm.download_components("F", "I") == 1
    assert (t.tmp / "F/I/components/qe/qe_a.dat").exists()
    # Downloaded again, the installed file is kept; a component installed as a link out of the set is refused.
    manifest["components"] = {"filter": {"g": "components/filter/g.dat"}}
    njm.session.files["filters/F/I/manifest.json"] = json.dumps(manifest)
    put(t.tmp / "elsewhere", {"g.dat": CURVE})
    (t.tmp / "F/I/components/filter").mkdir()
    (t.tmp / "F/I/components/filter/g.dat").symlink_to(t.tmp / "elsewhere" / "g.dat")
    asked = len(njm.session.calls)
    with pytest.raises(RuntimeError, match="1 component files of F/I were not downloaded:\n  "
                                           "components/filter/g.dat: resolves outside the instrument directory"):
        njm.download_components("F", "I")
    assert njm.session.calls[asked:] == ["filters/F/I/manifest.json"]
    # NJM stops answering: the components after the one that failed are not asked for.
    manifest = {"facility": "F", "instrument": "J", "bands": ["g"],
                "components": {"filter": {"g": "components/filter/g.dat"}, "qe": {"*": "components/qe/qe.dat"}}}
    njm.session.files.update({"filters/F/J/manifest.json": json.dumps(manifest),
                              "filters/F/J/components/filter/g.dat": requests.ConnectionError("no answer")})
    with pytest.raises(RuntimeError, match="1 component files of F/J were not downloaded"):
        njm.download_components("F", "J")
    assert not [c for c in njm.session.calls if c.endswith("qe/qe.dat")]


@row
def njm_components_keep_the_users_correction_and_the_archived_bands(t):
    inst = sdss(spectra_cached(t), manifest=False)
    InstrumentManifest.from_published(inst).save(inst)
    served = (inst / "manifest.json").read_text()  # NJM's manifest of the set: SVO's photon g, nothing archived
    put(inst, {"g_old.dat": (inst / "g.dat").read_text()})
    (inst / "manifest.json").write_text(json.dumps({**json.loads(served), "archived_bands": {"g_old": {}}}))
    Filters.correct_detector_type(inst, "energy", bands=["g"])
    njm_filters(t, inst.parents[1], {"filters/SLOAN/SDSS/manifest.json": served}).download_components("SLOAN", "SDSS")
    saved = InstrumentManifest.load(inst)
    assert (saved.detector_types["g"], saved.detector_type_sources["g"]) == (ENERGY, "user")
    assert saved.archived_bands == {"g_old": {}} and set_problems(inst) == []
    assert read_filter_header(build_product(inst, ["filter"], bands=["g"]) / "g.dat")["DetectorType"] == ENERGY


# ======================================================================
# Failures are raised or warned about, never passed over silently
# ======================================================================
MIRROR_CURVE = "Wavelength,Transmission,DetectorType=photon;DetectorTypeSource=svo\n4000,0.1\n5000,1\n6000,0.1\n"


def no_svo_url(t):
    """SVO is asked at its own address."""
    t.mp.delenv(fm.SVO_FPS_URL_ENV, raising=False)


def _default_svo_then(t, scenario):
    """A row of the failures and SVO-unreachable tables, run with SVO asked at its own address."""
    no_svo_url(t)
    scenario(t)


def three_samples(path, header="Wavelength,Transmission,WavelengthUnit=Angstrom"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n4000.0,0.1\n5000.0,1.0\n6000.0,0.1\n")
    return path


def flat_published(directory):
    """``directory`` holding SVO's flat g, filter+optics+qe, without its components; returns the directory."""
    directory.mkdir(parents=True)
    write_filter_file(directory / "g.dat", [4000.0, 6000.0], [1.0, 1.0], detector_type=PHOTON, source="svo",
                      wavelength_unit="Angstrom", extra={"Components": "filter+optics+qe"})
    return directory


@default_svo_row
def instrument_colors_refuses_an_unreadable_curve(t):
    good = three_samples(t.tmp / "g.dat")
    empty = t.tmp / "r.dat"
    empty.write_text("Wavelength,Transmission\n")
    with pytest.raises(ValueError, match="r.dat"):
        instrument_colors([good, empty])


@default_svo_row
def unreadable_installed_catalogue_file_is_refused(t):
    root = t.tmp / "filters"
    put(root / "Fac" / "Cam", {"g.dat": "Wavelength,Transmission\n4000,1\n6000,1\n",  # an installed copy holds curves
                               "properties.json": "{not json"})
    catalogue = FilterCatalogue(root, mirror=mirror(raising(requests.ConnectionError("mirror down")), available=False))
    with pytest.raises(CatalogueError, match="properties.json is unreadable"):
        catalogue.properties("Fac", "Cam")


@default_svo_row
def unknown_components_header_stops_the_description(t):
    headers = {"g": {"Components": "filter+warp"}, "r": {"Components": "filter"}}
    with pytest.raises(ComponentError, match=r"Fac/Cam band g: .*'warp'.* in its Components header"):
        InstrumentManifest.from_headers("Fac", "Cam", headers)


@default_svo_row
def label_check_refuses_a_tree_to_compare_with_that_is_not_there(t):
    from sed_tools.filters import label_check

    (t.tmp / "new").mkdir()
    with pytest.raises(SystemExit) as stop:
        label_check.main([str(t.tmp / "new"), "--against", str(t.tmp / "old")])
    assert stop.value.code == 2 and f"{t.tmp / 'old'} is not a directory" in t.capsys.readouterr().err


# filters/njm.py, on a stand-in session
@default_svo_row
def directory_listing_is_empty_only_when_nothing_is_there(t):
    grabber = njm_filters(t, t.tmp, {"filters/Fac/": '<a href="Cam/">Cam/</a>', "filters/Down/": 500}, tags=True)
    assert grabber.discover_instruments("Fac") == ["Cam"]
    assert grabber.discover_instruments("Nope") == []
    with pytest.raises(requests.HTTPError, match="500"):
        grabber.discover_instruments("Down")


@default_svo_row
def unreadable_index_falls_back_to_the_listing_with_a_warning(t):
    grabber = njm_filters(t, t.tmp, {"index.json": "{broken", "filters": '<a href="Fac/">Fac/</a>',
                                     "filters/Fac/Cam/Cam": 500, "filters/Fac/Cam/": '<a href="g.dat">g.dat</a>'},
                          tags=True)
    with t.caplog.at_level(logging.WARNING):
        assert grabber.discover_facilities() == ["Fac"]
        assert grabber.discover_filters("Fac", "Cam") == ["g.dat"]  # as an index file lists it (it gave "g")
    assert "Cannot read NJM's index.json" in t.caplog.text
    assert ("Cannot read NJM's index of Fac/Cam (500 for filters/Fac/Cam/Cam); listing its directory instead"
            in t.caplog.text)


@default_svo_row
def catalogue_files_skip_unserved_and_report_unreadable(t):
    grabber = njm_filters(t, t.tmp, {"filters/Fac/Cam/info.json": "{not json"}, tags=True)
    with t.caplog.at_level(logging.WARNING):
        assert grabber.download_catalogue_files("Fac", "Cam") == []
    assert "info.json for Fac/Cam was not saved" in t.caplog.text
    assert "properties.json" not in t.caplog.text  # not served (404): skipped quietly
    grabber.session.files["filters/Fac/Cam/info.json"] = '{"bands": ["g"]}'  # JSON, but not NJM's form
    t.caplog.clear()
    with t.caplog.at_level(logging.WARNING):
        assert grabber.download_catalogue_files("Fac", "Cam") == []
    assert "info.json for Fac/Cam was not saved beside its curves (not an NJM info.json)" in t.caplog.text


@default_svo_row
def manifest_is_none_only_when_not_served(t):
    manifest = {"facility": "Fac", "instrument": "Cam", "bands": ["g"]}
    grabber = njm_filters(t, t.tmp, {"filters/Fac/Cam/manifest.json": json.dumps(manifest),
                                     "filters/Fac/Other/manifest.json": json.dumps(manifest),
                                     "filters/Fac/Bad/manifest.json": '{"facility": "Fac"}',
                                     "filters/Fac/Down/manifest.json": 503}, tags=True)
    assert grabber.fetch_manifest("Fac", "Cam") == manifest
    assert grabber.fetch_manifest("Fac", "Nope") is None
    with pytest.raises(ValueError, match="describes Fac/Cam"):
        grabber.fetch_manifest("Fac", "Other")
    with pytest.raises(ValueError, match="unreadable manifest.json for Fac/Bad"):
        grabber.fetch_manifest("Fac", "Bad")
    with pytest.raises(requests.HTTPError, match="503"):
        grabber.fetch_manifest("Fac", "Down")


@default_svo_row
def atmosphere_is_false_only_when_not_served(t):
    served = AtmosphereGrid("paranal", [{"airmass": 1.2, "pwv": 2.5, "file": "am.dat"}]).to_dict()
    grabber = njm_filters(t, t.tmp, {"atmospheres/down/manifest.json": 500,
                                     "atmospheres/paranal/manifest.json": json.dumps(served),
                                     "atmospheres/paranal/am.dat": CURVE}, tags=True)
    assert grabber.download_atmosphere(str(t.tmp), "nowhere") is False
    with pytest.raises(requests.HTTPError, match="500"):
        grabber.download_atmosphere(str(t.tmp), "down")
    assert grabber.download_atmosphere(str(t.tmp), "paranal", "am.dat") is True
    assert json.loads((t.tmp / "paranal" / "manifest.json").read_text()) == served
    assert (t.tmp / "paranal" / "am.dat").read_text() == CURVE
    asked = len(grabber.session.calls)
    assert grabber.download_atmosphere(str(t.tmp), "paranal", "am.dat") is True  # the manifest only
    assert grabber.session.calls[asked:] == ["atmospheres/paranal/manifest.json"]
    grabber._available = False  # an unavailable grabber lists and fetches no atmosphere
    assert grabber.list_atmosphere_sites() == [] and grabber.download_atmosphere(str(t.tmp), "paranal") is False


@default_svo_row
def svo_failure_while_checking_a_mirror_curve_keeps_the_curve(t):
    grabber = njm_filters(t, t.tmp, {"filters/Fac/Cam/Cam": "g.dat\n", "filters/Fac/Cam/g.dat": MIRROR_CURVE},
                          tags=True)
    t.mp.setattr("sed_tools.filters.njm.tag_filter_file",
                 raising(fm.SVOUnreachableError("SVO Filter Profile Service unreachable")))
    with t.caplog.at_level(logging.WARNING):
        assert grabber.download_filters("Fac", "Cam") == 1
    assert (t.tmp / "Fac/Cam/g.dat").read_text() == MIRROR_CURVE
    assert ("kept the mirror's headers of g.dat, which could not be checked against SVO "
            "(SVO Filter Profile Service unreachable)") in t.caplog.text


# filters/library.py with NJM failures
@default_svo_row
def njm_components_failure_does_not_discard_complete_curves(t):
    manifest = {"facility": "Fac", "instrument": "Cam", "bands": ["g"],
                "components": {"qe": {"*": "components/qe/ccd.dat"}}}
    library = library_with(t.tmp, njm_filters(t, t.tmp, {
        "filters/Fac/Cam/Cam": "g.dat\n", "filters/Fac/Cam/g.dat": MIRROR_CURVE,
        "filters/Fac/Cam/manifest.json": json.dumps(manifest), "filters/Fac/Cam/components/qe/ccd.dat": 500},
        tags=True))
    with t.caplog.at_level(logging.WARNING):
        assert library.published("Fac", "Cam") == t.tmp / "Fac" / "Cam"
    assert "NJM provided every curve of Fac/Cam, but" in t.caplog.text and "components/qe/ccd.dat" in t.caplog.text


@default_svo_row
def availability_and_catalogues_record_njm_failures(t):
    down = raising(requests.ConnectionError("NJM timed out"))
    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True, fetch_manifest=down,
                                                  discover_facilities=down),
                           SimpleNamespace(list_facilities=lambda: [Facility("SvoOnly", "SvoOnly")],
                                           list_instruments=lambda key: []))
    info = library.available("Fac", "Cam")
    assert info["availability_source"] == "unknown" and "NJM: NJM timed out" in info["errors"]
    assert "NJM: NJM timed out" in library.facilities()["errors"]
    assert "NJM SvoOnly: NJM timed out" in library.instruments("SvoOnly")["errors"]

    library.mirror = SimpleNamespace(is_available=lambda: False)
    assert "NJM unavailable" in library.instruments("SvoOnly")["errors"]


@default_svo_row
def njm_component_failure_is_reported_before_the_original_source(t):
    directory = flat_published(t.tmp / "Fac" / "Cam")
    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True, download_components=raising(
        RuntimeError("1 component files of Fac/Cam were not downloaded"))))
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Cam"), catalog.BuilderRef("test"))
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kwargs: None)
    with t.caplog.at_level(logging.WARNING):
        assert not library.prepare_components(directory, components="filter+qe")
    assert ("NJM cannot provide the components of Fac/Cam (1 component files of Fac/Cam were not downloaded); "
            "trying their original source") in t.caplog.text


@default_svo_row
def a_recipe_some_bands_can_never_have_asks_no_source_and_names_the_bands_that_have_it(t):
    # As SLOAN/SDSS: g has filter+optics+qe, gp is filter only. Composing every band re-downloaded NJM's
    # components, re-ran the builder and blamed NJM ("the mirror does not have them").
    inst = put(t.tmp / "Fac" / "Cam", {"g.dat": CURVE, "gp.dat": CURVE, "manifest.json": json.dumps({
        "facility": "Fac", "instrument": "Cam", "bands": ["g", "gp"],
        "published_bands": {"g": "filter+optics+qe", "gp": "filter"},
        "components": {"filter": {"gp": "gp.dat"}, "filter+optics+qe": {"g": "components/g.dat"}}})})
    put(inst / "components", {"g.dat": CURVE})
    asked = []
    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True,
                                                  download_components=lambda f, i: asked.append("njm")))
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Cam"), catalog.BuilderRef("test"))
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kwargs: asked.append("builder"))
    with pytest.raises(ComponentError, match=r"'filter\+optics\+qe' for band 'gp' \(only for g; published curve"):
        library.compose(inst, "filter+optics+qe")
    assert asked == []
    assert sorted(p.name for p in library.compose(inst, "filter+optics+qe", bands=["g"]).glob("*.dat")) == ["g.dat"]
    assert not FilterLibrary.components_ready(inst, "filter", bands=["z"])  # a band the set does not have
    manifest = json.loads((inst / "manifest.json").read_text())
    fresh = put(t.tmp / "Fac" / "Fresh", {"g.dat": CURVE, "gp.dat": CURVE, "manifest.json": json.dumps(dict(
        manifest, instrument="Fresh", published_bands={"g": "filter+optics+qe"}))})
    assert not FilterLibrary.components_ready(fresh, "published+atmosphere")  # gp's published contents unknown
    library.mirror.download_components = lambda f, i: asked.append(f"njm {i}") or put(fresh / "components",
                                                                                         {"g.dat": CURVE})
    assert library.prepare_components(fresh, components="filter+optics+qe") is False  # NJM sent all there can be
    assert asked == ["njm Fresh"]


@default_svo_row
def components_go_into_the_installed_folder_from_njms_spelling_and_never_from_a_builder_writing_another(t):
    bundled(t, {"Fac": {"Cam_X": {"bands": ["g"]}}})
    spelt, saved = flat_published(t.tmp / "Fac" / "Cam-X"), []

    def save_components(facility, instrument, directory):
        saved.append((facility, instrument, directory))
        manifest = InstrumentManifest.load(directory)
        add_component(directory, "filter", [4000.0, 6000.0], [1.0, 1.0], band="g", manifest=manifest)
        add_component(directory, "qe", [4000.0, 6000.0], [0.8, 0.8], manifest=manifest)
        manifest.save(directory)

    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True, _save_components=save_components,
                                                  download_components=raising(RuntimeError("NJM failed"))))
    assert library.prepare_components(spelt, components="filter+qe") is True
    assert saved == [("Fac", "Cam_X", spelt)]
    other = flat_published(t.tmp / "Fac" / "Cam-Y")  # its builder writes Fac/Cam_Y: a second copy
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Cam_Y"), catalog.BuilderRef("test"))
    t.mp.setattr(filters_library, "get_builder", raising(AssertionError("the builder is not run")))
    with t.caplog.at_level(logging.WARNING):
        assert library.prepare_components(other, components="filter+qe") is False
    assert ("NJM cannot provide the components of Fac/Cam-Y (NJM failed), and its original-source builder writes "
            f"only Fac/Cam_Y, which would be a second copy beside {other}") in t.caplog.text


@default_svo_row
def svo_instruments_are_found_by_label_and_the_ones_svo_lacks_are_named(t):
    bundled(t, {"Fac": {"Old": {"svo_instruments": ["Fac/Gone"], "bands": ["G"], "svo_bands": {"Fac/Gone": ["G"]}},
                        "New": {"svo_instruments": ["Fac/Cam2"], "bands": ["G"], "svo_bands": {"Fac/Cam2": ["G"]}}}})
    unreachable = SVOUnreachableError("SVO Filter Profile Service unreachable")
    library = library_with(t.tmp, NJM_DOWN, SimpleNamespace(
        list_facilities=lambda: [Facility("Fac", "Fac")],
        list_instruments=lambda key: [Instrument("Fac", "Cam2", "Camera Two"), Instrument("Fac", "Empty", "Empty")],
        list_filters=lambda fac, inst: [FilterRow(f"{fac}/{inst}.G", "G", fac, inst, "")] if inst == "Cam2" else [],
        download_into=raising(unreachable)))
    assert [row.filter_id for row in library.svo_filters("Fac", "camera two")] == ["Fac/Cam2.G"]
    with pytest.raises(ComponentError, match="^SVO instrument not found: Fac/Nope$"):
        library.svo_filters("Fac", "Nope")
    with pytest.raises(ComponentError) as info:
        library.svo_filters("Fac", "Old")
    assert str(info.value) == ("SVO lists none of the filters of Fac/Old's SVO equivalents (Fac/Gone): "
                               "Fac/Gone: SVO instrument not found: Fac/Gone")
    assert library.available("Fac", "Empty")["availability_source"] == "unknown"  # SVO lists no curve of it
    with pytest.raises(ComponentError, match="^No source can provide Fac/New: .*SVO: SVO Filter Profile Service "
                                             "unreachable$"):
        library.published("Fac", "New")  # SVO holds New's curves under Fac/Cam2, but cannot be reached
    t.mp.setitem(catalog.NO_SVO_COPY, ("Fac", "Lost"), "SVO lists no Lost filters")
    with pytest.raises(ComponentError, match="^No source can provide fac/lost: .*SVO: SVO holds no copy of fac/lost: "
                                             "SVO lists no Lost filters$"):
        library.published("fac", "lost")  # not asked for under its own name either


@default_svo_row
def an_empty_svo_listing_is_an_error_and_the_inventory_keeps_to_the_facility_asked_for(t):
    for facility in ("Aaa", "Bbb"):
        put(t.tmp / facility / "Cam", {"g.dat": CURVE})
    library = library_with(t.tmp, NJM_DOWN, SimpleNamespace(list_facilities=lambda: [],
                                                            list_instruments=lambda key: []))
    assert "SVO: SVO returned no facilities" in library.facilities()["errors"]
    inventory = library.inventory(facility="bbb")
    assert [(row["facility"], row["instrument"]) for row in inventory["instruments"]] == [("Bbb", "Cam")]
    assert "SVO: SVO returned no facilities" in inventory["errors"]


@default_svo_row
def njm_atmosphere_failure_is_reported_before_its_source(t):
    library = library_with(t.tmp / "filters", SimpleNamespace(download_atmosphere=raising(
        requests.HTTPError("502 for atmospheres/paranal/manifest.json"))))
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kwargs: skycalc_paranal(
        library.atmosphere_root / "paranal"))
    manifest = InstrumentManifest("Paranal", "Cam", ["g"], ground_based=True, default_site="paranal")
    with t.caplog.at_level(logging.WARNING):
        path = library.prepare_atmosphere(manifest, AtmosphereSpec(None, 1.2, 2.5))
    assert path.name == "a.dat"
    assert "NJM cannot provide the paranal_am1.2_pwv2.5 atmosphere (502" in t.caplog.text


@default_svo_row
def njm_serves_the_atmosphere_point_it_lists_and_the_instruments_builder_is_asked_for_one_it_lacks(t):
    library, asked = library_with(t.tmp / "filters"), []
    site = library.atmosphere_root / "fac_site"

    def download_atmosphere(root, name, filename=None):  # NJM's manifest, then the grid point named
        asked.append(filename)
        site.mkdir(parents=True, exist_ok=True)
        (site / (filename or "manifest.json")).write_text(
            json.dumps(dict(STALE, site=name)) if filename is None else "Wavelength,Transmission\n5000,0.9\n6000,0.95\n")
        return True

    library.mirror = SimpleNamespace(download_atmosphere=download_atmosphere)
    manifest = InstrumentManifest("Fac", "Cam", ["g"], ground_based=True, default_site="fac_site")
    assert library.prepare_atmosphere(manifest, AtmosphereSpec(None, 1.2)) == site / "am1.20.dat"
    assert asked == [None, "am1.20.dat"]
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Cam"), catalog.BuilderRef("test"))
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kwargs: asked.append(name))
    with pytest.raises(ComponentError, match="Site fac_site has no atmosphere for airmass 2"):
        library.prepare_atmosphere(manifest, AtmosphereSpec(None, 2.0))  # not in NJM's grid, nor the builder's
    assert asked[2:] == [None, "test"]


# SVO failures are no longer taken for "SVO has no answer"
@default_svo_row
def svo_error_is_raised_and_nothing_is_written(t):
    path = three_samples(t.tmp / "GAIA" / "GAIA" / "G.dat", header="Wavelength,Transmission,FilterID=GAIA/GAIA3.G")
    before = path.read_bytes()
    client = SVOClient(fail={"GAIA/GAIA3.G": requests.HTTPError("500 Server Error")})
    with pytest.raises(requests.HTTPError, match="500"):
        fm.tag_filter_file(path, client=client)
    assert path.read_bytes() == before  # no "energy, assumed" placeholder


@default_svo_row
def svo_timeout_during_curve_matching_is_raised(t):
    path = three_samples(t.tmp / "GAIA" / "GAIA" / "G.dat", header="Wavelength,Transmission")
    before = path.read_bytes()
    client = fm.SVOMetadataClient(session=SVOSession(error=requests.ReadTimeout("read timed out")))
    with pytest.raises(requests.ReadTimeout):
        fm.tag_filter_file(path, client=client)
    assert path.read_bytes() == before


@default_svo_row
def unreadable_svo_answer_is_raised(t):
    client = fm.SVOMetadataClient(session=SVOSession(content=b"<html><body>Service down</body></html>"))
    with pytest.raises(ValueError, match="VOTABLE"):
        client.facility_filter_ids("GAIA")
    with pytest.raises(ValueError, match="VOTABLE"):
        client.get_filter("GAIA/GAIA3.G")


@default_svo_row
def failed_facility_listing_is_raised_and_not_cached_as_empty(t):
    session = SVOSession(status=500)
    client = fm.SVOMetadataClient(session=session)
    with pytest.raises(requests.HTTPError):
        client.facility_filter_ids("GAIA")
    session.status, session.content = 200, (
        b'<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        b'<RESOURCE><INFO name="QUERY_STATUS" value="ERROR">none</INFO></RESOURCE></VOTABLE>')
    assert client.facility_filter_ids("GAIA") == []
    assert client.get_filter("GAIA/GAIA3.G") is None
    asked = len(session.calls)
    assert client.facility_filter_ids("GAIA") == [] and client.get_filter("GAIA/GAIA3.G") is None
    assert len(session.calls) == asked  # an answer, even an empty one, is asked for once


@default_svo_row
def tag_tree_tags_what_it_can_then_lists_the_failures(t):
    instrument = t.tmp / "Fac" / "Cam"
    for band in "ab":
        three_samples(instrument / f"{band}.dat", header=f"Wavelength,Transmission,FilterID=Fac/Cam.{band}")
    before = (instrument / "a.dat").read_bytes()
    record = svo_record("Fac/Cam.b", fm.PHOTON, [4000.0, 5000.0, 6000.0], [0.1, 1.0, 0.1], "Filter")
    client = SVOClient({"Fac/Cam.b": record}, fail={"Fac/Cam.a": requests.HTTPError("502 Bad Gateway")})
    with pytest.raises(RuntimeError, match=r"(?s)1 of 2 filter files could not be tagged.*a\.dat: 502 Bad Gateway"):
        fm.tag_filter_tree(t.tmp, client=client)
    assert (instrument / "a.dat").read_bytes() == before
    assert fm.read_filter_header(instrument / "b.dat")["DetectorType"] == fm.PHOTON


@default_svo_row
def tag_tree_stops_at_once_when_svo_is_unreachable(t):
    for band in "ab":
        three_samples(t.tmp / "Fac" / "Cam" / f"{band}.dat", header=f"Wavelength,Transmission,FilterID=Fac/Cam.{band}")
    down = fm.SVOUnreachableError("SVO Filter Profile Service unreachable")
    with pytest.raises(fm.SVOUnreachableError):
        fm.tag_filter_tree(t.tmp, client=SVOClient(fail={"Fac/Cam.a": down, "Fac/Cam.b": down}))


@default_svo_row
def unverified_ssl_fallback_is_a_warning(t):
    def head(url, timeout=None, verify=True):
        if verify:
            raise requests.exceptions.SSLError("certificate expired")
        return SimpleNamespace(status_code=200)

    grabber = NJMFilterGrabber.__new__(NJMFilterGrabber)
    grabber.base_url, grabber.session = NJM, SimpleNamespace(head=head, verify=True)
    with t.caplog.at_level(logging.WARNING):
        assert grabber._check_availability() is True
    assert grabber.session.verify is False
    assert "NJM's SSL certificate could not be verified" in t.caplog.text


@default_svo_row
def unreadable_served_catalogue_file_is_refused(t):
    catalogue = FilterCatalogue(t.tmp / "filters", mirror=mirror(lambda url, **kwargs: Resp(b"\xff{")))
    with pytest.raises(CatalogueError, match="NJM served an unreadable index.json"):
        catalogue.index()


@default_svo_row
def published_carries_every_source_reason(t):
    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True, _download_set=raising(
        RuntimeError("NJM download of Fac/Cam is incomplete"))), SimpleNamespace(
        list_facilities=lambda: [Facility("Fac", "Fac")],
        list_instruments=lambda key: [Instrument("Fac", "Cam", "Cam")],
        list_filters=lambda fac, inst: [FilterRow("Fac/Cam.g", "g", "Fac", "Cam", "")],
        download_filters=raising(fm.SVOUnreachableError("SVO Filter Profile Service unreachable"))))
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Cam"), catalog.BuilderRef("test", publishes=True))
    t.mp.setattr(filters_library, "get_builder", lambda name: lambda root, **kwargs: None)
    with t.caplog.at_level(logging.WARNING), pytest.raises(ComponentError) as info:
        library.published("Fac", "Cam")
    assert str(info.value) == ("No source can provide Fac/Cam: NJM: NJM download of Fac/Cam is incomplete; "
                               "original source: the builder left an incomplete set; "
                               "SVO: SVO Filter Profile Service unreachable")
    assert ("The original source cannot provide Fac/Cam (the builder left an incomplete set); trying SVO"
            in t.caplog.text)
    # Its connection failure in plain words, as NJM's (it was urllib3's whole text)
    t.mp.setattr(filters_library, "get_builder", lambda name: raising(requests.ConnectionError(
        "HTTPSConnectionPool(host='cdsarc.cds.unistra.fr', port=443): Max retries exceeded with url: /ReadMe "
        "(Caused by NewConnectionError('Failed to establish a new connection: [Errno 61] Connection refused'))")))
    with pytest.raises(ComponentError, match="; original source: connection refused; SVO: "):
        library.published("Fac", "Cam")


@default_svo_row
def svo_error_on_a_listed_candidate_is_raised(t):
    path = three_samples(t.tmp / "GAIA" / "GAIA" / "G.dat", header="Wavelength,Transmission")
    client = SVOClient(listing=["GAIA/GAIA3.G"], fail={"GAIA/GAIA3.G": requests.HTTPError("503 Service Unavailable")})
    with pytest.raises(requests.HTTPError, match="503"):
        fm.resolve_detector_type(path, client=client)


# ======================================================================
# Filters with NJM or SVO down: NJM's names, one folder per product, outages announced once
# ======================================================================
def gaia3_from_svo(root):
    """SVO, holding 4 of NJM's 6 GAIA/GAIA bands under GAIA/GAIA3."""
    return svo_browser(root, {("GAIA", "GAIA3"): ["G", "Gbp", "Grp", "Grvs"]})


def gaia_partly_from_svo(t, curve=CURVE):
    """GAIA/GAIA installed from SVO while NJM was down, 4 of its 6 bands; returns the filter root and the files
    NJM serves for it, every band as ``curve``."""
    bundled(t, {"GAIA": GAIA})
    bands, root = GAIA["GAIA"]["bands"], t.tmp / "filters"
    library_with(root, NJM_DOWN, gaia3_from_svo(root)).published("GAIA", "GAIA")  # with a warning
    return root, {"index.json": njm_index({"GAIA": {"GAIA": {"filters": bands, "size_bytes": 1}}}),
                  "filters/GAIA/GAIA/GAIA": "".join(f"{b}.dat\n" for b in bands),
                  **{f"filters/GAIA/GAIA/{b}.dat": curve for b in bands}}


def gaia_from_svo(t):
    """Every FilterLibrary sees NJM down and an SVO holding 4 of GAIA/GAIA's 6 bands; returns the filter root."""
    bundled(t, {"GAIA": GAIA})
    root = t.tmp / "filters"
    browser = gaia3_from_svo(root)
    t.mp.setattr(FilterLibrary, "mirror", NJM_DOWN)
    t.mp.setattr(FilterLibrary, "svo", property(lambda self: browser))
    t.mp.setenv("COLUMNS", "80")
    return root


def hfi_catalogue(t, info, properties, *, filter_ids):
    """A catalogue client for NJM's Planck/HFI beside 0.4.1's PLANCK/HFI from SVO (bands 100GHz and 857GHz,
    their curves naming SVO's filter IDs when ``filter_ids``)."""
    header = "Wavelength,Transmission" + (",FilterID=PLANCK/HFI.{}" if filter_ids else "") + "\n1,1\n2,1\n"
    put(t.tmp / "filters" / "PLANCK" / "HFI", {**{f"{b}.dat": header.format(b) for b in ("100GHz", "857GHz")},
                                              "HFI": "100GHz.dat\n857GHz.dat\n"})
    njm = Session({"index.json": njm_index({"Planck": {"HFI": {
                       "filters": ["100", "100_svo", "857", "857_svo"], "properties": "properties.json",
                       "info": "info.json"}}}),
                   "filters/Planck/HFI/HFI": "100.dat\n857.dat\n",
                   "filters/Planck/HFI/info.json": json.dumps(info),
                   "filters/Planck/HFI/properties.json": json.dumps(properties)}, base=NJM)
    return FilterCatalogue(t.tmp / "filters", mirror=mirror(njm.get))


def njm_no_answer(*args, **kwargs):
    """What requests raises when NJM does not answer, as with the network down (plain_reason: could not connect)."""
    raise requests.ConnectionError("HTTPSConnectionPool(host='data.nialljmiller.com', port=443): Max retries "
                                   "exceeded (Caused by NewConnectionError('Failed to establish a new connection'))")


# The pickers name SVO's copies after NJM while NJM is down
@row
def an_installed_copy_under_svos_name_stays_its_own_entry(t):
    bundled(t, {"GAIA": GAIA})
    root = t.tmp / "filters"
    write_set(root / "GAIA" / "GAIA3", ["G"])  # downloaded from SVO by 0.4.1
    library = library_with(root, NJM_DOWN, svo_stub({"GAIA": ""}, {"GAIA": {"GAIA3": "eDR3"}}))
    assert labels(library.instruments("GAIA")) == [("DR2", ["original"]), ("DR2r", ["original"]),
                                                  ("GAIA", ["svo"]), ("GAIA3", ["local"])]


# NJM's products from SVO, under NJM's names
@row
def an_svo_curve_that_differs_from_njms_is_used_with_a_warning(t):
    bundled(t, {"Roman": {"WFI": {"svo_instruments": ["Roman/WFI"], "bands": ["F062", "F087"],
                                  "svo_bands": {"Roman/WFI": ["F087"]}}}})
    root = t.tmp / "filters"
    library = library_with(root, NJM_DOWN, svo_browser(root, {("Roman", "WFI"): ["F062", "F087"]}))
    with t.caplog.at_level(logging.WARNING):
        directory = library.published("Roman", "WFI")
    assert sorted(p.name for p in directory.glob("*.dat")) == ["F062.dat", "F087.dat"]
    assert "SVO's F062 of Roman/WFI differ from NJM's current curves" in t.caplog.text
    # SVO holds a product's bands in other SVO instruments: the same curve, and SVO's record of a band that differs
    bundled(t, {"Fac": {"Cam": {"bands": ["B", "V", "R"], "svo_bands": {"Big/Big": ["B_filter=B"]},
                                "svo_differs": {"Other/Other": ["Vj=V"]}}}})
    library = library_with(root, NJM_DOWN, svo_browser(root, {("Big", "Big"): ["B_filter", "R"],
                                                             ("Other", "Other"): ["Vj"]}))
    with t.caplog.at_level(logging.WARNING):
        directory = library.published("Fac", "Cam")
    assert sorted(p.name for p in directory.glob("*.dat")) == ["B.dat", "V.dat"]  # R: a Big filter, not NJM's R
    assert ("Fac/Cam is incomplete: 2 of NJM's 3 bands were installed from SVO's Big/Big, Other/Other; missing R, "
            "which SVO does not have. SVO's V of Fac/Cam differ from NJM's current curves") in " ".join(
        t.caplog.text.split())


@row
def fetch_from_njm_later_replaces_svo_curves_that_differ_and_leaves_no_duplicates(t):
    root, files = gaia_partly_from_svo(t)
    assert not FilterLibrary.published_complete(root / "GAIA" / "GAIA")
    bands, library = GAIA["GAIA"]["bands"], library_with(root, njm_filters(t, root, files))
    with t.caplog.at_level(logging.WARNING):
        assert library.published("GAIA", "GAIA") == root / "GAIA" / "GAIA"
    directory = root / "GAIA" / "GAIA"
    assert sorted(p.stem for p in directory.glob("*.dat")) == bands
    assert t.caplog.text.count("with NJM's copies, which differ") == 1  # said once, not silent
    assert "replaced G.dat, Gbp.dat, Grp.dat, Grvs.dat with NJM's copies" in t.caplog.text
    assert FilterLibrary.published_complete(directory)
    verified = json.loads((root.parent / "cache" / "njm" / "filters" / "GAIA" / "GAIA" /
                           "verified_curves.json").read_text())
    assert sorted(verified["files"]) == [f"{b}.dat" for b in bands]


# One installed folder per product, whatever its spelling
@row
def njm_download_completes_a_folder_installed_under_another_spelling(t):
    bundled(t, {"Gemini": {"GMOS_N": {"svo_instruments": ["Gemini/GMOS-N"]}}})
    root = t.tmp / "filters"
    legacy = write_set(root / "Gemini" / "GMOS-N", ["g"], manifest_bands=["g", "r"])  # incomplete
    library = library_with(root, njm_filters(t, root, {
        "index.json": njm_index({"Gemini": {"GMOS_N": {}}}), "filters/Gemini/GMOS_N/GMOS_N": "g.dat\nr.dat\n",
        "filters/Gemini/GMOS_N/g.dat": CURVE, "filters/Gemini/GMOS_N/r.dat": CURVE}))
    assert library.installed_directory("Gemini", "GMOS_N") == legacy
    assert library.published("Gemini", "GMOS_N") == legacy
    assert sorted(p.name for p in (root / "Gemini").iterdir()) == ["GMOS-N"]  # no second copy beside it
    assert (legacy / "GMOS-N").read_text() == "g.dat\nr.dat\n"  # the index MESA looks for in that folder
    assert library.available("Gemini", "GMOS_N")["availability_source"] == "local"


@row
def a_complete_folder_under_another_spelling_is_used_as_it_is(t):
    bundled(t)
    root = t.tmp / "filters"
    legacy = write_set(root / "PLANCK" / "HFI", ["100GHz"])
    assert library_with(root, NJM_DOWN).published("Planck", "HFI") == legacy


@row
def a_builder_that_would_write_beside_an_installed_spelling_is_not_run(t):
    bundled(t)
    root = t.tmp / "filters"
    legacy = write_set(root / "Herschel" / "Pacs_", ["blue"], manifest_bands=["blue", "red"])  # incomplete
    library = library_with(root, NJM_DOWN, svo_stub({}, {}, down=True))
    t.mp.setattr(filters_library, "get_builder", lambda name: pytest.fail("the builder was run"))
    with t.caplog.at_level(logging.WARNING), pytest.raises(ComponentError) as raised:
        library.published("Herschel", "PACS")
    assert f"its builder writes Herschel/PACS, which would be a second copy beside {legacy}" in str(raised.value)
    assert "trying SVO (the original source is not used: its builder writes Herschel/PACS" in t.caplog.text
    assert sorted(p.name for p in (root / "Herschel").iterdir()) == ["Pacs_"]


@row
def two_installed_spellings_stop_unless_one_is_exact(t):
    root = t.tmp / "filters"
    write_set(root / "Gemini" / "GMOS-N", ["g"])
    write_set(root / "Gemini" / "GMOS N", ["g"])
    library = FilterLibrary(root)
    with pytest.raises(ComponentError, match="installed more than once.*GMOS N.*GMOS-N"):
        library.published("Gemini", "GMOS_N")
    assert library.installed_directory("Gemini", "GMOS-N") == root / "Gemini" / "GMOS-N"  # exact wins


# SVO's availability is known process-wide
@row
def svo_that_does_not_answer_is_waited_for_once_per_process(t):
    t.mp.setattr(requests.Session, "send", njm_no_answer)  # the old test asked NJM itself, which did not answer
    calls = []

    def get(session, url, **kwargs):
        calls.append(url)
        raise requests.ReadTimeout("read timed out")

    t.mp.setattr(filters_svo, "svo_get", get)
    first = FilterLibrary(t.tmp / "a")
    errors = first.facilities()["errors"] + first.instruments("GAIA")["errors"]
    second = FilterLibrary(t.tmp / "b")  # another library, as Filters.fetch makes
    errors += second.facilities()["errors"] + second.instruments("GAIA")["errors"]
    assert len(calls) == 1
    svo_errors = {e for e in errors if e.startswith("SVO")}
    assert len(svo_errors) == 1  # the same words each time, so the CLI prints them once
    [error] = svo_errors
    assert error.startswith("SVO: SVO Filter Profile Service did not answer") and "(ReadTimeout)" in error
    assert error.endswith("SVO is not asked again for 5 minutes.")
    with pytest.raises(SVOUnreachableError):
        SVOFilterBrowser(base_dir=str(t.tmp / "c")).list_facilities()
    assert len(calls) == 1


@row
def svo_is_asked_again_after_its_pause(t):
    clock = [1000.0]
    t.mp.setattr(filters_svo, "monotonic", lambda: clock[0])
    t.mp.setattr(filters_svo, "svo_get", raising(SVOUnreachableError("SVO Filter Profile Service unreachable.")))
    with pytest.raises(SVOUnreachableError):
        SVOFilterBrowser(base_dir=str(t.tmp)).list_facilities()
    assert filters_svo.svo_unavailable()
    clock[0] += filters_svo.SVO_PAUSE
    assert filters_svo.svo_unavailable() is None


# filters-info and filters-cite
@row
def citation_titles_are_one_line_and_url_keys_are_plain(t):
    text = format_citations({"instruments": [], "acknowledgements": [], "errors": [], "references": [
        {"key": "bibcode:2016A&A...595A...1G", "short": "Prusti et al. 2016", "title": "The\n          Gaia\n  mission",
         "doi": "10.1051/0004-6361/201629272", "used_by": ["GAIA/DR2"]},
        {"key": "url:https://www.cosmos.esa.int/web/gaia/iow_20180316/",
         "url": "https://www.cosmos.esa.int/web/gaia/iow_20180316/", "used_by": ["GAIA/DR2"]}]})
    assert '[1] Prusti et al. 2016. "The Gaia mission". doi:10.1051/0004-6361/201629272  <- GAIA/DR2' in text
    assert "[2] https://www.cosmos.esa.int/web/gaia/iow_20180316/  <- GAIA/DR2" in text


# What available() says without NJM
@row
def available_from_svo_describes_njms_product_and_its_missing_bands(t):
    bundled(t, {"GAIA": GAIA})
    root = t.tmp / "filters"
    info = library_with(root, NJM_DOWN, gaia3_from_svo(root)).available("GAIA", "GAIA")
    assert info["availability_source"] == "svo" and info["bands"] == ["G", "Gbp", "Grp", "Grvs"]
    assert info["notes"] == ["SVO has no curve that is NJM's Gbp_bright, Gbp_faint"]


# Installed atmosphere sites follow NJM's manifest
SERVED = dict(STALE, citation="lsst/throughputs v1.9.2", terms="No licence.",
              entries=[{"airmass": 1.0, "pwv": None, "file": "am1.00.dat"},
                       {"airmass": 1.2, "pwv": None, "file": "am1.20.dat"}])


@row
def a_stale_installed_atmosphere_takes_njms_manifest_and_keeps_its_grids(t):
    root = t.tmp / "data"
    site = atmosphere_site(root, "lsst_std", STALE, ["am1.20.dat"])
    grid = (site / "am1.20.dat").read_bytes()
    served = json.dumps(SERVED, indent=2, sort_keys=True) + "\n"
    library = library_with(root / "filters", njm_filters(t, root / "filters", {
        "atmospheres/": '<a href="lsst_std/">lsst_std/</a>', "atmospheres/lsst_std/manifest.json": served}))
    with t.caplog.at_level(logging.WARNING):
        listed = library.atmospheres()["lsst_std"]
    assert listed["citation"] == "lsst/throughputs v1.9.2" and listed["airmass"] == [1.0, 1.2]
    assert (site / "manifest.json").read_text() == served and (site / "am1.20.dat").read_bytes() == grid
    assert t.caplog.text == ""  # a routine update: NJM's citation and terms, a new grid point
    requested = len(library.mirror.session.calls)
    library.atmospheres()  # checked today: only the site list is asked for
    assert library.mirror.session.calls[requested:] == ["atmospheres/"]
    checked = cache_root(library.root) / "atmospheres_checked.json"
    checked.write_text("{unreadable")  # a damaged record of the checks: checked again, and the record rewritten
    library.atmospheres()
    assert "atmospheres/lsst_std/manifest.json" in library.mirror.session.calls[requested + 1:]
    assert list(json.loads(checked.read_text())) == ["lsst_std"]


@row
def points_built_here_and_installed_files_njm_describes_otherwise_are_kept(t):
    root = t.tmp / "data"
    local = dict(STALE, entries=[{"airmass": 1.3, "pwv": None, "file": "am1.20.dat"},
                                 {"airmass": 1.5, "pwv": 2.5, "file": "skycalc_am1.50.dat"},
                                 {"airmass": 2.0, "pwv": None, "file": "dropped_by_njm.dat"}])  # never fetched
    site = atmosphere_site(root, "lsst_std", local, ["am1.20.dat", "skycalc_am1.50.dat"])
    library = library_with(root / "filters", njm_filters(t, root / "filters", {
        "atmospheres/": '<a href="lsst_std/">lsst_std/</a>', "atmospheres/lsst_std/manifest.json": json.dumps(SERVED)}))
    with t.caplog.at_level(logging.WARNING):
        library.atmospheres()
    entries = json.loads((site / "manifest.json").read_text())["entries"]
    assert {e["file"]: e["airmass"] for e in entries} == {"am1.00.dat": 1.0, "am1.20.dat": 1.3,
                                                          "skycalc_am1.50.dat": 1.5}
    assert "kept the installed description of am1.20.dat" in t.caplog.text


@row
def installed_atmospheres_are_listed_while_njm_is_down(t):
    root = t.tmp / "data"
    atmosphere_site(root, "lsst_std", STALE)
    library = library_with(root / "filters", SimpleNamespace(list_atmosphere_sites=raising(
        requests.ConnectionError("NJM is unreachable"))))
    with t.caplog.at_level(logging.WARNING):
        assert list(library.atmospheres()) == ["lsst_std"]
    assert "the installed ones are used" in t.caplog.text
    library.mirror = SimpleNamespace(list_atmosphere_sites=lambda: [])  # what an unavailable grabber lists
    assert list(library.atmospheres()) == ["lsst_std"]


# A partial set from SVO, NJM down: installed, warned about, a success
@row
def filters_info_and_the_picker_summary_say_the_set_is_incomplete(t):
    root = gaia_from_svo(t)
    Filters.fetch("GAIA", "GAIA", filter_root=root)
    t.capsys.readouterr()
    assert run_cli(t.mp, "filters-info", "GAIA/GAIA", "--base", str(root), "--offline") == 0
    out = " ".join(t.capsys.readouterr().out.split())  # wrapped at 80 columns
    assert ("Incomplete : 4 of 6 bands installed; missing Gbp_bright, Gbp_faint; fetch it again when NJM is "
            "reachable to complete it") in out

    info = Filters.available("GAIA", "GAIA", filter_root=root, include_remote=False)
    lines = cli.filters._pick_summary("GAIA/GAIA", {}, info, {"info": None, "properties": None, "errors": []}, "SVO")
    assert "  Incomplete : 4 of 6 bands installed; missing Gbp_bright, Gbp_faint" in lines
    assert all(len(line) <= 80 for line in lines)


@row
def a_complete_set_has_no_incomplete_line(t):
    root = t.tmp / "filters"
    write_set(root / "Fac" / "Cam", ["B", "V"])
    # An older manifest listing NJM's archived copy among its bands, without the copy installed
    write_set(root / "Fac" / "Old", ["H"], manifest_bands=["H", "H_svo"], archived={"H_svo": {}})
    for target in ("Fac/Cam", "Fac/Old"):
        assert run_cli(t.mp, "filters-info", target, "--base", str(root), "--offline") == 0
        assert "Incomplete" not in t.capsys.readouterr().out
    assert FilterLibrary.published_complete(root / "Fac" / "Old")  # complete for the library too


@row
def an_svo_curve_that_could_not_be_saved_still_fails(t):
    root, original = gaia_from_svo(t), SVOFilterBrowser._save_filter

    def refuse(self, filter_row, out_path):
        if filter_row.band == "Grvs":
            raise ValueError("SVO returned no transmission data")
        original(self, filter_row, out_path)

    t.mp.setattr(SVOFilterBrowser, "_save_filter", refuse)
    with pytest.raises(ComponentError) as raised:
        Filters.fetch("GAIA", "GAIA", filter_root=root)
    message = str(raised.value)
    assert "GAIA/GAIA is only partly installed" in message
    assert "3 of NJM's 6 bands came from SVO's GAIA/GAIA3" in message
    assert "GAIA/GAIA3.Grvs: SVO returned no transmission data" in message


# Messages and folders
@row
def filters_info_describes_curves_installed_under_other_band_names(t):
    # 0.4.1's PLANCK/HFI from SVO (100GHz ...) is what NJM keeps as 100_svo ...: its records describe it.
    info = {"bands": {"100": {"Description": "HFI 100", "curve": {"FilterID": "Planck/HFI.100"}},
                      "100_svo": {"Description": "PLANCK HFI 100GH", "curve": {"FilterID": "PLANCK/HFI.100GHz"}},
                      "857": {"Description": "HFI 857", "curve": {"FilterID": "Planck/HFI.857"}},
                      "857_svo": {"Description": "PLANCK HFI 857GHz", "curve": {"FilterID": "PLANCK/HFI.857GHz"}}}}
    properties = {"bands": {"100": {"WavelengthPivot": 30013450.0}, "100_svo": {"WavelengthPivot": 30035700.0},
                            "857": {"WavelengthPivot": 3525232.0}, "857_svo": {"WavelengthPivot": 3527564.0}}}
    catalogue = hfi_catalogue(t, info, properties, filter_ids=True)
    described = catalogue.info("PLANCK", "HFI")
    assert {band: record["Description"] for band, record in described["bands"].items()} == {
        "100GHz": "PLANCK HFI 100GH", "857GHz": "PLANCK HFI 857GHz"}
    assert sorted(described["archived_bands"]) == ["100", "857"]  # NJM's own curves, not installed
    pivots = catalogue.properties("PLANCK", "HFI")["bands"]
    assert {band: record["WavelengthPivot"] for band, record in pivots.items()} == {
        "100GHz": 30035700.0, "857GHz": 3527564.0}
    # Without an info.json that matches them by FilterID, the records keep NJM's band names.
    served = catalogue._instrument_file
    for unmatched in (raising(CatalogueError("info.json is not cached and NJM is unreachable")),
                      lambda *args, **kwargs: {"bands": {"100_svo": {"curve": {}}}}):
        t.mp.setattr(catalogue, "_instrument_file", lambda fac, inst, kind, *, refresh, unmatched=unmatched: (
            unmatched() if kind == "info" else served(fac, inst, kind, refresh=refresh)))
        assert {band: record["WavelengthPivot"] for band, record in
                catalogue.properties("PLANCK", "HFI")["bands"].items()} == {"100": 30013450.0, "857": 3525232.0}


@row
def a_set_njm_completes_gets_the_manifest_of_a_fresh_download(t):
    curve = CURVE.replace("original\n", "original;Components=filter+instrument;ComponentsSource=original\n")
    root, files = gaia_partly_from_svo(t, curve)
    library_with(root, njm_filters(t, root, files)).published("GAIA", "GAIA")
    fresh = t.tmp / "fresh"
    library_with(fresh, njm_filters(t, fresh, files)).published("GAIA", "GAIA")
    bands, completed = GAIA["GAIA"]["bands"], json.loads((root / "GAIA" / "GAIA" / "manifest.json").read_text())
    assert sorted(completed["detector_types"]) == sorted(completed["published_bands"]) == bands
    assert completed == json.loads((fresh / "GAIA" / "GAIA" / "manifest.json").read_text())


@row
def a_curve_without_a_column_row_is_reported_once_by_its_caller(t):
    bare = t.tmp / "bare.dat"
    bare.write_text("4000,0.1\n5000,0.9\n")
    with t.caplog.at_level(logging.WARNING):
        assert write_filter_header(bare, {"DetectorType": "photon"}) is False  # the caller reports it
    assert t.caplog.text == ""
    legacy = t.tmp / "legacy.dat"
    legacy.write_text("# DetectorType: photon\n4000,0.1\n5000,0.9\n")  # tagged by SED_Tools 0.3.0
    with t.caplog.at_level(logging.WARNING):
        assert migrate_filter_file(legacy) is True
    assert t.caplog.text.count("has no column-name row to hold SED_Tools metadata") == 1
    assert legacy.read_text() == "4000,0.1\n5000,0.9\n"


COMPONENTS_WITHOUT_A_BUILDER = {
    "components_njm_says_it_does_not_have_are_not_announced_without_a_builder_none_served": (None, False),
    "components_njm_says_it_does_not_have_are_not_announced_without_a_builder_download_failed": (
        RuntimeError("2 component files failed"), True),
}


def _components_without_a_builder(t, njm_answer, warned):
    directory = flat_published(t.tmp / "NoBuilderFac" / "Cam")
    download = raising(njm_answer) if njm_answer else lambda facility, instrument: 0  # NJM serves none for it
    library = library_with(t.tmp, SimpleNamespace(is_available=lambda: True, download_components=download))
    with t.caplog.at_level(logging.WARNING):
        assert library.prepare_components(directory, components="filter+qe") is False
    assert ("NJM cannot provide the components of NoBuilderFac/Cam (2 component files failed)"
            in t.caplog.text) == warned
    assert bool(t.caplog.text) == warned


@row
def an_unreadable_verification_cache_means_every_curve_is_checked(t):
    grabber = NJMFilterGrabber.__new__(NJMFilterGrabber)
    damaged = t.tmp / "verified_curves.json"
    damaged.write_text("{not json")
    assert grabber._saved_verified(damaged, "record") == {}
    locked = t.tmp / "locked.json"
    locked.write_text('{"njm_record": "record", "files": {"g.dat": 10}}')
    locked.chmod(0)
    try:
        assert grabber._saved_verified(locked, "record") == {}  # not NJM's fault: never a fallback to SVO
    finally:
        locked.chmod(0o600)
    damaged.write_text('{"njm_record": "old", "files": {"g.dat": 10}}')
    assert grabber._saved_verified(damaged, "record") == {}  # NJM's set changed since
    assert grabber._saved_verified(damaged, "old") == {"g.dat": 10}


@row
def a_manifest_answer_without_a_body_is_unreadable_not_absent(t):
    grabber = NJMFilterGrabber.__new__(NJMFilterGrabber)
    grabber.base_url, grabber.filters_url, grabber._available = NJM, f"{NJM}/filters", True
    grabber.session = SimpleNamespace(get=lambda url, **kwargs: Resp(b"", 204), headers={}, verify=True)
    with pytest.raises(ValueError, match="unreadable manifest.json for Fac/Cam"):
        grabber.fetch_manifest("Fac", "Cam")


OUTAGE_ANNOUNCED_ONCE = {  # (NJM up, NJM's catalogue lists Fac/Cam): whether the fetch warns of NJM
    "an_njm_outage_is_not_announced_again_for_each_fetch_njm_down": (False, False, False),
    "an_instrument_njm_does_not_list_is_fetched_from_svo_without_a_notice": (True, False, False),
    "an_instrument_njm_lists_but_does_not_serve_is_announced_before_svo": (True, True, True)}


def _outage_announced_once(t, up, listed, warned):
    root = t.tmp / "filters"
    library = library_with(root, SimpleNamespace(is_available=lambda: up,
                                                 _download_set=lambda f, i: SetDownload(listed=[])),
                           svo_browser(root, {("Fac", "Cam"): ["g", "r"]}))
    library._bundled = {"Fac": {"instruments": {"Cam": {"bands": ["g", "r"], "svo_bands": {}, "svo_differs": {}}}}} \
        if listed else {}
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.filters.library"):
        assert library.published("Fac", "Cam") == root / "Fac" / "Cam"
    # Down: the NJM client said so once for the process.  Up: only an instrument of NJM's is news when it comes
    # from SVO; the picker already shows SVO as the source of the others.
    assert ("NJM cannot provide Fac/Cam (it does not serve this instrument); trying SVO" in t.caplog.text) == warned
    assert ("NJM cannot provide" in t.caplog.text) == warned


@row
def a_set_whose_njm_index_cannot_be_saved_is_never_returned(t):
    root = t.tmp / "filters"
    library = library_with(root, njm_filters(t, root, {
        "filters/Fac/Cam/Cam": 500, "filters/Fac/Cam/": '<a href="g.dat">g.dat</a>', "filters/Fac/Cam/g.dat": CURVE}))
    with pytest.raises(ComponentError, match=r"NJM's index of Fac/Cam could not be saved in .*Fac/Cam") as raised:
        library.published("Fac", "Cam")
    assert "run again" in str(raised.value)
    assert (root / "Fac" / "Cam" / "g.dat").is_file() and not (root / "Fac" / "Cam" / "Cam").exists()


@row
def the_catalogue_finds_an_installed_copy_as_fetch_does(t):
    put(t.tmp / "filters" / "Gemini" / "GMOS-N", {  # NJM spells it GMOS_N
        "g.dat": CURVE, "info.json": json.dumps({"description": "as installed", "bands": {"g": {}}})})
    catalogue = FilterCatalogue(t.tmp / "filters", offline=True)
    assert catalogue.info("Gemini", "GMOS_N")["description"] == "as installed"
    assert catalogue.origin("Gemini", "GMOS_N", "info")["source"] == "installed"


# ======================================================================
# Which source supplies a set: picker entries, spelling, completeness, NJM optional
# ======================================================================
SVO_CURVE = "Wavelength,Transmission,DetectorType=photon;DetectorTypeSource=svo\n4100,0\n5000,1\n5900,0\n"
GAIA_SVO = {"GAIA0": "Gaia pre-launch filters",
            "GAIA2": "Original passbands used for the magnitudes published in Gaia DR2.",
            "Gaia2m": "Revised passbands for Gaia DR2.", "GAIA2r": "Revised passbands for Gaia DR2.",
            "GAIA3": "GAIA eDR3 release."}
GAIA_NJM = {"DR2": {"description": "Gaia DR2 passbands (Evans et al. 2018)", "svo_instruments": ["GAIA/GAIA2"]},
            "DR2r": {"description": "Gaia DR2 revised passbands", "svo_instruments": ["GAIA/GAIA2r"]},
            "GAIA": {"description": "Gaia EDR3 passbands (Riello et al. 2021)", "svo_instruments": ["GAIA/GAIA3"]},
            "GAIA0": {"svo_instruments": ["GAIA/GAIA0"]}}


def fac_cam_svo(download):
    """SVO listing Fac/Cam with bands g and r; ``download(rows)`` saves them."""
    return SimpleNamespace(list_facilities=lambda: [Facility("Fac", "Fac")],
                           list_instruments=lambda key: [Instrument("Fac", "Cam", "Cam")],
                           list_filters=lambda f, i: [FilterRow(f"Fac/Cam.{b}", b, "Fac", "Cam", "") for b in "gr"],
                           download_filters=download)


@row
def gaia_picker_shows_each_product_once_with_its_source_and_description(t):
    bundled(t)
    root = t.tmp / "filters"
    library = library_with(root, njm_filters(t, root, {"index.json": njm_index({"GAIA": GAIA_NJM})}),
                           svo_stub({"GAIA": "Gaia mission."}, {"GAIA": GAIA_SVO}))
    result = library.instruments("GAIA")
    assert labels(result, "description") == [
        ("DR2", ["original", "njm"], "Gaia DR2 passbands (Evans et al. 2018)"),
        ("DR2r", ["original", "njm"], "Gaia DR2 revised passbands"),
        ("GAIA", ["njm"], "Gaia EDR3 passbands (Riello et al. 2021)"),
        ("GAIA0", ["njm"], "Gaia pre-launch filters"),  # NJM gives none: SVO's text for the same product
        ("Gaia2m", ["svo"], "Revised passbands for Gaia DR2."),
    ]
    assert all(e["fetch_key"] == e["key"] == e["label"] for e in result["entries"])
    assert result["errors"] == []
    assert library.mirror.session.calls == ["index.json"]  # instruments come from index.json, not listings


@row
def svo_and_njm_down_leave_installed_and_original_sources(t):
    bundled(t, {"GAIA": GAIA_NJM, "CTIO": {"S_PLUS": {}}})
    root = t.tmp / "filters"
    put(root / "CTIO" / "S_PLUS", {"g.dat": CURVE})
    library = library_with(root, NJM_DOWN, svo_stub({}, {}, down=True))
    result = library.facilities()
    entries = {e["label"]: e for e in result["entries"]}
    # CTIO's only builder (DECam) makes components, not curves, so it is no source of CTIO's sets.
    assert entries["CTIO"]["sources"] == ["local"] and entries["GAIA"]["sources"] == ["original"]
    assert result["errors"] == ["SVO: Failed to fetch SVO index: connection refused", "NJM unavailable"]
    assert labels(library.instruments("CTIO"), "description") == [("S_PLUS", ["local"], "")]
    assert labels(library.instruments("GAIA"), "description")[0] == (
        "DR2", ["original"], "Gaia DR2 passbands (Evans et al. 2018)")


# Spelling
@row
def a_same_named_svo_product_njm_does_not_claim_keeps_its_own_name_and_text(t):
    bundled(t, {"Gemini": {"NIRI": {"description": "NJM's NIRI filter curves", "svo_instruments": []},
                           "GMOS_N": {"description": "NJM's GMOS-N", "svo_instruments": ["Gemini/GMOS-N"]}}})
    library = library_with(t.tmp / "filters", NJM_DOWN, svo_stub(
        {"Gemini": ""}, {"Gemini": {"Niri": "SVO's NIRI", "GMOS-N": "SVO's GMOS-N"}}))
    shown = {label: rest for label, *rest in labels(library.instruments("Gemini"), "description")}
    assert shown["GMOS_N"] == [["svo"], "NJM's GMOS-N"]  # NJM's product: NJM's name and text
    assert shown["Niri"] == [["svo"], "SVO's NIRI"] and "NIRI" not in shown  # another product: SVO's own


# NJM fails fast
@row
def svo_may_complete_a_set_njm_wrote_nothing_into(t):
    bundled(t)
    root = t.tmp / "filters"
    directory = write_set(root / "Fac" / "Cam", ["g"], manifest_bands=["g", "r"], text=SVO_CURVE)  # SVO, partial
    down = requests.ConnectTimeout("connect timed out")

    def download(rows):
        (directory / "r.dat").write_text(SVO_CURVE)

    library = library_with(root, njm_filters(t, root, {"filters/Fac/Cam/Cam": "g.dat\nr.dat\n",
                                                       "filters/Fac/Cam/g.dat": down, "filters/Fac/Cam/r.dat": down}),
                           fac_cam_svo(download))
    assert library.published("Fac", "Cam") == directory
    assert (directory / "g.dat").read_text() == (directory / "r.dat").read_text() == SVO_CURVE


@row
def a_set_installed_under_another_spelling_is_completed_in_place_and_a_partial_mirror_is_not_mixed(t):
    bundled(t)
    installed = write_set(t.tmp / "New_Facility" / "NewCamera", ["r"], manifest_bands=["g", "r"])
    saved = []

    def download_into(directory, bands, expected=()):
        saved.append((directory, sorted(bands)))
        put(directory, {"g.dat": CURVE})

    library = library_with(t.tmp, NJM_DOWN, new_camera_svo(download_into=download_into))
    assert library.published("NewFacility", "NewCamera") == installed and saved == [(installed, ["g"])]
    # NJM lists two curves and gives one, with no failure: SVO is not asked to fill in beside it.
    def one_of_two(fac, inst, output_dir=None):
        put(t.tmp / fac / inst, {"g.dat": CURVE})
        return SetDownload(listed=["g.dat", "r.dat"], downloaded=1)

    library.mirror = SimpleNamespace(is_available=lambda: True, _download_set=one_of_two)
    with pytest.raises(ComponentError, match="NJM provided only part of Fac/Cam; .*NJM: the mirror has no complete set"):
        library.published("Fac", "Cam")


# Compose and availability
@row
def njm_instrument_without_manifest_is_described_not_an_error(t):
    bundled(t)
    info = {"bands": {"G": {"curve": {"Components": "filter+qe+instrument", "ComponentsSource": "svo",
                                      "DetectorType": "photon", "DetectorTypeSource": "svo-curve-match"}},
                      "Grvs": {"curve": {"Components": "filter+qe+instrument", "DetectorType": "photon"}}}}
    root = t.tmp / "filters"
    library = library_with(root, njm_filters(t, root, {"filters/GAIA/GAIA/GAIA": "G.dat\nGrvs.dat\n",
                                                       "filters/GAIA/GAIA/info.json": json.dumps(info)}),
                           SimpleNamespace(list_facilities=lambda: pytest.fail("SVO was asked")))
    result = library.available("GAIA", "GAIA")
    assert result["availability_source"] == "njm" and result["errors"] == []
    assert result["bands"] == ["G", "Grvs"] and result["detector_type"] == "photon"
    assert result["notes"][0].startswith("no component manifest")
    # An info.json NJM fails to give is an error of the description; a manifest.json describes the set.
    library.mirror.session.files.update({
        "filters/GAIA/Down/Down": "G.dat\n", "filters/GAIA/Down/info.json": 503,
        "filters/GAIA/Served/manifest.json": json.dumps({"facility": "GAIA", "instrument": "Served", "bands": ["G"]})})
    down = library.available("GAIA", "Down")
    assert down["availability_source"] == "njm" and down["bands"] == ["G"]
    assert down["errors"] == ["NJM: 503 for filters/GAIA/Down/info.json"]
    served = library.available("GAIA", "Served")
    assert (served["availability_source"], served["bands"], served["errors"]) == ("njm", ["G"], [])


# ======================================================================
# The library and NJM's mirror: outages checked once per process, downloads of only what changed, old
# spellings, NJM's archived copies, compose, and where the catalogue comes from
# ======================================================================
class CountingSession:
    """A requests session whose HEAD answers ``head`` (a status, or an exception raised) and whose GETs fail;
    ``calls`` lists (method, url, verify)."""

    def __init__(self, head):
        self.head_answer, self.calls, self.headers, self.verify = head, [], {}, True

    def head(self, url, **kwargs):
        self.calls.append(("HEAD", url, kwargs.get("verify", self.verify)))
        if isinstance(self.head_answer, Exception):
            raise self.head_answer
        return SimpleNamespace(status_code=self.head_answer)

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs.get("verify", self.verify)))
        raise requests.ConnectionError("not served in this test")


def grabbers_on_one_session(t, head, n=3):
    """``n`` grabbers made one after another, all on one CountingSession; returns (grabbers, session)."""
    session = CountingSession(head)
    t.mp.setattr(filters_njm.requests, "Session", lambda: session)
    return [NJMFilterGrabber(base_dir=str(t.tmp)) for _ in range(n)], session


def fac_cam_set():
    """What NJM serves for Fac/Cam: bands g and r."""
    index = {"generated": "2026-10-28", "filters": {"facilities": ["Fac"], "facilities_detailed": {
        "Fac": {"instruments": {"Cam": {"filters": ["g", "r"], "size_bytes": 150}}}}}}
    return {"index.json": json.dumps(index), "filters/Fac/Cam/Cam": "g.dat\nr.dat\n",
            "filters/Fac/Cam/g.dat": CURVE, "filters/Fac/Cam/r.dat": CURVE}


def curves_requested(session):
    return [rel.rsplit("/", 1)[1] for rel in session.calls if rel.endswith(".dat")]


# NJM's availability and pause are shared by the whole process
@row
def a_silent_outage_is_checked_and_reported_once_per_process(t):
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.njm_mirror"):
        grabbers, session = grabbers_on_one_session(t, requests.ConnectTimeout("timed out"))
    assert [g.is_available() for g in grabbers] == [False, False, False]
    assert session.calls == [("HEAD", "https://data.nialljmiller.com/sed_tools", True)]  # one 5 s wait, not three
    assert t.caplog.text.count("is unavailable (timed out)") == 1
    assert "this run continues without it for 5 minutes" in t.caplog.text  # it is asked again by the next run
    with pytest.raises(requests.ConnectionError, match="not asked again for 5 minutes"):
        grabbers[2]._get("https://data.nialljmiller.com/sed_tools/index.json")
    assert len(session.calls) == 1
    # A grabber that found NJM down lists and saves nothing, and asks it nothing.
    down = grabbers[0]
    assert down.discover_facilities() == [] and down.discover_instruments("Fac") == []
    assert down.download_catalogue_files("Fac", "Cam") == [] and down.download_filters("Fac", "Cam") == 0
    assert "[njm] Mirror not available" in t.capsys.readouterr().out and len(session.calls) == 1


@row
def the_outage_is_checked_again_once_the_pause_expires(t):
    clock = [1000.0]
    t.mp.setattr("sed_tools.njm_mirror.monotonic", lambda: clock[0])
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.njm_mirror"):
        _, session = grabbers_on_one_session(t, requests.ConnectionError("refused"), n=1)
        clock[0] += filters_njm.NJM_PAUSE + 1
        again = NJMFilterGrabber(base_dir=str(t.tmp))
    assert not again.is_available() and len(session.calls) == 2
    assert t.caplog.text.count("is unavailable (refused)") == 1  # still the same outage


@row
def a_reachable_mirror_is_checked_once_and_its_ssl_fallback_is_kept(t):
    calls, sessions = [], []

    def head(url, verify=True, **kwargs):
        calls.append(("HEAD", verify))
        if verify:
            raise requests.exceptions.SSLError("certificate expired")
        return SimpleNamespace(status_code=200)

    def new_session():
        sessions.append(SimpleNamespace(headers={}, verify=True, head=head))
        return sessions[-1]

    t.mp.setattr(filters_njm.requests, "Session", new_session)
    with t.caplog.at_level(logging.WARNING, logger="sed_tools.filters.njm"):
        first = NJMFilterGrabber(base_dir=str(t.tmp))
        second = NJMFilterGrabber(base_dir=str(t.tmp))
    assert first.is_available() and second.is_available()
    assert calls == [("HEAD", True), ("HEAD", False)]  # the second grabber asked nothing
    assert second.session.verify is False  # and skips the certificate check as the first does
    assert t.caplog.text.count("could not be verified") == 1
    # Without the certificate check NJM fails too: it is down, and why is said in a few plain words.
    from sed_tools.njm_mirror import plain_reason

    filters_njm._STATE.reset()
    handshake = requests.exceptions.SSLError("HTTPSConnectionPool(host='data.nialljmiller.com', port=443): Max "
                                             "retries exceeded (Caused by SSLError('handshake failure'))")
    t.mp.setattr(filters_njm.requests, "Session",
                 lambda: SimpleNamespace(headers={}, verify=True, head=raising(handshake)))
    with t.caplog.at_level(logging.WARNING):
        assert not NJMFilterGrabber(base_dir=str(t.tmp)).is_available()
    assert "is unavailable (its certificate or TLS handshake failed)" in t.caplog.text
    assert plain_reason(requests.ReadTimeout("HTTPSConnectionPool(host='data.nialljmiller.com', port=443): "
                                             "Read timed out. (read timeout=10)")) == "it did not answer in time"


@row
def an_error_answer_to_one_catalogue_is_not_an_outage_for_the_next(t):
    # Only the NJM client pauses NJM (no answer, or a block that does not lift); an error answer does not.
    asked = []

    def get(url, **kwargs):
        asked.append(url)
        raise requests.HTTPError("503", response=SimpleNamespace(status_code=503))

    for _ in range(2):
        with pytest.raises(CatalogueError, match="Cannot fetch index.json"):
            FilterCatalogue(t.tmp / "filters", mirror=mirror(get)).index()
    assert len(asked) == 2
    with pytest.raises(CatalogueError, match="NJM served an unreadable index.json: no 'filters' section"):
        FilterCatalogue(t.tmp / "filters", mirror=mirror(lambda url, **kwargs: Resp('{"generated": "x"}'))).index()


@row
def njm_refuses_a_listed_curve_name_that_would_be_saved_outside_the_set(t):
    # R9 S1 (8 Dec 2026): a curve name from NJM's index or listing of a set was joined onto the set's folder
    # unchecked. The rule of the grid client (njm_mirror.inside), before the folder is made or a curve fetched.
    page = '<a href="/sed_tools/filters/Fac/">Parent Directory</a><a href="g.dat">g.dat</a><a href="x/../../../out.dat">o</a>'
    cases = {"index_dotdot": ({"filters/Fac/Cam/Cam": "g.dat\n../../out.dat\n"}, None, "../../out.dat"),
             "index_absolute": ({"filters/Fac/Cam/Cam": "g.dat\n{out}\n"}, None, "{out}"),
             "index_nested": ({"filters/Fac/Cam/Cam": "g.dat\nsub/g.dat\n"}, None, "sub/g.dat"),
             "listing": ({"filters/Fac/Cam/": page}, None, "x/../../../out.dat"),
             "asked_for": ({"filters/Fac/Cam/Cam": "g.dat\n"}, ["../../out"], "../../out.dat")}
    for case, (files, asked, entry) in cases.items():
        root = t.tmp / case / "filters"
        out = root / "out.dat"
        files = {key: text.format(out=out) for key, text in files.items()}
        entry = entry.format(out=out)
        grabber = njm_filters(t, root, {**files, "filters/Fac/Cam/g.dat": MIRROR_CURVE,
                                        "filters/Fac/Cam/out.dat": MIRROR_CURVE})
        with pytest.raises(ValueError) as err:
            grabber.download_filters("Fac", "Cam", asked)
        assert repr(entry) in str(err.value) and "Fac/Cam" in str(err.value), case
        assert not out.exists() and not (root / "Fac").exists(), case
        assert not any(call.endswith(".dat") for call in grabber.session.calls), case
    # The facility, the instrument and an atmosphere site are names from NJM's lists, and folders' names here.
    grabber = njm_filters(t, t.tmp / "names" / "filters", {})
    for facility, instrument in (("../Fac", "Cam"), ("Fac", "../../Cam"), ("Fac", "a/Cam"), (str(t.tmp / "Fac"), "Cam")):
        for call in (grabber.download_filters, grabber.download_components, grabber.download_catalogue_files):
            with pytest.raises(ValueError, match="NJM's list of filter sets .* is not the name of a file or folder inside"):
                call(facility, instrument)
    for site, filename in (("../paranal", None), ("paranal", "../grid.dat"), ("paranal", str(t.tmp / "grid.dat"))):
        with pytest.raises(ValueError, match="NJM's (list of atmosphere sites|atmosphere manifest of paranal)"):
            grabber.download_atmosphere(str(t.tmp / "names" / "atmospheres"), site, filename)
    assert grabber.session.calls == [] and sorted(p.name for p in (t.tmp / "names").iterdir()) == ["filters"]
    assert list((t.tmp / "names" / "filters").iterdir()) == []


# Installed curves are checked against NJM only when there is a reason
@row
def a_retry_after_a_partial_download_fetches_only_what_is_missing(t):
    partial = fac_cam_set()
    partial["filters/Fac/Cam/r.dat"] = 404
    partial["filters/Fac/Cam/Cam"] = "g.dat\n#g_old.dat\nr.dat\n"  # a '#' line of NJM's index is not a band
    first = njm_filters(t, t.tmp / "filters", partial)
    assert first._download_set("Fac", "Cam").curve_failures == ["r.dat: 404 for filters/Fac/Cam/r.dat"]
    assert InstrumentManifest.load(f"{first.base_dir}/Fac/Cam").bands == ["g", "r"]
    with pytest.raises(RuntimeError, match="NJM download of Fac/Cam is incomplete; run again to retry:\n  r.dat: 404"):
        first.download_filters("Fac", "Cam")
    assert first.download_filters("Fac", "Nothing") == 0
    assert "[njm] No filters found for Fac/Nothing" in t.capsys.readouterr().out
    retry = njm_filters(t, t.tmp / "filters", fac_cam_set())
    assert retry._download_set("Fac", "Cam").downloaded == 1
    assert curves_requested(retry.session) == ["r.dat"]


@row
def a_download_replaces_a_copy_that_is_not_text_and_says_which_types_are_assumed(t):
    served = fac_cam_set()
    served["filters/Fac/Cam/g.dat"] = "Wavelength,Transmission\n4000,0\n5000,1\n6000,0\n"  # no DetectorType
    (put(t.tmp / "filters" / "Fac" / "Cam", {}) / "g.dat").write_bytes(b"\xff\xfe\x00\x01")
    grabber = njm_filters(t, t.tmp / "filters", served, tags=True)
    grabber._metadata_client = SVOClient()  # SVO lists nothing like it
    with t.caplog.at_level(logging.WARNING):
        assert grabber.download_filters("Fac", "Cam") == 2
    assert "replaced g.dat with NJM's copies, which differ" in t.caplog.text
    assert ("[warn] g.dat: detector type unverified, assuming photon (no SVO filter with band 'g' under facility 'Fac')"
            in t.capsys.readouterr().out)
    assert read_filter_header(t.tmp / "filters" / "Fac" / "Cam" / "g.dat")["DetectorTypeSource"] == SOURCE_ASSUMED


# Every old spelling still works as input to the API and the CLI
#: row name: (spelling given, NJM's spelling): SVO's, 0.4.1's and NJM's own.
LEGACY = {
    "planck_hfi_in_capitals": (("PLANCK", "HFI"), ("Planck", "HFI")),
    "planck_hfi": (("Planck", "HFI"), ("Planck", "HFI")),
    "gemini_gmos_n_with_a_hyphen": (("Gemini", "GMOS-N"), ("Gemini", "GMOS_N")),
    "gemini_gmos_n": (("Gemini", "GMOS_N"), ("Gemini", "GMOS_N")),
    "herschel_pacs": (("Herschel", "Pacs"), ("Herschel", "PACS")),
    "ctio_s_plus_with_a_hyphen": (("CTIO", "S-PLUS"), ("CTIO", "S_PLUS")),
    "bepi_colombo_hric_with_a_hyphen": (("Bepi-Colombo", "HRIC"), ("Bepi_Colombo", "HRIC")),
}
FILTER_CURVE = ("Wavelength,Transmission,FilterID=X.b;DetectorType=photon;DetectorTypeSource=original;"
                "WavelengthUnit=Angstrom;Components=filter;ComponentsSource=original;Sources=https://example.invalid\n"
                "4000,0\n5000,1\n6000,0\n")


def legacy_sources(t):
    """NJM serves every LEGACY instrument under its own spelling, with band b; SVO is down; nothing is built from
    source. Returns the filter root and NJM's session."""
    detailed, files = {}, {}
    for _, (fac, inst) in LEGACY.values():
        detailed.setdefault(fac, {"instruments": {}})["instruments"][inst] = {
            "filters": ["b"], "size_bytes": 200, "info": "info.json", "properties": "properties.json",
            "description": f"{fac} {inst} passbands", "svo_instruments": []}
        files[f"filters/{fac}/{inst}/{inst}"] = "b.dat\n"
        files[f"filters/{fac}/{inst}/b.dat"] = FILTER_CURVE
        files[f"filters/{fac}/{inst}/info.json"] = json.dumps(
            {"description": f"{fac} {inst} passbands", "bands": {"b": {"Description": "band b"}}})
        files[f"filters/{fac}/{inst}/properties.json"] = json.dumps({"bands": {"b": {"WavelengthPivot": 5000.0}}})
    files["index.json"] = json.dumps({"generated": "2026-10-28", "filters": {
        "facilities": sorted(detailed), "facilities_detailed": detailed}})
    served, svo_down = Session(files, base=NJM), raising(RuntimeError("SVO is down (test)"))
    njm_up(t)
    t.mp.setattr(filters_njm.requests, "Session", lambda: served)
    t.mp.setattr(filters_library, "SVOFilterBrowser", lambda **kwargs: SimpleNamespace(
        list_facilities=svo_down, list_instruments=svo_down, list_filters=svo_down, download_filters=svo_down))
    t.mp.setattr(filters_library, "get_builder", lambda name: pytest.fail(f"builder {name} was run"))
    t.mp.setattr(filters_library, "load_instrument_catalogue", lambda: instrument_catalogue(detailed))
    t.mp.setattr(Filters, "_catalogues", {})
    t.mp.setenv("COLUMNS", "100")
    return t.tmp / "filters", served


def njm_curve_requests(served, njm):
    return [rel for rel in served.calls if rel.endswith("/b.dat")], f"filters/{njm[0]}/{njm[1]}/b.dat"


@row
def the_shipped_catalogue_names_each_instrument_as_njm_does(t):
    shipped = load_instrument_catalogue()
    for _, (fac, inst) in LEGACY.values():
        assert inst in shipped[fac]["instruments"], f"{fac}/{inst}"
    with pytest.raises(ValueError, match="expected a mapping of facilities"):
        instrument_catalogue(["GAIA"])
    # SVO bands are kept for the bands the record lists, from whichever SVO instrument holds them.
    record = {"svo_instruments": ["GAIA/GAIA3"], "bands": ["G", "BP"], "svo_differs": {"GAIA": ["G"]},
              "svo_bands": {"GAIA/GAIA3": ["G", "Grvs"], "GAIA/GAIA2": ["Gbp=BP"]}}
    meta = instrument_catalogue({"GAIA": {"instruments": {"GAIA": record}}})["GAIA"]["instruments"]["GAIA"]
    assert (meta["svo_bands"], meta["svo_differs"], meta["svo_from"]) == (
        {"GAIA/GAIA3.G": "G", "GAIA/GAIA2.Gbp": "BP"}, {}, ["GAIA/GAIA2", "GAIA/GAIA3"])


@row
def every_registered_instrument_has_its_svo_names_or_is_recorded_as_having_no_svo_copy(t):
    library = FilterLibrary(t.tmp)  # the bundled catalogue: what SED_Tools knows while NJM is down
    for fac, inst in catalog.BUILDERS_FOR:
        meta = library._bundled_record(fac, inst) or {}
        named = bool(meta.get("svo_bands") or meta.get("svo_differs") or any(
            name_key(claim) == name_key(f"{fac}/{inst}") for claim in meta.get("svo_instruments", [])))
        assert named != (catalog.no_svo_copy(fac, inst) is not None), (
            f"{fac}/{inst}: " + ("has SVO names and is in NO_SVO_COPY" if named else
                                 "has no SVO names in the bundled catalogue and is not in NO_SVO_COPY"))


FETCH_INFO_AND_COMPOSE = {f"fetch_info_and_compose_take_the_old_spelling_{name}": spellings
                          for name, spellings in LEGACY.items()}


def _fetch_info_and_compose(t, given, njm):
    root, served = legacy_sources(t)
    directory = Filters.fetch(*given, filter_root=root)
    # macOS folds case, so PLANCK/HFI and Planck/HFI may be one directory: compare names, not paths.
    assert (name_key(directory.parent.name), name_key(directory.name)) == (name_key(njm[0]), name_key(njm[1]))
    assert FilterLibrary.published_complete(directory)
    curves, njm_curve = njm_curve_requests(served, njm)
    assert curves == [njm_curve]  # downloaded once, under NJM's spelling

    assert Filters.info(*given, filter_root=root)["bands"]["b"]["Description"] == "band b"
    product = Filters.compose("/".join(given), "filter", filter_root=root)
    assert (product / "b.dat").is_file()
    assert njm_curve_requests(served, njm)[0] == [njm_curve]  # nothing downloaded again


CLI_OLD_SPELLING = {f"the_cli_takes_the_old_spelling_{name}": spellings for name, spellings in LEGACY.items()}


def _cli_old_spelling(t, given, njm):
    root, served = legacy_sources(t)
    target, base = "/".join(given), str(root)
    for argv in (["filters-info", target], ["filters", target], ["filters-info", target],
                 ["filters-compose", target]):
        assert run_cli(t.mp, *argv, "--base", base) == 0, (argv, t.capsys.readouterr())
    out = t.capsys.readouterr().out
    assert "products/filter" in out
    assert njm_curve_requests(served, njm)[0] == [f"filters/{njm[0]}/{njm[1]}/b.dat"]
    # --json: the set's folder, or the product's, alone on stdout (spelled as the library found it).
    for command, inside in (("filters", ()), ("filters-compose", ("products", "filter"))):
        assert run_cli(t.mp, command, target, "--base", base, "--json") == 0
        result = json.loads(t.capsys.readouterr().out)
        assert list(result) == ["path"] and (Path(result["path"]) / "b.dat").is_file(), (command, result)
        assert Path(result["path"]).is_relative_to(root) and Path(result["path"]).parts[-2:][2 - len(inside):] == inside


@row
def a_set_installed_under_an_old_spelling_is_used_as_it_is(t):
    # 0.4.1 saved SVO's Gemini/GMOS-N; NJM's spelling is GMOS_N. The installed set is used, offline.
    root, served = legacy_sources(t)
    old = put(root / "Gemini" / "GMOS-N", {"b.dat": FILTER_CURVE, "GMOS-N": "b.dat\n"})
    filters_library.InstrumentManifest.from_published(old).save(old)
    assert Filters.fetch("Gemini", "GMOS-N", filter_root=root) == old
    assert (Filters.compose("Gemini/GMOS-N", "filter", filter_root=root) / "b.dat").is_file()
    assert served.calls == []


@row
def fetch_and_compose_print_the_mesa_instrument_line(t):
    # Nill, 14 Nov 2026: a download says its MESA colors inlist line. MESA opens <instrument>/<its last name>, so the
    # folder is given with no trailing slash.
    root, _ = legacy_sources(t)
    installed = put(root / "Gemini" / "GMOS-N", {"b.dat": FILTER_CURVE, "GMOS-N": "b.dat\n"})
    filters_library.InstrumentManifest.from_published(installed).save(installed)
    t.capsys.readouterr()
    assert Filters.fetch("Gemini", "GMOS-N", filter_root=root) == installed
    assert t.capsys.readouterr().out == f"\nThe MESA colors inlist path for this is:\n    instrument = '{installed}'\n"
    product = Filters.compose("Gemini/GMOS-N", "filter", filter_root=root)
    assert t.capsys.readouterr().out.endswith(f"\nThe MESA colors inlist path for this is:\n    instrument = '{product}'\n")
    assert Filters.fetch("Gemini", "GMOS-N", filter_root=root, components="filter") == product  # fetched, composed
    assert t.capsys.readouterr().out.endswith(f"    instrument = '{product}'\n")


@row
def query_keeps_svo_spelling_beside_the_download_key(t):
    root, _ = legacy_sources(t)
    t.mp.setattr(filters_library, "SVOFilterBrowser", lambda **kwargs: SimpleNamespace(
        list_facilities=lambda: [Facility("PLANCK", "PLANCK", "Planck mission")]))
    t.mp.setattr(Filters, "_filter_root", root)
    for asked in ("PLANCK", "planck", "Planck"):
        rows = [entry for entry in Filters.query(asked, include_local=False) if entry["source"] == "svo"]
        assert [(r["facility_key"], r["svo_facility_key"]) for r in rows] == [("Planck", "PLANCK")], asked


# Archive copies stay in archived_bands
ARCHIVED = {"H_svo": {"detector_type": "photon", "detector_type_source": "svo", "published": "filter"}}


def nisp_like(root):
    """A set as NJM serves Euclid/NISP: H and Y, plus SVO's H_svo kept under archived_bands."""
    return put(root / "Euclid" / "NISP", {
        **{f"{band}.dat": FILTER_CURVE for band in ("H", "Y", "H_svo")}, "NISP": "H.dat\nY.dat\n",
        "manifest.json": json.dumps({"facility": "Euclid", "instrument": "NISP", "bands": ["H", "Y"],
                                     "archived_bands": ARCHIVED})})


@row
def a_manifest_keeps_archived_bands_when_saved(t):
    inst = nisp_like(t.tmp)
    manifest = InstrumentManifest.load(inst)  # what jwst.py and roman.py do: load, change, save
    assert manifest.archived_bands == ARCHIVED and manifest.bands == ["H", "Y"]
    manifest.notes = "rebuilt"
    manifest.save(inst)
    assert json.loads((inst / "manifest.json").read_text())["archived_bands"] == ARCHIVED
    InstrumentManifest("Fac", "Cam", ["g"]).save(t.tmp)
    assert "archived_bands" not in json.loads((t.tmp / "manifest.json").read_text())  # unchanged format


@row
def described_from_its_curves_a_set_leaves_archive_copies_out(t):
    inst = nisp_like(t.tmp)
    described = InstrumentManifest.from_published(inst)  # what euclid, hsc, gmos and _common do
    assert described.bands == ["H", "Y"] and described.archived_bands == ARCHIVED
    (inst / "NISP").unlink()
    assert InstrumentManifest.from_published(inst).bands == ["H", "Y"]  # no index file: the manifest decides


@row
def only_index_listed_curves_are_bands_and_the_index_never_lists_an_archive_copy(t):
    inst = nisp_like(t.tmp)
    (inst / "stray.dat").write_text(FILTER_CURVE)  # not in the MESA index: MESA never loads it
    assert InstrumentManifest.from_published(inst).bands == ["H", "Y"]
    write_filter_index(inst, "NISP")  # a builder rewriting the index (hsc, lsst, argus, _common)
    assert (inst / "NISP").read_text().split() == ["H.dat", "Y.dat", "stray.dat"]


@row
def dropping_bands_njm_does_not_list_keeps_archived_bands(t):
    inst = nisp_like(t.tmp)
    data = json.loads((inst / "manifest.json").read_text())
    data["bands"] = ["H", "J", "Y"]  # J: declared, but NJM's index does not list it and it is not installed
    (inst / "manifest.json").write_text(json.dumps(data))
    drop_unlisted_bands(inst, ["H.dat", "Y.dat"])
    saved = json.loads((inst / "manifest.json").read_text())
    assert saved["bands"] == ["H", "Y"] and saved["archived_bands"] == ARCHIVED
    assert FilterLibrary.published_complete(inst)


# A set's records agree: one release per set, a MESA index named after the folder, a manifest naming it
def curve_of(filter_id):
    return FILTER_CURVE.replace("FilterID=X.b", f"FilterID={filter_id}")


def gaia_as_served(root):
    """GAIA/GAIA as NJM served it to 11 Nov 2026: GAIA3's G and Grvs with Gaia2m's Gbp_bright, all indexed."""
    return put(root / "GAIA" / "GAIA", {"G.dat": curve_of("GAIA/GAIA3.G"), "Grvs.dat": curve_of("GAIA/GAIA3.Grvs"),
                                       "Gbp_bright.dat": curve_of("GAIA/Gaia2m.Gbp_bright"),
                                       "GAIA": "G.dat\nGbp_bright.dat\nGrvs.dat\n"})


#: Which source instruments each set is made from, as NJM's svo_instruments.json says.
GAIA_CLAIMS = {"GAIA/GAIA": ["GAIA/GAIA3"], "GAIA/Gaia2m": ["GAIA/Gaia2m"]}


@row
def set_problems_names_each_way_a_sets_records_drift(t):
    def a_set(name, files):
        return put(t.tmp / "Fac" / name, {"b.dat": FILTER_CURVE, **files})

    named = json.dumps({"facility": "Fac", "instrument": "Stale", "bands": ["b", "c"]})
    expected = {  # the old tarball's MIRI and NIRISS had no index, so MESA could not read them
        a_set("NoIndex", {}): "Fac/NoIndex has no MESA index file NoIndex: MESA opens the index named after the folder",
        a_set("Empty", {"Empty": ""}): "Fac/Empty holds b.dat, which its index does not list",
        a_set("Gone", {"Gone": "b.dat\nc.dat\n"}): "Fac/Gone/Gone lists c.dat, not in the folder",
        a_set("Stray", {"Stray": "b.dat\n", "c.dat": FILTER_CURVE}): "Stray holds c.dat, which its index does not list",
        a_set("Unnamed", {"Unnamed": "b.dat\n", "manifest.json": '{"bands": ["b"]}'}): "manifest.json names no set",
        a_set("Broken", {"Broken": "b.dat\n", "manifest.json": "{"}): "Broken/manifest.json cannot be read",
        a_set("Stale", {"Stale": "b.dat\n", "manifest.json": named}): (
            "Stale/manifest.json declares c, which its index does not list (an incomplete set, or a stale manifest)"),
        a_set("Old", {"Old": "b.dat\nb_old.dat\n", "b_old.dat": FILTER_CURVE, "manifest.json": json.dumps(
            {"facility": "Fac", "instrument": "Old", "bands": ["b"], "archived_bands": {"b_old": {}}})}): (
            "Fac/Old/Old lists b_old.dat, which its manifest archives: MESA would load the superseded copy"),
        a_set("Twice", {"Twice": "b.dat\nb.dat\n"}): "Fac/Twice/Twice lists b.dat more than once",
    }
    write_set(t.tmp / "Fac" / "Good", ["b"])
    found = check_sets(t.tmp)
    assert sorted(found) == sorted(str(d) for d in expected)  # Fac/Good agrees with itself
    for directory, line in expected.items():
        assert len(found[str(directory)]) == 1 and line in found[str(directory)][0], (directory, found[str(directory)])
    assert set_problems(put(t.tmp / "Fac" / "NoCurves", {})) == []


@row
def one_set_never_holds_another_release_of_its_instrument(t):
    gaia = gaia_as_served(t.tmp)
    assert set_problems(gaia) == []  # its records agree: only what each curve is shows the mix
    assert set_problems(gaia, GAIA_CLAIMS) == [
        f"{gaia}/Gbp_bright.dat is GAIA/Gaia2m.Gbp_bright, a curve of GAIA/Gaia2m, not of this set"]
    # NJM moves Gbp_bright out: downloading the set again leaves the installed copy beside it, not in it
    InstrumentManifest.from_published(gaia).save(gaia)
    served = {f"filters/GAIA/GAIA/{name}": (gaia / name).read_text() for name in ("G.dat", "Grvs.dat")}
    grabber = njm_filters(t, t.tmp, {**served, "filters/GAIA/GAIA/GAIA": "G.dat\nGrvs.dat\n"})
    with t.caplog.at_level(logging.WARNING):
        grabber.download_filters("GAIA", "GAIA")
    assert (gaia / "GAIA").read_text().split() == ["G.dat", "Grvs.dat"]
    saved = json.loads((gaia / "manifest.json").read_text())
    assert saved["bands"] == ["G", "Grvs"] and saved["archived_bands"] == {"Gbp_bright": {}}
    assert "does not list Gbp_bright; Gbp_bright kept in the folder under archived_bands" in t.caplog.text
    assert InstrumentManifest.from_published(gaia).bands == ["G", "Grvs"] and set_problems(gaia) == []
    assert len(set_problems(gaia, GAIA_CLAIMS)) == 1  # still another release's curve in the folder
    (gaia / "Gbp_bright.dat").unlink()
    assert set_problems(gaia, GAIA_CLAIMS) == []
    mine = put(t.tmp / "GAIA" / "Mine", {"G.dat": curve_of("GAIA/GAIA3.G"), "Mine": "G.dat\n"})
    assert set_problems(mine, GAIA_CLAIMS) == []  # a user's own set: no claim says what it is made from
    drop_unlisted_bands(mine, [])  # no manifest: nothing declared, nothing changed
    assert sorted(p.name for p in mine.iterdir()) == ["G.dat", "Mine"]


@row
def a_set_holds_no_copy_of_a_source_it_is_not_made_from(t):
    # NJM's ingests filed SVO's NOT/NOT filter list in NOT/ALFOSC; a publisher's curve may name any record
    def copy_of(filter_id):  # SED_Tools' SVO grabbers wrote no Sources
        return curve_of(filter_id).replace(";Sources=https://example.invalid", "")

    claims = {"NOT/ALFOSC": ["NOT/ALFOSC"], "NOT/NOT": ["NOT/NOT"]}
    alfosc = put(t.tmp / "NOT" / "ALFOSC", {"B.dat": copy_of("NOT/ALFOSC.B"), "074.dat": copy_of("NOT/NOT.074"),
                                             "U.dat": curve_of("Generic/Bessell.U"), "ALFOSC": "074.dat\nB.dat\nU.dat\n"})
    assert set_problems(alfosc, claims) == [f"{alfosc}/074.dat is NOT/NOT.074, a curve of NOT/NOT, not of this set"]
    del claims["NOT/NOT"]  # no set made from it yet: it still belongs in one of its own
    assert set_problems(alfosc, claims) == [f"{alfosc}/074.dat is NOT/NOT.074, a copy of NOT/NOT's record, which no "
                                            "claim puts in this set: it belongs in a set of its own"]
    mosaic = put(t.tmp / "KPNO" / "Mosaic", {"OIII.dat": copy_of("KPNO/MOSAIC.OIII"), "Mosaic": "OIII.dat\n"})
    assert set_problems(mosaic, {"KPNO/Mosaic": ["KPNO/Mosaic"]}) == []  # named after it, as SED_Tools compares names


@row
def svo_never_saves_two_instruments_curves_into_one_set(t):
    browser = svo_browser(t.tmp, {})

    def rows(release, bands, folder="GAIA"):  # SVO labels every Gaia release "GAIA": 0.2.0 filed them all there
        return [FilterRow(f"GAIA/{release}.{band}", band, "GAIA", folder, "") for band in bands]

    browser.download_filters(rows("GAIA3", ["G", "Grvs"]))
    gaia = t.tmp / "GAIA" / "GAIA"
    with pytest.raises(ComponentError, match=r"GAIA holds G\.dat, Grvs\.dat of GAIA/GAIA3\. Saving GAIA/Gaia2m there "
                                             r"would make one set of two instruments' curves"):
        browser.download_filters(rows("Gaia2m", ["G", "Gbp_bright"]))
    with pytest.raises(ComponentError, match="Other would receive the curves of 2 instruments"):
        browser.download_filters(rows("GAIA0", ["G"], "Other") + rows("GAIA2", ["G"], "Other"))
    assert browser.saved == ["GAIA/GAIA3.G", "GAIA/GAIA3.Grvs"]  # nothing of the others was fetched or written
    assert (gaia / "GAIA").read_text().split() == ["G.dat", "Grvs.dat"] and not (t.tmp / "GAIA" / "Other").exists()
    # Completing one of NJM's products from the SVO instruments it claims: its own bands, whatever their source
    (gaia / "Gbp_bright.dat").write_text(curve_of("GAIA/Gaia2m.Gbp_bright"))
    grp = {"Grp": FilterRow("GAIA/GAIA3.Grp", "Grp", "GAIA", "GAIA3", "")}
    with pytest.raises(ComponentError, match="holds Gbp_bright.dat of GAIA/Gaia2m"):
        browser.download_into(gaia, grp, expected=["G", "Grp", "Grvs"])
    browser.download_into(gaia, grp, expected=["G", "Gbp_bright", "Grp", "Grvs"])
    assert (gaia / "Grp.dat").is_file()


@row
def the_mesa_index_is_named_after_its_folder(t):
    cam = put(t.tmp / "F" / "Cam", {"b.dat": FILTER_CURVE})
    assert write_filter_index(cam) == cam / "Cam"  # where MESA opens it
    out = combine_filter_sets(t.tmp / "Mine", [cam], filter_root=t.tmp, instrument="Other")  # 0.4.1 wrote Mine/Other
    assert (out / "Mine").read_text().split() == ["b.dat"] and not (out / "Other").exists()


@row
def a_renamed_or_copied_set_is_not_described_by_the_manifest_it_carried(t):
    sdss = write_set(t.tmp / "SLOAN" / "SDSS", ["g", "r"])
    copy = t.tmp / "SLOAN" / "SDSS_E"
    shutil.copytree(sdss, copy)
    (copy / "SDSS").rename(copy / "SDSS_E")  # the MESA index renamed by hand, as MESA needs
    with pytest.raises(ComponentError, match=r"SDSS_E/manifest.json describes SLOAN/SDSS, not SLOAN/SDSS_E: the "
                                             r"folder was renamed or copied"):
        Filters.available("SLOAN", "SDSS_E", filter_root=t.tmp, include_remote=False)
    assert set_problems(copy) == [f"{copy}/manifest.json describes SLOAN/SDSS, not SLOAN/SDSS_E"]
    data = json.loads((copy / "manifest.json").read_text())
    (copy / "manifest.json").write_text(json.dumps(dict(data, instrument="SDSS_E")))  # what the error says to do
    assert set_problems(copy) == []
    assert Filters.available("SLOAN", "SDSS_E", filter_root=t.tmp, include_remote=False)["instrument"] == "SDSS_E"
    gmos = write_set(t.tmp / "Gemini" / "GMOS-N", ["g"])  # NJM's Gemini/GMOS_N installed under another spelling
    (gmos / "manifest.json").write_text(json.dumps(dict(json.loads((gmos / "manifest.json").read_text()),
                                                        instrument="GMOS_N")))
    assert set_problems(gmos) == [] and InstrumentManifest.load(gmos).instrument == "GMOS_N"


# Compose of the bands that have the components asks the sources for them
def nisp_with_declared_components(t):
    """Euclid/NISP as NJM's manifest declares it: filter, optics and qe for H and Y; grisms Blue and Red bare."""
    curve = FILTER_CURVE.replace("Components=filter", "Components=filter+optics+qe")
    inst = put(t.tmp / "filters" / "Euclid" / "NISP", {**{f"{band}.dat": curve for band in ("Blue", "H", "Red", "Y")},
                                                       "NISP": "Blue.dat\nH.dat\nRed.dat\nY.dat\n"})
    components = {role: {band: f"components/{role}/{band}.dat" for band in ("H", "Y")}
                  for role in ("filter", "optics", "qe")}  # declared; not downloaded yet
    InstrumentManifest("Euclid", "NISP", ["Blue", "H", "Red", "Y"], components=components).save(inst)
    return inst


@row
def compose_of_the_covered_bands_goes_on_to_the_sources(t):
    nisp_with_declared_components(t)
    library, asked = FilterLibrary(t.tmp / "filters"), []
    library.prepare_components = lambda directory, **kwargs: asked.append(kwargs["bands"]) or False
    with pytest.raises(ComponentError):  # nothing downloaded in this row, so the build itself fails
        library.compose("Euclid/NISP", "filter,optics,qe", bands=["H", "Y"])
    assert asked == [["H", "Y"]]


# available() says which source failures were only fallbacks
@row
def available_reports_failures_by_source_and_which_were_fallbacks(t):
    library = library_with(t.tmp / "filters", SimpleNamespace(is_available=lambda: True, fetch_manifest=raising(
        requests.ConnectionError("Connection refused"))), SimpleNamespace(metadata_client=SimpleNamespace(
            get_filter=lambda fid: None if fid.endswith(".r") else SimpleNamespace(components=None,
                                                                                   detector_type="photon"))))
    library._njm_spelling = lambda f, i: None
    library.svo_filters = lambda f, i: [FilterRow("Fac/Cam.g", "g", "Fac", "Cam", ""),
                                        FilterRow("Fac/Cam.r", "r", "Fac", "Cam", "")]
    info = library.available("Fac", "Cam")
    assert info["availability_source"] == "svo"
    assert info["errors"] == ["NJM: Connection refused", "SVO: no metadata for Fac/Cam.r"]  # as before
    assert info["sources_failed"] == {"njm": ["Connection refused"], "svo": ["no metadata for Fac/Cam.r"]}
    assert info["fallback_from"] == ["njm"]
    assert cli._availability_errors(info) == ["no metadata for Fac/Cam.r"]  # NJM's failure left nothing out


@row
def compose_leaves_variants_to_the_sources_that_register_them(t):
    # A set whose manifest has no variants yet (from SVO, or installed by 0.4.1): the builder or
    # NJM's manifest adds the variant while the components are prepared, so it is not refused first.
    inst = nisp_with_declared_components(t)
    library = FilterLibrary(t.tmp / "filters")

    def prepare(directory, **kwargs):
        manifest = InstrumentManifest.load(inst)
        manifest.variants = {"qe": {"cold": {"files": {"*": "components/qe/cold.dat"}}}}
        manifest.save(inst)
        raise ComponentError("stop here: the variant was registered")

    library.prepare_components = prepare
    with pytest.raises(ComponentError, match="the variant was registered"):
        library.compose("Euclid/NISP", "filter,optics,qe", bands=["H", "Y"], variants={"qe": "cold"})


@row
def no_index_json_is_fetched_for_the_record_while_njm_is_paused(t):
    made = njm_filters(t, t.tmp / "filters", fac_cam_set())
    filters_njm.NJMFilterGrabber._pause("test outage", "NJM is down (test)")
    with t.caplog.at_level(logging.WARNING):
        assert made._njm_record("Fac", "Cam") is None
    assert made.session.calls == [] and "Cannot read NJM's index.json" not in t.caplog.text


# filters-info before anything is installed and with no source answering: the detector is not known, never the
# energy default
BUNDLED_AVAILABILITY = {"bundled_availability_leaves_the_detector_unknown_with_a_builder": True,
                        "bundled_availability_leaves_the_detector_unknown_without_a_builder": False}


def _bundled_availability(t, builder):
    bundled(t, {"GAIA": {"DR2": DR2}})
    if not builder:
        t.mp.delitem(filters_library.BUILDERS_FOR, ("GAIA", "DR2"))
    info = library_with(t.tmp / "filters", NJM_DOWN, svo_stub({}, {}, down=True)).available("GAIA", "DR2")
    assert info["availability_source"] == ("original" if builder else "unknown")
    # GAIA/DR2's builder writes photon-counting curves; this used to say energy, "unverified"
    assert info["detector_type"] is None
    assert info["detector_type_sources"] == {"BP": "unknown", "G": "unknown", "RP": "unknown"}
    cli.filters.print_filter_availability(info)
    out = t.capsys.readouterr().out
    assert "  Detector                 : not known until the curves are installed\n" in out
    assert "energy" not in out and "unverified" not in out


# filters-info: NJM's archived copies (*_svo, *_old) stay apart from the set, also beside an installed copy
# whose band names differ from NJM's
HFI_INFO = {"bands": {"100": {"Description": "HFI 100"}, "100_svo": {"Description": "PLANCK HFI 100GH"},
                      "857": {"Description": "HFI 857"}, "857_svo": {"Description": "PLANCK HFI 857GHz"}}}


ARCHIVED_COPIES_APART = {
    f"archived_copies_stay_apart_beside_an_installed_copy_under_other_band_names_as_{who}_spells_it": spelling
    for who, spelling in (("njm", ("Planck", "HFI")), ("svo", ("PLANCK", "HFI")))}


def _archived_copies_apart(t, *spelling):
    catalogue = hfi_catalogue(t, HFI_INFO, HFI_INFO, filter_ids=False)
    for kind in ("info", "properties"):
        data = getattr(catalogue, kind)(*spelling)
        assert list(data["bands"]) == ["100", "857"]  # the *_svo rows used to be listed with them
        assert list(data["archived_bands"]) == ["100_svo", "857_svo"]


# ======================================================================
# SVO unreachable: one clear error, at once
# ======================================================================
@default_svo_row
def connect_timeout_raises_one_clear_error_and_is_not_retried(t):
    session = SVOSession(error=requests.ConnectTimeout("connect timed out"))
    client = fm.SVOMetadataClient(session=session)
    with pytest.raises(fm.SVOUnreachableError) as info:
        client.get_filter("Generic/Johnson.V")
    message = str(info.value)
    assert "SVO Filter Profile Service unreachable" in message
    assert fm.SVO_FPS_URL in message
    assert "NJM" in message and "original-source builders" in message and "SED_SVO_FPS_URL" in message
    assert session.calls[0][1]["timeout"] == (fm.SVO_CONNECT_TIMEOUT, 120.0)
    assert fm.SVO_CONNECT_TIMEOUT <= 10
    # Existing handlers for either exception family still catch it.
    assert isinstance(info.value, requests.RequestException) and isinstance(info.value, RuntimeError)

    with pytest.raises(fm.SVOUnreachableError):
        client.get_filter("Generic/Johnson.B")
    assert len(session.calls) == 1


@default_svo_row
def download_stops_at_first_unreachable_filter(t):
    session = SVOSession(error=requests.ConnectTimeout("connect timed out"))
    browser = SVOFilterBrowser(base_dir=str(t.tmp), session=session)
    rows = [FilterRow(f"Generic/Johnson.{b}", b, "Generic", "Johnson", "") for b in "UBV"]
    with pytest.raises(fm.SVOUnreachableError):
        browser.download_filters(rows)
    assert len(session.calls) == 1


@default_svo_row
def svo_pages_are_read_for_their_own_links_and_rows_only(t):
    from bs4 import BeautifulSoup

    browse = "index.php?mode=browse"
    tip = "return overlib('<table><tr><td class=helptd>Gaia&#39;s passbands</td></tr></table>')"
    pages = {  # by what is asked: the facilities, an instrument's filters, and a facility's instruments (none)
        "facilities": f"""<a href="{browse}&gname=GAIA">GAIA (ESA)</a>
            <a href="{browse}&gname=GAIA" onmouseover="{tip}">GAIA</a>
            <a href="{browse}&gname=2MASS&gname2=2MASS">2MASS/2MASS</a> <a href="index.php?mode=other&gname=X">X</a>
            <a href="{browse}">every facility</a> <a href="{browse}&gname=Bessell"></a>""",
        "filters": """<table></table><table><tr><th>Filter ID</th><th>Facility</th><th>Instrument</th><th>Text</th></tr>
            <tr><td><a href="x">Filter ID</a></td><td>-</td><td>-</td><td>-</td></tr>
            <tr><td>no link</td><td>-</td><td>-</td><td>-</td></tr><tr><td><a href="x"> </a></td><td>-</td></tr>
            <tr><td><a href="x">GAIA/GAIA3.G</a></td><td>GAIA</td><td>GAIA</td><td>G, DR3</td></tr></table>""",
        "instruments": "<html></html>"}
    asked = []

    def page(params):
        asked.append(params)
        return BeautifulSoup(pages["filters" if "gname2" in params else "instruments" if "gname" in params
                                   else "facilities"], "html.parser")

    browser = SVOFilterBrowser(base_dir=str(t.tmp), session=SVOSession())
    t.mp.setattr(browser, "_fetch_index", page)
    facilities = [Facility("Bessell", "Bessell", ""), Facility("GAIA", "GAIA", "Gaia's passbands")]
    assert browser.list_facilities() == facilities and browser.list_facilities() == facilities
    assert browser.list_filters("GAIA", "GAIA3") == [FilterRow("GAIA/GAIA3.G", "G", "GAIA", "GAIA", "G, DR3")]
    assert len(asked) == 3  # the facilities once
    browser.download_filters([])
    assert t.capsys.readouterr().out == "No filters to download.\n"
    with pytest.raises(RuntimeError, match="Failed to fetch SVO index: 404"):  # an error answer, not an outage
        SVOFilterBrowser(base_dir=str(t.tmp), session=Session({})).list_facilities()


@default_svo_row
def an_svo_curve_without_a_detector_type_is_saved_as_assumed_photon(t):
    # It was saved as assumed energy, and so read as energy; a curve that states no type is now read as
    # photon-counting, and a curve SVO gives no type for is saved as what it would be read as (Nill, 9 Dec 2026).
    browser = svo_browser(t.tmp, {("Fac", "Cam"): ["g"]}, detector=None)
    browser.download_filters(browser.list_filters("Fac", "Cam"))
    assert "[warn] SVO gives no DetectorType for Fac/Cam.g; assuming photon" in t.capsys.readouterr().out
    header = read_filter_header(t.tmp / "Fac" / "Cam" / "g.dat")
    assert (header["DetectorType"], header["DetectorTypeSource"]) == (PHOTON, SOURCE_ASSUMED)


@default_svo_row
def a_set_installed_from_svo_takes_the_detector_type_its_team_states(t):
    # 2MASS's published curves are the team's responses already multiplied by wavelength, so NJM labels them energy
    # (original); SVO's record says photon, and with NJM offline the 2MASS magnitudes moved by up to 0.005 mag
    # (15 Dec 2026). The rule is the registry's: any instrument whose builder records its team's type takes it,
    # whatever SVO says or does not say; an instrument whose builder records none, or with no builder, keeps SVO's.
    assert catalog.team_detector_type("2mass", "2-MASS") == ENERGY
    assert catalog.team_detector_type("LSST", "LSST") is None and catalog.team_detector_type("Fac", "Cam") is None
    t.mp.setitem(catalog.BUILDERS_FOR, ("Fac", "Stated"), catalog.BuilderRef("tabular", detector_type=PHOTON))
    for detector, says in (("photon", "photon"), (None, "nothing")):
        root = t.tmp / str(detector)
        browser = svo_browser(root, {("2MASS", "2MASS"): ["J"], ("Fac", "Cam"): ["g"], ("Fac", "Stated"): ["r"]},
                              detector=detector)
        browser.download_filters([row for names in (("2MASS", "2MASS"), ("Fac", "Stated"), ("Fac", "Cam"))
                                  for row in browser.list_filters(*names)])
        out = t.capsys.readouterr().out
        assert f"J.dat (energy-counting, as its team states; SVO's record says {says})" in out
        assert f"r.dat (photon-counting, as its team states; SVO's record says {says})" in out
        assert "g.dat (photon-counting)" in out
        labels = {name: (header["DetectorType"], header["DetectorTypeSource"]) for name, header in (
            (path.stem, read_filter_header(path)) for path in sorted(root.glob("*/*/*.dat")))}
        assert labels == {"J": (ENERGY, "original"), "r": (PHOTON, "original"),
                          "g": (PHOTON, SOURCE_SVO if detector else SOURCE_ASSUMED)}
        manifest = InstrumentManifest.load(root / "2MASS" / "2MASS")
        assert (manifest.detector_types, manifest.detector_type_sources) == ({"J": ENERGY}, {"J": "original"})
    # what can be requested is described as it will be installed
    bundled(t, {"2MASS": {"2MASS": {"bands": ["J"], "svo_instruments": ["2MASS/2MASS"],
                                    "svo_bands": {"2MASS/2MASS": ["J"]}}}})
    library = library_with(t.tmp / "none", NJM_DOWN, svo_browser(t.tmp / "none", {("2MASS", "2MASS"): ["J"],
                                                                                 ("Fac", "Cam"): ["g"]}))
    info = library.available("2MASS", "2MASS")
    assert (info["availability_source"], info["detector_type"], info["detector_type_sources"]) == (
        "svo", ENERGY, {"J": "original"})
    info = library.available("Fac", "Cam")
    assert (info["detector_type"], info["detector_type_sources"]) == (PHOTON, {"g": "svo"})


# ======================================================================
# Curves stay readable by released MESA colors, 25.12.1 and 26.4.1
#
# Released MESA's ``load_filter`` discards the first line, sizes its arrays from every remaining line, then skips
# leading ``#`` lines plus the first other line before reading samples. Any extra line therefore leaves an
# uninitialised sample at the end of the curve. The column-name row is the one free line, so SED_Tools metadata
# lives there as a third, whitespace-free CSV field.
# ======================================================================
# A curve exactly as SED_Tools 0.3.0 and the NJM mirror published it.
TAGGED_030 = (
    "# FilterID: GAIA/GAIA3.G\n"
    "# DetectorType: photon\n"
    "# DetectorTypeSource: svo-curve-match\n"
    "# WavelengthUnit: Angstrom\n"
    "# Components: filter+qe+instrument\n"
    "# ComponentsSource: svo\n"
    "Wavelength,Transmission\n"
    "3200.0,2.37366962e-08\n"
    "6000.0,0.75\n"
    "10500.0,1.1e-05\n"
)
BODY_030 = TAGGED_030.split("Wavelength,Transmission\n")[1]
ROW_G = ("Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo-curve-match;"
         "WavelengthUnit=Angstrom;Components=filter+qe+instrument;ComponentsSource=svo")


def released_mesa_load_filter(path):
    """Transcription of ``load_filter`` from MESA 26.4.1 ``colors_utils.f90``.

    Returns ``(allocated, samples)``: the array size MESA allocates and the samples it actually reads into it.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    allocated = len(lines) - 1  # line 1 discarded, every later line counted
    i = 0
    while i < len(lines) and lines[i][:1] == "#":
        i += 1
    i += 1  # the first non-'#' line is consumed as well
    samples = []
    for line in lines[i:]:
        try:
            wl, tr = (float(v) for v in line.replace(",", " ").split()[:2])
        except ValueError:
            break
        samples.append((wl, tr))
    return allocated, samples


def mesa_plot_unit_test_load(path):
    """Loop of ``load_filters`` in MESA 26.4.1 ``colors/test/python_helpers/plot_unit_test.py``."""
    wav = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                wav.append(float(parts[0]))
    return wav


def assert_legacy_readers(path):
    """Every known consumer of SED_Tools curves reads all samples of ``path``."""
    allocated, samples = released_mesa_load_filter(path)
    assert allocated == len(samples), f"{path}: MESA would allocate {allocated} for {len(samples)} samples"
    expected = np.array(samples).T
    mesa_plot_unit_test_load(path)  # whitespace-split: must not raise on the column row
    np.testing.assert_allclose(load_two_column_file(str(path))[:2], expected)  # SED_Tools <= 0.3.0
    np.testing.assert_allclose(np.loadtxt(path, delimiter=",", skiprows=1).T, expected)
    np.testing.assert_allclose([pd.read_csv(path)["Wavelength"], pd.read_csv(path)["Transmission"]], expected)
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    np.testing.assert_allclose([[float(r["Wavelength"]) for r in rows],
                                [float(r["Transmission"]) for r in rows]], expected)
    table = ascii.read(path, format="csv")
    np.testing.assert_allclose([table["Wavelength"], table["Transmission"]], expected)


@row
def emulation_detects_the_030_defect(t):
    path = t.tmp / "G.dat"
    path.write_text(TAGGED_030)
    allocated, samples = released_mesa_load_filter(path)
    assert (allocated, len(samples)) == (9, 3)


@row
def written_curve_carries_metadata_on_its_column_row(t):
    path = t.tmp / "G.dat"
    write_filter_file(path, [4000.0, 5000.0], [0.1, 0.9], detector_type=PHOTON, source=SOURCE_SVO,
                      filter_id="GAIA/GAIA3.G", wavelength_unit="Angstrom")
    assert path.read_text() == (
        "Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo;"
        "WavelengthUnit=Angstrom\n4000.0,0.1\n5000.0,0.9\n")
    assert read_filter_header(path) == {"FilterID": "GAIA/GAIA3.G", "DetectorType": "photon",
                                        "DetectorTypeSource": "svo", "WavelengthUnit": "Angstrom"}
    assert_legacy_readers(path)


@row
def curve_without_metadata_is_byte_identical_to_020(t):
    legacy = b"Wavelength,Transmission\n4000.0,0.1\n5000.0,0.9\n"
    path = t.tmp / "V.dat"
    path.write_bytes(legacy)
    assert read_filter_header(path) == {}
    write_filter_header(path, {"DetectorType": "energy"})
    assert path.read_bytes() == b"Wavelength,Transmission,DetectorType=energy\n4000.0,0.1\n5000.0,0.9\n"
    write_filter_header(path, {})
    assert path.read_bytes() == legacy


@row
def values_are_escaped_onto_one_whitespace_free_field(t):
    path = t.tmp / "A.dat"
    fields = {"DetectorType": "energy", "Atmosphere": "site=paranal airmass=1.2 pwv=2.5",
              "Sources": 'ESO SkyCalc; Noll et al., 2012 "v2" 100% #3', "Recipe": "filter+qe @ Å\tx"}
    write_filter_file(path, [1.0, 2.0], [0.5, 0.5], detector_type="energy", source="component",
                      extra={k: v for k, v in fields.items() if k != "DetectorType"})
    row = path.read_text(encoding="utf-8").splitlines()[0]
    assert len(row.split()) == 1 and len(row.split(",")) == 3 and "#" not in row
    assert "Atmosphere=site=paranal%20airmass=1.2%20pwv=2.5" in row
    assert read_filter_header(path) == {**fields, "DetectorTypeSource": "component"}
    assert_legacy_readers(path)


@row
def migration_moves_fields_and_keeps_samples_byte_for_byte(t):
    path = t.tmp / "G.dat"
    path.write_text(TAGGED_030)
    before = read_filter_header(path)

    assert migrate_filter_file(path, dry_run=True)
    assert path.read_text() == TAGGED_030
    assert migrate_filter_file(path)

    assert path.read_text() == ROW_G + "\n" + BODY_030
    assert read_filter_header(path) == before
    assert not migrate_filter_file(path)  # idempotent
    assert_legacy_readers(path)


@row
def migration_keeps_foreign_lines_and_crlf(t):
    path = t.tmp / "X.dat"
    path.write_bytes(b"# DetectorType: energy\r\n# measured by hand\r\nWavelength,Transmission\r\n1,2\r\n")
    assert not released_mesa_reads(path, after_migration=True)
    migrate_filter_file(path)
    assert path.read_bytes() == b"# measured by hand\r\nWavelength,Transmission,DetectorType=energy\r\n1,2\r\n"
    # The foreign comment is the user's to remove; the migration must not call the curve fixed.
    assert not released_mesa_reads(path)
    assert "released MESA miscounts" in t.caplog.text


RELEASED_MESA_CHECK = {f"released_mesa_check_matches_the_released_reader_{name}": case for name, case in {
    "with_metadata": ("Wavelength,Transmission,DetectorType=photon\n1,2\n3,4\n", True),
    "without_a_final_newline": ("Wavelength,Transmission\n1,2\n3,4", True),
    "without_a_column_row": ("1,2\n3,4\n", False),  # MESA allocates correctly but skips the first sample
    "with_a_blank_line_for_a_column_row": ("\n1,2\n3,4\n", True),  # MESA skips it and reads every sample
    "with_a_comment_before_the_column_row": ("# c\nWavelength,Transmission\n1,2\n", False),
    "with_a_blank_line_before_the_column_row": ("\nWavelength,Transmission\n1,2\n", False),
    "with_a_blank_line_at_the_end": ("Wavelength,Transmission\n1,2\n\n", False),
    "with_a_blank_line_between_samples": ("Wavelength,Transmission\n1,2\n\n3,4\n", False),
    "of_one_comment_line_and_no_samples": ("# c\n", True),
}.items()}


def _released_mesa_check(t, text, ok):
    path = t.tmp / "C.dat"
    path.write_text(text)
    allocated, samples = released_mesa_load_filter(path)
    # Every sample row of the file, found independently of the reader.
    rows = [tuple(float(v) for v in line.split(",")) for line in text.splitlines() if line[:1].isdigit()]
    assert released_mesa_reads(path) is ok is (allocated == len(samples) and samples == rows)


@row
def released_mesa_check_after_migration_sees_the_lost_first_sample(t):
    # A 0.3.0-tagged curve that had no column row is restored to "1,2\n3,4\n",
    # whose first sample released MESA skips as the column row.
    path = t.tmp / "C.dat"
    path.write_text("# DetectorType: photon\n1,2\n3,4\n")
    assert not released_mesa_reads(path, after_migration=True)
    migrate_filter_file(path)
    assert path.read_text() == "1,2\n3,4\n"
    assert not released_mesa_reads(path)


@row
def svo_labels_hold_only_what_the_record_states(t):
    from sed_tools.filters.curve_metadata import svo_components_header, svo_detector

    # No DetectorType at SVO: the writer's default is an assumption, never SVO's value (the LSST and
    # SVO-published builders wrote it as "svo").
    assert svo_detector(svo_record("X/Y.b", None, [1, 2], [1, 1]), PHOTON) == (PHOTON, SOURCE_ASSUMED)
    assert svo_detector(svo_record("X/Y.b", ENERGY, [1, 2], [1, 1]), PHOTON) == (ENERGY, SOURCE_SVO)
    # SVO's LSST/LSST.g_filter, "LSST u filter (filter only)", lists the total band's components.
    total = "Filter + Instrument + Atmosphere"
    assert svo_components_header(total, "LSST/LSST.g_filter") == {}
    assert "LSST/LSST.g_filter is named as a filter-only curve" in t.caplog.text
    assert svo_components_header("Filter", "LSST/LSST.g_filter") == {"Components": FILTER, "ComponentsSource": "svo"}
    assert svo_components_header(total, "LSST/LSST.g") == {"Components": "filter+instrument+atmosphere",
                                                           "ComponentsSource": "svo"}
    assert svo_components_header("Filter + Lens", "X/Y.b") == {}


#: The Internet Archive ingest's Sources: the capture, a credit naming the record it archives, and a README.
INGESTED = ("https://web.archive.org/web/2025id_/http://svo/fps.php?ID=LSST/LSST.g_filter | SVO Filter Profile "
            "Service (Rodrigo et al. 2012, 2020; Rodrigo & Solano 2024), record LSST/LSST.g_filter recovered from "
            "the Internet Archive capture 2025 of http://svo/fps.php?ID=LSST/LSST.g_filter | https://lsst/README.md")
#: name: (Sources as found, as SED_Tools writes it)
SOURCES = {
    "sources_drop_a_credit_of_a_listed_reference": (
        INGESTED, "https://web.archive.org/web/2025id_/http://svo/fps.php?ID=LSST/LSST.g_filter | https://lsst/README.md"),
    "sources_split_references_run_together": (
        "product of https://a/m.txt (mirror) and https://a/c.txt (corrector), nm; https://a/w.txt",
        "product of https://a/m.txt (mirror) | https://a/c.txt (corrector), nm | https://a/w.txt"),
    "sources_keep_notes_and_a_url_in_parentheses": (
        "https://e/H.dat (T_FILTER; ESA V1.0, https://doi.org/10.5270/x) | Hewett et al. 2006 Table 1",
        "https://e/H.dat (T_FILTER; ESA V1.0, https://doi.org/10.5270/x) | Hewett et al. 2006 Table 1"),
    "sources_drop_empty_and_repeated_items": ("https://a |  | https://a | b", "https://a | b"),
    # A joining word is removed only as a word of its own: "x" and "and" ending a URL's path are part of the URL.
    "sources_keep_a_url_that_ends_in_a_joining_word": (
        "https://a.org/x; https://b.org/and + https://c.org/y x https://d.org/z",
        "https://a.org/x | https://b.org/and | https://c.org/y | https://d.org/z"),
}


def _sources(t, found, written):
    from sed_tools.filters.curve_metadata import normalize_sources

    assert normalize_sources(found) == written and normalize_sources(written) == written
    write_filter_file(t.tmp / "c.dat", [1.0, 2.0], [1.0, 1.0], detector_type=PHOTON, source="user",
                      extra={"Sources": found})
    assert read_filter_header(t.tmp / "c.dat")["Sources"] == written


@row
def label_check_finds_every_broken_rule_and_a_rebuild_undoing_a_correction(t):
    from sed_tools.filters import label_check

    def curve(path, detector=PHOTON, source=SOURCE_SVO, wl=(4000.0, 5000.0, 6000.0), tr=(0.5, 1.0, 0.5),
              unit="Angstrom", **extra):
        if "Components" in extra:
            extra.setdefault("ComponentsSource", SOURCE_SVO)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_filter_file(path, wl, tr, detector_type=detector, source=source, wavelength_unit=unit,
                          extra=extra or None)

    new, old = t.tmp / "new", t.tmp / "old"
    ins = new / "Fac" / "Ins"
    curve(ins / "g.dat", Components="filter+qe")
    curve(ins / "g_filter.dat", tr=(0.5, 0.9, 0.5), Components="filter+qe")   # rule 3, and 4: it is the filter
    curve(ins / "components/filter/g.dat", source="component", tr=(0.5, 0.9, 0.5), Components=FILTER)
    curve(ins / "components/qe/flat.dat", source="component", tr=(0.0, 0.0, 0.0))
    curve(ins / "r.dat", detector="both", wl=(4500.0, 5500.0), tr=(1.0, 1.0))   # rule 1; the filter's wings
    curve(ins / "i.dat", source="manual")                                         # rule 1: a word no one ranks
    curve(ins / "k.dat", Components=FILTER, ComponentsSource="eso-original")      # rule 1, for Components too
    curve(ins / "h.dat", unit=None)                                               # rule 9: read by a guess
    curve(ins / "z.dat", source="original", Components="filter+lens")             # rule 2
    curve(ins / "u.dat", source="user")
    curve(ins / "y.dat")                                                          # SVO reclassified it
    curve(ins / "w.dat")                                                          # rule 6: the ingest's credit
    (ins / "w.dat").write_text((ins / "w.dat").read_text().replace("\n", f";Sources={quote(INGESTED)}\n", 1))
    (ins / "bad.dat").write_text("Wavelength,Transmission,WavelengthUnit=Angstrom\n4000,-1\n5000,1\n")
    (ins / "manifest.json").write_text(json.dumps({"components": {
        FILTER: {"g": "components/filter/g.dat"}, QE: {"*": "components/qe/flat.dat"},
        "filter+qe": {"g": "g.dat"}}}))
    curve(new / "Fac" / "Plain" / "v.dat", Components=FILTER)   # its own filter component, as from_published says
    (new / "Fac" / "Plain" / "manifest.json").write_text(json.dumps({"components": {FILTER: {"v": "v.dat"}}}))
    clean = t.tmp / "clean"
    curve(clean / "Fac" / "Bare" / "v.dat")
    curve(old / "Fac" / "Ins" / "g.dat", ENERGY, "manual")                    # TESS: photon by hand, then SVO
    curve(old / "Fac" / "Ins" / "r.dat")
    curve(old / "Fac" / "Ins" / "i.dat")
    curve(old / "Fac" / "Ins" / "z.dat", ENERGY)
    curve(old / "Fac" / "Ins" / "u.dat", ENERGY, "original")
    curve(old / "Fac" / "Ins" / "y.dat", ENERGY)
    (old / "Fac" / "Ins" / "g_filter.dat").write_text("Wavelength,Transmission\n4000,1\n")

    found = {(path.name, message.split(" ")[0]) for path, message in label_check.problems(new, old)}
    assert found == {("r.dat", "DetectorType"), ("i.dat", "DetectorTypeSource"), ("z.dat", "Components"),
                     ("g_filter.dat", "named"), ("g_filter.dat", "is"), ("bad.dat", "throughput"),
                     ("g.dat", "DetectorType"), ("y.dat", "DetectorType"), ("w.dat", "Sources"),
                     ("k.dat", "ComponentsSource"), ("h.dat", "WavelengthUnit")}, found
    messages = [m for _, m in label_check.problems(new, old)]
    # Rule 1's value check by its whole message: r.dat's rule 5 message also starts with "DetectorType".
    assert [m for p, m in label_check.problems(new, old) if p.name == "r.dat" and "neither" in m] == [
        "DetectorType 'both' is neither energy nor photon"]
    assert "DetectorType energy (manual) became photon (svo), which does not outrank it" in messages
    assert "DetectorType energy (svo) became photon (svo), which does not outrank it" in messages
    assert "DetectorType photon (svo) became unlabelled (svo), which does not outrank it" in messages
    assert label_check.main([str(new)]) == 1 and "ERROR" in t.capsys.readouterr().err
    assert label_check.main([str(clean)]) == 0 and "keep every rule" in t.capsys.readouterr().out
    with pytest.raises(SystemExit):
        label_check.main([str(t.tmp / "missing")])


@row
def label_check_finds_the_same_curve_served_with_two_detector_types(t):
    from sed_tools.filters import label_check

    wl, tr = np.array([4000.0, 4500.0, 5000.0, 5500.0]), np.array([0.1, 0.8312345678, 0.5, 0.05])
    for rel, transmission, detector, source in (
            ("SLOAN/SDSS/g.dat", tr, PHOTON, SOURCE_SVO),                   # rule 7: these three are one curve
            ("Misc/UCAC/sdss_g.dat", tr.astype(np.float32), ENERGY, SOURCE_SVO),  # SDSS's values at float32
            ("CTIO/CTIO/g.dat", 100 * tr, ENERGY, SOURCE_SVO_MATCH),        # in percent
            ("LBT/MODS/g.dat", tr, PHOTON, SOURCE_SVO),                     # the same tag: no clash
            ("Misc/APASS/r.dat", tr[::-1], ENERGY, SOURCE_SVO)):            # another curve
        (t.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        write_filter_file(t.tmp / rel, wl, [float(v) for v in transmission], detector_type=detector, source=source,
                          wavelength_unit="Angstrom")
    # Labelled, but with no samples to compare by: a curve whose wavelengths run backwards, a dark one and one
    # that cannot be read (a negative transmission).
    for name, wavelength, transmission in (("back", wl[::-1], tr), ("dark", wl, 0 * tr), ("unreadable", wl, tr - 0.2)):
        write_filter_file(t.tmp / "Misc" / "APASS" / f"{name}.dat", wavelength, transmission, detector_type=ENERGY,
                          source=SOURCE_SVO, wavelength_unit="Angstrom")
    component = t.tmp / "Misc" / "APASS" / "components" / "filter" / "g.dat"   # components keep their own labels
    component.parent.mkdir(parents=True)
    write_filter_file(component, wl, tr, detector_type=ENERGY, source="component")
    [(_, message)] = label_check.problems(t.tmp)
    assert message == ("the same curve carries more than one DetectorType: "
                       "CTIO/CTIO/g.dat (energy, svo-curve-match), LBT/MODS/g.dat (photon, svo), "
                       "Misc/UCAC/sdss_g.dat (energy, svo), SLOAN/SDSS/g.dat (photon, svo)"), message
    for rel in ("CTIO/CTIO/g.dat", "Misc/UCAC/sdss_g.dat"):   # one tag for the curve: no problem left
        write_filter_header(t.tmp / rel, {**read_filter_header(t.tmp / rel), "DetectorType": PHOTON})
    assert list(label_check.problems(t.tmp)) == []


@row
def label_check_makes_a_weaker_label_follow_the_same_curve(t):
    from sed_tools.filters import label_check

    wl, tr = [4000.0, 4500.0, 5000.0], [0.1, 1.0, 0.2]
    for rel, components, source in (("SLOAN/SDSS/g.dat", "filter+instrument+atmosphere", SOURCE_SVO),
                                    ("Misc/APASS/sdss_g.dat", FILTER, SOURCE_ASSUMED),       # rule 8
                                    ("LCO/CSP2/B.dat", "filter+optics+qe", "original"),
                                    ("LCO/e2v/B.dat", "filter+instrument", SOURCE_SVO),        # the same label
                                    ("GCPD/JHKLMN/V.dat", "filter+instrument", SOURCE_SVO),
                                    ("Generic/Johnson/V.dat", FILTER, SOURCE_SVO)):           # SVO against SVO
        shift = 0.0 if "SDSS" in rel or "APASS" in rel else 1000.0 if "LCO" in rel else 2000.0
        (t.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        write_filter_file(t.tmp / rel, [w + shift for w in wl], tr, detector_type=PHOTON, source=SOURCE_SVO,
                          wavelength_unit="Angstrom", extra={"Components": components, "ComponentsSource": source})
    [(path, message)] = label_check.problems(t.tmp)
    assert path.name == "sdss_g.dat" and message == ("labelled Components=filter (assumed), but the same curve "
                                                     "SLOAN/SDSS/g.dat is filter+instrument+atmosphere (svo)"), message
    write_filter_header(path, {**read_filter_header(path), "Components": "filter+instrument+atmosphere",
                               "ComponentsSource": SOURCE_SVO_MATCH})
    assert list(label_check.problems(t.tmp)) == []


@row
def keys_from_newer_writers_are_kept(t):
    path = t.tmp / "GAIA" / "GAIA" / "G.dat"
    path.parent.mkdir(parents=True)
    path.write_text("Wavelength,Transmission,FilterID=GAIA/GAIA3.G;DetectorType=photon;DetectorTypeSource=svo;"
                    "WavelengthUnit=Angstrom;Components=filter;Future_Key2=a%20b\n3200.0,0.1\n6000.0,0.75\n")
    assert read_filter_header(path)["Future_Key2"] == "a b"
    assert read_filter_header(path)["DetectorType"] == PHOTON
    client = SimpleNamespace(get_filter=lambda fid: pytest.fail("an authoritative tag needs no lookup"))
    assert tag_filter_file(path, client=client).detector_type == PHOTON
    write_filter_header(path, {**read_filter_header(path), "DetectorType": "energy"})
    row = path.read_text().splitlines()[0]
    assert row.endswith(";Components=filter;Future_Key2=a%20b") and len(row.split(",")) == 3
    assert read_filter_header(path)["DetectorType"] == "energy"
    assert_legacy_readers(path)


@row
def invalid_metadata_keys_are_refused(t):
    with pytest.raises(ValueError):
        format_metadata_field({"bad key": "x"})
    with pytest.raises(ValueError, match="Unknown filter header key: Colour"):
        write_filter_file(t.tmp / "c.dat", [1.0, 2.0], [1.0, 1.0], detector_type=PHOTON, source="user",
                          extra={"Colour": "red"})
    assert not (t.tmp / "c.dat").exists()
    assert [fm.conversion_power(v) for v in (None, "1/lambda", "lambda", "lambda^2")] == [0, -1, 1, 2]
    with pytest.raises(ValueError, match="Unknown DetectorTypeConversion: 'sqrt'"):
        fm.conversion_power("sqrt")


@row
def curve_without_column_row_is_never_given_one(t):
    raw = b"3830.0 0.000000\n4000.0 0.5\n"  # MESA has always discarded the first sample here
    path = t.tmp / "raw.dat"
    path.write_bytes(raw)
    assert not has_column_row(path)
    assert write_filter_header(path, {"DetectorType": "photon"}) is False
    assert path.read_bytes() == raw

    path.write_bytes(b"# DetectorType: photon\n# DetectorTypeSource: assumed\n" + raw)  # tagged by 0.3.0
    assert migrate_filter_file(path)
    assert path.read_bytes() == raw
    # SVO resolves its type, and the file is still left as it is.
    band = put(t.tmp / "Fac" / "Cam", {"g.dat": raw.decode()}) / "g.dat"
    client = SVOClient({"Fac/Cam.g": svo_record("Fac/Cam.g", PHOTON, [3830.0, 4000.0], [0.0, 0.5])})
    result = tag_filter_file(band, client=client)
    assert (result.detector_type, result.source, result.changed) == (PHOTON, SOURCE_SVO_MATCH, False)
    assert result.note == "no column-name row to hold metadata; file left as it is" and band.read_bytes() == raw


@row
def a_real_third_column_is_not_taken_for_metadata(t):
    path = t.tmp / "E.dat"
    path.write_text("Wavelength,Transmission,Error\n1,2,0.1\n")
    assert read_filter_header(path) == {}
    write_filter_header(path, {"DetectorType": "photon"})
    assert path.read_text() == "Wavelength,Transmission,Error,DetectorType=photon\n1,2,0.1\n"
    assert read_filter_header(path) == {"DetectorType": "photon"}


@row
def migrated_photon_curve_still_loads_as_photon(t):
    path = t.tmp / "G.dat"
    path.write_text(TAGGED_030)
    migrate_filter_file(path)
    curve = load_filter_curve(str(path))
    assert curve.detector_type == PHOTON
    assert curve.metadata["filterid"] == "GAIA/GAIA3.G"
    assert curve.metadata["wavelength_unit_source"] == "header"
    np.testing.assert_allclose(curve.wavelength, [3200.0, 6000.0, 10500.0])


@row
def column_row_overrides_030_lines(t):
    path = t.tmp / "G.dat"
    path.write_text(TAGGED_030.replace("Wavelength,Transmission\n", "Wavelength,Transmission,DetectorType=energy\n"))
    assert read_filter_header(path)["DetectorType"] == "energy"
    migrate_filter_file(path)
    assert read_filter_header(path)["DetectorType"] == "energy"
    assert read_filter_header(path)["FilterID"] == "GAIA/GAIA3.G"


@row
def tagging_an_already_tagged_030_curve_migrates_it(t):
    def no_lookup(filter_id):
        raise AssertionError("an authoritative tag needs no lookup")

    path = t.tmp / "GAIA" / "GAIA" / "G.dat"
    path.parent.mkdir(parents=True)
    path.write_text(TAGGED_030)
    result = tag_filter_file(path, client=SimpleNamespace(get_filter=no_lookup))
    assert (result.detector_type, result.source, result.changed, result.migrated) == (
        PHOTON, SOURCE_SVO_MATCH, False, True)
    assert_legacy_readers(path)


@row
def components_and_products_are_legacy(t):
    directory = components_camera(t.tmp / "filters")
    product = build_product(directory, "filter+qe")
    curves = sorted(directory.rglob("*.dat"))
    assert any("components" in p.parts for p in curves) and any("products" in p.parts for p in curves)
    for path in curves:
        assert_legacy_readers(path)
        assert read_filter_header(path)["DetectorType"]
    assert (product / product.name).read_text().split() == ["g.dat", "r.dat"]


@row
def combined_set_repairs_030_inputs_without_touching_them(t):
    root = t.tmp / "filters"
    first = put(root / "GAIA" / "GAIA", {"G.dat": TAGGED_030})
    second = components_camera(t.tmp / "other")

    out = combine_filter_sets("Mixed", [first, second], filter_root=root)

    assert (first / "G.dat").read_text() == TAGGED_030
    for path in out.glob("*.dat"):
        assert_legacy_readers(path)
    assert read_filter_header(out / "G.dat")["FilterID"] == "GAIA/GAIA3.G"
    assert read_filter_header(out / "g.dat")["DetectorType"] == PHOTON
    assert sorted((out / "Mixed").read_text().split()) == sorted(p.name for p in out.glob("*.dat"))


MIRROR_DOWNLOAD = {"mirror_download_is_legacy_either_way_030_mirror": TAGGED_030,
                   "mirror_download_is_legacy_either_way_migrated_mirror": ROW_G + "\n" + BODY_030}


def _mirror_download(t, served):
    def get(url, **kwargs):
        if url.endswith("/G.dat"):
            return SimpleNamespace(text=served)
        if url.endswith("/GAIA"):
            return SimpleNamespace(text="G.dat\n")
        raise requests.HTTPError(response=SimpleNamespace(status_code=404))

    t.mp.setattr(NJMFilterGrabber, "_check_availability", lambda self: True)  # no network
    grabber = NJMFilterGrabber(base_dir=str(t.tmp))
    grabber._available, grabber._get, grabber.download_components = True, get, lambda facility, instrument: 0
    t.mp.setattr("sed_tools.filters.njm.tag_filter_file", lambda path, **kw: tag_filter_file(
        path, client=SimpleNamespace(get_filter=lambda fid: pytest.fail("no SVO lookup needed"))))

    assert grabber.download_filters("GAIA", "GAIA", ["G"]) == 1
    path = t.tmp / "GAIA" / "GAIA" / "G.dat"
    assert path.read_text() == ROW_G + "\n" + BODY_030
    assert_legacy_readers(path)


@row
def cached_030_set_is_repaired_before_use(t):
    directory = components_camera(t.tmp / "filters")
    original = {}
    for path in directory.rglob("*.dat"):
        original[path] = read_filter_header(path)
        samples = path.read_text().splitlines(keepends=True)[1:]
        legacy = "".join(f"# {key}: {value}\n" for key, value in original[path].items())
        path.write_text(legacy + "Wavelength,Transmission\n" + "".join(samples))

    assert FilterLibrary(t.tmp / "filters").published("Test", "Camera") == directory
    for path, fields in original.items():
        assert_legacy_readers(path)
        assert read_filter_header(path) == fields


@row
def tree_migration_is_offline_and_idempotent(t):
    root = put(t.tmp / "filters" / "GAIA" / "GAIA",
               {"G.dat": TAGGED_030, "Bp.dat": "Wavelength,Transmission\n1,1\n2,1\n"})
    t.mp.setattr(requests.Session, "request", lambda *a, **k: pytest.fail("migration is offline"))

    assert migrate_filter_tree(t.tmp / "filters", dry_run=True) == [root / "G.dat"]
    assert (root / "G.dat").read_text() == TAGGED_030
    assert migrate_filter_tree(t.tmp / "filters") == [root / "G.dat"]
    assert_legacy_readers(root / "G.dat")
    assert migrate_filter_tree(t.tmp / "filters") == []


# ======================================================================
# Wavelength units of filter curves and spectra
# ======================================================================
INFER_UNIT = {f"infer_unit_from_values_{unit}": (lo, hi, unit) for lo, hi, unit in [
    (3200.0, 10800.0, "angstrom"),  # Gaia G in A (was misread as nm)
    (460.0, 740.0, "nanometer"),  # Johnson V in nm
    (0.3, 28.0, "micrometer"),
    (5e-7, 1e-6, "meter"),
]}


def _infer_unit(t, lo, hi, expected):
    assert infer_unit_from_values(np.array([lo, hi])) == expected


FILTER_CURVE_UNIT = {f"filter_curve_wavelength_unit_{name}": case for name, case in {
    "optical_filter_without_header_in_angstrom": (
        "", None, [(4600.0, 0.0), (5500.0, 1.0), (7400.0, 0.0)], 1.0, "inferred", "declares no wavelength unit"),
    **{f"header_{name}": (f"# WavelengthUnit: {unit}\n", None, [(2.0, 1.0), (3.0, 1.0)], factor, "header", "")
       for name, unit, factor in [("angstrom", "Angstrom", 1.0), ("nm", "nm", 10.0), ("um", "um", 1e4),
                                  ("a_with_a_ring", "Å", 1.0), ("microns", "microns", 1e4),
                                  ("nanometers", "nanometers", 10.0), ("micrometres", "Micrometres", 1e4)]},
    # A K-band curve in nm is indistinguishable from a UV curve in A by value alone.
    "argument_overrides_inference": ("", "nm", [(1950.0, 1.0), (2400.0, 1.0)], 10.0, "argument", ""),
}.items()}


def _filter_curve_unit(t, header, argument, points, factor, source, warning):
    path = t.tmp / "f.dat"
    path.write_text(header + "Wavelength,Transmission\n" + "".join(f"{w},{tr}\n" for w, tr in points))
    with t.caplog.at_level(logging.WARNING):
        curve = load_filter_curve(str(path), wavelength_unit=argument)
    np.testing.assert_allclose(curve.wavelength, [w * factor for w, _ in points])
    assert source is None or curve.metadata["wavelength_unit_source"] == source
    assert warning in t.caplog.text


@row
def spectrum_accepts_explicit_unit(t):
    path = t.tmp / "s.txt"
    path.write_text("500 1.0\n600 2.0\n")
    spec = load_spectrum(str(path), wavelength_unit="angstrom")
    np.testing.assert_allclose(spec.wavelength, [500.0, 600.0])
    with pytest.raises(ValueError, match="Unknown wavelength unit 'nm \\(air\\)': declare WavelengthUnit as"):
        load_spectrum(str(path), wavelength_unit="nm (air)")
    # Blank lines are skipped; a "#" line without a key is kept as a comment, and a key may have no value.
    path.write_text("# Source: lab\n# measured by hand\n# Note:\n\n500 1.0\n600 2.0\n")
    assert load_two_column_file(str(path)) == ([500.0, 600.0], [1.0, 2.0],
                                               {"source": "lab", "comments": ["measured by hand"], "note": ""})
    assert infer_unit_from_values(np.array([])) == "angstrom"


@row
def the_vega_file_sed_tools_writes_is_read_without_a_warning(t):
    # `photometry --vega-sed <the vega_flam.csv sed-tools vega wrote>` warned that the file "declares no wavelength
    # unit" and named an internal function. The format (MESA's, known by its column row) states Å.
    from sed_tools.photometry import is_flam_csv

    with t.caplog.at_level(logging.WARNING):
        vega = load_spectrum(str(REFERENCE / "vega_flam.csv"))
        sun = load_spectrum(str(REFERENCE / "sun_flam.csv"))
    assert t.caplog.text == "", "the format sed-tools writes and MESA ships is read without a warning"
    assert vega.metadata["wavelength_unit_source"] == sun.metadata["wavelength_unit_source"] == "header"
    assert vega.wavelength[0] == pytest.approx(900.3887265718822), "in Å, as the file gives them"
    short = t.tmp / "any_name.txt"  # known by its columns, in any case, whatever its values and name
    short.write_text("Wavelength, Flux\n500,1.0\n600,2.0\n")
    with t.caplog.at_level(logging.WARNING):
        np.testing.assert_allclose(load_spectrum(str(short)).wavelength, [500.0, 600.0])
        np.testing.assert_allclose(load_spectrum(str(short), wavelength_unit="nm").wavelength, [5000.0, 6000.0])
    assert t.caplog.text == "" and is_flam_csv(short) and not is_flam_csv(t.tmp / "missing.csv")
    # A file of another format that states no unit is still warned about, without internal names, and what the
    # warning says to do ends it.
    other = t.tmp / "other.txt"
    other.write_text("lambda flux\n500 1.0\n600 2.0\n")
    (t.tmp / "binary.csv").write_bytes(b"\xff\xfe\x00")
    assert not is_flam_csv(other) and not is_flam_csv(t.tmp / "binary.csv")
    with t.caplog.at_level(logging.WARNING):
        assert load_spectrum(str(other)).metadata["wavelength_unit_source"] == "inferred"
    warning = t.caplog.text
    assert f"{other} declares no wavelength unit; assuming nanometer from its values." in warning
    assert "'# WavelengthUnit: Angstrom'" in warning and "wavelength_unit=" in warning
    assert "write_filter_header" not in warning and "sed_tools." not in warning.split("declares")[1]
    t.caplog.clear()
    other.write_text("# WavelengthUnit: Angstrom\nlambda flux\n500 1.0\n600 2.0\n")
    with t.caplog.at_level(logging.WARNING):
        np.testing.assert_allclose(load_spectrum(str(other)).wavelength, [500.0, 600.0])
    assert t.caplog.text == ""


@row
def a_band_with_no_weight_or_a_grid_of_one_wavelength(t):
    from sed_tools.photometry import FilterCurve, band_average_flux_lambda_from_arrays, band_sampling

    flat = np.ones(WL.size)
    with pytest.raises(ValueError, match="Filter transmission integrates to zero"):
        band_average_flux_lambda_from_arrays(WL, flat, np.zeros(WL.size))
    nothing = band_sampling(np.linspace(3000.0, 7000.0, 5), FilterCurve("z", WL, np.zeros(WL.size), {}))
    assert (nothing.inside, nothing.outside, nothing.coarse) == (0, 0.0, 0.0) and not nothing.sampled
    one = band_sampling(np.array([5000.0]), FilterCurve("g", WL, gauss(5000, 300), {}))
    assert (one.inside, one.outside, one.coarse) == (1, 1.0, 0.0) and not one.sampled
    assert one.describe() == "1 grid wavelength where it transmits, 100% of its weight beyond the grid"


# ======================================================================
# Edge cases of the final review (8 Dec 2026, R4-filters): loading, headers, combining, the label checker
# ======================================================================
def stairs(steps=20):
    """A curve of vertical steps, every wavelength twice: (wavelength in Å, transmission), in file order."""
    return np.repeat(np.arange(1, steps + 1) * 500.0, 2), np.arange(1.0, 2 * steps + 1) / (2 * steps)


@row
def a_repeated_wavelength_keeps_its_file_order(t):
    # numpy's default sort may swap the two samples of a vertical edge, differently from one machine to another.
    lam, tr = stairs()
    path = t.tmp / "stairs.dat"
    path.write_text("Wavelength,Transmission,WavelengthUnit=Angstrom\n" + "".join(f"{w},{v}\n" for w, v in zip(lam, tr)))
    curve = load_filter_curve(str(path))
    assert list(curve.wavelength) == list(lam) and list(curve.transmission) == list(tr)
    # Properties and display colours: as for the same steps a hair wide, which any sort leaves in order.
    apart = lam + np.tile([0.0, 1e-6], lam.size // 2)
    wide = filter_properties(apart, tr)
    for key, value in filter_properties(lam, tr).items():
        assert value == (wide[key] if wide[key] is None else pytest.approx(wide[key], rel=1e-8)), key
    from sed_tools.filters.display import _arrays

    assert [list(a) for a in _arrays(lam, tr)] == [list(lam), list(tr)]


@row
def header_values_keep_every_white_space_and_control_character(t):
    # A non-breaking space (as text copied from a web page has), a form feed, U+2028 and the like were written as
    # they are: the field was then two tokens or two lines for some reader, and one ending the value was lost.
    path = t.tmp / "c.dat"
    for c in " \f\v\x1c\x1f\x00\x7f\u0085  　":
        value = f"a{c}b %41{c}"
        write_filter_file(path, [1.0, 2.0], [1.0, 1.0], detector_type=PHOTON, source="user", extra={"Recipe": value})
        assert read_filter_header(path)["Recipe"] == value, repr(c)
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) == 3 and len(text.splitlines()[0].split()) == 1, repr(c)
        assert list(load_filter_curve(str(path), wavelength_unit="angstrom").wavelength) == [1.0, 2.0]


@row
def a_byte_order_mark_is_not_part_of_the_first_line(t):
    # A file starting with a byte-order mark and a sample: the sample was taken for a column row and lost.
    path = t.tmp / "bom.dat"
    path.write_bytes(b"\xef\xbb\xbf4000 0\n5000 1\n6000 0\n")
    assert list(load_filter_curve(str(path)).wavelength) == [4000.0, 5000.0, 6000.0]
    assert list(load_spectrum(str(path)).flux) == [0.0, 1.0, 0.0]
    assert list(fm._read_curve(path)[0]) == [4000.0, 5000.0, 6000.0]
    assert not has_column_row(path) and not released_mesa_reads(path)  # MESA discards line 1, here a sample
    assert write_filter_header(path, {"DetectorType": "photon"}) is False
    # With a column row, its metadata is read and written as for any file.
    path.write_bytes(b"\xef\xbb\xbfWavelength,Transmission,DetectorType=photon\n4000 0\n5000 1\n")
    assert has_column_row(path) and read_filter_header(path) == {"DetectorType": "photon"}
    assert write_filter_header(path, {"DetectorType": "energy"})
    assert read_filter_header(path) == {"DetectorType": "energy"} and released_mesa_reads(path)
    assert list(load_filter_curve(str(path)).wavelength) == [4000.0, 5000.0]


VEGA_PROPERTIES_STATING_NONE = {f"a_properties_file_that_states_no_vega_zero_point_{name}": text for name, text in {
    "empty_object": "{}", "list": "[]", "not_json": "{not json", "bands_a_list": '{"bands": []}',
    "band_a_number": '{"bands": {"f": 3}}', "zero_point_a_word": '{"bands": {"f": {"ZeroPointVega_flam": "bright"}}}',
    "another_band": '{"bands": {"g": {"ZeroPointVega_flam": 1e-9}}}', "not_text": b"\xff\xfe\x00",
}.items()}


def _vega_properties_stating_none(t, text):
    # A properties.json that is not NJM's, beside a user's curve, raised KeyError, TypeError or JSONDecodeError.
    from sed_tools.photometry import vega_zero_point

    path = three_samples(t.tmp / "f.dat")
    (t.tmp / "properties.json").write_bytes(text if isinstance(text, bytes) else text.encode())
    # The message names the argument of both routes: Python's and the command line's.
    with pytest.raises(ValueError, match=r"states no Vega zero point.*vega_spectrum= in Python.*--vega-sed on the "
                                         "command line"):
        vega_zero_point(load_filter_curve(str(path)))


@row
def combine_decides_clashes_on_the_band_name_mesa_uses(t):
    # MESA names a band after the text before the first dot: g.x.dat and g.y.dat are both its column "g".
    def bands(out):
        return sorted(p.name for p in out.glob("*.dat"))

    one = put(t.tmp / "A" / "One", {"g.x.dat": "Wavelength,Transmission\n1,1\n"})
    two = put(t.tmp / "B" / "Two", {"g.y.dat": "Wavelength,Transmission\n2,1\n"})
    for _ in range(2):  # run again, each curve finds its own earlier copy
        out = Filters.combine("Combined/G", one, two, filter_root=t.tmp)
        assert bands(out) == ["B_Two_gpy.dat", "g.x.dat"] and (out / "G").read_text().splitlines() == bands(out)
        assert (out / "B_Two_gpy.dat").read_text() == "Wavelength,Transmission\n2,1\n"
    with pytest.raises(FileExistsError, match="conflict while combining: g.y.dat"):
        Filters.combine("Combined/E", one, two, on_conflict="error", filter_root=t.tmp)
    out = Filters.combine("Combined/O", one, two, on_conflict="overwrite", filter_root=t.tmp)
    assert bands(out) == ["g.y.dat"] and (out / "O").read_text().splitlines() == ["g.y.dat"]
    # on_conflict is one of its three words, with or without a clash (0.6.0 checked this; the check was lost).
    with pytest.raises(ValueError, match="on_conflict must be one of: 'rename', 'overwrite', 'error'"):
        combine_filter_sets("Combined/W", [one], on_conflict="skip", filter_root=t.tmp)
    assert not (t.tmp / "Combined" / "W").exists()


@row
def label_check_reports_a_manifest_it_cannot_follow(t):
    # An unknown component key, a registered component that cannot be read and a manifest that is not JSON each
    # stopped the checker with a traceback; each is one reported problem, and the other folders are still checked.
    from sed_tools.filters import label_check

    def folder(name, manifest, files=None):
        directory = put(t.tmp / "tree" / "Fac" / name, {"g.dat": CURVE, "manifest.json": manifest, **(files or {})})
        write_filter_header(directory / "g.dat", {"DetectorType": "photon", "DetectorTypeSource": "svo",
                                                  "WavelengthUnit": "Angstrom"})
        return directory / "manifest.json"

    key = folder("Key", json.dumps({"components": {"lens": {"g": "components/lens/g.dat"}}}))
    bad = folder("Bad", json.dumps({"components": {"filter": {"g": "components/filter/g.dat"}}}))
    put(bad.parent / "components" / "filter", {"g.dat": "Wavelength,Transmission,WavelengthUnit=Angstrom\n5000,1\n4000,-1\n"})
    text = folder("Text", "{not json")
    shape = folder("Shape", json.dumps({"components": {"filter": 3}}))
    found = dict(label_check.problems(t.tmp / "tree"))
    assert set(found) == {key, bad.parent / "components/filter/g.dat", text, shape}, found
    assert found[key] == "component key 'lens': Unknown filter component: 'lens'"
    # Run 4 (O5): the line named the component file twice, the curve reader's message starting with it as well.
    component = bad.parent / "components/filter/g.dat"
    assert found[component] == "throughput needs increasing positive wavelengths and finite nonnegative values"
    assert found[text].startswith("cannot be read (") and found[shape].startswith("cannot be read (")
    assert label_check.main([str(t.tmp / "tree")]) == 1
    err = t.capsys.readouterr().err
    assert "4 problems in 4" in err and err.count(str(component)) == 1
    assert f"ERROR {component}: throughput needs increasing positive wavelengths" in err
    # The set check reports a manifest whose archived_bands is a number, as it does one that is not JSON.
    numbered = put(t.tmp / "Fac" / "Num", {"g.dat": CURVE, "Num": "g.dat\n", "manifest.json": '{"archived_bands": 3}'})
    assert [line.split(" cannot be read")[0] for line in set_problems(numbered)] == [str(numbered / "manifest.json")]


@row
def a_wavelength_of_zero_is_refused_in_words(t):
    # "negative dimensions are not allowed" from a division by zero; a conversion to photon counting wrote nan.
    from sed_tools.photometry import band_grid

    with pytest.raises(ValueError, match="wavelengths must be positive"):
        band_grid([0.0, 5000.0], [1.0, 1.0])
    path = t.tmp / "Fac" / "Cam" / "g.dat"
    path.parent.mkdir(parents=True)
    write_filter_file(path, [0.0, 4000.0, 5000.0], [0.0, 1.0, 1.0], detector_type=ENERGY, source="user",
                      wavelength_unit="Angstrom")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="wavelengths must be positive"):
        Filters.convert_detector_type(path, "photon")
    assert path.read_bytes() == before


@row
def a_spectrum_given_in_any_order_is_read_by_wavelength(t):
    # Arrays passed directly with wavelengths decreasing (a spectrum converted from frequency) or unsorted gave a
    # band flux of 0 and magnitude inf with no error; load_spectrum has always sorted a file's.
    from sed_tools.photometry import FilterCurve, band_average_flux_lambda, band_magnitude

    curve = FilterCurve("g", WL, gauss(5000, 300), {})
    wl = np.linspace(3000.0, 8000.0, 501)
    flux = 1e-9 * (wl / 5000.0) ** -2
    expected = band_average_flux_lambda(wl, flux, curve)
    shuffled = np.random.default_rng(1).permutation(wl.size)
    assert expected > 0
    for order in (slice(None, None, -1), shuffled):
        assert band_average_flux_lambda(wl[order], flux[order], curve) == pytest.approx(expected, rel=1e-12)
        assert band_magnitude(wl[order], flux[order], curve, "AB") == pytest.approx(band_magnitude(wl, flux, curve, "AB"))


@row
def a_curve_that_states_no_detector_type_is_read_as_photon_counting(t):
    # Up to 0.6.0 it was read as energy-counting, and MESA's colors module reads it as photon-counting, so the
    # two disagreed by up to about 0.06 mag on such a curve (stratus run 3, group M). Nill, 9 Dec 2026: photon.
    # A curve that states a type, whatever its source, is read as that type.
    from sed_tools.filters.compose import product_detector_type
    from sed_tools.photometry import band_magnitude

    samples = "".join(f"{w:.1f},{tr:.6f}\n" for w, tr in zip(WL, gauss(5000, 600) * (1 + (WL - 5000) / 4000)))
    folder = t.tmp / "Fac" / "Cam"
    folder.mkdir(parents=True)
    tags = {"untagged": "", "photon": "DetectorType=photon;DetectorTypeSource=user;",
            "energy": "DetectorType=energy;DetectorTypeSource=assumed;"}
    curves, records = {}, {}
    for name, tag in tags.items():
        (folder / f"{name}.dat").write_text(f"Wavelength,Transmission,{tag}WavelengthUnit=Angstrom\n{samples}")
        curves[name] = load_filter_curve(str(folder / f"{name}.dat"))
        records[name] = fp.properties_record(folder / f"{name}.dat")
    assert [curves[name].detector_type for name in tags] == [PHOTON, PHOTON, ENERGY]
    assert curves["untagged"].metadata["detectortypesource"] == SOURCE_ASSUMED
    assert (folder / "untagged.dat").read_text().splitlines()[0] == "Wavelength,Transmission,WavelengthUnit=Angstrom"
    wl = np.linspace(3000.0, 8000.0, 501)
    flux = 1e-9 * (wl / 5000.0) ** -4
    for system in ("AB", "ST"):
        untagged, photon, energy = (band_magnitude(wl, flux, curves[name], system) for name in tags)
        assert untagged == photon and untagged[1] != pytest.approx(energy[1], abs=1e-3), system
    # the properties NJM's properties.json would give it, and their label
    shared = {key: value for key, value in records["photon"].items() if key != "DetectorTypeSource"}
    assert {key: value for key, value in records["untagged"].items() if key != "DetectorTypeSource"} == shared
    assert (records["untagged"]["DetectorType"], records["untagged"]["DetectorTypeSource"]) == (PHOTON, "assumed")
    assert records["energy"]["DetectorType"] == ENERGY
    assert records["energy"]["WavelengthPivot"] != shared["WavelengthPivot"]
    # an instrument whose bands state none is described and composed as photon-counting; SVO's record with no
    # type is given to the manifest as an empty DetectorType with the source "assumed" (FilterLibrary)
    for headers in ({"g": {}}, {"g": {"DetectorType": "", "DetectorTypeSource": "assumed"}}):
        manifest = InstrumentManifest.from_headers("Fac", "Cam", headers)
        assert manifest.describe()["detector_type"] == PHOTON == product_detector_type((FILTER,), manifest)
    stated = InstrumentManifest.from_headers("Fac", "Cam", {"g": {"DetectorType": "energy",
                                                                  "DetectorTypeSource": "assumed"}})
    assert stated.describe()["detector_type"] == ENERGY == product_detector_type((FILTER,), stated)


@row
def a_curve_given_to_python_without_a_detector_type_is_photon_counting(t):
    # One rule for a curve with no type stated, a file's or Python's (Nill, 9 Dec 2026): these defaults were energy.
    import inspect

    from sed_tools import photometry
    from sed_tools.photometry import FilterCurve, band_magnitude

    tr = gauss(5000, 600) * (1 + (WL - 5000) / 4000)
    for function in (photometry.band_average_flux_lambda_from_arrays, photometry.pivot_wavelength,
                     photometry.band_share, filter_properties):
        assert inspect.signature(function).parameters["detector_type"].default == PHOTON, function.__name__
    plain, photon, energy = (FilterCurve("g", WL, tr, {}, **given)
                             for given in ({}, {"detector_type": PHOTON}, {"detector_type": ENERGY}))
    assert plain.detector_type == PHOTON
    wl = np.linspace(3000.0, 8000.0, 501)
    flux = 1e-9 * (wl / 5000.0) ** -4
    assert band_magnitude(wl, flux, plain, "AB") == band_magnitude(wl, flux, photon, "AB")
    as_energy = band_magnitude(wl, flux, energy, "AB")[1]
    assert band_magnitude(wl, flux, plain, "AB")[1] != pytest.approx(as_energy, abs=1e-3)
    assert photometry.pivot_wavelength(WL, tr) == photometry.pivot_wavelength(WL, tr, PHOTON)
    assert photometry.pivot_wavelength(WL, tr) != pytest.approx(photometry.pivot_wavelength(WL, tr, ENERGY), abs=1.0)
    red = lambda x: x > 5000  # noqa: E731
    assert photometry.band_share(WL, tr, red) == photometry.band_share(WL, tr, red, PHOTON)
    assert filter_properties(WL, tr) == filter_properties(WL, tr, PHOTON) != filter_properties(WL, tr, ENERGY)
    grid, on_grid = photometry.band_grid(WL, tr, wl)
    spectrum = np.interp(grid, wl, flux)
    assert (photometry.band_average_flux_lambda_from_arrays(grid, spectrum, on_grid)
            == photometry.band_average_flux_lambda_from_arrays(grid, spectrum, on_grid, PHOTON))
