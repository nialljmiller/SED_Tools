"""Server tooling: info.json from archived SVO records, NJM provenance and resolved references."""

import hashlib
import json

from filter_info.compose import InfoSources, _name_forms, compose_info, match_svo
from filter_info.references import canonical, link_duplicates, reference_keys
from filter_info.svo_archive import build, curve_digest, decode, parse_browse, parse_votable

CURVE = [(5000.0, 0.0), (6000.0, 1.0), (7000.0, 0.0)]
VOTABLE = """<VOTABLE><RESOURCE><TABLE>
<PARAM name="FilterProfileService" value="ivo://svo/fps"/>
<PARAM name="filterID" value="Test/Cam.R"/>
<PARAM name="Description" value="Test R"/>
<PARAM name="PhotSystem" value="Test"/>
<PARAM name="DetectorType" value="1"/>
<PARAM name="Band" value="R"/>
<PARAM name="ProfileReference" value="http://example.org/cam.html"/>
<PARAM name="CalibrationReference" value="http://adsabs.harvard.edu/abs/2003AJ....126.1090C"/>
<PARAM name="Description" value="repeated"/>
<PARAM name="WavelengthPivot" value="6000" unit="Angstrom"/>
<PARAM name="MagSys" value="Vega"/>
<DATA><TABLEDATA>
<TR><TD>5000</TD><TD>0</TD></TR>
<TR><TD>6000</TD><TD>1</TD></TR>
<TR><TD>7000</TD><TD>0</TD></TR>
</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>
"""
TIP = ("Tip('&lt;b&gt;{name}&lt;/b&gt;&lt;br&gt;&lt;table&gt;&lt;td class=helptd&gt;{desc}&lt;/td&gt;&lt;/table&gt;"
       "&lt;ul&gt;&lt;li&gt;&lt;a href=&quot;{url}&quot;&gt;{label}&lt;/a&gt;&lt;/ul&gt;',WIDTH,400)")
BROWSE = f"""<html><body>
<a href="javascript:{TIP.format(name='Test', desc='A test facility.', url='http://example.org', label='Home')}">Test</a>
<a href="javascript:{TIP.format(name='Test/Cam', desc='The test camera.', url='http://example.org/cam', label='Cam')}">Cam</a>
<table><tr><td nowrap>Filter ID <a href="#">(?)</a> :</b></td><td>Test/Cam.R</td></tr>
<tr><td>Description <a href="#">(?)</a> :</td><td>Test R</td></tr>
<tr><td>Phot.System <a href="#">(?)</a> :</td><td>Test</td></tr>
<tr><td>Detector Type <a href="#">(?)</a> :</td><td>Energy counter</td></tr>
<tr><td>Comments <a href="#">(?)</a> :</td><td>------</td></tr></table>
<table><tr><td>Property</td><td>Calculated</td><td>Specified</td><td>Unit</td></tr>
<tr><td>&lambda;<sub>ref</sub> <a href="#">(?)</a> :</td><td>6001.5</td><td>6000</td><td>(Angstrom)</td></tr>
<tr><td>F<sub>sun</sub> <a href="#">(?)</a> :</td><td>45.89</td><td>-------</td><td>(erg/cm2/s/A)</td></tr></table>
<table><tr><td>Transmission components: Filter + QE<p>Reference for filter response:
<a href="http://example.org/cam.html">Camera page</a><p>Reference for calibration:
<a href="http://adsabs.harvard.edu/abs/2003AJ....126.1090C">Cohen 2003</a></td></tr></table>
<b>Vega System</b><table><tr><td>Property</td><td>Specified</td><td>Calculated</td><td>Unit</td></tr>
<tr><td>Zero Point <a href="#">(?)</a> :</td><td>3.1e-09</td><td>3.0e-09</td><td>(erg/cm2/s/A)</td></tr>
<tr><td></td><td>3600</td><td>3590</td><td>(Jy)</td></tr>
<tr><td>ZP Type <a href="#">(?)</a> :</td><td>Pogson</td></tr>
<tr><td>PhotCal ID <a href="#">(?)</a> :</td><td>Test/Cam.R/Vega</td></tr></table>
Filter added: 2010-04-17 05:58:55 Last update: 2021-07-27 18:33:54
we would appreciate if you could include the following acknowledgement in your publication:
Thanks, SVO. and we would appreciate if you could include the following references:
https://ui.adsabs.harvard.edu/abs/2012ivoa.rept.1015R/abstract
</body></html>"""


def _curve_text(header_field):
    return f"Wavelength,Transmission,{header_field}\n" + "".join(f"{w},{t}\n" for w, t in CURVE)


def test_votable_keeps_first_repeated_param_and_samples():
    record = parse_votable(VOTABLE)
    assert record["params"]["Description"] == "Test R"
    assert record["params"]["DetectorType"] == "1"
    assert record["samples"] == CURVE
    assert parse_votable("<VOTABLE/>") is None


def test_browse_page_fields_references_values_and_descriptions():
    page = parse_browse(BROWSE)
    assert page["fields"]["filterID"] == "Test/Cam.R"
    assert page["fields"]["DetectorType"] == "Energy counter"
    assert page["fields"]["Comments"] == ""
    assert page["fields"]["components"] == "Filter + QE"
    assert (page["fields"]["added"], page["fields"]["updated"]) == ("2010-04-17 05:58:55", "2021-07-27 18:33:54")
    assert page["references"]["CalibrationReference"] == {
        "url": "http://adsabs.harvard.edu/abs/2003AJ....126.1090C", "label": "Cohen 2003"}
    assert page["specified"] == {"WavelengthRef": 6000.0}
    assert page["calculated"] == {"WavelengthRef": 6001.5, "Fsun": 45.89}
    assert page["zero_points"]["Vega"]["specified"] == {"erg/cm2/s/A": 3.1e-09, "Jy": 3600.0}
    assert page["facility"]["description"] == "A test facility."
    assert page["instrument"]["links"] == [{"url": "http://example.org/cam", "label": "Cam"}]
    assert page["service"] == {"acknowledgement": "Thanks, SVO.", "references": ["2012ivoa.rept.1015R"]}
    assert parse_browse("<html>Redirecting...</html>") is None


def test_reference_keys_normalise_ads_doi_arxiv_and_urls():
    assert reference_keys(
        "https://arxiv.org/e-print/1802.00879v2 (Table 2) | https://ui.adsabs.harvard.edu/abs/2018PASP..130f4505T"
    ) == ["arxiv:1802.00879", "bibcode:2018PASP..130f4505T"]
    assert reference_keys("https://ui.adsabs.harvard.edu/abs/2021A%26A...649A...3R/abstract") == [
        "bibcode:2021A&A...649A...3R"]
    assert reference_keys("see doi:10.1086/376474. and http://example.org/a.html,") == [
        "doi:10.1086/376474", "url:http://example.org/a.html"]


def test_duplicate_works_point_at_the_bibcode_entry():
    cache = {"arxiv:1802.00879": {"doi": "10.1088/x"}, "bibcode:2018PASP..130f4505T": {"doi": "10.1088/x"}}
    link_duplicates(cache)
    assert canonical("arxiv:1802.00879", cache) == "bibcode:2018PASP..130f4505T"


def test_band_name_forms():
    assert "ib200" in _name_forms("IB_2p00") and "ib200" in _name_forms("IB_2.00")
    assert "h" in _name_forms("H_CONICA")
    assert "lp" in _name_forms("L_prime")


def _archive(tmp_path):
    raw = tmp_path / "harvest" / "raw"
    raw.mkdir(parents=True)
    rows = []
    for kind, text, ext in (("fps_votable", VOTABLE, "xml"), ("fps_browse", BROWSE, "html")):
        path = raw / f"Test_Cam.R__{kind}.{ext}"
        path.write_text(text)
        rows.append({"id": "Test/Cam.R", "kind": kind, "capture_timestamp": "20250101000000",
                     "original_url": f"http://svo2/{kind}", "status": "ok", "file": f"raw/{path.name}",
                     "sha256": hashlib.sha256(text.encode()).hexdigest()})
    rows.append({**rows[0], "capture_timestamp": "20240101000000", "sha256": "0" * 64})  # corrupt copy
    manifest = tmp_path / "harvest" / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    svo_dir = tmp_path / "svo"
    assert build(svo_dir, [manifest]) == 1
    return svo_dir


def test_info_json_from_svo_archive_provenance_and_references(tmp_path):
    svo_dir = _archive(tmp_path)
    record = json.loads((svo_dir / "Test.json").read_text())["Test/Cam.R"]
    assert len(record["votable"]) == 1 and record["votable"][0]["record"]["curve_sha256"] == curve_digest(CURVE)
    assert json.loads((svo_dir / "_service.json").read_text())["acknowledgement"] == "Thanks, SVO."

    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    curve = inst / "R.dat"
    curve.write_text(_curve_text("FilterID=Test/Cam.R;DetectorType=energy;DetectorTypeSource=svo;"
                                 "Sources=https://example.org/r.dat"))
    references = {"bibcode:2003AJ....126.1090C": {"short": "Cohen et al. 2003", "doi": "10.1086/376474"},
                  "bibcode:2012ivoa.rept.1015R": {"short": "Rodrigo et al. 2012"}}
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=tmp_path / "curated", references=references)
    info = compose_info(sources, inst, [curve], {"R": {"WavelengthPivot": 6000.0}})

    band = info["bands"]["R"]
    assert band["Description"] == "Test R" and band["MagSys"] == "Vega"
    assert band["CalibrationReference"] == [{"ref": "bibcode:2003AJ....126.1090C", "label": "Cohen 2003"}]
    assert band["specified"]["ZeroPoint"]["Vega"]["Jy"] == 3600.0
    assert band["svo"]["curve"] == "identical" and band["svo"]["matched_by"] == "FilterID"
    # The header row stays authoritative; SVO's disagreement is only reported.
    assert band["svo"]["DetectorType"] == "photon" and "DetectorType_note" in band["svo"]
    assert band["curve"]["DetectorType"] == "energy"
    assert band["curve"]["sources"] == ["url:https://example.org/r.dat"]
    assert info["description"] == "The test camera." and info["facility_description"] == "A test facility."
    assert info["acknowledgements"][0]["references"] == ["bibcode:2012ivoa.rept.1015R"]
    # Data-file URLs are curve provenance, not citations; URLs never need resolving.
    assert "url:https://example.org/r.dat" not in band["references"]
    assert info["acknowledgements"][0]["applies_to"] == "curves and metadata"
    assert set(info["bibliography"]) == set(info["references"])
    assert info["bibliography"]["url:http://example.org/cam.html"] == {
        "type": "web", "url": "http://example.org/cam.html", "short": "Camera page"}
    assert sources.unresolved == set()


def test_name_match_needs_agreeing_pivot_and_a_single_candidate(tmp_path):
    svo_dir = _archive(tmp_path)
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=tmp_path / "curated", references={})
    header = {}
    assert match_svo(sources, "Test", "Cam", "R_wide", header, None, 6010.0)[2] == "band name and pivot"
    assert match_svo(sources, "Test", "Cam", "R_wide", header, None, 6300.0)[0] is None
    assert match_svo(sources, "Test", "Cam", "R_wide", header, None, None)[0] is None


def test_original_curves_acknowledge_svo_for_metadata_only(tmp_path):
    svo_dir = _archive(tmp_path)
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    curve = inst / "R.dat"
    curve.write_text("Wavelength,Transmission,FilterID=Test/Cam.R;ComponentsSource=original\n5000,0\n6000,0.9\n7000,0\n")
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=tmp_path / "curated", references={})
    info = compose_info(sources, inst, [curve], {"R": {"WavelengthPivot": 6000.0}})
    assert info["bands"]["R"]["svo"]["curve"] == "differs"
    assert info["acknowledgements"][0]["applies_to"] == "metadata"
    assert "bibcode:2012ivoa.rept.1015R" not in info["references"]
    assert "bibcode:2012ivoa.rept.1015R" in info["bibliography"]


def test_captures_decode_by_their_declared_charset():
    page = '<meta http-equiv="Content-Type" content="text/html; charset=ISO-8859-1">Ma\u00edz Apell\u00e1niz'
    assert decode(page.encode("latin-1")).endswith("Maíz Apellániz")
    assert decode("Maíz".encode()) == "Maíz"


def test_tidy_removes_crossref_html():
    from filter_info.references import tidy
    entry = tidy({"journal": "A&amp;A", "title": "The <i>Gaia</i> passbands",
                  "bibtex": "@article{x, title={<i>Planck</i> results}, journal={Astronomy &amp; Astrophysics}}"})
    assert entry["journal"] == "A&A" and entry["title"] == "The Gaia passbands"
    assert entry["bibtex"] == r"@article{x, title={\textit{Planck} results}, journal={Astronomy \& Astrophysics}}"


def test_curated_acknowledgements_and_licence_come_through(tmp_path):
    svo_dir = _archive(tmp_path)
    curated = tmp_path / "curated"
    curated.mkdir()
    (curated / "Test__Cam.json").write_text(json.dumps({
        "acknowledgements": [{"for": "Test Survey", "text": "This publication makes use of data from Test.",
                              "url": "https://example.org/ack", "references": ["bibcode:2003AJ....126.1090C"]}],
        "licence": {"redistribution": "attribution", "terms": "Free with credit", "url": "https://example.org/terms"}}))
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    curve = inst / "R.dat"
    curve.write_text(_curve_text("FilterID=Test/Cam.R;ComponentsSource=svo"))
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=curated, references={})
    info = compose_info(sources, inst, [curve], {"R": {"WavelengthPivot": 6000.0}})
    assert [a["for"] for a in info["acknowledgements"]] == ["Test Survey", "SVO Filter Profile Service"]
    assert info["acknowledgements"][0]["url"] == "https://example.org/ack"
    assert info["licence"]["redistribution"] == "attribution"
    assert "bibcode:2003AJ....126.1090C" in info["references"]


def test_curated_star_band_fields_apply_to_every_band(tmp_path):
    svo_dir = _archive(tmp_path)
    curated = tmp_path / "curated"
    curated.mkdir()
    (curated / "Test__Cam.json").write_text(json.dumps({"bands": {
        "*": {"references": ["bibcode:2003AJ....126.1090C"], "PhotSystem": "Test"},
        "R": {"PhotSystem": "Test R"}}}))
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    curves = []
    for band in ("R", "I"):
        curve = inst / f"{band}.dat"
        curve.write_text(_curve_text(f"FilterID=Test/Cam.{band};ComponentsSource=original"))
        curves.append(curve)
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=curated, references={})
    info = compose_info(sources, inst, curves, {"R": {"WavelengthPivot": 6000.0}, "I": {"WavelengthPivot": 8000.0}})
    assert "*" not in info["bands"]
    assert info["bands"]["R"]["PhotSystem"] == "Test R"
    assert info["bands"]["I"]["PhotSystem"] == "Test"
    assert "bibcode:2003AJ....126.1090C" in info["bands"]["I"]["references"]


def test_curated_band_can_repoint_or_clear_the_svo_match_and_its_note(tmp_path):
    svo_dir = _archive(tmp_path)
    curated = tmp_path / "curated"
    curated.mkdir()
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    (inst / "R.dat").write_text(_curve_text("FilterID=Test/Cam.R;DetectorType=energy;DetectorTypeSource=original"))
    (inst / "V.dat").write_text(_curve_text("FilterID=Test/Cam.V;DetectorType=photon;DetectorTypeSource=original"))
    (curated / "Test__Cam.json").write_text(json.dumps({"bands": {
        "R": {"DetectorType_note": "SVO split this band into R and R_fil; NJM's R is the full curve."},
        "V": {"svo_filterID": "Test/Cam.R"}}}))
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=curated, references={})
    props = {"R": {"WavelengthPivot": 6000.0}, "V": {"WavelengthPivot": 6000.0}}
    info = compose_info(sources, inst, sorted(inst.glob("*.dat")), props)
    assert info["bands"]["R"]["svo"]["DetectorType_note"].startswith("SVO split")
    assert "DetectorType_note" not in info["bands"]["R"]  # override consumed, not copied
    assert info["bands"]["V"]["svo"]["matched_by"] == "curated"
    (curated / "Test__Cam.json").write_text(json.dumps({"bands": {"R": {"svo_filterID": None, "DetectorType_note": ""}}}))
    info = compose_info(sources, inst, sorted(inst.glob("*.dat")), props)
    assert "svo" not in info["bands"]["R"] and "R" in info["svo_unmatched"]


def test_single_letter_bands_match_svo_with_their_case(tmp_path):
    svo_dir = _archive(tmp_path)
    sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=tmp_path / "curated", references={})
    assert match_svo(sources, "Test", "Cam", "R", {}, None, 6000.0)[2] == "band name and pivot"
    assert match_svo(sources, "Test", "Cam", "r", {}, None, 6000.0)[0] is None


def test_manifest_sources_apply_only_to_the_bands_they_cover():
    from filter_info.compose import _manifest_sources
    manifest = {"components": {"filter": {"Y": "c/Y.dat"}, "qe": {"*": "c/qe.dat"}},
                "published_bands": {"Y": "filter+qe"},
                "sources": {"filter": "ESA filter", "qe": "ESA QE", "filter:Red": "red only",
                            "published": "ESA totals", "atmosphere": "site"}}
    assert _manifest_sources(manifest, "Y") == ["ESA filter", "ESA QE", "ESA totals", "site"]
    assert _manifest_sources(manifest, "Y_svo") == ["ESA QE", "site"]
    assert _manifest_sources(manifest, "Red") == ["ESA QE", "red only", "site"]


def test_check_manifests_names_bands_outside_the_index_file(tmp_path, capsys, monkeypatch):
    from filter_info.check_manifests import main
    inst = tmp_path / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    (inst / "Cam").write_text("R.dat\nV.dat\n")
    (inst / "manifest.json").write_text(json.dumps({"bands": ["R", "R_old", "V"]}))
    assert main(["check_manifests", str(tmp_path)]) == 1  # no curves at all
    assert "Test/Cam/manifest.json declares 3 band(s) of a folder with no curves" in capsys.readouterr().err
    for band in ("R", "V", "R_old"):
        (inst / f"{band}.dat").write_text(f"Wavelength,Transmission,FilterID=Test/Cam.{band}\n5000,1\n")
    (inst / "manifest.json").write_text(json.dumps({"facility": "Test", "instrument": "Cam",
                                                    "bands": ["R", "R_old", "V"]}))
    assert main(["check_manifests", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "Test/Cam/manifest.json declares R_old, which its index does not list" in err and "V," not in err
    (inst / "manifest.json").write_text(json.dumps({"facility": "Test", "instrument": "Cam", "bands": ["R", "V"],
                                                    "archived_bands": {"R_old": {}}}))
    assert main(["check_manifests", str(tmp_path)]) == 0
    # A provenance svo_id with no archived SVO record, which compose.py ignores, is reported (C, 28 Dec 2026)
    from filter_info import check_manifests
    monkeypatch.setattr(check_manifests, "ROOT", tmp_path)
    monkeypatch.setenv("SED_SVO_RECORDS", str(_archive(tmp_path)))
    (tmp_path / "filter_expansion" / "provenance").mkdir(parents=True)
    (tmp_path / "filter_expansion" / "provenance" / "Test__Cam.json").write_text(json.dumps(
        {"bands": {"R": {"svo_id": "Test/Cam.R"}, "V": {"svo_id": "Test/Cam.V"}}}))
    assert main(["check_manifests", str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert "WARNING " in err and "Test__Cam.json: V svo_id Test/Cam.V has no record in NJM's SVO archive" in err
    assert "R svo_id" not in err
    # One release in another's folder: GAIA/GAIA held GAIA/Gaia2m's Gbp_bright (svo_instruments.json claims)
    gaia2m = tmp_path / "filters" / "GAIA" / "Gaia2m"
    gaia2m.mkdir(parents=True)
    (gaia2m / "Gbp_bright.dat").write_text("Wavelength,Transmission,FilterID=GAIA/Gaia2m.Gbp_bright\n5000,1\n")
    (gaia2m / "Gaia2m").write_text("Gbp_bright.dat\n")
    gaia = tmp_path / "filters" / "GAIA" / "GAIA"
    gaia.mkdir()
    (gaia / "Gbp_bright.dat").write_text((gaia2m / "Gbp_bright.dat").read_text())
    (gaia / "GAIA").write_text("Gbp_bright.dat\n")
    assert main(["check_manifests", str(tmp_path)]) == 1
    assert "GAIA/GAIA/Gbp_bright.dat is GAIA/Gaia2m.Gbp_bright, a curve of GAIA/Gaia2m" in capsys.readouterr().err


def test_curated_short_description_stays_out_of_info_json(tmp_path):
    svo_dir = _archive(tmp_path)
    curated = tmp_path / "curated"
    curated.mkdir()
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    curve = inst / "R.dat"
    curve.write_text(_curve_text("FilterID=Test/Cam.R"))
    infos = []
    for extra in ({}, {"short_description": "Test camera R band"}):
        (curated / "Test__Cam.json").write_text(json.dumps({"description": "The camera.", **extra}))
        sources = InfoSources(tmp_path, svo_dir=svo_dir, curated_dir=curated, references={})
        infos.append(compose_info(sources, inst, [curve], {"R": {"WavelengthPivot": 6000.0}}))
    assert infos[0] == infos[1]


def test_index_picker_fields_are_absent_until_assessed(tmp_path):
    from generate_index import picker_fields
    (tmp_path / "Test__Cam.json").write_text(json.dumps({"short_description": "Test camera filters"}))
    assert picker_fields(tmp_path, {"Test/Cam": ["Test/Cam2"]}, "Test", "Cam") == {
        "description": "Test camera filters", "svo_instruments": ["Test/Cam2"]}
    assert picker_fields(tmp_path, {"Test/Cam": []}, "Test", "Cam")["svo_instruments"] == []
    assert picker_fields(tmp_path, {}, "Test", "Other") == {}


def _svo_votable(filter_id, detector, samples):
    rows = "".join(f"<TR><TD>{w}</TD><TD>{t}</TD></TR>\n" for w, t in samples)
    return (f'<VOTABLE><PARAM name="filterID" value="{filter_id}"/><PARAM name="DetectorType" value="{detector}"/>'
            f"<DATA><TABLEDATA>\n{rows}</TABLEDATA></DATA></VOTABLE>")


def test_svo_curve_multiplied_by_lambda_is_the_same_curve(tmp_path):
    from filter_info.svo_instruments import same_curve
    photon = [(w, max(0.0, 1 - abs(w - 6000) / 800)) for w in range(5000, 7001, 50)]
    njm = tmp_path / "G.dat"
    njm.write_text("Wavelength,Transmission,DetectorType=photon\n" + "".join(f"{w},{t}\n" for w, t in photon))
    peak = max(w * t for w, t in photon)
    energy = tmp_path / "svo_energy.xml"
    energy.write_text(_svo_votable("Test/Cam.G", "0", [(w, w * t / peak) for w, t in photon]))
    assert same_curve(njm, energy)["same"] and same_curve(njm, energy)["compared"] == "as photon response"
    shifted = tmp_path / "svo_shifted.xml"
    shifted.write_text(_svo_votable("Test/Cam.G", "1", [(w + 100, t) for w, t in photon]))
    assert not same_curve(njm, shifted)["same"]


def test_svo_group_is_held_only_when_one_instrument_holds_every_id():
    from filter_info.svo_instruments import group_status
    same = {"same": True}
    instruments = {"Test/Cam": [], "Test/Cam2": []}
    held = {"Test/Cam.R": {"njm": {"Test/Cam/R": same}}, "Test/Cam.V": {"njm": {"Test/Cam/V": same}}}
    assert group_status(held, instruments) == ("held", ["Test/Cam"], 2)
    split = {"Test/Cam.R": {"njm": {"Test/Cam/R": same}}, "Test/Cam.V": {"njm": {"Test/Cam2/V": same}}}
    assert group_status(split, instruments) == ("split", [], 2)
    partial = {"Test/Cam.R": {"njm": {"Test/Cam/R": same}}, "Test/Cam.V": {"njm": {"Test/Cam/V": {"same": False}}}}
    assert group_status(partial, instruments) == ("partial", [], 1)


def test_curve_search_finds_unlinked_ids_but_not_twins(tmp_path):
    from filter_info.svo_instruments import assess_group, group_status
    curve = [(w, max(0.0, 1 - abs(w - 6000) / 800)) for w in range(5000, 7001, 50)]
    inst = tmp_path / "Test" / "Cam"
    inst.mkdir(parents=True)
    for band in ("L1", "70"):
        (inst / f"{band}.dat").write_text("Wavelength,Transmission\n" + "".join(f"{w},{t}\n" for w, t in curve))
    votables = {}
    for filter_id in ("Test/Cam.L1", "Test/Cam.R1", "Test/Cam.070GHz"):
        path = tmp_path / f"{filter_id.replace('/', '_')}.xml"
        path.write_text(_svo_votable(filter_id, "0", curve))
        votables[filter_id] = ("20261027000000", path)
    found = {"Test/Cam.L1": {"Test/Cam/L1": "FilterID"}}
    bands = assess_group(tmp_path, ["Test/Cam.L1", "Test/Cam.070GHz"], votables, found, lambda *pair: True)
    assert bands["Test/Cam.070GHz"]["njm"]["Test/Cam/70"]["how"] == "curve search"
    assert group_status(bands, {"Test/Cam": []})[0] == "held"
    # R1 has the same curve as L1, but every NJM band with that curve is already taken: one band, one ID.
    bands = assess_group(tmp_path, ["Test/Cam.L1", "Test/Cam.R1", "Test/Cam.070GHz"], votables, found,
                         lambda *pair: True)
    held = [f for f, entry in bands.items() if any(e["same"] for e in entry["njm"].values())]
    assert len(held) == 2 and group_status(bands, {"Test/Cam": []})[0] == "partial"


def test_claims_never_take_a_copy_as_evidence_that_it_belongs(tmp_path):
    from filter_info.svo_instruments import claims
    shapes = {"B": 4400, "074": 5000, "075": 5500, "R": 6500}
    votables, groups = {}, {"NOT/ALFOSC": {"NOT/ALFOSC.B"}, "NOT/NOT": {"NOT/NOT.074", "NOT/NOT.075"},
                            "Fac/Cam": {"Fac/Cam.R"}}

    def samples(band):
        return [(w, max(0.0, 1 - abs(w - shapes[band]) / 300)) for w in range(shapes[band] - 400, shapes[band] + 401, 20)]

    for group, ids in groups.items():
        for filter_id in ids:
            path = tmp_path / f"{filter_id.replace('/', '_')}.xml"
            path.write_text(_svo_votable(filter_id, "1", samples(filter_id.rsplit(".", 1)[1])))
            votables[filter_id] = ("20261027000000", path)

    def curve(folder, name, filter_id, sources=None):
        folder.mkdir(parents=True, exist_ok=True)
        extra = f";Sources={sources}" if sources else ""
        (folder / f"{name}.dat").write_text(f"Wavelength,Transmission,FilterID={filter_id};DetectorType=photon{extra}\n"
                                            + "".join(f"{w},{t}\n" for w, t in samples(filter_id.rsplit('.', 1)[1])))

    filters = tmp_path / "filters"
    alfosc, other = filters / "NOT" / "ALFOSC", filters / "Fac" / "Other"
    curve(alfosc, "B", "NOT/ALFOSC.B")
    curve(alfosc, "074", "NOT/NOT.074")   # the ingests' copies of SVO's NOT filter list
    curve(alfosc, "075", "NOT/NOT.075")
    curve(other, "R", "Fac/Cam.R")        # a folder of nothing but one source's copies is that source
    assert claims(filters, groups, votables) == {"NOT/ALFOSC": ["NOT/ALFOSC"], "Fac/Other": ["Fac/Cam"]}
    curve(alfosc, "V", "NOT/NOT.075", "https://www.not.iac.es/instruments/filters/")  # the publisher's own scans
    curve(alfosc, "U", "NOT/NOT.074", "https://www.not.iac.es/instruments/filters/")
    assert claims(filters, groups, votables)["NOT/ALFOSC"] == ["NOT/ALFOSC", "NOT/NOT"]


def test_labels_follow_the_type_svo_states_where_their_own_is_only_assumed(tmp_path, monkeypatch, capsys):
    """filter_info.svo_detector_types (Niall, 21 Dec 2026): a served label SED_Tools would replace with SVO's stated
    type fails check_manifests, archived bands included, and apply relabels it with its manifest entry; an
    original-source curve's assumption and an owner's type stand, and an SVO label SVO has since changed is reported."""
    from filter_info import svo_detector_types
    from filter_info.check_manifests import main
    from sed_tools.filters.curve_metadata import read_filter_header
    store = tmp_path / "svo_detector_types.json"
    store.write_text(json.dumps({"retrieved": "2026-12-21T00:00:00+00:00", "source": "test", "filters": {
        f"Test/Cam.{band}": ["energy", "Angstrom"] for band in ("R", "G", "B", "V", "I")}}))
    monkeypatch.setattr(svo_detector_types, "STORE", store)
    monkeypatch.setattr(svo_detector_types, "PROVENANCE", tmp_path / "filter_expansion" / "provenance")
    (tmp_path / "filter_expansion" / "provenance").mkdir(parents=True)
    prov = tmp_path / "filter_expansion" / "provenance" / "Test__Cam.json"  # keeps its layout and its notes
    prov.write_text(json.dumps({"facility": "Test", "bands": {"R": {"cleaning": "2 negative samples set to 0"}}},
                               indent=2) + "\n")
    inst = tmp_path / "data" / "filters" / "Test" / "Cam"
    inst.mkdir(parents=True)
    labels = {"R": ("photon", "assumed", "svo"), "G": ("photon", "assumed", "original"),
              "B": ("photon", "original", "original"), "V": ("photon", "svo", "svo"), "I_old": ("energy", "assumed", "svo")}
    for peak, (band, (detector, source, components)) in enumerate(labels.items()):
        (inst / f"{band}.dat").write_text(
            f"Wavelength,Transmission,FilterID=Test/Cam.{band.removesuffix('_old')};DetectorType={detector};"
            f"DetectorTypeSource={source};WavelengthUnit=Angstrom;Components=filter;ComponentsSource={components};"
            f"Sources=https://example.org/cam\n"
            f"5000,0\n{6000 + 100 * peak},1\n8000,0\n")
    bands = ["B", "G", "R", "V"]
    (inst / "Cam").write_text("".join(f"{band}.dat\n" for band in bands))
    (inst / "manifest.json").write_text(json.dumps({
        "bands": bands, "detector_type": "photon", "detector_types": {b: "photon" for b in bands},
        "detector_type_sources": {b: labels[b][1] for b in bands}, "facility": "Test", "instrument": "Cam",
        "published_bands": {b: "filter" for b in bands},
        "archived_bands": {"I_old": {"detector_type": "energy", "detector_type_source": "assumed", "published": "filter"}},
    }, indent=2) + "\n")
    assert main(["check_manifests", str(tmp_path / "data")]) == 1
    err = capsys.readouterr().err
    assert "Cam/R.dat: DetectorType photon (assumed) but SED_Tools labels it energy (svo)" in err
    assert "Cam/I_old.dat: DetectorType energy (assumed) but SED_Tools labels it energy (svo)" in err
    assert "WARNING " in err and "Cam/V.dat: DetectorType photon (svo), but SVO's list now states energy" in err
    assert "Cam/G.dat: DetectorType" not in err and "Cam/B.dat: DetectorType" not in err
    assert svo_detector_types.apply(tmp_path / "data", tmp_path / "backup") == 0
    assert {b: read_filter_header(inst / f"{b}.dat")["DetectorType"] for b in labels} == {
        "R": "energy", "G": "photon", "B": "photon", "V": "photon", "I_old": "energy"}
    manifest = json.loads((inst / "manifest.json").read_text())
    assert (manifest["detector_types"]["R"], manifest["detector_type_sources"]["R"]) == ("energy", "svo")
    assert manifest["archived_bands"]["I_old"]["detector_type_source"] == "svo"
    assert "DetectorTypeSource=assumed" in (tmp_path / "backup" / "data/filters/Test/Cam/R.dat").read_text()
    assert "became" not in (tmp_path / "backup" / "filter_expansion" / "provenance" / "Test__Cam.json").read_text()
    record = json.loads(prov.read_text())
    assert prov.read_text() == json.dumps(record, indent=2) + "\n"
    assert record["bands"]["R"]["cleaning"].startswith(
        "2 negative samples set to 0 DetectorType photon (assumed) became energy (svo): SVO's list of 2026-12-21")
    assert main(["check_manifests", str(tmp_path / "data")]) == 0
