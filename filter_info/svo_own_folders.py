"""Every SVO instrument is served by NJM as its own instrument (Nill, 30 Nov 2026: "they should both be served
independently of each other. how could we expect a user to know that the ukidss one is shared with somewhere else
and hence to go looking there?").

Since 13 Nov 2026 a folder claims an SVO instrument by its own name or by its own curves
(filter_info.svo_instruments.claims), and SED_Tools asks NJM for an instrument by its name. An SVO instrument whose
name no NJM folder carries (names compared as SED_Tools compares them) was therefore not served by NJM even when
NJM held its curves in a folder of another name (UKIRT/UKIDSS in UKIRT/WFCAM). This gives each such instrument its
own folder, named as SED_Tools names it (svo._clean_path), by one rule per filter ID of SVO's list:

- NJM holds the same curve (filter_info/svo_instruments.json: overlap and pivot within its "same" thresholds):
  a copy of NJM's file, so the publisher's curve and Sources, with FilterID set to the SVO ID;
- otherwise SVO's newest archived record (source_evidence/svo-archive), written as SED_Tools writes an SVO curve.

An SVO instrument that NJM serves under a name of its own is kept there (Nill, 30 Nov, N4: "Keep NJM's names"): one
an NJM folder claims, or one whose Facility/Instrument columns in SVO's list name an NJM folder that is not itself
another SVO instrument's (COSMOSOMAS/COSMO11 is SVO's Teide/COSMO11; UKIRT/UKIDSS names UKIRT/WFCAM, which is SVO's
UKIRT/WFCAM, so UKIDSS gets its own folder). Copies across folders are kept (Nill, 29 Oct); a group holding two identical curves, an ID without a curve, a
wavelength unit other than Angstrom or an existing folder is held and reported, not built. Each folder gets its MESA
index file, manifest.json (InstrumentManifest.from_headers), a curated record and a provenance record.

  python3 -m filter_info.svo_own_folders DATA_DIR --dry-run
  python3 -m filter_info.svo_own_folders DATA_DIR --apply RECORD_DIR
"""
import argparse
import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sed_tools.filters.curve_metadata import (normalize_detector_type, read_filter_header, svo_components_header,
                                              write_filter_header)
from sed_tools.filters.manifest import InstrumentManifest, write_filter_index
from sed_tools.filters.svo import _clean_filename, _clean_path

from .compose import _samples
from .svo_archive import decode, parse_votable
from .svo_instruments import _key, newest_votables, read_svo_lists

ROOT = Path(__file__).resolve().parent.parent
LISTS = ROOT / "source_evidence" / "svo-archive" / "svo-live-2026-10-27-b00-lists"
CLAIMS = Path(__file__).with_name("svo_instruments.json")
CURATED = Path(__file__).with_name("curated") / "instruments"
PROVENANCE = ROOT / "filter_expansion" / "provenance"
DECISION = "Nill, 30 Nov 2026: every SVO instrument is served by NJM as its own instrument"
SVO_CITE = "SVO Filter Profile Service (Rodrigo et al. 2012, 2020; Rodrigo & Solano 2024)"


def column_names(groups):
    """{SVO group: {Facility/Instrument as SVO's list columns name it}} (a column left empty takes the ID prefix's)."""
    out = defaultdict(set)
    for path in sorted(LISTS.glob("raw/*fps_list*.xml")):
        text = decode(path.read_bytes())
        fields = re.findall(r'<FIELD name="([^"]+)"', text)
        for row in re.findall(r"<TR>(.*?)</TR>", text, re.S):
            r = dict(zip(fields, [html.unescape(c) for c in re.findall(r"<TD>(.*?)</TD>", row, re.S)]))
            group = (r.get("filterID") or "").rsplit(".", 1)[0]
            if group in groups:
                fac, inst = group.split("/", 1)
                out[group].add(f"{r.get('Facility') or fac}/{r.get('Instrument') or inst}")
    return out


def clean_rows(samples):
    """SVO's rows in increasing wavelength, cleaned by one rule (Nill, 30 Nov 2026: "Clean and serve"): an exact duplicate
    row is dropped, and different transmissions at one wavelength are averaged. Returns (rows, note)."""
    by_w = {}
    for w, t in samples:
        by_w.setdefault(w, []).append(t)
    dropped = sum(len(ts) - len(set(ts)) for ts in by_w.values())
    averaged = sum(1 for ts in by_w.values() if len(set(ts)) > 1)
    rows = [(w, sum(set(ts)) / len(set(ts))) for w, ts in sorted(by_w.items())]
    notes = []
    if any(a[0] > b[0] for a, b in zip(samples, samples[1:])):
        notes.append("rows written in increasing wavelength (SVO lists them otherwise)")
    if dropped:
        notes.append(f"{dropped} exact duplicate rows dropped")
    if averaged:
        notes.append(f"the different transmissions SVO gives at {averaged} wavelengths averaged")
    return rows, ("Cleaned: " + "; ".join(notes) + " (Nill, 30 Nov 2026: 'Clean and serve').") if notes else ""


def plan(data_dir):
    """[(group, folder, [(svo id, band, source, detail)], problems)] for every SVO instrument without a folder."""
    doc = json.loads(CLAIMS.read_text())
    groups = doc["svo_groups"]
    named = {_key(f): f for f in doc["instruments"]}
    prefixes = {_key(g) for g in groups}
    lists = read_svo_lists(LISTS)
    votables = newest_votables(ROOT / "source_evidence" / "svo-archive")
    filters = Path(data_dir).resolve() / "filters"
    out = []
    claimed = {g for gs in doc["instruments"].values() for g in (gs or [])}
    renamed_to = column_names(groups)
    for group in sorted(groups):
        if _key(group) in named:
            continue
        if group in claimed:  # an NJM folder of another name claims it: NJM's name is kept (Nill, 30 Nov, N4)
            continue
        keep = [named[_key(c)] for c in renamed_to.get(group, ()) if _key(c) in named and _key(c) not in prefixes]
        if keep:  # NJM's folder carries the name in SVO's own Facility/Instrument columns: kept (N4)
            out.append((group, None, [], [f"kept under NJM's name {', '.join(sorted(set(keep)))} (N4)"]))
            continue
        fac, inst = group.split("/", 1)
        folder = filters / _clean_path(fac) / _clean_path(inst)
        bands, problems, curves = [], [], defaultdict(list)
        if folder.exists():
            problems.append(f"{folder} exists")
        held = groups[group].get("bands", {})
        for fid in sorted(lists[group]):
            band = _clean_filename(fid[len(group) + 1:])
            same = sorted(p for p, e in (held.get(fid, {}).get("njm") or {}).items() if e.get("same"))
            if same:
                path = filters / f"{same[0]}.dat"
                bands.append((fid, band, "njm", {"path": path, "njm": same[0], **held[fid]["njm"][same[0]]}))
                curves[tuple(map(tuple, _samples(path)))].append(fid)
            elif votables.get(fid):
                stamp, path = votables[fid]
                record = parse_votable(decode(Path(path).read_bytes()))
                if not record or not record["samples"]:
                    problems.append(f"{fid}: archived record without a curve")
                    continue
                if (record["params"].get("WavelengthUnit") or "Angstrom") != "Angstrom":
                    problems.append(f"{fid}: wavelength unit {record['params'].get('WavelengthUnit')}")
                bands.append((fid, band, "svo", {"record": record, "stamp": stamp, "file": path}))
                curves[tuple(record["samples"])].append(fid)
            else:
                problems.append(f"{fid}: no archived SVO record and no NJM curve")
        problems += [f"identical curves {ids}" for ids in curves.values() if len(ids) > 1]
        problems += [f"band name {b} twice" for b, n in Counter(b.lower() for _, b, _, _ in bands).items() if n > 1]
        out.append((group, folder, bands, problems))
    return out


def svo_fields(fid, record, stamp):
    params = record["params"]
    detector = normalize_detector_type(params.get("DetectorType"))
    sources = [f"https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID={fid}",
               f"{SVO_CITE}, record {fid} as archived on {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"]
    if params.get("ProfileReference"):
        sources.append(params["ProfileReference"])
    return {"FilterID": fid, "DetectorType": detector or "energy", "DetectorTypeSource": "svo" if detector else "assumed",
            "WavelengthUnit": "Angstrom", **svo_components_header(params.get("components"), fid),
            "Sources": " | ".join(dict.fromkeys(sources))}


def build(group, folder, bands, record_dir):
    folder.mkdir(parents=True)
    headers, provenance, sources_njm = {}, {}, set()
    for fid, band, kind, info in bands:
        curve = folder / f"{band}.dat"
        if kind == "njm":
            curve.write_text(info["path"].read_text())
            fields = {**read_filter_header(curve), "FilterID": fid}
            write_filter_header(curve, fields)
            instrument = "/".join(info["njm"].split("/")[:2])
            sources_njm.add(instrument)
            note = (f"The same curve as NJM's {info['njm']} (peak-normalised overlap {info['overlap']}, pivot "
                    f"{info['pivot_diff_pct']} % from SVO's record {fid}), served here as SVO's {group} ({DECISION}).")
            src = read_filter_header(curve).get("Sources") or ""
        else:
            record = info["record"]
            rows, cleaned = clean_rows(record["samples"])
            order = f" {cleaned}" if cleaned else ""
            curve.write_text("Wavelength,Transmission\n" + "".join(f"{w!r},{t!r}\n" for w, t in rows))
            fields = svo_fields(fid, record, info["stamp"])
            write_filter_header(curve, fields)
            note = (f"SVO's record {fid} as archived on {info['stamp'][:8]} ({Path(info['file']).relative_to(ROOT)}); "
                    f"NJM holds no curve the same as it ({DECISION}).{order}")
            src = fields["Sources"]
        headers[band] = read_filter_header(curve)
        provenance[band] = {"sources": src, "cleaning": note}
    write_filter_index(folder)
    InstrumentManifest.from_headers(folder.parent.name, folder.name, headers).save(folder)
    curated = {"short_description": f"{group} as SVO lists it: {len(bands)} bands"
               + (f", the same curves as NJM's {next(iter(sources_njm))}" if len(sources_njm) == 1
                  and all(k == "njm" for _, _, k, _ in bands) else ""),
               "notes": f"Served as its own instrument ({DECISION}). Each band is NJM's own curve where NJM holds the "
                        f"same curve as SVO's record, else SVO's archived record; the provenance of each band is in "
                        f"its info.json entry."}
    if len(sources_njm) == 1 and all(k == "njm" for _, _, k, _ in bands):
        source = CURATED / f"{next(iter(sources_njm)).replace('/', '__')}.json"
        if source.is_file():
            src = json.loads(source.read_text())
            for key in ("description", "facility_description", "links", "references", "acknowledgements", "licence"):
                if key in src:
                    curated[key] = src[key]
    name = f"{folder.parent.name}__{folder.name}"
    (CURATED / f"{name}.json").write_text(json.dumps(curated, indent=2, ensure_ascii=False) + "\n")
    (PROVENANCE / f"{name}.json").write_text(json.dumps(
        {"facility": folder.parent.name, "instrument": folder.name, "bands": provenance}, indent=1,
        ensure_ascii=False) + "\n")
    with open(record_dir / "created.txt", "a") as fh:
        for p in [*sorted(folder.iterdir()), CURATED / f"{name}.json", PROVENANCE / f"{name}.json"]:
            fh.write(f"{p.relative_to(ROOT)}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="RECORD_DIR")
    args = ap.parse_args(argv)
    held = 0
    for group, folder, bands, problems in plan(args.data_dir):
        kinds = Counter(k for _, _, k, _ in bands)
        if folder is None:
            print(f"{group}: {problems[0]}")
            continue
        print(f"{group} -> {folder.relative_to(args.data_dir.resolve().parent)}: {len(bands)} bands "
              f"(NJM's curve {kinds['njm']}, SVO's record {kinds['svo']})" + (f"; HELD: {'; '.join(problems)}" if problems else ""))
        if problems:
            held += 1
        elif args.apply:
            args.apply.mkdir(parents=True, exist_ok=True)
            build(group, folder, bands, args.apply)
    print(f"{held} held")
    return 1 if held else 0


if __name__ == "__main__":
    sys.exit(main())
