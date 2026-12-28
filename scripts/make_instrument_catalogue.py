#!/usr/bin/env python3
"""Regenerate sed_tools/instrument_catalogue.json from NJM's index.json, at release time.

    python3 scripts/make_instrument_catalogue.py --svo-evidence svo_instruments.json   # as released
    python3 scripts/make_instrument_catalogue.py --index FILE ...                     # a saved index.json

The bundled catalogue keeps, for each NJM Facility/Instrument (keyed by NJM's
spelling), its one-line ``description`` and ``svo_instruments``, the SVO
instruments that are the same product.  The filter pickers use it to name,
describe and merge instruments whether or not NJM is reachable.

Each instrument also gets ``bands``, the bands NJM serves (its MESA index file,
read from the mirror: archived copies such as ``H_svo`` are not in it), so that
they are known while NJM is down.

``--svo-evidence`` is NJM's ``filter_info/svo_instruments.json`` (in the server
checkout).  With it, each instrument gets ``svo_bands``: per SVO instrument, the
SVO bands whose curve is one of NJM's served bands, written ``"Gbp=BP"`` where
NJM names the band differently.  The SVO instruments are first those of
``svo_instruments`` (every same band), then any other (a served band not yet
mapped, from the first SVO instrument by name): SVO may hold a product's bands
inside a larger instrument or under another facility.  A served band still
unmapped whose SVO record NJM links to it (``info.json``, from its FilterID or
provenance ``svo_id``) with a curve that differs goes in ``svo_differs``, in the
same form, unless the name rule already finds it (a band of one of
``svo_instruments`` named as NJM's).  An instrument can then be filled from SVO
under NJM's band names while NJM is down, with a warning for the bands that
differ.  An SVO band whose curve is only an archived copy, or more than one
served band, is left out.  Review the diff, then commit the file.

The file has one line per instrument, to keep it small and its diffs readable.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout's sed_tools, installed or not

from sed_tools.filters.names import INSTRUMENT_CATALOGUE, instrument_catalogue  # noqa: E402

MIRROR_URL = "https://data.nialljmiller.com/sed_tools"
INDEX_URL = f"{MIRROR_URL}/index.json"
USER_AGENT = "SED_Tools-builder/1 (https://github.com/nialljmiller/SED_Tools)"
PAUSE = 0.2  # seconds between requests: NJM blocks bursts


def _get(url):
    import requests

    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(10, 120))
    response.raise_for_status()
    return response


def read_index(source):
    """NJM's index.json from a URL or a file."""
    if source.startswith(("http://", "https://")):
        return _get(source).json()
    return json.loads(Path(source).read_text(encoding="utf-8"))


def served_bands(mirror, facility, instrument):
    """The bands NJM serves for an instrument: its MESA index file's curves, without ``.dat``."""
    text = _get(f"{mirror}/filters/{quote(facility)}/{quote(instrument)}/{quote(instrument)}").text
    names = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    return [name[:-len(".dat")] for name in names if name.endswith(".dat")]


LINKS = ("info.json", "FilterID")  # NJM's own record of a band's SVO filter (filter_info/compose.py match_svo)


def by_njm_band(groups):
    """``{"Fac/Inst": {band: [(SVO instrument, SVO filter ID, match)]}}`` from the evidence's ``svo_groups``."""
    found = {}
    for group, record in sorted(groups.items()):
        for filter_id, entry in sorted((record.get("bands") or {}).items()):
            if not filter_id.startswith(group + "."):
                continue
            for key, match in sorted(entry.get("njm", {}).items()):
                njm, _, band = key.rpartition("/")
                found.setdefault(njm, {}).setdefault(band, []).append((group, filter_id, match))
    return found


def svo_bands(evidence, facility, instrument, claims, bands):
    """``(same, differs, skipped)``: ``{SVO filter ID: NJM band}`` of the same curve, and of SVO's record NJM links to
    a band whose curve differs; ``evidence`` is :func:`by_njm_band`'s, ``bands`` the served bands."""
    held = evidence.get(f"{facility}/{instrument}", {})
    group_of, same_as, linked_to = {}, {}, {}  # SVO filter ID -> its SVO instrument / bands of the same curve / linked
    for band, matches in held.items():
        for group, filter_id, match in matches:
            group_of[filter_id] = group
            if match.get("same"):
                same_as.setdefault(filter_id, set()).add(band)
            elif match.get("how") in LINKS:
                linked_to.setdefault(filter_id, set()).add(band)
    same, skipped = {}, []
    for filter_id, alike in sorted(same_as.items()):  # svo_instruments: every SVO band held as one served band
        served = alike & set(bands)
        if group_of[filter_id] in claims:
            if len(served) == 1:
                same[filter_id] = served.pop()
            else:
                skipped.append(f"{filter_id} -> {', '.join(sorted(alike)) or 'nothing'}")
    for filter_id, alike in sorted(same_as.items()):  # other SVO instruments: a served band not yet mapped
        served = alike & set(bands)
        if group_of[filter_id] not in claims and len(served) == 1 and not served & set(same.values()):
            same[filter_id] = served.pop()
    differs = {}
    for band in bands:
        ids = [filter_id for filter_id, linked in sorted(linked_to.items()) if band in linked]
        if band in same.values() or len(ids) != 1 or len(linked_to[ids[0]]) != 1 or ids[0] in same:
            continue
        svo_band = ids[0][len(group_of[ids[0]]) + 1:]
        if not (group_of[ids[0]] in claims and svo_band.casefold() == band.casefold()):  # else the name rule finds it
            differs[ids[0]] = band
    return same, differs, skipped


def add_bands(catalogue, evidence, mirror):
    """Give every instrument its served ``bands``, and with ``evidence`` its ``svo_bands`` and ``svo_differs``."""
    held = None
    if evidence is not None:
        groups = evidence.get("svo_groups")
        if not isinstance(groups, dict):
            raise SystemExit("the SVO evidence file has no svo_groups; not NJM's svo_instruments.json")
        held = by_njm_band(groups)
    for facility, record in catalogue.items():
        for instrument, meta in record["instruments"].items():
            time.sleep(PAUSE)
            meta["bands"] = served_bands(mirror, facility, instrument)
            if held is None:
                continue
            meta["svo_bands"], meta["svo_differs"], skipped = svo_bands(
                held, facility, instrument, meta["svo_instruments"], meta["bands"])
            groups = {group for found in held.get(f"{facility}/{instrument}", {}).values() for group, _, _ in found}
            meta["svo_from"] = sorted(group for group in groups if any(
                fid.startswith(group + ".") for fid in [*meta["svo_bands"], *meta["svo_differs"]]))
            for line in skipped:
                print(f"  {facility}/{instrument}: not mapped (archived copy or ambiguous): {line}")


def stored_svo_bands(mapping, groups):
    """``{SVO filter ID: NJM band}`` as stored: ``{SVO instrument: ["G", "Gbp=BP", ...]}`` (``groups``: the SVO
    instruments)."""
    stored = {}
    for filter_id, band in sorted(mapping.items()):
        group = next(g for g in groups if filter_id.startswith(g + "."))
        svo_band = filter_id[len(group) + 1:]
        stored.setdefault(group, []).append(svo_band if svo_band == band else f"{svo_band}={band}")
    return stored


def compact(catalogue):
    """The catalogue without its empty fields, as it is stored."""
    stored = {}
    for facility, record in catalogue.items():
        instruments = {}
        for name, meta in record["instruments"].items():
            meta = dict(meta, svo_bands=stored_svo_bands(meta["svo_bands"], meta["svo_from"]),
                        svo_differs=stored_svo_bands(meta["svo_differs"], meta["svo_from"]))
            del meta["svo_from"]  # read back from svo_bands and svo_differs
            instruments[name] = {key: value for key, value in meta.items() if value}
        entry = {"instruments": instruments}
        if record["description"]:
            entry["description"] = record["description"]
        stored[facility] = entry
    return stored


def dumps(data):
    """The catalogue as JSON with one line per instrument."""
    line = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))
    facilities = []
    for facility, entry in sorted(data["facilities"].items()):
        rows = [f"   {line(name)}: {line(meta)}" for name, meta in sorted(entry["instruments"].items())]
        head = f"  {line(facility)}: {{"
        if "description" in entry:
            head += f"\n   \"description\": {line(entry['description'])},"
        facilities.append(head + "\n   \"instruments\": {\n" + ",\n".join(" " + r for r in rows) + "\n   }\n  }")
    rest = [f" {line(key)}: {line(value)}" for key, value in sorted(data.items()) if key != "facilities"]
    return ("{\n \"facilities\": {\n" + ",\n".join(facilities) + "\n },\n" + ",\n".join(rest) + "\n}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", default=INDEX_URL, help=f"index.json URL or file (default: {INDEX_URL})")
    parser.add_argument("--svo-evidence", help="NJM's filter_info/svo_instruments.json, for bands and svo_bands")
    parser.add_argument("--mirror", default=MIRROR_URL, help=f"where the served index files are read "
                                                              f"(default: {MIRROR_URL})")
    parser.add_argument("--output", default=str(INSTRUMENT_CATALOGUE), help="where to write the catalogue")
    args = parser.parse_args()

    index = read_index(args.index)
    detailed = (index.get("filters") or {}).get("facilities_detailed")
    if not isinstance(detailed, dict):
        raise SystemExit(f"{args.index} has no filters.facilities_detailed; not an NJM index.json")
    catalogue = instrument_catalogue(detailed)
    evidence = json.loads(Path(args.svo_evidence).read_text(encoding="utf-8")) if args.svo_evidence else None
    if evidence is None:
        print("No --svo-evidence: the catalogue has no svo_bands, so no instrument can be filled from SVO "
              "under NJM's names while NJM is down")
    add_bands(catalogue, evidence, args.mirror)
    data = {"schema": 1, "source": args.index if args.index.startswith("http") else INDEX_URL,
            "index_generated": index.get("generated"), "facilities": compact(catalogue)}
    text = dumps(data)
    if instrument_catalogue(json.loads(text)["facilities"]) != catalogue:
        raise SystemExit("the written catalogue would not read back as generated")
    Path(args.output).write_text(text, encoding="utf-8")

    instruments = [meta for record in catalogue.values() for meta in record["instruments"].values()]
    print(f"{args.output}: {len(catalogue)} facilities, {len(instruments)} instruments; "
          f"{sum(bool(m['description']) for m in instruments)} with a description, "
          f"{sum(bool(m['svo_instruments']) for m in instruments)} with svo_instruments, "
          f"{sum(bool(m['svo_bands']) for m in instruments)} with svo_bands, "
          f"{sum(bool(m['svo_differs']) for m in instruments)} with svo_differs "
          f"(index generated {index.get('generated')})")


if __name__ == "__main__":
    main()
