"""SVO's stated detector types, kept on NJM, and the guard that no served curve's label is behind them (Niall, 21 Dec 2026).

SED_Tools labels a curve's DetectorType by one order: the instrument team's statement (``original``, or ``inferred``
from the owner's evidence), then SVO's (``svo``), then an assumption (``assumed``). When it installs a set from NJM it
asks SVO again about every curve whose type is only assumed, except an original-source curve
(``ComponentsSource=original``, where the type is the builder's convention), and writes SVO's type
(``sed_tools.filters.curve_metadata.tag_filter_file``). A served curve that this call would relabel is behind SVO:
the user's copy then differs from NJM's, and where SVO states the other type, so do its magnitudes.

How NJM fell behind: curves recovered from Internet Archive captures of SVO's records while SVO was down (25-27 Oct
2026) came from captures made before SVO published DetectorType (its records were updated on 27 Jul 2021), and an
importer's own assumption (LaSilla/GROND, photon) was stored as ``assumed``. SVO's later records gave a type for them;
compose.py reported it in info.json, but no step carried it into line 1.

- ``update [STORE]``: SVO's list of every filter (its list query, by effective-wavelength range) stored as STORE
  (default filter_info/svo_detector_types.json): ``{filterID: [DetectorType, WavelengthUnit]}`` with the date.
  refresh.sh runs it; if SVO cannot be asked, or a list comes back without a table, the stored copy stays.
- ``check DATA_DIR``: offline, every served curve that SED_Tools' tagging, given the stored types, would relabel
  (``problems``, which filter_info.check_manifests runs), and every curve labelled from SVO whose type SVO now
  states differently (``reclassified``, reported only: SED_Tools keeps such a label too).
- ``apply DATA_DIR BACKUP_DIR``: relabel those curves by the same call, with their manifest entries, and note each
  change in the band's provenance record. Then run refresh.sh: properties.json (zero points depend on the type),
  info.json, index.json and the service catalogue follow the curves.

  python3 -m filter_info.svo_detector_types update
  python3 -m filter_info.svo_detector_types check data
  python3 -m filter_info.svo_detector_types apply data backups/<date>-<what>
"""
import argparse
import io
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sed_tools.filters.curve_metadata import (SVOFilterRecord, normalize_detector_type, read_filter_header, svo_fps_url,
                                              svo_get, tag_filter_file)

ROOT = Path(__file__).resolve().parent.parent
STORE = Path(__file__).with_name("svo_detector_types.json")
PROVENANCE = ROOT / "filter_expansion" / "provenance"
#: SVO's list query by effective wavelength (Angstrom): together these ranges list every filter SVO holds.
EDGES = [0.0] + [round(10 ** (2 + k / 4), 3) for k in range(33)] + [1e14]
DECISION = "Niall, 21 Dec 2026"


def fetch():
    """Every filter SVO lists, as {filterID: [DetectorType, WavelengthUnit]}; raises when a list cannot be read."""
    import requests
    from astropy.io.votable import parse

    session, types = requests.Session(), {}
    for low, high in zip(EDGES, EDGES[1:]):
        resp = svo_get(session, svo_fps_url(), params={"WavelengthEff_min": low, "WavelengthEff_max": high},
                       read_timeout=600)
        resp.raise_for_status()
        tables = [t.to_table() for t in parse(io.BytesIO(resp.content), verify="ignore").iter_tables()]
        if not tables and b"No filter found" in resp.content:  # SVO's answer for a range holding no filter
            continue
        if len(tables) != 1 or "filterID" not in tables[0].colnames:
            raise ValueError(f"SVO's list {low}-{high} A is not a filter list")
        for row in tables[0]:
            fid, det, unit = (None if np.ma.is_masked(v) else v.decode() if isinstance(v, bytes) else str(v)
                              for v in (row["filterID"], row["DetectorType"], row["WavelengthUnit"]))
            types[fid] = [normalize_detector_type(det), unit or None]
    if not types:
        raise ValueError("SVO's lists name no filter")
    return types


def update(store=None):
    store = Path(store or STORE)
    try:
        types = fetch()
    except Exception as exc:  # SVO down or answering badly: keep what was stored
        print(f"WARNING SVO's filter lists could not be read ({type(exc).__name__}: {exc}); "
              f"{store} is kept as it is", file=sys.stderr)
        return 0
    old = json.loads(store.read_text()) if store.is_file() else {"filters": {}}
    if types == old["filters"]:
        print(f"svo_detector_types: SVO's {len(types)} filters state the same types as the copy of {old['retrieved']}")
        return 0
    changed = sorted(k for k in types if k in old["filters"] and old["filters"][k] != types[k])
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(types.items())]
    store.write_text("{\n" + f' "retrieved": "{datetime.now(timezone.utc).isoformat(timespec="seconds")}",\n'
                     f' "source": {json.dumps(svo_fps_url() + "?WavelengthEff_min=..&WavelengthEff_max=..")},\n'
                     ' "filters": {\n' + ",\n".join(lines) + "\n }\n}\n")
    print(f"svo_detector_types: {len(types)} SVO filters ({len(set(types) - set(old['filters']))} new, "
          f"{len(set(old['filters']) - set(types))} no longer listed, {len(changed)} changed"
          + (f": {', '.join(changed)}" if changed else "") + f"); {store} written: commit it (author Niall Miller)")
    return 0


class StoredSVO:
    """SVO's records as SED_Tools' tagging asks for them, from the stored list: type and wavelength unit (the list
    carries no curve, so a curve without a FilterID cannot be matched to one; filter_info.line1_fill gives every
    served curve its FilterID)."""

    def __init__(self, store=None):
        store = Path(store or STORE)
        self.types = json.loads(store.read_text())["filters"] if store.is_file() else None

    def get_filter(self, filter_id):
        entry = (self.types or {}).get(filter_id)
        if not entry or not entry[0]:
            return None
        return SVOFilterRecord(filter_id, entry[0], np.empty(0), np.empty(0), wavelength_unit=entry[1])

    def facility_filter_ids(self, facility):
        return []


def _curves(filters):
    return sorted(p for p in Path(filters).glob("*/*/*.dat"))


def lagging(filters, store=None):
    """(curve, header, result) for each served curve SED_Tools would relabel from SVO's stored types."""
    client = StoredSVO(store)
    if client.types is None:  # not NJM's checkout: nothing to hold the labels to
        return []
    found = []
    for path in _curves(filters):
        result = tag_filter_file(path, client=client, dry_run=True)
        if result.changed and result.source in ("svo", "svo-curve-match"):
            found.append((path, read_filter_header(path), result))
    return found


def problems(filters, store=None):
    for path, header, result in lagging(filters, store):
        yield (f"{path}: DetectorType {header.get('DetectorType') or 'none'} "
               f"({header.get('DetectorTypeSource') or 'no source'}) but SED_Tools labels it {result.detector_type} "
               f"({result.source}) from SVO; relabel with python3 -m filter_info.svo_detector_types apply")


def reclassified(filters, store=None):
    client = StoredSVO(store)
    for path in _curves(filters) if client.types is not None else []:
        header = read_filter_header(path)
        record = client.get_filter(header.get("FilterID") or "")
        if (record and header.get("DetectorTypeSource") in ("svo", "svo-curve-match")
                and normalize_detector_type(header.get("DetectorType")) != record.detector_type):
            yield (f"{path}: DetectorType {header.get('DetectorType')} ({header['DetectorTypeSource']}), but SVO's list "
                   f"now states {record.detector_type} for {record.filter_id}")


def _write_like(path, text, doc):
    """``doc`` written in the JSON layout ``text`` has (indent 2 or 1, ASCII or not), as a new file put in place (as
    SED_Tools writes curves), so a hard-linked copy elsewhere keeps the old one."""
    old = json.loads(text)
    for indent in (2, 1):
        for ensure_ascii in (False, True):
            if json.dumps(old, indent=indent, ensure_ascii=ensure_ascii) + "\n" == text:
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text(json.dumps(doc, indent=indent, ensure_ascii=ensure_ascii) + "\n", encoding="utf-8")
                shutil.copymode(path, tmp)
                os.replace(tmp, path)
                return
    raise ValueError(f"{path}: not in a JSON layout this tool writes back unchanged")
    raise ValueError(f"{path} is not in an indent-2 or indent-1 JSON layout; not rewritten")


def _backup(path, backup_dir, base):
    """Copy ``path`` to ``backup_dir``/<its path under ``base``>, once."""
    target = Path(backup_dir) / Path(path).resolve().relative_to(Path(base).resolve())
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def apply(data_dir, backup_dir, store=None):
    data_dir = Path(data_dir).resolve()
    filters = data_dir / "filters"
    stamp = json.loads(Path(store or STORE).read_text())["retrieved"][:10]
    rows = lagging(filters, store)
    by_set = {}
    for path, header, result in rows:
        by_set.setdefault(path.parent, []).append((path, header, result))
    for set_dir, items in sorted(by_set.items()):
        manifest = set_dir / "manifest.json"
        text = manifest.read_text(encoding="utf-8")
        doc = json.loads(text)
        notes = {}
        for path, header, result in items:
            _backup(path, backup_dir, data_dir.parent)
            if not tag_filter_file(path, client=StoredSVO(store)).changed:
                raise RuntimeError(f"{path}: not relabelled")
            band, archived = path.stem, doc.get("archived_bands") or {}
            if band in archived:
                archived[band].update(detector_type=result.detector_type, detector_type_source=result.source)
            elif band in (doc.get("bands") or []):
                doc.setdefault("detector_types", {})[band] = result.detector_type
                doc.setdefault("detector_type_sources", {})[band] = result.source
            notes[band] = (f"DetectorType {header.get('DetectorType')} ({header.get('DetectorTypeSource')}) became "
                           f"{result.detector_type} ({result.source}): SVO's list of {stamp} states "
                           f"{result.detector_type} for {result.filter_id}, and SED_Tools labels a curve with SVO's "
                           f"type where its own is only assumed ({DECISION}).")
            print(f"{path.relative_to(filters)}: {header.get('DetectorType')} ({header.get('DetectorTypeSource')}) -> "
                  f"{result.detector_type} ({result.source})")
        _backup(manifest, backup_dir, data_dir.parent)
        _write_like(manifest, text, doc)
        prov = PROVENANCE / f"{set_dir.parent.name}__{set_dir.name}.json"
        if prov.is_file():
            _backup(prov, backup_dir, PROVENANCE.parent.parent)  # backup_dir/filter_expansion/provenance/
        prov_text = prov.read_text(encoding="utf-8") if prov.is_file() else None
        record = (json.loads(prov_text) if prov_text
                  else {"facility": set_dir.parent.name, "instrument": set_dir.name, "bands": {}})
        for band, note in notes.items():
            entry = record.setdefault("bands", {}).setdefault(band, {})
            old = entry.get("cleaning")
            entry["cleaning"] = note if not old else (old if note in old else f"{old} {note}")
        if prov_text:  # an existing record keeps its layout
            _write_like(prov, prov_text, record)
        else:  # the layout of most provenance records
            prov.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} curves in {len(by_set)} sets relabelled; now run filter_info/refresh.sh")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("update").add_argument("store", type=Path, nargs="?")
    sub.add_parser("check").add_argument("data_dir", type=Path)
    run = sub.add_parser("apply")
    run.add_argument("data_dir", type=Path)
    run.add_argument("backup_dir", type=Path)
    args = ap.parse_args(argv)
    if args.command == "update":
        return update(args.store)
    if args.command == "apply":
        return apply(args.data_dir, args.backup_dir)
    filters = args.data_dir / "filters"
    found = list(problems(filters))
    for message in [*found, *(f"(reported only) {m}" for m in reclassified(filters))]:
        print(message)
    print(f"svo_detector_types: {len(found)} served curves behind SVO's stated type")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
