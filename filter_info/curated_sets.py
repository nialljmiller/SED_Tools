"""Bands and components added to NJM sets from owners' own curves (Nill, 30 Nov 2026: "ensure that NJM has all of the
filters that are on SVO and more"), recorded in filter_info/curated/curated_sets.json.

Each band entry serves a curve file from source_evidence as written, header included (``file``), or keeps the set's
current curve under a new name before it is replaced (``from_band``: the copy goes in first). ``index: false`` serves
the band beside the set without listing it in the MESA index (the manifest's archived_bands). ``role`` puts a
component curve under components/<role>/<band>.dat. A band file that exists is copied to the backup first. The note
goes to the set's provenance record (bands.<band>.cleaning, shown in info.json). Then for each set touched: its
manifest gains the bands, their recipes and detector types from the headers (one is made from the headers where
there is none), and the MESA index is rewritten. ``instruments`` entries give a new set its curated record, and
``notes`` entries append a sentence to a set's curated notes.

  python3 -m filter_info.curated_sets DATA_DIR --dry-run
  python3 -m filter_info.curated_sets DATA_DIR --apply BACKUP_DIR
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from sed_tools.filters.curve_metadata import read_filter_header
from sed_tools.filters.manifest import (FILTER, InstrumentManifest, index_listing, parse_components, recipe_name,
                                        write_filter_index)

ROOT = Path(__file__).resolve().parent.parent
CURATED = Path(__file__).with_name("curated")
SPEC = CURATED / "curated_sets.json"
PROVENANCE = ROOT / "filter_expansion" / "provenance"


def _backup(path, backup, data_dir):
    if path.is_file():
        target = backup / path.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)


def _manifest(set_dir, added, archived, roles):
    path = set_dir / "manifest.json"
    if path.is_file():
        data = json.loads(path.read_text())
    else:
        index = index_listing(set_dir)
        stems = [p.stem for p in sorted(set_dir.glob("*.dat"))]
        listed = [Path(n).stem for n in index] if index is not None else stems
        listed = [b for b in listed if (set_dir / f"{b}.dat").is_file() and b not in archived]
        headers = {b: read_filter_header(set_dir / f"{b}.dat") for b in listed}
        InstrumentManifest.from_headers(set_dir.parent.name, set_dir.name, headers).save(set_dir)
        data = json.loads(path.read_text())
        for b in stems:  # curves the index leaves out stay out of it: archived bands
            if b not in listed and b not in added:
                h = read_filter_header(set_dir / f"{b}.dat")
                data.setdefault("archived_bands", {})[b] = {
                    "detector_type": h.get("DetectorType"), "detector_type_source": h.get("DetectorTypeSource"),
                    "published": recipe_name(parse_components(h.get("Components"))) if h.get("Components") else None}
    for band in added:
        h = read_filter_header(set_dir / f"{band}.dat")
        recipe = recipe_name(parse_components(h.get("Components")))
        if band in archived:
            data.setdefault("archived_bands", {})[band] = {"detector_type": h.get("DetectorType"),
                                                           "detector_type_source": h.get("DetectorTypeSource"),
                                                           "published": recipe}
            continue
        if band not in data["bands"]:
            data["bands"].append(band)
        if recipe:
            data.setdefault("published_bands", {})[band] = recipe
        data.setdefault("detector_types", {})[band] = h.get("DetectorType")
        data.setdefault("detector_type_sources", {})[band] = h.get("DetectorTypeSource")
        if recipe == FILTER:
            data.setdefault("components", {}).setdefault(FILTER, {})[band] = f"{band}.dat"
    for role, band in roles:
        data.setdefault("components", {}).setdefault(role, {})[band] = f"components/{role}/{band}.dat"
    recipes = {data["published_bands"][b] for b in data["bands"] if b in data.get("published_bands", {})}
    if "published" in data and len(recipes) > 1:
        data["published"]["components"] = "mixed"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    ap.add_argument("--set", nargs="+", default=(), help="apply only the entries of these sets")
    args = ap.parse_args(argv)
    spec = json.loads(SPEC.read_text())
    if args.set:
        spec = {"bands": [e for e in spec["bands"] if e["set"] in args.set],
                "instruments": {k: v for k, v in spec.get("instruments", {}).items() if k in args.set},
                "notes": {k: v for k, v in spec.get("notes", {}).items() if k in args.set}}
    filters = args.data_dir.resolve() / "filters"
    touched = {}
    for e in spec["bands"]:
        set_dir = filters / e["set"]
        target = set_dir / ("components/" + e["role"] if e.get("role") else "") / f"{e['band']}.dat"
        source = set_dir / f"{e['from_band']}.dat" if e.get("from_band") else ROOT / e["file"]
        if e.get("from_band") and target.exists():
            print(f"{e['set']}/{e['band']}: kept, already served")  # the old curve was kept before; never overwrite it
            continue
        print(f"{e['set']}/{e['band']}{' (' + e['role'] + ')' if e.get('role') else ''}: "
              f"{'replaces' if target.exists() else 'new'}, from {source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}"
              f"{'' if e.get('index', True) else ', not in the MESA index'}")
        if not source.is_file():
            print(f"  MISSING {source}")
            return 1
        t = touched.setdefault(e["set"], {"added": [], "archived": set(), "roles": []})
        if e.get("role"):
            t["roles"].append((e["role"], e["band"]))
        else:
            t["added"].append(e["band"])
            if not e.get("index", True):
                t["archived"].add(e["band"])
        if args.apply:
            _backup(target, args.apply, args.data_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if not e.get("role"):
                name = e["set"].replace("/", "__")
                prov = PROVENANCE / f"{name}.json"
                _backup(prov, args.apply, args.data_dir)
                doc = json.loads(prov.read_text()) if prov.is_file() else {"facility": e["set"].split("/")[0],
                                                                          "instrument": e["set"].split("/")[1], "bands": {}}
                entry = doc.setdefault("bands", {}).setdefault(e["band"], {})
                entry["cleaning"] = e["note"]
                entry["sources"] = read_filter_header(target).get("Sources", "")
                prov.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    if not args.apply:
        return 0
    for set_name, t in touched.items():
        set_dir = filters / set_name
        for name in ("manifest.json", set_dir.name):
            _backup(set_dir / name, args.apply, args.data_dir)
        _manifest(set_dir, t["added"], t["archived"], t["roles"])
        write_filter_index(set_dir)
    for set_name, record in spec.get("instruments", {}).items():
        path = CURATED / "instruments" / f"{set_name.replace('/', '__')}.json"
        if path.exists():
            print(f"{path} exists; not written")
            return 1
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    for set_name, text in spec.get("notes", {}).items():
        path = CURATED / "instruments" / f"{set_name.replace('/', '__')}.json"
        _backup(path, args.apply, args.data_dir)
        raw = path.read_text()
        record = json.loads(raw)
        ind = next(i for i in (2, 1) if json.dumps(record, indent=i, ensure_ascii=False) + "\n" == raw)
        for key, value in (text.items() if isinstance(text, dict) else [("notes", text)]):
            if key == "notes" and value in (record.get("notes") or ""):
                continue
            if key == "notes":
                record["notes"] = (record.get("notes") or "").rstrip() + (" " if record.get("notes") else "") + value
            else:
                record[key] = value
        path.write_text(json.dumps(record, indent=ind, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
