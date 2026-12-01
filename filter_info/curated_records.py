"""Licence terms, acknowledgements, references and links from the owners' own pages, merged into the curated instrument
records (filter_info/curated/instruments/<Facility>__<Instrument>.json), from which info.json is built (Nill, 1 Dec
2026: "research and apply"). The research and the rules that turned it into filter_info/curated/curated_records.json
are in the SED_Tools report njm-svo-complete/licences/.

One rule per field, add-only:
- licence: filled only where the record has no terms; a ``correction`` replaces a licence the research found wrong,
  and the old value goes into the notes;
- acknowledgements, references and links: added when not already there (references only if they resolve: entries in
  ``drop_references`` are left out);
- notes: each sentence appended once.
Each record is copied to the backup before it is changed.

  python3 -m filter_info.curated_records --dry-run
  python3 -m filter_info.curated_records --apply BACKUP_DIR
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURATED = Path(__file__).with_name("curated")
SPEC = CURATED / "curated_records.json"


def merge(record, entry, drop, decision):
    changed = []
    lic = record.get("licence")
    if entry.get("correction"):
        old = json.dumps(lic, ensure_ascii=False) if lic else "none"
        if lic != entry["correction"]:
            record["licence"] = entry["correction"]
            entry.setdefault("notes", []).append(f"Licence corrected ({decision}); it was {old}.")
            changed.append("licence corrected")
    elif entry.get("licence") and not (isinstance(lic, dict) and lic.get("terms")):
        if lic != entry["licence"]:
            record["licence"] = entry["licence"]
            changed.append("licence filled")
    have = {a.get("text") for a in record.get("acknowledgements") or []}
    for a in entry.get("acknowledgements") or []:
        if a.get("text") not in have:
            a = {**a, "references": [k for k in a.get("references") or [] if k not in drop]}
            record.setdefault("acknowledgements", []).append(a)
            changed.append("acknowledgement")
    refs = record.get("references") or []
    for k in entry.get("references") or []:
        if k not in refs and k not in drop:
            refs.append(k)
            changed.append("reference")
    if refs:
        record["references"] = refs
    urls = {l.get("url") for l in record.get("links") or []}
    for l in entry.get("links") or []:
        if l.get("url") not in urls:
            record.setdefault("links", []).append(l)
            urls.add(l.get("url"))
            changed.append("link")
    notes = record.get("notes") or ""
    for n in entry.get("notes") or []:
        if n not in notes:
            notes = (notes.rstrip() + " " + n).strip()
            changed.append("note")
    if notes:
        record["notes"] = notes
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    args = ap.parse_args(argv)
    spec = json.loads(SPEC.read_text())
    drop = set(spec.get("drop_references") or [])
    totals, missing = {}, []
    for key, entry in sorted(spec["sets"].items()):
        path = CURATED / "instruments" / f"{key.replace('/', '__')}.json"
        if not path.is_file():
            missing.append(key)
            continue
        raw = path.read_text()
        record = json.loads(raw)
        changed = merge(record, json.loads(json.dumps(entry)), drop, spec["decision"])
        for c in changed:
            totals[c] = totals.get(c, 0) + 1
        if changed and args.apply:
            target = args.apply / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(path, target)
            ind = next((i for i in (2, 1) if json.dumps(json.loads(raw), indent=i, ensure_ascii=False) + "\n" == raw), 2)
            path.write_text(json.dumps(record, indent=ind, ensure_ascii=False) + "\n")
    print(f"{len(spec['sets'])} sets: {totals}")
    if missing:
        print("no curated record:", missing)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
