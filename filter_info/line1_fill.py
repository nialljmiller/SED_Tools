"""Line 1 of every served curve carries FilterID, Sources and Components with ComponentsSource (Nill, 30 Nov 2026), filled
from the recorded evidence by one rule each:

- Sources: the band's sources in its info.json (the provenance and SVO records compose.py collected), else, for a copy
  of an SVO record, SVO's archived record of its FilterID and the record's ProfileReference;
- Components and ComponentsSource: SVO's record of the band's FilterID (components field, or "filter only" in its
  Description), as ComponentsSource=svo;
- FilterID: the band's SVO match in info.json, else <Facility>/<Instrument>.<band>;
- a FilterID that SVO does not list, on a band whose curve is the same as one SVO ID of the set's own SVO instrument
  that no other band carries (filter_info/svo_instruments.json, or the band of SVO's name holding SVO's values to 1e-3
  of the peak), becomes that ID; the old ID goes into the band note.

A key the evidence cannot fill is reported and left as it is. ``problems`` is the guard filter_info.check_manifests runs.

  python3 -m filter_info.line1_fill DATA_DIR --dry-run
  python3 -m filter_info.line1_fill DATA_DIR --apply BACKUP_DIR
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sed_tools.filters.curve_metadata import read_filter_header, svo_components_header, write_filter_header
from sed_tools.filters.svo import _clean_filename

from .curated_sets import _backup
from .svo_archive import decode, parse_votable
from .svo_instruments import _key, newest_votables, read_svo_lists
from .svo_own_folders import CLAIMS, LISTS, PROVENANCE, ROOT, column_names

KEYS = ("FilterID", "Sources", "Components", "ComponentsSource")
DECISION = "Nill, 30 Nov 2026: line 1 complete"


def _ref(r):
    return r[4:] if isinstance(r, str) and r.startswith("url:") else r


def problems(filters):
    for p in sorted(Path(filters).glob("*/*/*.dat")):
        h = read_filter_header(p)
        lacking = [k for k in KEYS if not h.get(k)]
        if lacking:
            yield f"{p}: line 1 lacks {', '.join(lacking)}"


def _same_values(path, svo):
    import numpy as np
    from .compose import _samples
    mine, sv = np.asarray(_samples(path), float), np.asarray(svo, float)
    if len(mine) < 2 or len(sv) < 2:
        return False
    mine = mine[np.argsort(mine[:, 0])]
    on = np.interp(sv[:, 0], mine[:, 0], mine[:, 1])
    return bool(np.max(np.abs(on - sv[:, 1])) <= 1e-3 * max(sv[:, 1].max(), mine[:, 1].max()))


def plan(data_dir):
    filters = Path(data_dir).resolve() / "filters"
    votables = newest_votables(ROOT / "source_evidence" / "svo-archive")
    lists = read_svo_lists(LISTS)
    listed = {fid.lower(): fid for ids in lists.values() for fid in ids}
    doc = json.loads(CLAIMS.read_text())
    named = {_key(f): f for f in doc["instruments"]}
    renames = {}
    columns = column_names(doc["svo_groups"])
    for group, g in doc["svo_groups"].items():
        folder = (named.get(_key(group)) or next(iter(f for f, gs in doc["instruments"].items() if group in (gs or [])), None)
                  or next(iter(named[_key(c)] for c in sorted(columns.get(group, ())) if _key(c) in named), None))  # N4
        if not folder:
            continue
        carried = {(read_filter_header(p).get("FilterID") or "").lower() for p in (filters / folder).glob("*.dat")}
        for fid in sorted(lists.get(group, ())):
            e = (g.get("bands") or {}).get(fid, {})
            same = [p for p, x in (e.get("njm") or {}).items() if x.get("same") and p.startswith(folder + "/")]
            if not same and fid in votables:  # the band named as SVO names it, holding SVO's values (to 1e-3 of the peak)
                own = filters / folder / f"{_clean_filename(fid[len(group) + 1:])}.dat"
                if own.is_file() and _same_values(own, parse_votable(decode(Path(votables[fid][1]).read_bytes()))["samples"]):
                    same = [f"{folder}/{own.stem}"]
            if fid.lower() in carried or len(same) != 1:
                continue
            renames.setdefault(same[0], fid)
    out = []
    for set_dir in sorted(d for d in filters.glob("*/*") if d.is_dir()):
        info = json.loads((set_dir / "info.json").read_text()).get("bands", {}) if (set_dir / "info.json").is_file() else {}
        for p in sorted(set_dir.glob("*.dat")):
            h = read_filter_header(p)
            band = info.get(p.stem) or {}
            new, why = {}, []
            rel = f"{set_dir.parent.name}/{set_dir.name}/{p.stem}"
            fid = h.get("FilterID")
            if rel in renames and (not fid or fid.lower() not in listed):
                new["FilterID"] = renames[rel]
                why.append(f"FilterID {fid or 'none'} -> {renames[rel]}, SVO's ID of the same curve")
            elif not fid:
                svo_id = (band.get("svo") or {}).get("filterID")
                new["FilterID"] = svo_id or f"{set_dir.parent.name}/{set_dir.name}.{p.stem}"
                why.append(f"FilterID from {'its SVO match' if svo_id else 'the set and band name'}")
            if not h.get("Sources"):
                refs = [_ref(r) for r in ((band.get("curve") or {}).get("sources") or [])]
                target = new.get("FilterID") or fid or ""
                if not refs and target in votables:  # an SVO copy: SVO's record of its FilterID, and the record's reference
                    params = parse_votable(decode(Path(votables[target][1]).read_bytes()))["params"]
                    stamp = votables[target][0]
                    refs = [f"https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID={target}",
                            f"SVO Filter Profile Service (Rodrigo et al. 2012, 2020; Rodrigo & Solano 2024), record {target} "
                            f"as archived on {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"] + ([params["ProfileReference"]] if params.get("ProfileReference") else [])
                    why.append("Sources from SVO's archived record of its FilterID")
                elif refs:
                    why.append("Sources from its info.json")
                if refs:
                    new["Sources"] = " | ".join(dict.fromkeys(refs))
            if not h.get("Components") or not h.get("ComponentsSource"):
                target = new.get("FilterID") or fid or ""
                rec = parse_votable(decode(Path(votables[target][1]).read_bytes())) if target in votables else None
                comp = svo_components_header((rec or {}).get("params", {}).get("components"), target) if rec else {}
                if not comp and rec and "filteronly" in (rec["params"].get("Description") or "").lower().replace(" ", ""):
                    comp = {"Components": "filter", "ComponentsSource": "svo"}
                if comp and not h.get("Components"):
                    new.update(comp)
                    why.append("Components from SVO's record")
                elif h.get("Components") and not h.get("ComponentsSource") and comp:
                    new["ComponentsSource"] = "svo" if comp.get("Components") == h.get("Components") else h.get("ComponentsSource")
            lacking = [k for k in KEYS if not (new.get(k) or h.get(k))]
            if new or lacking:
                out.append((p, h, new, why, lacking))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    args = ap.parse_args(argv)
    rows = plan(args.data_dir)
    filled = Counter(k for _, _, new, _, _ in rows for k in new if new.get(k))
    left = Counter(k for *_, lacking in rows for k in lacking)
    print(f"{sum(1 for r in rows if r[2])} curves filled: {dict(filled)}; still lacking: {dict(left)}")
    for p, h, new, why, lacking in rows:
        if lacking:
            print(f"  LACKS {p.relative_to(args.data_dir.resolve())}: {', '.join(lacking)}")
    if not args.apply:
        return 0
    notes = defaultdict(dict)
    for p, h, new, why, lacking in rows:
        if not new:
            continue
        _backup(p, args.apply, args.data_dir)
        write_filter_header(p, {**h, **{k: v for k, v in new.items() if v}})
        notes[f"{p.parent.parent.name}__{p.parent.name}"][p.stem] = "Line 1: " + "; ".join(why) + f" ({DECISION})."
    for name, bands in notes.items():
        prov = PROVENANCE / f"{name}.json"
        _backup(prov, args.apply, args.data_dir)
        doc = json.loads(prov.read_text()) if prov.is_file() else {"facility": name.split("__")[0], "instrument": name.split("__")[1], "bands": {}}
        for band, note in bands.items():
            entry = doc.setdefault("bands", {}).setdefault(band, {})
            old = entry.get("cleaning")
            entry["cleaning"] = note if not old else (old if note in old else f"{old} {note}")
        prov.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
