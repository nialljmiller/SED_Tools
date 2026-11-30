"""Every filter ID of an SVO instrument has its own band file in that instrument's NJM folder (Nill, 30 Nov 2026,
N1 and N5).

The folder is the one named after the SVO instrument, or the NJM folder that serves it under NJM's name (N4). An ID
has its band file there when a curve in the folder carries it as FilterID, or when a curve in the folder is the same
curve (filter_info/svo_instruments.json) and carries no other SVO ID. Otherwise a band file named after SVO's band is
added, by the rule of filter_info.svo_own_folders:

- NJM holds the same curve elsewhere: a copy of NJM's file with FilterID set to the SVO ID (N1);
- the folder holds the same curve only under another SVO ID: a copy of that file with this ID (N5: both are served);
- otherwise SVO's archived record (N1, never ingested).

An ID is held, not added, when a file of its band name already exists (another curve: N3), when the instrument is
served in more than one folder, when it has neither curve nor record, when SVO's record names other components than
NJM's same curve is labelled with, or when its curve is NJM's under another DetectorType. Each folder touched gets its manifest
entries, MESA index and provenance notes.

  python3 -m filter_info.svo_band_files DATA_DIR --dry-run
  python3 -m filter_info.svo_band_files DATA_DIR --apply BACKUP_DIR
"""
import argparse
import functools
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sed_tools.filters.curve_metadata import (normalize_detector_type, read_filter_header, svo_components_header,
                                              write_filter_header)
from sed_tools.filters.manifest import parse_components
from sed_tools.filters.manifest import write_filter_index
from sed_tools.filters.svo import _clean_filename

from .curated_sets import _backup, _manifest
from .compose import _samples
from .svo_archive import curve_digest, decode, parse_votable
from .svo_instruments import _key, newest_votables, read_svo_lists
from .svo_own_folders import CLAIMS, DECISION, LISTS, PROVENANCE, ROOT, svo_fields

CORRECTIONS = Path(__file__).with_name("curated") / "components_corrections.json"


def _roles(text):
    try:
        roles = parse_components(text)
    except Exception:
        return None
    return frozenset(roles) if roles else None


def _svo_roles(fid, record):
    """The roles SVO's record names for ``fid`` (its components field, else 'filter only' in its Description)."""
    if not record:
        return None
    named = _roles(svo_components_header(record["params"].get("components"), fid).get("Components"))
    if named:
        return named
    return frozenset({"filter"}) if "filteronly" in (record["params"].get("Description") or "").lower().replace(" ", "") else None


@functools.lru_cache(maxsize=None)
def digests():
    """{curve digest: (NJM path, DetectorType)} of every served curve."""
    out = {}
    for path in sorted((ROOT / "data" / "filters").glob("*/*/*.dat")):
        try:
            out.setdefault(curve_digest(_samples(path)), (str(path.relative_to(ROOT / "data" / "filters")),
                                                          normalize_detector_type(read_filter_header(path).get("DetectorType")) or "energy"))
        except Exception:
            continue
    return out


def plan(data_dir):
    doc = json.loads(CLAIMS.read_text())
    groups = doc["svo_groups"]
    named = {_key(f): f for f in doc["instruments"]}
    claim = defaultdict(list)
    for folder, gs in doc["instruments"].items():
        for g in gs or []:
            claim[g].append(folder)
    lists = read_svo_lists(LISTS)
    votables = newest_votables(ROOT / "source_evidence" / "svo-archive")
    filters = Path(data_dir).resolve() / "filters"
    ids_of = {fid.lower(): g for g, ids in lists.items() for fid in ids}
    adds, held = [], []
    for group in sorted(groups):
        targets = [named[_key(group)]] if _key(group) in named else sorted(claim.get(group, []))
        if not targets:
            continue
        info = groups[group].get("bands", {})
        for fid in sorted(lists[group]):
            same = sorted(p for p, e in (info.get(fid, {}).get("njm") or {}).items() if e.get("same"))
            band = _clean_filename(fid[len(group) + 1:])
            inside = [p for p in same if any(p.startswith(t + "/") for t in targets)]
            carriers = {p: (read_filter_header(filters / f"{p}.dat").get("FilterID") or "").lower() for p in inside}
            mine = [p for p in sorted(filters.glob("/".join([targets[0], "*.dat"]))) if len(targets) == 1
                    and (read_filter_header(p).get("FilterID") or "").lower() == fid.lower()]
            if mine or any(c == fid.lower() for c in carriers.values()):
                continue
            other_svo = [p for p, c in carriers.items() if c in ids_of]
            if inside and not other_svo:
                continue  # an NJM band holds the same curve and no other SVO ID: not this class
            if len(targets) > 1:
                held.append((group, fid, f"served in {len(targets)} folders"))
                continue
            dest = filters / targets[0] / f"{band}.dat"
            if dest.exists():
                held.append((group, fid, f"{dest.relative_to(filters)} exists (another curve: N3)"))
                continue
            record = parse_votable(decode(Path(votables[fid][1]).read_bytes())) if votables.get(fid) else None
            if other_svo or same:
                src = other_svo[0] if other_svo else same[0]
                copied = read_filter_header(filters / f"{src}.dat").get("Components")
                says = _svo_roles(fid, record)
                decided = {(e["set"], e.get("band")) for e in json.loads(CORRECTIONS.read_text())}
                if says is not None and _roles(copied) is not None and says != _roles(copied) \
                        and tuple(src.rsplit("/", 1)) not in decided:  # a label Nill decided stands
                    held.append((group, fid, f"SVO's record says {'+'.join(sorted(says))}; NJM's same curve {src} is "
                                             f"labelled {copied}"))
                    continue
                extra = {} if other_svo else info[fid]["njm"][same[0]]
                adds.append((group, fid, dest, "n5" if other_svo else "njm", {"path": filters / f"{src}.dat", "njm": src, **extra}))
            elif record:
                twin = digests().get(curve_digest(record["samples"]))
                dtype = normalize_detector_type(record["params"].get("DetectorType")) or "energy"
                if twin and twin[1] != dtype:
                    held.append((group, fid, f"the same curve as NJM's {twin[0]}, whose DetectorType is {twin[1]}; SVO's record says {dtype}"))
                    continue
                adds.append((group, fid, dest, "svo", {"record": record, "stamp": votables[fid][0], "file": votables[fid][1]}))
            else:
                held.append((group, fid, "no NJM curve and no archived SVO record"))
    names = Counter(str(a[2]) for a in adds)
    for a in [a for a in adds if names[str(a[2])] > 1]:
        held.append((a[0], a[1], f"{a[2].name} would be written twice"))
    return [a for a in adds if names[str(a[2])] == 1], held


def write(group, fid, dest, kind, info):
    if kind in ("njm", "n5"):
        dest.write_text(info["path"].read_text())
        write_filter_header(dest, {**read_filter_header(dest), "FilterID": fid})
        why = ("the folder holds the same curve only under another SVO ID; both are served (N5)" if kind == "n5"
               else "NJM held the same curve only in another folder (N1)")
        note = f"The same curve as NJM's {info['njm']}, served as SVO's {fid}: {why} ({DECISION})."
    else:
        record = info["record"]
        rows = record["samples"]
        order = all(a[0] < b[0] for a, b in zip(rows, rows[1:]))
        dest.write_text("Wavelength,Transmission\n" + "".join(f"{w!r},{t!r}\n" for w, t in (rows if order else sorted(rows))))
        write_filter_header(dest, svo_fields(fid, record, info["stamp"]))
        note = (f"SVO's record {fid} as archived on {info['stamp'][:8]} ({Path(info['file']).relative_to(ROOT)}); NJM "
                f"held no curve for it (N1, {DECISION})." + ("" if order else " Rows written in increasing wavelength."))
    return note


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    args = ap.parse_args(argv)
    adds, held = plan(args.data_dir)
    by_set = defaultdict(list)
    for a in adds:
        by_set[a[2].parent].append(a)
    print(f"{len(adds)} band files in {len(by_set)} folders: " + ", ".join(f"{k}={v}" for k, v in Counter(a[3] for a in adds).items()))
    for folder, items in sorted(by_set.items()):
        print(f"  {folder.parent.name}/{folder.name}: " + " ".join(f"{a[2].stem}({a[3]})" for a in items))
    print(f"{len(held)} held")
    for h in held:
        print(f"  HELD {h[0]} {h[1]}: {h[2]}")
    if not args.apply:
        return 0
    for folder, items in sorted(by_set.items()):
        for name in ("manifest.json", folder.name):
            _backup(folder / name, args.apply, args.data_dir)
        prov = PROVENANCE / f"{folder.parent.name}__{folder.name}.json"
        _backup(prov, args.apply, args.data_dir)
        doc = json.loads(prov.read_text()) if prov.is_file() else {"facility": folder.parent.name, "instrument": folder.name, "bands": {}}
        for group, fid, dest, kind, info in items:
            note = write(group, fid, dest, kind, info)
            doc.setdefault("bands", {})[dest.stem] = {"sources": read_filter_header(dest).get("Sources", ""), "cleaning": note}
            with open(args.apply / "created.txt", "a") as fh:
                fh.write(f"{dest.relative_to(ROOT)}\n")
        prov.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        _manifest(folder, [a[2].stem for a in items], set(), [])
        write_filter_index(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
