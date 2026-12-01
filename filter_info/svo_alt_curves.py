"""SVO's own curve served beside a different publisher curve under the same filter ID (Nill, 30 Nov 2026, N3: "Yes,
except wrong ones").

For every SVO filter ID whose band in its NJM folder (the file named after SVO's band, or the one carrying the ID)
holds a different curve from SVO's newest archived record, the record is classed by one rule:

- wavelength scale 10 times off (pivot ratio 10 or 0.1): SVO's record is wrong; not served (reported);
- an in-band cut: SVO's wavelength range lies inside NJM's and is under 80 % of it; served beside the band as
  <band>_inband (the 29 Oct naming), outside the MESA index (manifest archived_bands);
- any other difference: served beside the band as <band>_<year SVO added the record> (from the band's SVO record in
  info.json; where none is recorded, the year of the archived capture, Nill 1 Dec 2026), outside the MESA index;
- one filter_info/curated/svo_rejected.json names as shown wrong: not served.
SVO's rows are cleaned first (svo_own_folders.clean_rows: duplicate rows dropped, repeated wavelengths averaged).

The file is SVO's record as SED_Tools writes an SVO curve (filter_info.svo_own_folders.svo_fields), rows in
increasing wavelength; its band note says what it is beside.

  python3 -m filter_info.svo_alt_curves DATA_DIR --dry-run
  python3 -m filter_info.svo_alt_curves DATA_DIR --apply BACKUP_DIR
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sed_tools.filters.curve_metadata import read_filter_header, write_filter_header
from sed_tools.filters.manifest import write_filter_index
from sed_tools.filters.svo import _clean_filename

from .compose import _samples
from .curated_sets import _backup, _manifest
from .svo_archive import decode, parse_votable
from .svo_instruments import _key, newest_votables, read_svo_lists
from .svo_own_folders import CLAIMS, DECISION, LISTS, PROVENANCE, ROOT, clean_rows, column_names, svo_fields

REJECTED = Path(__file__).with_name("curated") / "svo_rejected.json"  # SVO records shown wrong, with the reason

N3 = "Nill, 30 Nov 2026, N3: SVO's own curve beside a different publisher curve"


def _pivot(rows):
    s = np.asarray(rows, float)
    w, t = s[:, 0], np.clip(s[:, 1], 0, None)
    return float(np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w)))


def plan(data_dir):
    doc = json.loads(CLAIMS.read_text())
    groups = doc["svo_groups"]
    named = {_key(f): f for f in doc["instruments"]}
    claim = defaultdict(list)
    for folder, gs in doc["instruments"].items():
        for g in gs or []:
            claim[g].append(folder)
    lists = read_svo_lists(LISTS)
    columns = column_names(groups)
    votables = newest_votables(ROOT / "source_evidence" / "svo-archive")
    filters = Path(data_dir).resolve() / "filters"
    out = []
    for group in sorted(groups):
        targets = [named[_key(group)]] if _key(group) in named else sorted(claim.get(group, []))
        if not targets:  # N4: the NJM folder named in SVO's own Facility/Instrument columns
            targets = sorted({named[_key(c)] for c in columns.get(group, ()) if _key(c) in named})
        if len(targets) != 1:
            continue
        folder = filters / targets[0]
        info = groups[group].get("bands", {})
        by_id = {(read_filter_header(p).get("FilterID") or "").lower(): p for p in sorted(folder.glob("*.dat"))}
        for fid in sorted(lists[group]):
            same = [p for p, e in (info.get(fid, {}).get("njm") or {}).items() if e.get("same") and p.startswith(targets[0] + "/")]
            if same or fid not in votables:
                continue
            band = _clean_filename(fid[len(group) + 1:])
            njm = by_id.get(fid.lower()) or (folder / f"{band}.dat" if (folder / f"{band}.dat").is_file() else None)
            if njm is None:
                continue
            record = parse_votable(decode(Path(votables[fid][1]).read_bytes()))
            svo, mine = clean_rows(record["samples"])[0], np.asarray(_samples(njm), float)
            if not svo or len(mine) < 2:
                continue
            ratio = _pivot(svo) / _pivot(mine)
            sw = (min(r[0] for r in svo), max(r[0] for r in svo))
            nw = (float(mine[:, 0].min()), float(mine[:, 0].max()))
            sv = np.asarray(svo, float)
            on = np.interp(sv[:, 0], mine[:, 0], mine[:, 1])
            if np.max(np.abs(on - sv[:, 1])) <= 1e-3 * max(sv[:, 1].max(), mine[:, 1].max()):
                kind = "same curve"  # SVO's record is NJM's curve, sampled within it: nothing different to serve
            elif abs(ratio - 10) < 0.3 or abs(ratio - 0.1) < 0.003:
                kind = "x10"
            elif sw[0] >= nw[0] - 1 and sw[1] <= nw[1] + 1 and sw[1] - sw[0] < 0.8 * (nw[1] - nw[0]):
                kind = "inband"
            else:
                kind = "other"
            if kind == "inband":
                dest = folder / f"{njm.stem}_inband.dat"
            else:
                added = (((json.loads((folder / "info.json").read_text()).get("bands") or {}).get(njm.stem) or {}).get("svo") or {}).get("added") \
                    if (folder / "info.json").is_file() else None
                year = added[:4] if added else votables[fid][0][:4]  # no added-date: the archived capture's year
                dest = folder / f"{njm.stem}_{year}.dat"
            out.append((group, fid, njm, dest, kind, record, votables[fid], ratio, sw, nw))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    args = ap.parse_args(argv)
    rows = plan(args.data_dir)
    kinds = Counter(r[4] for r in rows)
    print(f"{len(rows)} SVO IDs whose NJM band holds another curve: {dict(kinds)}")
    rejected = json.loads(REJECTED.read_text()) if REJECTED.is_file() else {}
    serve, held = defaultdict(list), []
    for r in rows:
        group, fid, njm, dest, kind = r[:5]
        why = rejected.get(fid) or rejected.get(group)
        if why:
            held.append((fid, "rejected", why))
        elif kind not in ("inband", "other"):
            held.append((fid, kind, f"pivot ratio {r[7]:.4g}"))
        elif dest is None:
            held.append((fid, kind, "no date of SVO's record to name it by"))
        elif dest.exists() or any(d[3] == dest for d in serve[dest.parent]):
            held.append((fid, kind, f"{dest.name} exists"))
        else:
            serve[dest.parent].append(r)
    for folder, items in sorted(serve.items()):
        print(f"  {folder.parent.name}/{folder.name}: " + " ".join(r[3].stem for r in items))
    for h in held:
        print(f"  HELD {h[0]}: {h[1]} ({h[2]})")
    if not args.apply:
        return 0
    for folder, items in sorted(serve.items()):
        for name in ("manifest.json", folder.name):
            _backup(folder / name, args.apply, args.data_dir)
        prov = PROVENANCE / f"{folder.parent.name}__{folder.name}.json"
        _backup(prov, args.apply, args.data_dir)
        doc = json.loads(prov.read_text()) if prov.is_file() else {"facility": folder.parent.name, "instrument": folder.name, "bands": {}}
        for group, fid, njm, dest, kind, record, (stamp, path), ratio, sw, nw in items:
            rows_, cleaned = clean_rows(record["samples"])
            dest.write_text("Wavelength,Transmission\n" + "".join(f"{w!r},{t!r}\n" for w, t in rows_))
            write_filter_header(dest, svo_fields(fid, record, stamp))
            if kind == "inband":
                what = (f"the in-band part ({sw[0]:g}-{sw[1]:g} A) of the filter NJM serves in full ({nw[0]:g}-{nw[1]:g} A) "
                        f"as {njm.stem} from its publisher")
            else:
                what = (f"a different curve from the one NJM serves as {njm.stem} from its publisher: SVO's covers "
                        f"{sw[0]:g}-{sw[1]:g} A against {nw[0]:g}-{nw[1]:g} A, and its pivot is {ratio:.4f} times NJM's; the "
                        f"name gives the year SVO added the record, or, where NJM holds no date SVO added it, the year of the "
                        f"archived capture ({stamp[:4]})")
            note = (f"SVO's record {fid} as archived on {stamp[:8]} ({Path(path).relative_to(ROOT)}): {what}; served "
                    f"beside it ({N3}). Not in the MESA index." + (f" {cleaned}" if cleaned else ""))
            doc.setdefault("bands", {})[dest.stem] = {"sources": read_filter_header(dest).get("Sources", ""), "cleaning": note}
            with open(args.apply / "created.txt", "a") as fh:
                fh.write(f"{dest.relative_to(ROOT)}\n")
        prov.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        added = [r[3].stem for r in items]
        _manifest(folder, added, set(added), [])
        write_filter_index(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
