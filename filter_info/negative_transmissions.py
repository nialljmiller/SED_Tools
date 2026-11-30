"""A filter curve's negative transmission values are set to 0 (Nill, 30 Nov 2026: "Negatives -> 0").

A transmission below 0 is physically impossible; in the served curves it is measurement noise (Kanata/HONIR's IR
scans, IRTF/NSFCam, QUIJOTE/MFI). Every served curve and component curve gets the rule: only the transmission token of
those rows is rewritten, the header and other rows are kept. The original file is copied to the backup first, and
each band's provenance record (bands.<band>.cleaning, shown in info.json) says how many values were set to 0 and the
most negative value relative to the peak. ``problems`` is the guard filter_info.check_manifests runs.

  python3 -m filter_info.negative_transmissions DATA_DIR --dry-run
  python3 -m filter_info.negative_transmissions DATA_DIR --apply BACKUP_DIR
"""
import argparse
import json
import sys
from pathlib import Path

from .curated_sets import _backup

ROOT = Path(__file__).resolve().parent.parent
PROVENANCE = ROOT / "filter_expansion" / "provenance"
NOTE = ("{n} of {rows} transmission values below 0 (the lowest {low:.3g} of the peak), which a filter cannot have, set "
        "to 0 as measurement noise (Nill, 30 Nov 2026: \"Negatives -> 0\").")


def curves(filters):
    return sorted(filters.glob("*/*/*.dat")) + sorted(filters.glob("*/*/components/*/*.dat"))


def negatives(path):
    """[(line number, wavelength text, value)] of the data rows with a negative transmission, and the peak."""
    out, peak, rows = [], 0.0, 0
    for n, line in enumerate(path.read_text().split("\n")[1:], start=1):
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            t = float(parts[1])
        except ValueError:
            continue
        rows += 1
        peak = max(peak, t)
        if t < 0:
            out.append((n, parts[0], t))
    return out, peak, rows


def problems(filters):
    for path in curves(Path(filters)):
        neg, _, _ = negatives(path)
        if neg:
            yield f"{path}: {len(neg)} negative transmission values"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", type=Path, metavar="BACKUP_DIR")
    args = ap.parse_args(argv)
    filters = args.data_dir.resolve() / "filters"
    notes = {}
    for path in curves(filters):
        neg, peak, rows = negatives(path)
        if not neg:
            continue
        note = NOTE.format(n=len(neg), rows=rows, low=min(t for _, _, t in neg) / peak if peak > 0 else float("nan"))
        rel = path.relative_to(filters)
        print(f"{rel}: {note}")
        if not args.apply:
            continue
        _backup(path, args.apply, args.data_dir)
        lines = path.read_text().split("\n")
        for n, w, _ in neg:
            lines[n] = ",".join([w, "0"] + lines[n].split(",")[2:])
        path.write_text("\n".join(lines))
        if rel.parts[2] != "components":
            notes.setdefault(f"{rel.parts[0]}__{rel.parts[1]}", {})[path.stem] = note
    for name, bands in notes.items():
        prov = PROVENANCE / f"{name}.json"
        _backup(prov, args.apply, args.data_dir)
        doc = json.loads(prov.read_text()) if prov.is_file() else {"facility": name.split("__")[0],
                                                                    "instrument": name.split("__")[1], "bands": {}}
        for band, note in bands.items():
            entry = doc.setdefault("bands", {}).setdefault(band, {})
            old = entry.get("cleaning")
            entry["cleaning"] = note if not old else (old if note in old else f"{old} {note}")
        prov.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
