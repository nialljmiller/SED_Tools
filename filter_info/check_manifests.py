"""Check every served filter set's records before a refresh: one rule, SED_Tools' own.

``sed_tools.filters.manifest.set_problems`` is the rule SED_Tools checks installed sets by: the MESA
index file ``<Facility>/<Instrument>/<Instrument>`` lists exactly the curves in the folder, less the
manifest's ``archived_bands``; ``manifest.json`` names its own folder and declares no band the index
does not list; and no set holds a curve of a source instrument another set is made from, or a copy of
any source's record it is not made from (one release filed in another's folder, as GAIA/GAIA held
GAIA/Gaia2m's Gbp_bright and Gbp_faint, and NOT/ALFOSC SVO's NOT/NOT filter list).  Which sets are made
from which source instruments is worked out from the served curves on every run
(``svo_instruments.claims``), not read from a file an ingest may have outdated.

A manifest band missing from the index file matters most: SED_Tools 0.4.1 downloads the curves the
index lists, then requires a curve for every band in ``manifest.json``, so it falls back to SVO,
which overwrites NJM's curves with SVO's copies under the same names and exits 1. Archive copies kept
beside the current curves (such as ``<band>_old``) stay out of the index file, so MESA does not load
them, and out of ``bands``: they go under ``archived_bands``, which the clients ignore.

Every band a manifest lists also needs a provider (filter_info.manifest_providers.problems, Nill's Q17 of
24 Nov 2026): a ``published_bands`` entry when its curve says what it contains, and, in a manifest that declares
components, a filter piece for a filter-only band. Without one, SED_Tools' filters-compose cannot provide the band.

What a manifest says a curve contains must not contradict its evidence (filter_info.components_corrections.problems,
Nill's Q33 of 25 Nov 2026): an assumed published_bands entry against a header naming the components, SVO components
against SVO's own Description.

No served curve's DetectorType may be behind the type SVO states (filter_info.svo_detector_types.problems, Niall's B of
21 Dec 2026): a curve that SED_Tools would relabel from SVO's stored list when it installs the set. Curves labelled from
SVO whose type SVO now states differently are reported as warnings.

A provenance ``svo_id`` with no record in NJM's SVO archive is reported as a warning (C, Niall, 28 Dec 2026):
compose.py ignores it, so the band loses its SVO match. 44 such IDs, guessed from folder names at ingest, left
SED_Tools without SVO's copies of builder sets while NJM was down. A warning, not an error: SVO also serves a few
filters that neither its list queries nor NJM's archive hold (KPNO/Mosaic.r).

Usage: python3 -m filter_info.check_manifests [DATA_DIR]   (default: data)
Prints every offending set and exits 1; prints a one-line summary and exits 0 otherwise.
"""
import json
import sys
from pathlib import Path

from sed_tools.filters.manifest import set_problems

from .compose import InfoSources
from .components_corrections import problems as components_problems
from .manifest_providers import problems as provider_problems
from .line1_fill import problems as line1_problems
from .negative_transmissions import problems as negative_problems
from .numeric_duplicates import problems as duplicate_problems
from .set_manifests import problems as manifest_missing
from .svo_detector_types import problems as detector_problems, reclassified

CLAIMS = Path(__file__).with_name("svo_instruments.json")
ROOT = Path(__file__).resolve().parent.parent


def served_claims(filters_dir):
    """Which SVO instruments each served set is made from, by ``svo_instruments.claims`` on the served
    curves themselves, so a stale ``svo_instruments.json`` cannot hide a product filed in another's set.
    Without the SVO archive (a checkout that is not NJM's) the committed file is used."""
    if not CLAIMS.is_file():
        return None
    recorded = json.loads(CLAIMS.read_text(encoding="utf-8"))
    lists, archive = ROOT / recorded.get("svo_list", "-"), ROOT / "source_evidence" / "svo-archive"
    if not (lists.is_dir() and archive.is_dir()):
        return recorded["instruments"]
    from .svo_instruments import claims, newest_votables, read_svo_lists
    return claims(Path(filters_dir), read_svo_lists(lists), newest_votables(archive))


def unarchived_svo_ids():
    """Each provenance ``svo_id`` that names no record in NJM's SVO archive (none outside NJM's checkout)."""
    sources = InfoSources(ROOT, references={})
    if not sources.svo_ids:
        return
    for path in sorted(sources.provenance_dir.glob("*.json")):
        bands = json.loads(path.read_text(encoding="utf-8")).get("bands") or {}
        for band, entry in sorted(bands.items()):
            svo_id = entry.get("svo_id") if isinstance(entry, dict) else None
            if svo_id and not sources.svo(svo_id):
                yield (f"{path}: {band} svo_id {svo_id} has no record in NJM's SVO archive, so compose.py ignores it; "
                       "correct it, set it to null, or archive SVO's record")


def problems(filters_dir, claims=None):
    """(set folder, message naming the file) for each way a served set's records disagree."""
    filters_dir = Path(filters_dir)
    for manifest in sorted(filters_dir.glob("*/*/manifest.json")):
        try:
            bands = json.loads(manifest.read_text(encoding="utf-8")).get("bands")
        except (OSError, ValueError, AttributeError) as exc:
            yield manifest.parent, f"{manifest} cannot be read ({exc})"
            continue
        if not isinstance(bands, list) or not all(isinstance(b, str) for b in bands):
            yield manifest.parent, f"{manifest}: 'bands' is not a list of band names"
        elif not any(manifest.parent.glob("*.dat")):
            yield manifest.parent, f"{manifest} declares {len(bands)} band(s) of a folder with no curves"
        else:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            for message in [*provider_problems(manifest.parent, doc), *components_problems(manifest.parent, doc)]:
                yield manifest.parent, message
    for instrument_dir in sorted(p for p in filters_dir.glob("*/*") if p.is_dir()):
        for message in set_problems(instrument_dir, claims):
            yield instrument_dir, message
    for message in manifest_missing(filters_dir):  # every set has a manifest (Nill, 30 Nov 2026, N7)
        yield Path(message.split(":")[0]), message
    for message in negative_problems(filters_dir):  # a filter cannot transmit less than 0 (Nill, 30 Nov 2026)
        yield Path(message.split(":")[0]).parent, message
    for message in detector_problems(filters_dir):  # no label behind SVO's stated type (Niall, 21 Dec 2026)
        yield Path(message.split(":")[0]).parent, message


def main(argv):
    data_dir = Path(argv[1] if len(argv) > 1 else "data")
    filters_dir = data_dir / "filters"
    if not filters_dir.is_dir():
        print(f"check_manifests: {filters_dir} is not a directory", file=sys.stderr)
        return 2
    claims = served_claims(filters_dir)
    found = list(problems(filters_dir, claims))
    # Two band names holding one curve at different decimal precision (Nill, 25 Nov 2026): reported, not yet fatal,
    # while the cases found are with Nill. Byte-identical copies are the 29 Oct dedupe's class.
    for message in line1_problems(filters_dir):  # line 1 complete (Nill, 30 Nov 2026): reported while cases are with Nill
        print(f"WARNING {message}", file=sys.stderr)
    for set_dir in sorted(p for p in filters_dir.glob("*/*") if p.is_dir()):
        manifest = set_dir / "manifest.json"
        doc = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        for message in duplicate_problems(set_dir, doc):
            print(f"WARNING {message}", file=sys.stderr)
    for message in reclassified(filters_dir):  # SVO changed its mind: reported while the cases are with Niall
        print(f"WARNING {message}", file=sys.stderr)
    for message in unarchived_svo_ids():  # an SVO match lost to a wrong ID (C, Niall, 28 Dec 2026)
        print(f"WARNING {message}", file=sys.stderr)
    for _, message in found:
        print(f"ERROR {message}", file=sys.stderr)
    checked = sum(1 for p in filters_dir.glob("*/*") if p.is_dir())
    if found:
        print(f"check_manifests: {len({where for where, _ in found})} of {checked} sets fail. A manifest band "
              "outside the index file makes SED_Tools 0.4.1 replace that set's curves with SVO's; a curve of "
              "another set's instrument mixes two releases in one set; a band without a provider cannot be composed; "
              "a label behind SVO's stated type is replaced on every user's copy. Fix them before refreshing.",
              file=sys.stderr)
        return 1
    print(f"check_manifests: all {checked} sets agree with their index files, manifests and claims")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
