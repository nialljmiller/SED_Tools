#!/usr/bin/env bash
# Rebuild every info.json from the archived SVO harvests and the committed inputs,
# then the SVO-compatible service catalogue.
# Run on NJM from the server checkout. The network is used for SVO's filter lists and when new references turn up.
set -euo pipefail
cd "$(dirname "$0")/.."
# SVO's stated detector types (filter_info/svo_detector_types.json), which check_manifests holds every served curve's
# label to (Niall, 21 Dec 2026): read again from SVO's list queries; if SVO cannot be asked, the stored copy is kept.
python3 -m filter_info.svo_detector_types update
# Every set's records must agree (sed_tools.filters.manifest.set_problems): its MESA index lists its
# curves, its manifest names it and declares no band outside the index (or SED_Tools 0.4.1 replaces
# its curves with SVO's), and no curve is of another set's instrument. Archive copies go under
# "archived_bands".
python3 -m filter_info.check_manifests data
# Every curve's labels keep SED_Tools' rules (sed_tools.filters.label_check): detector types and their
# sources in SED_Tools' words, components of known roles, an SVO filter-only curve labelled "filter", a
# curve equal to a registered component carrying that component's role, Sources one " | " list of
# distinct references, and one DetectorType for every served copy of the same curve.
python3 -m sed_tools.filters.label_check data/filters
python3 -m filter_info.svo_archive build source_evidence/svo-archive/parsed $(grep -v '^#' filter_info/svo_manifests.txt)
# Which SVO instruments each NJM instrument duplicates (generate_index.py lists them in index.json), from the served
# curves and SVO's archived filter lists, rebuilt here so it follows every curve change (Nill, 27 Nov 2026).
python3 -m filter_info.svo_instruments source_evidence/svo-archive/svo-live-2026-10-27-b00-lists filter_info/svo_instruments.json
python3 generate_index.py data
if [ -s filter_info/unresolved.txt ]; then
  python3 -m filter_info.references resolve
  python3 generate_index.py data
  echo "filter_info/references.json gained entries: commit it (author Niall Miller)."
fi
# The SVO-compatible service at /sed_tools/svo_fps/ reads only data/svo_fps/catalog.json.
python3 filter_expansion/svc/build_catalog.py
