"""Combine filter sets into one MESA-compatible set: a directory of ``*.dat`` curves and the index file listing them."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from .manifest import COMPONENTS_DIR, archived_bands, index_listing, is_auxiliary_path, write_filter_index
from .curve_metadata import _read_curve, copy_filter_file, migrate_filter_file  # noqa: F401 (star-import surface)
from ..cube.model import FILTER_DIR_DEFAULT

PathLike = Union[str, os.PathLike[str]]

logger = logging.getLogger(__name__)


def find_filter_sets(base_dir: Optional[PathLike] = None) -> List[Path]:
    """Find local filter-set directories containing ``*.dat`` files."""
    root = Path(base_dir) if base_dir is not None else FILTER_DIR_DEFAULT
    return [path for path in sorted(root.rglob("*"))
            if path.is_dir() and not is_auxiliary_path(path, root, dirs=(COMPONENTS_DIR,))
            and any(child.is_file() and child.suffix.lower() == ".dat" for child in path.iterdir())]


def resolve_output_path(
    output: PathLike,
    base_dir: PathLike,
    *,
    facility: Optional[str] = None,
    instrument: Optional[str] = None,
) -> Path:
    """Resolve a friendly output name into a filter-set directory path."""
    output_path = Path(output)
    root = Path(base_dir)

    if output_path.is_absolute():
        return output_path
    if facility or instrument:
        return root / (facility or "Combined") / (instrument or output_path.name)
    if len(output_path.parts) == 1:
        return root / "Combined" / output_path.name
    return root / output_path


def resolve_filter_sources(source: PathLike, base_dir: PathLike) -> List[Path]:
    """Resolve one input into concrete ``*.dat`` files."""
    source_path = Path(source)
    root = Path(base_dir)
    candidates = [source_path] if source_path.is_absolute() else [source_path, root / source_path]

    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() == ".dat":
            return [candidate]
        if candidate.is_dir():
            files = _set_curves(candidate)
            if files:
                return files

            child_dirs = sorted(child for child in candidate.iterdir() if child.is_dir())
            if len(child_dirs) == 1:
                nested = resolve_filter_sources(child_dirs[0], root)
                if nested:
                    return nested

    raise FileNotFoundError(f"Could not find .dat filters for input: {source}")


def _set_curves(directory: Path) -> List[Path]:
    """The curves its MESA index file lists (every ``*.dat`` without one), less its ``archived_bands``.

    Other curve files beside the set, such as NJM's ``_svo`` and ``_old`` copies, are left out with a warning.
    """
    present = sorted(child for child in directory.iterdir()
                     if child.is_file() and child.suffix.lower() == ".dat")
    archived = archived_bands(directory)
    current = [path for path in present if path.stem not in archived]
    listed = index_listing(directory)
    if listed is None:
        return current
    missing = [name for name in listed if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{directory / directory.name} lists {', '.join(missing)}, not found in {directory}; "
            "restore the files or correct the index file")
    unlisted = [path.name for path in current if path.name not in listed]
    if unlisted:
        logger.warning("%s: leaving out %s, which its index file %s does not list",
                       directory, ", ".join(unlisted), directory.name)
    return [path for path in current if path.name in listed]


def mesa_band_name(file_name: str) -> str:
    """The name MESA gives a curve's band: its file name up to the first dot (``g.x.dat`` and ``g.y.dat`` are both
    ``g``)."""
    return file_name.split(".", 1)[0]


def _place(directory: Path, name: str, source_file: Path, written: Sequence[str]) -> Optional[Path]:
    """Where ``source_file`` goes in ``directory`` under the file name ``name``: that file when no curve there has
    its name or its MESA band name (:func:`mesa_band_name`), its own earlier copy when one has, None when another
    curve holds the band (:func:`_taken`)."""
    target = directory / name
    holders = [target] if target.exists() else _band_holders(directory, name)  # exists: also in another case
    if not holders:
        return target
    return None if _taken(holders[0], source_file, written) else holders[0]


def _band_holders(directory: Path, name: str) -> List[Path]:
    """The curves in ``directory`` that MESA would name as it names the file ``name``."""
    return sorted(child for child in directory.iterdir()
                  if child.suffix.lower() == ".dat" and mesa_band_name(child.name) == mesa_band_name(name))


def unique_filter_target(output_dir: Path, source_file: Path, written: Sequence[str] = ()) -> Path:
    """The output name of a curve whose own band name is taken: ``<facility>_<instrument>_<band>``, then
    ``..._2``, ..., the first whose band no other curve holds (:func:`_place`)."""
    parent_names = [parent.name for parent in source_file.parents[:2] if parent.name]
    prefix = "_".join(reversed(parent_names))
    stem = f"{prefix}_{source_file.stem}" if prefix else source_file.stem
    # MESA names a band after the text before the first dot of its file name
    # (Cameras/Sony.A200 would give "Cameras_Sony"), so the name made here has
    # none: "." becomes "p", as in component_sources._original.safe_band.
    stem = stem.replace(".", "p")
    target = _place(output_dir, f"{stem}{source_file.suffix}", source_file, written)
    counter = 2
    while target is None:
        target = _place(output_dir, f"{stem}_{counter}{source_file.suffix}", source_file, written)
        counter += 1
    return target


def _taken(target: Path, source_file: Path, written: Sequence[str]) -> bool:
    """Whether the curve file ``target`` holds another curve than ``source_file``: one this run wrote (``written``),
    or other samples.  A file an earlier run left with the same samples is ``source_file``'s own copy, used again."""
    return target.resolve() != source_file.resolve() and (
        target.name in written or not all(map(np.array_equal, _read_curve(target), _read_curve(source_file))))


def combine_filter_sets(
    output: PathLike,
    inputs: Sequence[PathLike],
    *,
    filter_root: Optional[PathLike] = None,
    facility: Optional[str] = None,
    instrument: Optional[str] = None,
    on_conflict: str = "rename",
) -> Path:
    """Combine filter files or filter-set directories into one filter set.

    A directory gives the curves its MESA index file lists (every ``*.dat``
    without one), less its manifest's ``archived_bands``.  A curve whose band
    name, as MESA reads it (:func:`mesa_band_name`), another curve holds is
    renamed, replaces it or stops (``on_conflict``: ``"rename"``,
    ``"overwrite"`` or ``"error"``; ValueError for another word);
    run again, each curve finds its own earlier copy and adds nothing.
    The set is assembled beside the output folder and put in its place only
    when complete: a combine that fails leaves the output as it was.
    """
    mode = on_conflict.lower()
    if mode not in ("rename", "overwrite", "error"):
        raise ValueError("on_conflict must be one of: 'rename', 'overwrite', 'error'")
    root = Path(filter_root) if filter_root is not None else FILTER_DIR_DEFAULT
    output_dir = resolve_output_path(output, root, facility=facility, instrument=instrument)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".combine-", dir=output_dir.parent) as tmp:
        staging = Path(tmp) / output_dir.name  # named as the output, so its index file already is
        if output_dir.is_dir():
            shutil.copytree(output_dir, staging, copy_function=shutil.copy2)
        else:
            staging.mkdir()
        copied: List[str] = []
        for source in inputs:
            for source_file in resolve_filter_sources(source, root):
                target = _place(staging, source_file.name, source_file, copied)
                if target is None and mode == "error":
                    raise FileExistsError(f"Filter name conflict while combining: {source_file.name}")
                if target is None and mode == "rename":
                    target = unique_filter_target(staging, source_file, copied)
                if target is None:  # overwrite: the curve takes the band from every curve holding it
                    for holder in _band_holders(staging, source_file.name):
                        holder.unlink()
                    target = staging / source_file.name
                copy_filter_file(source_file, target)
                copied.append(target.name)
        if not copied:
            raise ValueError("No .dat filter files were found in the supplied inputs")
        write_filter_index(staging)  # named after the folder, where MESA opens it
        previous = Path(tmp) / ".previous"
        if output_dir.exists():
            output_dir.rename(previous)
        try:
            staging.rename(output_dir)
        except OSError:
            if previous.exists():
                previous.rename(output_dir)
            raise
    return output_dir

