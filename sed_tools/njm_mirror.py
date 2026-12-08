"""NJM, the SED_Tools data mirror: its address, and what this process knows about it.

The filter and spectra clients share this state, so an outage is reported once and every client
leaves NJM alone for ``NJM_PAUSE`` seconds.
"""

import logging
import os  # noqa: F401  (kept: older code star-imports this module)
import threading
from pathlib import Path, PurePath
from time import monotonic
from typing import Dict, Optional, Union

import requests
import urllib3

# Outage warnings are logged under the filter client's name.
logger = logging.getLogger(__name__)

BASE_URL = "https://data.nialljmiller.com/sed_tools"
USER_AGENT = "SED_Tools/1.0 (NJM Mirror)"
#: Seconds to wait for NJM to accept a connection: a mirror that is down fails fast.
NJM_CONNECT_TIMEOUT = 5.0
#: Seconds NJM is left alone after it stops answering.
NJM_PAUSE = 300
#: What FilterLibrary.facilities() and instruments() put in "errors" when NJM is down; api leaves it out of the failures.
NJM_NOT_LISTED = "NJM unavailable"


def cache_root(filter_root: "Union[str, Path]") -> "Path":  # quoted: filters.njm_catalogue re-exports it, signature as text
    """Where NJM catalogue files are cached for a filter root (beside ``atmospheres/``)."""
    return Path(filter_root).parent / "cache" / "njm"


def _status(exc: Exception) -> Optional[int]:
    """The HTTP status of a failed request, or None when there was no answer."""
    return getattr(getattr(exc, "response", None), "status_code", None)


def _body(response) -> bytes:
    """The response bytes as served (JSON is UTF-8 whatever the Content-Type says)."""
    content = getattr(response, "content", None)
    return content if isinstance(content, bytes) else response.text.encode("utf-8")


def _write_atomic(path: Path, data) -> None:
    """Write ``data`` (bytes, or text as UTF-8) whole, through a part file of its own (grids.spectrum_io's
    write_atomically): never a partial file."""
    from .grids.spectrum_io import write_atomically  # at call time: the grid clients import this module

    def write(part: str) -> None:
        if isinstance(data, bytes):
            Path(part).write_bytes(data)
        else:
            Path(part).write_text(data, encoding="utf-8")
    write_atomically(path, write)


def inside(folder: "Union[str, Path]", name: str, listing: str, *, nested: bool = False) -> Path:
    """Where ``name`` goes in ``folder``: ``folder/name``. ``name`` is a file or folder name read from ``listing`` (an
    index, a table or a directory listing: NJM's, or one read back from disk), so it is not trusted to stay there.

    ValueError naming the entry and the listing for a name that escapes ``folder`` as written: an absolute name,
    one with a ``..`` component, or one that names nothing (empty, ``.``). Where only a plain name belongs (an
    entry of a directory listing, a curve, a grid, a facility) a path separator is refused too; with ``nested`` a
    relative path below ``folder`` (``a/b.txt``) passes. Links are not followed: where the user's own links
    lead is the user's choice. Call it before anything the listing names is written.
    """
    text = name if isinstance(name, str) else ""
    parts = text.replace("\\", "/").split("/")
    escapes = text[:1] in ("/", "\\") or PurePath(text).anchor != "" or ".." in parts
    if escapes or all(part in ("", ".") for part in parts) or (len(parts) > 1 and not nested):
        raise ValueError(f"{listing} lists {name!r}, which is not the name of a file or folder inside {folder}; it "
                         "is refused, so that nothing is written outside that folder")
    return Path(folder, text)


def plain_reason(reason) -> str:
    """Why NJM could not be reached, in a few plain words rather than a raw exception's text."""
    status = _status(reason)
    if status is not None:  # NJM answered, but refused (a burst block, say)
        return f"HTTP {status}"
    text = str(reason)
    if len(text) <= 60 and "(" not in text:
        return text
    lowered = text.lower()
    if isinstance(reason, requests.exceptions.Timeout) or "timed out" in lowered:
        return "it did not answer in time"
    if isinstance(reason, requests.exceptions.SSLError):
        return "its certificate or TLS handshake failed"
    for words, plain in (("refused", "connection refused"), ("reset by peer", "connection reset"),
                         ("aborted", "connection reset"), ("no route", "no route to host"),
                         ("name or service not known", "host name not found"),
                         ("nodename nor servname", "host name not found"),
                         ("name resolution", "host name not found")):
        if words in lowered:
            return plain
    return "could not connect"


class _MirrorState:
    """What this process knows about NJM, shared by every NJM client."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.available = False  # a check or a request found NJM answering
        self.unverified_ssl = False  # NJM's certificate could not be verified; requests skip the check
        self.unreachable: Optional[str] = None  # why NJM is not asked, until `until` (monotonic())
        self.until = 0.0
        self.reported = False  # the current outage has been reported
        self.index: Optional[Dict] = None  # NJM's index.json, read at `index_read` (monotonic())
        self.index_read = 0.0


_STATE = _MirrorState()


def pause(reason: str, message: str, log: logging.Logger = logger) -> None:
    """Leave NJM alone for ``NJM_PAUSE`` seconds in this whole process; ``message`` is warned once per outage."""
    with _STATE.lock:
        _STATE.available = False
        _STATE.unreachable, _STATE.until = reason, monotonic() + NJM_PAUSE
        report, _STATE.reported = not _STATE.reported, True
    if report:
        log.warning(message)


def paused() -> bool:
    """Whether NJM stopped answering, in this process, less than ``NJM_PAUSE`` seconds ago."""
    with _STATE.lock:
        if _STATE.unreachable is not None and monotonic() >= _STATE.until:
            _STATE.unreachable = None
        return _STATE.unreachable is not None


def skip_ssl_verification(session: requests.Session) -> None:
    """Switch ``session`` to skip certificate checks, without urllib3's warning on every request."""
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    session.verify = False
