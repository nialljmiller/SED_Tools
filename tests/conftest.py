"""pytest glue: the ``rows`` fixture every area test takes (support.Rows), the shell variables the tests must not
depend on, and the line saying how golden compared."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Before sed_tools is imported (its default folders are read then): a data folder set in the shell would change the
# recorded call signatures, forced colours the help texts, and a terminal's width every wrapped line. A row that
# needs one of these sets it itself.
for _name in ("SED_DATA_DIR", "SED_STELLAR_DIR", "SED_FILTER_DIR", "FORCE_COLOR", "PYTHON_COLORS"):
    os.environ.pop(_name, None)
os.environ["COLUMNS"] = "80"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from support import Rows  # noqa: E402


@pytest.fixture
def rows(subtests, tmp_path_factory, capsys, caplog):
    """Run a table's rows as named subtests, each isolated as a test of its own."""
    return Rows(subtests, tmp_path_factory, capsys, caplog)


def pytest_terminal_summary(terminalreporter):
    """When golden ran: one line saying whether it compared byte for byte or with tolerance."""
    golden = sys.modules.get("test_golden")
    if golden is not None:
        terminalreporter.write_line(golden.mode_line())
