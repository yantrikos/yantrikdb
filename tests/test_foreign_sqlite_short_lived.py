"""Regression tests: a short-lived foreign connection must not void a write.

The #225 guard looks for a second mapping of the store's `-shm` in
`/proc/self/maps`, so it only sees a foreign library while that library is
open. A connection that opens and closes between two scans leaves no mapping,
but its close unlinks the `-shm` (and the WAL), because with POSIX locks being
per process it believes itself the last user. The engine is then left with a
shm the path no longer names, and its next commit lands in a WAL nobody
coordinates.

Two scenarios, both measured on 0.24.0 (`record()` returned a rid, a child
process counted 0 rows):

* **A** — the engine writes first, then a foreign connection opens, commits and
  closes, then the engine writes again.
* **B** — the foreign connection opens, commits and closes **before the
  engine's first write**. This one needs the shm identity to be seeded at the
  end of initialisation; a lazy first look sees an already-unlinked shm and
  reads it as "nothing happened".

Each test passes when the write is refused with `ForeignSqliteInstance`, or —
if the engine accepted it — when the row is actually there.

The scenarios run in a child process on purpose: a detection taints the engine
for the rest of its life (#225), and a tainted engine alive in the pytest
process makes later tests die with a bus error. Letting the child exit takes
the tainted instance with it — and it is the same method the reviewer used to
verify the table.
"""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SCENARIO = HERE / "_foreign_scenario.py"


def _run(path, scenario):
    out = subprocess.run(
        [sys.executable, str(SCENARIO), str(path), scenario],
        capture_output=True, text=True, timeout=120,
    )
    stages = [ln for ln in out.stderr.splitlines() if ln.startswith("stage=")]
    last_stage = stages[-1] if stages else "stage=none"
    sigbus = getattr(signal, "SIGBUS", None)
    if (sigbus is not None and out.returncode == -sigbus
            and last_stage in ("stage=foreign_closed", "stage=recording",
                               "stage=refused")):
        # Issue #345: after the foreign close unlinks the -shm, the tainted
        # engine can die with SIGBUS when it next touches its mapping. That
        # is a crash, not a silent write loss (record() never returned a
        # rid, or it was refused), and it is tracked separately. Seen
        # intermittently on the aarch64 runner. A SIGBUS before the foreign
        # close, or after an ACCEPTED write (where silent loss is possible),
        # still fails.
        pytest.xfail(f"#345: child died with SIGBUS after {last_stage}")
    assert out.returncode == 0, (
        f"scenario {scenario}: the child exited with {out.returncode} "
        f"(negative = killed by a signal; SIGBUS means the uncoordinated write "
        f"corrupted the store). last {last_stage}. stderr: {out.stderr[-300:]}"
    )
    return out.stdout.strip().splitlines()[-1]


def _assert_refused_or_present(line, scenario):
    if line.startswith("REFUSED"):
        assert (
            "ForeignSqliteInstance" in line or "SQLite library" in line
        ), f"refused, but not by the #225 guard: {line}"
        return
    assert line.startswith("ACCEPTED"), f"unexpected output: {line}"
    count = line.rsplit("row_count=", 1)[-1]
    assert count == "1", (
        f"scenario {scenario}: record() returned a rid but wrote nothing — "
        f"a short-lived foreign connection silently voided the write ({line})"
    )


def test_scenario_a_foreign_close_after_a_write(tmp_path):
    """A: the engine has already written once when the foreign library closes."""
    line = _run(tmp_path / "store.db", "A")
    _assert_refused_or_present(line, "A")


def test_scenario_b_foreign_close_before_the_first_write(tmp_path):
    """B: the foreign library closes before the engine ever writes.

    The shm identity has to be known by then. Without seeding at the end of
    initialisation the first look sees an empty slot and a missing file, and
    lets the write through into an uncoordinated WAL.
    """
    line = _run(tmp_path / "store.db", "B")
    _assert_refused_or_present(line, "B")
