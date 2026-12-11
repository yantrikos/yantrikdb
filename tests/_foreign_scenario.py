"""Run one foreign-connection scenario in a throwaway process.

Why a child process: a detected foreign connection taints the engine instance
for the rest of its life (issue #225 — its shm mapping points at a file that no
longer exists). Keeping that engine alive in the pytest process makes later
tests crash with a bus error; letting the child exit takes the tainted engine
with it. It is also how the reviewer verified the scenarios.

Usage: python _foreign_scenario.py <store path> <A|B>
Prints exactly one line:
  REFUSED: <ExceptionType>: <message>
  ACCEPTED: rid=<8 chars> row_count=<n>
"""

import os
import sqlite3
import subprocess
import sys

import yantrikdb

DIM = 8
VEC = [1.0] + [0.0] * (DIM - 1)


def stage(name: str) -> None:
    """Mark progress on stderr, flushed, so a crash still says how far it got."""
    print(f"stage={name}", file=sys.stderr, flush=True)


def main() -> int:
    path, scenario = sys.argv[1], sys.argv[2]
    db = yantrikdb.YantrikDB(path, DIM)
    stage("opened")

    def record(text):
        return db.record(text, "semantic", 0.5, 0.0, 86400.0, {}, VEC,
                         "default", 0.8, "general", "user", None)

    if scenario == "A":
        record("warm")  # the store is in WAL mode, the shm exists

    # A second SQLite library opens the store, commits, and closes. Its close
    # unlinks the -shm (and the WAL) because it believes itself the last user.
    con = sqlite3.connect(path)
    con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('probe', 'x')")
    con.commit()
    con.close()
    stage("foreign_closed")

    stage("recording")
    try:
        rid = record("after the foreign close")
    except Exception as exc:  # noqa: BLE001 — a refusal is a valid outcome
        stage("refused")
        print(f"REFUSED: {type(exc).__name__}: {str(exc)[:120]}")
        sys.stdout.flush()
        # A refusal means the engine detected the foreign close and is now
        # tainted: its shm mapping points at an unlinked file. A normal
        # interpreter exit runs its destructors, SQLite's close touches that
        # mapping, and the process can die with SIGBUS after the line above
        # (issue #345). Leave without destructors, as the accepted path does.
        os._exit(0)

    stage("accepted")
    code = ("import sqlite3,sys;"
            "c=sqlite3.connect(f'file:{sys.argv[1]}?mode=ro',uri=True);"
            "print(c.execute('SELECT COUNT(*) FROM memories WHERE rid=?',"
            "(sys.argv[2],)).fetchone()[0])")
    out = subprocess.run([sys.executable, "-c", code, path, rid],
                         capture_output=True, text=True)
    count = out.stdout.strip() if out.returncode == 0 else f"child_rc={out.returncode}"
    print(f"ACCEPTED: rid={rid[:8]} row_count={count}")
    sys.stdout.flush()
    # Leave without running destructors: after a detection the engine still
    # maps a shm that no longer exists, and SQLite's close path touches it —
    # SIGBUS at exit, unrelated to the write being tested. Issue #225 documents
    # that the instance needs a reopen, not a clean shutdown.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
