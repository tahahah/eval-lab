"""Local proof of atomic admission, not a provider billing or quota API."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier


def reserve(db: Path, attempt: str, max_cents: int) -> bool:
    """Use a single confirmed credit pool. Missing pool means unknown coverage."""
    assert max_cents > 0
    with closing(sqlite3.connect(db, timeout=5)) as connection, connection:
        # Check and reserve in one write. Duplicate attempts must not dispatch twice.
        cursor = connection.execute(
            """
            INSERT INTO holds (attempt, cents)
            SELECT ?, ? FROM budget
            WHERE cents >= ? + (SELECT COALESCE(SUM(cents), 0) FROM holds)
            ON CONFLICT (attempt) DO NOTHING
            """,
            (attempt, max_cents, max_cents),
        )
        return cursor.rowcount == 1


def check_admission(work: Path) -> None:
    db = work / "admission.sqlite"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE budget (id INTEGER PRIMARY KEY CHECK (id = 1), cents INTEGER NOT NULL);
            CREATE TABLE holds (attempt TEXT PRIMARY KEY, cents INTEGER NOT NULL CHECK (cents > 0));
            """
        )
        assert not reserve(db, "unknown", 1)
        connection.execute("INSERT INTO budget VALUES (1, 50)")

    gate = Barrier(2, timeout=5)

    def submit(attempt: str) -> bool:
        gate.wait()
        # Round $1/hour for 20 minutes up to a whole cent.
        return reserve(db, attempt, 34)

    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted = list(pool.map(submit, ("a", "b")))
    assert sum(accepted) == 1
    winner = "a" if accepted[0] else "b"
    assert not reserve(db, winner, 1)
    assert reserve(db, "fits", 16)
    assert not reserve(db, "over", 1)
    print("Atomic gate: 1 of 2 admitted, duplicate and unknown budget blocked")
