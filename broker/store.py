"""Atomic persistence for the simulator's small, self-contained state."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path


class StateStore:
    """Keep one JSON snapshot in a file-backed SQLite database.

    Each operation gets its own connection. A write locks the database before
    reading state, so concurrent broker instances cannot overwrite each
    other's updates. Readers see a complete committed snapshot.
    """

    def __init__(self, path: str | Path, initial: dict | None = None):
        if str(path) in {"", ":memory:"}:
            raise ValueError("StateStore requires a database file")
        self.path = path
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS broker_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    snapshot TEXT NOT NULL
                )
                """
            )
            if connection.execute("SELECT id FROM broker_state WHERE id = 1").fetchone() is None:
                if initial is None:
                    raise ValueError("Initial state is required for a new database")
                connection.execute(
                    "INSERT INTO broker_state (id, snapshot) VALUES (1, ?)",
                    (json.dumps(initial, separators=(",", ":"), allow_nan=False),),
                )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10, isolation_level=None)

    def read(self) -> dict:
        with closing(self._connect()) as connection:
            snapshot, = connection.execute("SELECT snapshot FROM broker_state WHERE id = 1").fetchone()
        return json.loads(snapshot)

    @contextmanager
    def update(self) -> Iterator[dict]:
        """Yield mutable state and commit it only when the operation succeeds."""
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            snapshot, = connection.execute("SELECT snapshot FROM broker_state WHERE id = 1").fetchone()
            state = json.loads(snapshot)
            yield state
            updated = json.dumps(state, separators=(",", ":"), allow_nan=False)
            if updated != snapshot:
                connection.execute("UPDATE broker_state SET snapshot = ? WHERE id = 1", (updated,))
