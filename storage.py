"""Store completed graph turns and conversation history in a local SQLite database."""

import json
import sqlite3
from uuid import uuid4


class SessionStore:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL REFERENCES sessions(id),
                    number INTEGER NOT NULL,
                    request TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    state TEXT NOT NULL,
                    PRIMARY KEY (session_id, number)
                );
            """)

    def start(self) -> str:
        session_id = str(uuid4())
        with self.connection:
            self.connection.execute("INSERT INTO sessions VALUES (?)", (session_id,))
        return session_id

    def resume(self, session_id: str | None = None) -> str:
        if session_id is None:
            row = self.connection.execute(
                "SELECT id FROM sessions ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            return row[0] if row else self.start()

        row = self.connection.execute(
            "SELECT id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Сеанс {session_id} не найден.")
        return row[0]

    def history(self, session_id: str) -> list[tuple[str, str]]:
        return self.connection.execute(
            "SELECT request, answer FROM turns WHERE session_id = ? ORDER BY number",
            (session_id,),
        ).fetchall()

    def save(self, session_id: str, expected_turns: int, state: dict):
        snapshot = {key: value for key, value in state.items() if key != "history"}
        try:
            with self.connection:
                self.connection.execute(
                    "INSERT INTO turns VALUES (?, ?, ?, ?, ?)",
                    (
                        session_id, expected_turns + 1, state["request"], state["answer"],
                        json.dumps(snapshot, ensure_ascii=False),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError("Сеанс изменился. Повторите запрос с обновлённым контекстом.") from error
