"""Local SQLite reference. Caller supplies authenticated scope and reviewed options."""
from contextlib import contextmanager
from pathlib import Path
import secrets
import sqlite3
import sys


class Conflict(Exception):
    pass


class Store:
    def __init__(self, path):
        path = Path(path).resolve()
        if sys.platform == "win32" and path.drive.upper() != "D:":
            raise ValueError("D drive required")
        self.db = sqlite3.connect(path, isolation_level=None, timeout=5)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS generations(scope TEXT PRIMARY KEY, gen INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS prefs(
          scope TEXT, slot TEXT, value TEXT, PRIMARY KEY(scope,slot));
        CREATE TABLE IF NOT EXISTS turns(
          token TEXT PRIMARY KEY, scope TEXT, gen INTEGER, snapshot TEXT,
          slot TEXT, value TEXT, expires INTEGER);
        CREATE TABLE IF NOT EXISTS receipts(
          scope TEXT, request TEXT, token TEXT, PRIMARY KEY(scope,request));
        """)

    @contextmanager
    def write(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def generation(self, scope):
        row = self.db.execute("SELECT gen FROM generations WHERE scope=?", (scope,)).fetchone()
        return row[0] if row else 0

    def read(self, scope, slot):
        row = self.db.execute("SELECT value FROM prefs WHERE scope=? AND slot=?",
                              (scope, slot)).fetchone()
        return row[0] if row else None

    def issue(self, scope, snapshot, slot, value, now):
        if not all(isinstance(x, str) and x.strip() for x in (scope, snapshot, slot, value)):
            raise ValueError("missing context")
        token = secrets.token_urlsafe(24)
        with self.write():
            self.db.execute("DELETE FROM turns WHERE expires<=?", (now,))
            self.db.execute("INSERT INTO turns VALUES(?,?,?,?,?,?,?)",
                            (token, scope, self.generation(scope), snapshot, slot, value, now+120))
        return token

    def confirm(self, scope, snapshot, token, request, now, consent):
        if consent is not True or not request:
            raise Conflict("confirmation required")
        with self.write():
            prior = self.db.execute("SELECT token FROM receipts WHERE scope=? AND request=?",
                                    (scope, request)).fetchone()
            if prior:
                if prior[0] != token:
                    raise Conflict("request reused")
                return "duplicate"
            row = self.db.execute("""SELECT slot,value FROM turns WHERE token=? AND scope=?
                AND snapshot=? AND gen=? AND expires>?""",
                (token, scope, snapshot, self.generation(scope), now)).fetchone()
            if not row:
                raise Conflict("fresh turn required")
            self.db.execute("INSERT OR REPLACE INTO prefs VALUES(?,?,?)", (scope, *row))
            self.db.execute("INSERT INTO receipts VALUES(?,?,?)", (scope, request, token))
            self._advance(scope)
        return "accepted"

    def _advance(self, scope):
        self.db.execute("INSERT OR REPLACE INTO generations VALUES(?,?)",
                        (scope, self.generation(scope)+1))
        self.db.execute("DELETE FROM turns WHERE scope=?", (scope,))

    def erase(self, scope, slot):
        with self.write():
            self.db.execute("DELETE FROM prefs WHERE scope=? AND slot=?", (scope, slot))
            self._advance(scope)

    def close(self):
        self.db.close()
