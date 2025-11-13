# src/adapters/sql_client.py
import os
import pyodbc
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional
from core.logger import get_logger

load_dotenv()
log = get_logger(__name__)

DRIVER = "{ODBC Driver 17 for SQL Server}"


def _dict_from_row(row) -> Dict[str, Any]:
    if row is None:
        return {}
    return {col: getattr(row, col) for col in row.cursor_description.keys()}


class SQLClient:

    def __init__(self):
        self.server = os.getenv("SQL_SERVER")
        self.database = os.getenv("SQL_DATABASE")
        self.username = os.getenv("SQL_USERNAME")
        self.password = os.getenv("SQL_PASSWORD")

        if not all([self.server, self.database, self.username, self.password]):
            raise RuntimeError("Missing SQL_* environment variables")

    def _connect(self):
        conn_str = (
            f"DRIVER={DRIVER};"
            f"SERVER=tcp:{self.server},1433;"
            f"DATABASE={self.database};"
            f"UID={self.username};PWD={self.password};"
            "Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
        )
        return pyodbc.connect(conn_str)

    def _query_scalar(self, sql, params=()):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            row = cur.fetchone()
            return row[0] if row else None

    def _query_one(self, sql, params=()):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            row = cur.fetchone()
            return _dict_from_row(row) if row else None

    def _query_all(self, sql, params=()):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
            return [_dict_from_row(r) for r in rows]

    # Business functions --------------------
    def get_available_copies_by_title(self, title: str) -> int:
        sql = """
            SELECT COUNT(*)
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND BA.IsAvailable = 1 AND BA.IsDeleted = 0
        """
        return int(self._query_scalar(sql, (title,)) or 0)

    def get_total_copies_by_title(self, title: str) -> int:
        sql = """
            SELECT COUNT(*)
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND BA.IsDeleted = 0
        """
        return int(self._query_scalar(sql, (title,)) or 0)

    def get_book_by_title(self, title: str):
        sql = "SELECT TOP 1 * FROM Book WHERE Title = ? AND IsActive = 1"
        return self._query_one(sql, (title,))

    def get_due_date_for_reader_title(self, reader_id: str, title: str):
        sql = """
            SELECT TOP 1 *
            FROM Reservation R
            JOIN Book B ON R.BookId = B.Id
            WHERE R.UserId = ? AND B.Title = ?
              AND R.IsActive = 1 AND R.CompletedDate IS NULL
        """
        return self._query_one(sql, (reader_id, title))

    def get_active_loans_for_reader(self, reader_id: str):
        sql = """
            SELECT *
            FROM Reservation R
            JOIN Book B ON R.BookId = B.Id
            WHERE R.UserId = ? AND R.IsActive = 1 AND R.CompletedDate IS NULL
        """
        return self._query_all(sql, (reader_id,))

    def get_due_date_by_title(self, title: str):
        sql = """
            SELECT TOP 1 *
            FROM Reservation R
            JOIN Book B ON R.BookId = B.Id
            WHERE B.Title = ?
              AND R.IsActive = 1
              AND R.CompletedDate IS NULL
            ORDER BY R.DueDate ASC
        """
        return self._query_one(sql, (title,))
