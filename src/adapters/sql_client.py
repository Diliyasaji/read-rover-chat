import os
import pyodbc
import logging
from dotenv import load_dotenv
from typing import Optional, List, Dict, Any

load_dotenv()
logger = logging.getLogger(__name__)

DRIVER = "{ODBC Driver 17 for SQL Server}"


def _conn_str(server: str, database: str, user: str, pwd: str) -> str:
    return (
        f"DRIVER={DRIVER};"
        f"SERVER=tcp:{server},1433;"
        f"DATABASE={database};"
        f"UID={user};PWD={pwd};"
        "Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
    )


class SQLClient:
    """
    Lightweight SQL client wrapper used by tools and nodes.
    Requires env vars: SQL_SERVER, SQL_DATABASE, SQL_USERNAME, SQL_PASSWORD
    """

    def __init__(self):
        self.server = os.getenv("SQL_SERVER")
        self.db = os.getenv("SQL_DATABASE")
        self.user = os.getenv("SQL_USERNAME")
        self.pwd = os.getenv("SQL_PASSWORD")

        if not all([self.server, self.db, self.user, self.pwd]):
            raise RuntimeError("Missing SQL env vars")

    def _connect(self):
        return pyodbc.connect(_conn_str(self.server, self.db, self.user, self.pwd))

    def _scalar(self, sql: str, params=()):
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            row = cur.fetchone()
            return row[0] if row else None

    def get_available_copies_by_title(self, title: str) -> int:
        """Get available copies. Returns count for exact match, or -1 if multiple partial matches."""
        # First try exact match
        sql_exact = """
            SELECT COUNT(*)
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND BA.IsAvailable = 1 AND (BA.IsDeleted = 0 OR BA.IsDeleted IS NULL)
        """
        try:
            exact_count = int(self._scalar(sql_exact, (title,)) or 0)
            if exact_count > 0:
                return exact_count
            
            # If no exact match, try partial match with LIKE
            sql_partial = """
                SELECT COUNT(*)
                FROM BookAvailability BA
                JOIN Book B ON BA.BookId = B.Id
                WHERE B.Title LIKE ? AND BA.IsAvailable = 1 AND (BA.IsDeleted = 0 OR BA.IsDeleted IS NULL)
            """
            partial_count = int(self._scalar(sql_partial, (f'%{title}%',)) or 0)
            return partial_count
            
        except Exception as e:
            logger.exception("get_available_copies_by_title failed")
            return 0

    def get_total_copies_by_title(self, title: str) -> int:
        """Get total copies. Returns count for exact or partial match."""
        # First try exact match
        sql_exact = """
            SELECT COUNT(*)
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND (BA.IsDeleted = 0 OR BA.IsDeleted IS NULL)
        """
        try:
            exact_count = int(self._scalar(sql_exact, (title,)) or 0)
            if exact_count > 0:
                return exact_count
            
            # If no exact match, try partial match
            sql_partial = """
                SELECT COUNT(*)
                FROM BookAvailability BA
                JOIN Book B ON BA.BookId = B.Id
                WHERE B.Title LIKE ? AND (BA.IsDeleted = 0 OR BA.IsDeleted IS NULL)
            """
            return int(self._scalar(sql_partial, (f'%{title}%',)) or 0)
            
        except Exception as e:
            logger.exception("get_total_copies_by_title failed")
            return 0

    def get_due_date_for_user_title(self, user_id: str, title: str) -> Optional[Dict[str, Any]]:
        try:
            sql = """
                SELECT Id, DueDate, BookId, UserId
                FROM Reservation
                WHERE UserId = ? AND BookId IN (SELECT Id FROM Book WHERE Title = ?)
                AND StatusId != 3
            """
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql, (user_id, title))
                rows = cur.fetchall()
                return [dict(ReservationId=r[0], DueDate=str(r[1]), BookId=r[2], UserId=r[3]) for r in rows]
        except Exception:
            logger.exception("get_due_date_for_user_title failed")
            return []

    def get_due_date_by_title(self, title: str) -> Optional[List[Dict[str, Any]]]:
        try:
            sql = """
                SELECT Id, DueDate, BookId, UserId
                FROM Reservation
                WHERE BookId IN (SELECT Id FROM Book WHERE Title = ?) AND StatusId != 3
            """
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql, (title,))
                rows = cur.fetchall()
                return [dict(ReservationId=r[0], DueDate=str(r[1]), BookId=r[2], UserId=r[3]) for r in rows]
        except Exception:
            logger.exception("get_due_date_by_title failed")
            return []

    def get_active_loans_for_reader(self, reader_id: str) -> Optional[List[Dict[str, Any]]]:
        try:
            sql = """
                SELECT LoanId, DueDate, BookId
                FROM Loans
                WHERE ReaderId = ? AND Returned = 0
            """
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql, (reader_id,))
                rows = cur.fetchall()
                return [dict(LoanId=r[0], DueDate=str(r[1]), BookId=r[2]) for r in rows]
        except Exception:
            logger.exception("get_active_loans_for_reader failed or not available")
            return None
    
    def get_matching_titles(self, partial_title: str) -> List[Dict[str, Any]]:
        """Get all book titles matching partial search for clarification."""
        sql = """
            SELECT DISTINCT B.Title, B.Author, B.Id
            FROM Book B
            WHERE B.Title LIKE ?
            ORDER BY B.Title
        """
        try:
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute(sql, (f'%{partial_title}%',))
                rows = cur.fetchall()
                return [{'title': r[0], 'author': r[1], 'book_id': r[2]} for r in rows]
        except Exception as e:
            logger.exception("get_matching_titles failed")
            return []
