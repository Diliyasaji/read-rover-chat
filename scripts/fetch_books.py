#fetch_books.py
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from adapters.sql_client import get_connection

def fetch_books(limit=10):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT TOP (?) book_id, title, description FROM Books", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {"book_id": r[0], "title": r[1], "description": r[2]} 
        for r in rows
    ]

if __name__ == "__main__":
    data = fetch_books(5)
    for d in data:
        print(d)
