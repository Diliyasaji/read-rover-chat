import os, sys, pyodbc
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from adapters.sql_client import get_connection

try:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT TOP (5) name FROM sys.tables;")
    rows = cur.fetchall()
    print("✅ Connection successful! Tables:")
    for r in rows:
        print("-", r[0])
    conn.close()
except Exception as e:
    print("❌ Connection failed:", repr(e))
