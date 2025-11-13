# src/adapters/sql_client.py
import os
import pyodbc
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional
from core.logger import get_logger

load_dotenv()
log = get_logger(__name__)

DRIVER = "{ODBC Driver 17 for SQL Server}" 

def get_connection():
    server   = os.environ.get("SQL_SERVER", "").strip()
    database = os.environ.get("SQL_DATABASE", "").strip()
    uid      = os.environ.get("SQL_USERNAME", "").strip()
    pwd      = os.environ.get("SQL_PASSWORD", "").strip()

    print(">> pyodbc.drivers():", pyodbc.drivers())
    print(">> Using DRIVER   :", DRIVER)
    print(">> SERVER         :", server)
    print(">> DATABASE       :", database)
    print(">> UID            :", uid)

    if not (server and database and uid and pwd):
        raise RuntimeError("Missing one or more .env vars: SQL_SERVER, SQL_DATABASE, SQL_USERNAME, SQL_PASSWORD")

    conn_str = (
        f"DRIVER={DRIVER};"
        f"SERVER=tcp:{server},1433;"
        f"DATABASE={database};"
        f"UID={uid};PWD={pwd};"
        "Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
    )
    return pyodbc.connect(conn_str)
