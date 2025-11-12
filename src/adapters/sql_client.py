import os
import pyodbc
from dotenv import load_dotenv

load_dotenv()

DRIVER = "{ODBC Driver 17 for SQL Server}" # exact string you saw in print(pyodbc.drivers())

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
