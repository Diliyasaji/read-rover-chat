"""Script to check database tables and correct table names"""

import os
import sys
sys.path.append('.')

from src.adapters.sql_client import SQLClient

def check_database_tables():
    print("=== Database Tables Check ===")
    
    try:
        sql_client = SQLClient()
        
        # Query to get all table names
        tables_query = """
        SELECT TABLE_NAME 
        FROM INFORMATION_SCHEMA.TABLES 
        WHERE TABLE_TYPE = 'BASE TABLE'
        ORDER BY TABLE_NAME
        """
        
        with sql_client._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(tables_query)
            tables = cursor.fetchall()
            
            print("Available tables:")
            for table in tables:
                print(f"  - {table[0]}")
                
        # Check specific table patterns
        availability_tables = [t[0] for t in tables if 'availab' in t[0].lower()]
        book_tables = [t[0] for t in tables if 'book' in t[0].lower()]
        
        print(f"\nTables with 'availab': {availability_tables}")
        print(f"Tables with 'book': {book_tables}")
        
        # Try some sample queries to see what works
        print("\n=== Sample Data Queries ===")
        
        # Try different table name variations
        possible_names = [
            "BookAvailability", 
            "BookAvailbility",  # Current typo
            "Book_Availability",
            "Books",
            "BookCopies"
        ]
        
        for table_name in possible_names:
            try:
                query = f"SELECT TOP 3 * FROM {table_name}"
                with sql_client._connect() as conn:
                    cursor = conn.cursor()
                    cursor.execute(query)
                    rows = cursor.fetchall()
                    columns = [desc[0] for desc in cursor.description]
                    
                    print(f"\nTable '{table_name}' exists! Columns: {columns}")
                    if rows:
                        print(f"Sample row: {dict(zip(columns, rows[0]))}")
                        
            except Exception as e:
                print(f"Table '{table_name}' not found: {str(e)[:100]}...")
                
    except Exception as e:
        print(f"Database connection error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_database_tables()