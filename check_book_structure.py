"""Script to check Book table structure"""

import os
import sys
sys.path.append('.')

from src.adapters.sql_client import SQLClient

def check_book_table_structure():
    print("=== Book Table Structure ===")
    
    try:
        sql_client = SQLClient()
        
        # Check Book table structure
        with sql_client._connect() as conn:
            cursor = conn.cursor()
            
            # Get Book table columns
            cursor.execute("SELECT TOP 3 * FROM Book")
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            
            print(f"Book table columns: {columns}")
            if rows:
                print(f"Sample Book row: {dict(zip(columns, rows[0]))}")
                
            # Check if there's a Title column
            print(f"\nLooking for Title/Name field in Book table...")
            if 'Title' in columns:
                print("✓ Found 'Title' column")
            elif 'Name' in columns:
                print("✓ Found 'Name' column")
            elif 'BookName' in columns:
                print("✓ Found 'BookName' column")
            else:
                print("❌ No obvious title field found")
                
            # Test availability query structure
            print(f"\n=== Testing Corrected Query Structure ===")
            
            # Try a proper join query
            test_query = """
            SELECT COUNT(*) as available_count
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND BA.IsAvailable = 1 AND BA.IsDeleted = 0
            """
            
            cursor.execute(test_query, ("Harry Potter",))
            result = cursor.fetchone()
            print(f"Available copies of 'Harry Potter': {result[0] if result else 0}")
            
            # Check total copies
            total_query = """
            SELECT COUNT(*) as total_count
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE B.Title = ? AND BA.IsDeleted = 0
            """
            
            cursor.execute(total_query, ("Harry Potter",))
            result = cursor.fetchone()
            print(f"Total copies of 'Harry Potter': {result[0] if result else 0}")
            
            # Check some actual titles in database
            titles_query = "SELECT DISTINCT TOP 5 Title FROM Book ORDER BY Title"
            cursor.execute(titles_query)
            titles = cursor.fetchall()
            print(f"\nSample titles in database: {[t[0] for t in titles]}")
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_book_table_structure()