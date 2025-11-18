"""Test the corrected book copy availability logic"""

import os
import sys
sys.path.append('.')

from src.adapters.sql_client import SQLClient

def test_book_copy_availability():
    print("=== Testing Book Copy Availability Logic ===")
    
    try:
        sql_client = SQLClient()
        
        # Test with actual book titles from database
        test_titles = ["1984", "The Thursday Murder Club", "12 Rules for Life"]
        
        for title in test_titles:
            print(f"\n--- Testing '{title}' ---")
            
            # Get available and total copies
            available = sql_client.get_available_copies_by_title(title)
            total = sql_client.get_total_copies_by_title(title)
            
            print(f"Available copies: {available}")
            print(f"Total copies: {total}")
            print(f"Status: {'Available' if available > 0 else 'Not Available'}")
            
            # Also show detailed breakdown
            with sql_client._connect() as conn:
                cursor = conn.cursor()
                
                # Get detailed copy information
                detail_query = """
                SELECT 
                    B.Title,
                    B.Id as BookId,
                    BA.Id as CopyId,
                    BA.BookCopyId,
                    BA.IsAvailable,
                    BA.IsDeleted
                FROM BookAvailability BA
                JOIN Book B ON BA.BookId = B.Id
                WHERE B.Title = ?
                ORDER BY BA.IsAvailable DESC, BA.Id
                """
                
                cursor.execute(detail_query, (title,))
                copies = cursor.fetchall()
                
                if copies:
                    print(f"Copy Details:")
                    for copy in copies[:5]:  # Show first 5 copies
                        copy_id, book_id, copy_ref, is_available, is_deleted = copy[2], copy[1], copy[3], copy[4], copy[5]
                        status = "Available" if is_available else "Checked Out"
                        if is_deleted:
                            status += " (Deleted)"
                        print(f"  Copy {copy_id} ({copy_ref}): {status}")
                    
                    if len(copies) > 5:
                        print(f"  ... and {len(copies) - 5} more copies")
                else:
                    print(f"  No copies found for '{title}'")
                    
        print(f"\n=== Testing with Known Available Book ===")
        # Find a book that definitely has available copies
        with sql_client._connect() as conn:
            cursor = conn.cursor()
            
            available_books_query = """
            SELECT TOP 3 
                B.Title,
                COUNT(*) as TotalCopies,
                SUM(CASE WHEN BA.IsAvailable = 1 THEN 1 ELSE 0 END) as AvailableCopies
            FROM BookAvailability BA
            JOIN Book B ON BA.BookId = B.Id
            WHERE (BA.IsDeleted = 0 OR BA.IsDeleted IS NULL)
            GROUP BY B.Title, B.Id
            HAVING SUM(CASE WHEN BA.IsAvailable = 1 THEN 1 ELSE 0 END) > 0
            ORDER BY AvailableCopies DESC
            """
            
            cursor.execute(available_books_query)
            available_books = cursor.fetchall()
            
            print("Books with available copies:")
            for book in available_books:
                title, total, available = book
                print(f"  '{title}': {available}/{total} available")
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_book_copy_availability()