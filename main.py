# run.py
import os
import sys
import uvicorn

# ensure src is importable (works for local dev)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if __name__ == "__main__":
    # Prefer using the uvicorn CLI during development:
    #   python -m uvicorn app:app --reload
    # But this script allows launching programmatically (no reload).
    uvicorn.run("app:app", host="0.0.0.0", port=8000, log_level="info")
