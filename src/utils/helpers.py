import re
import uuid
from typing import Any, Dict, List, Optional
from pathlib import Path

def generate_id() -> str:
    """Generate a unique UUID string."""
    return str(uuid.uuid4())

def clean_text(text: str) -> str:
    """
    Normalize user text:
    - Remove excessive whitespace
    - Remove strange characters
    - Keep punctuation useful for LLMs
    """
    if not text:
        return ""

    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"[^\w\s\.\,\!\?\-\(\)]", "", text)
    return text

def extract_filename(file_path: str) -> str:
    """Returns filename without extension."""
    return Path(file_path).stem

def validate_environment_vars(required_vars: List[str]) -> Dict[str, Optional[str]]:
    """
    Verify required environment vars exist.
    Raises ValueError if any are missing.
    """
    import os

    present = {}
    missing = []

    for var in required_vars:
        value = os.getenv(var)
        if not value:
            missing.append(var)
        present[var] = value

    if missing:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}"
        )

    return present

def safe_get(dictionary: Dict[str, Any], key: str, default: Any = None) -> Any:
    """
    Safely retrieves nested dictionary values.
    Example:
        safe_get(obj, "a.b.c")
    """
    keys = key.split(".")
    value = dictionary

    try:
        for k in keys:
            value = value[k]
        return value
    except (KeyError, TypeError):
        return default

def format_book_info(metadata: Dict[str, Any]) -> str:
    """Create a readable representation of book metadata."""
    title = metadata.get("title", "Unknown Title")
    author = metadata.get("author", "Unknown Author")
    category = metadata.get("category", "Uncategorized")
    book_id = metadata.get("book_id", "N/A")

    return f"{title} by {author} (Category: {category}, ID: {book_id})"

def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate long text safely."""
    if not text or len(text) <= max_length:
        return text

    return text[: max_length - len(suffix)] + suffix
