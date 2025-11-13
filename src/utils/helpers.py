"""Common utility functions for ReadRover Chat Service."""
import re
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path


def generate_id() -> str:
    """Generate a unique ID."""
    return str(uuid.uuid4())


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    if not text:
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\-\(\)]', '', text)
    
    return text


def extract_filename(file_path: str) -> str:
    """Extract filename without extension."""
    return Path(file_path).stem


def validate_environment_vars(required_vars: List[str]) -> Dict[str, Optional[str]]:
    """Validate that required environment variables are set."""
    import os
    missing = []
    present = {}
    
    for var in required_vars:
        value = os.getenv(var)
        if not value:
            missing.append(var)
        present[var] = value
    
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    
    return present


def safe_get(dictionary: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Safely get value from dictionary with nested key support."""
    keys = key.split('.')
    value = dictionary
    
    try:
        for k in keys:
            value = value[k]
        return value
    except (KeyError, TypeError):
        return default


def format_book_info(metadata: Dict[str, Any]) -> str:
    """Format book metadata for display."""
    title = metadata.get('title', 'Unknown Title')
    author = metadata.get('author', 'Unknown Author')
    category = metadata.get('category', 'Uncategorized')
    book_id = metadata.get('book_id', 'N/A')
    
    return f"{title} by {author} (Category: {category}, ID: {book_id})"


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate text to specified length."""
    if not text or len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix
