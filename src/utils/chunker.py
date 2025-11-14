from typing import List

def split_words(text: str, max_words: int = 100, overlap: int = 30) -> List[str]:
    """
    Splits large text into overlapping word chunks.
    
    Args:
        text: Input text.
        max_words: Max words per chunk.
        overlap: Words to overlap between chunks.

    Returns:
        List of text chunks.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max_words - overlap if max_words > overlap else max_words

    i = 0
    while i < len(words):
        chunk = words[i:i + max_words]
        chunks.append(" ".join(chunk))
        i += step

    return chunks
