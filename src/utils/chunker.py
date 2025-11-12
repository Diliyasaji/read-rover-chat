from typing import List

def split_words(text: str, max_words: int = 100, overlap: int = 30) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+max_words]
        chunks.append(" ".join(chunk))
        i += max_words - overlap if max_words > overlap else max_words
    return chunks
