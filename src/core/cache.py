"""Simple response cache for ReadRover to improve performance."""

import time
import hashlib
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class CacheEntry:
    """Cache entry with TTL."""
    response: Any
    timestamp: float
    ttl_seconds: int = 300  # 5 minutes default
    
    def is_expired(self) -> bool:
        return time.time() - self.timestamp > self.ttl_seconds

class ReadRoverCache:
    """Simple in-memory cache for frequent queries."""
    
    def __init__(self, max_size: int = 1000):
        self._cache: Dict[str, CacheEntry] = {}
        self._max_size = max_size
    
    def _generate_key(self, query: str, intent: str = None) -> str:
        """Generate cache key from query and intent."""
        cache_data = f"{query.lower().strip()}:{intent or ''}"
        return hashlib.md5(cache_data.encode()).hexdigest()[:16]
    
    def get(self, query: str, intent: str = None) -> Optional[Any]:
        """Get cached response if available and not expired."""
        key = self._generate_key(query, intent)
        
        if key in self._cache:
            entry = self._cache[key]
            if not entry.is_expired():
                print(f"🟢 Cache HIT for query: {query[:30]}...")
                return entry.response
            else:
                # Remove expired entry
                del self._cache[key]
                print(f"🟡 Cache EXPIRED for query: {query[:30]}...")
        
        print(f"🔴 Cache MISS for query: {query[:30]}...")
        return None
    
    def set(self, query: str, response: Any, intent: str = None, ttl_seconds: int = 300):
        """Cache response with TTL."""
        key = self._generate_key(query, intent)
        
        # Clean up if cache is full
        if len(self._cache) >= self._max_size:
            self._cleanup_expired()
            
            # If still full, remove oldest entry
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), 
                               key=lambda k: self._cache[k].timestamp)
                del self._cache[oldest_key]
        
        self._cache[key] = CacheEntry(
            response=response,
            timestamp=time.time(),
            ttl_seconds=ttl_seconds
        )
        print(f"💾 Cached response for: {query[:30]}... (TTL: {ttl_seconds}s)")
    
    def _cleanup_expired(self):
        """Remove all expired entries."""
        expired_keys = [
            key for key, entry in self._cache.items() 
            if entry.is_expired()
        ]
        for key in expired_keys:
            del self._cache[key]
        
        if expired_keys:
            print(f"🧹 Cleaned up {len(expired_keys)} expired cache entries")
    
    def clear(self):
        """Clear all cache entries."""
        self._cache.clear()
        print("🗑️  Cache cleared")
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_entries = len(self._cache)
        expired_entries = sum(1 for entry in self._cache.values() if entry.is_expired())
        
        return {
            "total_entries": total_entries,
            "active_entries": total_entries - expired_entries,
            "expired_entries": expired_entries,
            "cache_size_limit": self._max_size
        }

# Global cache instance
_cache = ReadRoverCache()

def get_cache() -> ReadRoverCache:
    """Get global cache instance."""
    return _cache