"""
Vector client module - redirects to cloud implementation for deployment.
This module serves as a compatibility layer for imports across the codebase.
For production/cloud deployment, all functionality is provided by vector_client_cloud.py
"""

# Import everything from the cloud client implementation (using relative import for Azure compatibility)
from .vector_client_cloud import (
    get_collection,
    query_collection_by_text,
    health_check,
    query,
    upsert,
)

# Re-export for compatibility
__all__ = [
    'get_collection',
    'query_collection_by_text',
    'health_check',
    'query',
    'upsert',
]

