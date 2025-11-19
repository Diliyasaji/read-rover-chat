"""
Deployment-friendly ChromaDB client that avoids SQLite dependencies
Always uses HTTP-only cloud client to avoid SQLite/chromadb package issues in Azure
"""

import logging

logger = logging.getLogger(__name__)

# Always use HTTP-only client for maximum compatibility (works locally and in Azure)
from .vector_client_cloud import query, upsert, health_check, get_collection
logger.info("Using cloud-only ChromaDB client (no SQLite dependencies)")

# Export functions
__all__ = ['query', 'upsert', 'health_check', 'get_collection']