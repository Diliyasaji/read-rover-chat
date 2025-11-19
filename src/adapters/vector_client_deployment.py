"""
Deployment-friendly ChromaDB client that avoids SQLite dependencies
Version: 2.0 - Updated for Azure deployment compatibility
"""

import os
import logging

logger = logging.getLogger(__name__)

# Check if we're in deployment mode
DEPLOYMENT_MODE = os.getenv("DEPLOYMENT_MODE", "false").lower() == "true"

if DEPLOYMENT_MODE:
    # Use HTTP-only client for deployment
    from .vector_client_cloud import query, upsert, health_check, get_collection
    logger.info("Using cloud-only ChromaDB client (no SQLite)")
else:
    # Use full ChromaDB client for development
    try:
        from .vector_client import query, upsert, health_check, get_collection
        logger.info("Using full ChromaDB client")
    except ImportError:
        # Fallback to cloud client if ChromaDB import fails
        from .vector_client_cloud import query, upsert, health_check, get_collection
        logger.warning("ChromaDB import failed, using cloud-only client")

# Export functions
__all__ = ['query', 'upsert', 'health_check', 'get_collection']