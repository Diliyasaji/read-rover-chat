"""
Vector Search Node - Vaishnavi's Assignment
Purpose: Efficient vector search with anti-hallucination measures
"""
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
from typing import List, Dict, Any

log = get_logger(__name__)


class VectorSearchNode(BaseNode):
    """
    Vector database search handler:
    1. Perform semantic search in ChromaDB
    2. Apply relevance filtering (anti-hallucination)
    3. Return only high-confidence results
    4. Handle both book and documentation collections
    """
    
    def __init__(self, name="vector_search"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()
        
        # Anti-hallucination thresholds
        self.min_confidence_score = 0.7  # Minimum similarity score
        self.max_distance = 1.5  # Maximum distance threshold
        self.top_k = 5  # Number of results to retrieve
    
    def process(self, state: ChatState) -> NodeOutput:
        """
        Execute vector search based on intent and query.
        
        Returns:
            NodeOutput with:
            - vector_search_results: List of relevant documents
            - search_confidence: Overall confidence score
        """
        log.info(f"[VectorSearch] Executing search for intent: {state.detected_intent}")
        
        # Check if vector search was selected
        if "vector_search" not in state.selected_tools:
            log.info("[VectorSearch] Vector search not selected, skipping")
            return NodeOutput.parse_obj({
                "vector_search_results": [],
                "search_confidence": 0.0
            })
        
        # Determine search query
        search_query = self._prepare_search_query(state)
        
        if not search_query:
            log.warning("[VectorSearch] No valid search query found")
            return NodeOutput.parse_obj({
                "vector_search_results": [],
                "search_confidence": 0.0
            })
        
        # Determine which collection(s) to search
        collections = self._select_collections(state.detected_intent)
        
        # Perform search
        all_results = []
        
        for collection_name in collections:
            results = self._search_collection(
                collection_name=collection_name,
                query=search_query,
                intent=state.detected_intent
            )
            all_results.extend(results)
        
        # Apply anti-hallucination filtering
        filtered_results = self._filter_hallucinations(all_results)
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(filtered_results)
        
        log.info(f"[VectorSearch] Found {len(filtered_results)} high-confidence results (confidence: {confidence:.2f})")
        
        return NodeOutput.parse_obj({
            "vector_search_results": filtered_results,
            "search_confidence": confidence
        })
    
    def _prepare_search_query(self, state: ChatState) -> str:
        """
        Prepare the optimal search query from available state information.
        """
        # Priority order: rephrased_query > description > title > user_message
        
        if state.rephrased_query:
            return state.rephrased_query
        
        if state.description:
            return state.description
        
        if state.title:
            # For title searches, enhance with context
            query_parts = [state.title]
            if state.author:
                query_parts.append(f"by {state.author}")
            if state.category:
                query_parts.append(f"{state.category}")
            return " ".join(query_parts)
        
        # Fallback to original message
        return state.user_message
    
    def _select_collections(self, intent: UserIntent) -> List[str]:
        """
        Determine which ChromaDB collections to search based on intent.
        """
        # Documentation/policy queries search knowledge collection
        if intent in [UserIntent.DOCUMENTATION_QUERY, UserIntent.LIBRARY_POLICY, UserIntent.SYSTEM_HELP]:
            return ["readrover-knowledge"]
        
        # Book-related queries search books collection
        if intent in [
            UserIntent.BOOK_RECOMMENDATION,
            UserIntent.BOOK_SEARCH,
            UserIntent.BOOK_AVAILABILITY,
            UserIntent.COPY_COUNT
        ]:
            return ["readrover-books"]
        
        # General queries search both
        return ["readrover-books", "readrover-knowledge"]
    
    def _search_collection(
        self,
        collection_name: str,
        query: str,
        intent: UserIntent
    ) -> List[Dict[str, Any]]:
        """
        Search a specific ChromaDB collection.
        
        Returns:
            List of results with document, metadata, and distance
        """
        try:
            # Generate query embedding
            query_embedding = self.llm.embed_texts([query])[0]
            
            # Get collection
            collection = get_collection(collection_name)
            
            # Perform search
            raw_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            
            docs = raw_results.get("documents", [[]])[0]
            metas = raw_results.get("metadatas", [[]])[0]
            dists = raw_results.get("distances", [[]])[0]
            
            for doc, meta, dist in zip(docs, metas, dists):
                # Calculate confidence score (inverse of distance, normalized)
                confidence = max(0.0, 1.0 - (dist / 2.0))  # Normalize to 0-1 range
                
                formatted_results.append({
                    "document": doc,
                    "metadata": meta or {},
                    "distance": dist,
                    "confidence": confidence,
                    "collection": collection_name
                })
            
            return formatted_results
            
        except Exception as e:
            log.exception(f"[VectorSearch] Failed to search collection {collection_name}")
            return []
    
    def _filter_hallucinations(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply anti-hallucination filtering to search results.
        
        Filters:
        1. Remove results with distance > threshold
        2. Remove results with confidence < threshold
        3. Remove duplicate/very similar results
        4. Verify metadata completeness
        """
        filtered = []
        seen_documents = set()
        
        for result in results:
            # Filter 1: Distance threshold
            if result["distance"] > self.max_distance:
                log.debug(f"[VectorSearch] Filtered: distance {result['distance']:.2f} > {self.max_distance}")
                continue
            
            # Filter 2: Confidence threshold
            if result["confidence"] < self.min_confidence_score:
                log.debug(f"[VectorSearch] Filtered: confidence {result['confidence']:.2f} < {self.min_confidence_score}")
                continue
            
            # Filter 3: Duplicate detection (simple hash-based)
            doc_hash = hash(result["document"][:100])  # Hash first 100 chars
            if doc_hash in seen_documents:
                log.debug("[VectorSearch] Filtered: duplicate document")
                continue
            seen_documents.add(doc_hash)
            
            # Filter 4: Metadata completeness (for books)
            if result["collection"] == "readrover-books":
                metadata = result["metadata"]
                if not metadata.get("title") or not metadata.get("book_id"):
                    log.debug("[VectorSearch] Filtered: incomplete book metadata")
                    continue
            
            # Passed all filters
            filtered.append(result)
        
        # Sort by confidence (highest first)
        filtered.sort(key=lambda x: x["confidence"], reverse=True)
        
        # Limit to top results
        return filtered[:self.top_k]
    
    def _calculate_confidence(self, results: List[Dict[str, Any]]) -> float:
        """
        Calculate overall confidence score for the search results.
        
        Returns:
            Float between 0.0 and 1.0
        """
        if not results:
            return 0.0
        
        # Average confidence of top 3 results
        top_results = results[:3]
        avg_confidence = sum(r["confidence"] for r in top_results) / len(top_results)
        
        # Boost confidence if we have multiple high-quality results
        if len(results) >= 3 and avg_confidence > 0.8:
            return min(1.0, avg_confidence + 0.1)
        
        return avg_confidence
    
    def rerank_results(self, results: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        """
        Optional: Re-rank results using LLM for better relevance.
        This can be called by downstream nodes if needed.
        """
        # This would use an LLM to re-evaluate relevance
        # For now, just return results as-is
        return results
