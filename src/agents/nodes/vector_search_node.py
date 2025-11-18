from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.agents.intents import UserIntent
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger
from typing import List, Dict, Any

log = get_logger(__name__)


class VectorSearchNode(BaseNode):

    def __init__(self, name="vector_search"):
        super().__init__(name)
        self.llm = AzureOpenAIClient()

        self.min_confidence_score = 0.0
        self.max_distance = 3.0
        self.top_k = 5

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[VectorSearch] Executing search for intent: {state.detected_intent}")

        if "vector_search" not in state.selected_tools:
            log.info("[VectorSearch] Vector search not selected, skipping")
            return NodeOutput.parse_obj({
                "vector_search_results": [],
                "search_confidence": 0.0
            })

        search_query = self._prepare_search_query(state)

        if not search_query:
            log.warning("[VectorSearch] No valid search query found")
            return NodeOutput.parse_obj({
                "vector_search_results": [],
                "search_confidence": 0.0
            })

        collections = self._select_collections(state.detected_intent)

        all_results = []

        for collection_name in collections:
            results = self._search_collection(
                collection_name=collection_name,
                query=search_query,
                intent=state.detected_intent
            )
            all_results.extend(results)

        filtered_results = self._filter_hallucinations(all_results)

        confidence = self._calculate_confidence(filtered_results)

        log.info(f"[VectorSearch] Found {len(filtered_results)} high-confidence results (confidence: {confidence:.2f})")

        return NodeOutput.parse_obj({
            "vector_search_results": filtered_results,
            "search_confidence": confidence
        })

    def _prepare_search_query(self, state: ChatState) -> str:

        if state.rephrased_query:
            return state.rephrased_query

        if state.description:
            return state.description

        if state.title:
            query_parts = [state.title]
            if state.author:
                query_parts.append(f"by {state.author}")
            if state.category:
                query_parts.append(f"{state.category}")
            return " ".join(query_parts)

        return state.user_message

    def _select_collections(self, intent: UserIntent) -> List[str]:
        if intent in [UserIntent.DOCUMENTATION_QUERY, UserIntent.LIBRARY_POLICY, UserIntent.SYSTEM_HELP]:
            return ["readrover-knowledge"]

        if intent in [
            UserIntent.BOOK_RECOMMENDATION,
            UserIntent.BOOK_SEARCH,
            UserIntent.BOOK_AVAILABILITY,
            UserIntent.COPY_COUNT
        ]:
            return ["readrover-books"]

        return ["readrover-books", "readrover-knowledge"]

    def _search_collection(
        self,
        collection_name: str,
        query: str,
        intent: UserIntent
    ) -> List[Dict[str, Any]]:
        try:
            query_embedding = self.llm.embed_texts([query])[0]

            collection = get_collection(collection_name)

            raw_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k,
                include=["documents", "metadatas", "distances"]
            )

            formatted_results = []

            docs = raw_results.get("documents", [[]])[0]
            metas = raw_results.get("metadatas", [[]])[0]
            dists = raw_results.get("distances", [[]])[0]

            for doc, meta, dist in zip(docs, metas, dists):
                confidence = max(0.0, 1.0 - (dist / 2.0))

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
        filtered = []
        seen_documents = set()
        
        log.info(f"[VectorSearch] Filtering {len(results)} raw results")

        for i, result in enumerate(results):
            log.debug(f"[VectorSearch] Result {i}: distance={result.get('distance', 0):.2f}, confidence={result.get('confidence', 0):.2f}")
            
            if result["distance"] > self.max_distance:
                log.info(f"[VectorSearch] Filtered result {i}: distance {result['distance']:.2f} > {self.max_distance}")
                continue

            if result["confidence"] < self.min_confidence_score:
                log.info(f"[VectorSearch] Filtered result {i}: confidence {result['confidence']:.2f} < {self.min_confidence_score}")
                continue

            doc_hash = hash(result["document"][:100])
            if doc_hash in seen_documents:
                log.debug("[VectorSearch] Filtered: duplicate document")
                continue
            seen_documents.add(doc_hash)

            if result["collection"] == "readrover-books":
                metadata = result["metadata"]
                if not metadata.get("title") or not metadata.get("book_id"):
                    log.info(f"[VectorSearch] Filtered result {i}: incomplete metadata (title={metadata.get('title')}, book_id={metadata.get('book_id')})")
                    continue

            filtered.append(result)

        filtered.sort(key=lambda x: x["confidence"], reverse=True)
        
        log.info(f"[VectorSearch] Kept {len(filtered)} results after filtering")

        return filtered[:self.top_k]

    def _calculate_confidence(self, results: List[Dict[str, Any]]) -> float:
        if not results:
            return 0.0

        top_results = results[:3]
        avg_confidence = sum(r["confidence"] for r in top_results) / len(top_results)

        if len(results) >= 3 and avg_confidence > 0.8:
            return min(1.0, avg_confidence + 0.1)

        return avg_confidence

    def rerank_results(self, results: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        return results