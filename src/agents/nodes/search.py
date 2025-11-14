from typing import List, Dict, Any
from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.core.logger import get_logger
from src.adapters.vector_client import get_collection
from src.adapters.azure_openai import AzureOpenAIClient

log = get_logger(__name__)

class SearchNode(BaseNode):
    def __init__(self, llm: AzureOpenAIClient = None, name: str = "search"):
        super().__init__(name)
        self.llm = llm or AzureOpenAIClient()
        self.collection_name = "readrover-books"
        self.top_k = 5

    def process(self, state: ChatState) -> NodeOutput:
        try:
            query = getattr(state, "description", None) or getattr(state, "user_message", "")
            if not query:
                return NodeOutput.parse_obj({"search_results": []})

            qv = self.llm.embed_texts([query])[0]
            col = get_collection(self.collection_name)
            res = col.query(query_embeddings=[qv], n_results=self.top_k)
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]

            results: List[Dict[str, Any]] = []
            for d, m in zip(docs, metas):
                results.append({
                    "document": d,
                    "metadata": m or {}
                })
            return NodeOutput.parse_obj({"search_results": results})
        except Exception as e:
            log.exception("SearchNode failed")
            return NodeOutput.parse_obj({"search_results": [], "search_error": str(e)})
