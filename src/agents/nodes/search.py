# src/agents/nodes/search.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from core.logger import get_logger

log = get_logger(__name__)

class SearchNode(BaseNode):
    def __init__(self, pipeline, name: str = "search"):
        super().__init__(name)
        self.pipeline = pipeline

    def process(self, state: ChatState) -> NodeOutput:
        # What user said
        query = state.user_message or ""

        # If the router extracted title/category/description use that
        title = state.title
        category = state.category
        description = state.description or query

        try:
            results = self.pipeline.search(
                query=description,
                title=title,
                category=category,
                top_k=5
            )

            log.info("SearchNode: %d results", len(results))

            return NodeOutput.parse_obj({
                "search_results": results
            })

        except Exception as e:
            log.exception("SearchNode failed: %s", e)
            return NodeOutput.parse_obj({
                "search_results": [],
                "search_error": str(e)
            })
