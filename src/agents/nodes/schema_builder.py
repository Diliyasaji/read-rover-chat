# src/agents/nodes/schema_builder.py
from agents.engine import BaseNode, NodeOutput
from agents.state import ChatState
from core.logger import get_logger
from typing import List, Dict, Any

log = get_logger(__name__)

def normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    md = item.get("metadata") or {}
    title = md.get("title") or item.get("title") or md.get("name")
    text = item.get("text") or md.get("description") or ""
    score = item.get("score") or item.get("distance") or 0.0
    return {"id": item.get("id"), "title": title, "text": text, "score": score, "metadata": md}

class SchemaBuilderNode(BaseNode):
    def __init__(self, name: str = "schema_builder"):
        super().__init__(name)

    def process(self, state: ChatState) -> NodeOutput:
        results = state.search_results or []
        normalized: List[Dict[str, Any]] = []
        seen = set()
        for r in results:
            n = normalize_item(r)
            t = (n.get("title") or "").strip().lower()
            if t and t in seen:
                continue
            if t:
                seen.add(t)
            normalized.append(n)
            if len(normalized) >= 5:
                break
        return NodeOutput.parse_obj({"schema_results": normalized})
