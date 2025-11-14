from __future__ import annotations
from typing import Dict, Optional, Callable, List
from pydantic import BaseModel
from dataclasses import dataclass
from src.core.logger import get_logger

log = get_logger(__name__)

class NodeExecutionError(Exception):
    pass

class GraphConfigError(Exception):
    pass

class NodeOutput(BaseModel):
    class Config:
        extra = "allow"

class BaseNode:
    name: str
    def __init__(self, name: str):
        self.name = name

    def process(self, state: BaseModel) -> NodeOutput:
        raise NotImplementedError

@dataclass
class Edge:
    dst: str
    predicate: Optional[Callable[[BaseModel], bool]] = None

class Engine:
    """
    Simple linear engine: entry node -> sequential per graph edges (no dynamic predicate logic).
    Graph is provided as dict(node_name -> list[Edge]).
    """
    def __init__(self, nodes: Dict[str, BaseNode], graph: Dict[str, List[Edge]], entry: str):
        self.nodes = nodes
        self.graph = graph
        self.entry = entry

    def run(self, state: BaseModel, max_steps: int = 50) -> BaseModel:
        current = self.entry
        steps = 0
        visited = []

        while current:
            if steps > max_steps:
                raise NodeExecutionError("Graph exceeded max steps.")

            steps += 1
            node = self.nodes.get(current)
            if not node:
                raise GraphConfigError(f"Node not found: {current}")

            log.info(f"Executing node {node.name}")
            state.active_node = node.name
            out = node.process(state)

            # Merge NodeOutput into state (set attributes)
            for k, v in out.dict(exclude_none=True).items():
                setattr(state, k, v)

            visited.append(node.name)
            state.visited_nodes = visited

            # Pick next (first) edge with predicate satisfied (or no predicate)
            next_node = None
            for edge in self.graph.get(current, []):
                if edge.predicate is None or edge.predicate(state):
                    next_node = edge.dst
                    break

            if not next_node:
                break

            current = next_node

        return state
