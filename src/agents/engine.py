from __future__ import annotations
from typing import Dict, Optional, Callable, List, Union, Any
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
    Graph execution engine with predicate-based routing.
    Supports both Edge objects and dict-based edge config.
    """
    def __init__(self, nodes: Dict[str, BaseNode], graph: Union[Dict[str, List[Edge]], Dict[str, List[Dict]]], entry: str):
        self.nodes = nodes
        self.entry = entry
        
        # Convert dict-based edges to Edge objects
        self.graph: Dict[str, List[Edge]] = {}
        for node_name, edges in graph.items():
            self.graph[node_name] = []
            for edge in edges:
                if isinstance(edge, Edge):
                    self.graph[node_name].append(edge)
                elif isinstance(edge, dict):
                    # Convert dict to Edge: {"to": "...", "pred": callable}
                    dst = edge.get("to")
                    pred = edge.get("pred")
                    self.graph[node_name].append(Edge(dst=dst, predicate=pred))
                else:
                    raise GraphConfigError(f"Invalid edge format: {edge}")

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
                try:
                    if edge.predicate is None or edge.predicate(state):
                        next_node = edge.dst
                        break
                except Exception as e:
                    log.error(f"Predicate error for edge {current} -> {edge.dst}: {e}")
                    # If predicate fails, try next edge
                    continue

            if not next_node:
                break

            current = next_node

        return state
