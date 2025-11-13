# src/agents/engine.py
from __future__ import annotations
from typing import Dict, Optional, Callable, List
from pydantic import BaseModel
from dataclasses import dataclass
from core.logger import get_logger

log = get_logger(__name__)

# --- Errors ---
class NodeExecutionError(Exception):
    pass

class GraphConfigError(Exception):
    pass

# --- NodeOutput (generic pydantic model) ---
class NodeOutput(BaseModel):
    class Config:
        extra = "allow"

# Node interface
class BaseNode:
    name: str

    def __init__(self, name: str):
        self.name = name

    def process(self, state: BaseModel) -> NodeOutput:
        """
        Process the current state and return NodeOutput (pydantic model).
        Must be overridden by concrete nodes.
        """
        raise NotImplementedError

# Edge dataclass for graph config
@dataclass
class Edge:
    dst: str
    predicate: Optional[Callable[[BaseModel], bool]] = None

class Engine:
    """
    Declarative Engine that executes nodes according to edges.
    - nodes: mapping id -> BaseNode
    - graph: mapping src_id -> list[Edge]
    - entry: id of entry node
    """

    def __init__(self, nodes: Dict[str, BaseNode], graph: Dict[str, List[Edge]], entry: str):
        self.nodes = nodes
        self.graph = graph
        self.entry = entry

    def run(self, state: BaseModel, max_steps: int = 50) -> BaseModel:
        """
        Deterministic execution: start at `entry`, execute node.process(state),
        merge NodeOutput into state, then pick first outgoing edge whose predicate(state) is True or unconditional.
        Stops when no next node or when max_steps is reached.
        """
        current = self.entry
        steps = 0
        visited: List[str] = []

        while current:
            steps += 1
            if steps > max_steps:
                raise NodeExecutionError("Max graph steps exceeded")

            node = self.nodes.get(current)
            if node is None:
                raise GraphConfigError(f"Node not found: {current}")

            log.info("Executing node %s", node.name)
            try:
                out = node.process(state)
            except Exception as e:
                log.exception("Node %s failed", node.name)
                raise NodeExecutionError(f"Node {node.name} failed: {e}") from e

            # validate output type
            if not isinstance(out, NodeOutput):
                raise NodeExecutionError(f"Node {node.name} must return NodeOutput (pydantic)")

            # merge NodeOutput into state (pydantic-friendly)
            for k, v in out.dict(exclude_none=True).items():
                # if attribute exists on state, set it; otherwise attach dynamically
                if hasattr(state, k):
                    try:
                        setattr(state, k, v)
                    except Exception:
                        state.__dict__[k] = v
                else:
                    state.__dict__[k] = v

            visited.append(node.name)

            # evaluate outgoing edges
            edges = self.graph.get(current, [])
            next_node = None
            for edge in edges:
                pred = edge.predicate
                try:
                    take = True if pred is None else bool(pred(state))
                except Exception:
                    log.exception("Predicate evaluation failed for edge %s -> %s", current, edge.dst)
                    take = False
                if take:
                    next_node = edge.dst
                    break

            if not next_node:
                log.debug("No outgoing edge selected from node %s; terminating", node.name)
                break

            current = next_node

        log.info("Graph finished; visited nodes: %s", visited)
        return state
