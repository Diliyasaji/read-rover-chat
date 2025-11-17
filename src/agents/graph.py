from langgraph.graph import StateGraph, END
from src.agents.state import ChatState
from src.agents.nodes.guardrail import GuardrailNode
from src.agents.nodes.router import RouterNode
from src.agents.nodes.clarifier import ClarifierNode
from src.agents.nodes.search import SearchNode
from src.agents.nodes.synthesizer import SynthesizerNode
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger

log = get_logger(__name__)


def build_graph():
    """Build LangGraph with all nodes and edges"""

    llm = AzureOpenAIClient()

    # Build nodes
    guardrail = GuardrailNode()
    router = RouterNode()
    clarifier = ClarifierNode()
    search = SearchNode(llm)
    synthesizer = SynthesizerNode(llm)

    workflow = StateGraph(ChatState)

    workflow.add_node("router", lambda state: router.process(state).dict(exclude_none=True))
    workflow.add_node("clarifier", lambda state: clarifier.process(state).dict(exclude_none=True))
    workflow.add_node("search", lambda state: search.process(state).dict(exclude_none=True))
    workflow.add_node("synthesizer", lambda state: synthesizer.process(state).dict(exclude_none=True))

    workflow.set_entry_point("router")

    # Normal edges
    workflow.add_edge("search", "synthesizer")
    workflow.add_edge("synthesizer", END)

    # Clarifier loop (retry max 4)
    workflow.add_conditional_edges(
        "clarifier",
        lambda state: (
            "end" if getattr(state, "retry_count", 0) >= 4 else
            "clarify" if getattr(state, "needs_clarification", False) else
            "search"
        ),
        {
            "clarify": "clarifier",
            "search": "search",
            "end": END
        }
    )

    # Router → clarifier OR end
    workflow.add_conditional_edges(
        "router",
        lambda state: "end" if getattr(state, "out_of_scope", False) else "clarifier",
        {"end": END, "clarifier": "clarifier"}
    )

    app = workflow.compile()

    # Try drawing graph
    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        with open("workflow_graph.png", "wb") as f:
            f.write(png_bytes)
    except:
        log.debug("Graph rendering unavailable")

    # Wrapper that fires guardrail BEFORE the workflow
    class GuardrailApp:
        def __init__(self, guardrail_node, compiled_app):
            self.guardrail = guardrail_node
            self.app = compiled_app

        def run(self, input_state, config=None):
            """Execute guardrail first, then workflow"""
            state = ChatState(**input_state) if isinstance(input_state, dict) else input_state
            
            if not hasattr(state, 'visited_nodes') or state.visited_nodes is None:
                state.visited_nodes = []

            # Guardrail
            try:
                log.info("→ Executing: guardrail")
                out = self.guardrail.process(state)
                for k, v in out.dict(exclude_none=True).items():
                    setattr(state, k, v)
                state.visited_nodes.append("guardrail")
            except Exception as e:
                log.error(f"Guardrail error: {e}")
                return state

            # Blocked
            if not getattr(state, "guardrail_passed", True):
                log.info("Guardrail blocked query")
                return state

            # Run LangGraph workflow - convert state to dict for invoke
            result = self.app.invoke(state.dict(), config)
            
            # Convert result back to ChatState
            if isinstance(result, dict):
                for k, v in result.items():
                    setattr(state, k, v)
            
            return state

    return GuardrailApp(guardrail, app)
