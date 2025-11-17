from langgraph.graph import StateGraph, END
from src.agents.state import ChatState
from src.agents.nodes.guardrail import GuardrailNode
from src.agents.nodes.input_guardrails import InputGuardrailsNode
from src.agents.nodes.router import RouterNode
from src.agents.nodes.clarifier import ClarifierNode
from src.agents.nodes.clarifier_node import ClarifierNode as EnhancedClarifierNode
from src.agents.nodes.tool_executor import ToolExecutorNode
from src.agents.nodes.sql_query import SQLQueryNode
from src.agents.nodes.vector_search_node import VectorSearchNode
from src.agents.nodes.search import SearchNode
from src.agents.nodes.synthesizer import SynthesizerNode
from src.agents.nodes.output_formatter import OutputFormatterNode
from src.agents.nodes.output_guardrails import OutputGuardrailsNode
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.logger import get_logger

log = get_logger(__name__)


def build_graph():
    """Build LangGraph with all NEW specialized nodes"""

    llm = AzureOpenAIClient()

    # Build all nodes (Team assignments in comments)
    input_guardrails = InputGuardrailsNode()  # Diliya
    router = RouterNode()
    enhanced_clarifier = EnhancedClarifierNode()  # Jino
    tool_executor = ToolExecutorNode()  # Rohith
    sql_query = SQLQueryNode()  # Rohith
    vector_search = VectorSearchNode()  # Vaishnavi
    output_formatter = OutputFormatterNode()  # Jino
    output_guardrails = OutputGuardrailsNode()  # Diliya
    
    # Old nodes (for fallback)
    search = SearchNode(llm)
    synthesizer = SynthesizerNode(llm)

    workflow = StateGraph(ChatState)

    # Add new specialized nodes
    workflow.add_node("router", lambda state: router.process(state).dict(exclude_none=True))
    workflow.add_node("clarifier", lambda state: enhanced_clarifier.process(state).dict(exclude_none=True))
    workflow.add_node("tool_executor", lambda state: tool_executor.process(state).dict(exclude_none=True))
    workflow.add_node("sql_query", lambda state: sql_query.process(state).dict(exclude_none=True))
    workflow.add_node("vector_search", lambda state: vector_search.process(state).dict(exclude_none=True))
    workflow.add_node("synthesizer", lambda state: synthesizer.process(state).dict(exclude_none=True))
    workflow.add_node("output_formatter", lambda state: output_formatter.process(state).dict(exclude_none=True))
    workflow.add_node("output_guardrails", lambda state: output_guardrails.process(state).dict(exclude_none=True))

    workflow.set_entry_point("router")

    # Router → Clarifier OR END (if out_of_scope)
    workflow.add_conditional_edges(
        "router",
        lambda state: "end" if getattr(state, "out_of_scope", False) else "clarifier",
        {"end": END, "clarifier": "clarifier"}
    )

    # Clarifier → Tool Executor OR END (if needs clarification or max retries)
    workflow.add_conditional_edges(
        "clarifier",
        lambda state: (
            "end" if getattr(state, "needs_clarification", False) else
            "end" if getattr(state, "clarification_count", 0) >= 3 else
            "tool_executor"
        ),
        {"end": END, "tool_executor": "tool_executor"}
    )

    # Tool Executor → SQL Query OR Vector Search (based on selected tools)
    workflow.add_conditional_edges(
        "tool_executor",
        lambda state: (
            "sql_query" if any("sql" in tool.lower() for tool in getattr(state, "selected_tools", [])) else
            "vector_search"
        ),
        {"sql_query": "sql_query", "vector_search": "vector_search"}
    )

    # Both SQL and Vector → Synthesizer
    workflow.add_edge("sql_query", "synthesizer")
    workflow.add_edge("vector_search", "synthesizer")

    # Synthesizer → Output Formatter
    workflow.add_edge("synthesizer", "output_formatter")

    # Output Formatter → Output Guardrails
    workflow.add_edge("output_formatter", "output_guardrails")

    # Output Guardrails → END
    workflow.add_edge("output_guardrails", END)

    app = workflow.compile()

    # Try drawing graph
    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        with open("workflow_graph.png", "wb") as f:
            f.write(png_bytes)
    except:
        log.debug("Graph rendering unavailable")

    # Wrapper that fires INPUT guardrails BEFORE the workflow
    class GuardrailApp:
        def __init__(self, input_guardrail_node, compiled_app):
            self.input_guardrails = input_guardrail_node
            self.app = compiled_app

        def run(self, input_state, config=None):
            """Execute input guardrails first, then workflow"""
            state = ChatState(**input_state) if isinstance(input_state, dict) else input_state
            
            if not hasattr(state, 'visited_nodes') or state.visited_nodes is None:
                state.visited_nodes = []

            # Input Guardrails (Diliya)
            try:
                log.info("→ Executing: input_guardrails")
                out = self.input_guardrails.process(state)
                for k, v in out.dict(exclude_none=True).items():
                    setattr(state, k, v)
                state.visited_nodes.append("input_guardrails")
            except Exception as e:
                log.error(f"Input Guardrails error: {e}")
                return state

            # Blocked by guardrails
            if not getattr(state, "guardrail_passed", True):
                log.info("Input Guardrails blocked query")
                return state

            # Run LangGraph workflow - convert state to dict for invoke
            result = self.app.invoke(state.dict(), config)
            
            # Convert result back to ChatState
            if isinstance(result, dict):
                for k, v in result.items():
                    setattr(state, k, v)
            
            return state

    return GuardrailApp(input_guardrails, app)
