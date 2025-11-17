# src/agents/nodes/__init__.py
"""
ReadRover Agent Nodes

New Architecture (Team Assignments):
- Input Guardrails (Diliya): Content moderation + Intent detection
- Output Guardrails (Diliya): Response validation
- Tool Executor (Rohith): Smart tool selection
- SQL Query (Rohith): SQL operations + image handling
- Vector Search (Vaishnavi): Anti-hallucination search
- Clarifier (Jino): Intent clarification + query rephrasing
- Output Formatter (Jino): Pydantic-based JSON formatting with retry
"""

from importlib import import_module

# New nodes (explicit imports to avoid circular dependencies)
_input_guardrails = import_module(".input_guardrails", package=__name__)
_output_guardrails = import_module(".output_guardrails", package=__name__)
_tool_executor = import_module(".tool_executor", package=__name__)
_sql_query = import_module(".sql_query", package=__name__)
_vector_search = import_module(".vector_search_node", package=__name__)
_clarifier_new = import_module(".clarifier_node", package=__name__)
_output_formatter = import_module(".output_formatter", package=__name__)

# Legacy nodes
_router = import_module(".router", package=__name__)
_clarifier_legacy = import_module(".clarifier", package=__name__)
_synthesizer = import_module(".synthesizer", package=__name__)
_search = import_module(".search", package=__name__)
_guardrail = import_module(".guardrail", package=__name__)

# New nodes
InputGuardrailsNode = getattr(_input_guardrails, "InputGuardrailsNode")
OutputGuardrailsNode = getattr(_output_guardrails, "OutputGuardrailsNode")
ToolExecutorNode = getattr(_tool_executor, "ToolExecutorNode")
SQLQueryNode = getattr(_sql_query, "SQLQueryNode")
VectorSearchNode = getattr(_vector_search, "VectorSearchNode")
ClarifierNode = getattr(_clarifier_new, "ClarifierNode")
OutputFormatterNode = getattr(_output_formatter, "OutputFormatterNode")

# Legacy nodes
RouterNode = getattr(_router, "RouterNode")
LegacyClarifierNode = getattr(_clarifier_legacy, "ClarifierNode")
SynthesizerNode = getattr(_synthesizer, "SynthesizerNode")
SearchNode = getattr(_search, "SearchNode")
GuardrailNode = getattr(_guardrail, "GuardrailNode")

__all__ = [
    # New nodes
    "InputGuardrailsNode",
    "OutputGuardrailsNode",
    "ToolExecutorNode",
    "SQLQueryNode",
    "VectorSearchNode",
    "ClarifierNode",
    "OutputFormatterNode",
    # Legacy nodes
    "RouterNode",
    "LegacyClarifierNode",
    "SynthesizerNode",
    "SearchNode",
    "GuardrailNode",
]
