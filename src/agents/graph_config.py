# src/agents/graph_config.py
GRAPH_CONFIG = {
    "entry": "router",
    "nodes": [
        "router",
        "clarifier",
        "search",
        "availability",
        "due_date",
        "schema_builder",
        "synthesizer",
    ],
    "edges": {
        "router": [{"to": "clarifier", "pred": None}],
        "clarifier": [
            {"to": "availability", "pred": "pred_availability"},
            {"to": "due_date", "pred": "pred_due"},
            {"to": "search", "pred": "pred_search"}
        ],
        "search": [{"to": "schema_builder", "pred": None}],
        "schema_builder": [{"to": "synthesizer", "pred": None}],
        "availability": [{"to": "synthesizer", "pred": None}],
        "due_date": [{"to": "synthesizer", "pred": None}],
    }
}
