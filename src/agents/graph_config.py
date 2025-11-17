GRAPH_CONFIG = {
    "entry": "guardrail",
    "nodes": [
        "guardrail",
        "router",
        "clarifier",
        "search",
        "synthesizer",
    ],
    "edges": {
        "guardrail": [
            # Only proceed to router if guardrail_passed is True
            {"to": "router", "pred": lambda state: getattr(state, 'guardrail_passed', True)}
            # If guardrail_passed is False, the node's answer will be returned (no further routing)
        ],
        "router": [
            {"to": "clarifier", "pred": None}
        ],
        "clarifier": [
            {"to": "search", "pred": None}
        ],
        "search": [
            {"to": "synthesizer", "pred": None}
        ]
    }
}
