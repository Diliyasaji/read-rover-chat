GRAPH_CONFIG = {
    "entry": "router",
    "nodes": [
        "router",
        "clarifier",
        "synthesizer",
    ],
    "edges": {
        "router": [
            {"to": "clarifier", "pred": None}
        ],
        "clarifier": [
            {"to": "synthesizer", "pred": None}
        ]
    }
}
