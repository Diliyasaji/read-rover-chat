#!/usr/bin/env python
"""
Quick test to build and visualize the graph
"""
import sys
import os

sys.path.insert(0, os.path.abspath('.'))

from src.agents.graph import build_graph

if __name__ == "__main__":
    print("\n🚀 Building ReadRover Agent Graph...\n")
    graph = build_graph()
    print("\n✓ Graph built successfully!")
