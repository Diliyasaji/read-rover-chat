#!/usr/bin/env python3
"""Performance test for ReadRover system optimizations."""

import time
import asyncio
from typing import List, Dict, Any
from src.agents.graph import build_graph
from src.agents.state import ChatState

class PerformanceTracker:
    def __init__(self):
        self.start_time = None
        self.checkpoints = []
    
    def start(self):
        self.start_time = time.time()
        self.checkpoints = [("start", self.start_time)]
    
    def checkpoint(self, name: str):
        now = time.time()
        elapsed = now - self.start_time if self.start_time else 0
        self.checkpoints.append((name, elapsed))
        print(f"⏱️  {name}: {elapsed:.2f}s")
    
    def total(self):
        if self.checkpoints:
            total_time = self.checkpoints[-1][1]
            print(f"🏁 Total time: {total_time:.2f}s")
            return total_time
        return 0

def test_query_performance():
    """Test performance of different query types."""
    
    test_queries = [
        {
            "name": "Simple Greeting",
            "query": "hello",
            "expected_fast": True
        },
        {
            "name": "Book Availability", 
            "query": "do you have harry potter",
            "expected_fast": False  # Involves SQL/vector search
        },
        {
            "name": "Off-topic Query",
            "query": "what's the weather",
            "expected_fast": True  # Should be blocked early
        },
        {
            "name": "Book Recommendation",
            "query": "recommend mystery books",
            "expected_fast": False  # Involves vector search
        },
        {
            "name": "Follow-up Query",
            "query": "which is better",
            "expected_fast": True  # Should use conversation context
        }
    ]
    
    print("🧪 ReadRover Performance Test")
    print("=" * 60)
    
    # Build graph once
    tracker = PerformanceTracker()
    tracker.start()
    
    graph = build_graph()
    tracker.checkpoint("Graph built")
    
    results = []
    
    for i, test in enumerate(test_queries, 1):
        print(f"\n📝 Test {i}: {test['name']}")
        print(f"Query: '{test['query']}'")
        
        # Create test state
        state = ChatState(
            user_message=test["query"],
            query=test["query"],
            session_id=f"perf-test-{i}"
        )
        
        # Time the execution
        test_tracker = PerformanceTracker()
        test_tracker.start()
        
        try:
            result_state = graph.run(state)
            test_tracker.checkpoint("Query processed")
            
            total_time = test_tracker.total()
            
            # Check if response is reasonable
            has_answer = hasattr(result_state, 'answer') and result_state.answer
            answer_length = len(result_state.answer) if has_answer else 0
            
            # Performance expectations
            expected_time = 3.0 if test["expected_fast"] else 8.0
            is_fast = total_time <= expected_time
            
            print(f"Answer: {result_state.answer[:100]}..." if answer_length > 100 else f"Answer: {result_state.answer}")
            print(f"Performance: {'✅ FAST' if is_fast else '⚠️ SLOW'} ({total_time:.2f}s)")
            
            results.append({
                "test": test["name"],
                "time": total_time,
                "fast": is_fast,
                "has_answer": has_answer,
                "answer_length": answer_length
            })
            
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                "test": test["name"],
                "time": 999,
                "fast": False,
                "has_answer": False,
                "error": str(e)
            })
        
        print("-" * 60)
    
    # Summary
    print(f"\n📊 Performance Summary")
    print("=" * 60)
    
    total_tests = len(results)
    fast_tests = sum(1 for r in results if r.get("fast", False))
    avg_time = sum(r.get("time", 0) for r in results) / total_tests if total_tests > 0 else 0
    
    print(f"Tests completed: {total_tests}")
    print(f"Fast responses: {fast_tests}/{total_tests} ({fast_tests/total_tests*100:.1f}%)")
    print(f"Average time: {avg_time:.2f}s")
    
    # Performance issues
    slow_tests = [r for r in results if not r.get("fast", True)]
    if slow_tests:
        print(f"\n⚠️  Slow Tests:")
        for test in slow_tests:
            print(f"  - {test['test']}: {test.get('time', 0):.2f}s")
    
    errors = [r for r in results if "error" in r]
    if errors:
        print(f"\n❌ Errors:")
        for test in errors:
            print(f"  - {test['test']}: {test['error']}")
    
    return results

if __name__ == "__main__":
    test_query_performance()