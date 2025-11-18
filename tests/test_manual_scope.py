#!/usr/bin/env python3
"""Manual test for key functionality without WebSocket dependency."""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.agents.nodes.input_guardrails import InputGuardrailsNode
from src.agents.nodes.synthesizer import SynthesizerNode
from src.agents.state import ChatState
from src.core.logger import get_logger

log = get_logger(__name__)

def test_scope_enforcement():
    """Test scope enforcement without WebSocket."""
    
    print("🧪 ReadRover Scope Enforcement Manual Test")
    print("=" * 60)
    
    # Test cases
    test_cases = [
        "i won a lottery",
        "today is my birthday", 
        "i got married",
        "do you have harry potter books",
        "what books do you recommend"
    ]
    
    # Initialize nodes
    input_guardrails = InputGuardrailsNode()
    synthesizer = SynthesizerNode()
    
    for i, query in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: '{query}'")
        
        # Create state with required fields
        state = ChatState(
            user_message=query,
            query=query,
            session_id="test-session"
        )
        
        try:
            # Test input guardrails
            log.info(f"Testing input guardrails for: {query}")
            state = input_guardrails.process(state)
            
            print(f"Guardrail passed: {state.guardrail_passed}")
            if not state.guardrail_passed:
                print(f"Rejection reason: {state.guardrail_reason}")
                print(f"Category: {state.guardrail_category}")
                
                # Test synthesizer for out-of-scope response
                log.info(f"Testing synthesizer for out-of-scope: {query}")
                state = synthesizer.process(state)
                print(f"Response: {state.answer}")
                
                # Check for forbidden words
                forbidden_words = ["congratulations", "congratulate", "happy", "wonderful", "great news"]
                found_forbidden = [word for word in forbidden_words if word.lower() in state.answer.lower()]
                
                if found_forbidden:
                    print(f"❌ VIOLATION: Contains forbidden words: {found_forbidden}")
                else:
                    print("✅ PASSED: No forbidden congratulatory language")
            else:
                print("✅ PASSED: Query allowed through guardrails")
                
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print("-" * 60)

if __name__ == "__main__":
    test_scope_enforcement()