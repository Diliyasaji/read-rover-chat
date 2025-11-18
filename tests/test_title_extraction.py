#!/usr/bin/env python3
"""Test title extraction and intent classification functionality."""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.agents.nodes.router import Router
from src.agents.state import BookAssistantState

def main():
    # Initialize router
    router = Router()

    # Test various query formats
    test_queries = [
        'Check availability for 1984',
        'Do you have 1984?',
        'Book copies of The Thursday Murder Club',
        'Is Harry Potter available?',
        'Availability of To Kill a Mockingbird',
        'How many copies of Pride and Prejudice',
        'copies of 1984',
        'is "The Great Gatsby" available?',
        'can I borrow Animal Farm'
    ]

    print('=== TITLE EXTRACTION TEST ===')
    for query in test_queries:
        extracted = router.extract_title(query)
        print(f'{query:<50} → [{extracted}]')
    print()

    # Test intent classification with fallback
    print('=== INTENT CLASSIFICATION TEST ===')
    classifier = router.classifier
    
    for query in test_queries:
        try:
            intent = classifier.classify(query)
            fallback_used = classifier.fallback_count > 0
            status = " (fallback)" if fallback_used else ""
            print(f'{query:<50} → {intent}{status}')
        except Exception as e:
            print(f'{query:<50} → ERROR: {e}')
    
    print()
    print('=== RULE-BASED FALLBACK TEST ===')
    
    # Test rule-based classification directly
    for query in test_queries:
        rule_intent = classifier._rule_based_classify(query)
        print(f'{query:<50} → {rule_intent}')

if __name__ == "__main__":
    main()