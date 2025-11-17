"""
Test script to demonstrate LLM-based suggestion system.
"""

from src.chat.suggestions import SuggestionEngine
from src.adapters.azure_openai import AzureOpenAIClient
from src.core.models import UserIntent

print("=" * 80)
print("📚 READROVER LLM-BASED SUGGESTION SYSTEM TEST")
print("=" * 80)

# Initialize suggestion engine with LLM
llm_client = AzureOpenAIClient()
suggestion_engine = SuggestionEngine(llm_client)

# Test 1: New conversation
print("\n1️⃣  NEW CONVERSATION")
print("-" * 80)
print("User: (opens chat)")
print("Assistant: Welcome to ReadRover!")
suggestions = suggestion_engine.get_suggestions(
    user_message="",
    assistant_response="Welcome to ReadRover!",
    detected_intent=None,
    conversation_history=[],
    is_new_conversation=True
)
print("\n💡 Suggestions:")
for i, s in enumerate(suggestions, 1):
    print(f"   {i}. {s}")

# Test 2: After greeting
print("\n\n2️⃣  AFTER GREETING")
print("-" * 80)
print("User: hey there!")
print("Assistant: Hello! I'm your library assistant. How can I help you today?")
suggestions = suggestion_engine.get_suggestions(
    user_message="hey there!",
    assistant_response="Hello! I'm your library assistant. How can I help you today?",
    detected_intent=UserIntent.GREETING,
    conversation_history=[
        {"role": "user", "content": "hey there!"},
    ],
    is_new_conversation=False
)
print("\n💡 Suggestions:")
for i, s in enumerate(suggestions, 1):
    print(f"   {i}. {s}")

# Test 3: After book recommendation
print("\n\n3️⃣  AFTER BOOK RECOMMENDATION")
print("-" * 80)
print("User: recommend me a mystery book")
print("Assistant: I recommend 'The Murder of Roger Ackroyd' by Agatha Christie...")
suggestions = suggestion_engine.get_suggestions(
    user_message="recommend me a mystery book",
    assistant_response="I recommend 'The Murder of Roger Ackroyd' by Agatha Christie. It's a classic mystery with an unexpected twist.",
    detected_intent=UserIntent.BOOK_RECOMMENDATION,
    conversation_history=[
        {"role": "user", "content": "hey there!"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "recommend me a mystery book"},
    ],
    is_new_conversation=False
)
print("\n💡 Suggestions:")
for i, s in enumerate(suggestions, 1):
    print(f"   {i}. {s}")

# Test 4: Clarification suggestions
print("\n\n4️⃣  CLARIFICATION NEEDED (Genre)")
print("-" * 80)
print("User: I need a book")
print("Assistant: What genre are you interested in?")
suggestions = suggestion_engine.get_clarification_suggestions(["genre"])
print("\n💡 Suggestions:")
for i, s in enumerate(suggestions, 1):
    print(f"   {i}. {s}")

print("\n" + "=" * 80)
print("✅ SUGGESTION SYSTEM TEST COMPLETE")
print("=" * 80)
print("\n💡 TIP: Suggestions are now LLM-generated based on conversation context!")
print("   The API response includes a 'suggestions' field with 3-4 contextual options.\n")

