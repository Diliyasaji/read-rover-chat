# ReadRover New Node Architecture

## Overview
This document describes the new modular node architecture for the ReadRover chat service, organized by team member responsibilities.

## Team Assignments

### 1. Diliya - Guardrails
**Files:**
- `src/agents/nodes/input_guardrails.py`
- `src/agents/nodes/output_guardrails.py`

**Responsibilities:**

#### Input Guardrails Node
- **Content Moderation:** Uses GPT-4o-mini to check for inappropriate, harmful, or off-topic content
- **Intent Detection:** Classifies user queries into strict `UserIntent` enum
- **Entity Extraction:** Extracts basic entities (title, author, book_id, reader_id, category)
- **Output:** `guardrail_passed`, `detected_intent`, extracted entities

#### Output Guardrails Node
- **Response Validation:** Verifies generated response matches detected intent
- **Quality Check:** Ensures no hallucinations or off-topic content in response
- **Fallback Generation:** Creates safe fallback responses when validation fails
- **Output:** `output_validated`, `output_validation_reason`

---

### 2. Rohith - Data Operations
**Files:**
- `src/agents/nodes/tool_executor.py`
- `src/agents/nodes/sql_query.py`

**Responsibilities:**

#### Tool Executor Node
- **Smart Tool Selection:** Determines which tools to execute based on intent
- **Tool Routing:** Maps intents to appropriate tools (SQL or vector search)
- **Dependency Handling:** Manages tool execution order
- **Output:** `selected_tools` list

#### SQL Query Node
- **SQL Operations:** Executes book availability, copy count, due date queries
- **Image Handling:** Retrieves book image URLs from Azure Blob Storage
- **Result Formatting:** Structures SQL results for downstream nodes
- **Output:** `sql_results`, `image_urls`

**Image Strategy:**
- Images stored in Azure Blob Storage: `https://readrover.blob.core.windows.net/book-images/book_{book_id}.jpg`
- Alternative: Relative paths for local storage `/images/books/book_{book_id}.jpg`

---

### 3. Vaishnavi - Vector Search
**Files:**
- `src/agents/nodes/vector_search_node.py`

**Responsibilities:**

#### Vector Search Node
- **Semantic Search:** Performs vector search in ChromaDB collections
- **Anti-Hallucination Filtering:** 
  - Distance threshold: < 1.5
  - Confidence threshold: > 0.7
  - Duplicate detection
  - Metadata completeness checks
- **Collection Selection:** Routes to `readrover-books` or `readrover-knowledge`
- **Output:** `vector_search_results`, `search_confidence`

**Anti-Hallucination Measures:**
1. Distance/similarity thresholds
2. Confidence score calculation
3. Result deduplication
4. Metadata validation
5. Top-K limiting (max 5 results)

---

### 4. Jino - Query Enhancement & Formatting
**Files:**
- `src/agents/nodes/clarifier_node.py`
- `src/agents/nodes/output_formatter.py`

**Responsibilities:**

#### Clarifier Node
- **Required Field Validation:** Checks if intent has all necessary fields
- **Query Rephrasing:** Enhances vague queries using LLM and conversation context
- **Clarification Prompts:** Generates user-friendly prompts for missing info
- **Query Enhancement:** Makes queries more specific for better search
- **Output:** `needs_clarification`, `clarify_prompts`, `rephrased_query`

#### Output Formatter Node
- **Structured Response Generation:** Creates JSON responses using Pydantic models
- **Retry Logic:** Up to 3 attempts with validation
- **Schema Validation:** Ensures responses match `FormattedResponse` model
- **Fallback Handling:** Safe responses when formatting fails
- **Output:** `formatted_response`, `response_format_valid`, `answer`

**Pydantic Models:**
- `BookInfo`: Book details with availability
- `LoanInfo`: Loan/due date information
- `FormattedResponse`: Complete structured response

---

### 5. Anirudh - Graph Integration
**Responsibility:** Wire all nodes together in execution graph

**Graph Flow:**
```
Input Guardrails 
    ↓
Clarifier 
    ↓
Tool Executor
    ↓
[SQL Query + Vector Search] (parallel if both selected)
    ↓
Output Formatter
    ↓
Output Guardrails
```

---

## Shared Resources

### Intent Enum (`src/agents/intents.py`)
```python
class UserIntent(str, Enum):
    BOOK_RECOMMENDATION = "BOOK_RECOMMENDATION"
    BOOK_SEARCH = "BOOK_SEARCH"
    BOOK_AVAILABILITY = "BOOK_AVAILABILITY"
    COPY_COUNT = "COPY_COUNT"
    DUE_DATE = "DUE_DATE"
    LOAN_HISTORY = "LOAN_HISTORY"
    RENEW_BOOK = "RENEW_BOOK"
    DOCUMENTATION_QUERY = "DOCUMENTATION_QUERY"
    LIBRARY_POLICY = "LIBRARY_POLICY"
    SYSTEM_HELP = "SYSTEM_HELP"
    GREETING = "GREETING"
    GENERAL_QUERY = "GENERAL_QUERY"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
```

### ChatState (`src/agents/state.py`)
**Single source of truth** - All nodes import and modify this state.

**New Fields:**
- `guardrail_passed`, `guardrail_reason`, `guardrail_category`
- `detected_intent`, `intent_confidence`
- `needs_clarification`, `clarify_prompts`, `rephrased_query`
- `selected_tools`
- `sql_results`, `image_urls`
- `vector_search_results`, `search_confidence`
- `formatted_response`, `response_format_valid`, `format_retry_count`
- `output_validated`, `output_validation_reason`

---

## Testing Your Node

### Individual Node Testing
```python
from src.agents.state import ChatState
from src.agents.nodes import InputGuardrailsNode

# Create test state
state = ChatState(
    user_message="Do you have Harry Potter?",
    conversation_history=[]
)

# Test node
node = InputGuardrailsNode()
result = node.process(state)

print(f"Intent: {result.detected_intent}")
print(f"Guardrail passed: {result.guardrail_passed}")
```

### Integration Testing
```python
from src.agents.engine import Engine, Edge
from src.agents.nodes import (
    InputGuardrailsNode,
    ClarifierNode,
    ToolExecutorNode,
    SQLQueryNode,
    VectorSearchNode,
    OutputFormatterNode,
    OutputGuardrailsNode
)

# Build graph
nodes = {
    "input_guardrails": InputGuardrailsNode(),
    "clarifier": ClarifierNode(),
    "tool_executor": ToolExecutorNode(),
    "sql_query": SQLQueryNode(),
    "vector_search": VectorSearchNode(),
    "output_formatter": OutputFormatterNode(),
    "output_guardrails": OutputGuardrailsNode(),
}

graph = {
    "input_guardrails": [Edge("clarifier")],
    "clarifier": [Edge("tool_executor")],
    "tool_executor": [Edge("sql_query"), Edge("vector_search")],
    "sql_query": [Edge("output_formatter")],
    "vector_search": [Edge("output_formatter")],
    "output_formatter": [Edge("output_guardrails")],
}

engine = Engine(nodes, graph, entry="input_guardrails")

# Run
state = ChatState(user_message="Suggest mystery books")
final_state = engine.run(state)
print(final_state.answer)
```

---

## Migration Notes

### From Old to New Architecture

**Old Flow:**
```
RouterNode → ClarifierNode → SynthesizerNode
```

**New Flow:**
```
InputGuardrailsNode → ClarifierNode → ToolExecutorNode → [SQLQueryNode/VectorSearchNode] → OutputFormatterNode → OutputGuardrailsNode
```

**Key Changes:**
1. **Guardrails split:** Input (before processing) + Output (after generation)
2. **Tool selection separated:** ToolExecutorNode handles routing logic
3. **Data operations separated:** SQLQueryNode dedicated to SQL, VectorSearchNode to search
4. **Structured output:** OutputFormatterNode ensures consistent JSON format
5. **Retry logic:** Built-in retry for formatting failures

---

## Environment Variables

No new environment variables required. Uses existing:
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_CHAT_DEPLOYMENT` (GPT-4o)
- `AZURE_OPENAI_EMBED_DEPLOYMENT` (text-embedding-ada-002)
- `AZURE_OPENAI_GUARDRAIL_DEPLOYMENT` (GPT-4o-mini)
- `SQL_SERVER`, `SQL_DATABASE`, `SQL_USERNAME`, `SQL_PASSWORD`
- `CHROMA_PERSIST_DIR` or `CHROMA_SERVER_URL` or `CHROMA_API_KEY`

---

## Next Steps for Anirudh

1. **Update `src/agents/graph_config.py`** with new node graph
2. **Update `src/api/v1/chat_route.py`** to use new nodes
3. **Test complete flow** with various query types
4. **Frontend integration:** Use `formatted_response` JSON structure
5. **Add graph visualization** (optional)

---

## Frontend Response Format

```json
{
  "intent": "BOOK_RECOMMENDATION",
  "answer": "Here are some mystery books you might enjoy...",
  "books": [
    {
      "title": "Gone Girl",
      "author": "Gillian Flynn",
      "category": "Mystery",
      "book_id": "123",
      "image_url": "https://readrover.blob.core.windows.net/book-images/book_123.jpg",
      "availability_status": "available"
    }
  ],
  "loans": [],
  "images": ["https://..."],
  "metadata": {
    "confidence": 0.95,
    "tools_used": ["vector_search"]
  }
}
```

---

## Support

For questions or issues:
- **Diliya:** Guardrail logic, intent detection
- **Rohith:** SQL queries, tool selection, image URLs
- **Vaishnavi:** Vector search, anti-hallucination
- **Jino:** Query rephrasing, output formatting
- **Anirudh:** Graph integration, overall flow
