import json
from typing import Dict, Any, List
from src.adapters.azure_openai import AzureOpenAIClient
from src.adapters.sql_client import SQLClient
from src.adapters.vector_client import query_collection_by_text
from src.core.logger import get_logger

log = get_logger(__name__)

llm_client = AzureOpenAIClient()
sql_client = SQLClient()

def tool_vector_search(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Vector RAG Search
    args → {"query": str, "top_k": int}
    """
    q = args.get("query", "").strip()
    top_k = int(args.get("top_k", 5))

    if not q:
        return {"error": "query_missing"}

    try:
        res = query_collection_by_text(
            collection_name="readrover-books",
            text=q,
            embed_fn=llm_client.embed_texts,
            top_k=top_k,
        )

        results = []
        docs = res.get("documents", [])
        metas = res.get("metadatas", [])
        dists = res.get("distances", [])

        for doc, meta, dist in zip(docs, metas, dists):
            results.append({
                "document": doc,
                "metadata": meta or {},
                "distance": dist
            })

        return {"results": results}

    except Exception as e:
        log.exception("tool_vector_search failed")
        return {"error": f"vector_error: {e}"}


def tool_sql_get_availability(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Book availability from SQL
    args → {"title": str}
    """
    title = args.get("title", "").strip()
    if not title:
        return {"error": "title_required"}

    try:
        available = sql_client.get_available_copies_by_title(title)
        total = sql_client.get_total_copies_by_title(title)
        
        # If no results, check for partial matches and suggest clarification
        if total == 0:
            matching_books = sql_client.get_matching_titles(title)
            if len(matching_books) > 1:
                # Multiple matches found - need clarification
                titles_list = [f"'{b['title']}' by {b['author']}" for b in matching_books[:5]]
                return {
                    "title": title,
                    "available_count": 0,
                    "total_count": 0,
                    "needs_clarification": True,
                    "matching_books": matching_books,
                    "clarification_message": f"I found {len(matching_books)} books matching '{title}': {', '.join(titles_list)}. Which one are you interested in?"
                }
            elif len(matching_books) == 1:
                # Single match - use it
                exact_title = matching_books[0]['title']
                available = sql_client.get_available_copies_by_title(exact_title)
                total = sql_client.get_total_copies_by_title(exact_title)
                return {
                    "title": exact_title,
                    "author": matching_books[0]['author'],
                    "available_count": int(available),
                    "total_count": int(total)
                }

        return {
            "title": title,
            "available_count": int(available),
            "total_count": int(total)
        }

    except Exception as e:
        log.exception("tool_sql_get_availability failed")
        return {"error": f"sql_error: {e}"}


def tool_sql_get_copy_count(args: Dict[str, Any]) -> Dict[str, Any]:
    """ Alias of availability """
    return tool_sql_get_availability(args)


def tool_sql_get_due_date(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Due Date lookup
    args → { "user_id": str?, "title": str? }
    """
    user_id = args.get("user_id")
    title = args.get("title")

    try:
        if user_id and title:
            rows = sql_client.get_due_date_for_user_title(user_id, title)
            return {"user_id": user_id, "title": title, "due_date_rows": rows}

        if title:
            rows = sql_client.get_due_date_by_title(title)
            return {"title": title, "due_date_rows": rows}

        if user_id:
            loans = sql_client.get_active_reservations_for_user(user_id)
            return {"user_id": user_id, "reservations": loans}

        return {"error": "user_id_or_title_required"}

    except Exception as e:
        log.exception("tool_sql_get_due_date failed")
        return {"error": f"sql_error: {e}"}


TOOLS: Dict[str, Dict[str, Any]] = {
    "vector_search": {
        "name": "vector_search",
        "description": "Search RAG knowledge base for documents that match a text query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top chunks to return",
                    "default": 3
                },
            },
            "required": ["query"]
        },
        "executor": tool_vector_search,
    },

    "sql_get_availability": {
        "name": "sql_get_availability",
        "description": "Return available & total count for a provided book title.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Book title"},
            },
            "required": ["title"]
        },
        "executor": tool_sql_get_availability,
    },

    "sql_get_copy_count": {
        "name": "sql_get_copy_count",
        "description": "Alias of availability lookup for books.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
            },
            "required": ["title"]
        },
        "executor": tool_sql_get_copy_count,
    },

    "sql_get_due_date": {
        "name": "sql_get_due_date",
        "description": "Return due date info using user_id or book title.",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": []
        },
        "executor": tool_sql_get_due_date,
    },
}


def list_tools_for_prompt() -> List[Dict[str, Any]]:
    """
    Convert registry → Azure 'tools' array
    """
    out = []
    for t in TOOLS.values():
        out.append({
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        })
    return out


def run_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """ Execute tool by name with safe error handling """
    tool = TOOLS.get(name)
    if not tool:
        return {"error": f"unknown_tool: {name}"}

    try:
        out = tool["executor"](args or {})
        return out if isinstance(out, dict) else {"result": out}

    except Exception as e:
        log.exception("run_tool failed")
        return {"error": f"tool_runtime_error: {e}"}
