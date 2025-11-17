# src/agents/nodes/synthesizer.py

import json
from typing import List, Dict, Any, Set, Optional

from src.core.logger import get_logger
from src.agents.state import ChatState
from src.adapters.azure_openai import AzureOpenAIClient
from src.adapters.tools import list_tools_for_prompt, TOOLS

log = get_logger(__name__)


SYSTEM_PROMPT = (
    "You are the Synthesizer in a library agent system.\n"
    "You MUST respond using STRICT JSON only.\n\n"

    "VALID RESPONSE FORMS:\n"
    "1) Tool call:\n"
    '{\"action\": \"call_tool\", \"tool\": \"<tool_name>\", \"args\": { ... }}\n'
    "2) Final answer:\n"
    '{\"action\": \"answer\", \"content\": \"<text>\", \"sources\": []}\n\n'

    "RULES:\n"
    "- If the Router marked the query as OUT-OF-SCOPE, return a final answer explaining scope.\n"
    "- DO NOT call the same tool twice.\n"
    "- If a tool returns empty, zero, or error → stop and produce final answer.\n"
    "- JSON ONLY. No plain text.\n"
)


class SynthesizerNode:
    name = "synthesizer"

    def __init__(self, llm: Optional[AzureOpenAIClient] = None):
        self.llm = llm or AzureOpenAIClient()
        self.max_tool_calls = 3

    # ------------------------------------------------------------------
    def _build_initial_messages(self, state: ChatState) -> List[Dict[str, Any]]:
        ctx = []
        if state.detected_intent:
            ctx.append(f"intent = {state.detected_intent}")
        if state.title:
            ctx.append(f"title = {state.title}")
        if state.book_id:
            ctx.append(f"book_id = {state.book_id}")
        if state.reader_id:
            ctx.append(f"reader_id = {state.reader_id}")
        if state.out_of_scope:
            ctx.append("out_of_scope = true")

        extracted = "\n".join(ctx) or "none"

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"Extracted context:\n{extracted}"},
            {"role": "user", "content": state.user_message},
        ]

    # ------------------------------------------------------------------
    def _parse_json(self, text: str) -> Dict[str, Any]:
        text = text.strip()

        if text.startswith("```"):
            for part in text.split("```"):
                part = part.strip()
                if part.startswith("{") and part.endswith("}"):
                    text = part
                    break

        return json.loads(text)

    # ------------------------------------------------------------------
    def _execute_tool(self, tool_name: str, args: Dict[str, Any]):
        tool = TOOLS.get(tool_name)
        if not tool:
            return {"error": f"unknown tool: {tool_name}"}

        try:
            return tool["executor"](args)
        except Exception as e:
            log.exception("Tool execution failed")
            return {"error": str(e)}

    # ------------------------------------------------------------------
    def _is_empty(self, tool_name: str, out: Dict[str, Any]) -> bool:
        if not out:
            return True

        if out.get("error"):
            return True

        # SQL outputs
        if tool_name.startswith("sql"):
            if out.get("total_count") == 0:
                return True
            if out.get("available_count") == 0:
                return True
            if out.get("due_date_rows") == []:
                return True

        # Vector search
        if tool_name == "vector_search":
            return len(out.get("results", [])) == 0

        return False

    # ------------------------------------------------------------------
    def _generate_friendly_empty_message(self, tool_name: str, args: Dict[str, Any], state: ChatState) -> str:
        """Generate user-friendly messages when tools return empty results."""
        
        # Extract key info
        title = args.get("title", "").strip()
        book_id = args.get("book_id")
        reader_id = args.get("reader_id")
        genre = args.get("genre", "").strip()
        
        # Book availability queries
        if tool_name == "sql_check_availability":
            if title and len(title) > 3:
                return f"I couldn't find a book titled '{title}' in our library. Could you please check the spelling or try a different title?"
            else:
                return "I need the book title to check availability. Which book would you like to know about?"
        
        # Copy count queries
        if tool_name == "sql_copy_count":
            if title and len(title) > 3:
                return f"I couldn't find '{title}' in our collection. Please verify the title or ask about a different book."
            else:
                return "Please specify which book you'd like to know the copy count for."
        
        # Due date queries
        if tool_name == "sql_due_dates":
            if book_id and reader_id:
                return f"No loan record found for book ID {book_id} and reader ID {reader_id}. The book may not be currently borrowed."
            elif reader_id:
                return f"Reader ID {reader_id} has no books currently checked out."
            else:
                return "I need both the book ID and reader ID to check due dates. Could you provide those details?"
        
        # Recommendation queries
        if tool_name == "vector_search":
            if genre:
                return f"I couldn't find specific recommendations for '{genre}' genre at the moment. Would you like to try a different genre or browse our general collection?"
            else:
                return "I'm having trouble finding recommendations right now. Could you please be more specific about what kind of books you're interested in?"
        
        # Generic fallback
        return "I couldn't find the information you're looking for. Could you please provide more details or rephrase your question?"

    # ------------------------------------------------------------------
    def process(self, state: ChatState) -> ChatState:
        log.info("[Synthesizer] Starting")

        # CLARIFICATION REQUEST CHECK
        if state.needs_clarification and state.clarify_prompts:
            log.info("[Synthesizer] Returning clarification prompts to user")
            clarification_text = " ".join(state.clarify_prompts)
            state.answer = clarification_text
            return state

        # OUT-OF-SCOPE SHORT CIRCUIT
        if state.out_of_scope:
            state.answer = (
                "Sorry — that question is outside the library system scope. "
                "I can help with book availability, recommendations, due dates, and documentation."
            )
            state.tool_results = []
            return state

        messages = self._build_initial_messages(state)
        schemas = list_tools_for_prompt()
        tool_results = []
        called = set()

        # ------------------------------------------------------------------
        # FIRST LLM CALL
        # ------------------------------------------------------------------
        try:
            resp = self.llm.chat_completion(
                messages,
                tools=schemas,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=250,
            )
        except Exception:
            state.answer = "Internal LLM error."
            return state

        # -----------------------------
        # CASE: normal LLM message
        # -----------------------------
        if resp.get("type") == "message":
            raw = resp.get("message", "")
            try:
                js = self._parse_json(raw)
            except:
                state.answer = raw
                return state

            if js.get("action") == "answer":
                state.answer = js.get("content", "")
                return state

            if js.get("action") != "call_tool":
                state.answer = raw
                return state

            tool_name = js.get("tool")
            tool_args = js.get("args", {})

        # -----------------------------
        # CASE: tool call
        # -----------------------------
        elif resp.get("type") == "tool":
            tool_name = resp.get("tool_name")
            tool_args = resp.get("tool_args", {})

        else:
            state.answer = "Unexpected LLM output."
            return state

        # ------------------------------------------------------------------
        # TOOL EXECUTION LOOP
        # ------------------------------------------------------------------
        count = 0
        while tool_name and count < self.max_tool_calls:
            count += 1

            if tool_name in called:
                state.answer = "Tool already used; stopping."
                state.tool_results = tool_results
                return state

            called.add(tool_name)

            out = self._execute_tool(tool_name, tool_args)
            tool_results.append({tool_name: out})

            if self._is_empty(tool_name, out):
                # Generate user-friendly error message based on intent and tool
                friendly_msg = self._generate_friendly_empty_message(tool_name, tool_args, state)
                state.answer = friendly_msg
                state.tool_results = tool_results
                return state
            
            messages.append({
                "role": "assistant",
                "content": json.dumps({"tool": tool_name, "result": out})
            })


            # Tell LLM to give final answer
            messages.append({
                "role": "system",
                "content": (
                    "Now produce final answer.\n"
                    "STRICT JSON ONLY:\n"
                    '{\"action\": \"answer\", \"content\": \"<text>\", \"sources\": []}'
                )
            })

            # ------------------------------------------------------------------
            # FINAL LLM call (no further tools allowed)
            # ------------------------------------------------------------------
            try:
                final = self.llm.chat_completion(
                    messages,
                    tools=[],
                    tool_choice="none",
                    temperature=0.0,
                    max_tokens=300,
                )
            except Exception:
                state.answer = "Failed to produce final answer."
                state.tool_results = tool_results
                return state

            if final.get("type") != "message":
                state.answer = "Invalid LLM follow-up."
                state.tool_results = tool_results
                return state

            raw = final.get("message", "")
            try:
                js = self._parse_json(raw)
            except:
                state.answer = raw
                state.tool_results = tool_results
                return state

            if js.get("action") == "answer":
                state.answer = js.get("content", "")
                state.tool_results = tool_results
                return state

            if js.get("action") == "call_tool":
                tool_name = js.get("tool")
                tool_args = js.get("args", {})
                continue

            state.answer = raw
            state.tool_results = tool_results
            return state

        # ----------------------------------------
        # FINAL return for safety
        # ----------------------------------------
        state.answer = "Tool loop limit reached."
        state.tool_results = tool_results
        return state
