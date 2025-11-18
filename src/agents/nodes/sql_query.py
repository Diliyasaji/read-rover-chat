from src.agents.engine import BaseNode, NodeOutput
from src.agents.state import ChatState
from src.adapters.sql_client import SQLClient
from src.core.logger import get_logger
from typing import Dict, Any, List

log = get_logger(__name__)


class SQLQueryNode(BaseNode):

    def __init__(self, name="sql_query"):
        super().__init__(name)
        self.sql_client = SQLClient()
        self.image_base_url = "https://readrover.blob.core.windows.net/book-images/"

    def process(self, state: ChatState) -> NodeOutput:
        log.info(f"[SQLQuery] Executing SQL operations for tools: {state.selected_tools}")

        sql_tools = [t for t in state.selected_tools if t.startswith("sql_")]

        if not sql_tools:
            log.info("[SQLQuery] No SQL tools selected, skipping")
            return NodeOutput.parse_obj({"sql_results": {}, "image_urls": []})

        results = {}
        image_urls = []

        for tool_name in sql_tools:
            try:
                result = self._execute_sql_tool(tool_name, state)
                results[tool_name] = result

                if "book_id" in str(result):
                    images = self._get_image_urls(result)
                    image_urls.extend(images)

            except Exception as e:
                log.exception(f"[SQLQuery] Failed to execute {tool_name}")
                results[tool_name] = {"error": str(e)}

        log.info(f"[SQLQuery] Executed {len(results)} SQL operations, found {len(image_urls)} images")

        return NodeOutput.parse_obj({
            "sql_results": results,
            "image_urls": list(set(image_urls))
        })

    def _execute_sql_tool(self, tool_name: str, state: ChatState) -> Dict[str, Any]:

        if tool_name == "sql_get_availability":
            if not state.title:
                return {"error": "Missing title for availability check"}

            available = self.sql_client.get_available_copies_by_title(state.title)
            total = self.sql_client.get_total_copies_by_title(state.title)

            return {
                "title": state.title,
                "available_count": available,
                "total_count": total,
                "status": "available" if available > 0 else "not_available"
            }

        elif tool_name == "sql_get_copy_count":
            if not state.title:
                return {"error": "Missing title for copy count"}

            total = self.sql_client.get_total_copies_by_title(state.title)
            available = self.sql_client.get_available_copies_by_title(state.title)

            return {
                "title": state.title,
                "total_copies": total,
                "available_copies": available,
                "borrowed_copies": total - available
            }

        elif tool_name == "sql_get_due_date":
            if state.user_id and state.title:
                result = self.sql_client.get_due_date_for_user_title(state.user_id, state.title)
            elif state.title:
                result = self.sql_client.get_due_date_by_title(state.title)
            elif state.user_id:
                result = self.sql_client.get_active_reservations_for_user(state.user_id)
            else:
                return {"error": "Missing user_id or title for due date query"}

            return {
                "user_id": state.user_id,
                "title": state.title,
                "reservations": result if result else []
            }

        elif tool_name == "sql_get_active_loans":
            if not state.user_id:
                return {"error": "Missing user_id for reservation history"}

            loans = self.sql_client.get_active_reservations_for_user(state.user_id)

            return {
                "reader_id": state.reader_id,
                "active_loans": loans if loans else [],
                "loan_count": len(loans) if loans else 0
            }

        elif tool_name == "sql_renew_book":
            if not state.reader_id or not state.title:
                return {"error": "Missing reader_id or title for renewal"}

            return {
                "reader_id": state.reader_id,
                "title": state.title,
                "status": "renewal_requested",
                "message": "Book renewal feature coming soon"
            }

        else:
            return {"error": f"Unknown SQL tool: {tool_name}"}

    def _get_image_urls(self, sql_result: Dict[str, Any]) -> List[str]:
        image_urls = []

        book_ids = []

        if isinstance(sql_result, dict):
            if "book_id" in sql_result:
                book_ids.append(sql_result["book_id"])

            if "loans" in sql_result and isinstance(sql_result["loans"], list):
                for loan in sql_result["loans"]:
                    if isinstance(loan, dict) and "BookId" in loan:
                        book_ids.append(loan["BookId"])

            if "active_loans" in sql_result and isinstance(sql_result["active_loans"], list):
                for loan in sql_result["active_loans"]:
                    if isinstance(loan, dict) and "BookId" in loan:
                        book_ids.append(loan["BookId"])

        for book_id in book_ids:
            image_url = f"{self.image_base_url}book_{book_id}.jpg"
            image_urls.append(image_url)


        return image_urls

    def get_book_details_with_images(self, book_id: str) -> Dict[str, Any]:
        return {
            "book_id": book_id,
            "image_url": f"{self.image_base_url}book_{book_id}.jpg",
            "thumbnail_url": f"{self.image_base_url}book_{book_id}_thumb.jpg"
        }