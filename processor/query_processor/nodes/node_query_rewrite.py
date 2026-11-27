import json

from langchain_core.messages import HumanMessage, SystemMessage

from config.lm_config import lm_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import save_chat_message
from utils.task_utils import add_done_task


class NodeQueryRewrite(NodeBase):
    name = "node_query_rewrite"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        try:
            if state.get("rewritten_query") or not state.get("history"):
                return {}

            try:
                rewritten_query = self._rewrite(state)
            except Exception as exc:
                logger.warning("Query 改写失败，使用原问题继续检索 (%s)", type(exc).__name__)
                return {}

            if not rewritten_query or rewritten_query == state["original_query"].strip():
                return {}

            message_id = state.get("message_id")
            if message_id:
                try:
                    save_chat_message(
                        session_id=state["session_id"],
                        role="user",
                        text=state["original_query"],
                        rewritten_query=rewritten_query,
                        item_names=state.get("item_names"),
                        message_id=message_id,
                    )
                except Exception as exc:
                    logger.warning("保存改写 Query 失败 (%s)", type(exc).__name__)

            return {"rewritten_query": rewritten_query}
        finally:
            add_done_task(state["session_id"], self.name, state.get("is_stream"))

    def _rewrite(self, state: QueryGraphState) -> str:
        history = [
            {"role": message["role"], "text": message["text"]}
            for message in state["history"]
            if message.get("role") in {"user", "assistant"} and message.get("text")
        ]
        if not history:
            return ""

        payload = {
            "history": history,
            "original_query": state["original_query"],
            "item_names": state.get("item_names", []),
        }
        llm = get_llm_client(model=lm_config.item_model, json_mode=True)
        response = llm.invoke([
            SystemMessage(content=QUERY_REWRITE_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ])
        result = json.loads(response.content)
        rewritten_query = result.get("rewritten_query") if isinstance(result, dict) else None
        if not isinstance(rewritten_query, str):
            raise ValueError("rewritten_query 必须为字符串")
        return rewritten_query.strip()
