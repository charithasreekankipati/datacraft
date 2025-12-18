from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import (
    ChatAgentMessage,
    ChatAgentResponse,
    ChatAgentChunk,
    ChatContext,
)
from typing import Optional, Generator, Any
from langgraph.graph.state import CompiledStateGraph
from agent import get_multi_agent
from uuid import uuid4

from langchain_core.messages import BaseMessage  # Catches AIMessage, HumanMessage, etc.


class LangGraphChatAgent(ChatAgent):
    def __init__(self, base_state: Optional[dict] = None):
        self.agent: CompiledStateGraph = get_multi_agent()
        self.base_state = base_state or {}

    def _normalize_msg(self, msg: Any) -> dict:
        """Converts LangChain message objects or dicts into a standard dictionary format."""
        if isinstance(msg, dict):
            return msg

        if isinstance(msg, BaseMessage):  # Covers AIMessage, HumanMessage, etc.
            return {
                "role": getattr(msg, "role", "assistant"),
                "content": str(getattr(msg, "content", "")),
                "name": getattr(msg, "name", None),
            }

        if hasattr(msg, "__dict__"):
            d = msg.__dict__
            return {
                "role": str(d.get("role", "assistant")),
                "content": str(d.get("content", "")),
                "name": d.get("name", None),
            }

        raise TypeError(f"Unhandled message type: {type(msg)} — {msg}")

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context: Optional[ChatContext] = None,
        custom_inputs: Optional[dict[str, Any]] = None,
    ) -> ChatAgentResponse:
        request = {
            **self.base_state,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
        }

        output_messages = []
        for event in self.agent.stream(request, stream_mode="updates"):
            for node_data in event.values():
                for msg in node_data.get("messages", []):
                    m = self._normalize_msg(msg)
                    output_messages.append(ChatAgentMessage(
                        id=str(uuid4()),
                        role=m["role"],
                        content=m["content"],
                        name=m.get("name"),
                    ))

        return ChatAgentResponse(messages=output_messages)

    def predict_stream(
        self,
        messages: list[ChatAgentMessage],
        context: Optional[ChatContext] = None,
        custom_inputs: Optional[dict[str, Any]] = None,
    ) -> Generator[ChatAgentChunk, None, None]:
        request = {
            **self.base_state,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
        }

        for event in self.agent.stream(request, stream_mode="updates"):
            for node_data in event.values():
                for msg in node_data.get("messages", []):
                    m = self._normalize_msg(msg)
                    yield ChatAgentChunk(
                        delta=ChatAgentMessage(
                            id=str(uuid4()),
                            role=m["role"],
                            content=m["content"],
                            name=m.get("name", None),
                        )
                    )
