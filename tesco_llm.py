import os
from typing import Any, List, Optional

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class TescoChatModel(BaseChatModel):
    """LangChain chat model that calls the Tesco EA Garage endpoint."""

    model: str = "gpt-4.1-mini"
    temperature: float = 0.7
    max_tokens: int = 500
    top_p: float = 0.9
    url: str = "http://tpc03500bg1243.tgrc.tesco.org:8000/api/chat/completions/v1"
    timeout: int = 60

    @property
    def _llm_type(self) -> str:
        return "tesco-ea-garage"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # EA Garage takes one system prompt and one user prompt,
        # so we merge LangChain's message list into those two fields.
        system_parts = [str(m.content) for m in messages if isinstance(m, SystemMessage)]
        user_parts = [str(m.content) for m in messages if not isinstance(m, SystemMessage)]

        payload = {
            "employee_id": os.environ["EA_GARAGE_EMPLOYEE_ID"],
            "system_prompt": "\n".join(system_parts) or "You are a helpful assistant.",
            "user_prompt": "\n\n".join(user_parts),
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }
        headers = {
            "X-API-Key": os.environ["EA_GARAGE_API_KEY"],
            "Content-Type": "application/json",
        }

        resp = requests.post(self.url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        message = AIMessage(
            content=data.get("response", ""),
            response_metadata={
                "finish_reason": data.get("finish_reason"),
                "usage": data.get("usage", {}),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])