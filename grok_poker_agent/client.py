from __future__ import annotations

import time
from typing import Any

from .config import XAIConfig
from .types import ModelResponse


class XAIModelClient:
    def __init__(self, config: XAIConfig) -> None:
        self.config = config
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            self.config.require_live_ready()
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
            )
        return self._client

    def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        conversation_id: str | None = None,
        previous_response_id: str | None = None,
    ) -> ModelResponse:
        client = self._ensure_client()
        last_error = None
        for attempt in range(self.config.request_retries + 1):
            try:
                return self._responses_call(
                    client,
                    messages,
                    conversation_id=conversation_id,
                    previous_response_id=previous_response_id,
                )
            except Exception as exc:
                last_error = exc
                if attempt >= self.config.request_retries:
                    break
                time.sleep(self.config.retry_backoff_seconds * (attempt + 1))

        try:
            return self._chat_call(client, messages, conversation_id=conversation_id)
        except Exception:
            if last_error is not None:
                raise last_error
            raise

    def _responses_call(
        self,
        client,
        messages: list[dict[str, str]],
        *,
        conversation_id: str | None,
        previous_response_id: str | None,
    ) -> ModelResponse:
        extra_headers = {"x-grok-conv-id": conversation_id} if conversation_id else None
        extra_body = {"prompt_cache_key": conversation_id} if conversation_id else None
        response = client.responses.create(
            model=self.config.model,
            input=messages,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            previous_response_id=previous_response_id if previous_response_id else None,
            store=False,
            extra_headers=extra_headers,
            extra_body=extra_body,
        )
        output_text = getattr(response, "output_text", None) or self._extract_text_from_response(response)
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None) if usage is not None else None
        output_tokens = getattr(usage, "output_tokens", None) if usage is not None else None
        cached_tokens = None
        if usage is not None:
            details = getattr(usage, "input_tokens_details", None)
            cached_tokens = getattr(details, "cached_tokens", None) if details is not None else None
        return ModelResponse(
            text=output_text,
            response_id=getattr(response, "id", None),
            transport="responses",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )

    def _chat_call(self, client, messages: list[dict[str, str]], *, conversation_id: str | None) -> ModelResponse:
        extra_headers = {"x-grok-conv-id": conversation_id} if conversation_id else None
        extra_body = {"prompt_cache_key": conversation_id} if conversation_id else None
        completion = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_completion_tokens=self.config.max_output_tokens,
            store=False,
            extra_headers=extra_headers,
            extra_body=extra_body,
        )
        usage = getattr(completion, "usage", None)
        return ModelResponse(
            text=completion.choices[0].message.content or "",
            response_id=getattr(completion, "id", None),
            transport="chat.completions",
            input_tokens=getattr(usage, "prompt_tokens", None) if usage is not None else None,
            output_tokens=getattr(usage, "completion_tokens", None) if usage is not None else None,
            cached_tokens=None,
        )

    @staticmethod
    def _extract_text_from_response(response: Any) -> str:
        output_items = getattr(response, "output", None) or []
        parts: list[str] = []
        for item in output_items:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if text:
                    parts.append(text)
        return "\n".join(parts)
