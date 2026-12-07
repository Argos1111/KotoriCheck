from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.config import LLMProviderConfig

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


class LLMResponse(BaseModel):
    provider_id: str
    model_name: str
    content: str
    thinking_trace: str | None = None
    parsed_json: dict[str, Any] | list[Any] | None = None
    raw_response: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    request_meta: dict[str, Any] = Field(default_factory=dict)


def extract_thinking_and_content(message: dict[str, Any]) -> tuple[str | None, str]:
    """
    Robustly separate thinking traces from final assistant content across OpenAI-compatible
    reasoning servers (vLLM / llama.cpp reasoning_content field or inline <think>...</think>).
    """
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    raw_content = str(message.get("content") or "")

    traces: list[str] = []
    if reasoning:
        traces.append(str(reasoning).strip())

    inline_matches = _THINK_TAG_RE.findall(raw_content)
    if inline_matches:
        traces.extend(m.strip() for m in inline_matches if m.strip())
        clean_content = _THINK_TAG_RE.sub("", raw_content).strip()
    else:
        # Handle unclosed <think> gracefully if model hit max_tokens inside think block
        if "<think>" in raw_content and "</think>" not in raw_content:
            before, after = raw_content.split("<think>", 1)
            traces.append(after.strip())
            clean_content = before.strip()
        else:
            clean_content = raw_content.strip()

    thinking = "\n\n".join(traces) if traces else None
    return thinking, clean_content


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the most likely JSON object from LLM text (raw JSON, fenced block, or brace scan)."""
    if not text:
        return None
    stripped = text.strip()
    # 1. Direct parse
    try:
        val = json.loads(stripped)
        if isinstance(val, dict):
            return val
    except Exception:
        pass

    # 2. Markdown code fence
    for m in _CODE_FENCE_JSON_RE.finditer(stripped):
        try:
            val = json.loads(m.group(1))
            if isinstance(val, dict):
                return val
        except Exception:
            continue

    # 3. Balanced outer brace scan (from last or first '{')
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        candidate = stripped[first : last + 1]
        try:
            val = json.loads(candidate)
            if isinstance(val, dict):
                return val
        except Exception:
            pass
    return None


class OpenAICompatibleLLMAdapter:
    """
    Unified OpenAI-compatible Chat Completions adapter with provider capability guards
    (works for local LLM-jp 4.1-32b-a3b-thinking, Sarashina3.2, and PLaMo 3.1 Prime).
    """

    def __init__(self, provider_id: str, config: LLMProviderConfig) -> None:
        self.provider_id = provider_id
        self.config = config

    def _headers(self) -> dict[str, str]:
        api_key = self.config.get_api_key()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        use_json_mode: bool = True,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        eff_reasoning = reasoning_effort if reasoning_effort is not None else self.config.reasoning_effort
        omit_temp_for_reasoning = (
            self.config.adapter == "plamo"
            and bool(eff_reasoning)
            and eff_reasoning != "none"
        )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
        if not omit_temp_for_reasoning:
            payload["temperature"] = temperature
        if eff_reasoning:
            payload["reasoning_effort"] = eff_reasoning
        if use_json_mode and self.config.capabilities.supports_structured_outputs:
            payload["response_format"] = {"type": "json_object"}

        request_meta: dict[str, Any] = {
            "model": self.config.model,
            "temperature": None if omit_temp_for_reasoning else temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": eff_reasoning,
            "json_mode": bool(payload.get("response_format")),
            "retry_count": 0,
        }

        def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
            if response is not None:
                ra = response.headers.get("Retry-After")
                if ra:
                    try:
                        return min(35.0, max(0.5, float(ra)))
                    except ValueError:
                        pass
            return min(30.0, 2.0 * (2**attempt) + random.uniform(0.2, 1.0))

        t0 = time.perf_counter()
        max_retries = 4
        resp: httpx.Response | None = None
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            for attempt in range(max_retries + 1):
                try:
                    resp = await client.post(url, headers=self._headers(), json=payload)
                    # Some providers reject response_format={"type":"json_object"} -> graceful retry without it
                    if resp.status_code in (400, 422) and "response_format" in payload:
                        payload.pop("response_format", None)
                        request_meta["json_mode"] = False
                        request_meta["json_mode_fallback"] = True
                        resp = await client.post(url, headers=self._headers(), json=payload)
                    # Some reasoning endpoints also reject temperature when reasoning_effort is enabled
                    if (
                        resp.status_code in (400, 422)
                        and "temperature" in payload
                        and "reasoning_effort" in payload
                    ):
                        payload.pop("temperature", None)
                        request_meta["temperature"] = None
                        request_meta["temperature_fallback"] = True
                        resp = await client.post(url, headers=self._headers(), json=payload)

                    if resp.status_code in (429, 502, 503, 504) and attempt < max_retries:
                        request_meta["retry_count"] = attempt + 1
                        request_meta["last_retry_status"] = resp.status_code
                        await asyncio.sleep(_retry_delay(attempt, resp))
                        continue
                    break
                except (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError):
                    if attempt < max_retries:
                        request_meta["retry_count"] = attempt + 1
                        await asyncio.sleep(_retry_delay(attempt))
                        continue
                    raise

        assert resp is not None
        latency_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        body = resp.json()

        choices = body.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        thinking, content = extract_thinking_and_content(message)
        parsed = extract_json_object(content)

        return LLMResponse(
            provider_id=self.provider_id,
            model_name=str(body.get("model") or self.config.model),
            content=content,
            thinking_trace=thinking,
            parsed_json=parsed,
            raw_response=body,
            latency_ms=latency_ms,
            request_meta=request_meta,
        )


def create_llm_adapter(provider_id: str, config: LLMProviderConfig) -> OpenAICompatibleLLMAdapter:
    return OpenAICompatibleLLMAdapter(provider_id=provider_id, config=config)
