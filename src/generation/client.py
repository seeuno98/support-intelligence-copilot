from __future__ import annotations

from typing import Protocol

import httpx


class LLMError(RuntimeError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class DeterministicClient:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        evidence = user_prompt.split("EVIDENCE:\n", 1)[-1].split("\n\nQUESTION:", 1)[0]
        first = evidence.split("\n", 1)[-1].strip()
        return first[:700] if first else "I could not find enough information in the available support documentation."


class OpenAICompatibleClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float, max_tokens: int) -> None:
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.api_key, self.model, self.timeout, self.max_tokens = api_key, model, timeout, max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = httpx.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"]).strip()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("LLM request timed out") from exc
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
