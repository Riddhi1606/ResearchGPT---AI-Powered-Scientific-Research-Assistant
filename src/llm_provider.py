"""LLM providers: Groq (OpenAI-compatible HTTP API), local Ollama, or none."""
from __future__ import annotations

from abc import ABC, abstractmethod

import requests

from .config import Settings


class LLMError(RuntimeError):
    """Provider call failed (network, auth, rate limit...)."""


class BaseProvider(ABC):
    name: str = "none"

    @abstractmethod
    def is_configured(self) -> bool: ...

    def setup_message(self) -> str:
        return ""

    @abstractmethod
    def generate(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 900) -> str: ...


class NoProvider(BaseProvider):
    name = "none"

    def is_configured(self) -> bool:
        return False

    def setup_message(self) -> str:
        return (
            "No LLM provider is configured, so ResearchGPT is running in retrieval-only mode "
            "(it shows the most relevant passages with citations, but does not write answers). "
            "To enable generated answers, copy .env.example to .env and set GROQ_API_KEY "
            "(or set LLM_PROVIDER=ollama with a local Ollama server)."
        )

    def generate(self, system, user, temperature=0.1, max_tokens=900):
        raise LLMError("No LLM provider configured.")


class GroqProvider(BaseProvider):
    name = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, api_key: str, model: str):
        self.api_key, self.model = api_key, model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def setup_message(self) -> str:
        if self.is_configured():
            return ""
        return (
            "GROQ_API_KEY is not set. Create a free key at https://console.groq.com, then put "
            "GROQ_API_KEY=... in a local .env file (never commit it) or in your host's secrets. "
            "Until then ResearchGPT runs in retrieval-only mode."
        )

    def generate(self, system, user, temperature=0.1, max_tokens=900):
        if not self.is_configured():
            raise LLMError(self.setup_message())
        try:
            r = requests.post(
                self.URL,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Could not reach Groq: {exc}") from exc
        if r.status_code == 401:
            raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.")
        if r.status_code == 429:
            raise LLMError("Groq rate limit reached (429). Wait a moment and retry.")
        if r.status_code != 200:
            raise LLMError(f"Groq returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("Unexpected response format from Groq.") from exc


class OllamaProvider(BaseProvider):
    name = "ollama"

    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model

    def is_configured(self) -> bool:
        return True  # reachability is checked at call time

    def setup_message(self) -> str:
        return f"Ollama must be running at {self.url} with the model '{self.model}' pulled (`ollama pull {self.model}`)."

    def generate(self, system, user, temperature=0.1, max_tokens=900):
        try:
            r = requests.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                timeout=180,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Could not reach Ollama at {self.url}: {exc}") from exc
        if r.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["message"]["content"].strip()
        except (KeyError, ValueError) as exc:
            raise LLMError("Unexpected response format from Ollama.") from exc


def get_provider(s: Settings) -> BaseProvider:
    if s.llm_provider == "groq":
        return GroqProvider(s.groq_api_key, s.groq_model)
    if s.llm_provider == "ollama":
        return OllamaProvider(s.ollama_url, s.ollama_model)
    return NoProvider()
