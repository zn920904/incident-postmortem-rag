"""LLM access behind a small interface, with a disk cache.

Generation and judging run on a local Ollama server. Calls are deterministic
(temperature 0, fixed seed), so a cache keyed by model, options and prompt can safely
replay them: an evaluation interrupted halfway resumes without repeating finished
calls, which matters on a CPU-only laptop where one judge call can take a minute.

Tests use FakeLLM-style objects that implement the same ``complete`` method.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pmrag.config import PROJECT_ROOT, Settings

CACHE_DIR = PROJECT_ROOT / ".cache" / "llm"


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        """Return the model's reply to one system + user message pair."""
        ...


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class OllamaLLM:
    """Chat model served by Ollama, called through LangChain's ChatOllama."""

    model: str
    base_url: str
    num_ctx: int = 4096
    num_predict: int = 512
    seed: int = 42
    timeout: float | None = None  # seconds per request; None waits indefinitely (batch evaluation)
    _clients: dict = field(default_factory=dict, repr=False)

    def _client(self, json_mode: bool):
        if json_mode not in self._clients:
            from langchain_ollama import ChatOllama

            self._clients[json_mode] = ChatOllama(
                model=self.model,
                base_url=self.base_url,
                temperature=0,
                seed=self.seed,
                num_ctx=self.num_ctx,
                num_predict=self.num_predict,
                format="json" if json_mode else None,
                client_kwargs={"timeout": self.timeout},
            )
        return self._clients[json_mode]

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        reply = self._client(json_mode).invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return str(reply.content).strip()

    def options(self) -> dict:
        return {"num_ctx": self.num_ctx, "num_predict": self.num_predict, "seed": self.seed, "temperature": 0}


class CachedLLM:
    """Wraps any LLM; stores each reply in .cache/llm/<sha256>.json (git-ignored)."""

    def __init__(self, inner: LLM, cache_dir: Path = CACHE_DIR) -> None:
        self.inner = inner
        self.model = inner.model
        self.cache_dir = cache_dir
        self.hits = 0
        self.misses = 0

    def _key(self, system: str, user: str, json_mode: bool) -> str:
        options = getattr(self.inner, "options", dict)()
        return sha256(json.dumps([self.model, options, json_mode, system, user], sort_keys=True))

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        path = self.cache_dir / f"{self._key(system, user, json_mode)}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text())["reply"]
        self.misses += 1
        reply = self.inner.complete(system, user, json_mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": self.model, "reply": reply}))
        return reply


def generator_llm(settings: Settings, cache: bool = True) -> LLM:
    llm = OllamaLLM(model=settings.gen_model, base_url=settings.ollama_host)
    return CachedLLM(llm) if cache else llm


def judge_llm(settings: Settings, cache: bool = True) -> LLM:
    llm = OllamaLLM(model=settings.judge_model, base_url=settings.ollama_host, num_predict=1024)
    return CachedLLM(llm) if cache else llm
