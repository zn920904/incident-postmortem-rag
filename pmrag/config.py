"""Runtime configuration read from environment variables.

All settings have safe local defaults so tests and scripts run without a .env file.
Nothing here loads models or opens connections; that happens lazily elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name, "").strip()
    return value if value else default


def _get_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = _get(env, name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    ollama_host: str = "http://localhost:11434"
    gen_model: str = "llama3.2"
    judge_model: str = "qwen2.5:7b"
    embedding_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 4
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "postmortems")
    chroma_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "chroma_db")
    chroma_host: str | None = None
    chroma_port: int = 8000
    collection: str = "postmortems"
    api_key: str = ""

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"TOP_K must be >= 1, got {self.top_k}")
        if not self.ollama_host.startswith(("http://", "https://")):
            raise ValueError(f"OLLAMA_HOST must start with http:// or https://, got {self.ollama_host!r}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        d = cls()
        return cls(
            ollama_host=_get(env, "OLLAMA_HOST", d.ollama_host),
            gen_model=_get(env, "GEN_MODEL", d.gen_model),
            judge_model=_get(env, "JUDGE_MODEL", d.judge_model),
            embedding_model=_get(env, "EMBEDDING_MODEL", d.embedding_model),
            rerank_model=_get(env, "RERANK_MODEL", d.rerank_model),
            top_k=_get_int(env, "TOP_K", d.top_k),
            data_dir=Path(_get(env, "DATA_DIR", str(d.data_dir))),
            chroma_dir=Path(_get(env, "CHROMA_DIR", str(d.chroma_dir))),
            chroma_host=env.get("CHROMA_HOST") or None,
            chroma_port=_get_int(env, "CHROMA_PORT", d.chroma_port),
            collection=_get(env, "CHROMA_COLLECTION", d.collection),
            api_key=env.get("API_KEY", ""),
        )
