from pathlib import Path

import pytest

from pmrag.config import PROJECT_ROOT, Settings


def test_defaults_without_environment():
    s = Settings.from_env({})
    assert s.gen_model == "llama3.2"
    assert s.judge_model == "qwen2.5:7b"
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.top_k == 4
    assert s.chroma_host is None
    assert s.data_dir == PROJECT_ROOT / "data" / "postmortems"


def test_environment_overrides():
    s = Settings.from_env({
        "TOP_K": "8",
        "GEN_MODEL": "llama3.2:1b",
        "CHROMA_HOST": "chromadb",
        "CHROMA_PORT": "9000",
        "DATA_DIR": "/tmp/pm",
    })
    assert s.top_k == 8
    assert s.gen_model == "llama3.2:1b"
    assert s.chroma_host == "chromadb"
    assert s.chroma_port == 9000
    assert s.data_dir == Path("/tmp/pm")


def test_blank_values_fall_back_to_defaults():
    s = Settings.from_env({"GEN_MODEL": "   ", "TOP_K": ""})
    assert s.gen_model == "llama3.2"
    assert s.top_k == 4


@pytest.mark.parametrize("env, message", [
    ({"TOP_K": "0"}, "TOP_K must be >= 1"),
    ({"TOP_K": "four"}, "TOP_K must be an integer"),
    ({"OLLAMA_HOST": "localhost:11434"}, "OLLAMA_HOST must start with"),
])
def test_invalid_values_fail_fast(env, message):
    with pytest.raises(ValueError, match=message):
        Settings.from_env(env)


def test_settings_are_immutable():
    s = Settings.from_env({})
    with pytest.raises(AttributeError):
        s.top_k = 10  # type: ignore[misc]


def test_served_configuration_defaults_and_overrides():
    d = Settings.from_env({})
    assert (d.retrieval_method, d.context_mode, d.llm_timeout_s) == ("dense", "incidents", 180)
    s = Settings.from_env({"CONTEXT_MODE": "sections", "RETRIEVAL_METHOD": "rerank", "LLM_TIMEOUT_S": "30"})
    assert (s.retrieval_method, s.context_mode, s.llm_timeout_s) == ("rerank", "sections", 30)


def test_rejects_unknown_context_mode():
    with pytest.raises(ValueError, match="CONTEXT_MODE"):
        Settings.from_env({"CONTEXT_MODE": "documents"})


def test_torch_threads_setting_is_applied():
    from pmrag.index import configure_torch

    assert Settings.from_env({}).torch_threads == 2
    assert configure_torch(Settings.from_env({"TORCH_THREADS": "1"})) == 1
    assert configure_torch(Settings.from_env({})) == 2
    with pytest.raises(ValueError, match="TORCH_THREADS"):
        Settings.from_env({"TORCH_THREADS": "0"})
