import sys
import types

import pytest
from langchain_core.tools import tool

from dataworker.config import Settings
from dataworker.llm import InMemoryUsageRecorder, LLMConfigError, ManagedChatModel, get_chat_model
from tests.llm.conftest import HttpError


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def test_bind_tools_routes_through_wrapper(make_model, recorder):
    m = make_model([HttpError(503), "ok"])
    bound = m.bind_tools([add])
    assert bound.invoke("hi").content == "ok"  # retry still applied
    assert len(recorder.events) == 1  # usage still recorded
    assert m.inner.calls[-1]["tools"] == ["add"]  # type: ignore[attr-defined]


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


def test_unknown_provider():
    with pytest.raises(LLMConfigError, match="unknown"):
        get_chat_model(_settings(llm_provider="nope"))


def test_hosted_requires_config():
    with pytest.raises(LLMConfigError, match="LLM_API_KEY"):
        get_chat_model(_settings(llm_provider="hosted", llm_base_url="http://x", llm_model="m"))


def test_missing_extra_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_ollama", None)  # forces ImportError
    with pytest.raises(LLMConfigError, match="--extra llm"):
        get_chat_model(_settings(llm_provider="ollama", llm_model="m"))


def _fake_module(monkeypatch, module: str, cls_name: str):
    captured: dict = {}

    from tests.llm.conftest import ScriptedChatModel

    class Fake(ScriptedChatModel):
        def __init__(self, **kw):
            captured.update(kw)
            super().__init__(script=[], calls=[])

    mod = types.ModuleType(module)
    setattr(mod, cls_name, Fake)
    monkeypatch.setitem(sys.modules, module, mod)
    return captured


def test_hosted_factory_passes_config_and_disables_sdk_retries(monkeypatch):
    captured = _fake_module(monkeypatch, "langchain_openai", "ChatOpenAI")
    rec = InMemoryUsageRecorder()
    m = get_chat_model(
        _settings(
            llm_provider="hosted",
            llm_base_url="https://example.test/v1",
            llm_model="some-model",
            llm_api_key="placeholder",
            llm_max_attempts=3,
        ),
        recorder=rec,
        run_id="r",
        caller="c",
    )
    assert isinstance(m, ManagedChatModel)
    assert captured["base_url"] == "https://example.test/v1"
    assert captured["model"] == "some-model"
    assert captured["max_retries"] == 0
    assert m.policy.max_attempts == 3 and m.model_name == "some-model" and m.run_id == "r"


def test_ollama_factory(monkeypatch):
    captured = _fake_module(monkeypatch, "langchain_ollama", "ChatOllama")
    get_chat_model(_settings(llm_provider="ollama", llm_model="llama3.1"))
    assert captured["model"] == "llama3.1"
    assert captured["base_url"] == "http://localhost:11434"


def test_hosted_defaults_to_openai_without_base_url(monkeypatch):
    captured = _fake_module(monkeypatch, "langchain_openai", "ChatOpenAI")
    get_chat_model(
        _settings(
            llm_provider="hosted",
            llm_model="some-model",
            llm_api_key="placeholder",
        )
    )
    assert captured["base_url"] is None
    assert captured["model"] == "some-model"


def test_temperature_defaults_to_provider_default(monkeypatch):
    captured = _fake_module(monkeypatch, "langchain_openai", "ChatOpenAI")
    base = {"llm_provider": "hosted", "llm_model": "m", "llm_api_key": "placeholder"}
    get_chat_model(_settings(**base))
    assert captured["temperature"] is None
    get_chat_model(_settings(**base, llm_temperature=0.0))
    assert captured["temperature"] == 0.0
