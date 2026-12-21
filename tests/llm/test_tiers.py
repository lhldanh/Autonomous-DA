import json
import sys
import types

import pytest

from dataworker.config import Settings
from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.llm import (
    InMemoryUsageRecorder,
    LLMConfigError,
    ModelTiers,
    PriceTable,
    UsageRow,
    get_chat_model,
    summarize_by_tier,
    tier_for_caller,
    total_cost,
)
from tests.llm.conftest import ScriptedChatModel


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("caller", "tier"),
    [
        ("plan", "planner"),
        ("clarifier", "planner"),
        ("text2sql", "investigator"),
        ("investigator", "investigator"),
        ("investigator-3", "investigator"),
        ("investigator.model", "investigator"),
        ("reflect", "orchestrator"),
        ("synthesizer", "orchestrator"),
        ("verifier", "verifier"),
        ("verifier.model", "verifier"),
        ("fault_critic", "verifier"),
        ("eval_judge", "verifier"),
        ("probe", "default"),
        ("naive_text2sql", "default"),
        ("unlabeled", "default"),
    ],
)
def test_tier_for_caller(caller, tier):
    assert tier_for_caller(caller) == tier


def test_no_tier_env_means_every_caller_gets_the_default_model():
    tiers = ModelTiers.from_settings(_settings(llm_model="base"))
    assert {tiers.model_for(c) for c in ("plan", "text2sql", "reflect", "verifier", "x")} == {
        "base"
    }


def test_tiers_fall_back_per_tier():
    tiers = ModelTiers.from_settings(
        _settings(llm_model="base", llm_model_investigator="cheap", llm_model_verifier="")
    )
    assert tiers.model_for("investigator-1") == "cheap"
    assert tiers.model_for("text2sql") == "cheap"
    assert tiers.model_for("verifier") == "base"  # empty string counts as unset
    assert tiers.model_for("plan") == "base"


def test_synthesizer_falls_back_to_orchestrator_then_default():
    t = ModelTiers.from_settings
    assert t(_settings(llm_model="base")).model_for("synthesizer") == "base"
    orch = t(_settings(llm_model="base", llm_model_orchestrator="big"))
    assert orch.model_for("synthesizer") == "big"
    assert orch.model_for("reflect") == "big"
    own = t(_settings(llm_model="base", llm_model_orchestrator="big", llm_model_synthesizer="syn"))
    assert own.model_for("synthesizer") == "syn"
    assert own.model_for("reflect") == "big"  # the override does not leak to the orchestrator


def _capture(monkeypatch) -> list[dict]:
    seen: list[dict] = []

    class Fake(ScriptedChatModel):
        def __init__(self, **kw):
            seen.append(kw)
            super().__init__(script=["ok"], calls=[])

    mod = types.ModuleType("langchain_openai")
    mod.ChatOpenAI = Fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", mod)
    return seen


def test_get_chat_model_uses_tier_model_and_recorder_logs_it(monkeypatch):
    seen = _capture(monkeypatch)
    rec = InMemoryUsageRecorder()
    s = _settings(llm_model="big", llm_model_investigator="small", llm_api_key="k")
    inv = get_chat_model(s, recorder=rec, run_id="r", caller="investigator")
    pl = get_chat_model(s, recorder=rec, run_id="r", caller="plan")
    inv.invoke("hi")
    pl.invoke("hi")
    assert [k["model"] for k in seen] == ["small", "big"]
    assert [(e.caller, e.model) for e in rec.events] == [("investigator", "small"), ("plan", "big")]


def test_tier_model_alone_is_enough_for_its_callers(monkeypatch):
    _capture(monkeypatch)
    s = _settings(llm_model_verifier="v", llm_api_key="k")
    assert get_chat_model(s, caller="verifier").model_name == "v"
    with pytest.raises(LLMConfigError, match="LLM_MODEL"):
        get_chat_model(s, caller="plan")


def test_price_lookup_exact_prefix_and_unknown():
    t = PriceTable()
    assert t.cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert t.cost("gpt-4o-mini-2024-07-18", 1_000_000, 0) == pytest.approx(0.15)  # not gpt-4o
    assert t.cost("gpt-4o-2024-08-06", 0, 1_000_000) == pytest.approx(10.0)
    assert t.cost("mystery", 5, 5) is None
    assert t.cost(None, 5, 5) is None


def test_llm_prices_override_and_validation():
    t = PriceTable.from_settings(_settings(llm_prices=json.dumps({"my-model": [1, 2]})))
    assert t.cost("my-model", 1_000_000, 1_000_000) == pytest.approx(3.0)
    assert t.cost("gpt-4o", 1_000_000, 0) == pytest.approx(2.5)  # built-ins stay
    with pytest.raises(LLMConfigError, match="LLM_PRICES"):
        PriceTable.from_settings(_settings(llm_prices="not json"))
    with pytest.raises(LLMConfigError, match="LLM_PRICES"):
        PriceTable.from_settings(_settings(llm_prices='{"m": [1]}'))


def test_summary_costs_each_tier_at_its_own_model_price():
    rows = [
        UsageRow("plan", "gpt-4.1", 1000, 100),
        UsageRow("investigator", "gpt-4.1-mini", 2000, 200),
        UsageRow("investigator-2", "gpt-4.1-mini-2025-04-14", 1000, 100),
        UsageRow("verifier.model", "gpt-4.1", 500, 50),
    ]
    by = summarize_by_tier(rows)
    assert set(by) == {"planner", "investigator", "verifier"}
    inv = by["investigator"]
    assert (inv.calls, inv.input_tokens, inv.output_tokens) == (2, 3000, 300)
    assert inv.cost_usd == pytest.approx(3000 * 0.4e-6 + 300 * 1.6e-6)
    assert by["planner"].cost_usd == pytest.approx(1000 * 2e-6 + 100 * 8e-6)
    assert inv.models == ("gpt-4.1-mini", "gpt-4.1-mini-2025-04-14")
    assert total_cost(by) == pytest.approx(sum(u.cost_usd for u in by.values()))  # type: ignore[misc]


def test_unpriced_model_makes_tier_and_total_cost_unknown():
    by = summarize_by_tier([UsageRow("plan", "gpt-4.1", 10, 1), UsageRow("plan", "x", 10, 1)])
    assert by["planner"].cost_usd is None and total_cost(by) is None
    assert by["planner"].total_tokens == 22


def test_recorder_by_tier_filters_by_run(monkeypatch):
    _capture(monkeypatch)
    rec = InMemoryUsageRecorder()
    s = _settings(llm_model="gpt-4.1", llm_model_investigator="gpt-4.1-mini", llm_api_key="k")
    for run, caller in (("a", "plan"), ("a", "investigator"), ("b", "plan")):
        get_chat_model(s, recorder=rec, run_id=run, caller=caller).invoke("hi")
    assert {t: u.calls for t, u in rec.by_tier("a").items()} == {"planner": 1, "investigator": 1}
    assert rec.by_tier("a")["investigator"].models == ("gpt-4.1-mini",)
    assert sum(u.calls for u in rec.by_tier().values()) == 3


def test_event_without_model_name_falls_back_to_wrapper_model(make_model):
    m = make_model(["ok"])
    assert m._generate([]).llm_output == {"model_name": "fake-model"}  # type: ignore[arg-type]


def test_sink_events_roundtrip_shape():
    # the API summarises persisted llm_call events: node = caller, payload.model, token columns
    sink = InMemoryEventSink()
    sink.emit(
        "r", EventType.LLM_CALL, node="verifier.model", payload={"model": "m"}, input_tokens=1
    )
    (e,) = sink.list_events("r")
    assert tier_for_caller(e.node or "") == "verifier" and e.payload["model"] == "m"
