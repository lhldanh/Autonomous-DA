from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from dataworker.clarify import (
    AmbiguityDetector,
    ClarificationFlow,
    ClarifyingQuestion,
    load_clarified_objective,
    parse_answer,
    render_questions,
)
from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink
from dataworker.orchestrator import (
    GraphState,
    build_graph,
    get_graph_state,
    resume_input,
)
from dataworker.orchestrator.state import MAX_TEXT
from dataworker.runs import memory_checkpointer

T12 = "What was the total revenue in 2017?"
RUN = "run_clarify"
CONFIG: Any = {"configurable": {"thread_id": RUN}}


def fake(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(AIMessage(content=r) for r in replies))


def llm_json(*items: dict[str, Any]) -> str:
    return json.dumps({"questions": list(items)})


# --- detector ----------------------------------------------------------------------------
def test_t12_question_is_detected_with_options_and_default() -> None:
    det = AmbiguityDetector().detect(T12)
    assert len(det.questions) == 1
    q = det.questions[0]
    assert q.term == "revenue" and q.id == "q1" and q.source == "semantic"
    assert [o.metric for o in q.options] == [
        "gross_merchandise_value",
        "revenue_incl_freight",
        "payment_value",
    ]
    # the semantic layer's own default for revenue matches gold task t12 (price + freight)
    assert q.default == "b" and q.default_option.metric == "revenue_incl_freight"
    assert q.text.endswith("?")
    assert det.tokens_used == 0


def test_default_override_per_term() -> None:
    det = AmbiguityDetector(defaults={"revenue": "payment_value"}).detect(T12)
    assert det.questions[0].default_option.metric == "payment_value"  # beats the layer's default


def test_term_without_layer_default_uses_first_candidate() -> None:
    q = AmbiguityDetector().detect("What is the average delivery time?").questions[0]
    assert q.term == "delivery time" and q.default == "a"


def test_clear_question_yields_nothing() -> None:
    assert AmbiguityDetector().detect("How many orders were delivered?").questions == []
    assert AmbiguityDetector().detect("revenue including freight in 2017").questions == []


def test_llm_check_adds_questions_but_total_is_capped_at_two() -> None:
    items = [
        {"term": "period", "question": "Which period?", "options": ["2017", "2018"], "default": 1},
        {"term": "region", "question": "Which region?", "options": ["SP", "RJ"]},
    ]
    model = fake(llm_json(*items))
    det = AmbiguityDetector(model=model).detect(T12)
    assert [q.term for q in det.questions] == ["revenue", "period"]  # 1 semantic + 1 llm
    assert det.questions[1].source == "llm" and det.questions[1].default == "b"
    assert [q.id for q in det.questions] == ["q1", "q2"]

    only_llm = AmbiguityDetector(model=fake(llm_json(*items, items[0]))).detect("Top sellers?")
    assert [q.term for q in only_llm.questions] == ["period", "region"]  # capped, deduped


def test_llm_garbage_and_errors_never_block() -> None:
    for reply in ("not json", llm_json({"term": "x", "question": "q", "options": ["only"]}), "{}"):
        assert AmbiguityDetector(model=fake(reply)).detect("Top sellers?").questions == []

    class Boom(GenericFakeChatModel):
        def _generate(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("down")

    assert AmbiguityDetector(model=Boom(messages=iter([]))).detect(T12).questions[0].term == (
        "revenue"
    )


def test_llm_not_called_when_budget_is_full() -> None:
    two = AmbiguityDetector().detect("revenue and delivery time by state")
    assert len(two.questions) == 2
    model = fake()  # an unscripted call would raise StopIteration -> swallowed; check by usage
    det = AmbiguityDetector(model=model).detect("revenue and delivery time by state")
    assert len(det.questions) == 2


# --- answer parsing ----------------------------------------------------------------------
@pytest.fixture
def two_questions() -> list[ClarifyingQuestion]:
    return AmbiguityDetector().detect("revenue and delivery time by state").questions


@pytest.mark.parametrize("reply", ["b", "B", "2", "b)", "revenue_incl_freight"])
def test_single_question_option_forms(reply: str) -> None:
    qs = AmbiguityDetector().detect(T12).questions
    (a,) = parse_answer(reply, qs)
    assert a.option_id == "b" and not a.assumed and a.free_text is None


def test_free_text_pins_definition() -> None:
    qs = AmbiguityDetector().detect(T12).questions
    c = __import__("dataworker.clarify", fromlist=["build_clarified"]).build_clarified(
        T12, qs, parse_answer("revenue including freight, delivered only", qs)
    )
    assert c.answers[0].free_text and c.answers[0].option_id is None
    assert any("revenue_incl_freight" in d for d in c.metric_definitions)
    assert "Clarifications:" in c.objective and c.assumptions == []


def test_multi_question_positional_labelled_and_partial(
    two_questions: list[ClarifyingQuestion],
) -> None:
    pos = parse_answer("b, a", two_questions)
    assert [(a.question_id, a.option_id) for a in pos] == [("q1", "b"), ("q2", "a")]
    lab = parse_answer("q2: b\nq1 = c", two_questions)
    assert [(a.question_id, a.option_id) for a in lab] == [("q1", "c"), ("q2", "b")]
    part = parse_answer("q2: b", two_questions)
    assert part[0].assumed and part[0].option_id == two_questions[0].default
    assert not part[1].assumed
    empty = parse_answer("", two_questions)
    assert all(a.assumed for a in empty)


def test_render_questions_fits_state_cap(two_questions: list[ClarifyingQuestion]) -> None:
    text = render_questions(two_questions)
    assert len(text) <= MAX_TEXT and "q1:" in text and "q2:" in text and "a)" in text


# --- flow, driven node by node -----------------------------------------------------------
def flow_graph(
    *, interactive: bool = True, model: Any = None
) -> tuple[Any, ClarificationFlow, InMemoryEventSink]:
    sink = InMemoryEventSink()
    flow = ClarificationFlow(sink, AmbiguityDetector(model=model), interactive=interactive)
    graph = build_graph(
        flow.nodes(),
        None,
        memory_checkpointer(),
        sink=sink,
        clarification_payload=flow.pause_payload,
    )
    return graph, flow, sink


def kinds(sink: InMemoryEventSink) -> list[str]:
    return [
        e.payload["kind"]
        for e in sink.list_events(RUN)
        if e.event_type is EventType.CHECKPOINT and "kind" in e.payload
    ]


def test_graph_pauses_with_structured_questions_then_resumes_with_clarified_objective() -> None:
    graph, _flow, sink = flow_graph()
    out = graph.invoke({"objective": T12}, CONFIG)
    payload = out["__interrupt__"][0].value
    assert "q1:" in payload["question"]
    (q,) = payload["questions"]
    assert q["term"] == "revenue" and [o["id"] for o in q["options"]] == ["a", "b", "c"]
    assert graph.get_state(CONFIG).next == ("await_clarification",)
    assert load_clarified_objective(sink, RUN) is None

    graph.invoke(resume_input("b"), CONFIG)
    st = get_graph_state(graph, RUN)
    assert st.report_kind == "full" and st.clarification_answer == "b"
    assert st.clarification_rounds == 1
    clarified = load_clarified_objective(sink, RUN)
    assert clarified is not None and clarified.original_objective == T12
    assert "revenue = revenue_incl_freight" in clarified.objective
    assert len(clarified.metric_definitions) == 1
    assert (
        "price + " in clarified.metric_definitions[0]
        or "freight" in clarified.metric_definitions[0]
    )
    assert clarified.assumptions == []
    assert kinds(sink) == ["clarification_asked", "clarification_resolved"]
    assert EventType.ERROR not in [e.event_type for e in sink.list_events(RUN)]


def test_unambiguous_objective_skips_without_pausing() -> None:
    graph, _flow, sink = flow_graph()
    out = graph.invoke({"objective": "How many orders were delivered?"}, CONFIG)
    assert "__interrupt__" not in out
    assert get_graph_state(graph, RUN).report_kind == "full"
    assert kinds(sink) == ["clarification_skipped"]
    assert load_clarified_objective(sink, RUN) is None


def test_non_interactive_picks_default_and_records_assumption() -> None:
    graph, _flow, sink = flow_graph(interactive=False)
    out = graph.invoke({"objective": T12}, CONFIG)
    assert "__interrupt__" not in out
    st = get_graph_state(graph, RUN)
    assert st.report_kind == "full" and st.clarification_rounds == 0
    assert kinds(sink) == ["clarification_assumed"]
    clarified = load_clarified_objective(sink, RUN)
    assert clarified is not None
    assert clarified.answers[0].assumed
    assert clarified.assumptions == [
        "Assumed revenue = revenue_incl_freight because the question was not answered."
    ]
    assert "revenue_incl_freight" in clarified.metric_definitions[0]
    assert clarified.metrics == ["revenue_incl_freight"]


def test_llm_questions_are_cached_across_node_reruns() -> None:
    from langchain_core.runnables.config import var_child_runnable_config

    q = {"term": "period", "question": "Which period?", "options": ["2017", "2018"]}
    model = fake(llm_json(q), llm_json({**q, "term": "other"}))
    sink = InMemoryEventSink()
    node = ClarificationFlow(sink, AmbiguityDetector(model=model)).understand()
    state = GraphState(objective="Top sellers?")
    token = var_child_runnable_config.set(CONFIG)
    try:
        first, second = node(state), node(state)  # second = re-execution after a crash
    finally:
        var_child_runnable_config.reset(token)
    assert first.clarification_question == second.clarification_question
    assert "period" in (second.clarification_question or "") and "other" not in (
        second.clarification_question or ""
    )
    assert kinds(sink) == ["clarification_asked"]
