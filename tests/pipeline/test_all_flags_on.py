"""Every optional module of the pipeline switched on at once, offline, plus a matrix over the pairs
of flags that touch the same files. Each flag is tested alone elsewhere; this is where they meet.

Fakes only: `SimModel` plays planner / Text-to-SQL / investigator, scripted models play the
orchestrator, verifier, critic and reflect, `FakeEmbedder` + `InMemoryVectorIndex` play hybrid
retrieval, the ledger and the memory store are in memory."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from dataworker.agents import InMemoryAgentRunRepository
from dataworker.db.models import AgentRole, AgentStatus, EventType
from dataworker.eval.offline import OFFLINE_CASES, SimConnector, SimModel
from dataworker.eval.tool_selection import build_menu_registry
from dataworker.events import InMemoryEventSink, RunCancelled
from dataworker.execution import LocalArtifactStore
from dataworker.investigator.ledger import InMemoryFindingsLedger
from dataworker.llm import InMemoryUsageRecorder, ManagedChatModel
from dataworker.llm.tiers import UsageRow, summarize_by_tier, tier_for_caller
from dataworker.memory import InMemoryMemoryStore, MemoryManager, MemoryStatus
from dataworker.pipeline import Pipeline, RunEvidenceChecker, build_pipeline
from dataworker.pipeline.config import PipelineConfig
from dataworker.planning import StepStatus
from dataworker.retrieval import FakeEmbedder, InMemoryVectorIndex, make_hybrid
from dataworker.tools import Phase
from dataworker.tools.orchestrator_tools import register_orchestrator_tools
from tests.memory.fakes import approved, draft
from tests.memory.fakes import reply as reflect_reply
from tests.orchestrator.test_orchestrator_agent import call, model_for, say
from tests.pipeline.test_verification_wiring import FakeVerifier, SupportedCritic

CASE = OFFLINE_CASES[0]  # 4 independent steps
STEPS = ["r1.s1", "r1.s2", "r1.s3", "r1.s4"]
WS = "ws_all"
RUN = "run_all"
TERMINAL = {
    AgentStatus.SUCCEEDED,
    AgentStatus.FAILED,
    AgentStatus.CANCELLED,
    AgentStatus.BUDGET_EXHAUSTED,
}

# every switch that spends calls or changes wiring; the rest (limits, budgets) keeps its default
ALL_ON: dict[str, Any] = {
    "fanout": True,
    "orchestrator_tools": True,
    "investigator_resume": True,
    "tool_retrieval": True,
    "stuck_detection": True,
    "scratchpad": True,
    "memory": True,
    "brief_memory": True,
    "reflect": True,
    "retrieval_mode": "hybrid",
    "critic": True,
    "verifier_agent": True,
    "plan_critique": True,
    "python_repair": True,
    "synthesis": True,
}


def the_flags() -> set[str]:
    """Boolean switches of `PipelineConfig` that default to off (plus hybrid mode)."""
    off = {n for n, f in PipelineConfig.model_fields.items() if f.default is False}
    return off | {"retrieval_mode"}


def test_all_flags_on_covers_every_default_off_switch() -> None:
    assert the_flags() <= set(ALL_ON), the_flags() - set(ALL_ON)
    c = PipelineConfig(**ALL_ON)
    assert (
        c.fanout
        and c.orchestrator_tools
        and c.investigator_resume
        and c.tool_retrieval
        and c.memory
        and c.brief_memory
    )
    assert c.reflect and c.critic and c.verifier_agent and c.plan_critique
    assert c.retrieval_mode == "hybrid"


class ProposingReflect(BaseChatModel):
    """Reflect model that proposes one candidate memory citing a finding the run really made."""

    ledger: Any
    n: int = 0
    calls: list[list[Any]] = []  # noqa: RUF012

    @property
    def _llm_type(self) -> str:
        return "fake-reflect"

    def _generate(self, messages: list[Any], stop=None, run_manager=None, **kwargs: Any):
        self.n += 1
        self.calls.append(list(messages))
        found = self.ledger.list(RUN)
        drafts = (
            [draft("data_quirk", "orders_status_values", "Status has five values.", [found[0].id])]
            if found
            else []
        )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=reflect_reply(*drafts)))]
        )


def orchestrator_script() -> list[Any]:
    return [
        say(
            "start everything",
            *[call("spawn_investigation", {"step_id": s}, f"c{i}") for i, s in enumerate(STEPS)],
        ),
        say("collect", call("collect_findings", {"all": True, "wait": "all"}, "c9")),
        say("done"),
    ]


class Env:
    """One run's fakes, with every model behind a `ManagedChatModel` so usage is recorded."""

    def __init__(
        self, tmp_path: Path, *, sim: SimModel | None = None, verdict: str = "inconclusive"
    ) -> None:
        self.sink = InMemoryEventSink()
        self.ledger = InMemoryFindingsLedger()
        self.store = InMemoryMemoryStore()
        self.retrieval = make_hybrid(embedder=FakeEmbedder(), index=InMemoryVectorIndex())
        self.manager = MemoryManager(
            self.store,
            evidence=RunEvidenceChecker(self.ledger, self.sink),
            sink=self.sink,
            hybrid=self.retrieval.memory,
        )
        self.agents = InMemoryAgentRunRepository()
        self.artifacts = LocalArtifactStore(tmp_path / "artifacts")
        self.sim = sim or SimModel()
        self.verifier = FakeVerifier(verdict=verdict, bound=[])
        self.critic = SupportedCritic()
        self.reflect = ProposingReflect(ledger=self.ledger, calls=[])
        self.orchestrator = model_for(*orchestrator_script(), tokens=40)
        self.recorder = InMemoryUsageRecorder()
        self.callers: list[str] = []
        self.retrieved: list[str] = []  # ids of every memory the manager handed out
        # approved vs. everything else: only the first may ever reach a prompt
        self.store.insert(approved("m_ok", "orders_status", "Orders have a status column.", ws=WS))
        self.store.insert(
            approved(
                "m_cand", "secret_cand", "CANDIDATE-ONLY-TEXT", ws=WS, status=MemoryStatus.CANDIDATE
            )
        )
        self.store.insert(
            approved(
                "m_rej", "secret_rej", "REJECTED-ONLY-TEXT", ws=WS, status=MemoryStatus.REJECTED
            )
        )
        self.store.insert(
            approved("m_stale", "secret_stale", "STALE-ONLY-TEXT", ws=WS, status=MemoryStatus.STALE)
        )
        real = self.manager.retrieve

        def spy(*a: Any, **kw: Any):
            got = real(*a, **kw)
            self.retrieved.extend(r.memory.id for r in got)
            return got

        self.manager.retrieve = spy  # type: ignore[method-assign]

    def inner(self, caller: str) -> BaseChatModel:
        return {
            "orchestrator": self.orchestrator,
            "verifier": self.verifier,
            "critic": self.critic,
            "reflect": self.reflect,
        }.get(caller, self.sim)

    def factory(self, caller: str) -> BaseChatModel:
        self.callers.append(caller)
        return ManagedChatModel(
            inner=self.inner(caller),
            recorder=self.recorder,
            model_name=f"fake-{tier_for_caller(caller)}",
            run_id=RUN,
            caller=caller,
        )

    def pipeline(self, config: PipelineConfig, **kw: Any) -> Pipeline:
        return build_pipeline(
            run_id=RUN,
            connector=SimConnector(),
            chat_model_factory=self.factory,
            artifact_store=self.artifacts,
            sink=self.sink,
            ledger=self.ledger,
            agent_repo=self.agents,
            memory=self.manager,
            memory_workspace_id=WS,
            retrieval=self.retrieval,
            config=config,
            **kw,
        )

    def events(self) -> list[Any]:
        return self.sink.list_events(RUN)

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [e.payload for e in self.events() if e.payload.get("kind") == kind]


def all_on(**kw: Any) -> PipelineConfig:
    base = {"max_parallel_investigators": 4, "llm_max_concurrency": 0, "max_sql_calls": 3}
    return PipelineConfig(**{**base, **ALL_ON, **kw})


# -- invariants -----------------------------------------------------------------------------------


def check_events(env: Env) -> None:
    seqs = [e.seq for e in env.events()]
    assert seqs and all(a < b for a, b in itertools.pairwise(seqs)), "seq must strictly increase"
    keys = [e.idempotency_key for e in env.events() if e.idempotency_key]
    assert len(keys) == len(set(keys)), "an idempotency key was recorded twice"


def check_agent_runs(env: Env) -> None:
    runs = env.agents.list(RUN)
    ids = {a.id for a in runs}
    assert runs
    for a in runs:
        assert a.status in TERMINAL, (a.role, a.status)
        assert a.parent_agent_run_id is None or a.parent_agent_run_id in ids, (a.role, a.id)
        if a.role is AgentRole.INVESTIGATOR:
            assert a.parent_agent_run_id is not None


def check_tool_roles(env: Env) -> None:
    registry = build_menu_registry()
    register_orchestrator_tools(registry, backend=None)  # type: ignore[arg-type]
    seen: set[tuple[str, str]] = set()
    for e in env.events():
        if e.event_type is not EventType.TOOL_CALL or "agent" not in e.payload:
            continue
        agent, tool, phase = e.payload["agent"], e.payload["tool"], e.payload["phase"]
        seen.add((agent, tool))
        assert tool in registry, f"unknown tool {tool} called by {agent}"
        spec = registry.get(tool)
        assert agent in spec.agents, f"{agent} called {tool}, allowed for {sorted(spec.agents)}"
        assert Phase(phase) in spec.phases, f"{agent} called {tool} in {phase}"
    assert not seen or ("investigator", "record_finding") in seen


def check_evidence(env: Env) -> None:
    findings = env.ledger.list(RUN)
    assert findings
    for f in findings:
        for art in f.evidence_artifact_ids:
            assert env.artifacts.read_provenance(art) is not None, (f.id, art)


def check_usage(env: Env) -> None:
    total = env.recorder.totals(RUN)
    by_tier = env.recorder.by_tier(RUN)
    assert total.calls > 0
    assert sum(t.calls for t in by_tier.values()) == total.calls
    assert sum(t.input_tokens for t in by_tier.values()) == total.input_tokens
    assert sum(t.output_tokens for t in by_tier.values()) == total.output_tokens
    # the llm_call events of the run record the same calls and tokens
    llm = [e for e in env.events() if e.event_type is EventType.LLM_CALL]
    assert len(llm) == total.calls - total.failed_calls  # a failed call has no tokens to log
    assert sum(e.input_tokens or 0 for e in llm) == total.input_tokens
    assert sum(e.output_tokens or 0 for e in llm) == total.output_tokens
    assert {"investigator", "planner", "orchestrator", "verifier"} <= set(by_tier)
    # the API's per-tier view (built from the persisted events' node) agrees with the recorder
    rows = [UsageRow(e.node or "", None, e.input_tokens or 0, e.output_tokens or 0) for e in llm]
    from_events = summarize_by_tier(rows)
    assert {t: (u.input_tokens, u.output_tokens) for t, u in from_events.items()} == {
        t: (u.input_tokens, u.output_tokens) for t, u in by_tier.items()
    }


def check_context(env: Env, cfg: PipelineConfig) -> None:
    built = env.kinds("context_built")
    assert built
    for b in built:
        assert b["total_tokens"] <= b["budget"], b
        if b.get("source") == "history":
            continue
        for s in b["sections"]:
            assert s["max_tokens"] is None or s["tokens"] <= s["max_tokens"], (b["agent"], s)
    assert {b["agent"] for b in built} >= {"orchestrator"}


def check_memory(env: Env) -> None:
    assert set(env.retrieved) <= {"m_ok"}, env.retrieved
    assert "m_ok" in env.retrieved
    prompts = "\n".join(text for _, text in env.sim._prompts)
    for msgs in [*env.reflect.calls, *env.orchestrator.seen]:
        prompts += "\n".join(str(m.content) for m in msgs)
    for banned in ("CANDIDATE-ONLY-TEXT", "REJECTED-ONLY-TEXT", "STALE-ONLY-TEXT"):
        assert banned not in prompts
    for m in env.store.list(WS):
        if m.id in {"m_cand", "m_rej", "m_stale"}:
            assert m.status is not MemoryStatus.APPROVED


def settle(baseline: set[int | None], timeout: float = 5.0) -> set[int | None]:
    end = time.monotonic() + timeout
    extra = {t.ident for t in threading.enumerate()} - baseline
    while extra and time.monotonic() < end:
        time.sleep(0.05)
        extra = {t.ident for t in threading.enumerate()} - baseline
    return extra


@pytest.fixture
def baseline() -> set[int | None]:
    return {t.ident for t in threading.enumerate()}


# -- the run with everything on ------------------------------------------------------------------


def test_all_flags_on_run_is_consistent(tmp_path: Path, baseline: set[int | None]) -> None:
    env = Env(tmp_path)
    cfg = all_on()
    pipe = env.pipeline(cfg)
    result = pipe.run(CASE.task.question)

    assert result.status in ("succeeded", "partial"), result.errors
    assert result.report and "## Answer" in result.report
    assert len(env.kinds("synthesis_built")) == 1  # once, whatever the model replied
    check_events(env)
    check_agent_runs(env)
    check_tool_roles(env)
    check_evidence(env)
    check_usage(env)
    check_context(env, cfg)
    check_memory(env)
    assert not settle(baseline), "threads left behind"
    proposed = [m for m in env.store.list(WS) if m.key == "orders_status_values"]
    assert [m.status for m in proposed] == [
        MemoryStatus.CANDIDATE
    ]  # reflect proposes, never approves
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None
    assert {s.status for s in tree.steps} <= {
        StepStatus.DONE,
        StepStatus.FAILED,
        StepStatus.REJECTED,
    }
    roles = {a.role for a in env.agents.list(RUN)}
    assert {AgentRole.ORCHESTRATOR, AgentRole.INVESTIGATOR, AgentRole.VERIFIER} <= roles


def test_cancel_after_the_first_wave_leaves_a_consistent_partial(
    tmp_path: Path, baseline: set[int | None]
) -> None:
    env = Env(tmp_path, sim=SimModel(latency_s=0.05))
    cancel_after_first_finding: Callable[[str], bool] = lambda _rid: bool(env.ledger.list(RUN))  # noqa: E731
    pipe = env.pipeline(all_on(), cancel_check=cancel_after_first_finding)
    with pytest.raises(RunCancelled):
        pipe.run(CASE.task.question)

    check_events(env)
    check_agent_runs(env)
    check_tool_roles(env)
    check_evidence(env)
    assert not settle(baseline), "orphan threads after a cancelled run"
    tree = pipe.plan_repo.get_current(RUN)
    assert tree is not None
    assert all(
        s.status in (StepStatus.DONE, StepStatus.PENDING, StepStatus.FAILED) for s in tree.steps
    )
    assert any(a.status is AgentStatus.CANCELLED for a in env.agents.list(RUN))


def test_all_flags_on_brief_carries_only_approved_memory(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.pipeline(all_on()).run(CASE.task.question)
    briefs = [a.brief for a in env.agents.list(RUN) if a.role is AgentRole.INVESTIGATOR]
    assert briefs
    ids = {m["id"] for b in briefs for m in b.get("memories", [])}
    assert ids == {"m_ok"}, briefs[0]


@pytest.mark.parametrize("verdict", ["supported", "contradicted"])
def test_all_flags_on_verifier_verdicts(
    tmp_path: Path, baseline: set[int | None], verdict: str
) -> None:
    env = Env(tmp_path, verdict=verdict)
    pipe = env.pipeline(all_on())
    result = pipe.run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors
    check_events(env)
    check_agent_runs(env)
    check_tool_roles(env)
    check_evidence(env)
    check_usage(env)
    check_context(env, all_on())
    check_memory(env)
    assert not settle(baseline)


def test_all_flags_on_with_a_crashing_investigator(
    tmp_path: Path, baseline: set[int | None]
) -> None:
    sim = SimModel(fail_steps=("Total order amount per status",), fail_times=99)
    env = Env(tmp_path, sim=sim)
    result = env.pipeline(all_on()).run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors
    check_events(env)
    check_agent_runs(env)
    check_tool_roles(env)
    check_evidence(env)
    check_usage(env)
    assert not settle(baseline)


def test_all_flags_on_with_tight_context_budgets(tmp_path: Path) -> None:
    env = Env(tmp_path)
    cfg = all_on(
        context_total_tokens=900,  # the planner system prompt alone is ~790 tokens (plan-v4)
        context_findings_tokens=100,
        context_memory_tokens=60,
        context_schema_tokens=200,
        brief_schema_tokens=100,
        brief_memory_tokens=60,
    )
    result = env.pipeline(cfg).run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors
    check_events(env)
    check_context(env, cfg)
    check_agent_runs(env)


# -- pairs of flags that touch the same files ----------------------------------------------------

PAIRS: list[tuple[str, ...]] = [
    ("fanout", "orchestrator_tools"),
    ("verifier_agent", "brief_memory"),
    ("tool_retrieval", "orchestrator_tools"),
    ("memory", "reflect", "retrieval_mode"),
]


def combos() -> list[dict[str, Any]]:
    """Every on/off combination of each group (the rest off); fan-out is implied where a flag
    needs it, so the pair is what changes."""
    out: list[dict[str, Any]] = []
    for group in PAIRS:
        for bits in itertools.product([False, True], repeat=len(group)):
            flags = {
                g: (("hybrid" if g == "retrieval_mode" else True) if b else None)
                for g, b in zip(group, bits, strict=True)
            }
            out.append({k: v for k, v in flags.items() if v is not None})
    return out


def _id(flags: dict[str, Any]) -> str:
    return "+".join(sorted(flags)) or "none"


@pytest.mark.parametrize("flags", combos(), ids=_id)
def test_flag_combination_runs_clean(
    tmp_path: Path, baseline: set[int | None], flags: dict[str, Any]
) -> None:
    needs_fanout = {"orchestrator_tools", "tool_retrieval", "brief_memory", "verifier_agent"}
    needs_memory = {"brief_memory", "reflect"}
    extra: dict[str, Any] = {}
    if needs_fanout & flags.keys():
        extra["fanout"] = True
    if needs_memory & flags.keys():
        extra["memory"] = True
    env = Env(tmp_path)
    cfg = PipelineConfig(
        max_parallel_investigators=4, llm_max_concurrency=0, max_sql_calls=3, **{**extra, **flags}
    )
    pipe = env.pipeline(cfg)
    result = pipe.run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), (flags, result.errors)
    check_events(env)
    check_usage_sums(env)
    if cfg.fanout:
        check_agent_runs(env)
        check_tool_roles(env)
    check_evidence(env)
    check_memory_only_approved(env)
    assert not settle(baseline), "threads left behind"


def check_usage_sums(env: Env) -> None:
    total = env.recorder.totals(RUN)
    llm = [e for e in env.events() if e.event_type is EventType.LLM_CALL]
    assert len(llm) == total.calls - total.failed_calls  # a failed call has no tokens to log
    assert sum(e.input_tokens or 0 for e in llm) == total.input_tokens
    assert sum(e.output_tokens or 0 for e in llm) == total.output_tokens


def check_memory_only_approved(env: Env) -> None:
    assert set(env.retrieved) <= {"m_ok"}, env.retrieved


def test_all_flags_on_with_the_shared_llm_queue(tmp_path: Path, baseline: set[int | None]) -> None:
    env = Env(tmp_path)
    cfg = all_on(llm_max_concurrency=2)
    result = env.pipeline(cfg).run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors
    check_events(env)
    check_agent_runs(env)
    check_usage(env)
    assert not settle(baseline)


@pytest.mark.parametrize("after", [0, 1, 3, 6])
def test_all_flags_on_cancelled_after_n_checks_is_consistent(
    tmp_path: Path, baseline: set[int | None], after: int
) -> None:
    env = Env(tmp_path, sim=SimModel(latency_s=0.02))
    n = itertools.count()
    pipe = env.pipeline(all_on(), cancel_check=lambda _rid: next(n) >= after)
    with pytest.raises(RunCancelled):
        pipe.run(CASE.task.question)
    check_events(env)
    if env.agents.list(RUN):
        check_agent_runs(env)
    check_evidence_if_any(env)
    assert not settle(baseline), "orphan threads after a cancelled run"
    assert all(
        m.status is not MemoryStatus.APPROVED
        for m in env.store.list(WS)
        if m.id != "m_ok" and m.key != "orders_status"
    )


def check_evidence_if_any(env: Env) -> None:
    if env.ledger.list(RUN):
        check_evidence(env)


class MemoryCitingSim(SimModel):
    """Investigators that say their claim rests on the memory they were briefed with."""

    def _investigate(self, messages: list[Any]) -> AIMessage:
        msg = super()._investigate(messages)
        for tc in msg.tool_calls:
            if tc["name"] == "record_finding":
                tc["args"]["memory_ids"] = ["m_ok"]
        return msg


@pytest.mark.parametrize("verdict", ["inconclusive", "contradicted", "supported"])
def test_all_flags_on_memory_veto_never_breaks_the_run(
    tmp_path: Path, baseline: set[int | None], verdict: str
) -> None:
    env = Env(tmp_path, sim=MemoryCitingSim(), verdict=verdict)
    result = env.pipeline(all_on()).run(CASE.task.question)
    assert result.status in ("succeeded", "partial"), result.errors
    assert not [e for e in result.errors if "Illegal" in e or "Traceback" in e], result.errors
    check_events(env)
    check_agent_runs(env)
    check_evidence(env)
    check_memory_only_approved(env)
    assert not settle(baseline)
    by_id = {m.id: m for m in env.store.list(WS)}
    assert by_id["m_ok"].status in (MemoryStatus.APPROVED, MemoryStatus.STALE)
    for gone in ("m_cand", "m_rej", "m_stale"):
        assert by_id[gone].status is not MemoryStatus.APPROVED


def test_critic_and_reflect_calls_are_recorded_as_llm_call_events(tmp_path: Path) -> None:
    """The API's usage per tier is built from `llm_call` events: every call must be logged."""
    env = Env(tmp_path)
    cfg = PipelineConfig(llm_max_concurrency=0, critic=True, reflect=True, memory=True)
    result = env.pipeline(cfg).run(CASE.task.question)
    assert result.status == "succeeded", result.errors
    nodes = {e.node for e in env.events() if e.event_type is EventType.LLM_CALL}
    assert {"critic", "reflect"} <= nodes, nodes
    check_usage_sums(env)
