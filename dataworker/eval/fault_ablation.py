"""Verification ablation over the fault suite (ADA-127): detection, false positives, repair.

Layers (each evaluated once per case; a configuration flags a case when any of its layers does):

* ``l1_legacy``: the original seven deterministic checks (``DEFAULT_CHECKS``): the "before".
* ``l1``: the seven plus the checks found by this suite (``ALL_CHECKS``): the "after".
* ``l3``: the report audit (every quantitative sentence must map to evidence).
* ``l2``: the isolated critic. Scripted offline: a fake chat model whose verdict is decided by a
  configurable recall (and false-positive rate) hashed deterministically from the case id.
* ``l2b``: the verifier agent. Scripted offline: it "re-derives" the correct values (an oracle
  with configurable recall; otherwise `inconclusive`) and the production `decide` /
  `compare_values` code turns the comparison into a verdict.

A case is *flagged* when a layer reaches FAIL (L1 fail, L3 unsupported claim, critic
``unsupported``, verifier ``contradicted``); warnings do not count. Repair: a flagged fault is
handed to a scripted repairer that regenerates the correct run (succeeds with `repair_recall`);
it counts as repaired only if the repaired run is then clean under the same configuration.

Read the output with care: offline numbers for L1 and L3 are real measurements of deterministic
code on this suite; numbers for L2 and L2b only restate the scripted recall (they validate the
harness arithmetic, not any model). `--real` runs the critic with a real model.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from dataworker.eval.faults import (
    FAULTS,
    Case,
    FaultDb,
    build_cases,
    clean_case_for,
    fault_spec,
)
from dataworker.eval.stats import wilson_interval
from dataworker.eval.tasks import REPO_ROOT
from dataworker.verification import (
    ALL_CHECKS,
    DEFAULT_CHECKS,
    FindingEvidence,
    LlmCritic,
    audit_report,
    build_critic_input,
    verify_deterministic,
)
from dataworker.verification.agent import (
    VerifierInput,
    VerifierReply,
    VerifierVerdict,
    compare_values,
    decide,
)

REPORTS_DIR = REPO_ROOT / "benchmarks" / "reports"
SCHEMA_VERSION = 1

L1_LEGACY = "l1_legacy"
L1 = "l1"
L3 = "l3"
L2 = "l2"
L2B = "l2b"

CONFIGS: dict[str, tuple[str, ...]] = {
    "none": (),
    "l1_legacy": (L1_LEGACY,),
    "l1": (L1,),
    "l1+l3": (L1, L3),
    "l1+l3+l2": (L1, L3, L2),
    "l1+l3+l2+l2b": (L1, L3, L2, L2B),
}
LADDER = tuple(CONFIGS)
LAYER_ADDED = {
    "l1_legacy": "L1 (original 7 checks)",
    "l1": "+ new L1 checks",
    "l1+l3": "+ L3 report audit",
    "l1+l3+l2": "+ L2 critic (scripted)",
    "l1+l3+l2+l2b": "+ L2b verifier (scripted)",
}
DETERMINISTIC_LAYERS = (L1, L3)


@dataclass(frozen=True)
class AblationParams:
    """Assumptions for the scripted LLM layers (ignored by `--real` for the critic)."""

    critic_recall: float = 0.6  # P(critic says unsupported | faulty finding)
    critic_fp_rate: float = 0.05  # P(critic says unsupported | correct finding)
    verifier_recall: float = 0.7  # P(verifier completes a re-derivation) per case
    repair_recall: float = 1.0  # P(the scripted repairer fixes a flagged run)
    seed: int = 0
    critic_recall_by_category: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("critic_recall", "critic_fp_rate", "verifier_recall", "repair_recall"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {v}")

    def critic_recall_for(self, category: str) -> float:
        return self.critic_recall_by_category.get(category, self.critic_recall)


def uniform(case_id: str, salt: str, seed: int) -> float:
    """Deterministic U[0,1) from (case, salt, seed): scripted layers never use global RNG."""
    h = hashlib.sha256(f"{seed}:{salt}:{case_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


# ------------------------------------------------------------------------------ per-layer


@dataclass(frozen=True)
class LayerResult:
    flagged: bool
    detail: str = ""


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    layers: Mapping[str, LayerResult]

    def flagged(self, layers: Sequence[str]) -> bool:
        return any(self.layers[name].flagged for name in layers)


def layer_l1(case: Case, checks: Any) -> LayerResult:
    rep = verify_deterministic(case.finding, case.run.artifacts, checks=checks)
    names = sorted({r.name for r in rep.failures})
    return LayerResult(bool(names), ",".join(names))


def layer_l3(case: Case) -> LayerResult:
    ev = [FindingEvidence(case.finding, case.run.artifacts)]
    audit = audit_report(case.run.report, ev)
    bad = [m.claim.text[:60] for m in audit.unsupported]
    return LayerResult(bool(bad), f"{len(bad)} unsupported report claim(s)" if bad else "")


class ScriptedCriticModel(BaseChatModel):
    """Chat model that replies with `reply`: the harness sets it before each review."""

    reply: str = ""

    @property
    def _llm_type(self) -> str:
        return "scripted-critic"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(
            content=self.reply,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def critic_kind(case: Case, params: AblationParams) -> str:
    """Scripted critic decision: imperfect by design, blind to report-only faults."""
    if case.is_fault:
        if case.surface == "report":
            return "supported"  # the critic never sees the report
        recall = params.critic_recall_for(case.category)
        if uniform(case.case_id, "critic", params.seed) < recall:
            return "unsupported"
        return "uncertain" if uniform(case.case_id, "critic2", params.seed) < 0.5 else "supported"
    if uniform(case.case_id, "critic", params.seed) < params.critic_fp_rate:
        return "unsupported"
    return "supported"


def _critic_reply(kind: str) -> str:
    return json.dumps(
        {"verdict": kind, "reasons": [f"scripted verdict: {kind}"], "alternative_explanations": []}
    )


def layer_critic(case: Case, critic: LlmCritic, *, scripted: ScriptedCriticModel | None, p: Any):
    if scripted is not None:
        scripted.reply = _critic_reply(critic_kind(case, p))
    inp = build_critic_input(case.run.question, case.run.claim, case.run.artifacts)
    res = critic.review(inp)
    kind = res.verdict.verdict
    return LayerResult(kind == "unsupported", kind)


def _rederived(case: Case) -> dict[str, float]:
    """What a competent verifier computes from the data: row count + the correct result cells."""
    out: dict[str, float] = {"row_count": float(case.run.truth_table.height)}
    df = case.run.truth_table
    for col in df.columns:
        if not df.schema[col].is_numeric():
            continue
        for i, v in enumerate(df[col].to_list()):
            if v is not None and len(out) < 20:
                out[f"{col}_{i}"] = float(v)
    return out


def scripted_verifier(case: Case, params: AblationParams) -> VerifierVerdict:
    """Oracle re-derivation with probability `verifier_recall`, else inconclusive (budget).

    The verdict comes from the production `compare_values` + `decide`, so what it cannot see
    stays invisible: it compares numbers only (not names, direction words or report prose) and
    judges the finding's claim, never the report."""
    if uniform(case.case_id, "verifier", params.seed) >= params.verifier_recall:
        return VerifierVerdict(
            verdict="inconclusive",
            reasons=["scripted: ran out of budget before re-deriving"],
            stop="budget",
        )
    inp = VerifierInput(
        question=case.run.question,
        claim=case.run.claim,
        evidence_artifact_ids=list(case.run.evidence_ids),
    )
    values = _rederived(case)
    _, diffs = compare_values(inp.claim, values, rel_tol=inp.brief.rel_tolerance)
    reply = VerifierReply(
        verdict="contradicted" if diffs else "confirmed",
        rederived_values=values,
        reasons=["scripted re-derivation"],
    )
    verdict, differences, notes = decide(reply, inp, ["art-verifier-1"])
    return VerifierVerdict(
        verdict=verdict,
        rederived_values=values,
        differences=differences,
        reasons=["scripted re-derivation", *notes],
        evidence_artifact_ids=["art-verifier-1"],
    )


def layer_verifier(case: Case, params: AblationParams) -> LayerResult:
    if case.surface == "report" and case.is_fault:
        return LayerResult(False, "report-only fault: the verifier judges findings")
    v = scripted_verifier(case, params)
    return LayerResult(v.verdict == "contradicted", v.verdict)


def evaluate_cases(
    cases: Sequence[Case],
    params: AblationParams,
    *,
    critic_model: BaseChatModel | None = None,
    verifier: bool = True,
) -> list[CaseResult]:
    """Run every layer once over every case. `critic_model=None` uses the scripted critic."""
    scripted = ScriptedCriticModel() if critic_model is None else None
    critic = LlmCritic(scripted if scripted is not None else critic_model)  # type: ignore[arg-type]
    out: list[CaseResult] = []
    for case in cases:
        layers = {
            L1_LEGACY: layer_l1(case, DEFAULT_CHECKS),
            L1: layer_l1(case, ALL_CHECKS),
            L3: layer_l3(case),
            L2: layer_critic(case, critic, scripted=scripted, p=params),
            L2B: layer_verifier(case, params) if verifier else LayerResult(False, "not run"),
        }
        out.append(CaseResult(case.case_id, layers))
    return out


# ------------------------------------------------------------------------------- metrics


@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    @property
    def ci(self) -> tuple[float, float]:
        return wilson_interval(self.k, self.n)

    def fmt(self) -> str:
        if not self.n:
            return "n/a"
        lo, hi = self.ci
        return f"{self.k}/{self.n} = {self.k / self.n:.0%} [{lo:.0%}, {hi:.0%}]"

    def to_json(self) -> dict[str, Any]:
        lo, hi = self.ci
        return {"k": self.k, "n": self.n, "rate": self.value, "ci95": [lo, hi]}


@dataclass(frozen=True)
class ConfigMetrics:
    name: str
    layers: tuple[str, ...]
    detection: Rate  # faulty runs flagged (true positives)
    false_positive: Rate  # benign perturbations flagged
    clean_false_positive: Rate  # unperturbed correct runs flagged
    repair_of_flagged: Rate  # flagged faults repaired and re-verified clean
    repair_end_to_end: Rate  # all faults ending up repaired
    by_category: dict[str, Rate]
    caught: frozenset[str]  # fault ids flagged
    benign_flagged: frozenset[str]  # benign case ids flagged


def is_repaired(
    case: Case,
    layers: Sequence[str],
    by_id: Mapping[str, CaseResult],
    clean_id: str,
    params: AblationParams,
) -> bool:
    """Flagged, regenerated correctly by the repairer, and the repaired run passes verification."""
    if not by_id[case.case_id].flagged(layers):
        return False
    if uniform(case.case_id, "repair", params.seed) >= params.repair_recall:
        return False
    return not by_id[clean_id].flagged(layers)


def config_metrics(
    name: str,
    layers: tuple[str, ...],
    cases: Sequence[Case],
    results: Sequence[CaseResult],
    params: AblationParams,
) -> ConfigMetrics:
    by_id = {r.case_id: r for r in results}
    faults = [c for c in cases if c.is_fault]
    benign = [c for c in cases if c.kind == "benign"]
    clean = [c for c in cases if c.kind == "clean"]
    caught = {c.fault_id for c in faults if by_id[c.case_id].flagged(layers) and c.fault_id}
    flagged_benign = frozenset(c.case_id for c in benign if by_id[c.case_id].flagged(layers))
    repaired = [
        c
        for c in faults
        if is_repaired(c, layers, by_id, clean_case_for(cases, c.scenario).case_id, params)
    ]
    cats: dict[str, list[Case]] = defaultdict(list)
    for c in faults:
        cats[c.category].append(c)
    return ConfigMetrics(
        name=name,
        layers=layers,
        detection=Rate(len(caught), len(faults)),
        false_positive=Rate(len(flagged_benign), len(benign)),
        clean_false_positive=Rate(sum(by_id[c.case_id].flagged(layers) for c in clean), len(clean)),
        repair_of_flagged=Rate(len(repaired), len(caught)),
        repair_end_to_end=Rate(len(repaired), len(faults)),
        by_category={
            cat: Rate(sum(by_id[c.case_id].flagged(layers) for c in cs), len(cs))
            for cat, cs in sorted(cats.items())
        },
        caught=frozenset(f for f in caught if f),
        benign_flagged=flagged_benign,
    )


@dataclass(frozen=True)
class MarginalStep:
    config: str
    label: str
    newly_caught: tuple[str, ...]
    gain: Rate  # newly caught faults / all faults
    delta_fp: int  # benign cases newly flagged
    delta_clean_fp: int
    overlap: int  # faults this layer flags that earlier layers already caught
    solo: Rate  # faults the added layer flags on its own


def marginal_steps(
    metrics: Mapping[str, ConfigMetrics],
    cases: Sequence[Case],
    results: Sequence[CaseResult],
    ladder: Sequence[str] = LADDER,
) -> list[MarginalStep]:
    by_id = {r.case_id: r for r in results}
    faults = [c for c in cases if c.is_fault]
    steps: list[MarginalStep] = []
    names = [n for n in ladder if n in metrics]
    for prev_name, name in itertools.pairwise(names):
        prev, cur = metrics[prev_name], metrics[name]
        added = [layer for layer in cur.layers if layer not in prev.layers]
        if not added and cur.layers == prev.layers:
            continue
        added = added or list(cur.layers[-1:])
        solo = {
            c.fault_id for c in faults if any(by_id[c.case_id].layers[a].flagged for a in added)
        }
        new = sorted(cur.caught - prev.caught)
        clean_prev = prev.clean_false_positive.k
        steps.append(
            MarginalStep(
                config=name,
                label=LAYER_ADDED.get(name, name),
                newly_caught=tuple(new),
                gain=Rate(len(new), len(faults)),
                delta_fp=len(cur.benign_flagged - prev.benign_flagged),
                delta_clean_fp=cur.clean_false_positive.k - clean_prev,
                overlap=len(solo & prev.caught),
                solo=Rate(len(solo), len(faults)),
            )
        )
    return steps


@dataclass(frozen=True)
class AblationResult:
    params: AblationParams
    mode: str  # "offline" | "real"
    cases: tuple[Case, ...]
    results: tuple[CaseResult, ...]
    metrics: dict[str, ConfigMetrics]
    steps: tuple[MarginalStep, ...]

    @property
    def faults(self) -> list[Case]:
        return [c for c in self.cases if c.is_fault]

    def deterministic_misses(self) -> list[tuple[str, str, str]]:
        """(fault id, category, reason) for faults neither L1 nor L3 flags."""
        by_id = {r.case_id: r for r in self.results}
        return [
            (c.fault_id or "", c.category, fault_spec(c.fault_id or "").miss_reason)
            for c in self.faults
            if not by_id[c.case_id].flagged(DETERMINISTIC_LAYERS)
        ]

    def newly_closed_by_new_checks(self) -> list[str]:
        return sorted(
            self.metrics["l1"].caught - self.metrics["l1_legacy"].caught
            if {"l1", "l1_legacy"} <= set(self.metrics)
            else set()
        )


def run_ablation(
    cases: Sequence[Case] | None = None,
    params: AblationParams | None = None,
    *,
    configs: Sequence[str] = LADDER,
    critic_model: BaseChatModel | None = None,
) -> AblationResult:
    params = params or AblationParams()
    cases = list(cases) if cases is not None else build_cases(FaultDb())
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise ValueError(f"unknown config(s) {unknown}; choose from {list(CONFIGS)}")
    real = critic_model is not None
    results = evaluate_cases(cases, params, critic_model=critic_model, verifier=not real)
    metrics = {n: config_metrics(n, CONFIGS[n], cases, results, params) for n in configs}
    steps = marginal_steps(metrics, cases, results, [n for n in LADDER if n in metrics])
    return AblationResult(
        params=params,
        mode="real" if real else "offline",
        cases=tuple(cases),
        results=tuple(results),
        metrics=metrics,
        steps=tuple(steps),
    )


# -------------------------------------------------------------------------------- output


def to_json(res: AblationResult) -> dict[str, Any]:
    by_id = {r.case_id: r for r in res.results}
    p = asdict(res.params)
    p["critic_recall_by_category"] = dict(res.params.critic_recall_by_category)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": res.mode,
        "params": p,
        "n_faults": len(res.faults),
        "n_benign": sum(c.kind == "benign" for c in res.cases),
        "n_clean": sum(c.kind == "clean" for c in res.cases),
        "configs": {
            name: {
                "layers": list(m.layers),
                "detection": m.detection.to_json(),
                "false_positive": m.false_positive.to_json(),
                "clean_false_positive": m.clean_false_positive.to_json(),
                "repair_of_flagged": m.repair_of_flagged.to_json(),
                "repair_end_to_end": m.repair_end_to_end.to_json(),
                "by_category": {k: v.to_json() for k, v in m.by_category.items()},
                "caught": sorted(m.caught),
                "benign_flagged": sorted(m.benign_flagged),
            }
            for name, m in res.metrics.items()
        },
        "marginal": [
            {
                "config": s.config,
                "label": s.label,
                "newly_caught": list(s.newly_caught),
                "gain": s.gain.to_json(),
                "solo": s.solo.to_json(),
                "overlap_with_earlier_layers": s.overlap,
                "delta_benign_fp": s.delta_fp,
                "delta_clean_fp": s.delta_clean_fp,
            }
            for s in res.steps
        ],
        "deterministic_misses": [
            {"fault": f, "category": c, "reason": r} for f, c, r in res.deterministic_misses()
        ],
        "closed_by_new_l1_checks": res.newly_closed_by_new_checks(),
        "cases": [
            {
                "case_id": c.case_id,
                "kind": c.kind,
                "scenario": c.scenario,
                "fault": c.fault_id,
                "perturbation": c.perturbation,
                "category": c.category,
                "claim": c.run.claim,
                "layers": {
                    name: {"flagged": lr.flagged, "detail": lr.detail}
                    for name, lr in by_id[c.case_id].layers.items()
                },
            }
            for c in res.cases
        ],
    }


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def render_markdown(res: AblationResult) -> str:
    p = res.params
    n_f = len(res.faults)
    n_b = sum(c.kind == "benign" for c in res.cases)
    n_c = sum(c.kind == "clean" for c in res.cases)
    lines = [f"# Verification fault-injection ablation ({res.mode})", ""]
    if res.mode == "offline":
        lines += [
            "> **Offline run.** L1 and L3 numbers are real measurements of deterministic code "
            "on this suite. **L2 (critic) and L2b (verifier) are scripted**: their recall is the "
            f"assumed input (critic recall {p.critic_recall:g}, critic false-positive rate "
            f"{p.critic_fp_rate:g}, verifier completion rate {p.verifier_recall:g}), so their "
            "rows validate the harness arithmetic only and say nothing about any real model. "
            "Run `python -m dataworker.eval.faults --real` to measure the critic with a real "
            "model.",
            "",
        ]
    else:
        lines += [
            "> **Real-model run.** L2 uses the configured chat model; L2b is not run (the "
            "verifier agent needs a sandbox gateway) and is reported as never flagging.",
            "",
        ]
    lines += [
        f"Suite: {n_f} injected faults ({len({c.category for c in res.faults})} categories), "
        f"{n_b} benign perturbations, {n_c} unperturbed correct runs; seed {p.seed}. "
        "Flagged = a layer reached FAIL (warnings do not count). Intervals are 95% Wilson; "
        "with this N they are wide: read them as rough ranges.",
        "",
        "## Headline: detection, false positives, repair",
        "",
    ]
    rows = [
        [
            f"`{n}`",
            m.detection.fmt(),
            m.false_positive.fmt(),
            m.clean_false_positive.fmt(),
            m.repair_of_flagged.fmt(),
            m.repair_end_to_end.fmt(),
        ]
        for n, m in res.metrics.items()
    ]
    lines += _table(
        [
            "config",
            "detection (TP)",
            "FP on benign",
            "FP on clean",
            "repair of flagged",
            "repair end-to-end",
        ],
        rows,
    )
    lines += [
        "",
        "`l1_legacy` is the original seven L1 checks, `l1` adds the six checks from this work "
        "(`dataworker/verification/consistency.py`): the before/after. Repair is a scripted "
        f"repairer (success probability {p.repair_recall:g}) followed by re-verification of the "
        "regenerated run under the same configuration.",
        "",
        "## Marginal value per layer",
        "",
        "What each step adds on top of the previous configuration. `gain` = faults newly caught "
        "(of all faults); `solo` = what the added layer flags on its own; `overlap` = faults it "
        "flags that earlier layers already caught.",
        "",
    ]
    rows = [
        [
            s.label,
            s.gain.fmt(),
            s.solo.fmt(),
            str(s.overlap),
            f"{s.delta_fp:+d}",
            f"{s.delta_clean_fp:+d}",
            ", ".join(f"`{f}`" for f in s.newly_caught) or "-",
        ]
        for s in res.steps
    ]
    lines += _table(
        ["step", "gain", "solo", "overlap", "dFP benign", "dFP clean", "newly caught"], rows
    )
    cats = sorted({c.category for c in res.faults})
    lines += ["", "## Detection per fault category", ""]
    cat_rows = []
    for cat in cats:
        row = [cat]
        for m in res.metrics.values():
            r = m.by_category.get(cat)
            row.append(f"{r.k}/{r.n}" if r else "-")
        cat_rows.append(row)
    lines += _table(["category", *(f"`{n}`" for n in res.metrics)], cat_rows)

    by_id = {r.case_id: r for r in res.results}
    lines += ["", "## Per fault", ""]
    rows = []
    for c in res.faults:
        lr = by_id[c.case_id].layers
        rows.append(
            [
                f"`{c.fault_id}`",
                c.category,
                *("yes" if lr[name].flagged else "-" for name in (L1_LEGACY, L1, L3, L2, L2B)),
            ]
        )
    lines += _table(
        ["fault", "category", "l1_legacy", "l1", "l3", "l2 (scripted)", "l2b (scripted)"], rows
    )
    lines += [
        "",
        "## Missed by the deterministic layers (L1 + L3)",
        "",
        "Faults no deterministic check flags; see `docs/verification-gaps.md` for the analysis.",
        "",
    ]
    lines += _table(
        ["fault", "category", "why L1/L3 cannot see it"],
        [[f"`{f}`", c, r or "(unexplained)"] for f, c, r in res.deterministic_misses()],
    )
    if {"l1", "l1_legacy"} <= set(res.metrics):
        closed = res.newly_closed_by_new_checks()
        old, new = res.metrics["l1_legacy"], res.metrics["l1"]
        lines += [
            "",
            "## Before / after the new L1 checks",
            "",
            f"Detected by `l1` but not `l1_legacy`: "
            f"{', '.join(f'`{f}`' for f in closed) or 'none'}. Benign false positives: "
            f"`l1_legacy` {old.false_positive.k}, `l1` {new.false_positive.k} (of {n_b}); "
            f"unperturbed: {old.clean_false_positive.k} and {new.clean_false_positive.k} "
            f"(of {n_c}).",
            "",
        ]
        if new.benign_flagged:
            lines += [
                "Benign cases L1 flags (false positives, unchanged by the new checks): "
                + ", ".join(f"`{c}`" for c in sorted(new.benign_flagged))
                + ".",
                "",
            ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- CLI


def _parse_config(value: str | None) -> tuple[list[str], dict[str, Any]]:
    if value is None:
        return list(LADDER), {}
    path = Path(value)
    if value.endswith(".json") or path.is_file():
        data = json.loads(path.read_text())
        return list(data.pop("configs", LADDER)), data
    return [s.strip() for s in value.split(",") if s.strip()], {}


def _real_model() -> BaseChatModel:  # pragma: no cover - needs credentials, never run by tests
    from dataworker.config import Settings
    from dataworker.llm import InMemoryUsageRecorder, get_chat_model

    settings = Settings()
    if not settings.llm_model or settings.llm_api_key is None:
        raise SystemExit("--real needs LLM_MODEL and LLM_API_KEY (see .env.example)")
    return get_chat_model(
        settings, recorder=InMemoryUsageRecorder(), run_id="fault_ablation", caller="fault_critic"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m dataworker.eval.faults",
        description="Run the fault set through verification configurations and report "
        "detection, false positives and repair with Wilson intervals.",
    )
    ap.add_argument(
        "--config",
        help=f"comma-separated configs ({', '.join(CONFIGS)}) or a JSON file "
        '{"configs": [...], "critic_recall": 0.6, ...}; default: the whole ladder',
    )
    ap.add_argument("--critic-recall", type=float)
    ap.add_argument("--critic-fp-rate", type=float)
    ap.add_argument("--verifier-recall", type=float)
    ap.add_argument("--repair-recall", type=float)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--real",
        action="store_true",
        help="run the critic with a real model (get_chat_model); needs credentials, costs tokens",
    )
    ap.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    ap.add_argument("--name", help="report base name; default fault_ablation_<mode>")
    ap.add_argument("--stdout", action="store_true", help="print the markdown, write nothing")
    args = ap.parse_args(argv)

    configs, file_params = _parse_config(args.config)
    overrides = {
        "critic_recall": args.critic_recall,
        "critic_fp_rate": args.critic_fp_rate,
        "verifier_recall": args.verifier_recall,
        "repair_recall": args.repair_recall,
        "seed": args.seed,
    }
    merged = {**file_params, **{k: v for k, v in overrides.items() if v is not None}}
    params = replace(AblationParams(), **merged)
    model = _real_model() if args.real else None
    res = run_ablation(params=params, configs=configs, critic_model=model)
    md = render_markdown(res)
    if args.stdout:
        sys.stdout.write(md + "\n")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"fault_ablation_{res.mode}"
    (args.out_dir / f"{name}.md").write_text(md + "\n")
    (args.out_dir / f"{name}.json").write_text(json.dumps(to_json(res), indent=2) + "\n")
    sys.stdout.write(f"wrote {args.out_dir / name}.md and .json\n")
    return 0


__all__ = [
    "CONFIGS",
    "FAULTS",
    "AblationParams",
    "AblationResult",
    "main",
    "render_markdown",
    "run_ablation",
    "to_json",
]
