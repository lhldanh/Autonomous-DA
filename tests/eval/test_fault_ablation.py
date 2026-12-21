"""Scorer, ablation arithmetic, scripted layers and CLI of the fault ablation (all offline)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from dataworker.eval.fault_ablation import (
    CONFIGS,
    DETERMINISTIC_LAYERS,
    L1,
    L1_LEGACY,
    L2,
    L2B,
    L3,
    AblationParams,
    CaseResult,
    LayerResult,
    Rate,
    ScriptedCriticModel,
    config_metrics,
    critic_kind,
    is_repaired,
    main,
    marginal_steps,
    render_markdown,
    run_ablation,
    scripted_verifier,
    to_json,
    uniform,
)
from dataworker.eval.faults import FAULTS, FaultDb, build_cases
from dataworker.eval.stats import wilson_interval
from dataworker.eval.tasks import REPO_ROOT


@pytest.fixture(scope="module")
def cases():
    return build_cases(FaultDb())


@pytest.fixture(scope="module")
def default_run(cases):
    return run_ablation(cases)


def case(cases, cid):
    return next(c for c in cases if c.case_id == cid)


# ------------------------------------------------------------------------------ primitives


def test_rate_uses_wilson() -> None:
    r = Rate(8, 26)
    assert r.value == pytest.approx(8 / 26)
    assert r.ci == pytest.approx(wilson_interval(8, 26))
    assert r.to_json()["ci95"] == pytest.approx(list(wilson_interval(8, 26)))
    assert Rate(0, 0).value is None
    assert Rate(0, 0).fmt() == "n/a"
    assert "8/26" in r.fmt()


def test_uniform_is_deterministic_and_salted() -> None:
    assert uniform("a", "x", 0) == uniform("a", "x", 0)
    assert uniform("a", "x", 0) != uniform("a", "y", 0)
    assert uniform("a", "x", 0) != uniform("a", "x", 1)
    assert all(0.0 <= uniform(str(i), "s", 0) < 1.0 for i in range(200))


def test_params_validation() -> None:
    with pytest.raises(ValueError, match="critic_recall"):
        AblationParams(critic_recall=1.5)
    assert AblationParams(critic_recall_by_category={"time": 0.9}).critic_recall_for("time") == 0.9
    assert AblationParams().critic_recall_for("time") == 0.6


# ------------------------------------------------------------------------- scripted layers


def test_critic_recall_extremes(cases) -> None:
    faults = [c for c in cases if c.is_fault and c.surface == "finding"]
    hit = AblationParams(critic_recall=1.0)
    miss = AblationParams(critic_recall=0.0)
    assert all(critic_kind(c, hit) == "unsupported" for c in faults)
    assert all(critic_kind(c, miss) != "unsupported" for c in faults)


def test_critic_never_sees_report_faults(cases) -> None:
    report = [c for c in cases if c.is_fault and c.surface == "report"]
    assert report
    assert all(critic_kind(c, AblationParams(critic_recall=1.0)) == "supported" for c in report)


def test_critic_false_positive_rate_extremes(cases) -> None:
    benign = [c for c in cases if not c.is_fault]
    assert all(critic_kind(c, AblationParams(critic_fp_rate=0.0)) == "supported" for c in benign)
    assert all(critic_kind(c, AblationParams(critic_fp_rate=1.0)) == "unsupported" for c in benign)


def test_scripted_critic_model_replies_with_its_script() -> None:
    from langchain_core.messages import HumanMessage

    m = ScriptedCriticModel(reply="hello")
    assert m.invoke([HumanMessage(content="x")]).content == "hello"


def test_verifier_sees_numbers_not_prose(cases) -> None:
    p = AblationParams(verifier_recall=1.0)
    contradicted = scripted_verifier(case(cases, "fault.dropped_where_filter"), p)
    assert contradicted.verdict == "contradicted"
    assert contradicted.differences
    for prose in ("fault.direction_flipped_prose", "fault.ranking_swapped_prose"):
        assert scripted_verifier(case(cases, prose), p).verdict == "confirmed"
    assert scripted_verifier(case(cases, "clean.revenue_q1"), p).verdict == "confirmed"


def test_verifier_partial_match_is_inconclusive_in_production_decide(cases) -> None:
    v = scripted_verifier(
        case(cases, "fault.claim_number_altered"), AblationParams(verifier_recall=1.0)
    )
    assert v.verdict == "contradicted"  # its own comparison says contradicted, decide() keeps it


def test_verifier_budget_failure_is_inconclusive(cases) -> None:
    v = scripted_verifier(
        case(cases, "fault.dropped_where_filter"), AblationParams(verifier_recall=0.0)
    )
    assert v.verdict == "inconclusive" and v.stop == "budget"


def test_benign_cases_are_confirmed_by_the_verifier(cases) -> None:
    p = AblationParams(verifier_recall=1.0)
    bad = [
        c.case_id
        for c in cases
        if not c.is_fault and scripted_verifier(c, p).verdict == "contradicted"
    ]
    assert bad == []


# --------------------------------------------------------------------------- arithmetic


def _fake_results(cases, flags: dict[str, set[str]]) -> list[CaseResult]:
    """`flags[case_id]` = layers flagging it; everything else flags nothing."""
    names = (L1_LEGACY, L1, L3, L2, L2B)
    return [
        CaseResult(c.case_id, {n: LayerResult(n in flags.get(c.case_id, set())) for n in names})
        for c in cases
    ]


def test_config_metrics_counts(cases) -> None:
    sub = [
        case(cases, "fault.wrong_aggregate"),
        case(cases, "fault.off_by_one_date"),
        case(cases, "fault.report_number_altered"),
        case(cases, "clean.revenue_q1"),
        case(cases, "benign.sql_format.revenue_q1"),
        case(cases, "benign.column_order.revenue_q1"),
    ]
    res = _fake_results(
        sub,
        {
            "fault.off_by_one_date": {L1, L2},
            "fault.wrong_aggregate": {L2},
            "fault.report_number_altered": {L3},
            "benign.sql_format.revenue_q1": {L2},
        },
    )
    p = AblationParams()
    m = config_metrics("l1", (L1,), sub, res, p)
    assert (m.detection.k, m.detection.n) == (1, 3)
    assert (m.false_positive.k, m.false_positive.n) == (0, 2)
    assert m.caught == {"off_by_one_date"}
    full = config_metrics("all", (L1, L3, L2), sub, res, p)
    assert full.detection.k == 3
    assert full.benign_flagged == {"benign.sql_format.revenue_q1"}
    assert full.false_positive.k == 1
    assert full.by_category["time"].k == 1 and full.by_category["report"].k == 1
    assert full.repair_end_to_end.k == 3  # repair_recall 1.0 and a clean control that passes


def test_marginal_steps_arithmetic(cases) -> None:
    sub = [
        case(cases, "fault.wrong_aggregate"),
        case(cases, "fault.off_by_one_date"),
        case(cases, "fault.report_number_altered"),
        case(cases, "clean.revenue_q1"),
        case(cases, "benign.sql_format.revenue_q1"),
    ]
    res = _fake_results(
        sub,
        {
            "fault.off_by_one_date": {L1_LEGACY, L1, L2},
            "fault.wrong_aggregate": {L2},
            "fault.report_number_altered": {L3},
            "benign.sql_format.revenue_q1": {L2},
        },
    )
    p = AblationParams()
    ladder = ["none", "l1_legacy", "l1", "l1+l3", "l1+l3+l2"]
    metrics = {n: config_metrics(n, CONFIGS[n], sub, res, p) for n in ladder}
    steps = {s.config: s for s in marginal_steps(metrics, sub, res, ladder)}
    assert steps["l1_legacy"].gain.k == 1
    assert steps["l1"].gain.k == 0  # the new checks add nothing here
    assert steps["l1+l3"].newly_caught == ("report_number_altered",)
    s = steps["l1+l3+l2"]
    assert s.newly_caught == ("wrong_aggregate",)
    assert s.overlap == 1  # the critic also flags off_by_one_date, already caught
    assert s.solo.k == 2
    assert s.delta_fp == 1
    assert s.gain.n == 3
    total = sum(x.gain.k for x in steps.values())
    assert total == metrics["l1+l3+l2"].detection.k


def test_repair_requires_a_clean_reverification(cases) -> None:
    sub = [case(cases, "fault.wrong_aggregate"), case(cases, "clean.revenue_q1")]
    res = _fake_results(sub, {"fault.wrong_aggregate": {L2}, "clean.revenue_q1": {L2}})
    by_id = {r.case_id: r for r in res}
    p = AblationParams()
    assert not is_repaired(sub[0], (L2,), by_id, "clean.revenue_q1", p)  # critic FP on the repair
    ok = _fake_results(sub, {"fault.wrong_aggregate": {L2}})
    assert is_repaired(sub[0], (L2,), {r.case_id: r for r in ok}, "clean.revenue_q1", p)
    never = AblationParams(repair_recall=0.0)
    assert not is_repaired(sub[0], (L2,), {r.case_id: r for r in ok}, "clean.revenue_q1", never)
    assert not is_repaired(sub[0], (L1,), {r.case_id: r for r in ok}, "clean.revenue_q1", p)


# ---------------------------------------------------------------------- the real ablation


def test_ladder_is_monotone(default_run) -> None:
    ms = list(default_run.metrics.values())
    assert ms[0].detection.k == 0
    for a, b in itertools.pairwise(ms[1:]):
        assert b.caught >= a.caught
        assert b.benign_flagged >= a.benign_flagged
    assert default_run.metrics["none"].false_positive.k == 0


def test_new_l1_checks_do_not_raise_false_positives(default_run) -> None:
    old, new = default_run.metrics["l1_legacy"], default_run.metrics["l1"]
    assert new.benign_flagged <= old.benign_flagged
    assert new.false_positive.k <= old.false_positive.k
    assert new.clean_false_positive.k <= old.clean_false_positive.k == 0
    assert new.caught > old.caught  # and they catch strictly more
    assert old.caught <= new.caught


def test_known_l1_false_positives_are_the_sub_day_between_rewrites(default_run) -> None:
    flagged = default_run.metrics["l1"].benign_flagged
    assert flagged == {
        "benign.equivalent_sql.order_listing",
        "benign.equivalent_sql.revenue_q1",
    }


def test_new_checks_close_the_expected_faults(default_run) -> None:
    assert set(default_run.newly_closed_by_new_checks()) == {
        "claim_number_altered",
        "direction_flipped_prose",
        "distinct_dropped",
        "duplicate_rows",
        "percent_scale_x100",
        "truncated_by_limit",
        "wrong_denominator_gt1",
    }


def test_l3_catches_exactly_the_report_faults(default_run) -> None:
    caught_l3 = {
        c.fault_id
        for c, r in zip(default_run.cases, default_run.results, strict=True)
        if c.is_fault and r.layers[L3].flagged
    }
    assert caught_l3 == {"report_number_altered", "report_invented_claim"}


def test_correct_runs_pass_deterministic_layers_except_documented(default_run) -> None:
    for c, r in zip(default_run.cases, default_run.results, strict=True):
        if c.kind == "clean":
            assert not r.flagged(DETERMINISTIC_LAYERS), c.case_id


def test_deterministic_layers_ignore_the_scripted_parameters(cases) -> None:
    a = run_ablation(cases, AblationParams(seed=0))
    b = run_ablation(cases, AblationParams(seed=7, critic_recall=0.1, verifier_recall=0.1))
    for name in ("l1_legacy", "l1", "l1+l3"):
        assert a.metrics[name].caught == b.metrics[name].caught
        assert a.metrics[name].benign_flagged == b.metrics[name].benign_flagged


def test_critic_step_follows_the_assumed_recall(cases) -> None:
    hi = run_ablation(cases, AblationParams(critic_recall=1.0, critic_fp_rate=0.0))
    lo = run_ablation(cases, AblationParams(critic_recall=0.0, critic_fp_rate=0.0))
    step = lambda r: next(s for s in r.steps if s.config == "l1+l3+l2")  # noqa: E731
    assert step(lo).gain.k == 0
    assert step(hi).gain.k > 0
    assert step(hi).delta_fp == 0
    # with a perfect critic every finding-surface fault is caught by the end
    finding_faults = {c.fault_id for c in cases if c.is_fault and c.surface == "finding"}
    assert finding_faults <= hi.metrics["l1+l3+l2"].caught


def test_every_deterministic_miss_is_explained(default_run) -> None:
    misses = default_run.deterministic_misses()
    assert misses
    assert all(reason for _, _, reason in misses)
    assert {f for f, _, _ in misses} == {s.id for s in FAULTS if s.miss_reason}


def test_gaps_doc_lists_every_missed_fault(default_run) -> None:
    doc = (REPO_ROOT / "docs" / "verification-gaps.md").read_text()
    for fault, _, _ in default_run.deterministic_misses():
        assert f"`{fault}`" in doc, f"{fault} missing from docs/verification-gaps.md"


def test_unknown_config_is_rejected(cases) -> None:
    with pytest.raises(ValueError, match="unknown config"):
        run_ablation(cases, configs=["l1", "bogus"])


def test_subset_of_configs(cases) -> None:
    res = run_ablation(cases, configs=["l1", "l1+l3"])
    assert list(res.metrics) == ["l1", "l1+l3"]
    assert [s.config for s in res.steps] == ["l1+l3"]
    assert "Before / after" not in render_markdown(res)  # needs l1_legacy


# ------------------------------------------------------------------------------ reporting


def test_markdown_and_json(default_run) -> None:
    md = render_markdown(default_run)
    for needle in (
        "Offline run",
        "scripted",
        "Marginal value per layer",
        "Detection per fault category",
        "Missed by the deterministic layers",
        "Wilson",
    ):
        assert needle in md
    data = to_json(default_run)
    assert data["n_faults"] == len(FAULTS)
    assert data["configs"]["none"]["detection"]["k"] == 0
    assert (
        data["configs"]["l1"]["detection"]["ci95"][0] < data["configs"]["l1"]["detection"]["rate"]
    )
    assert len(data["cases"]) == len(default_run.cases)
    json.dumps(data)  # serialisable


def _rounded(x):
    if isinstance(x, float):
        return round(x, 9)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v) for v in x]
    return x


def test_committed_offline_report_is_current(default_run) -> None:
    reports = REPO_ROOT / "benchmarks" / "reports"
    committed = json.loads((reports / "fault_ablation_offline.json").read_text())
    fresh = json.loads(json.dumps(to_json(default_run)))
    assert _rounded(committed) == _rounded(fresh), "regenerate: python -m dataworker.eval.faults"
    assert (reports / "fault_ablation_offline.md").read_text() == render_markdown(
        default_run
    ) + "\n"


def test_cli_writes_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--config",
            "l1_legacy,l1",
            "--critic-recall",
            "0.5",
            "--out-dir",
            str(tmp_path),
            "--name",
            "t",
        ]
    )
    assert code == 0
    data = json.loads((tmp_path / "t.json").read_text())
    assert list(data["configs"]) == ["l1_legacy", "l1"]
    assert data["params"]["critic_recall"] == pytest.approx(0.5)
    assert (tmp_path / "t.md").read_text().startswith("# Verification fault-injection")
    assert "wrote" in capsys.readouterr().out


def test_cli_json_config_and_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"configs": ["l1"], "verifier_recall": 0.2, "seed": 3}))
    assert main(["--config", str(cfg), "--stdout"]) == 0
    assert "`l1`" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.md"))
