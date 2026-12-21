"""Statistical-test output in a claim (p-values, adjusted p-values) comes from a stats tool run on
the cited artifact, not from the artifact's cells. Verification must not reject it for that."""

from __future__ import annotations

import pytest

from dataworker.verification import Severity, verify_deterministic
from dataworker.verification.checks import CHECK_CLAIM_NUMBER
from dataworker.verification.critic import (
    CriticVerdict,
    CriticVerdictKind,
    apply_guard,
    reason_kind,
)
from tests.verification.helpers import art, finding, sev

MEANS = {
    "payment_type": ["boleto", "credit_card"],
    "n": [19191, 72122],
    "mean_order_value": [144.33, 165.82],
}

# the three real critic rejections of run_fc40524d (answers rejected only for a test output)
REAL_REASONS = [
    "The SQL returns per-method counts, means, and standard deviations, but does not compute a "
    "Welch ANOVA or its p-value; the claimed p=1.43e-84 is not supported by this result.",
    "The reported counts and rounded means match the SQL result, but the SQL only computes "
    "means and standard deviations; it does not test whether differences are statistically "
    "significant.",
    "The SQL returns per-payment-type counts, means, and SDs but performs no pairwise tests or "
    "Holm adjustment, so the claim that all three differences were significant with "
    "p_adj \u2264 1.04e-32 is not supported by this evidence.",
]


@pytest.mark.parametrize("reason", REAL_REASONS)
def test_a_test_output_missing_from_the_sql_is_a_caveat(reason: str) -> None:
    assert reason_kind(reason) == "stat"
    out, guard = apply_guard(CriticVerdict(verdict="unsupported", reasons=[reason]))
    assert out.kind is CriticVerdictKind.SUPPORTED and reason in out.caveats
    assert guard == "stat_test_only_rejection_downgraded"


def test_a_concrete_mismatch_next_to_a_test_term_still_rejects() -> None:
    reason = "The claimed mean 170.1 does not match the result (165.82); no p-value is computed."
    assert reason_kind(reason) == "defect"
    out, _ = apply_guard(CriticVerdict(verdict="unsupported", reasons=[reason]))
    assert out.kind is CriticVerdictKind.UNSUPPORTED


def test_a_stat_reason_beside_a_real_defect_leaves_only_the_defect() -> None:
    defect = "The preview shows 3 not 2 for boleto."
    out, guard = apply_guard(
        CriticVerdict(verdict="unsupported", reasons=[REAL_REASONS[0], defect])
    )
    assert out.kind is CriticVerdictKind.UNSUPPORTED and out.reasons == [defect]
    assert REAL_REASONS[0] in out.caveats and guard == "stat_test_reasons_to_caveats"


def test_a_p_value_from_a_stats_tool_is_not_a_missing_artifact_number() -> None:
    claim = "boleto 19,191 orders, credit_card 72,122; Welch ANOVA p=1.43e-84."
    rep = verify_deterministic(finding(claim), [art(MEANS)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.INFO


def test_only_a_p_value_that_is_absent_warns_not_fails() -> None:
    rep = verify_deterministic(
        finding("Means differ across payment types (p_adj \u2264 1.04e-32)."), [art(MEANS)]
    )
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.WARN


def test_a_wrong_descriptive_number_still_fails_beside_a_p_value() -> None:
    claim = "boleto 19,999 orders, credit_card 72,122; p=1.4e-84."
    rep = verify_deterministic(finding(claim), [art(MEANS)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.WARN  # 19,999 missing, 72,122 present


def test_a_p_value_in_the_artifact_matches_in_scientific_notation() -> None:
    data = {"test": ["anova"], "p_value": [1.4262336161710451e-84]}
    rep = verify_deterministic(finding("The ANOVA gives p=1.43e-84."), [art(data)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.INFO


def test_an_underflowed_artifact_p_value_backs_a_tiny_p_claim() -> None:
    data = {"test": ["anova"], "p_value": [0.0]}
    rep = verify_deterministic(finding("ANOVA p < 1e-300 across methods."), [art(data)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.INFO


def test_an_upper_bound_p_claim_is_backed_by_a_smaller_artifact_p() -> None:
    data = {"test": ["a"], "p_adjusted": [1.036e-32]}
    rep = verify_deterministic(finding("Pairwise p_adj \u2264 1.04e-32."), [art(data)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.INFO


def test_a_claimed_p_value_that_contradicts_the_artifact_p_column_fails() -> None:
    data = {"test": ["anova"], "p_value": [0.3]}
    rep = verify_deterministic(finding("The ANOVA gives p=1.43e-84."), [art(data)])
    assert sev(rep, CHECK_CLAIM_NUMBER) is Severity.FAIL


# the three real critic reasons of run b19_2 (r2, r3, r4 of 'which payment methods ...')
B19_VARIANT = (
    "The reported group counts and means match the result, but the counts, means, and SDs imply "
    "a one-way ANOVA F of approximately 85, not 137.4; the reported p-value therefore does not "
    "match that ANOVA."
)


def test_a_test_variant_gap_beside_matching_descriptives_is_a_caveat() -> None:
    assert reason_kind(B19_VARIANT) == "stat"
    out, guard = apply_guard(CriticVerdict(verdict="contradicted", reasons=[B19_VARIANT]))
    assert out.kind is CriticVerdictKind.SUPPORTED and B19_VARIANT in out.caveats
    assert guard == "stat_test_only_rejection_downgraded"


def test_a_downgraded_contradiction_counts_as_supported_everywhere() -> None:
    from dataworker.verification.critic import CriticResult, combine
    from dataworker.verification.models import VerificationReport

    verdict, guard = apply_guard(CriticVerdict(verdict="contradicted", reasons=[B19_VARIANT]))
    v = combine(
        VerificationReport(finding_id="f-1", results=[]),
        CriticResult(verdict=verdict, guard=guard),
    )
    assert not v.refuted and v.severity is not Severity.FAIL


@pytest.mark.parametrize(
    "reason",
    [
        # the mismatch is in a descriptive number, not in the test output
        "The reported counts match the result, but the mean for boleto does not match (170 vs "
        "144); the ANOVA p-value is not computed.",
        "The claimed mean 170.1 does not match the result (165.82); no p-value is computed.",
    ],
)
def test_a_real_descriptive_mismatch_beside_a_test_term_still_rejects(reason: str) -> None:
    assert reason_kind(reason) == "defect"


def test_a_negated_descriptive_match_is_no_confirmation() -> None:
    reason = "The reported means do not match the result; the ANOVA p-value is not computed."
    assert reason_kind(reason) == "defect"
