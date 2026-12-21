from __future__ import annotations

import re

from dataworker.investigator import PROMPT_VERSION, render_system_prompt
from dataworker.tools import Agent, Phase
from tests.investigator.conftest import Env


def test_prompt_renders_without_unresolved_placeholders() -> None:
    text = render_system_prompt(phase="execute", max_steps=12)
    assert not re.search(r"\$\w|\$\{|\{\w+\}", text)
    assert "execute" in text and "12" in text
    assert "Spark SQL" in text and "record_finding" in text and "artifact" in text
    assert len(text) < 3_000  # short on purpose


def test_prompt_steers_tests_to_sql_aggregates_not_row_samples() -> None:
    text = render_system_prompt(phase="execute", max_steps=12)
    assert "never test a row sample" in text
    assert (
        "STDDEV_SAMP" in text
        and "compare_means_summary" in text
        and "proportion_test" in text
        and "heterogeneity_test" in text
    )


def test_prompt_version_is_set_and_prompt_is_stable() -> None:
    assert re.fullmatch(r"investigator-v\d+", PROMPT_VERSION)
    assert render_system_prompt(phase="explore", max_steps=5) == render_system_prompt(
        phase="explore", max_steps=5
    )


def test_record_finding_allowlist(env: Env) -> None:
    def names(agent: str, phase: Phase) -> set[str]:
        return {s.name for s in env.gateway.visible_tools(agent, phase)}

    for phase in (Phase.EXPLORE, Phase.EXECUTE, Phase.VERIFY):
        assert "record_finding" in names(Agent.INVESTIGATOR, phase)
    assert "record_finding" not in names(Agent.INVESTIGATOR, Phase.PLAN)
    assert "record_finding" not in names(Agent.PLANNER, Phase.EXPLORE)
    assert "record_finding" not in names(Agent.REPORTER, Phase.REPORT)
