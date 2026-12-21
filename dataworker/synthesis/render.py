"""The `## Answer` section as markdown lines (report and partial report)."""

from __future__ import annotations

from dataworker.synthesis.models import Synthesis

PARTIAL_NOTE = (
    "_This analysis is incomplete: the answer covers only what was verified before the run "
    "stopped._"
)
FALLBACK_NOTE = "_No written conclusion was produced; this summary is built from the findings._"


def render_answer(s: Synthesis) -> list[str]:
    lines = ["## Answer", ""]
    if s.partial:
        lines += [PARTIAL_NOTE, ""]
    lines += [s.answer, "", f"**Confidence:** {s.confidence}", ""]
    if s.fallback:
        lines += [FALLBACK_NOTE, ""]
    if s.key_points:
        lines += ["**Key points**", ""]
        lines += [
            f"- {k.text} ({', '.join(f'`{i}`' for i in k.finding_ids)})" for k in s.key_points
        ]
        lines.append("")
    if s.limits:
        lines += ["**Limits**", ""]
        lines += [f"- {x}" for x in s.limits]
        lines.append("")
    return lines
