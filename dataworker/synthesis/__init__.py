"""Answer synthesis (PIPELINE_SYNTHESIS): a direct, grounded answer ahead of the findings. See
docs/synthesis.md."""

from dataworker.synthesis.grounding import Known, ground_text, split_sentences, ungrounded
from dataworker.synthesis.models import (
    FindingFacts,
    HypothesisFacts,
    KeyPoint,
    Synthesis,
    SynthesisInput,
    SynthesisReply,
)
from dataworker.synthesis.prompts import SYNTHESIS_PROMPT_VERSION
from dataworker.synthesis.render import render_answer
from dataworker.synthesis.synthesizer import (
    SYNTHESIZER_CALLER,
    Synthesizer,
    cap_confidence,
    fallback_synthesis,
)

__all__ = [
    "SYNTHESIS_PROMPT_VERSION",
    "SYNTHESIZER_CALLER",
    "FindingFacts",
    "HypothesisFacts",
    "KeyPoint",
    "Known",
    "Synthesis",
    "SynthesisInput",
    "SynthesisReply",
    "Synthesizer",
    "cap_confidence",
    "fallback_synthesis",
    "ground_text",
    "render_answer",
    "split_sentences",
    "ungrounded",
]
