# Answer synthesis (`PIPELINE_SYNTHESIS`)

A report that lists findings and tables still leaves the reader to answer the question. With
`PIPELINE_SYNTHESIS=1` (CLI `--synthesis`, default off) the final and the partial report start with
`## Answer`: the question answered in a few plain sentences, the key points with the finding ids
they rest on, what is not established, and a confidence. Flag off, the report is unchanged.

```text
# Report: What drives order cancellations?

## Answer
<2-5 sentences>
**Confidence:** medium
**Key points**
- <statement> (`f-ab12`, `f-cd34`)
**Limits**
- Causes are not established: the findings are associations.
## Findings
...
```

## Flow

1. **Input** (`dataworker/pipeline/synthesis.py`). The findings of the run that were not rejected by
   verification and are the newest per plan step (`superseded_findings`), each with its claim,
   caveat, confidence, status and the figures of its evidence artifacts (at most 3 artifacts;
   `synthesis/figures.py`): a table of <= 60 rows and <= 12 columns whole as CSV, marked
   `complete`; a larger one as a digest marked `PARTIAL` (row count, min/max/mean, top 10 and
   bottom 5 rows by the first numeric column, distinct counts); a time-ordered series also gets
   `trend` lines (first/last, % change, peak, trough, step signs) computed from the artifact), the plan's hypotheses with their status
   (`supported`, `refuted`, `inconclusive`; an `open` one is derived from its steps' findings) and
   the plan steps that failed, were rejected or never ran.
2. **Model** (`dataworker/synthesis/`). `Synthesizer` makes one call (caller `synthesizer`, the
   orchestrator tier of `llm/tiers.py`, counted by the cost meter and `llm_call` events like any
   other caller) and expects JSON: `answer`, `key_points` (`text`, `finding_ids`), `limits`,
   `confidence`. An invalid reply gets one repair turn. The prompt (`synthesis-v1`) allows only
   what the findings say: no new numbers or entities, say so when the question is only partly
   answered, associations are not causes, refuted hypotheses are mentioned.
3. **Grounding** (`dataworker/synthesis/grounding.py`, deterministic).
   - every number of a sentence of the answer must appear in some supplied finding (claim, caveat,
     figures text or the numeric cells behind the figures), within the rounding it is written with
     ("1.2 million" matches 1,234,567; "12.3%" matches 12.34 or 0.123); counts of findings and
     hypotheses are allowed; dates, years and ids are not numbers;
   - a key point must cite existing, non-rejected finding ids and quote only numbers of the
     findings it cites;
   - a failing sentence or key point is dropped and a limit says how many were removed.
4. **Fallback**. If the model errors, the reply is invalid after the repair turn, no sentence of
   the answer survives, or there are no findings, the section is built from the findings' own
   claims (`fallback_synthesis`), so it always exists. It says it is a summary of the findings.
5. **Confidence cap**. Never above the evidence: a partial run, or one with no `supported`
   finding, is `low`; a majority of refuted or inconclusive findings is at most `medium`.

A partial report keeps its headline ("This analysis is incomplete because ..."), then `## Answer`
(which says it covers only what was verified, with the stop reason among the limits), then the
findings so far. The synthesis runs once per run, in the report or partial node after the final
verify, and not for a cancelled run (the graph stops before the node; the step also asks the cancel
check right before the call).

## Context isolation

The prompt is built through the Context Builder for the `synthesizer` agent type
(`context/isolation.py`, default-deny): only `system_rules`, `objective`, `hypotheses`, `findings`
and `instruction`. Never schema, raw rows, tool results, SQL or memory.

## Events

| Kind | Payload |
|---|---|
| `synthesis_built` | `key_points`, `dropped_sentences`, `dropped` (first five, with the reason), `tokens`, `findings`, `confidence`, `fallback`, `partial` |
| `synthesis_fallback` | `reason` (`no_findings`, `model_error: ...`, `invalid_reply: ...`, `ungrounded: ...`, `internal_error: ...`), `findings`, `dropped_sentences` |

Both are rendered by `dataworker trace` and the web console. The answer is not part of the L3 audit
(`claims_text` skips the section): its numbers are checked against the findings instead.

Limits of the check: it verifies numbers and citations, not wording. A sentence can still be a
poor reading of correct figures; `Limits` and the capped confidence are there for that. A
percentage that coincides with an unrelated figure written the same way is accepted.
