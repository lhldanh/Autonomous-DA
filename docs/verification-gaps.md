# Verification gaps

Findings of the fault-injection suite (ADA-127, `dataworker/eval/faults.py`): which injected
faults the deterministic layers (L1 checks and the L3 report audit) miss and why, which gaps a
cheap check closed, and the false positives the suite surfaced. Numbers come from the committed
offline report `benchmarks/reports/fault_ablation_offline.md` (26 faults, 65 benign perturbations,
9 correct runs). Regenerate with `python -m dataworker.eval.faults`; a test fails when the
committed report or this list goes stale.

## Closed by new L1 checks

`dataworker/verification/consistency.py`, appended to the default check list (nothing existing
was loosened). Detection of all faults by L1 goes from 8/26 (`l1_legacy`) to 14/26 (`l1`); benign
false positives stay at 2/65 and unperturbed false positives at 0/9 (asserted in
`tests/eval/test_fault_ablation.py`).

| Fault | New check | What it tests |
|---|---|---|
| `truncated_by_limit` | `limit_truncation` | SQL `LIMIT n` returned exactly n rows and the claim counts/totals them ("top N", "first", "highest" are exempt) |
| `wrong_denominator_gt1` | `ratio_bounds` | a claimed share/rate above 100% (growth wording exempt), or a share/rate column above 100 |
| `claim_number_altered` | `near_miss_number` | a claimed figure >= 100 within 15% of a cell no other number accounts for, but matching none |
| `direction_flipped_prose` | `direction_consistency` | "rose/fell X%" next to a signed change/growth column of the opposite sign |
| `distinct_dropped` | `distinct_claim` | "unique/distinct" claim, SQL counts but has no DISTINCT and no GROUP BY |
| `duplicate_rows` | `duplicate_rows` | row-level artifact with exact duplicate rows and a repeated id, claim counts its rows (no join needed) |

`rowlevel_join_fanout` was already a `fan_out` fail; `duplicate_rows` also fires on it.
`near_miss_number` is a heuristic: a derived figure (>= 100, within 15% of an unused cell) would be
a false positive; none occurs in the suite, but the suite is small.

## Still missed by L1 + L3 (10 of 26)

Each of these is also invisible to the L1 warnings (they stay `warn` or `info`). The layers that
could see them are the question-aware ones (critic, verifier), which this repo can only simulate
offline; see "what remains" below.

| Fault | Category | Why the deterministic layers cannot see it | Possible deterministic follow-up |
|---|---|---|---|
| `wrong_join_fanout` | join_grain | single-row aggregate over a join: no key or row count survives in the artifact; `fan_out` only warns because a join to a unique key is legal | catalog-aware uniqueness (known keys per table) would turn the warn into a fail |
| `dropped_where_filter` | filter | claim and artifact agree and the period is intact; the missing `status = 'delivered'` predicate is only visible against the question, which L1/L3 never read | a question-to-predicate coverage check (entity words in the question with no matching predicate) is fuzzy |
| `wrong_aggregate` | aggregation | the claimed figure equals the cell; "revenue" is not tied to `AVG` | bind metric nouns ("total", "average") to the aggregate function in the SQL |
| `wrong_denominator_subtle` | ratio | still within 0..100% and consistent with its artifact | recompute the ratio from the SQL's pieces; only a verifier can |
| `null_count_column` | nulls | `COUNT(col)` vs `COUNT(*)`: needs to know the column is nullable | catalog nullability + a check that a count claimed as "orders" uses `COUNT(*)` or a key |
| `unit_cents_vs_units` | units | a x100 money value is plausible in isolation | compare with the source column's declared unit/magnitude in the catalog |
| `rounding_flips_conclusion` | claim_text | "9%" matches 9.4 within its own rounding, so the number check passes; the "within the 9% ceiling" comparison is prose logic | when a rounded claim sits next to a threshold, recompare with the cell value |
| `ranking_swapped_prose` | claim_text | every number is in the artifact; name-to-value binding needs a sentence parse | `entity (value)` / `entity led with value` pattern check against the row |
| `wrong_grouping_grain` | join_grain | per-region averages that match their claim; the grain of the mean is SQL semantics | none cheap |
| `tie_from_rounding` | claim_text | "about 1k" matches 1,050 and 800 within its rounding tolerance | flag "level/tie/no gap" claims whose cells differ by more than the rounding |

The L3 report audit only catches report-vs-finding divergence (2 faults: `report_number_altered`,
`report_invented_claim`). It cannot see a wrong finding that the report quotes faithfully: that is
by design (the claim text itself counts as evidence).

## Caught for a fragile reason

- `timezone_shift` is caught by `time_window`, but only because a literal with a time of day
  (`'2017-01-01 05:00:00'`) is not treated as covering the whole first day. A shift expressed with
  date arithmetic (`DATE(created_at, '-5 hours')`) would produce no parseable window and only a
  warning.
- `off_by_one_date`, `stale_artifact` and `evidence_from_other_run` are robust (period or numbers
  absent from the artifact).

## Existing false positives found (not changed here)

The task rules forbid loosening existing checks, so these are recorded, not fixed.

1. `time_window` treats `created_at BETWEEN '2017-01-01' AND '2017-03-31 23:59:59'` as a window
   ending on 2017-03-31, so it "does not cover" Q1 (fail). The equivalent `< '2017-04-01'` is clean.
   Two suite cases hit this: `benign.equivalent_sql.revenue_q1` and
   `benign.equivalent_sql.order_listing`. It is the flip side of the `timezone_shift` behaviour.
2. `numeric_sanity` fails any column whose name contains `pct`/`percent`/`share` when it is
   negative, so a legitimate signed `pct_change = -12.5` is a FAIL ("outside 0..100%"). The suite
   avoids the name (`revenue_growth`); a quick repro: one column `pct_change` with -12.5 and the
   claim "Revenue fell 12.5%".
3. `time_window` on `SUM(CASE WHEN created_at < '2017-04-01' ...)` plus an outer
   `created_at >= '2017-01-01' AND created_at < '2017-07-01'` combines the conditional branches as
   filters and reports an empty window for a correct Q1-to-Q2 comparison. Not in the suite as a
   case (the growth scenario states no period); found while building it.

Closing these needs behaviour changes to existing checks and belongs to a follow-up that can
re-run the suite and show the benign false-positive rate falling.

## What remains

- L2 (critic) and L2b (verifier) numbers in the offline report are scripted assumptions (recall
  is an input). The ten faults above are exactly the set where their marginal value must be
  measured with a real model: `python -m dataworker.eval.faults --real` (critic only; the
  verifier agent needs a sandbox gateway and has no `--real` path yet).
- Suite size: 26 faults, one scenario each, on one small schema. Wilson intervals are wide
  (e.g. 14/26 = 54%, 95% CI 35-71%); treat per-category rows as anecdotes.
