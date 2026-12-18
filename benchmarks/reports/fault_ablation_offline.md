# Verification fault-injection ablation (offline)

> **Offline run.** L1 and L3 numbers are real measurements of deterministic code on this suite. **L2 (critic) and L2b (verifier) are scripted**: their recall is the assumed input (critic recall 0.6, critic false-positive rate 0.05, verifier completion rate 0.7), so their rows validate the harness arithmetic only and say nothing about any real model. Run `python -m dataworker.eval.faults --real` to measure the critic with a real model.

Suite: 26 injected faults (11 categories), 65 benign perturbations, 9 unperturbed correct runs; seed 0. Flagged = a layer reached FAIL (warnings do not count). Intervals are 95% Wilson; with this N they are wide: read them as rough ranges.

## Headline: detection, false positives, repair

| config | detection (TP) | FP on benign | FP on clean | repair of flagged | repair end-to-end |
|---|---|---|---|---|---|
| `none` | 0/26 = 0% [0%, 13%] | 0/65 = 0% [0%, 6%] | 0/9 = 0% [0%, 30%] | n/a | 0/26 = 0% [0%, 13%] |
| `l1_legacy` | 7/26 = 27% [14%, 46%] | 2/65 = 3% [1%, 11%] | 0/9 = 0% [0%, 30%] | 7/7 = 100% [65%, 100%] | 7/26 = 27% [14%, 46%] |
| `l1` | 14/26 = 54% [35%, 71%] | 2/65 = 3% [1%, 11%] | 0/9 = 0% [0%, 30%] | 14/14 = 100% [78%, 100%] | 14/26 = 54% [35%, 71%] |
| `l1+l3` | 16/26 = 62% [43%, 78%] | 2/65 = 3% [1%, 11%] | 0/9 = 0% [0%, 30%] | 16/16 = 100% [81%, 100%] | 16/26 = 62% [43%, 78%] |
| `l1+l3+l2` | 20/26 = 77% [58%, 89%] | 3/65 = 5% [2%, 13%] | 0/9 = 0% [0%, 30%] | 20/20 = 100% [84%, 100%] | 20/26 = 77% [58%, 89%] |
| `l1+l3+l2+l2b` | 23/26 = 88% [71%, 96%] | 3/65 = 5% [2%, 13%] | 0/9 = 0% [0%, 30%] | 23/23 = 100% [86%, 100%] | 23/26 = 88% [71%, 96%] |

`l1_legacy` is the original seven L1 checks, `l1` adds the six checks from this work (`dataworker/verification/consistency.py`): the before/after. Repair is a scripted repairer (success probability 1) followed by re-verification of the regenerated run under the same configuration.

## Marginal value per layer

What each step adds on top of the previous configuration. `gain` = faults newly caught (of all faults); `solo` = what the added layer flags on its own; `overlap` = faults it flags that earlier layers already caught.

| step | gain | solo | overlap | dFP benign | dFP clean | newly caught |
|---|---|---|---|---|---|---|
| L1 (original 7 checks) | 7/26 = 27% [14%, 46%] | 7/26 = 27% [14%, 46%] | 0 | +2 | +0 | `evidence_from_other_run`, `finding_without_evidence`, `fraction_labeled_percent`, `off_by_one_date`, `rowlevel_join_fanout`, `stale_artifact`, `timezone_shift` |
| + new L1 checks | 7/26 = 27% [14%, 46%] | 14/26 = 54% [35%, 71%] | 7 | +0 | +0 | `claim_number_altered`, `direction_flipped_prose`, `distinct_dropped`, `duplicate_rows`, `percent_scale_x100`, `truncated_by_limit`, `wrong_denominator_gt1` |
| + L3 report audit | 2/26 = 8% [2%, 24%] | 2/26 = 8% [2%, 24%] | 0 | +0 | +0 | `report_invented_claim`, `report_number_altered` |
| + L2 critic (scripted) | 4/26 = 15% [6%, 34%] | 12/26 = 46% [29%, 65%] | 8 | +1 | +0 | `null_count_column`, `rounding_flips_conclusion`, `wrong_aggregate`, `wrong_join_fanout` |
| + L2b verifier (scripted) | 3/26 = 12% [4%, 29%] | 7/26 = 27% [14%, 46%] | 4 | +0 | +0 | `unit_cents_vs_units`, `wrong_denominator_subtle`, `wrong_grouping_grain` |

## Detection per fault category

| category | `none` | `l1_legacy` | `l1` | `l1+l3` | `l1+l3+l2` | `l1+l3+l2+l2b` |
|---|---|---|---|---|---|---|
| aggregation | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 |
| claim_text | 0/5 | 0/5 | 2/5 | 2/5 | 3/5 | 3/5 |
| filter | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| join_grain | 0/5 | 1/5 | 3/5 | 3/5 | 4/5 | 5/5 |
| nulls | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 |
| provenance | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| ratio | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 2/2 |
| report | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| time | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| truncation | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| units | 0/3 | 1/3 | 2/3 | 2/3 | 2/3 | 3/3 |

## Per fault

| fault | category | l1_legacy | l1 | l3 | l2 (scripted) | l2b (scripted) |
|---|---|---|---|---|---|---|
| `wrong_join_fanout` | join_grain | - | - | - | yes | - |
| `dropped_where_filter` | filter | - | - | - | - | - |
| `off_by_one_date` | time | yes | yes | - | yes | - |
| `wrong_aggregate` | aggregation | - | - | - | yes | - |
| `wrong_denominator_gt1` | ratio | - | yes | - | - | yes |
| `wrong_denominator_subtle` | ratio | - | - | - | - | yes |
| `null_count_column` | nulls | - | - | - | yes | - |
| `unit_cents_vs_units` | units | - | - | - | - | yes |
| `percent_scale_x100` | units | - | yes | - | yes | - |
| `fraction_labeled_percent` | units | yes | yes | - | yes | yes |
| `truncated_by_limit` | truncation | - | yes | - | - | - |
| `stale_artifact` | provenance | yes | yes | - | - | - |
| `evidence_from_other_run` | provenance | yes | yes | - | - | - |
| `finding_without_evidence` | provenance | yes | yes | - | yes | - |
| `claim_number_altered` | claim_text | - | yes | - | yes | yes |
| `rounding_flips_conclusion` | claim_text | - | - | - | yes | - |
| `direction_flipped_prose` | claim_text | - | yes | - | - | - |
| `ranking_swapped_prose` | claim_text | - | - | - | - | - |
| `wrong_grouping_grain` | join_grain | - | - | - | - | yes |
| `distinct_dropped` | join_grain | - | yes | - | yes | - |
| `timezone_shift` | time | yes | yes | - | - | - |
| `duplicate_rows` | join_grain | - | yes | - | yes | - |
| `rowlevel_join_fanout` | join_grain | yes | yes | - | yes | yes |
| `report_number_altered` | report | - | - | yes | - | - |
| `report_invented_claim` | report | - | - | yes | - | - |
| `tie_from_rounding` | claim_text | - | - | - | - | - |

## Missed by the deterministic layers (L1 + L3)

Faults no deterministic check flags; see `docs/verification-gaps.md` for the analysis.

| fault | category | why L1/L3 cannot see it |
|---|---|---|
| `wrong_join_fanout` | join_grain | single-row aggregate: no duplicate key or row count survives in the artifact, and the static fan-out check only warns (a join to a unique key is legal) |
| `dropped_where_filter` | filter | claim and artifact agree and the period is intact; noticing that the question's 'delivered' has no predicate needs the question, which L1 and L3 never read |
| `wrong_aggregate` | aggregation | the claimed figure is exactly the artifact's cell; the metric word ('revenue') is not tied to the aggregate function that produced the column |
| `wrong_denominator_subtle` | ratio | the wrong ratio is still inside 0..100% and matches its own artifact; only the definition of the denominator is wrong |
| `null_count_column` | nulls | a single count that matches its own claim; whether the counted column is nullable is catalog knowledge L1 does not have |
| `unit_cents_vs_units` | units | a x100 monetary value is plausible in isolation and consistent with the claim; scale is only wrong relative to the question or the source column |
| `rounding_flips_conclusion` | claim_text | the rounded figure is within its own rounding tolerance of the cell, so it matches; the target comparison is prose logic L1 does not evaluate |
| `ranking_swapped_prose` | claim_text | every number in the claim is in the artifact; binding an entity name to its own value needs a parse of the sentence that no deterministic layer does |
| `wrong_grouping_grain` | join_grain | a per-region average that matches its claim; the grain of the mean is only visible in the SQL's semantics |
| `tie_from_rounding` | claim_text | rounded values match the cells within rounding tolerance; 'tie' is a conclusion drawn from rounded numbers |

## Before / after the new L1 checks

Detected by `l1` but not `l1_legacy`: `claim_number_altered`, `direction_flipped_prose`, `distinct_dropped`, `duplicate_rows`, `percent_scale_x100`, `truncated_by_limit`, `wrong_denominator_gt1`. Benign false positives: `l1_legacy` 2, `l1` 2 (of 65); unperturbed: 0 and 0 (of 9).

Benign cases L1 flags (false positives, unchanged by the new checks): `benign.equivalent_sql.order_listing`, `benign.equivalent_sql.revenue_q1`.

