# Statistics tools and the data catalog

Offline, standard library + polars only (no scipy, no new dependency).

## Statistics (`dataworker/stats/`, tools in `dataworker/tools/stats_tools.py`)

Pure functions returning typed pydantic results; every result has `interpretation_warnings`.

| Function | Notes |
|----------|-------|
| `describe` | n, mean, sample sd, type-7 quartiles, skew, excess kurtosis; None/NaN/inf dropped and counted |
| `correlation` (pearson / spearman) | r, n, Fisher-z CI (Spearman: Bonett-Wright SE), p from `t = r*sqrt((n-2)/(1-r^2))` |
| `linear_regression` | slope, intercept, R^2, slope SE / CI / p-value |
| `welch_t_test` | Welch-Satterthwaite df, CI of the mean difference, two-sided p |
| `mann_whitney_u` | normal approximation, tie-corrected variance, 0.5 continuity correction, rank-biserial |
| `cohens_d`, `compare_groups` | pooled-SD d; combined Welch + MWU + effect sizes |
| `compare_means_summary` | exact tests from per-group (n, mean, sd) rows: Welch t + Hedges g (2 groups), Welch ANOVA + Holm-adjusted pairwise Welch (3+), eta/omega squared approximations |
| `heterogeneity_test` | does an A-vs-B effect differ across groups, from per-group x arm (n, mean, sd) or (n, successes): per-group effect (mean difference / risk difference) with SE and normal CI, Cochran's Q (chi-square, k-1 df), I^2, DerSimonian-Laird tau^2, fixed and random pooled effect, Holm-adjusted per-group test against the fixed pooled effect; groups with n < 2 or zero variance are excluded and listed, n < 30 per arm warns, at most 500 groups |
| `proportions_homogeneity` | chi-square of homogeneity over (group, successes, n) rows + Holm-adjusted pairwise z-tests |
| `chi_square_independence` | r x c counts, Cramer's V, expected-count warnings, no Yates correction |
| `bootstrap_ci` | percentile CI, `random.Random(seed)` (default 12345) so results reproduce |
| `detect_outliers` | Tukey IQR (k=1.5) or z-score (3 sd); indices refer to input positions, capped at 50 |
| `bonferroni`, `benjamini_hochberg`, `adjust_p_values`, `multiple_comparison_warning` | |

**Numerics** (`distributions.py`): Student t CDF from the regularized incomplete beta
(Lentz continued fraction, Numerical Recipes sec. 6.4; `P(|T|>t) = I_{df/(df+t^2)}(df/2, 1/2)`),
chi-square survival from the regularized incomplete gamma (series / continued fraction, sec. 6.2),
normal CDF from `math.erfc`. Accuracy is about 1e-12 in the tested ranges.

**Verification** (`tests/stats/`): hard-coded chi-square critical values (NIST/SEMATECH tables) and
t critical values, closed forms (df=1,2,4 chi-square; df=1,2 Student t; uniform and x^2 incomplete
beta), Anscombe quartet I (r=0.81642, slope 0.5001, R^2=0.6665), a Welch worked example (t=-2.46,
p=0.021), hand-computed small cases for Welch, Mann-Whitney (with ties), chi-square, BH, and
property tests (symmetry, affine invariance, monotone CDF, `I_x(a,b)+I_{1-x}(b,a)=1`, null
calibration of the p-values by simulation, BH <= Bonferroni).

**Tools** (toolbox `stats`): `describe_data`, `correlation`, `linear_regression`, `compare_groups`,
`chi_square`, `adjust_p_values`, `logistic_regression`, `proportion_test`, `mann_whitney`, `compare_means_summary`, `heterogeneity_test`. Arguments name an `artifact_id` plus column names; the artifact
is resolved by `ArtifactStore` (strict id pattern, never a path) and read with polars in-process:
no sandbox, no writes. Phases `explore/execute/verify`, agents `investigator` and `verifier`,
cost `cheap`. At most 200,000 rows are read; a truncated source artifact adds a warning. Budget:
the gateway's per-tool call limits apply; `stats_call_limits(n)` returns a dict to merge into
`ToolBudget.max_calls_per_tool`. Data problems (constant column, too few rows, non-numeric
column) come back as repairable `ToolError`s with hints, not exceptions.

`logistic_regression` (`dataworker/stats/models.py`) fits a binary outcome (0/1 or boolean column,
or a threshold spec such as `review_score <= 2`) on 1 to 12 numeric predictors by Newton-Raphson
(pure Python, standardized internally). It returns coefficients, SEs, Wald z/p, odds ratios with
95% CI, AUC (rank based), McFadden R^2, convergence info and `standardized_effect`: predictors
ranked by log-odds per standard deviation so predictors on different scales can be compared. It warns on
separation, fewer than 10 events per predictor, correlated predictors and dropped rows; above
100,000 usable rows it fits a seeded random sample. `proportion_test` is the pooled two-sample
z-test with a Newcombe hybrid-score CI for the difference (counts, or a 0/1 outcome by group).
`compare_means_summary` and the per-group mode of `proportion_test` (`group_column` +
`successes_column` + `n_column`) test a whole population from a SQL `GROUP BY` (COUNT, AVG,
STDDEV_SAMP), so the investigator never tests a capped row sample. `heterogeneity_test` takes one row per group with both arms' summaries (aggregate group x arm in SQL first, never raw rows) and answers "does the effect differ by category". It is verified against the BCG vaccine meta-analysis (Q = 152.23, I^2 = 92.1%, tau^2 = 0.3088, random pooled log RR -0.7141) and hand-computed cases. `mann_whitney` is the rank-sum test (normal approximation, tie-corrected variance) with
rank-biserial and common-language effect sizes and medians. Verified against the closed-form
2x2 logistic fit (`b1 = ln(ad/bc)`, `SE = sqrt(1/a+1/b+1/c+1/d)`), score equations, simulation
recovery and the Newcombe (1998) worked example.

Limits: p-values are asymptotic approximations (small n warns); no exact tests, no paired tests,
no multi-group ANOVA; `compare_groups` compares two groups per call.

## Data catalog (`dataworker/catalog/profile.py`, `relationships.py`)

`profile_table(connector, table, sample_rows=...)` produces a `TableProfile`: row count,
per-column null rate, distinct estimate, min/max, top-k values for low-cardinality or key-like
columns, numeric quantiles and mean, string length stats, date ranges (typed or ISO-string
columns) and `suspicions` (`typo_column_name`, `odd_column_name`, `duplicate_heavy_key`,
`skewed_key`, `mostly_null`, `constant_column`, `implausible_date_range`).

* Read-only and bounded: every statement goes through `validate_sql` (single SELECT, known
  table/column) and only the normalized SQL is sent via `connector.execute_query` with a row cap
  and timeout. One `COUNT(*)` scans the table; everything else runs over
  `(SELECT * FROM t LIMIT sample_rows)` or is itself `LIMIT`-ed. The sandbox is never involved.
* A `LIMIT` sample is the first rows the engine returns, not a random sample (portable SQL has
  none), so it can be biased by physical order. `sampled` and a note say so. Distinct counts on
  a sample are lower bounds, except an all-unique sample, which is extrapolated to the table.
* A failing per-column statement is skipped with a note; a rejected `COUNT(*)` raises
  `ProfileError`.

`discover_relationships(profiles, catalog)` takes the profiles and an optional
`CatalogDescriptions` (declared foreign keys, soft joins) and returns `JoinCandidate`s with
`source`, `confidence`, `cardinality` (`one_to_one` / `one_to_many` / `many_to_one` /
`many_to_many`), `fan_out_risk` (`none` / `moderate` / `high`), rows per key and evidence.
Inferred candidates need a name signal (same non-generic name or `<table>_id` pattern), same
type class, and are scored with parent-key uniqueness; passing `connector=` adds a bounded
value-overlap check (without it confidence is capped at 0.6). Uniqueness means distinct ratio
>= 0.98. Declared FKs score 1.0, soft joins 0.8; fan-out for them is still estimated.

`render_profile_for_prompt` / `render_relationships_for_prompt` give compact context text
(flagged and key columns first, hard character cap with a `[TRUNCATED]` marker).

**Persistence:** `ProfileStore(dir)` writes `<table>.profile.json`, `save_relationships(dir, rel)`
writes `relationships.json`; both are versioned envelopes (`format_version`) holding a sha256
`content_hash` of the payload (timestamps excluded). A mismatch or unknown version raises
`CorruptProfileError`. Staleness: `check_freshness` / `is_profile_stale` compare the schema
fingerprint, row count (with tolerance) and age; `relationships_stale_for` lists tables whose
profile hash changed since the relationships were derived.

Metric definitions stay in the semantic layer (`dataworker/text2sql/data/metrics.json`); they are
not duplicated here.

Not done: random/stratified sampling, histogram or HLL distinct estimates, composite-key
inference, wiring profiles into the context builder or a `profile_data` agent tool.
