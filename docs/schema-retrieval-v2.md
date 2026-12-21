# Schema retrieval v2 (ADA-146)

`dataworker/text2sql/retrieval_v2.py` is a drop-in replacement for the v1 `SchemaLinker`
(`linking.py`, unchanged): same `link(question) -> SchemaSlice`, offline, deterministic, no
embeddings. v1 stays selectable.

```python
from dataworker.text2sql.retrieval_v2 import make_linker, V2Config

linker = make_linker("v2")  # Olist descriptions + structural profile
linker = make_linker("v2", descriptions=d, profiles=profiles)  # any schema + real TableProfiles
linker = make_linker("v1")  # the BM25 linker, as before
sl = linker.link("average review score by customer state")
print(sl.render())  # DDL + joins + "Join cautions"; sl.warnings, sl.joins
```

`LinkerConfig(k_tables, k_columns)` is accepted by both versions. For v2, `k_tables` caps the
*seed* tables (like v1) and `V2Config.max_bridges` (default 2, as v1) caps the tables added only to
connect seeds. The result is a `SliceV2`, a `SchemaSlice` subclass that also carries `warnings`
and `ambiguous_terms`. `Retriever` extension point: `retriever_factory=` replaces the BM25
implementation of every field (tokens in, per-document scores out).

## How v2 works

1. **Fielded BM25.** Table name, table description, column name, column description and
   *column values* are separate fields. A table's evidence for a query term is the best of its
   fields (a foreign-key column counts at 0.4 for its own table: its name mostly names the
   parent). Values come from `TableProfile.top_values`; without a profile, from `value_samples`
   (a `"table.column" -> values` mapping) or nothing.
2. **Query terms.** Stopwords and answer-shape words (`average`, `top`, `total`, `per` ...) are
   dropped, digits are not terms. Quoted or snake_case identifiers that name a table or column
   (`` `price` ``, `order_payments.payment_value`) are pinned (+4 evidence, column always kept);
   other quoted strings are literals with boosted weight. A year, ISO date, `Q3`, month name or
   "last N days" is a strong time cue; `month`, `trend`, `daily` ... a weak one. The cue scores the
   best date column of each table (event-like names such as `purchased/created/sold/hired` over
   `estimated/updated`). Synonyms (generic table, optional domain table) weigh 0.6.
3. **Selection by coverage.** Greedy: take the table with the best weighted evidence, then add a
   table only if it explains at least half of what one typical term is worth *beyond* what the
   chosen tables already explain. Two tables that match the same word (`seller_state`,
   `customer_state`) are therefore not both added. A table whose whole name is in the question
   (`orders`, `order items`) gets a boost.
4. **Ambiguity.** A word that several tables match through column evidence only (`state`, `city`)
   and that names no table is ambiguous. The tables chosen by the *unambiguous* words are anchors;
   a table's ambiguous-word evidence keeps full strength when it is an anchor or one confident hop
   (confidence >= 0.8) from one, 0.8 at one weaker hop, 0.6 at two hops and 0.35 otherwise.
5. **Relationship expansion.** Edges are the `discover_relationships` candidates with confidence
   >= 0.5 (declared FKs = 1.0, soft joins 0.8, inferred <= 0.6 offline). Between every pair of
   seeds the cheapest path (cost = `-ln(confidence)` + 0.15 soft / 0.4 inferred + 0.05 per hop,
   at most `max_hops` = 3 hops and cost 2.5) adds its intermediate tables as bridges, within the
   bridge cap. Unconnected seeds are kept and flagged in `warnings`.
6. **Joins and fan-out.** Every kept relationship is a `JoinHint` whose note gives its source
   (soft and inferred joins say "not a declared FK" plus the catalog caveat) and cardinality
   ("orders->order_items is one-to-many: aggregate before joining other children"). When one
   parent has two or more one-to-many children in the slice, a "Join cautions" line says to
   aggregate each child to the parent grain first. "~N rows per key" is printed only for
   *measured* profiles.
7. **Column pruning.** At most 4 scored non-key columns per table (`max_columns_per_table`), 12
   in all (`k_columns`), and only those scoring >= 30% of the best column. Always kept: keys of the
   kept joins (bridges contribute keys only), the best time column when there is a time cue,
   value-matched and pinned columns. Primary keys are not kept unless they are join keys
   (`keep_primary_keys=True` adds them; it cost column precision and gained no recall).

8. **Recall layers** (`SchemaLinkerV2._augment`, after the coverage selection; each can be switched
   off with `V2Config.use_entities` / `use_metrics` / `widen_low_signal`):
   - *Entities.* A **plural** table name in the question (`customers`, `sellers`, `order items`) or
     a person/role noun (`ENTITY_ALIASES`: people, buyers, shoppers, clients, users -> customers;
     cashiers, managers -> employees; vendors -> sellers) seeds that table even when other tables
     already explain the word (`customers` loses to `orders.order_delivered_customer_date` under pure
     coverage). Singular nouns are left to the lexical scorer ("the customer state" is a modifier).
     When the question counts or lists the people ("unique", "active", "repeat", "cohort", "how
     many" ...) the entity table's non-key identifier column described as unique/person/stable
     (`customer_unique_id`) is kept.
   - *Metrics.* The semantic layer (`semantic.py`, `data/metrics.json`; Olist's registry is the
     default of `make_linker`, other schemas pass `semantic=` or get none) feeds seeds: a metric
     the question names seeds its `tables` and keeps the columns of its expression and filters
     (`SUM(oi.price)` + `o.order_status NOT IN ...` -> `order_items.price`, `orders.order_status`,
     aliases resolved through the metric's `joins`). An ambiguity-flagged term ("revenue",
     "sales", "delivery time") seeds its *default* interpretation, and **every** candidate
     interpretation when the question is low-signal.
   - *Low-signal widening.* A question has low signal when it has at most `low_signal_terms` (3)
     core terms or the top two table scores are within `low_signal_margin` (15%). Then the metrics
     whose name/aliases share the most terms with the question seed their tables and columns
     ("average order value": `value` hits GMV / revenue incl. freight / payment value -> orders,
     order_items, order_payments); with no metric match the top table's confident (>= 0.8)
     relationship neighbours that have their own lexical evidence are added.
   Augmentation seeds are bounded by `max_extra_tables` (3) on top of `k_tables`, are rendered with a
   reason ("entity: ...", "metric ...", "low signal: ...") and join the normal bridge expansion.

### Profiles without a database

`structural_profiles(descriptions, samples)` builds `TableProfile`s from the descriptions alone: a
single-column PK has distinct ratio 1.0, composite-PK parts and FKs 0.4, other columns 0.5. These
are **declared, not measured**: they make cardinality and fan-out follow the declared keys and let
the offline eval run, but they contain no data statistics. All numbers below use them, plus
`data/olist_value_samples.json` (the value lists the existing descriptions already document:
`order_status`, `payment_type`, `review_score`, top-5 states) as a stand-in for `top_values`. Real
`TableProfile`s from `profile_database` plug in unchanged (`make_linker("v2", profiles=...)`); that
path is covered by a unit test on the sqlite fake, **not** by the Olist numbers.

## Evaluation

Seven sets, `K=4`, macro-averaged (definitions in `linking_eval.py`): the 14-question Olist
linking fixture, the 15 Olist gold tasks, and a new toy retail/HR schema
(`tests/fixtures/toy_retail_schema.json`: stores, employees, departments, customers, products,
sales; descriptions, declared FKs, one soft join, deliberately repeated words such as `city`, `name`,
`store`) with 15 hand-labelled questions (`toy_retail_cases.json`). Toy questions are split 8 `dev`
(used while tuning) and 7 `heldout`. Regenerate with
`uv run python -m dataworker.text2sql.retrieval_eval --write-doc docs/schema-retrieval-v2.md`
(a test fails when this block is stale).

Variants: **v1 (olist synonyms)** is v1 as shipped (its built-in synonym table is Olist-specific);
**v1 (no synonyms)** is v1 with an empty table; **v2 (generic synonyms)** uses only the
domain-agnostic table; **v2 (+ olist synonyms)** adds v1's Olist table for a like-for-like Olist
comparison. On the toy schema Olist synonyms do not exist for v2, and v1's built-in ones are
irrelevant to it, which is the point of the generalisation check.

<!-- retrieval-eval:start -->
All numbers at K=4 (seed tables; v2 adds at most 2 bridge tables like v1).

### olist fixture (14)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 1.00 | 0.52 | 1.00 | 0.17 | 3.4 | 13.4 | 646 |
| v1 (no synonyms) | 0.96 | 0.55 | 0.98 | 0.19 | 3.4 | 13.4 | 630 |
| v2 (generic synonyms) | 0.96 | 0.90 | 0.98 | 0.44 | 1.8 | 5.7 | 314 |
| v2 (+ olist synonyms) | 1.00 | 0.86 | 1.00 | 0.39 | 1.9 | 6.2 | 350 |

### gold (15, tuning set)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 1.00 | 0.55 | 1.00 | 0.20 | 3.4 | 13.5 | 640 |
| v1 (no synonyms) | 1.00 | 0.49 | 0.91 | 0.18 | 3.7 | 13.8 | 667 |
| v2 (generic synonyms) | 1.00 | 0.84 | 1.00 | 0.40 | 2.1 | 6.7 | 388 |
| v2 (+ olist synonyms) | 1.00 | 0.82 | 1.00 | 0.38 | 2.1 | 7.1 | 411 |

### gold t16-t43 (28, tuning set 2)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 0.99 | 0.54 | 0.91 | 0.18 | 3.6 | 15.4 | 733 |
| v1 (no synonyms) | 0.99 | 0.55 | 0.88 | 0.19 | 3.6 | 14.9 | 718 |
| v2 (generic synonyms) | 1.00 | 0.76 | 0.99 | 0.36 | 2.6 | 9.1 | 534 |
| v2 (+ olist synonyms) | 1.00 | 0.78 | 0.99 | 0.36 | 2.6 | 9.1 | 528 |

### toy retail/HR dev (8)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 1.00 | 0.75 | 0.89 | 0.17 | 2.9 | 13.6 | 475 |
| v1 (no synonyms) | 1.00 | 0.79 | 0.82 | 0.16 | 2.6 | 12.4 | 432 |
| v2 (generic synonyms) | 1.00 | 0.92 | 0.96 | 0.39 | 2.2 | 6.9 | 360 |

### fresh olist (12, untouched)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 1.00 | 0.58 | 0.96 | 0.18 | 3.5 | 13.9 | 660 |
| v1 (no synonyms) | 1.00 | 0.51 | 0.93 | 0.15 | 3.8 | 14.0 | 682 |
| v2 (generic synonyms) | 1.00 | 0.72 | 1.00 | 0.32 | 2.8 | 8.7 | 497 |
| v2 (+ olist synonyms) | 0.94 | 0.71 | 0.97 | 0.33 | 2.5 | 7.9 | 444 |

### fresh toy retail/HR (8, untouched)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 0.94 | 0.68 | 0.83 | 0.18 | 2.5 | 11.9 | 403 |
| v1 (no synonyms) | 0.94 | 0.71 | 0.76 | 0.17 | 2.4 | 11.2 | 381 |
| v2 (generic synonyms) | 0.96 | 0.92 | 0.80 | 0.49 | 1.9 | 4.9 | 226 |

### toy retail/HR held-out (7)

| variant | tbl recall | tbl precision | col recall | col precision | tables/slice | columns/slice | tokens/slice |
|---|---|---|---|---|---|---|---|
| v1 (olist synonyms) | 1.00 | 0.63 | 0.75 | 0.12 | 3.3 | 13.7 | 497 |
| v1 (no synonyms) | 1.00 | 0.72 | 0.75 | 0.14 | 2.9 | 11.9 | 430 |
| v2 (generic synonyms) | 1.00 | 0.88 | 0.89 | 0.38 | 2.3 | 6.1 | 322 |

#### Remaining v2 misses (generic synonyms variant)

olist fixture (14): 
- `Monthly total of installments used for credit card payments` missing tables ['orders'], columns ['orders.order_purchase_timestamp']; extra tables -
gold (15, tuning set): none
gold t16-t43 (28, tuning set 2): 
- `How many sellers with at least one delivered order never received a 5-star revie` missing tables -, columns ['order_reviews.review_score']; extra tables -
toy retail/HR dev (8): 
- `Top 5 cashiers by number of transactions in the Berlin stores` missing tables -, columns ['employees.full_name']; extra tables -
fresh olist (12, untouched): none
fresh toy retail/HR (8, untouched): 
- `Which job titles earn the most on average?` missing tables -, columns ['employees.salary']; extra tables -
- `List customers from Germany who signed up this year` missing tables -, columns ['customers.country']; extra tables -
- `Which shoppers bought the most items last month?` missing tables -, columns ['sales.quantity']; extra tables ['products']
- `Who manages the store with the highest sales?` missing tables ['employees'], columns ['employees.full_name']; extra tables -
toy retail/HR held-out (7): 
- `Total gross margin by product category` missing tables -, columns ['products.unit_cost', 'sales.quantity', 'sales.unit_price']; extra tables ['employees']
<!-- retrieval-eval:end -->

### Recall work on the 28 gold tasks (t16..t43)

When the 28 tasks t16..t43 (ADA-233) were first run, they were untouched and v2 (+ olist synonyms)
was below v1: table recall 0.89 vs 0.99, column recall 0.88 vs 0.91 (precision 0.76 vs 0.54,
column precision 0.36 vs 0.18). The misses fell into four groups, which the recall layers above
target: person questions that never name `customers` (cohorts, repeat within 90 days, "active
customers"); short ambiguous questions ("average order value", "best-selling product") with no
lexical signal; the multi-hop `sellers` implied by "sellers located outside SP"; and implicit
filters (`orders.order_status`, which the metric's filters now supply).

**These 28 are now a tuning set**: the layers were developed while looking at their failures (the
mechanisms are general, but cue lists, the 3-term / 15% low-signal thresholds and the alias lists
were chosen with these questions in view). After the change (same run, K=4):

| set | variant | tbl recall | tbl precision | col recall | col precision |
|---|---|---|---|---|---|
| 28 (tuning set 2) | v1 (olist synonyms) | 0.99 | 0.54 | 0.91 | 0.18 |
| 28 (tuning set 2) | v2 before (+ olist synonyms) | 0.89 | 0.76 | 0.88 | 0.36 |
| 28 (tuning set 2) | v2 after (+ olist synonyms) | 1.00 | 0.76 | 0.99 | 0.35 |
| 28 (tuning set 2) | v2 after (generic synonyms) | 1.00 | 0.74 | 0.99 | 0.34 |

The only remaining miss is the column `order_reviews.review_score` of a "never received a 5-star
review" question. Slices grow (2.3 -> 2.6 tables, ~460 -> ~540 tokens per slice) because every
augmentation seed is a table the question probably needs but cannot prove. The 15 original gold
tasks keep table and column recall 1.00 at table precision 0.82 (was 0.84; column precision 0.38,
was 0.43).

Ablation (one run, Olist gold with Olist synonyms; T = tables recall/precision, C = columns):

| change | 15 | 28 |
|---|---|---|
| full | T 1.00/0.82 C 1.00/0.38 | T 1.00/0.76 C 0.99/0.35 |
| no entities | T 1.00/0.82 C 1.00/0.38 | T 0.98/0.76 C 0.97/0.35 |
| no metrics | T 1.00/0.84 C 1.00/0.43 | T 0.95/0.75 C 0.93/0.35 |
| no low-signal widening | T 1.00/0.84 C 1.00/0.39 | T 0.95/0.74 C 0.93/0.33 |
| none of the three (old v2) | T 1.00/0.84 C 1.00/0.43 | T 0.89/0.76 C 0.88/0.36 |

#### The untouched numbers: fresh question sets

Before any of the recall work (and before looking at how v2 behaves on them) I wrote **12 new
Olist questions** (`tests/fixtures/linking_cases_fresh.json`: payments, products, reviews,
logistics, sellers, time; not paraphrases of t01..t43, hand-labelled with the tables and columns a
minimal correct query needs) and **8 new toy retail/HR questions** (`toy_retail_cases_fresh.json`).
They were evaluated once, after the last code change, and nothing was tuned on them. They are in
the generated block above (`fresh olist (12, untouched)`, `fresh toy retail/HR (8, untouched)`);
the test suite reports them but sets **no floor**. Reading them:

- Olist fresh (+ olist synonyms): table recall 0.94 (v1 1.00), column recall 0.97 (v1 0.96), table
  precision 0.71 (v1 0.60), column precision 0.33 (v1 0.18). The generic-synonyms variant reaches
  table and column recall 1.00 at precision 0.72 / 0.32. The one miss with Olist synonyms is
  "Which product categories got the lowest review scores in 2017?": it loses `products` and
  `order_items`. Not fixed, on purpose (it would be tuning on the fresh set).
- Toy fresh: table recall 0.96 (v1 0.94), table precision 0.92 (v1 0.68), but **column recall 0.80
  vs v1's 0.83**: v2 prunes harder (4.9 columns/slice vs 11.9) and loses `employees.salary`,
  `customers.country`, `sales.quantity`; "Who manages the store with the highest sales?" misses the
  `employees` table (`manager` is an entity alias, the verb form `manages` is not).
- With 12 and 8 questions, one table moves recall by 0.06-0.12: these are indications, not
  estimates. The recall of 1.00 on the 28 does **not** transfer unchanged to unseen questions: it
  is 0.94-1.00 on the fresh Olist set depending on the synonym table.

### Reading the numbers

- **Precision roughly doubles at equal recall.** On the Olist gold tasks v2 (+ olist synonyms)
  keeps table and column recall at 1.00, lifts table precision 0.55 -> 0.84 and column precision
  0.20 -> 0.43, and the rendered slice shrinks from ~640 to ~390 estimated tokens (3.4 -> 2.1
  tables, 13.5 -> 6.7 columns). Column precision stays below 0.5 because join keys are
  deliberately kept and several gold labels are minimal (see below).
- **Generic synonyms cost a little recall on Olist**: 0.98 column recall on gold, 0.98 on the
  fixture with 0.96 table recall (the v1 numbers need the Olist table too: without it v1 drops to
  0.91 column recall on gold).
- **Generalisation.** On the toy schema, which v2 never saw Olist-specific help for, v2 raises
  table precision from 0.75 to 0.92 (dev) and 0.63 to 0.88 (held-out), column recall from 0.89 to
  0.96 and 0.75 to 0.89, and column precision from ~0.15 to ~0.40, with table recall 0.96-1.00 vs
  v1's 1.00.
- **Smaller K** only caps seeds; v2 usually stops earlier than K because of the coverage rule, so
  its results barely move with K (`tests` assert only monotonicity).

### Tuning sets and held-out evaluation

- **Recall work (this change):** the 28 gold tasks t16..t43 were the tuning set for the entity /
  metric / low-signal layers. Design choices made with them in view: plural-only entity names, the
  alias lists in `ENTITY_ALIASES`, the identifier cue words, `low_signal_terms=3`,
  `low_signal_margin=0.15` and `max_extra_tables=3`. Their numbers (table recall 1.00) are
  therefore optimistic. The 12 fresh Olist and 8 fresh toy questions were written first and
  evaluated once. Their scores estimate performance on fresh questions. The metric layer uses only the registry that already
  existed (no metric was added for these questions), but its aliases were written for the earlier
  gold tasks, so Olist benefits from a registry richer than a new schema's would be (a schema
  without `semantic=` gets only the entity layer and the neighbour fallback).
- The 15 Olist gold tasks and the 14 fixture questions were visible the whole time, and v2's
  parameters (coverage floor 0.5, FK factor 0.4, column threshold 0.3, per-table cap 4, value
  filter threshold, the time-column rule) were chosen by looking at their failures. The Olist
  numbers are therefore optimistic for v2 and say little about unseen Olist questions.
- The toy `dev` split was also used for tuning. Specific, dev-driven additions: the generic
  synonyms `purchase`/`bought` (sale/transaction), `tier`, `tenure`, `payroll`, and the FK
  down-weighting (it fixed `departments` and `stores` being swallowed by FK columns).
- The toy `heldout` split (7 questions) was written before any tuning and not tuned on. I did read
  its results once, after the last change that was driven by dev data, and did not change anything
  because of them; the remaining held-out miss is listed below. Seven questions is too few for
  tight confidence: one question moves table recall by 0.14.
- Both toy sets were written by the same person who wrote the schema descriptions and the v2
  heuristics, so they share vocabulary with the descriptions. A schema with sparser descriptions
  would hurt v2 and v1 alike.
- Ablations (one-off run, `K=4`, Olist gold with Olist synonyms | all 15 toy questions; T = tables
  recall/precision, C = columns):

  | change | gold | toy |
  |---|---|---|
  | full v2 | T 1.00/0.84 C 1.00/0.43 | T 0.98/0.90 C 0.93/0.39 |
  | no coverage stop (`min_gain_frac=0`) | T 1.00/0.65 C 1.00/0.36 | T 1.00/0.79 C 0.93/0.34 |
  | no relationship bridges | T 0.96/0.86 C 0.98/0.44 | T 0.94/0.91 C 0.93/0.40 |
  | no FK down-weight | T 1.00/0.87 C 1.00/0.44 | T 0.82/0.90 C 0.77/0.39 |
  | keep primary keys | T 1.00/0.84 C 1.00/0.36 | T 0.98/0.90 C 0.93/0.37 |
  | no ambiguity damping | identical to full v2 | identical to full v2 |

  Most of the precision gain comes from the coverage rule; bridges buy recall; ambiguity damping
  has **no measurable effect on these labelled sets**. It changes slices only for generic-word
  questions (unit test: "average review score per state" pulls in `geolocation` without it) which the
  sets contain few of.

## Failure analysis

Remaining misses of v2 (generic synonyms) before the recall work, also listed by the report
(items 2 and 3 are updated for the recall layers; the generated block has the current list):

1. `Monthly total of installments used for credit card payments` (fixture): `order_payments`
   has no date, the time cue (`monthly`, weak) lives on `orders`, which gains too little over the
   already covered terms to clear the coverage floor. A time cue with no date column in the
   chosen tables should add the best date column of a *neighbour* of the seeds; not implemented.
2. `What was the total revenue in 2017?` (gold): fixed by the metric layer (the revenue
   interpretation's filter column `orders.order_status` is kept), no longer a miss.
3. `Top 5 cashiers by number of transactions in the Berlin stores` (toy dev): the role-noun alias
   (`cashiers` -> employees) now seeds `employees`; the remaining miss is the column
   `employees.full_name`, which nothing in the question names.
4. `Total gross margin by product category` (toy held-out): `margin` has no schema words. The
   generic synonym `margin -> price cost` reaches `products.unit_cost`/`sales.unit_price` only weakly
   (below the 0.3 column threshold, so these columns are missed), and `gross` coincidentally
   matches `employees.salary` ("Gross annual salary"), which adds `employees`. A coincidental
   description word is the typical lexical failure; the coverage rule does not stop it because
   `gross` is otherwise unexplained.

Precision is also capped by label conservatism: v2 adds `order_payments` for `revenue` (the v1
synonym says payment value is revenue; the gold labels say item price), `orders` when a question
says "orders" but the label holds only `order_payments`, and `sellers` when a question names
sellers but the label uses `order_items.seller_id` alone. These are arguably correct slices that
the labels score as extras.

## Not done / limits

- No embeddings and no learned reranker, by design; `retriever_factory` is the hook.
- Real profile statistics (value overlap, sampled distincts) are only exercised in a unit test on
  the sqlite fake; on Olist the numbers use structural profiles and documented value lists.
- Inferred (undeclared) joins are used for expansion at confidence >= 0.5, but with offline
  discovery they cap at 0.6, so declared keys dominate in practice. Soft joins cost more than
  declared ones and are always caveated.
- The slice is not budget-aware: `context/` budgets operate on the rendered text after the fact
  (`SchemaSlice.render` output is a normal section). The token column above uses the same
  `CharTokenCounter` estimate the context builder uses.
- `evaluate_linking` (v1 API) is unchanged apart from accepting any linker; `retrieval_eval`
  and `linking_eval.evaluate_detailed/macro/slice_size` are additive.
