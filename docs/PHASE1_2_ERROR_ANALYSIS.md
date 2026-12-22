# Phase 1.2 · What the 368 misses tell us

The fixed validation pilot covers 500 rows from 375 groups. Qwen3-1.7B recovered 132 exact sets. The [sample audit](../outputs/results/zero_shot_audit.csv) and [failure register](../outputs/results/zero_shot_errors.csv) link each output to its original sample ID. Join to data/processed/pilot_validation.jsonl to inspect the candidate text. All observations below are descriptive. Rows within a source group may be correlated.

## Scoring and comparability

|Method|EM|Precision|Recall|Macro F1|
|---|---:|---:|---:|---:|
|Random|14.80%|19.20%|16.74%|17.46%|
|Recency|16.40%|20.60%|18.28%|18.97%|
|BM25|15.00%|39.37%|64.67%|46.17%|
|BM25 + recency|30.80%|44.20%|36.82%|39.04%|
|Filtered temporal|61.20%|68.00%|64.67%|65.76%|
|Temporal-only, post hoc|100%|100%|100%|100%|
|Qwen3-1.7B zero-shot|26.40%|43.53%|51.63%|44.11%|

Each row uses the same 500 ordered validation examples, full shuffled candidate sets, neutral IDs and set targets. CPU selectors operate on the public view. Qwen receives its serialized form with a fixed system message. BM25 filtering is internal to its selectors. Timing is not comparable between Python selectors on M1 and batched T4 generation including tokenization and decode. The temporal-only rule was added after inspection. This is a development comparison, not an independent test estimate.

A valid empty array on nonempty gold counts as false abstention. Here 163/500 = 32.6%. Invalid responses receive zero EM and F1 and stay in the denominator. No gold set is empty, so correct abstention is undefined (0 eligible cases). There were two invalid JSON outputs, no invalid IDs among parseable outputs and zero fallbacks. Mean F1 averages per-row set F1, not the harmonic mean of macro precision and recall.

## Exclusive error partition

|Observed outcome|Definition for prediction P and target G|Single|Multi|Total|
|---|---|---:|---:|---:|
|False abstention|Valid empty array|153|10|163|
|Extra only|Strict superset|90|11|101|
|Disjoint|Nonempty and no intersection|46|7|53|
|Missing only|Nonempty strict subset|0|39|39|
|Partial swap|Intersection plus omissions and additions|0|10|10|
|Invalid output|Parsing failed before set comparison|2|0|2|
|Total|Each failure appears once|291|77|368|

Invalid rows have no inferred selection. Both incomplete arrays reached 96 generation tokens (L2_Q700396_P6_48 and L2_Q1408_P6_4). They had 53 and 63 candidates but only one correct ID each. This is consistent with a generation cap during overproduction. The archive does not retain the token IDs or stop reason. Fixing both alone could raise EM to at most 26.8%.

## Overlapping signals and competing explanations

- 164 valid predictions included inactive evidence. Of these, 136 included an already-ended fact and 50 a future fact, with 22 including both. This measures temporal mismatch, not the model's internal reasoning.
- Of 96 multi-target rows, 66 missed at least one required item, including 10 false abstentions. Another 11 included all targets and additional IDs.
- Five of 397 rows with no gold among the latest-start ties selected a latest distractor. This definition considers every latest tie. These data do not support a general newest-first explanation.
- All accepted candidates satisfy one entity and relation template. Wrong entity/relation selection is not identifiable in this pool. Independent human interpretation of the templates is pending. No disagreements were found when replaying mapping from raw validation. A shared label convention can still be wrong.
- The system prompt requests all relevant and valid IDs, disallows recency alone, permits empty output and gives a JSON example. It does not define inclusive month boundaries, explicitly state that an interior month qualifies, or explain overlapping facts. This is a plausible weakness. There is no evidence assigning a specific miss to wording alone. There is no parser repair or hidden answer field.
- Mapping accepts only cases where the complete active answer set matches QA answers, with every line fitting the same entity and relation. The post-hoc temporal rule uses public dates and the same calendar semantics. Therefore 100% is structurally expected. This explains why the reference rule can be perfect without accessing labels. It does not isolate Qwen's failure mechanism.

## Difficulty breakdown

See [all strata](../outputs/results/zero_shot_strata.csv) for counts, exact matches, EM, F1 and false abstention. Scores are per example. Intervals are closed at month resolution. Point means at least one active interval has equal endpoints. Endpoint excludes those point cases. All other cases are interior. No open interval or genuine empty target is present.

|Dimension|Groups in order|Correct / total|
|---|---|---|
|Candidate count|3, 4–5, 6–8, 9–12, 13+|27/91, 43/132, 23/104, 23/92, 16/81|
|Gold count|1, 2, 3, 4, 5|113/404, 14/72, 5/19, 0/4, 0/1|
|Interval|Point, endpoint, interior|10/32, 21/33, 101/435|
|Prompt length|≤300, 301–500, 501–800, 801–1200, 1201–2048, >2048|44/145, 52/189, 28/117, 2/25, 3/14, 3/10|
|First gold position|Relative midpoint quartiles from first to last|36/159, 54/156, 15/88, 27/97|
|Newest gold rank|1, 2–3, 4–5, 6+|20/103, 45/159, 28/107, 39/131|
|Closest gold edge in months|0, 1–3, 4–12, 13–60, >60|31/65, 43/136, 49/171, 9/114, 0/14|

Rank is one plus the number of candidates starting after the newest gold. Position uses the earliest gold index minus half a slot divided by candidate count. The ten query templates vary substantially, for example team 25/144, employer 18/74 and coach 16/36. Avoid ranking rare templates or interpreting a single shuffled order causally.

The strongest descriptive contrast is distance to the closest active endpoint. At zero months 31/65 were exact with no empty predictions. Beyond 12 months only 9/128 were exact and 92/128 were empty. Within single-target rows alone, 86/117 beyond 12 months were empty versus 67/287 at shorter distances. The association warrants controlled pairs. Duration, wording and entity mix may confound it. Even long prompts fit the input budget.

## Decision under V2.1

Retain the verified baseline. No evidence warrants correcting labels, changing the parser or discarding this run. Review the random 100 independently. A clarified prompt could explicitly say “Include every matching interval whose start month is at or before the requested month and whose end month is at or after it.” Evaluate a new version only after locking the comparison on separate development groups. A changed prompt, labels or decoding budget requires a fresh run under a new identifier. Never silently replace this pilot.

Keep shared V2.1 quotas and comparable long interior spans, single and multiple positives, verified empty cases, expired and future negatives, and active but semantically unrelated candidates. TQP can move an otherwise fixed query across an edge or deep into an interval. CCP can change interval coverage at a fixed query. Require recomputed evidence and distinguish change pairs from invariance probes. Neither technique guarantees JSON compliance. Freeze challenges with same-time wrong-attribute distractors, explicit supersedure, expiry and independently checked labels. Preserve original test and separate external evaluation. Match Standard, Paraphrase and CT-SFT on shared records, source mix, cardinality, distance, format, target positions, lengths, token/update budgets, QLoRA settings, prompt, decoding and validation policy. Report shortfalls rather than tuning on test.
