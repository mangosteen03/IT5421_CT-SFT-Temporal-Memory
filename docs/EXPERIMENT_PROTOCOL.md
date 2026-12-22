# Beyond Recency · V2.1

## Locked design

Preserve official L2 groups. Only train can supply training examples. Validation supplies the pilot and later original and challenge development sets. Test receives fixed schema, split and mapping checks only. ValidMem is external evaluation after configuration lock, even though both Hub tables use train. No benchmark-derived training templates. Report all external cases first and English-only second.

## Implemented Phase 1 decisions

Compare cross-split IDs, questions, exact contexts, entity–relation groups and lowercased questions with monthly dates masked. This near-duplicate proxy misses paraphrases. Map the entity and relation from the question stem to anchored fact templates. Require complete monthly endpoints, ordered inclusive intervals and exact equality between active slot values and all answer strings. Repeated active values or extras are ambiguous. Missing answers and parse failures are excluded and counted. No inferred day precision. Preserve original fact order as internal identity. For external cases join the deduplicated union of gold, superseded, expired and irrelevant IDs. Sort keys then shuffle with Python Random seeded by the string 42 plus colon plus sample ID. Assign M1 through Mn and verify the inverse. Compare reordered predictions via source identity. See DATA_DICTIONARY.md for the allowlist.

Audit 100 shuffled train and validation records by round-robin status, split, multi-answer and boundary strata. This deliberately oversamples failures. Review the mapping or rejection against the raw context, mark reviewer_decision and reviewer_notes, then change review_status. Report correctness among accepted records and appropriate exclusions separately. Seek at least 98% manually confirmed correctness with no systematic defect. This sample does not estimate population accuracy without weighting.

Sample up to 500 eligible validation records uniformly without replacement using seed 42. The manifest must match on rerun. No pilot tuning. Use identical full contexts and break ties in shuffled order.

- Random selects one item seeded by the public view and 42. Recency selects latest creation or monthly start, defaulting to the first.
- BM25 lowercases ASCII words and numbers and splits individual Han characters. Per case IDF is log(1 + (N - df + 0.5)/(df + 0.5)). Sum IDF times 2.5 tf divided by tf + 1.5 (0.25 + 0.75 dl/avgdl) over query terms. Retain top three above 0.5. Hybrid takes newest retained item.
- Temporal rules apply the same filter, then inclusive month or day overlap. Point queries are singleton ranges. Explicit since or ongoing signals allow open ends. Use current_day only with no explicit historical reference. Historical updates cannot remove earlier facts before their effective start. Explicit changed-to or is-now updates apply only to matching exclusive primary email, primary address or legal name. Unsupported times or uncertain updates fall back to recency among unresolved relevant candidates. These patterns have limited coverage outside L2. No free-form range benchmark has been run.
- [MemFSM evaluator](https://github.com/zhoushuo119-creator/MemFSM/blob/main/code/eval/eval_validmem.py) is_expired uses current_day > expiry. Do not apply the type-dependent project-status heuristic because type is prohibited.
- Qwen3-1.7B uses the official non-thinking chat template, greedy generation and 96 new tokens. Exclude and log over-limit inputs without truncating. One warm-up, timing includes tokenization and decoding. CPU selectors time only selection. Hardware and batch differ.

Strictly require one selected_memory_ids array of distinct known strings. Invalid outputs score zero and remain in the denominator. Macro EM uses set equality. Precision and recall use intersection over predicted and gold counts respectively. F1 uses twice intersection over total cardinality. All three equal one for two empty sets and zero for one empty set. Abstention accuracy conditions on empty gold. False abstention conditions on nonempty gold. Missing denominators are N/A. Error tags overlap. Wrong newest is descriptive, not a causal bias estimate.

## Planned only

Below 70% zero-shot EM inspect mapping, format and reasoning. From 70% through 90% diversify scenarios. Above 90% prioritize challenge robustness and pair accuracy. Near-perfect rule results limit claims about simple intervals. Gate training on human review, parser, tests and pilot checks.

Use 3,000 shared examples with mutually exclusive closed 1050, open 450, supersedure 600, expiration 450 and no-evidence 450. Half calendar, half day offsets. Use 3–8 shuffled candidates, temporal distractors and neutral IDs. Match 3,000 extra standard, paraphrased or TQP/CCP examples per variant. TQP changes query time, CCP changes context. Recompute labels and verify pairs. Match unique counts, tokens, updates, source groups, lengths, scenarios, formats, distractors, answer cardinality and position. Freeze shared prompt, decoding, QLoRA and schedule. Replace ablated samples with matched controls. Reduce all budgets equally if needed.

Select earliest maximum of 0.5 original validation EM plus 0.5 challenge validation EM. Use the same objective for later BM25 grid k in {1,3,5}, threshold in {0,0.5,1,2} on group-separated tuning data. Challenge rules, final quotas, ablations and CUDA settings remain unverified. Keep official tests untouched.

## Phase 1.1 amendments

Keep the original five selector results separate from the historical interval diagnostic and the new post-hoc temporal-only selector. The extension calls temporal on every visible candidate with the same historical, overlap and fallback rules. Position controls choose first, last and third neutral IDs. They receive no query, text or labels. No grid search was run. Separate source groups for any subsequent tuning. The random review gate in EVIDENCE_MAPPING_REVIEW_GUIDE.md supersedes any interpretation of the targeted audit as a population sample.

The accepted records have homogeneous entity and relation templates, which biases evaluation toward interval matching. Freeze five evaluation levels before training. Report original L2 first, then boundary and multi-evidence cases, then validated TQP and CCP changes, then lifecycle and simultaneously valid irrelevant candidates, then external transfer. Keep challenge groups disjoint, preserve untouched test and require both members correct for pair accuracy. Freeze rules on development groups before independent test generation.

The pilot total context budget is 3,072 including 96 new tokens. Reject overflow without candidate filtering. Profile actual training inputs and targets before choosing a training window. CUDA uses BF16 where supported, otherwise FP16. A new batch size requires a new run ID. Gate Phase 2 on manual mapping acceptance, complete Qwen predictions and explicit approval. Retain the V2.1 70% and 90% decision thresholds.
