# Phase 2 · Dataset construction and verification

**READY FOR FINE-TUNING — data review passed.** Starting Phase 3 requires separate approval. No model training, test metrics or external evaluation took place.

## Source evidence and scope

The project owner reported 100/100 independent matches, no errors and 889 temporal facts. The original source worksheet still contains 100 pending rows, 100 distinct identifiers and 889 parsed facts. This is aggregate acceptance for the Phase 1 mapping sample only. No reviewer identities, signatures or item decisions have been added.

Only the frozen L2 train and validation inputs are accepted by the builder. ValidMem and L2 test were excluded from construction and design. The pilot results motivate interior queries, overlapping positives and simultaneous semantic distractors. The 375 pilot groups were excluded from both primary and donor roles in challenge validation. Original validation remains unchanged. No new performance claims follow from generation.

## Frozen decisions and deviations

V2.1 specifies the shared quotas, 50/50 time formats, 3–8 candidates, 15% abstention, 6,000 examples per method and equal validation weighting. The previous protocol left the split between techniques and challenge size open. This implementation chooses 1,500 TQP and 1,500 CCP additional training rows, and 500 validation pairs with 250 per technique. These are implementation choices, not previously registered ratios. Seed 42 governs all draws. The locked model remains Qwen/Qwen3-1.7B with non-thinking prompts and planned SFT plus QLoRA.

Every generated scenario is hypothetical. The entity, relation and value bodies come from distinct slots in a parent context, with one live fact about a different entity from another same-relation source. The first sampled slot supplies a calendar anchor. Windows, starts and lengths are constructed, not historical claims. A scenario clock maps hypothetical first-of-month dates to integer day differences using one common origin. Original monthly evidence is never asserted to have day precision. The audit records original slot indices, source months, the synthetic clock, full provenance and candidate identity. Only src.validation.visible and src.prompts.messages may be used for input. The future assistant target is the JSON selected_memory_ids list from gold_evidence_ids. Do not serialize audit, pair, group, source or answer fields into prompts.

Closed endpoints are inclusive. Explicit ongoing status alone grants an open end. Expiration remains valid through the stated endpoint. A later sole appointment overrides earlier appointments only for the same entity and role, starting at its effective time. The exclusive scenarios explicitly stipulate single incumbency and are limited to P488, P6, P35 and P286. This is a scenario assumption, not a general property of historical data. Ordinary overlap keeps all active slots. Empty rows have no relevant live evidence even though the donor is active.

## Counts

|Primary category|Shared|Each full training file|Challenge|
|---|---:|---:|---:|
|Closed|1,050|2,100|350|
|Open|450|900|150|
|Supersedure|600|1,200|200|
|Expiration|450|900|150|
|Empty|450|900|150|
|Total|3,000|6,000|1,000|

Each variant begins with exactly the same 3,000 serialized records. Shared data are a control. Only TQP and CCP are the proposed contributions.

- Standard resamples an alternate value for the same donor parent, preserving the relevant timeline, then independently shuffles and remaps the IDs. This avoids exact repeats even after order normalization. The additional variation in distractor text and order is a residual control difference.
- Paraphrase moves the time phrase to the front without changing the evidence or memories. This is a narrow syntactic control.
- TQP changes the query time while preserving all memories. CCP keeps the query constant and exchanges temporal slots, including update starts, or shifts one window across the requested month. All candidate identities stay aligned within each counterfactual pair. Both sides are rescored and unchanged gold sets are rejected. Shared and transformed members carry the same pair ID.

|Technique|1 → 1|2 → 2|1 → 0|0 → 1|Changed sets|
|---|---:|---:|---:|---:|---:|
|TQP|796|254|226|224|1,500|
|CCP|786|264|224|226|1,500|

The two-positive transitions retain one overlapping slot and change the other. Empty transitions use closed or expiration scenarios. The builder does not claim every possible transition type.

## Fair comparison

|Measure|Standard|Paraphrase|CT-SFT|
|---|---:|---:|---:|
|Primary parents|3,000|3,000|3,000|
|Distinct source rows including donors|5,223|5,223|5,223|
|Calendar / day|3,000 / 3,000|3,000 / 3,000|3,000 / 3,000|
|Zero / one / two positives|900 / 4,064 / 1,036|900 / 4,064 / 1,036|900 / 4,064 / 1,036|
|Mean candidates|4.8293|4.8293|4.8293|
|Hard negatives / all negatives|16,840 / 22,840|16,840 / 22,840|16,840 / 22,840|
|Mean relative gold position|0.4986|0.4939|0.5001|
|At an endpoint|1,672|1,672|1,676|
|Over 12 months from closest edge|1,866|1,866|1,883|
|Mean edge distance in months|9.642|9.642|9.697|
|Mean serialized candidate tokens|221.778|221.776|221.776|
|Non-padded full chat tokens|2,128,158|2,128,148|2,128,148|
|Completion and template suffix tokens|68,344|68,344|68,344|

Maximum difference is 10 unpadded tokens per epoch, about 0.00047%. The maximum sequence is 638 tokens. No example exceeds the proposed 2,048. The measurements use the pinned official Qwen tokenizer with thinking disabled. Actual padding, optimizer updates, masking and throughput require subsequent training-stage checks. No record was removed to improve the comparison.

Hard negatives are same-entity and same-relation inactive or superseded candidates. The pooled share is 73.73%. The per-sample average differs slightly (68.904% for both controls and 68.889% for CT-SFT) because the denominator varies. The protocol preference of one to three when suitable is not a hard cap. Some rows have four to seven. Position averages the neutral slot midpoints divided by pool size, conditional on nonempty targets. Edge distance uses source-clock months to the closest explicit gold endpoint, or the closest relevant fact endpoint for empty rows. It does not count a superseding start as an implicit end. No generated row lies over 60 months from its nearest measured edge, so the extreme tail from the pilot remains a limitation.

## Validation and safeguards

Original validation contains 5,509 accepted L2 rows. Challenge validation has 500 base rows and 500 changed counterparts, with 150 empty and 172 multi-positive rows. It shares the underlying validation population with original evaluation. Do not interpret these as independent datasets. Use the earliest checkpoint maximizing 0.5 × original EM + 0.5 × challenge EM. Score all 1,000 challenge rows. Report both-members-correct pair accuracy separately by technique. The manifests and SHA-256 locks are in outputs/results/phase2_*_validation_manifest.json and phase2_provenance.json. Never retune on test or external cases.

The build checks 13,000 distinct constructed rows before shared copies. Automated replay of the 18,000 training rows and 1,000 challenge rows used only displayed text and query for label reconstruction. It found 19,000 matching sets and one active semantic distractor per input. It is a deterministic grammar check that shares the template inventory, not independent human confirmation. Parent and source-group intersections across training and validation are empty, including donors. Common prefix duplication across methods and counterfactual pairing are intentional. There are no duplicate public inputs within a variant even ignoring memory order. Semantic equivalence beyond these checks is not excluded.

The training source group count including donors is 2,435. Challenge uses 476 groups. Distinct parent IDs may share source groups. Templates, one foreign entity per row, only two positive cardinalities and regular synthetic windows can give shortcuts. In particular, a minority-entity heuristic could assist relevance filtering. The challenge evaluates a controlled distribution shift, not independent natural memory retrieval. Avoid feeding files in contiguous common-then-additional order when training is later authorized. Use the same seeded sampling policy across variants.

## Phase 2 review outcome

The project owner reported 150/150 valid counterfactual pairs and 500/500 matching evidence sets. The worksheet contains 75 TQP and 75 CCP pairs. Its 100 training pairs each include four inputs (base, counterfactual, standard and paraphrase). Its 50 validation pairs each include two inputs. The paraphrase inherits the base target. Automated replay of the displayed inputs also matched all 500 targets and verified the changed sets and pair invariants. These results apply to the review sample only.

The original worksheet retains pending statuses and blank reviewer fields. The team result is documented in aggregate only. No item decisions were inferred.

### Original review procedure

Open outputs/results/phase2_human_review.csv on a copy. It contains 100 train pairs and 50 validation pairs, stratified by base category and technique. Hide all gold columns first. Reconstruct both sets from the visible inputs. Check inclusive dates, historical updates, expiry, simultaneous assignments, the foreign fact, true absence and source plausibility. Compare standard and paraphrase controls where present. Verify that TQP keeps context and CCP keeps query and factual identity. Reveal labels only after independent selection. Record actual decisions, notes and adjudication for uncertain examples. Keep the source review separate. No augmented acceptance threshold was previously specified. Resolve systematic defects before approval and version any changed exports.

## Reproduction

See README and notebooks/04_data_augmentation.ipynb. Smoke runs cover 60 train and 60 validation pairs. The full build rechecks file locks on repeat. Integration tests require the generated files. The handoff includes the frozen configuration, dataset hashes, comparison tables, public replay and figures. No training or Phase 3 implementation is included.
