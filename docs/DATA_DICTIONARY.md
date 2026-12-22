# Phase 1 data dictionary

All raw data files are UTF-8 JSON Lines, including the three files with a .json suffix. See outputs/results/dataset_statistics.json for observed types, null counts and day summaries.

## TempReason L2

Each row contains id (string, entity and relation IDs plus index), question (string with a monthly query), date (string, finer annotation), fact_context (newline-delimited string), context (article string), none_context (empty string), text_answers (object whose text field contains a list of strings), and neg_answers (list). Only the question and individual fact lines are visible. Neither the article nor the annotated day determines temporal validity. Source line numbers are zero-based strings in the audit. An empty neutral_gold cell on a failed mapping means unresolved.

## ValidMem v1.1

Cases contain id, query, part, subcategory, domain, language, expected_answer, v1_query, wrong_answers, current_day (integer) and four ID arrays named ground_truth, superseded_decoys, expired_decoys and irrelevant_decoys. Memories have string mem_id, description, domain, type, language, integer created_day and days_old_at_current, nullable integer expires_day and nullable string expires_at_raw, supersedes, superseded_by, conflict_entity and conflict_attribute. Use normalized expiry only. Null means no explicit expiry. Day offsets share the case clock.

## Normalized JSONL

- sample_id, source, split, group_id, scenario_type, time_format and augmentation_type are provenance strings. pair_id is null for originals. Group is entity and relation for L2 or the case ID externally.
- query is a string. reference_time is null for L2 and an integer for ValidMem. memories is a list of objects with neutral string id, text and time_metadata object.
- The public view is reconstructed from query, optional current_day, memories with id and text plus created_day and expires_day if provided. Text is the original fact or description. No raw identifiers, answers, annotations, class tags or mappings enter this view.
- gold_evidence_ids is a list of neutral strings. The future completion target is a JSON object with this list under selected_memory_ids. gold_answer is a list of strings for L2 or null externally. forward and reverse are internal identity dictionaries. relation (string) and boundary (boolean) are L2 diagnostics only.
- data/dataset_info.json records fixed revisions, URLs, licenses, SHA-256, download times, paths, counts and split roles. Integrity results live separately under outputs/results. Download time is local file creation by curl in UTC.

## Phase 1.1 artifacts

- The targeted audit retains original source-line indices. Random review uses source text and JSON-encoded original_answers, candidates, parsed_facts and mapped_gold. query_month is a month string. review_status begins pending_human_review. Blank decision and notes indicate no review.
- Candidate difficulty counts accepted development rows. Overlap means at least two intersecting inclusive intervals anywhere. A hard negative is a same-template candidate inactive at query month. Active unrelated counts are template-derived and cannot measure latent ambiguity.
- bm25_failure_analysis.csv is one row per candidate. Rank starts at one. Threshold takes precedence over rank. The gold, missed and rule_error fields are retrospective only.
- context_lengths.csv records integer tokens for raw joined facts, chat prompt, template overhead relative to separate message contents, reserved prompt plus 96 and left padding to batch maximum. Actual generated lengths exist only after inference.
- Predictions contain sample_id, method, raw string, predicted_ids, gold_ids, valid flag, error code, EM, precision, recall, F1, invalid flags, nullable abstention metrics, latency_ms, reason and error tags. GPU rows add tokens, completion_tokens including EOS when present, total_tokens, cumulative peak_bytes and run_hash. The configuration sidecar binds the run to source hashes, hardware, versions, model, tokenizer, manifest and decoding policy. Never use predictions as inference input.
