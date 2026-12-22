# Evidence review · Phase 1.1

Use outputs/results/evidence_mapping_random_audit.csv for acceptance. A simple random sample without replacement uses Python Random(42) on successful train rows followed by successful validation rows in source order. The population has 21,483 records. The draw contains 77 train and 23 validation records. The CSV is displayed in source order. Keep every original sample ID.

1. Copy the CSV for review. Hide parsed_facts, mapped_gold and mapping_explanation on the first pass. Read the original question, identify the entity, relation and month, then derive the full expected set from original_facts and the shuffled candidates.
2. Check both endpoints inclusively at month precision. Do not use the raw day to resolve ties. Flag reversed, missing or uncertain endpoints. Check for overlapping assignments, duplicate values, wrong relation or entity, and genuine ambiguity.
3. Map every supported value to a neutral candidate ID. Compare values with original_answers. Reveal the automated result. Check false inclusions, missing evidence and identity errors separately.
4. Set reviewer_decision to correct, incorrect, ambiguous or uncertain. In reviewer_notes record initials, review date, expected IDs and the reason. Set review_status to reviewed only after direct inspection. Have a second reviewer adjudicate uncertain rows. Preserve dissent and the original file.
5. Count only confirmed correct decisions. Require at least 98 of the original 100 plus no serious systematic defect. Do not replace disputed rows. Stop and investigate recurrent defects even if the count passes. This gate does not certify 98% population accuracy.

Automatic validation checks constraints. Automated replay checks consistency with code. Only human review can supply the decisions above. Use the older targeted audit separately to diagnose failures and exclusion decisions. Never pool it with the random sample to estimate correctness.
