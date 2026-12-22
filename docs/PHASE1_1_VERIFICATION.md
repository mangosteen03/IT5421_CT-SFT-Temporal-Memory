# Phase 1.1 verification

**PARTIALLY COMPLETE — MULTIPLE BLOCKERS. NO-GO for Phase 2.**

The original 29 tests passed before edits. After changes 42 tests passed, zero failed and zero skipped. Notebook 01 has 12 analytical sections, 02 has 12 and 03 has 15. All 42 executable cells completed on CPU, including a CUDA availability check. Six notebooks passed structural validation. The final three have 14, 15 and 18 planned sections with no implementation.

Replaying the fixed pilot reproduced all 2,500 earlier selections and scores. Original EM was 14.8% random, 16.4% recency, 15.0% BM25, 30.8% hybrid and 61.2% filtered rules. The post-hoc temporal-only extension reached 100% EM and F1 with no fallback. First, last and third position EM were 14.0%, 14.4% and 18.6%. There is no evidence here for treating position alone as a reliable shortcut.

All 21,483 accepted train and validation examples were solved by visible interval matching. The acceptance gate aligns active values with source QA answers and requires homogeneous candidates. This explains the perfect result without showing direct label access. Review the [implementation audit](../outputs/results/implementation_audit.md) for source-level reasoning, corrections and limitations. Temporal selection is feasible. Original EM alone is a weak test of counterfactual sensitivity.

The pilot prompt spans 221 to 2,825 tokens. A 3,072-token budget fits all inputs and 96 generated tokens. CUDA generation was not run. Model headroom and GPU peak memory remain unknown. No external model evaluation or training occurred.

Before Phase 2, complete the independent random review, resolve systemic defects, obtain the frozen 500-row GPU pilot and adopt explicit challenge rules with user approval. Preserve original test. Focus on boundary changes, paired counterfactuals and lifecycle transfer. No claims of CT-SFT superiority are supported.
