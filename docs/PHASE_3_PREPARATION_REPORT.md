# Phase 3 preparation

**READY FOR GPU SMOKE TEST** · CUDA unavailable locally · GPU smoke NOT RUN · main training NOT RUN

## Evidence and scope

The team confirmed completion of augmented human review. Its independent automated check reported 150/150 valid pairs and 500/500 matching evidence labels. These are aggregate results. No reviewer names, item decisions or signatures were inferred. The Phase 2 public replay passed. All files in the preflight preservation inventory retained their SHA-256 values. No test or ValidMem inputs entered this workflow.

The offline check matched Qwen/Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` across the pilot, Phase 2 and training configurations. It verified local tokenizer hashes and special tokens. The GPU loader must still confirm the downloaded model commit and 4-bit state.

| Training file | Rows | Sequence tokens | Supervised tokens | Maximum |
|---|---:|---:|---:|---:|
| Standard | 6,000 | 2,122,158 | 62,344 | 637 |
| CT | 6,000 | 2,122,148 | 62,344 | 637 |
| Paraphrase | 6,000 | 2,122,148 | 62,344 | 637 |

All training hashes, ordered manifests, schema, public input checks, JSON targets and token boundaries passed. All 3,000 CT pairs and 500 challenge pairs changed evidence sets. The shared evaluation prompt uses only query and public candidate IDs and text. Non-thinking Qwen chat prefixes, including empty thinking tags, and right padding receive label -100. JSON and one EOS are supervised. Removing the template newline after EOS accounts for the one-token difference from the Phase 2 maximum. Overflow stops training. No completion was truncated.

## Latest Non-future Relevant

Match the visible question stem to the L2 relation template and the exact entity in the candidate sentence. Among matching starts at or before the query choose the greatest, retaining the first displayed candidate on ties. Return an empty set if none qualify. This single-answer rule ignores end dates and can miss simultaneous answers. No augmentation or configuration changed in response.

| Validation | Correct | EM | F1 | Longest prompt |
|---|---:|---:|---:|---:|
| Original | 4,475 / 5,509 | 81.23% | 91.55% | 2,825 |
| Challenge | 727 / 1,000 | 72.70% | 84.17% | 568 |

Both splits had full parser coverage. These are heuristic diagnostics only. The longest original prompt exceeds the training cap. Generation uses left padding and checks the model context limit separately.

## Engineering decisions

The three YAMLs differ only by variant. Single-device SFT uses standard causal cross-entropy weighted by supervised tokens across microbatches. Use NF4 double quantization, FP16 on T4, native BF16 when available, gradient checkpointing and all-linear LoRA (rank 16, alpha 32, dropout 0.05). The loader requires all 196 expected Qwen projections and checks that only adapter weights train. Actual coverage, trainable counts and peak memory remain unmeasured.

Seed 42 with epoch offsets controls shuffling. Two examples × eight accumulation steps give 16 examples per update, 375 updates per epoch and 750 total. Paged AdamW 8-bit uses 2e-4, zero weight decay, cosine decay, 38 warmup updates and gradient clipping at 1.0. Save every 75 updates. These implementation choices are shared across methods. No method-specific tuning or ablation.

Evaluate steps 375 and 750 by greedy generation with one beam, batch four and at most 96 new tokens. Score generated JSON on both complete frozen manifests. Maximize S_val = 0.5 × EM_original + 0.5 × EM_challenge, keeping the earlier checkpoint on ties. Preserve invalid outputs in the denominator. Cached batches are checked against run identity, ordered IDs and raw prediction digests.

## Local verification

Run `python -m pytest tests/ -q` and `python -m src.training verify` from the repository root. The suite passed 94 tests with 14 warnings. Notebook 05 executed all 15 sections. The Colab notebook passed structural and Python syntax checks. A clean extraction of the upload ZIP passed offline verification with the local environment. The CUDA guard returned NOT RUN. Local checkpoint fixtures cannot establish bitsandbytes state restoration, CUDA kernel compatibility or T4 memory feasibility.

See [full hashes and counts](../outputs/results/phase3_preflight.json), [test log](../outputs/logs/phase3/tests.log), [original predictions](../outputs/predictions/latest_nonfuture_original.jsonl) and [challenge predictions](../outputs/predictions/latest_nonfuture_challenge.jsonl).

## T4 smoke runbook

1. Open [Colab_Phase3_T4.ipynb](../notebooks/Colab_Phase3_T4.ipynb) in Colab. Choose one T4. Run sections 1–4. Upload [the project ZIP](../outputs/logs/phase3/ct-sft-phase3-colab.zip) when prompted. Drive is optional but recommended. Without it, runtime deletion loses local checkpoints. Model weights download separately to the runtime cache.
2. Keep the runtime Torch and NumPy versions. Inspect the library imports, GPU capability and native BF16 result. Stop on installation or compatibility failures. Verify all inputs before smoke. The equivalent CLI is `python -m src.training smoke --root outputs/phase3`.
3. Smoke isolates 32 long Standard examples and disables warmup to exercise two nonzero optimizer updates. Check finite losses, gradients, actual weight changes, peak bytes, module coverage and trainable count. Step two must resume from step one. A fresh inference load generates five examples per split. At least one valid output per split is required. Inspect all raw outputs and invalid rates. These ten examples cannot establish full evaluation memory requirements or model quality.
4. Require `smoke/passed.json` and human confirmation. Skip section 5 during preparation. Use section 6 with EXPORT set to smoke and DOWNLOAD enabled to retrieve the archive. A changed stack or configuration requires a new root and fresh smoke. Never reuse the smoke adapter for training.

## After explicit approval only

Run section 5 separately for each row, setting CONFIRM_SMOKE to True only after confirmation. Keep the same root and environment. The first main launch locks the shared specification. Each new variant starts independently from the same pinned base. Earlier variants must have a matching selection record.

| Order | VARIANT | Equivalent CLI using the default local root |
|---|---|---|
| 1 | standard | `python -m src.training main --variant standard --confirm-smoke` |
| 2 | ct | `python -m src.training main --variant ct --confirm-smoke` |
| 3 | paraphrase | `python -m src.training main --variant paraphrase --confirm-smoke` |

After interruption rerun the same command with the same root. Resume restores committed optimizer, scheduler, scaler and RNG state. Work since the last committed step may replay. Validation skips verified batches. Keep the whole root across sessions, including prior variants and the smoke record. Do not mix archives from different runs.

After each run set EXPORT to its variant and DOWNLOAD to True in section 6. Retain the following files.

- Root preflight, locked specification and smoke pass record
- run.json, modules.json and training_log.json
- step-* adapter files, commit hashes, log and state.pt for recovery
- validation-375 and validation-750 with both splits, raw batches, identities, predictions, metrics and summaries
- selected.json and best_adapter containing the adapter configuration and safetensors

No base weights are exported. GPU measurements, generated adapter predictions and selected checkpoints are pending.
