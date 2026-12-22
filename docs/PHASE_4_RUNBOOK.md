# CT-SFT final evaluation on a fresh Colab GPU

Open Colab_Phase4_Evaluation.ipynb and select a single CUDA GPU. Keep the original ZIP and notebook together. Mount the Drive account containing MyDrive/ct-sft-phase3. The notebook reads locked.json and each variant's run.json, selected.json and best_adapter. These must be the audited files. All generated results go under MyDrive/ct-sft-phase4. Use only one writer.

1. Upload ct-sft-phase4.zip. The notebook checks its SHA-256 before extraction.
2. Check the CUDA device and existing packages.
3. Install the pinned text stack in the runtime. Keep installed PyTorch and NumPy. Stop on dependency or CUDA errors. In particular, do not return to bitsandbytes 0.47.0 on CUDA 13.
4. Validate tokenizer hashes, adapters, dataset checksums, ordered manifests, gold sets and context lengths.
5. Download the public base at the pinned revision if absent. Exercise NF4 and greedy generation on validation only.
6. Compare raw text for 16 fixed validation prompts per model. Choose eight only when every model agrees with four, runs faster and stays below 85% of memory. A CUDA OOM at eight selects four. A failure at four stops execution. Keep the resulting execution lock.
7. Run all three models on 466 external cases, then retain the English-only secondary breakdown.
8. Run the first 1,000 L2 examples for each model. Use 500 in an emergency. Increase to 2,000 or 5,384 only if time permits. Decide by throughput and GPU availability. Never decide by scores. For greater interruption protection run 500 across all models first. Prefix boundaries are immutable. Completing the mapped 5,384 covers 99.759% of 5,397 raw records. Never describe a prefix as the full test.
9. Recheck cached batches and regenerate summaries for the largest completed common prefix. Export the entire output directory and save the executed notebook separately. Preserve partial runs for recovery. Metrics coverage refers to the requested scope. full_coverage uses the entire mapped dataset.

## Resume

After a reset, repeat cells 1–6 with the same archive, Drive, software and GPU profile. The committed benchmark lock is reused. Repeat the interrupted cell with the same or larger target. Missing batches are generated. Cached batches must match the run, ID order, count and digest. Do not bypass an identity mismatch or delete any cache. Restore the matching runtime or use a separate new output root for a new experiment without combining results. Incomplete temporary files are ignored. Do not run cells concurrently.

For one model use MODEL = 'ct', 'standard' or 'zero_shot' in cells 7 or 8. Restore 'all' for comparisons. A folder that contains only part of a milestone cannot be reported as complete. If GPU access ends early, preserve the Drive folder directly.

## CLI from the extracted project root

    python -m src.evaluation verify
    python -m src.evaluation technical
    python -m src.evaluation benchmark
    python -m src.evaluation run --dataset validmem --limit 466
    python -m src.evaluation run --dataset tempreason --limit 1000 --model ct
    python -m src.evaluation audit --dataset tempreason --limit 1000 --model ct

Pass --phase3 and --out to every command for custom paths. Optional CPU reproduction uses python -m src.evaluation cpu --out outputs/phase4_local. No base weights, training states or adapters are inside the upload package. No training command is required.
