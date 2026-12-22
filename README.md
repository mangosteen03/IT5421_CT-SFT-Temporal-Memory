# Beyond Recency

Counterfactual Temporal Fine-Tuning of Small Language Models for Memory Conflict Resolution · IT5421

Can a small model select every supplied memory valid at query time, even when the newest record is misleading? CT-SFT proposes paired changes to query time (TQP) and temporal context (CCP) with recomputed evidence targets. This project evaluates candidate-conditioned selection. Retrieval is outside scope.

## Completed experiments

This IT5421 course project evaluates Qwen3-1.7B with a supplied candidate pool. We trained Standard SFT and CT-SFT independently with QLoRA for two epochs each using seed 42. The two runs shared 3,000 examples and received 3,000 matched additions each. The CT additions comprise 1,500 temporal query perturbations (TQP) and 1,500 counterfactual context perturbations (CCP).

We selected [Standard step 750](outputs/phase3/ct-sft-phase3/standard/selected.json) and [CT step 375](outputs/phase3/ct-sft-phase3/ct/selected.json) by equally weighting original and challenge validation EM. The [training records](outputs/phase3/ct-sft-phase3/) include both epoch summaries, step logs and the environment. Paraphrase data and a configuration exist. Paraphrase training, component ablations, additional seeds and full L2 model evaluation were **not run**.

### Final model results

Scores are percentages. Exact match (EM) compares the complete evidence set. F1 is a sample macro average. The [audit report](docs/PHASE_4_FINAL_AUDIT_REPORT.md) documents the raw prediction checks, paired analysis and limitations.

| Test scope | Model | EM | F1 |
|---|---|---:|---:|
| L2 fixed subset | [Zero-shot NF4](outputs/phase4/ct-sft-phase4/tempreason/zero_shot/1000/metrics.json) | 0.00 | 0.01 |
| L2 fixed subset | [Standard SFT](outputs/phase4/ct-sft-phase4/tempreason/standard/1000/metrics.json) | 85.60 | 91.51 |
| L2 fixed subset | [CT-SFT](outputs/phase4/ct-sft-phase4/tempreason/ct/1000/metrics.json) | 88.20 | 92.12 |
| ValidMem v1.1 full | [Zero-shot NF4](outputs/phase4/ct-sft-phase4/validmem/zero_shot/466/metrics.json) | 0.00 | 0.00 |
| ValidMem v1.1 full | [Standard SFT](outputs/phase4/ct-sft-phase4/validmem/standard/466/metrics.json) | 37.98 | 59.08 |
| ValidMem v1.1 full | [CT-SFT](outputs/phase4/ct-sft-phase4/validmem/ct/466/metrics.json) | 38.84 | 53.11 |

- **Scope.** All three models saw the same first 1,000 IDs of a seed-42 permutation of 5,384 mapped L2 test examples from 5,397 raw records. The 500-row milestone is nested. All 466 ValidMem cases were evaluated.
- **In-domain trade-off.** CT improved L2 EM by 2.60 percentage points (paired bootstrap 95% CI +0.50 to +4.70, exact McNemar p = 0.0221). Single-evidence EM rose from 89.49% to 93.69%, while multi-evidence EM fell from 62.50% to 55.56%. This comparison covers one training seed.
- **External transfer.** CT gained four exact matches on ValidMem (p = 0.7202) and lost 5.97 points of F1. Neither model reliably abstained. There is insufficient evidence for better external generalization.
- **Output format.** Markdown fences triggered strict JSON failures in 99.70% of L2 and 99.36% of ValidMem zero-shot outputs. Strict EM reflects interface compliance as well as selection. The historical FP16 pilot used validation data. The cause of the formatting shift remains unresolved.
- **Template bias.** Both methods scored 99.9–100% on synthetic Challenge Validation. It shares generator structure with training and sources with Original Validation. It measures consistency for checkpoint selection. It cannot independently establish transfer.
- **Heuristics.** The [CPU summary](outputs/phase4_local/cpu_summary.json) covers all 5,384 mapped L2 rows and all ValidMem cases. Temporal-only scored 100% EM on mapped L2. Recency scored 48.93% on ValidMem, ahead of both adapters.

### Experiment records

The two executed notebooks preserve their original outputs. Phase 3 records the dependency failure and recovery. Some cells retain output without a saved execution count. The [Phase 3 preparation report](docs/PHASE_3_PREPARATION_REPORT.md) documents the earlier local checks. Use the [experiment lock](outputs/phase3/ct-sft-phase3/locked.json) and the records below for completed training.

| Run | Training loss | Epoch 1 | Epoch 2 |
|---|---|---|---|
| Standard | [750 updates](outputs/phase3/ct-sft-phase3/standard/training_log.json) | [375](outputs/phase3/ct-sft-phase3/standard/validation-375/summary.json) | [750](outputs/phase3/ct-sft-phase3/standard/validation-750/summary.json) |
| CT | [750 updates](outputs/phase3/ct-sft-phase3/ct/training_log.json) | [375](outputs/phase3/ct-sft-phase3/ct/validation-375/summary.json) | [750](outputs/phase3/ct-sft-phase3/ct/validation-750/summary.json) |

See the [Phase 4 execution lock](outputs/phase4/ct-sft-phase4/execution_lock.json), [paired statistics](outputs/phase4_audit/results.txt) and [final audit](docs/PHASE_4_FINAL_AUDIT_REPORT.md). Each final metrics file linked above has a sibling predictions.jsonl. These six scored exports contain sample identifiers, neutral candidate IDs, model responses, timing and scores. They omit the original questions and candidate texts. The L2 500-row intermediate predictions remain local.

Dataset attribution and adaptations follow the pinned [dataset provenance](data/dataset_info.json). L2 evidence mappings and derived dataset records use [TempReason](https://huggingface.co/datasets/tonytan48/TempReason), *Towards Benchmarking and Improving the Temporal Reasoning Capability of Large Language Models*, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). External labels were remapped from [ValidMem v1.1](https://huggingface.co/datasets/Zhou11Alex/ValidMem), *Validity Is Not Visibility: A Lifecycle FSM for Agent Memory*, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project shuffles candidate order and replaces source IDs with per-case neutral IDs.

### Review and reproduction

Start with the [protocol](docs/EXPERIMENT_PROTOCOL.md), [training preflight](notebooks/05_fine_tuning.ipynb), [CPU evaluation](notebooks/06_evaluation.ipynb), [executed training notebook](outputs/phase3/Colab_Phase3_T4.ipynb), [executed evaluation notebook](outputs/phase4/Colab_Phase4_Evaluation.ipynb) and [audit evidence](outputs/phase4_audit/). Earlier reports and notebook outputs describe the state at execution time. The Phase 3 preparation report predates training and notebook 06 predates GPU results. The linked metrics and final audit are authoritative for the completed runs.

The Git review snapshot includes source, tests, configurations, manifests, provenance, notebooks, figures and summary metrics. It excludes original datasets, weights, batch caches, intermediate and CPU prediction files, private review worksheets and ZIPs. Some archive links in the historical documents therefore resolve only on the original workstation. Use a separate workspace for regeneration. Do not overwrite the audited runs.

For a source-only CPU check after installing requirements.txt, run the following from the project root.

```bash
python -m pytest -q tests/test_metrics.py tests/test_zero_analysis.py
```

The full suite requires the local pinned tokenizer, processed fixtures and frozen Phase 2 exports. With these restored, run `python -m pytest tests -q`. The audit scripts additionally require the full Phase 3 tree at `outputs/phase3/ct-sft-phase3/`, Phase 4 ZIP and extracted batches under `outputs/phase4/`, the upload ZIP under `outputs/phase4_local/`, and archived pilot predictions. See the audit for replay commands.

For GPU replication see the [Phase 3 notebook](notebooks/Colab_Phase3_T4.ipynb), [Phase 4 notebook](notebooks/Colab_Phase4_Evaluation.ipynb) and [runbook](docs/PHASE_4_RUNBOOK.md). Obtain the original private packages and selected adapters from the team. The Phase 4 notebook verifies the exact upload ZIP. Use the dedicated Colab requirements for each phase. The successful CUDA 13 runs used bitsandbytes 0.51.0 after the original Phase 3 package failed with 0.47.0. Check the archived environment before resuming.

## Phase 2 · matched data

See [Phase 2 report](docs/PHASE_2_REPORT.md), [frozen configuration](configs/phase2.yaml) and [executed notebook](notebooks/04_data_augmentation.ipynb). The shared pool has 3,000 synthetic scenarios derived from train. Each variant has 6,000 rows. Challenge validation has 500 paired scenarios. The team confirmed augmented human review completion. Independent automated checks found 150/150 valid pairs and 500/500 matching evidence sets.

Use the existing Python 3.11 environment from the repository root. Required inputs are the processed L2 train and validation files, the original pilot manifest, the source review worksheet and the pinned local tokenizer. No test or external dataset is required by the Phase 2 builder.

```bash
source .venv/bin/activate
python -m src.phase2
python -c 'from src.phase2 import full; full()'
python -m src.phase2_audit
python -m pytest tests/ -v
python -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=7200 notebooks/04_data_augmentation.ipynb
```

The module invocation is a smoke test only. The second command generates the full export after smoke success. Notebook 04 also builds if no provenance file exists. Set PHASE2_REBUILD=1 to repeat the full construction in the original environment. Existing locks reject drift including runtime metadata. Preserve the local data and review worksheet outside Git. The new integration tests require the frozen Phase 2 exports. Use a separate versioned workspace for future protocol changes.

## Reproduce Phase 1

Run from this directory with Python 3.11 and curl. Use a clean virtual environment. The initial download requires Internet access.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m src.download
python -m src.tokenizer
python -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=7200 notebooks/01_data_inspection.ipynb
python -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=7200 notebooks/02_data_preparation.ipynb
python -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=7200 notebooks/03_pilot_experiment.ipynb
```

The first two notebooks create processed fixtures for integration tests. Notebook 03 now verifies the completed historical pilot offline. It requires the private Colab archive, the original CPU prediction files and the pinned tokenizer. They are present in the working directory and intentionally excluded from Git. A source-only checkout cannot reproduce this historical comparison without these inputs. To restore the CPU files from the Phase 1.1 snapshot use the original project transfer including outputs/predictions. Keep the GPU archive and script in outputs/logs/colab_v11 and extract only the two pilot_v11 prediction directories into outputs/predictions. Never overwrite an existing run.

## Phase 1.2 · completed zero-shot pilot

Read the [error analysis](docs/PHASE1_2_ERROR_ANALYSIS.md), [handoff](docs/PHASE1_2_HANDOFF.md) and [human review guide](docs/EVIDENCE_MAPPING_REVIEW_GUIDE.md). Verified 132/500 exact sets and 368 failures. Ground truth is unchanged. Independent human review matched 100/100 sampled records across 889 temporal facts, with zero mapping errors reported by the project owner. The sample meets the 98/100 acceptance target. The subsequent training results appear above.

```bash
python -m src.zero_analysis
python -m jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=7200 notebooks/03_pilot_experiment.ipynb
python -m pytest tests/ -v
```

Inspect outputs/results/zero_shot_recomputed.csv, pilot_comparison_v12.csv, zero_shot_audit.csv, zero_shot_errors.csv, zero_shot_strata.csv and phase12_verification.json. The original results remain under outputs/predictions/pilot_v11. The two error CSVs have different purposes. Original errors.csv contains overlapping tags. zero_shot_errors.csv has one exclusive class per failed sample.

## Layout and evidence

- data contains pinned provenance, unmodified raw tables and normalized JSONL. Raw data and weights are ignored by Git.
- notebooks 01–03 orchestrate inspection, preparation and pilot. 04 constructs and audits Phase 2 datasets. 05 verifies training preparation. 06 presents CPU results and can read a separately restored GPU export.
- src contains parsers, validation, prompts, selectors and metrics. configs contains the fixed pilot and training and evaluation settings. tests covers preprocessing, leakage and metrics.
- outputs contains figures, per-sample predictions, logs and results. Start with [pilot metrics](outputs/results/pilot_metrics.csv), [coverage](outputs/results/mapping_statistics.json) and [protocol](docs/EXPERIMENT_PROTOCOL.md). Check the manifest before comparing runs.
- docs contains the original proposal and [data dictionary](docs/DATA_DICTIONARY.md). models/adapters is reserved.

Report sample-macro set EM, precision, recall, F1, invalid outputs, conditional abstention, latency and coverage. Seed 42. Mapping coverage measures automatic agreement only. See the Phase 1.2 handoff for review status. The pilot has no empty targets. Phase 2 construction has run. See the final audit for completed GPU runs.

## Sources

[TempReason paper](https://aclanthology.org/2023.acl-long.828/) · [L2 data, CC BY-SA 3.0](https://huggingface.co/datasets/tonytan48/TempReason) · [ValidMem v1.1, CC BY 4.0](https://huggingface.co/datasets/Zhou11Alex/ValidMem) · [MemFSM](https://github.com/zhoushuo119-creator/MemFSM) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)

## Optional CUDA replication

The historical run is complete. Preserve pilot_v11 and use a fresh identifier. For Colab or Kaggle copy src, configs/pilot.yaml, requirements-colab.txt, data/processed/pilot_validation.jsonl and outputs/results/pilot_sample_manifest.json privately to a writable workspace. From the project root in a clean Python 3.11 CUDA environment run

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1+cu126
python -m pip install -r requirements-colab.txt
python -m pip check
RUN_ID=replica_01 BATCH=4 SMOKE_ONLY=1 python -m src.colab
RUN_ID=replica_01 BATCH=4 python -m src.colab
```

The proposed inference requirements exclude training, audio, vision, TensorFlow and Flax packages. Matplotlib is needed by existing imported helpers. Accelerate supports device_map. This smaller environment has not been installed on a fresh T4 here. Keep the run directory with its configuration and JSONL to resume using the identical command. Hardware, source, batch or precision changes require a new run ID. For OOM try a smaller batch in a separate run. The original Colab environment and its initial dependency failures are documented in the handoff.
