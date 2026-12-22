# Phase 1.2 handoff · verified Colab pilot

**GPU pilot verified. Human review confirmed by the project owner. Phase 2 awaits separate approval.** No augmentation, training or test performance evaluation was performed.

## Evidence chain

The supplied archive, executed 20-cell notebook and Python script are preserved under outputs/logs/colab_v11. They are evidence and were not executed as an installation procedure. The archive contains the manifest, main configuration, predictions, metrics, error tags and smoke configuration. The notebook shows a failed initial smoke, text-only environment correction, successful three-example smoke and completed main run. The smoke archive contains no prediction file.

The ZIP passed CRC and extracted file comparisons. The frozen dataset, manifest and configuration respectively have SHA-256 values

- 5bf23d7cb7348086e092347cfffcebdfe5725786bd17a8b8d2e918b9ab5901cd
- b8a292db0910e774c335171456e829947babb1368ac00a51058c815273ff6eb7
- ee6acb3a2c76757f071caecf5e68f47f9a30f710fa120ea7c2036628b17948e8

The main run hash equals the configuration digest and appears on all 500 ordered, unique rows. The five recorded source hashes match after synchronizing src/gpu.py to the supplied single-line patch. Only the experiment identifier differs in the smoke configuration. Local tokenizer files match their locked hashes. Both revisions are 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. The original GPU logs identify the model revision. No weights or original batched tensors are in the archive, so this is artifact verification rather than a second generation run.

The verifier reconstructs 125 batches, checks the official template and system string, non-thinking flag, left masks and lengths. Each recorded prompt length agrees. The generator slices at padded width, not individual non-pad length. Greedy single-beam decoding reserves 96 of 3,072 tokens. Maximum prompt 2,825 and maximum recorded total 2,921 fit. Raw strings are decoded with special tokens skipped. The run did not capture exact token IDs or stop reasons. Two incomplete arrays reached the cap. Sample scores, original error tags and all aggregate metrics reconcile within floating-point tolerance. See [analysis](PHASE1_2_ERROR_ANALYSIS.md).

## Runtime and compatibility

The first notebook environment printed torch 2.14.1+cu130 before installation. The actual experiment recorded Python 3.13.18, torch 2.7.1+cu126, CUDA 12.6, NumPy 1.26.4, pandas 2.2.3, Transformers 4.56.2 and Hub 0.34.4. Treat these as reported versions, not a clean install lock. In particular, availability of NumPy 1.26.4 wheels on Python 3.13 was not verified. A Python 3.11 environment is suggested for reproduction while keeping core pins. The exact Accelerate version was not recorded.

Tesla T4 capability 7.5, reported 14.56 GiB. The default BF16 probe returned true including emulation and the native probe returned false. The archived run correctly used FP16. The Colab notebook removed torchvision, torchaudio, gradio, gradio-client and diffusers after package conflicts. Its initial smoke failed in optional TensorFlow/NumPy imports. USE_TF=0, USE_TORCH=1 and USE_FLAX=0 preceded the successful subprocess. src.colab applies them before importing GPU code. Use an isolated environment instead of uninstalling unrelated packages globally.

Batch size four, one smoke batch excluded, 212.0444 seconds summed inference, 424.09 ms amortized per row, 5,385,457,152 peak allocated CUDA bytes (5.02 GiB). The timer includes tokenization and decoding and excludes loading, checkpoint writes and scoring. This is not elapsed notebook time or reserved GPU memory.

## Reproduction and gate

Run python -m src.zero_analysis, then notebook 03 and python -m pytest tests/ -v from the root. Use the same local private artifacts described in README. The new notebook replays archived CPU and GPU predictions and does not launch a model. 51 tests passed with 14 deprecation warnings. Source regression tests include the native dtype branch, backend flags and truncated-array handling. CPU replay and predicted sets agree with the original. A separate GPU rerun is optional for unchanged settings.

Read [review guide](EVIDENCE_MAPPING_REVIEW_GUIDE.md). Reviewers should separately examine long interior misses, ambiguous overlaps, the two capped arrays and any suspected annotation errors. Do not substitute these targeted checks for the original random sample. Require at least 98/100 confirmed correct, investigate systematic defects, lock the challenge protocol and obtain explicit approval before proceeding.


## Review status update

The project owner reported that independent human review matched 100 of 100 randomly sampled records across 889 temporal facts. Reviewers found zero mapping errors. This meets the 98/100 acceptance target for the reviewed sample. It does not establish perfect accuracy across all processed records.

The local audit contains 100 distinct sample IDs and 889 original fact lines, matching the counts of parsed facts and candidate memories. The reported decisions are recorded here in aggregate. The original CSV remains the pre-review worksheet with pending row statuses. No labels were changed. Challenge protocol lock and separate approval remain outstanding before Phase 2.
