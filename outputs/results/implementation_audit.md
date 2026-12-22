# Implementation audit · Phase 1.1

## Scope and identity

The pre-edit snapshot is outputs/logs/phase1/original.tgz. Its sibling hashes file covers processed JSONL, provenance, results, prediction files and original notebooks. The project is untracked under the home Git root. No parent repository changes were requested. Use a separate directory outside that root for a future independent repository. Copy reviewed source and manifests with ignore rules before initializing Git there.

## Where labels come from

src/inspection.py raw streams the official JSON Lines. src/preprocessing.py mapping anchors question stems and each fact to one entity and one relation. Both endpoints must parse, be ordered and contain the query month inclusively for a positive slot. It uses the QA answer set as an exact acceptance gate. Missing answers, extra active slots and repeated active values prevent acceptance. prepare retains every line of an accepted context, including negatives. The gate selects records using supervision but does not select individual candidates by answer. Missing endpoints are rejected. Accepted L2 cannot measure genuine empty answers.

src/validation.py normalize and visible separate shuffled identities from labels. external reconstructs the four-list union and uses only public day fields and text. src/verification.py verify checks raw-to-processed alignment including skipped rows, inverse IDs, original order reconstruction, serialized source IDs, public keys and invariance to hidden label mutation. All 466 external cases were rejoined. The ID check uses the actual external IDs and L2 sample ID. L2 line numbers are not searched as substrings because dates and neutral IDs contain digits. Template checks and masked question intersections cannot establish semantic uniqueness. Scope excludes future training pipelines.

## Why interval EM reaches one

src/pilot.py diagnostic passes visible(x) to src/baselines.py temporal. The latter extracts dates independently using the shared MONTH regex and month conversion. It does not call mapping or read answer slots. The extended predict branch bypasses rank. Scoring in record happens after selection. No direct label access was found. Nevertheless, accepting only homogeneous relation templates whose active slots exactly match the answer set makes temporal overlap sufficient by construction. A shared calendar bug could survive both checks. Perfect agreement is a consistency result subject to selection bias, not independent label validation or general reasoning evidence. Position controls use only ID lists. Their differences are descriptive.

## Filter replay

src/baselines.py bm25_scores uses per-case positive IDF, ASCII alphanumerics and individual Han characters. Query wording can differ from fact wording and common entity terms have low IDF. Accented Latin characters can fragment. Every missed gold still shares at least one token. Among gold items the mean document lengths were 15.87 missed versus 15.78 retained. These associations do not identify a causal wording or length effect. No query rewrite or grid search was performed.

src/verification.py failures recomputes scores and verifies the retained set against replayed predictions. Every original prediction field except latency was compared. Threshold failures are assigned first, then rank beyond three among survivors. Of 215 lost evidence items, 195 failed the threshold and 20 exceeded top-k. Across 194 affected cases, 178 had threshold loss, 19 rank loss and three both. Five cases had more than three positives. All 194 rule errors were shortlist omissions. No additional parser or interval failure was observed on the accepted pilot. Ambiguity was excluded upstream. The same evidence does not explain general model reasoning errors.

## Corrections and residual risk

Calendar conversion previously rebuilt localized month abbreviations per call. A fixed English table matches the anchored grammar and removes locale dependence. Empty BM25 input now returns no scores. Reversed query or fact intervals trigger conservative fallback. Strict JSON rejects nonstandard numeric constants. The old generation path overwrote its stream and had no compatibility check. src/gpu.py now saves ordered prefixes atomically, rejects incompatible configurations and verifies reloaded scores. No old GPU predictions existed. The public tokenization and suffix slicing tests run on CPU. CUDA generation, memory behavior and device-level determinism remain unverified.

The original predictions and labels were unchanged. Runtime differences are expected. See tests/test_verification.py, leakage_audit_v11.json, candidate_difficulty_analysis.json and bm25_failure_analysis.csv. Reproduce with notebooks 01 through 03 in order. No test-set performance or external tuning was performed.
