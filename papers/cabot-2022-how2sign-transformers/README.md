# Cabot Álvarez et al. (2022): Transformers for How2Sign

**Paper ID:** `7f7abc3ef10afabb1a38eb317173ce3c44dd2020`

**Pipeline status:** `complete`
**Numerical agreement:** `does_not_agree`
**Preference level:** 2

**Claim-level assessment (reviewed 2026-10-03):** The run corroborates Table 5’s broad finding that this attempted How2Sign transfer performs much worse than the PHOENIX configuration: test BLEU-4 is 3.24 versus 18.49, while How2Sign auxiliary transcription WER remains 98.74. Table 1’s failure to recover the cited Camgoz recognition result also persists: PHOENIX test WER is 54.00 versus the original recognition-selected 24.49. These conclusions survive the differences from Cabot’s exact scores.

This is evidence about the evaluated configurations. How2Sign WER measures English transcription while PHOENIX WER measures glosses; languages, features and configurations also differ. Domain/vocabulary explanations and the forecast that longer training would close the gap (page 7) remain hypotheses. The claim that three layers/four heads are optimal (Section 5.2, Tables 2–4) was not tested against alternative architectures. One seed and the disclosed data-release assumption limit generalization; no new numerical tolerance is introduced. The GPT-6/Codex recovery-helper agent reviewed these claims and subsequently updated this narrative on 2026-10-02, without additional experiment execution.

This independent attempt completed all twenty Table 5 targets using the cited joint recognition/translation pipeline. None equals the published value at two-decimal precision. PHOENIX used recovered author features; How2Sign used the available author release under a reconstruction assumption declared before scores. Its original splits and native training filter yield 32,914 eligible entries versus the report’s 33,116; four missing training files and the historical-release limitation remain disclosed. No human execution decision is pending.

[Patricia Cabot Álvarez, Xavier Giró Nieto, Laia Tarrés Benet. *Sign Language Translation based on Transformers for the How2Sign Dataset*. UPC Introduction to Research project report, 2022.](https://imatge.upc.edu/web/sites/default/files/pub/xCabot22.pdf)

GPT-6 using Codex performed source discovery, implementation, execution, and reporting. A separate GPT-6/Codex reviewer checked the How2Sign adapter, protocol and selection and identified the integer-width WER defect; that agent performed no implementation or model execution. The master agent, also identified as GPT-6 using Codex, reviewed the runner, collector, final native metrics and evidence hashes; its exit-status propagation finding is recorded separately from execution attribution. On October 2, the master agent monitored and executed the final CPU artifact collection and reviewed the How2Sign results; it did not execute GPU training. The separate recovery-helper agent independently audited the terminal native grid and artifact hashes. The original full GPU execution remains attributed to the reproduction agent. Session instructions identify the model family and application; exact model and harness versions were not exposed. The original tracker export SHA256 and redacted record are preserved in `reproduction.json`. The assignment classifies the preserved tracker export by its nested final paper. Paper and database IDs remain distinct.

## Scope and source selection

All twenty Table 5 values are requested: WER and BLEU-1 through BLEU-4 for development/test on both PHOENIX and How2Sign. Both rows are this report's own experiments. The PHOENIX row repeats the report's Table 1, which is itself an attempted reproduction of Camgoz; it is not a copied Camgoz score and is independently rerun here.

Although the tracker says code `N/A`, paper footnote 2 identifies [neccam/slt](https://github.com/neccam/slt/tree/90588825f6229474bc19ac7a6b30ea3116635ba3). That pinned Apache-2.0 source supplies the model, original `configs/sign.yaml`, training, checkpoint selection, decoding, and metrics. No author model or training code is copied. PHOENIX changes only dataset/output paths; How2Sign adds evaluator correctness patches and preemption-recovery hooks described below.

The UPC project page, full paper, author public repositories, cited project pages, upstream forks, and title/code searches were inspected. No Cabot-specific implementation/configuration or checkpoint was found. The cited [SPOT-ALIGN project](https://github.com/imatge-upc/sl_retrieval/tree/071f1683b6169c954c95024e49235c7355c29bd9) contains a website and demos. The later [WiCV 2023 repository](https://github.com/imatge-upc/slt_how2sign_wicv2023/tree/3260d05f4804d3611a911adf3fab8cc50d8204cd) identifies its I3D features as supplied by that previous work and links the actual dataset archive. Its different Fairseq translation method is not substituted for joint SLRT.

## Data and permission

PHOENIX uses the restored author `pami0` 1,024-dimensional pretrained CNN features: 7,095 training, 519 development, and 642 test samples. Every run hashes all three files before loading them. Their byte sizes, SHA256 values, restoration source, and canonical location are in `reproduction.json`: `modal://datasets/rwth-phoenix-2014-t/features/author/PHOENIX2014T/`. The [official RWTH terms](https://www-i6.informatik.rwth-aachen.de/web/Software/Databases/Signlanguage/?db=rwth-phoenix-weather) state CC BY-NC-SA 4.0; this is internal noncommercial project-cloud research. Existing public recorded data is used without new participants or public redistribution.

How2Sign features and manifests are published at [DOI 10.34810/DATA693, version 1.0](https://doi.org/10.34810/DATA693), under CC BY-NC-ND 4.0. The public readme confirms the retrieval-feature provenance. Public file download links work; no access control was bypassed. The idempotent CPU acquisition entry point stores original archives and extracted files at `modal://datasets/how2sign/spot-align-wicv2023/`, recording SHA256, size, and feature counts. Analysis stays in the project cloud; no modified dataset or How2Sign checkpoint is published.

The released manifests contain 30,908 training, 1,713 validation, and 2,328 test rows. Inspected NPY headers confirm float32 sequences with 1,024 channels. This paper's §4.1.1 reports 33,116 total entries, and §4.3 removes unknown empty/out-of-range tensors. The archive audit found four missing training files and no empty arrays. The native 400-frame/token training filter yields 28,873 eligible training records; retaining all 1,713 validation and 2,328 test records gives 32,914 total, 202 (~0.61%) fewer than the report. The declared available-release reconstruction omits only the four unavailable files and preserves official split assignments. Video decoding is unnecessary because both recipes consume precomputed features.

## Recipe, assumptions, and metrics

The PHOENIX configuration remains the cited author's: three encoder and decoder layers, eight heads, hidden size 512, feed-forward size 2,048, dropout 0.1, batch 32, seed 42, Adam learning rate 0.001 with betas 0.9/0.998 and weight decay 0.001. Development BLEU controls checkpoint retention and the plateau scheduler: patience 8, factor 0.7, minimum rate 1e-7. The native loop also stops when a learning-rate stage produces no new best development score. In this run it stopped at epoch 20 / step 4,400 and selected the step 2,600 checkpoint; the subsequent native beam search is part of evaluation. The native evaluator selects recognition beam width 1–10 and translation beam width 1–10/length penalty -1,0,1,2,3,4,5 on development, then evaluates test with those choices.

No Cabot-specific PHOENIX seed/config/version is released. The ordinary assumption is to follow the cited recipe and available exact author features. It is declared before looking at scores, with no tuning toward Table 5. The 2022 report notes an older server dataset and changed package versions without identifying them; this limits exact historical identity even though the cited experiment can be rerun.

WER is the pinned author's corpus word-error implementation (with its alignment choices); BLEU is its vendored SacreBLEU `raw_corpus_bleu`, cumulative orders 1–4, on word-level lowercased text. Do not compare a different tokenizer/version or sentence-averaged score. Full-precision native result objects and mechanical differences are retained, while the table displays percentages.

How2Sign's known changes are English transcription as the CTC/gloss target, batch 16, validation every 1,000 steps, recognition beam fixed at 10, and the selected three-layer/four-head architecture. The [author presentation](https://docs.google.com/presentation/d/e/2PACX-1vRNBRN_Sm5CRzl_Birys3RQuZH87TPhVytp9NAs2Io4Wdh08w9MHR7siyFLJM8QcXj8mjlmRElrnZ6_/pub) and its speaker notes confirm these changes and retain translation beam search; they provide no cleaned sentence manifest. Table 3 identifies 13 epochs; §5 says experiments stopped after a 24-hour server limit without convergence. Exact historical corpus/checkpoint identity remains unknown. The user authorized a declared reconstruction using the available author release and paper/default settings; the result is an available-release reproduction with explicit historical-identity limitations.

## Environment, execution, and evidence

The runner reuses the repository's reviewed `papers/camgoz-2020-slt/Dockerfile` rather than duplicating the legacy environment. It pins `neccam/slt`, CUDA 11.4.3 container digest, Python 3.7, PyTorch 1.4.0/CUDA 10.1, and TensorFlow 2.1 for CPU CTC decoding. Modal's control interpreter is Python 3.11. The existing Dockerfile resolves invalid/obsolete requirement entries; its SHA256 and actual dependency freezes are retained. Recent shared-base Python/CUDA cannot install this legacy recipe unchanged, so the already reviewed compatible environment is reused on a T4.

The representative preflight uses 96 real training examples and 16 development examples, with three optimizer steps, checkpoint save/reload including optimizer/scheduler, three resumed steps, and native development/test evaluation. It completed in 233.41 seconds with 3,045,750,272 bytes peak memory. Steady training batches took approximately 0.11–0.17 seconds. Its zero BLEU diagnostic scores are not target values.

The independent full run uses one T4, an initial estimate of 1.5–3 GPU-hours and an explicit six-hour/CHF 10 ceiling. The estimate combines measured preflight throughput with the repository's prior 1.55-hour execution of the same cited recipe; previous scores are not reused. The observed full development evaluation takes about 24 seconds per validation, updating the estimate to 3–4 GPU-hours within the same ceiling. Outputs commit every 120 seconds. The PHOENIX full-run retry ceiling is one; a costly full restart is not authorized by that run record. The full function ran from 10:44:07 to 12:09:38 UTC on 2026-10-01 (5,131.86 seconds / 1.4255 GPU-hours); native train/evaluation took 5,118.62 seconds and peaked at 4,409,112,576 allocated bytes. Billed usage is reconciled below. Its app is `ap-6zaeUM61yJHimwN5d8azLs`, call `fc-01M3VH0Q60J7S7DHJ442H8QP6S`, with evidence at `modal://7f7abc3e-cabot-results/phoenix-full-seed42-001/`.

All Modal operations use the `repro-sign` wrapper. Canonical v2 `datasets` is read-only for experiments; v2 `huggingface-cache` is mounted read-write at `/cache/huggingface`, with both required cache variables set. Evidence and checkpoints use v2 `7f7abc3e-cabot-results`, never the shared cache. Each run records exact command, timestamps, app/function IDs, dependencies, GPU information, configuration, artifact hashes, terminal state, and attribution.

The retained failures are ordinary glue/environment issues: remote module flattening invalidated repository parent indexing; calling the author training function twice in one interpreter reused its logger incorrectly, so resume now uses a fresh upstream CLI process; CPU evidence reading needed CUDA tensors mapped to CPU; archive safety validation needed both root and child paths resolved consistently on Modal's symlink-mounted dataset volume. The master review also added propagation of native nonzero exit codes to the local CLI for future invocations; the running full experiment was not restarted, and its saved native exit code is authoritative. No model behavior was changed. No authors were contacted.

How2Sign acquisition exceeded its initial one-hour CPU guard. Verified HTTP 206 range resume preserved the partial training ZIP and completed its SHA256 check. Validation was acquired independently; a stale long-running volume snapshot did not see it, so a fresh bounded finalization verified the complete canonical archives. A disposable aria2 probe refused a foreign partial without changing its prefix; that approach was discarded. The first data adapter detected different archive directory layouts before producing output. Its next attempt exposed slow small-file volume reads and was stopped; copying each original ZIP to ephemeral disk once, verifying its complete hash, and reading identical arrays locally completed preparation in 766.51 seconds. All source features stay unchanged.

Evaluator diagnostics also retain their failures: an incorrect positional call to the native model constructor was corrected to named arguments; two Modal preemptions preserved partial evidence before automatic replay hit the no-overwrite guard; legacy torchtext did not support the attempted shallow copy, so its own Dataset constructor now builds diagnostic subsets. These failures produced no target scores. The run ledger includes each attempt, ceiling, disposition, evidence location and execution attribution.

## Target results

All scores are percentages. Differences are reproduced minus published in percentage points; lower WER is better and higher BLEU is better. All twenty values were produced. How2Sign comparability follows the available-release assessment made before scores; the experiment was not reclassified based on numerical closeness.

| Dataset | Split | Metric | Published | Reproduced | Difference |
| --- | --- | --- | ---: | ---: | ---: |
| PHOENIX | dev | WER | 48.92 | 53.67 | +4.75 |
| PHOENIX | dev | BLEU1 | 44.30 | 43.23 | -1.07 |
| PHOENIX | dev | BLEU2 | 31.47 | 30.56 | -0.91 |
| PHOENIX | dev | BLEU3 | 24.35 | 23.57 | -0.78 |
| PHOENIX | dev | BLEU4 | 19.88 | 19.15 | -0.73 |
| PHOENIX | test | WER | 48.06 | 54.00 | +5.94 |
| PHOENIX | test | BLEU1 | 44.62 | 42.06 | -2.56 |
| PHOENIX | test | BLEU2 | 31.80 | 29.77 | -2.03 |
| PHOENIX | test | BLEU3 | 24.40 | 22.80 | -1.60 |
| PHOENIX | test | BLEU4 | 19.79 | 18.49 | -1.30 |
| How2Sign | dev | WER | 98.02 | 98.60 | +0.58 |
| How2Sign | dev | BLEU1 | 17.73 | 19.65 | +1.92 |
| How2Sign | dev | BLEU2 | 7.94 | 9.95 | +2.01 |
| How2Sign | dev | BLEU3 | 4.13 | 5.72 | +1.59 |
| How2Sign | dev | BLEU4 | 2.24 | 3.40 | +1.16 |
| How2Sign | test | WER | 98.40 | 98.74 | +0.34 |
| How2Sign | test | BLEU1 | 17.40 | 19.09 | +1.69 |
| How2Sign | test | BLEU2 | 7.69 | 9.55 | +1.86 |
| How2Sign | test | BLEU3 | 3.97 | 5.42 | +1.45 |
| How2Sign | test | BLEU4 | 2.21 | 3.24 | +1.03 |

The PHOENIX run selected checkpoint step 2,600 using development BLEU, then selected recognition beam 10 and translation beam 2 / length penalty 2 on development. Test settings were not selected using test scores. Full precision is preserved in [the raw metric artifact](artifacts/phoenix-full-raw-metrics.json), with native result-object and checkpoint hashes in `reproduction.json`. The numerical label records observed disagreement under exact two-decimal comparison; it is not a scientific success/failure judgment. The How2Sign run completed 13 epochs / 23,465 optimizer steps and selected checkpoint step 22,000 using development BLEU. Its complete 70-candidate development grid selected translation beam 3 / alpha 2; recognition beam 10 was fixed by the declared recipe. The same settings were applied once to all 2,328 test samples. Development WER comes from the native recognition-beam-10 result, while BLEU comes from the independently selected translation result, exactly as the author evaluator combines them. The [independent audit](artifacts/how2sign-final-independent-grid-audit.json) verified all 70 candidates in native order and the 1,713/2,328 development/test counts. Full precision is retained in [the How2Sign raw metrics](artifacts/how2sign-full-raw-metrics.json).

## Ranking verification (2026-10-03)

The expected ordering is preserved; `does_not_agree` records exact numerical differences, not a ranking reversal. Rechecking Tables 1–5 against the retained metrics gives:

| Comparison | Published test values | Our test values | Conclusion |
| --- | --- | --- | --- |
| Selected How2Sign vs strongest other reported architecture, BLEU-4 | 2.21 vs 1.89 | 3.24 vs published 1.89 | Selected run remains above the reported alternative |
| Selected How2Sign vs cited Duarte baseline, BLEU-4 | 2.21 vs 1.74 | 3.24 vs published 1.74 | Reported-baseline advantage preserved |
| PHOENIX vs How2Sign, BLEU-4 | 19.79 vs 2.21 | 18.49 vs 3.24 | Cross-dataset ordering preserved; both configurations rerun |
| PHOENIX vs cited Camgoz recognition-selected system, WER | 48.06 vs 24.49 | 54.00 vs published 24.49 | Recognition gap persists; lower is better |

This finding is not restricted to BLEU-4. Against the other How2Sign configurations in Tables 2–4, our dev/test BLEU-1 (19.65/19.09) exceeds their maxima (15.95/15.68), our BLEU-4 (3.40/3.24) exceeds their maxima (1.95/1.89), and our WER (98.60/98.74) is below their minima (99.18/99.33). The cited Duarte test BLEU-1 of 17.08 is also below our 19.09. PHOENIX remains better than How2Sign in every Table 5 metric on both splits, and remains worse than both cited Camgoz rows in every Table 1 metric on both splits.

Only the two Table 5 configurations were independently trained here. The architecture alternatives and external systems above are **published comparators**, not additional reproduction runs. Thus the selected configuration preserves the paper's reported comparative advantage, but a controlled architecture ranking or an optimality claim remains untested. Cross-dataset WER has different target types, so its ordering is descriptive. This review changes no scores, execution evidence, scope, or numerical tolerance. The master GPT-6/Codex agent performed this later interpretation review without executing another experiment.

## Repeat commands

```bash
./setup.sh
# Data already present: every experiment verifies the PHOENIX file hashes.
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode acquire
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode audit-data --run-id how2sign-header-audit-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode prepare-how2 --run-id how2sign-data-adapter-003
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode check-how2-metric --run-id how2sign-wer-range-check-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode how2-preflight --run-id how2sign-preflight-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode preflight --run-id preflight-003
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode full --run-id phoenix-full-seed42-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode collect --run-id phoenix-full-seed42-001
python3 .agents/skills/reproduce-paper/scripts/validate_reproduction.py papers/cabot-2022-how2sign-transformers
```

Choose fresh run IDs to repeat without overwriting evidence. The native training entry point performs evaluation after training. The repeat commands preserve existing outputs and require a fresh run ID; the original preflight resume child uses the unoptimized native evaluator, while the full How2Sign entry point uses the verified scheduling adapters described below. `--mode collect` hashes the evidence and summarizes native saved results on CPU, without recomputing or tuning metrics.

No human execution decision is pending. The exact historical 2022 cleaned How2Sign manifest/checkpoint remain unavailable; the authorized reconstruction documents that limitation.

## Authorized How2Sign reconstruction

After the initial source audit, the user explicitly authorized reasonable corpus/protocol judgments. We used the coauthor release and disclose the modest remaining corpus discrepancy. The original split files, native 400-frame/text-token training filter, and exclusion of genuinely empty feature arrays are preserved. Already-sliced sentence features are not sliced again using their source-video offsets. Three layers/four heads, batch 16, validation every 1,000 steps and 13 epochs follow the report; seed 42, Adam and loss weights follow the cited recipe. Development selects translation settings; recognition beam is 10. Before any How2Sign primary or preflight score, the complete audit supported target comparability under the disclosed available-release reconstruction: four missing training files, preserved official splits/features and a 202-entry (~0.61%) eligible-count difference. No substantial unresolved model or protocol alternative remains. This is not a claim of byte-identical historical artifacts.

`patches/01-english-wer.patch` adds an explicit How2Sign WER branch. It normalizes whitespace while preserving English case, punctuation and repeated words. The existing German gloss cleanup would otherwise alter English references and predictions. `patches/02-wer-integer-range.patch` widens the distance matrix from uint8 to int64: real English references exceed the 255-cost range. An exact NumPy 1.18.1 CPU check on a 115-word reference and its first 30 words as a synthetic hypothesis produced 115 errors upstream versus the correct 85 deletions after widening. Costs, tie rules, corpus aggregation and BLEU remain unchanged. Both conventions were declared before How2Sign scores. The completed PHOENIX run retains its original evaluator. A separate CPU audit of all 519 development and 642 test decoded pairs found maximum reference/hypothesis lengths of 18/10 words and exactly identical uint8/int64 WER, deletion, insertion and substitution rates. Final How2Sign decoded text was also evaluated with the legacy integer width as a labeled secondary diagnostic, without changing selection or rerunning the model: dev 98.60095707% corrected versus 98.60095707% legacy; test 98.73766297% corrected versus 98.74253686% legacy. Corrected primary WER remains the reported target convention; the original references/hypotheses and [secondary diagnostic](artifacts/how2sign-full-legacy-wer-diagnostic.json) are retained.


The How2Sign stress preflight completed six finite optimizer steps, native development/test evaluation at recognition beam 10, checkpoint reload, four resumed steps, and three resumed validations. The fixed 1,800-second native guard then stopped further repeated diagnostics; the function used 1,835.37 seconds (0.510 T4-hours). This is recorded as a bounded diagnostic stop, not a completed full run. An observed GPU-memory snapshot was 12,347 MiB; a final allocator peak was not emitted because the guard interrupted the optional second cycle. The completed first-cycle dev/test outputs and all checkpoints/logs remain under `modal://7f7abc3e-cabot-results/how2sign-preflight-001/`.

The old TensorFlow beam decoder serializes independent batch entries. Its CPU cost dominates English recognition. Bounded scheduling of unchanged per-sentence decoder calls was verified against exact native sparse outputs and log probabilities, including beam widths 1 and 10, empty paths, repeated labels, ties and uneven sequence lengths. Separately, the native translation grid redundantly recomputes the same fixed-checkpoint recognition outputs for every candidate. A test-scoped adapter was verified to reuse only those recognition fields while the author code still evaluates all 70 translation candidates in the original order. Training validation, model weights, losses, tie handling and final test selection retain their original semantics. The retained exact decoder, GPU smoke and complete 70-candidate equivalence checks passed; the exact training/evaluation recovery checks also passed.


The GPU equivalence smoke used the fixed real preflight checkpoint and complete vocabularies. Native serial/joint and parallel/cached evaluation returned exactly equal complete normalized outputs at recognition beam 10, translation settings (1, -1) and (10, 5), and the same development-selected final test. Model parameters and flags remained unchanged. The separate raw-decoder check found exact sparse indices, values, shapes and log probabilities at beams 1/10, including partial batches and edge cases. Four workers reduced ordinary 16-record recognition time from 16.12 to 4.08 seconds at beam 1 and from 158.61 to 43.96 seconds at beam 10. The first 35 translation candidates passed before Modal preempted the CPU container. A detached continuation checked the exact saved prefix order/hash, evaluated only the remaining 35, carried forward the original strict development-selection rule, and compared the final selected test. The continuation completed all 70 candidate comparisons and the same development-selected final test with exact complete outputs, unchanged model state and restored flags. The full How2Sign job launched after these checks and the recovery proofs below passed.

For capacity, a 16-record stress batch including a 1,451-frame sequence took 6.99 seconds at translation beam 10 / alpha 5 and peaked at 2.86 GB allocated GPU memory. A separately declared 96-record random development sample (seed 42), evaluated in six native batches, took 14.77 seconds at the same setting and 2.82 seconds at beam 1; one hypothesis reached the native 30-token ceiling. The prelaunch forecast retained all 70 candidates and estimated 18–22 T4-hours including training, approximately 23 training validations, final recognition and the complete translation grid. Its declared ceiling is 24 GPU-hours / CHF 40, with no full restart. T4 plus four CPU cores and 64 GiB at the checked public rates is approximately USD 1.290528/hour, or USD 23–28.4 projected and USD 31 at the ceiling, excluding storage/egress. For reservation only, treating USD 1 as CHF 1 gives CHF 30.97 maximum requested compute and CHF 9.03 remaining for storage, egress and uncertainty. This is a conservative planning convention, not a claimed FX rate or live billing limit; the hard guard controls resource time. Billed usage is reconciled below.

## Completed How2Sign run and retained evidence

Run `how2sign-full-seed42-001` started at **2026-10-01 15:28:13.999 UTC** and reached native exit **0** at **2026-10-02 05:34:15.620 UTC**: [Modal app `ap-9PXb7AldvQ2T0rymbnb8nC`](https://modal.com/apps/repro-sign/main/ap-9PXb7AldvQ2T0rymbnb8nC), function call `fc-01M3W18XK4409AAT9FCT0FD8QF`. The original deadline, October 2 at 15:28:13.999 UTC, was never extended. Original-start-to-terminal elapsed time is **50,761.62 seconds / 14.10045 hours**, a conservative upper bound on one-GPU allocation that includes the interrupted interval and replay gap. It is not exact billed GPU runtime. At the recorded requested resource rates, this bounds compute at approximately **USD 18.20**, excluding storage/egress; Billed usage is reconciled below. The resumed native process took 38,649.25 seconds and peaked at 9,113,363,456 allocated GPU bytes; those measurements cover only that segment, and the first segment’s peak is unknown.

One provider interruption occurred. The first segment’s native exit and exact termination time are unknown; the raw record’s October 1 18:48:19.381 timestamp is wrapper cleanup bookkeeping, not an invented native termination. Segment 2 began at 18:48:55.977 UTC, restored the SHA-verified step 11,750 state, and continued the original training recipe from that saved epoch/iterator/RNG/optimizer/scheduler state without restarting from zero. Its native timeout shrank to 74,189 seconds. Two of four permitted segments were used. The machine-readable report preserves both segments, the observed cleanup/replay timestamps and the restored checkpoint SHA.

The exclusive call claim, whole-worker watchdog and one original 24-hour deadline remained active throughout; the CHF 40 reservation and no-full-restart rule were retained. Final evaluation performed three native joint recognition/translation calls and reused recognition results for 69 translation candidates, preserving all 70 candidates and native selection. It saved 7,814 completed evaluation batches; no evaluation-cache recovery was needed after training’s interruption. The initial step-500 health snapshots remain explicitly marked as live evidence and are not used for final scores or hashes.

The initial serial CPU artifact collector reached its declared 600-second timeout while hashing thousands of remote cache files; it did not rerun the model. A separately declared CPU-only collection attempt used at most eight concurrent immutable-file reads, retained sorted manifest order and identical hashes, and completed within its 1,800-second ceiling. Its final receipt is written after the manifest and hashed separately so no provisional execution timestamp invalidates the index. The final CPU collector hashes closed segment logs, configurations, dependencies, runtime, selected checkpoint, native result objects, decoded text and source snapshots. Its remote `evidence.json` also covers every evaluation-cache batch. Canonical datasets and the modified How2Sign checkpoint remain on Modal; no restricted dataset or checkpoint is redistributed. Repeat with a fresh run ID only when a new attempt is authorized; the following commands show the retained run’s invocation and inspection paths.

```bash
# Original invocation; use a fresh ID only for an authorized independent repeat.
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode how2-full --run-id how2sign-full-seed42-001
# Inspect the retained terminal metadata and native training log.
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh volume get 7f7abc3e-cabot-results how2sign-full-seed42-001/execution.json how2sign-execution.json --force
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh volume get 7f7abc3e-cabot-results how2sign-full-seed42-001/model/train.log how2sign-train.log --force
# After native termination, collect and hash all retained evidence on CPU.
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/cabot-2022-how2sign-transformers/scripts/modal_app.py --mode collect --run-id how2sign-full-seed42-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh volume get 7f7abc3e-cabot-results how2sign-full-seed42-001/evidence.json how2sign-evidence.json --force
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh volume get 7f7abc3e-cabot-results how2sign-full-seed42-001/raw-metrics.json how2sign-raw-metrics.json --force
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh volume get 7f7abc3e-cabot-results how2sign-full-seed42-001/legacy-wer-diagnostic.json how2sign-legacy-wer-diagnostic.json --force
```

Final results above are taken from native saved result objects after exit 0, not submission state or an intermediate grid log. Checkpoint and decoder selection use development only. Closed artifact hashes, source/data identities, exact commands and agent attribution are recorded in `reproduction.json`. The ten PHOENIX values are unchanged. The two-axis conclusion is complete / does_not_agree: it records execution and numerical comparison, without declaring scientific success or failure.


## Verified preemption recovery

Observed Modal preemptions prompted a source-level continuation audit before the long How2Sign run. Native checkpoints restore model/optimizer/scheduler and global step counters, but omit epoch, data-iterator cursor and RNG states; they also save the best checkpoint before the subsequent scheduler decision. Reusing `load_model` alone would therefore restart the epoch loop and could change the experiment.

`patches/03-training-recovery.patch` and `scripts/recovery_train.py` add separate durable snapshots after completed optimizer/validation handling, preserving epoch, the native torchtext iterator state, Python/NumPy/Torch/CUDA RNG, scheduler, stop state and best-checkpoint identity. Protected best backups are bound to their content hashes, and partial gradient accumulation is excluded by the actual batch-multiplier-one recipe. A real CPU fixture completed 12 updates across 3 epochs, with a forced process exit after durable step 5 and continuation in a fresh process: all 12 ordered samples and both loss values matched uninterrupted training exactly. Its first whole-state assertion incorrectly compared legacy process-local optimizer IDs; a read-only comparison located that bookkeeping issue. The corrected fresh-process fixture passed: complete model, optimizer, scheduler, iterator and RNG state, all batch/loss values, final step and selected native best checkpoint agree exactly. Only process-local optimizer IDs are canonicalized by the stored parameter-group order; all tensors and options remain compared.

A separate GPT-6/Codex agent implemented `scripts/recovery_eval.py` and `patches/04-evaluation-recovery.patch`, and reviewed the training state boundary. It performed local mocked serialization/control-flow checks and source/syntax review, with no model or GPU execution. The evaluation hooks preserve completed native loss/decoding batches, with checkpoint/config/source/dataset identity, checksums, original tensor dtypes/devices and order. Native aggregation and all grid/selection logic remain intact. A real T4/PyTorch 1.4/torchtext 0.5 check passed with four development records, full vocabularies and two native batches: after interruption, the completed batch was reused, the missing batch computed once, and complete outputs matched uninterrupted evaluation exactly. Replaying with only operational recovery-config changes reused both batches; model state remained unchanged and CUDA RNG restoration matched in a fresh process. The independent reviewer passed the atomic call claim, original-deadline guard and four-segment ceiling. A local fixture executing the actual launcher with mocked clock/process/volume APIs verified native timeouts shrinking from 85,000 to 82,280 seconds after 4,000 elapsed seconds, competing-call rejection and terminal/expired replay behavior. That fixture is a control-flow check, not a GPU or Modal experiment. No human decision is required.

## Guesses and deviations

- `guess-1` — PHX uses citedrecipe defaultseed42 andauthor restoredpami0features; Cabot-specific version details not published.
- `guess-2` — Preflight random96train/16dev andsinglebeam diagnostic are only capacity/resume tests, never targetvalues.
- `how2sign-available-author-release-reconstruction` — Public coauthor 2023 features and original TSV splits; no reapplication of source-video offsets to already-sliced sentence NPYs; omit four genuinely missing training arrays; audit found zero empty arrays; retain native 400-frame/text-token training filter. Seed42, cited Adam/loss defaults; 3 layers/4 heads, batch16, validation1000,13epochs from Table3; development-only translation grid, recognition beam10.
- `english-wer-convention` — Explicit how2sign branch preserves case, punctuation and repeated words, normalizing only whitespace. WER costs, alignment ties and corpus aggregation retained with int64 distance storage to prevent demonstrated overflow. BLEU unchanged; exact historical normalization implementation remains unavailable.
- `deviation-1` — Reuse reviewedlegacyCamgozDockerfile to preservePyTorch1.4/Python3.7/TensorFlow2.1 recipe. Sharedmodernbase cannot install these legacyversions; thisenvironment was already investigated and retained inrepository.
- `how2-wer-integer-range` — Before any How2 model score, independent review found actual English references longer than85 words exceed uint8 weighted edit-distance range. How2 image widens DP storage to int64 only, retaining costs3/3/4 and exact tie-breaking/aggregation. Legacy PHX image and completed results unchanged. Real-reference diagnostic first30-token hypotheses are not model predictions.
- `how2-output-preserving-evaluation-scheduling` — User-authorized infrastructure judgment: four bounded worker threads invoke the unchanged TensorFlow2.1 CPU decoder on independent sentence slices and restore exact batch order. Within one native checkpoint test, reuse only identical recognition fields while the unchanged author loop enumerates all70 translation candidates in original order. Model flags and patched call entrypoints restore in finally. No loss, optimizer, checkpoint, metric, tie or test-selection change. Complete CPU grid proof, raw decoder equivalence and GPU-output equivalence passed before the full launch. Torch CPU thread allocation is4 on the four-core full container. Historical preflight resume child remains the unoptimized native CLI, with identical scientific semantics.
- `how2-preemption-recovery` — Before full launch, verified training snapshots added epoch/native iterator/RNG and post-validation scheduler state at completed optimizer boundaries; protected native best checkpoint bytes are content-bound. Completed native evaluation batches are checksum-bound to checkpoint/config/data/source. Native algorithms, aggregation, full grid order and selection remain unchanged. One provider replay actually restored step11750; no fresh training restart. Exact12-update CPU trajectory and GPU evaluation/CUDA RNG proofs passed; this does not claim an independently replayed bitwise full GPU trajectory.

## Noncompliance

- `cache-setup-unrecorded` — The retained run entries do not establish the required shared cache mount and environment. AGENTS.md requires the shared Hugging Face cache and both cache environment variables. Affected runs: `preflight-001`, `preflight-002`, `preflight-003`, `phoenix-full-seed42-001`, `data-acquisition-path-check`, `evidence-cpu-load`, `evidence-cpu-map`, `evidence-preflight002`, `how2sign-acquisition-resume`, `how2sign-acquisition-timeout`, `how2sign-header-audit-001`, `how2sign-range-throughput-probe`, `evidence-full-001`, `how2sign-aria2-prefix-probe`, `how2sign-validation-acquisition-001`, `how2sign-data-adapter-001`, `how2sign-preflight-001`, `how2sign-acquisition-finalize-001`, `how2sign-data-adapter-002`, `how2sign-data-adapter-003`, `how2sign-wer-range-check-001`, `phoenix-wer-range-audit-001`, `how2sign-evaluation-equivalence-001`, `how2sign-evaluation-equivalence-002`, `how2sign-evaluation-equivalence-003`, `how2sign-evaluation-equivalence-004`, `how2sign-evaluation-gpu-smoke-001`, `how2sign-translation-capacity-001`, `how2sign-translation-ordinary-capacity-001`, `how2sign-evaluation-equivalence-005`, `how2sign-training-recovery-check-001`, `how2sign-training-recovery-inspect-001`, `how2sign-training-recovery-inspect-002`, `how2sign-training-recovery-check-002`, `how2sign-evaluation-recovery-check-001`, `how2sign-full-seed42-001`, `how2sign-final-collection-serial-001`, `how2sign-final-collection-parallel-001`.

## Modal billing reconciliation

Modal billing attributes 16.3601 GPU-hours and USD 20.7086 in app charges to the retained GPU runs. The run ledger lists per-run amounts, app IDs and the billing query. Earlier timing figures describe execution intervals and earlier forecasts describe reservations. GPU-hours use the current hourly rate for each billed GPU type, assuming that rate also applied during the run. Separate CPU-only apps and shared storage are outside this subtotal.

## Evidence verification (2026-11-23)

Retrieved 5 retained result files through the `repro-sign` wrapper and verified each SHA-256 against the run ledger. Matched the 20 ledger values to the retained evaluation summaries and checked the SHA-256 of the native result objects. The audit used the retained outputs and did not execute a model.

## Author and team contact

**Decision:** `pending_human`. The 2022 How2Sign corpus and checkpoint behind Table 5 cannot be established from the available 2023 artifacts, and some evaluation details are unstated. Only the authors can settle these. The questions have not been sent.

Draft questions, awaiting a human to send them:

1. Which processed How2Sign corpus produced Table 5: which sentences were kept or removed, and how does it relate to the 2023 released features and splits? (`how2sign-cleaned-protocol`, `how2sign-available-author-release-reconstruction`)
2. Which checkpoint does Table 5 report, given that the thesis mentions a 24-hour budget and Table 3 gives 13 epochs? (`how2sign-cleaned-protocol`)
3. How was English text normalized before computing WER and BLEU on How2Sign? (`english-wer-convention`)
4. Which seed and version of the cited recipe and features were used for PHOENIX? (`guess-1`)

No contacts were made.
