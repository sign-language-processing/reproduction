# Xu et al. (2023): Improved SKResNet-TCN

**Paper ID:** `2be3c68e9731c401b36cc8d1d0588b59f86077ae`

**Pipeline status:** `insufficient_information`

**Numerical agreement:** `not_assessed`

**Current state:** The requested parameter-sized run finished. Exact Table 4 comparison still requires the authors’ architecture and evaluation protocol.

**Preference level:** 3

**Result:** The specified approximation reached 81.875% accuracy. Table 4 reports 100% for an architecture whose exact dimensions are unavailable.

The completed model has **12.222880M parameters**, within 0.95% of the paper's 12.34M, and **68.3473G counted operations** versus 62.50G. Those values describe the documented reconstructed model, not recovered author code. The earlier 28.53M/55.15625% attempt is preserved below and in the assessment history. Repeat the current recipe using the commands in the parameter-sized reconstruction section.

Xu, Xuebin; Meng, Kan; Chen, Chen; Lu, Longbin. [Isolated Word Sign Language Recognition Based on Improved SKResNet-TCN Network](https://doi.org/10.1155/2023/9503961). *Journal of Sensors*, 2023, article 9503961.

The assignment uses the preserved final-paper tracker export. Its original SHA256 and redacted record are preserved in `reproduction.json`. The current export has `expand.paper.status=final`, no confirmation field, and distinct paper/database IDs. GPT-6 using Codex performed the source investigation, data audit, and reporting. A separate master agent, also identified as GPT-6 using Codex, independently reviewed rendered architecture figures and comparison provenance; it did not execute the original CPU audit runs. The conditional extension below has separate implementation and execution attribution. Session instructions establish those identities; exact model and harness versions were not exposed.

## Target scope

Table 4, p. 8 compares the proposed system with cited earlier systems. All fourteen numeric cells remain in the ledger. The proposed method’s three measured values describe the explicitly authorized approximation and remain conditional. The comparison cells retain a provenance limitation: citations alone do not establish whether each number was copied or remeasured, so none is silently exempted from scope. Earlier SPOTER Table 5 contains the same I3D 98.91 and MEMP 99.06 accuracy values, but the origins of the other parameter/FLOP/accuracy cells are not fully established.

| Table 4 system | Parameters (millions) | Computation (GFLOPs) | LSA64 accuracy (%) | Conditional measurements or missing evidence |
|---|---:|---:|---:|---|
| I3D | 12.39 | 111.60 | 98.91 | None produced; provenance unresolved |
| (2+1)D-SLR | 33.30 | Not reported | 98.20 | None produced; provenance unresolved |
| I3D + GLR + CSA | 13.40 | 111.79 | 100.00 | None produced; provenance unresolved |
| MEMP | 12.83 | 112.34 | 99.06 | None produced; provenance unresolved |
| Improved SKResNet-TCN (proposed) | 12.34 | 62.50 | 100.00 | Approximate reconstruction: 12.222880M / 68.3473G / 81.87500% |

## What was resolved

Sections 3–4 specify 32 keyframes, interframe difference maxima, grouped selective-kernel spatial convolutions, temporal causal convolutions, hybrid dilation, adaptive max pooling, Mish, Ranger, learning rate 0.0001, batch 128, and a 60/20/20 split. Table 1 and §4.1 specify 1,000 iterations; Figure 7 discussion identifies best test performance at 656. These details alone do not define the executable architecture or a reproducible evaluation split.

An independent review of rendered Figures 2–4 confirmed that they use schematic channel/shape variables and illustrative dilations, without providing actual stage widths, depths, or input resolution.

The unresolved specification consists of:

- SKResNet stage depths, widths, grouped-convolution groups, and initialization; TCN widths, depth, kernel sizes, and actual hybrid dilation sequence.
- Input image dimensions and the parameter/FLOP counting convention. These directly determine the two efficiency targets.
- Keyframe smoothing and the procedure for reducing/padding each video to 32 frames; exact 60/20/20 split and selection seed; whether “iterations” means optimizer steps or epochs; validation versus test checkpoint selection.

The initial reconstruction used dimensions chosen without matching the paper size. The separately authorized revision below uses the published parameter count as an architectural constraint before any new accuracy is measured. Its parameter agreement is therefore calibration, not independent confirmation; all inferred details remain explicit.

## Source search

The complete publisher article, supplied PDF, captions, equations, references, and Data Availability were inspected. No implementation or supplement defining the architecture is linked. GitHub repository searches for `SKResNet-TCN` and `9503961` returned zero results; exact-title/model/author searches found the paper and citations without author code. This is evidence of the search performed, not proof that code has never existed.

The cited Li et al. 2019 SKNet paper links `https://github.com/implus/SKNet`, which returned 404. Other SKNet implementations exist but cannot establish this hybrid architecture. The cited [Bai et al. TCN source](https://github.com/locuslab/TCN/tree/2f8c2b817050206397458dfd1f5a25ce8a32fe65) accepts an arbitrary channel list and kernel size; its powers-of-two dilation recipe does not define Xu's proposed hybrid sequence. The conditional extension reuses its pinned TemporalBlock implementation with explicitly declared widths and dilations.

## Data, execution, and repeat commands

The official [LSA64 source](https://facundoq.github.io/datasets/lsa64/) identifies 3,200 videos, 64 classes, 10 nominal signer IDs, and 5 repetitions. The raw release is 1920 × 1080 at 60 fps. Its CC BY-NC-SA 4.0 terms permit academic processing and require attribution/share-alike for derived data. Only existing project-cloud data is read; this PR redistributes no video. The attempt used the existing dataset.

The canonical v2 `datasets` Volume contains `lsa64`, with source archive SHA256 `218197acaa188583c1f06d149750af6af0d6b2bd44a627550d55773f5eefb20e`. The audit checks 3,200 paths / 64 classes, samples one video per class, hashes it, and decodes three frames through `simple-video-utils 0.7.4`. The original audit did not create a train/test split; the later extension records an explicit seeded split.

```bash
./setup.sh
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/xu-2023-skresnet-tcn/modal_app.py --run-id data-preflight-004
python3 .agents/skills/reproduce-paper/scripts/validate_reproduction.py papers/xu-2023-skresnet-tcn
```

The retained run ID is immutable; use a fresh ID when repeating. The CPU container uses Python 3.12, `simple-video-utils 0.7.4`, and `av 18.0.0`. Datasets are read-only; shared v2 `huggingface-cache` is mounted at `/cache/huggingface`; outputs use `2be3c68e-skresnet-results`. No GPU was requested for these original audits. Each diagnostic was bounded at 900 seconds / CHF 1. Billed usage is reconciled below.

Three cheap execution failures were preserved: newest PyAV 19 rejects the decoder's `metadata_errors` argument; trying PyAV 16 was rejected by the package's `av>=18` constraint; PyAV 18 decoded successfully but the audit serializer incorrectly assumed a dataclass. The final script pins supported PyAV 18 and reads the documented metadata attributes. These are data-audit environment/glue changes, not changes to the proposed model.

The retained terminal evidence, timestamps, Modal app/function IDs, exact manifest/counts, dependencies, and hashes are in `reproduction.json`. Setup and the data audit are repeatable. The conditional training entry point below produces evidence for its declared architecture. It does not identify the missing author architecture or silently promote its measurements to exact-paper targets.

## Historical specification limits

Which architecture/configuration and input shape produced Table 4, and which keyframe/split/checkpoint protocol produced its 100% accuracy? An author-released implementation or explicit specification can resolve this. This question requires evidence rather than an optimizer default; Ranger is already specified.

Preference level: 3. No exact author implementation was recovered. The original successful CPU audit took 26.15 seconds, verified all 3,200 file paths, and decoded 192 full-resolution frames across 64 class samples. Raw evidence: `modal://2be3c68e-skresnet-results/data-preflight-004/`, app `ap-Q5jTR7jRU1BbyHlNewufsy`, call `fc-01M3VGW17RQMT228VPF0C8Q3Y0`. GPU-hours: 0.

The [original (2+1)D-SLR abstract](https://link.springer.com/article/10.1007/s00521-021-06467-9) reports 98.7% LSA64 accuracy, whereas Xu Table 4 prints 98.2%. This unresolved discrepancy supports retaining the comparison provenance gate.

Comparison-row question: which Table 4 cells were copied from which exact source locations, and which were remeasured with what input shape, split, and checkpoint? Until resolved, these cells are explicitly not produced rather than excluded as verified copied baselines.

## Documented judgment calls and original conditional extension

A conditional reconstruction completed without a pending human execution decision. It uses timm 1.0.22's original-SKNet-equivalent `skresnext50_32x4d`, random initialization, 224 × 224 RGB input, Mish, and max spatial pooling. Three cited TCN blocks use width 256, kernel 3, dilations 1/2/5 and dropout 0.2, followed by temporal max pooling and a 64-class classifier. These choices were fixed before scores and were not adjusted to match the reported parameter or FLOP totals.

Preprocessing uses bilinear resizing and mean absolute grayscale frame differences smoothed over three frames. It selects the 32 strongest local maxima in chronological order, fills shortages uniformly, and repeats the last frame if necessary. Seed 42 per-class 60/20/20 allocation gives 1,920 training, 640 validation and 640 test videos. All 3,200 videos were processed without exceptions; the manifest preserves source and derived hashes, frame indices, original frame counts and split membership. Its SHA256 is `d04e5c9b682f00eaa21cbfaa9df6aa62f7a7f45fcda788aca820acb3ad5b6e92`.

Training interprets 1,000 iterations as optimizer steps, with Ranger 0.3.0 at learning rate 0.0001 and other library defaults. Effective batch 128 is accumulated over 32 microbatches of four videos. BatchNorm therefore sees 128 frames per microbatch, an explicit deviation. Validation every 50 steps selects the earliest maximum-accuracy checkpoint. RGB inputs are scaled to [0,1] and normalized with ImageNet means and standard deviations, despite random initialization. Whole-video horizontal flipping has probability 0.5 during training and the primary test, reflecting the paper's test-inversion statement. Validation is unaugmented; a deterministic test is secondary. Primary test seed 314159 was declared before scores.

Atomic training checkpoints every 60 steps coincide with complete training epochs. They preserve model, Ranger optimizer, random generators and the best validation model. The seven-step preflight exercised Ranger's six-step Lookahead synchronization, checkpoint reload and an actual additional optimizer step. It measured 27.35 GB peak GPU memory and 0.265 seconds per warm microbatch on an A100 80GB. Its tiny held-out scores are diagnostics only. The constructed model has **28,530,752 parameters** and **143,947,126,784 counted operations** under fvcore's one-fused-multiply-add convention; unsupported operators are retained in the raw metric artifact. These conditional values differ from the paper's architecture totals and were not used to alter the model.

CPU preparation completed in 340.37 seconds (`ap-JEMJetvAmhcr5mOTlHkVLv`, `fc-01M3VS6NHV4N2BSFCQA353JJ4N`). The GPU preflight completed in 141.50 seconds including wrapper overhead (`ap-f0q0RR1sqr3taTgKGauuAq`, `fc-01M3VSQ25HF8PSQGFGKW8WQ02R`). The full run is `conditional-full-seed42-001`, app `ap-0zyXHBpA6HkvCxedlnkv2E`, with a conservative 3.5 GPU-hour / CHF 11 forecast and an aggregate ceiling of five GPU-hours / CHF 20. The one permitted checkpoint-only resume was consumed by provider preemption; no full restart occurred.

The GPU image is pinned to `ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291`, with timm 1.0.22, torch-optimizer 0.3.0 and fvcore 0.1.5.post20221221. The shared dataset and cache use VolumeFS v2. Training mounts `datasets` read-only; only the controlled preparation step writes the derived `lsa64-skresnet-conditional-v1` directory. Outputs, source snapshots, dependency freezes and native logs remain on `2be3c68e-skresnet-results` with individual hashes in the ledger.

```bash
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/conditional_modal.py --mode prepare --run-id conditional-data-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/conditional_modal.py --mode preflight --run-id conditional-preflight-001
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/conditional_modal.py --mode full --run-id conditional-full-seed42-001
```

Existing successful run IDs return their recorded execution result; use fresh IDs for a new attempt. Preparation verifies and reuses the existing derived manifest. GPT-6 using Codex implemented and executed this extension; a separate GPT-6/Codex agent reviewed the resume and evidence logic without executing its runs. Exact model and application version identifiers were not exposed. Original source-investigation and audit attributions remain separate.

All extension measurements remain conditional evidence. The original architecture and comparison provenance remain scientifically unknown, while ordinary execution choices have been resolved and documented.

A second independent GPT-6/Codex reviewer checked source/report consistency, effective-batch scaling, checkpoint selection and epoch-boundary resume without editing or executing the experiment. The actual resume was constrained to the remaining aggregate five-hour / CHF 20 budget by an external guard; the wrapper's default per-invocation timeout does not track aggregate consumption. Primary prediction artifacts contain class labels and source indices, not logits. Secondary evaluation has a raw metric but no saved per-example predictions, so no independent secondary recomputation is claimed.

## Provider preemption and recovery

Modal preempted the original full-run container at 14:45:04 UTC on 2026-10-01 and automatically replayed the same invocation. The new container restored step 480 at 14:45:12 UTC. This consumes the one declared checkpoint resume; it is not a new training run from initialization. An external guard was configured to stop a third container or stop at 18:20:18 UTC, preserving the original five-hour aggregate ceiling. The second container completed normally before that deadline, and the guard confirmed termination. Model, optimizer and RNG state were restored, but bitwise equivalence across containers is not established: replayed validation at step 500 differed.

The original wrapper overwrote its console/runtime files on replay. Retained partial native snapshots and the platform preemption log are preserved under `artifacts/`; the original native exit code and complete original console are unavailable. Final accounting includes the original container interval and the resumed interval, while process-local metric timings describe only the resumed process.

## Full conditional result

The full run completed with **353/640 = 55.15625% primary test accuracy**. The separate deterministic test was 54.68750%. The paper reports 100%, but these measurements are conditional because the exact author architecture is unavailable; numerical agreement remains `not_assessed` for that historical exact-target assessment. The earliest highest-validation checkpoint was step 1000, selected without inspecting the test scores. All 1,000 logical optimizer steps and 20 retained scheduled validation entries completed, with one provider-triggered checkpoint resume from step 480 and no configuration search. Lost work since that checkpoint was repeated; bitwise cross-container equivalence is not established.

The reconstructed architecture has 28,530,752 parameters and 143.947 billion counted operations under the disclosed one-FMA convention, versus the paper's 12.34M / 62.50 GFLOPs. Unsupported operations are listed in the raw metrics. These counts describe different, incompletely specified architectures and are not promoted to produced targets.

Native run: `ap-0zyXHBpA6HkvCxedlnkv2E`, call `fc-01M3VSZ2HFDKYVJ06QRGDJZSJ7`; 2026-10-01T13:20:34+00:00 to 2026-10-01T16:04:39.988034+00:00, with an eight-second interruption. Aggregate container time was 9835.16 seconds, or 2.73199 A100 80GB GPU-hours. Estimated cost is CHF 8.59, prorated from the prospective estimate rather than a billing record; build/startup are excluded. The original wrapper’s recovered finalization record spans 13:20:35.885595–14:44:56.522101 UTC; the conservative first-container charge remains 5,070 seconds from platform timestamps. Its recorded code 1 is the wrapper’s initialized value on interruption, not proof of a native child exit status. The resumed wrapper took 4765.16 seconds; native metric timing fields cover that resumed process only. Peak allocated GPU memory was 27.457 GB.

Independent SHA-256 and byte-count inspection verified every terminal artifact URI; the two checkpoints were streamed without local storage after checking framed CLI stdout against two independently downloaded small files. The CLI appends a fixed success message to stdout; the audit validated and excluded that exact 41-byte suffix before hashing payloads. All byte counts also agree with the terminal volume listing at its displayed precision. Independent local recomputation verified all 640 unique test indices against the immutable split manifest, the correct count, accuracy and prediction checksum. Checkpoint, dependency, hardware, source and metric hashes are recorded in `reproduction.json`; large artifacts stay at `modal://2be3c68e-skresnet-results/conditional-full-seed42-001/`. The final execution hash is also taken after the wrapper closes; the metrics file sampled the first-wrapper record, preserved separately in Git before overwrite. The log hash in the ledger is taken after the log closes: the metric file's embedded log hash was sampled before its own final print and describes that earlier snapshot. No training behavior changed to resolve this reporting detail. The earlier conditional-independent-reviewer (GPT-6 using Codex, exact versions unavailable) took over terminal monitoring, evidence collection and this independent numerical/report audit; the original master agent remains the training executor in run attribution.

## Historical conclusion assessment (initial larger reconstruction)

The central claim of simultaneously achieving 100% accuracy with fewer parameters and operations is not established by this attempt. The documented reconstruction produced 55.15625% accuracy with 28.53M parameters and 143.947G counted operations; it does not recover the claimed 100%, 12.34M and 62.50G.

The paper does not identify the exact executable architecture. Our larger declared reconstruction cannot serve as a controlled refutation of the unavailable author model. The requested parameter-sized revision is a new, explicitly documented architectural assumption. It tests whether a reconstruction closer to the published capacity supports the reported recognition conclusion; it does not overwrite this larger model's result.

This assessment uses the existing completed runs; no training, protocol or numerical-agreement criterion was changed.


## Parameter-sized reconstruction (completed)

The revised architecture retains the paper's grouped selective-kernel bottlenecks, Mish activation, max representation pooling, 32 frames, Ranger, effective batch 128 and 1,000 optimizer steps. The existing preprocessing, seed-42 class-balanced 60/20/20 split, validation-only checkpoint selection and fixed-seed primary test remain the same as above. Only spatial stage depths and temporal width change: timm 1.0.22 `skresnext50_32x4d` with `[1, 2, 2, 1]` blocks, followed by three cited TCN blocks of width 224, kernel 3 and dilations `[1, 2, 5]`. Their receptive field is 33 frames. Original SK full-input branches and its attention average pooling remain; max pooling applies to the representation, consistent with retaining the paper's attention equation.

An architecture-only CPU audit measured **12,222,880 parameters**, **0.949% below the reported 12.34M**. Spatial features account for 9,617,920 parameters, the temporal module for 2,590,560 and the classifier for 14,400. Selection was fixed before new validation or test scores. The grouped bottleneck SK design was prioritized over a simpler basic-block SK18 alternative; the shorter [1,2,2,1] stage stack preserves more central blocks, and width 224 is a conventional multiple of 32 within 1% of the target. Width 232 would match the total more closely (12,343,752), but was not selected merely to fit the last parameter digits. The audit retains all 16 depth/width counts for transparency; no accuracy-driven architecture search is permitted. Matching the count by construction is not evidence of recovered author code or an independent reproduction of the efficiency claim.

The completed preflight trained seven real effective-batch updates, instantiated a fresh model and Ranger optimizer, verified every restored state tensor exactly, took a real resumed update, and evaluated 64 held-out samples. It measured 13.303 GB peak allocated GPU memory, 0.13210 seconds per warm microbatch and **68.3473G counted operations** (9.36% above the paper's 62.50G; unsupported operators retained). The 102.62-second preflight forecast approximately two GPU-hours for the full run, within a five-hour ceiling. A durable per-run claim ties source hashes and the Modal function call to an immutable deadline. Provider recovery requires an existing checkpoint, permits at most three execution segments and never starts new training from initialization. A process watchdog covers setup, training, collection and final output commit. Logs and execution records are preserved separately for every segment.

The additional ceiling is six GPU-hours / CHF 24 across the revision, separate from the completed earlier attempt. A cancelled 29-second app lifecycle is conservatively counted in this allowance although no native training output exists. The preflight is capped at 30 minutes / CHF 2, and any full run at five hours / CHF 20. Limits are ceilings; Billed usage is reconciled below. The original five-hour attempt and consumed resume remain closed.

```bash
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/size_audit_modal.py
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/paper_sized_modal.py --mode preflight --run-id paper-sized-preflight-002
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/xu-2023-skresnet-tcn/scripts/paper_sized_modal.py --mode full --run-id paper-sized-full-seed42-001
```

The new implementation/execution/reporting agent is GPT-6 using Codex; exact model and application identifiers were not exposed. The orchestrator independently reviewed the source and preflight before full launch. Their scopes are recorded separately in `reproduction.json`. Only permitted run evidence is redistributed.


## Final result and conclusion for the parameter-sized model

| Quantity | Paper | This reconstruction | Difference |
|---|---:|---:|---:|
| Parameters | 12.34M | 12.222880M | −0.117120M |
| Counted operations | 62.50G | 68.347287552G | +5.847287552G |
| Primary test accuracy | 100% | 524/640 = 81.875% | −18.125 percentage points |
| Deterministic test diagnostic | Not reported | 81.40625% | Not assessed |

All 1,000 updates and 20 validation passes completed. The earliest maximum-validation checkpoint was step 1000 (validation accuracy 81.5625%). Only then were the two test paths evaluated. Primary prediction indices exactly match the 640 unique held-out records; every class contributes ten test videos and none overlaps the training or validation split. Independently recomputed correct counts and accuracy match native output exactly.

The requested capacity adjustment improved accuracy from the earlier 55.15625% to **81.875%**, an increase of **26.71875 percentage points**. It still falls **18.125 points below the paper’s 100%** and below every Table 4 baseline accuracy (98.20–100%). The capacity-constrained model did not reach the reported accuracy. The claim for the original architecture remains unassessed.

The compact model meets the requested approximate parameter budget. Its measured counts are below the totals printed for Table 4 baselines, but the parameter budget was selected by construction and operation-count conventions are not known to be identical. Baselines were not rerun. The paper’s (2+1)D-SLR citation discrepancy (98.2% versus 98.7% in the source abstract) remains documented; our recognition result is below both values. No further human action is required to finish this attempt, and no architecture or optimizer choices were changed to seek a better score.

Run `paper-sized-full-seed42-001`, app `ap-w8cKY5RzlyHvHHSKx7ODbY`, call `fc-01M41FTN7PF1YX24MECYTZY6ME` completed from 2026-10-03T18:18:46.572982+00:00 to 2026-10-03T19:36:38.811529+00:00 in one execution segment, with no provider recovery. The overall wrapper interval was 4,672.24 seconds (**1.29784 A100 80GB GPU-hours**), including staging, training and evaluation. Native peak allocation was 13.179 GB; warm microbatches averaged 0.12828 seconds. Estimated full-run cost is **CHF 4.54**, derived from the prospective CHF 7/two-hour forecast. Billed usage is reconciled below; startup and final hashing/commit after the execution timestamp are excluded from this interval. The original five-hour deadline and additional six-GPU-hour/CHF 24 ceiling were not reset or exceeded.

All **15 closed artifact payloads (313,477,169 bytes)**, including both checkpoints, were downloaded and independently SHA-256/byte-count verified against the final wrapper manifest. The committed `artifacts/paper-sized-terminal-verification.json` records this audit. Source hashes match the reviewed prelaunch commit, the complete 20-entry validation history selects the reported checkpoint, and the dataset manifest pin matches exactly. The wrapper’s closed-log hash supersedes the earlier console snapshot embedded in native metrics. Secondary accuracy has a native raw metric but no saved per-example predictions, so no independent secondary recomputation is claimed. Large evidence remains at `modal://2be3c68e-skresnet-results/paper-sized-full-seed42-001/`.

Setup diagnostics are preserved: an initial count-audit module import failure; a cancelled 29-second app after a failed per-run ledger append; and a local preflight CLI syntax failure fixed before any remote preflight-002 execution. Cancelled-app records use exit-code sentinel `-1` for an unobserved native exit, with explicit native status `null`; they do not invent a process return code. The new GPT-6/Codex agent executed and reported this revision; the root orchestrator independently reviewed the source before launch. Earlier executor attribution remains separate.

## Author and team contact

**Decision:** `pending_human`. The authors can identify the Table 4 architecture, LSA64 evaluation protocol and comparison-row provenance. The completed capacity-calibrated reconstruction leaves those historical details unresolved.

Draft questions for the study's [author email template](https://docs.google.com/document/d/1sGFp4CN1c-r4TfG3TN2GlYelf0ejPdMQ_ouGpjIH3xw/edit?tab=t.uhqyw88pivx5):

1. Could you share the exact SKResNet stage depths, widths and groups, TCN channels, kernels and dilations, and the input shape and operation-counting convention used for the Table 4 model? We approximated the missing dimensions with a grouped SK backbone and a three-block TCN sized against the published parameter count. (`architecture`, `parameter-sized-architecture`, `conditional-temporal`)
2. Could you share the LSA64 file or signer assignments, keyframe selection and evaluation transform, and how the reported checkpoint was selected? We assumed a seeded per-class split, grayscale frame-difference peaks with uniform fill, and the earliest best validation checkpoint. (`architecture`, `conditional-keyframes`, `conditional-split-training`, `conditional-input-augmentation`)
3. For each comparison row in Table 4, which parameter, FLOP and accuracy values were copied from another source and which were measured for this paper? We left unidentified cells unresolved. For remeasured cells, could you identify the input, checkpoint and split? (`comparison-provenance`)

The draft clarification questions await a study team member's decision and send.

## Guesses and deviations

- `conditional-backbone` — Use timm 1.0.22 skresnext50_32x4d, the grouped model equivalent to the original SKNet-50 reference, with random initialization, 224-square input, max spatial pooling and Mish. Its size is not chosen to match 12.34M parameters or 62.50 GFLOPs. This is not the missing author architecture.
- `conditional-temporal` — Use the cited pinned TCN TemporalBlock three times: width 256, kernel 3, sawtooth block dilations 1/2/5 and dropout 0.2. Mish replaces ReLU as described in the paper. Temporal max pooling feeds a 64-class classifier.
- `conditional-keyframes` — Bilinear resize to 224-square RGB; mean absolute grayscale frame differences; three-frame moving average; select the strongest 32 local maxima in chronological order. Fill shortages uniformly, then repeat the last frame if the video has fewer than 32 frames. Smoothing, resizing and filling are declared interpretations.
- `conditional-split-training` — Seed 42 per-class 60/20/20 split gives 1,920/640/640 videos. Ranger at learning rate 0.0001 uses library defaults. Interpret 1,000 iterations as optimizer steps, with effective batch 128 accumulated over 32 microbatches of four videos. BatchNorm sees 128 frames per microbatch, an explicit protocol deviation. Validation every 50 steps selects the earliest best checkpoint.
- `conditional-resume` — Validate every 50 steps. Atomically save training state every 60 steps (four complete training epochs), and at termination. Embed the selected best model in the resume state so an interrupted later checkpoint cannot be reused accidentally. Seven exact-effective-batch preflight steps exercise Ranger Lookahead synchronization at step six, followed by state reload and another optimizer step.
- `conditional-input-augmentation` — Scale RGB to [0,1] and normalize with ImageNet means (0.485,0.456,0.406) and standard deviations (0.229,0.224,0.225), without pretrained weights. Flip whole videos horizontally with probability 0.5 during training and primary test evaluation. Validation is unaugmented. Test seed 314159 was fixed before scores.

- `parameter-sized-architecture` — Stage depths [1, 2, 2, 1] and TCN width 224 were selected before training to approximate the published parameter budget. The measurements are conditional.

## Noncompliance

- `cache-setup-unrecorded` — The retained run entries do not establish the required shared cache mount and environment. AGENTS.md requires the shared Hugging Face cache and both cache environment variables. Affected runs: `data-preflight-001`, `data-preflight-002`, `data-preflight-003`, `data-preflight-004`, `conditional-data-001`, `conditional-preflight-001`, `conditional-full-seed42-001`, `paper-sized-audit-001`, `paper-sized-audit-002`, `paper-sized-preflight-001`.

## Modal billing reconciliation

Modal billing attributes 4.1315 GPU-hours and USD 14.0076 in app charges to the retained GPU runs. The run ledger lists per-run amounts, app IDs and the billing query. Earlier timing figures describe execution intervals and earlier forecasts describe reservations. GPU-hours use the current hourly rate for each billed GPU type, assuming that rate also applied during the run. Separate CPU-only apps and shared storage are outside this subtotal.

For `paper-sized-preflight-002`, `paper-sized-full-seed42-001`, the recorded launcher SHA-256 matches the source that mounts and configures the shared cache.

## Evidence verification (2026-11-23)

Retrieved 2 retained result files through the `repro-sign` wrapper and verified each SHA-256 against the run ledger. Verified the raw metric files for the two conditional runs, including accuracy, parameter count, and operation count. The audit used the retained outputs and did not execute a model.
