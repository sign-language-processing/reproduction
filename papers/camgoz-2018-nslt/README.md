---
license: cc-by-nc-sa-3.0
tags:
  - sign-language-translation
  - reproduction
datasets:
  - rwth-phoenix-weather-2014t
---

# Neural Sign Language Translation reproduction

**Paper ID:** `camgoz-2018-nslt`

This is a faithful run of the authors' published `neccam/nslt` Luong recipe for Camgoz et al., *Neural Sign Language Translation* (CVPR 2018). It targets the Luong row of Table 5, not the separate Bahdanau system in Table 6.

> **Not part of the REPRO-SIGN study sample.** This paper was not among the papers randomly selected for reproduction. The reproduction served as an initial example for the team.

**Preference level:** 2

**Pipeline status:** `complete`

**Numerical agreement:** `agrees` — both in-scope BLEU-4 values were emitted by the published recipe and were reviewed as agreeing with the paper's integer-rounded values; raw differences are reported below.

The authors' full 150,000-step run completed. Its terminal best-model loop selected checkpoint 118,000 on development BLEU-4 and evaluated that fixed checkpoint on both splits.

## Reproduction agents

**Original reproduction agent:** model unknown; application unknown. A 2026-09-10 audit of the [introducing commit](https://github.com/sign-language-processing/reproduction/commit/b4a9ba109b37ccc97e6fa4a0fe9eec2c2800c63c) and [PR #33](https://github.com/sign-language-processing/reproduction/pull/33) (including commits, comments, and reviews) found no execution attribution. The four retained patch headers credit [Codex](https://github.com/sign-language-processing/reproduction/blob/b4a9ba109b37ccc97e6fa4a0fe9eec2c2800c63c/papers/camgoz-2018-nslt/patches/0001-compatibility.patch#L2); the model is unknown, and patch authorship does not establish who executed the runs.

`reproduction.json.agents` preserves the evidence and its limits. Each historical run has `agent_ids: []` and an `agent_attribution_note`; no model or executor has been inferred from the human author or branch name.

## Target

| Split | Metric | Paper | Reproduced | Difference |
| --- | --- | ---: | ---: | ---: |
| dev | BLEU-4 | 10.00 | 10.260990 | +0.260990 |
| test | BLEU-4 | 9.00 | 9.603572 | +0.603572 |

The pinned repository's unsmoothed, case-sensitive, whitespace-tokenized corpus BLEU implementation is used. It prints BLEU-1 through BLEU-4 and returns BLEU-4.

These are the terminal upstream evaluations of checkpoint 118,000, not the final-step checkpoint. Exact values, raw prediction hashes, run IDs, and provenance are in `reproduction.json`.

## Pinned sources

| Item | Source | Role |
| --- | --- | --- |
| Paper | [CVF PDF](https://openaccess.thecvf.com/content_cvpr_2018/papers/Camgoz_Neural_Sign_Language_CVPR_2018_paper.pdf) (SHA-256 `642e088ee56eeaa6aa641bc53438f695a6b5f4942bd0b6bd87e9ae53db41205b`) | Targets and protocol |
| Code | [neccam/nslt at `0695158`](https://github.com/neccam/nslt/tree/06951580b58f04b9cd64efcf61aeca36011031d3) | Authors' training, evaluation, and metric implementation |
| AlexNet initialization | [bvlc_alexnet.npy](https://www.cs.toronto.edu/~guerzhoy/tf_alexnet/bvlc_alexnet.npy) (SHA-256 `1294ef51496c52f2e4879ee3b5e1da22c35d61f3240937491b4469403d5428cc`) | Paper-required ImageNet initialization |

## Data and execution

The run uses RWTH-PHOENIX-Weather 2014T v3 on the shared Modal `datasets` v2 Volume: 7,096 train, 519 dev, and 642 test videos. It uses the shared `huggingface-cache` v2 Volume at `/cache/huggingface`.

The upstream manifests expect MATLAB-resized frame directories. With approval for this reproduction, the retained one-concern patch reads the supplied MP4s using `simple-video-utils`, resizes frames to 227x227 with OpenCV cubic interpolation, and preserves the upstream BGR mean-subtraction convention. This is a documented preprocessing deviation: direct MP4 decode/OpenCV resize is not pixel-identical to the authors' MATLAB resize and intermediate image files.

Run from the repository root with authenticated `repro-sign` Modal access:

```bash
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach \
  papers/camgoz-2018-nslt/scripts/modal_app.py::launch_train
```

The launcher invokes the authors' module directly with its README recipe: four residual 1,000-unit GRU layers, Luong attention, reversed source, batch size 1, Adam 1e-5, seed 285, and 150,000 training steps. The results volume is `camgoz-nslt-results`; a 24-hour Modal segment resumes from the verified upstream checkpoint rather than restarting.

## Retained patches

- `0001-compatibility.patch`: TensorFlow/Python compatibility required to execute the pinned source.
- `0002-alexnet-initialization.patch`: preserves the paper-required ImageNet initialization, which upstream otherwise overwrites with global variable initialization on a fresh run.
- `0003-simple-video-utils.patch`: approved direct-video input path described above.
- `0004-checkpoint-resume.patch`: saves paired resume state with every checkpoint and retains the upstream evaluation cadence over controlled Modal segments.

No datasets, raw videos, outputs, or checkpoints are committed to this repository. The permitted selected checkpoint bundle, hparams, and exact predictions are preserved at [repro-sign/camgoz-nslt revision `7851726`](https://huggingface.co/repro-sign/camgoz-nslt/tree/7851726a660a9441fa8e1817a8818695dee1df8b); the repository's latest revision carries this model card and evidence record. The 503,848,900-byte model data file has SHA-256 `bbace325a51197db547c18493870c5c5a87b289939b7505bd7ce73ed79831a05`.

## Guesses and deviations

| ID | Kind | Description | Paper says | This attempt used | Basis | Effect | Scope | Status | Evidence | Related IDs | Affects | Dataset IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `seed` | `guess` | Random seed. | Not stated | 285, the authors' executable default, although its dropout operators are not globally seeded. |  |  |  |  |  |  |  |  |
| `training-length` | `paper_code_conflict` | Training length, evaluation cadence and checkpoint selection. | "trained until the training perplexity is converged, which took ∼30 epochs on average. We evaluate our models on dev/test sets every half-epoch, and report results for each setup using the model that performed the best on the dev set" (§5) | The pinned README/defaults' concrete 150000-step, development-BLEU-selected executable recipe; selected checkpoint 118000 | Follow the authors' executable recipe |  |  |  |  |  |  |  |
| `video-input` | `code_deviation` | Direct MP4 decoding and OpenCV resize replaces unavailable upstream MATLAB-resized image files; this was an explicitly approved behavior-changing preprocessing deviation. |  | simple-video-utils MP4 decoding at runtime, OpenCV cubic resize to 227x227, RGB-to-BGR conversion | The upstream manifests point to MATLAB-resized 227x227 frame files. With the user's protocol approval, the retained simple-video-utils patch decodes the supplied MP4s at runtime and uses OpenCV cubic resize. RGB-to-BGR conversion matches the upstream OpenCV mean-subtraction convention, but this is not pixel-identical to the unpublished MATLAB resize plus image-file round trip. |  |  | approved | patches/0003-simple-video-utils.patch |  |  | `phoenix-2014t-v3-videos` |

## Noncompliance

None.

## Execution evidence

The structured run policy was backfilled from the pre-migration report (whose
SHA-256 is retained in `reproduction.json`). The launcher’s 24-hour wall ceiling
and the documented 80 GPU-hour ceiling are preserved; declaration time, retry
maximum, and cost ceiling were not recorded and remain explicit unknowns.

The first single-A100 segment reached a verified checkpoint at step 91,000 before Modal's 24-hour function limit. The second segment resumed it without restarting, skipped the 6,132 already-seen examples, trained through step 150,000, and completed the upstream terminal best-model evaluation. The selected checkpoint is step 118,000.

| Segment | Modal app | Terminal state | Duration |
| --- | --- | --- | ---: |
| Initial | `ap-YIhshIz2SxWpZ8ga3jTb6i` | controlled timeout at verified checkpoint | 24 h |
| Resumed | `ap-ndaVyaD00TOsiDttMuXGvX` | exit 0, all target scores produced | 16.17 h |

The source checkpoint, prediction files, and configuration are recorded with immutable Hugging Face revision URLs and SHA-256 hashes in `reproduction.json`.

## Author and team contact

**Decision:** `not_needed_agrees`. Both in-scope targets agree with the published values. No new author contact was made.

No contacts were made.
