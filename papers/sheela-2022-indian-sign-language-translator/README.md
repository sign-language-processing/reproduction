# Sheela et al. 2022, Indian Sign Language Translator: reproduction

**Paper ID:** `d69ec754fb26da9d1061213a3e9896151773d4fc`

**Citation:** Sheela, K. A., Kumar, C. A., Sandhya, J., Shaik, N. B., Ravindra, G. (2022). Indian Sign Language Translator. 2022 IEEE International Symposium on Smart Electronic Systems (iSES), pp. 7-12. doi:10.1109/iSES54909.2022.00015

**Paper:** https://doi.org/10.1109/iSES54909.2022.00015 · **Code/artifacts:** none published by the authors; the code of the paper's reference [6] serves as the implementation of unstated steps.

**Preference level:** 3

**Pipeline status:** `insufficient_information` — the pipeline ran end to end for all five rows of Table IV, but only under guessed protocol details, so no target counts as produced

**Numerical agreement:** `not_assessed`

**Attempt date:** 2026-11-26 to 2026-12-14

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
| `reproduction-agent` | Fable 5.2 (`claude-fable-5-2`) | Claude Code 2.1.332 | Assignment ingestion, data gating, the first dataset population code and its execution (populate-dataset-1). | Session metadata on 2026-11-26 names the model 'Fable 5.2' with model ID 'claude-fable-5-2'; 'claude --version' printed '2.1.332 (Claude Code)'. |
| `full-dataset-agent` | Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.337 | The download job for the complete archive (populate-dataset-2); the Table IV target ledger and source search; the pipeline (modal_app.py, patches) and its preflights; execution of full-1 and full-2; evaluation, the evidence job and this report. | Session metadata on 2026-12-08 names the model 'Opus 5.5' with model ID 'claude-opus-5-5'; 'claude --version' printed '2.1.337 (Claude Code)'. |

Run `populate-dataset-1` records `agent_ids: ["reproduction-agent"]`; runs `populate-dataset-2`, `full-1` and `full-2` record `agent_ids: ["full-dataset-agent"]`.

## Scope and target contract

The queue record asks for **Table IV** ("ISL recognition system training results", p. 11). It holds 15 numbers, all in scope and none copied from other work: for five CNN configurations (batch size / training steps 200/4000, 500/4000, 1000/4000, 1000/7000, 1000/10000) the CNN accuracy, and the LSTM accuracy after 75 and after 100 epochs at LSTM batch size 32.

The system (Secs. IV-V): video frames, MediaPipe Hands to keep only the hands, Inception v3 for spatial features, an LSTM for temporal features, on the authors' own recordings of 76 Indian Sign Language signs. The speech and animation parts of the paper are not evaluated in Table IV and are out of scope.

Decisions taken at human gates, recorded in `reproduction.json.gates`:

| Gate | Type | Decision |
| --- | --- | --- |
| `isl-data-cloud-use` | data | A study team member supplied a copy of the team's internal Google Drive folder of the dataset and instructed its upload to the shared `datasets` Volume in the repro-sign Modal workspace. |
| `islt-protocol` | protocol | A study team member decided: (A) run the code of reference [6] for every step the paper leaves unstated, adding only the MediaPipe step; (B) per sign 10 random test videos (seed 0), identical files on one side; (C) black out everything outside the detected hand regions; (D) status `insufficient_information`, values are conditional evidence; (E, after the preflight) feed each video's frames to the LSTM in time order. |

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| `paper-pdf` | https://doi.org/10.1109/iSES54909.2022.00015 | `60bf8465720d05bac814d922d607f695cf70e1f9828e313fc1bc53c534df6658` | Targets and the only description of the method. |
| `template-repo` | https://github.com/hthuwal/sign-language-gesture-recognition | `23419bb6193a601f2165063d9bc8b51f7a48004a` | Code (MIT) of reference [6]: retrain.py, predict_spatial.py, rnn_train.py, rnn_eval.py. Not the authors' code. |
| `inception-v3-hub` | https://tfhub.dev/google/imagenet/inception_v3/feature_vector/1 | saved_model.pb `f9cdc9e09de8e781ed11bdba9345dbaa1119d9e6cdb43cd8ce846872209331a5`; variables hash in `reproduction.json` | ImageNet Inception v3 that retrain.py loads by default. |
| `ngc-tf1-image` | nvcr.io/nvidia/tensorflow:23.03-tf1-py3 | `sha256:9882254598d633bb2d6104787b5ea0bcb47b97aa56934192c28dc98ff7f6386a` | TensorFlow 1.15.5 for the template's TF1 and tflearn code. |

**Search for published code (2026-12-08).** No code from the authors was found:

- Paper PDF, all pages: no code, data or supplement link.
- Web searches for the title with 'Sheela Inception v3 LSTM mediapipe github' and for the project name in the acknowledgement ('SignXter', 'hierarchical LSTM', 'JNTUH'): unrelated projects only.
- GitHub repository search for 'indian sign language translator inception lstm' and for 'SignXter': no results.
- Reference [6] (Springer 978-981-10-7566-7_63) links its code, `template-repo`. Its retrain.py exposes `--how_many_training_steps` (default 4000) and `--train_batch_size`, and its LSTM defaults to batch size 32, exactly Table IV's columns. Table IV's LSTM accuracy changes with every CNN row, which only the template's 'Approach 1' (the CNN's per-frame class probabilities as LSTM input) can produce. This is why gate `islt-protocol` adopted it; nothing confirms that the authors used it.

## Results

No target is marked produced. The values below are **conditional evidence** from run `full-2`, under the guesses listed further down, as decided at gate `islt-protocol` before any training run. CNN accuracy is retrain.py's final test accuracy on 61,203 frames of training videos; LSTM accuracy is rnn_eval.py's accuracy on the 760 held-out test videos.

| CNN batch / steps | CNN (paper) | CNN (this run) | LSTM 75 ep. (paper) | LSTM 75 ep. (this run) | LSTM 100 ep. (paper) | LSTM 100 ep. (this run) |
| --- | --- | --- | --- | --- | --- | --- |
| 200 / 4000 | 64.6 | 59.9 | 73.13 | 58.16 | 82.34 | 66.58 |
| 500 / 4000 | 64.7 | 59.8 | 78.89 | 57.24 | 86.55 | 64.34 |
| 1000 / 4000 | 64.9 | 59.9 | 78.60 | 59.34 | 90.13 | 66.71 |
| 1000 / 7000 | 70.5 | 66.5 | 75.65 | 67.24 | 87.65 | 68.55 |
| 1000 / 10000 | 79.8 | 70.4 | 96.26 | 70.92 | 94.26 | 72.37 |

Target IDs are `row1-cnn-accuracy` to `row5-lstm100-accuracy`; each points to its row's `metrics.json` and log artifact. One run per configuration; the paper reports no seeds.

## How to repeat this

From the repository root, with the Modal CLI in the active Python environment:

```bash
# Data (needs the FileSender link in Modal secret isl-jntuh-2022-download, key DOWNLOAD_URL)
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/sheela-2022-indian-sign-language-translator/modal_app.py::download
# Disposable preflight: 3 signs x 6 videos, 50 CNN steps, 2 LSTM epochs
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/sheela-2022-indian-sign-language-translator/modal_app.py::preflight
# Full run: split, frames, all five rows (skips finished steps)
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run --detach papers/sheela-2022-indian-sign-language-translator/modal_app.py::full
# Hashes of every retained output and the TF1 pip freeze
.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh run papers/sheela-2022-indian-sign-language-translator/modal_app.py::evidence
```

`data.sh` is the earlier upload path from a local copy of the team's internal Drive folder (run `populate-dataset-1`); the complete data come from `download`.

## Data provenance and permissions

- **Dataset:** the authors' ISL recognition recordings (queue dataset `7oxf5j4at0gso5k`), at `/datasets/isl-jntuh-2022` on the shared `datasets` Volume. Not public; the queue records a data use agreement, permission to reproduce and permission to release model weights, and no licence.
- **First copy (populate-dataset-1):** the study team's internal Google Drive copy held only 829 videos in 19 sign folders (57 of 76 folders empty), because videos were lost when the data was transferred within the team; the upload matched Drive's MD5s.
- **Complete copy (populate-dataset-2, 2026-12-08):** a data team member who still had the owners' full copy shared it through a FileSender link to one zip, 67,407,910,787 bytes, SHA-256 `0bcfeeaa699db200ca5a16363f719706214a66f4f67c60e167539f7f15f8cc2d`, downloaded on Modal with every member's CRC checked. It holds 3,801 MP4 videos in 76 folders ('bye' 49, 'c' and 'nice to meet you' 51, all others 50) and one `.DS_Store`. `MANIFEST.sha256` SHA-256 `685630100717a89d67f9456757da2a0b5207f80ae3fc3fe329e695ae306f94be`. The link is a credential and is not recorded.
- **Duplicates:** 52 groups of byte-identical videos (110 files) exist, each inside one sign folder; the split keeps each group on one side.
- **Split:** 3,041 training and 760 test videos; `split.json` SHA-256 in `reproduction.json`. Signer identity is not recoverable from file names, so the split is not signer-independent.

## Environment and patches

- **Frames:** study base image `ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291` plus simple-video-utils 0.7.4, av 18.1.1, mediapipe 0.10.18; CPU containers.
- **CNN, predictions, LSTM:** `nvcr.io/nvidia/tensorflow@sha256:9882254598d633bb2d6104787b5ea0bcb47b97aa56934192c28dc98ff7f6386a` (TensorFlow 1.15.5+nv23.03, Python 3.8) plus tflearn 0.5.0, tensorflow-hub 0.12.0, scikit-learn 1.0.2, tqdm 4.66.5; `template-repo` at `23419bb` with two patches. A10G for retrain.py and the LSTM, CPU containers for predict_spatial.py. The pip freeze is an artifact (`full-2-pip-freeze-tf1`).
- `patches/01-rnn-train-epochs.patch`: rnn_train.py takes `--epochs` (it hard-codes 10; Table IV uses 75 and 100).
- `patches/02-predict-spatial-frame-order.patch`: predict_spatial.py sorts each folder's frames by (video, frame number). Behavior-changing; gate `islt-protocol` (E).
- Glue, not template changes: the MediaPipe frame step replaces the template's colour segmentation; predict_spatial.py runs once per sign folder and the 76 outputs are joined in sorted sign order; rnn_train.py's save prompt is answered with `yes y`.

## Execution evidence

| Run | Kind | Modal app IDs | Wall time (UTC) | GPU-hours | Cost (USD) | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| `populate-dataset-1` | data | `ap-7yacPO87dc6x01tNjH0hCQ` | 2026-11-26 13:54-14:12 | 0 | not recorded (ceiling 2) | 829 videos from the Drive folder |
| `populate-dataset-2` | data | `ap-ajPf8r2vcHZXgEKaw9eAEz`, `ap-t5g8TG17s1vC86Aoq7SYck` | 2026-12-08 09:55-11:37 | 0 | 1.00 | complete archive, 3,801 videos |
| `full-1` | full | `ap-KiOgipdfk3NwY7PU8eiK1E` | 2026-12-08 17:10-17:18 | 0 | 2.82 | interrupted: local client lost its network; retried |
| `full-2` | full | `ap-bTivbnlwE84unChq2EAuCN` | 2026-12-10 13:36-19:47 | 9.80 | 50.87 | all 15 values |

Disposable preflights on 2026-12-08, not retained as runs (USD 0.77 together): `ap-AUOkan69jvShnNPPO6TNE4`, `ap-mAvBFxbkZpQwtAShmVph9k`, `ap-SshgmG6YCL5sSMhTq5IzxB`, `ap-ZeTivpM1PuhxQHNVPkkXXh`, `ap-7ZK9XX8FjaAw3kGj7Tu7T3`, `ap-GnMULaxhB9VcUeAfO9iX2I`. Evidence job on 2026-12-14: `ap-paWu7JQEs6M4kZz8yEpk5N` (about USD 0.01). Total for this paper: about USD 56.

Outputs live on the Modal Volume `sheela-2022-results`; `reproduction.json.artifacts` lists 65 of them with SHA-256 and size (per row: metrics, logs, the retrained graph, frame predictions, LSTM predictions; the split; the bottleneck archive, 14.1 GB; the Inception v3 module; the pip freeze).

## Guesses and deviations

- `implementation-basis` (guess): unstated steps follow `template-repo` (retrain.py final-layer retraining, learning rate 0.01, 10 % validation and 10 % test frames by file-name hash; per-frame class probabilities; one 256-unit LSTM; 201 frames per video).
- `video-split` (guess): per sign 10 random test videos, seed 0, identical files on one side; not signer-independent.
- `mediapipe-output` (guess): pixels outside each detected hand's landmark box, enlarged by 20 % per side, set to black; grayscale JPEG at full resolution.
- `accuracy-definitions` (guess): CNN accuracy on frames of training videos (retrain.py); LSTM accuracy on held-out test videos (rnn_eval.py).
- `dataset-counts` (paper deviation): 3,801 videos as shipped instead of 76 x 50; duplicates kept.
- `frame-order` (code deviation): frames reach the LSTM in time order; the unpatched template uses filesystem listing order.

## Noncompliance

- `cost-ceiling-exceeded`: run `full-2` cost USD 50.87 against its declared ceiling of USD 50. Nothing in the pipeline stopped it at the ceiling; CPU and memory for 760 prediction containers cost about twice the USD 30 estimate.

## Attempts, failures, and dead ends

- The team's internal Drive copy was incomplete (829 of 3,800 videos) after an internal transfer; a data team member then shared the owners' full copy.
- The first download launch requested 100 GiB of ephemeral disk; Modal's minimum is 512 GiB, so it was refused before anything ran.
- FileSender ignores most byte ranges, so the download cannot resume and the archive index could not be read remotely.
- Preflight: predict_spatial.py's `np.squeeze` breaks a 1-frame last batch (201 frames per folder at batch 100); full-run folders never hit that, and the preflight used batch 64.
- Preflight: an early version of this pipeline treated a step as done once its log existed, even after a failure; logs now appear only on success.
- Preflight: name-sorted listing on the Volume fed frames as 0, 1, 10, 100, ...; this led to gate decision (E).
- `full-1`: the local entry point blocked on the pipeline, so a local network failure stopped the detached app; the entry point now spawns the pipeline.

## Candidate flags, ethics, and human evaluation

The queue flags potential ethical concerns. The videos show signers' faces and were recorded by the authors; the queue records a data use agreement and permission to reproduce. The copy stays private to the study's Modal workspace; no frames, videos or features are committed or published. No human evaluation is involved.

## Author and team contact

Decision: `contacted`. After run `full-2`, the authors were asked to clarify every guess behind gate `islt-protocol` and to share the code. No reproduced value was disclosed.

Contacts:

- `data-access-1` (data access, before the attempt): a member of the study's data team requested the dataset from its owners, who provided it in full under a data use agreement. It made the attempt possible. No results were disclosed.
- `author-protocol-questions-1` (post-attempt clarification, sent 2026-12-14 by a study team member to the paper's authors): five questions on the video split, the MediaPipe output given to Inception v3, the definitions of both accuracies, the use and settings of reference [6]'s code, and the dataset version, plus a request for the code. No results were disclosed. No reply as of 2026-12-14; nothing has changed yet.
