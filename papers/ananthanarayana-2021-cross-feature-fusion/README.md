# Ananthanarayana et al. 2021, Dynamic Cross-Feature Fusion for ASL Translation: reproduction

**Paper ID:** `6512dc84b59fddec673c046ff0cad510b2ae253f`

**Citation:** Ananthanarayana, T., Kotecha, N., Srivastava, P., Chaudhary, L., Wilkins, N., Nwogu, I. (2021). Dynamic Cross-Feature Fusion for American Sign Language Translation. 16th IEEE International Conference on Automatic Face and Gesture Recognition (FG 2021). doi:10.1109/FG52635.2021.9667027

**Paper:** https://doi.org/10.1109/FG52635.2021.9667027 · **Code/artifacts:** none found after search.

**Preference level:** 3

**Pipeline status:** `blocked_on_data` — the ASLing data shared with the study are incomplete; the data team has asked the authors again

**Numerical agreement:** `not_assessed`

**Attempt date:** 2026-12-14 (stopped at the data gate before any run)

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
| `reproduction-agent` | Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.337 | Assignment ingestion, target resolution, source search, inspection of the shared data bundle, and this documented stop. | Session metadata on 2026-12-14 names the model 'Opus 5.5' with model ID 'claude-opus-5-5'; 'claude --version' printed '2.1.337 (Claude Code)' earlier in the same session. |

No runs exist.

## Scope and target contract

The queue asks for **Table I** (p. 6): BLEU-1 to BLEU-4 for five systems on the ASLing test set (257 samples), 20 numbers, none copied from other work.

| System | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- |
| ResNet50 features only (R50) | 10.70 | 4.67 | 3.21 | 2.66 |
| OpenPose features only (OP) | 10.23 | 6.79 | 5.8 | 5.36 |
| Optical Flow features only (OF) | 8.95 | 4.70 | 3.39 | 2.86 |
| CFDF | 13.98 | 7.64 | 5.60 | 4.59 |
| CFDF (TL) | 22.39 | 15.96 | 13.56 | 12.25 |

The first three rows are single-feature transformers; CFDF fuses all three features with cross-attention; CFDF (TL) is pretrained on the German PHOENIX data and fine-tuned on ASLing. The paper's German counts (7096/519/642) are those of PHOENIX-2014T, not PHOENIX-2014 as the queue states. Target IDs: `table1-{r50,op,of,cfdf,cfdf-tl}-bleu{1..4}`; all are `not_produced` with reason `data_unavailable`.

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| `paper-pdf` | https://doi.org/10.1109/FG52635.2021.9667027 | `1d1ff2e2faef8580a1811447e16aac67e67e267daf0b01faaea91ad0f43d8d43` | Targets and the only description of the method. |

**Search for published code (2026-12-14).** None found; preference level 3 would apply:

- Paper PDF: no code link; Sec. IV.B: "Please contact the authors for the dataset."
- Web search for the title with 'github code CFDF': the paper (NSF public-access copy, University at Buffalo portal) and unrelated projects only.
- GitHub repository search for 'cross feature fusion sign language translation', 'CFDF transformer sign', 'ASLing', 'ASLing dataset' and the feature combination: one hit, `lipishan/asling-dataset` (created 2026-12-05), an unfinished template website for ASLing with placeholders and no data, terms or code. The same account's two other repositories are different projects.
- GitHub accounts searched by author name: none with related code.

## Results

None. No run was started.

## How to repeat this

Nothing to repeat yet. The record documents the stop at the data gate.

## Data provenance and permissions

- **ASLing**, received through the study's data team (contacts `data-access-1`, `data-access-2`), not uploaded to Modal:
  - `ASL2_preprocessed_III.csv`, SHA-256 `837a2eb6869c12b1d0382c2d8f15863d50b5c49f17fed9ad28b53a1119d3ffdf`: 1,284 rows (= 1,027 + 257), each with caption, gloss, signer folder and a `gloss_frames` list; 7 signer folders; 880 unique captions; no split column.
  - `ASL_dataset.zip`, SHA-256 `49e640a294a45f97400887a284f7c673215c00b03390aec2f39465486c5b3a78`: 57,067 JPEG frames for **1,081** of the 1,284 videos. **203 videos have no frames.** For 1,044 videos the zip holds only part of the frames listed in `gloss_frames`, for 37 exactly those frames. No video files.
  - Licence: the queue records CC BY-NC 4.0 plus terms of use in the data team's Drive folder; the terms are not in the bundle and have not been reviewed.
- **PHOENIX-2014T**, already at `/datasets/rwth-phoenix-2014-t` (provenance in `papers/camgoz-2018-nslt`); needed only for CFDF (TL).

## Environment and patches

None yet.

## Execution evidence

No runs and no Modal apps. Inspection of the bundle used only the zip listing and the CSV.

## Decisions pending

Recorded as open gates in `reproduction.json.gates`:

| Gate | Type | Decision needed |
| --- | --- | --- |
| `asling-complete-data` | data | After the authors reply: use complete data (all 1,284 samples, ideally full videos, and the train/test split), proceed with the 1,081 available samples as a recorded deviation, or stay blocked. |
| `asling-cloud-use` | data | Review the terms of use and confirm upload to `/datasets/asling` and processing in the repro-sign Modal workspace. |
| `table1-tl-scope` | target | All 20 numbers, or the 16 without CFDF (TL), which needs ResNet50, OpenPose and optical-flow features for about 8,000 PHOENIX-2014T videos. |
| `cfdf-unstated-protocol` | protocol | Before any full run: the split, the optical-flow network behind the 2048-d vectors, OpenPose canonicalisation and smoothing parameters, 1D-convolution sizes and the fusion operator, the epoch count within '70-150', checkpoint and decoding rules, the BLEU implementation and tokenisation, and how German-to-English transfer handles the model and vocabulary; whether values under guesses count as produced. |

## Guesses and deviations

None.

## Noncompliance

None.

## Attempts, failures, and dead ends

No run was attempted. The stop follows the inspection of the data bundle described above.

## Candidate flags, ethics, and human evaluation

The queue flags no ethical concerns and no human evaluation. The frames show signers recorded in everyday settings, including dorm rooms (paper Sec. VI); the terms of use are part of gate `asling-cloud-use`.

## Author and team contact

Decision: `third_party_blocker`. The authors hold the complete ASLing data. No protocol questions were sent, because no independent attempt has run.

Contacts:

- `data-access-1` (data access): the study's data team requested ASLing from the authors, a co-author agreed to share it, and data were received into the team's Drive folder. The copy that reached this attempt is incomplete. No results disclosed.
- `data-access-2` (data access, 2026-12-14): the data team, which had not received complete data, asked the authors again. No reply as of 2026-12-14. No results disclosed.
