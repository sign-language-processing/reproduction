# Bejarano et al. 2022, PeruSIL: reproduction

**Paper ID:** `bce54ad9184fec6b5ad3787855ebf94ca1f0af64`

**Citation:** Bejarano, G., Huamani-Malca, J., Cerna-Herrera, F., Alva-Manchego, F., Rivas, P. (2022). PeruSIL: A Framework to Build a Continuous Peruvian Sign Language Interpretation Dataset. Proceedings of the 10th Workshop on the Representation and Processing of Sign Languages (sign-lang@LREC 2022), pages 1-8.

**Paper:** https://aclanthology.org/2022.signlang-1.1 · **Code/artifacts:** https://github.com/gissemari/PeruvianSignLanguage (pinned to `0aabaeda93551e982496e9ae075175437cfdbfdb`); AEC release on the PUCP data portal, hdl:20.500.12534/HDOAGH

**Preference level:** 1

The authors' code runs unchanged. This attempt adds the Modal container, the data preparation script `prep.sh` that calls their scripts with their arguments, and entry points.

**Pipeline status:** `complete` — all 48 Table 2 values were produced by the authors' training and prediction code

**Numerical agreement:** `does_not_agree` — we compared each mean with the paper's seed standard deviation. AEC means are below the paper in 22 of 24 cells, by 0.8 to 19.7 points; at learning rate 1e-5 they are 7.6 to 19.7 points below. PUCP-DGI means differ by -12.8 to +10.4 points, with no consistent direction. Several AEC differences exceed both our seed standard deviation and the paper's, so the table as a whole does not agree. Two known data differences apply to every value, see `aec-holdout` and `pucp-test-set`.

**Attempt date:** 2026-12-14 to 2026-12-17

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
| `reproduction-agent` | Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.337 | Assignment ingestion, target resolution, source search and data comparison, dataset population, Modal entry points, execution of all runs, evaluation and this report | Session metadata names the model and model ID; `claude --version` printed `2.1.337 (Claude Code)` in the same session. Every run's `agent_ids` is `reproduction-agent`. |

## Scope and target contract

**What we reproduced.** The assignment came from the study queue. The queue text was "Our model reaches up to 80.3% of accuracy among a minimum of five classes (signs) AEC dataset, and 52.4% in a second dataset". A study team member set the scope to all of Table 2: 24 configurations × 2 columns = 48 targets.

**Configurations.** The 24 configurations combine:
- CNN: rn18 or rn34
- sequence length: 10 or 15
- learning rate: 1e-4, 1e-5 or 1e-6
- temporal stride: 1 or 2

**Model.** The model is the authors' adaptation of the ChaLearn 2021 VTN_HCPF (`3.Classification/ChaLearn-2021-LAP`). It is trained on the five AEC signs PENSAR, VER, SENTIR, DECIR and HACER (labels 0 to 4).

**Metrics.**
- **"F1 micro AEC (%)"** is `BestValF1-Micro` from the authors' `train.py`, computed with torchmetrics F1 (micro). It is measured on the 22-instance AEC hold-out, which also selects the checkpoint. The authors' summary CSVs show this; the paper does not say so.
- **"F1 micro PUCP-DGI (%)"** is the `F1-micro` that `predict.py` writes for PUCP-DGI, using the AEC-trained model.

**Seeds and aggregation.** Each cell is the mean ± sample standard deviation over seeds 11, 21 and 31.

**Checkpoint rule.** The checkpoint is `bestLoggedModel.ckpt`, as in `experiments.py`. Its `ModelCheckpoint` has no monitor, so it keeps the last epoch. EarlyStopping on `val_accuracy` with patience 2 decides when training ends.

**Check of the authors' artifacts.** The authors' `summaryGissella.csv` and `summaryGissella34.csv` (commit `20de7375a5`, 2022-01-15) reproduce all 24 sequence-length-15 cells of Table 2 to one decimal. No stored results exist for the 24 sequence-length-10 cells. The paper's scores are its own runs, not copied baselines.

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| Paper PDF | https://aclanthology.org/2022.signlang-1.1.pdf | `b885c048fcbfcc436ce6389633f7a1d859e28ee12e2310c303f99c5c80702331` | Targets (Table 2) and method; byte-identical to the sign-lang@LREC copy |
| Published code | https://github.com/gissemari/PeruvianSignLanguage | `0aabaeda93551e982496e9ae075175437cfdbfdb` (2022-01-18) | Segmentation, MediaPipe keypoints, samples, split, ChaLearn model, `train.py`/`predict.py`; raw AEC and PUCP-DGI videos and SRTs |
| AEC data release | https://datos.pucp.edu.pe/dataset.xhtml?persistentId=hdl:20.500.12534/HDOAGH | five files, SHA-256 in the data table | Official AEC release (July 2022) |

**Why this commit.** It is the first commit after the Table 2 experiments, which were committed between 2021-12-30 and 2022-01-15. The repository kept changing until 2024.

**The portal release.** Its raw videos and SRT files are byte-identical to the repository's (compared by git blob hash). Its segmented clips, keypoints and `dict.json` come from a later version of the pipeline, so we rebuilt everything from the raw videos with the pinned code.

**Weights.** No released weights exist; training starts from the ImageNet ResNet weights that torchvision downloads.

## Results

Each reproduced value is the mean over seeds 11, 21 and 31. The difference is reproduced minus original. The raw values for every seed are in `full-1-summaries.csv` (artifact `full-1-summaries`, run `full-1`). Each row's ± is the sample standard deviation over the three seeds.

| Target ID | Paper location | System | Dataset/split | Metric + version | Original | Reproduced (± sd) | Difference | Terminal reason / evidence |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `rn18-l10-lr1e4-s1-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-4 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 80.3 | 74.24 ± 6.94 | -6.06 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e4-s1-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-4 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 20.2 | 17.01 ± 8.90 | -3.19 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e5-s1-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-5 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 59.1 | 39.39 ± 6.94 | -19.71 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e5-s1-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-5 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 46.4 | 37.19 ± 20.12 | -9.21 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e6-s1-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-6 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 30.3 | 29.55 ± 3.94 | -0.75 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e6-s1-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-6 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 49.6 | 54.88 ± 4.78 | +5.28 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e4-s2-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-4 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 78.8 | 72.73 ± 7.87 | -6.07 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e4-s2-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-4 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 20.8 | 28.57 ± 18.90 | +7.77 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e5-s2-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-5 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 53.0 | 36.36 ± 4.55 | -16.64 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e5-s2-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-5 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 48.8 | 52.38 ± 17.65 | +3.58 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e6-s2-aec` | Table 2 (p. 6) | rn18 / 10 / 1e-6 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 30.3 | 31.06 ± 5.72 | +0.76 | produced; `full-1`, `full-1-summaries` |
| `rn18-l10-lr1e6-s2-pucp` | Table 2 (p. 6) | rn18 / 10 / 1e-6 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 51.8 | 56.92 ± 2.75 | +5.12 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e4-s1-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-4 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 78.8 | 66.67 ± 18.92 | -12.13 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e4-s1-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-4 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 22.2 | 17.01 ± 7.85 | -5.19 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e5-s1-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-5 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 57.6 | 42.42 ± 11.44 | -15.18 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e5-s1-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-5 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 50.6 | 51.25 ± 15.29 | +0.65 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e6-s1-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-6 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 31.8 | 30.30 ± 5.25 | -1.50 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e6-s1-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-6 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 49.8 | 43.31 ± 10.23 | -6.49 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e4-s2-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-4 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 74.2 | 60.61 ± 20.50 | -13.59 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e4-s2-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-4 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 30.0 | 17.23 ± 6.81 | -12.77 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e5-s2-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-5 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 50.0 | 36.36 ± 4.55 | -13.64 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e5-s2-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-5 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 50.4 | 41.27 ± 17.48 | -9.13 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e6-s2-aec` | Table 2 (p. 6) | rn18 / 15 / 1e-6 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 31.8 | 30.30 ± 5.25 | -1.50 | produced; `full-1`, `full-1-summaries` |
| `rn18-l15-lr1e6-s2-pucp` | Table 2 (p. 6) | rn18 / 15 / 1e-6 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 51.0 | 43.31 ± 14.37 | -7.69 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e4-s1-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-4 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 80.3 | 78.79 ± 5.25 | -1.51 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e4-s1-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-4 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 27.6 | 28.12 ± 16.89 | +0.52 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e5-s1-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-5 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 56.1 | 53.03 ± 10.50 | -3.07 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e5-s1-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-5 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 39.9 | 31.29 ± 10.02 | -8.61 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e6-s1-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-6 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 38.3 | 33.33 ± 7.22 | -4.97 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e6-s1-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-6 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 34.7 | 35.60 ± 20.86 | +0.90 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e4-s2-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-4 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 74.2 | 71.21 ± 18.92 | -2.99 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e4-s2-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-4 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 27.2 | 31.07 ± 16.61 | +3.87 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e5-s2-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-5 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 57.6 | 44.32 ± 9.02 | -13.28 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e5-s2-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-5 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 40.7 | 31.97 ± 12.49 | -8.73 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e6-s2-aec` | Table 2 (p. 6) | rn34 / 10 / 1e-6 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 38.3 | 35.23 ± 3.01 | -3.07 | produced; `full-1`, `full-1-summaries` |
| `rn34-l10-lr1e6-s2-pucp` | Table 2 (p. 6) | rn34 / 10 / 1e-6 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 36.5 | 43.99 ± 9.87 | +7.49 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e4-s1-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-4 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 78.8 | 72.73 ± 9.09 | -6.07 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e4-s1-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-4 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 27.2 | 37.64 ± 13.35 | +10.44 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e5-s1-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-5 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 53.0 | 36.36 ± 15.75 | -16.64 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e5-s1-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-5 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 51.4 | 56.24 ± 10.46 | +4.84 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e6-s1-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-6 / stride 1 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 30.3 | 28.79 ± 2.62 | -1.51 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e6-s1-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-6 / stride 1 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 52.4 | 49.43 ± 9.84 | -2.97 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e4-s2-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-4 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 75.8 | 75.76 ± 2.62 | -0.04 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e4-s2-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-4 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 23.6 | 31.75 ± 6.95 | +8.15 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e5-s2-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-5 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 42.4 | 34.85 ± 9.46 | -7.55 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e5-s2-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-5 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 50.6 | 55.10 ± 9.43 | +4.50 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e6-s2-aec` | Table 2 (p. 6) | rn34 / 15 / 1e-6 / stride 2 | AEC hold-out (22) | F1 micro, torchmetrics 0.6.0 | 33.3 | 25.76 ± 10.50 | -7.54 | produced; `full-1`, `full-1-summaries` |
| `rn34-l15-lr1e6-s2-pucp` | Table 2 (p. 6) | rn34 / 15 / 1e-6 / stride 2 | PUCP-DGI (147) | F1 micro, torchmetrics 0.6.0 | 49.6 | 44.22 ± 7.58 | -5.38 | produced; `full-1`, `full-1-summaries` |

All 48 targets were produced. A study team member classified them as produced and comparable on 2026-12-17, with two data differences recorded:

- `aec-holdout`: our 22 AEC hold-out clips differ from the authors'.
- `pucp-test-set`: our PUCP-DGI test set has 147 instances; the paper's has 168.

**Seed variation.** Seed spread is large: up to 20 points for PUCP-DGI and up to 20.5 points for AEC. The paper reports spreads of similar size.

**Preflight.** Seed 11 of rn18 / 15 / 1e-4 / stride 1 gave exactly the same values in the preflight and in the full run.

**Comparison with the authors' per-seed results.** For the same cell and seed, the authors' summary CSV has AEC 77.3 and PUCP-DGI 22.0; we have 72.7 and 23.8.

## How to repeat this

```bash
# Once per clone; Modal commands go through the wrapper (profile repro-sign)
./setup.sh
W=.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh

# 1. Data: upload the five AEC portal files (downloaded from the PUCP portal) and copy PUCP-DGI from the pinned repository
papers/bejarano-2022-perusil/data.sh /path/to/the/AEC/portal/files

# 2. Data preparation and one training run (writes /results/work and /results/preflight on Volume perusil-2022-results)
$W run --detach papers/bejarano-2022-perusil/modal_app.py::preflight

# 3. All 72 trainings and predictions (Table 2); a training with a DONE marker is skipped
$W run --detach papers/bejarano-2022-perusil/modal_app.py::full

# 4. Collect the summaries
for d in $($W volume ls perusil-2022-results full); do $W volume get perusil-2022-results $d/summary.csv "$(basename $d).csv"; done
```

**Data preparation.** `prep()` checks out the authors' code without its `Data/` folder, extracts the portal archives and runs `prep.sh` with these steps:

1. segment signs from the SRTs (AEC with the fixed 220×220 interpreter crop);
2. extract MediaPipe Holistic keypoints;
3. pick the five-sign samples;
4. split AEC into train and validation, and build the PUCP-DGI test set;
5. extract hand crops and pose flow.

**Resuming.** Each step leaves a marker in `.prep_steps`, and a re-run skips finished steps. A keypoint step that is interrupted starts over, because the authors' script numbers instances as it goes.

**Training.** `train_one` runs the authors' `train.py` and `predict.py` with the arguments of their `experiments.py`. Each mean in the results table is the average of the matching column in `full-1-summaries.csv` over its three seeds, × 100.

## Data provenance and permissions

| Dataset | Version/subset/splits | Source and access date | License/permission and cloud-use basis | Path in Volume `datasets` | Counts / manifest / checksum | Deviations |
| --- | --- | --- | --- | --- | --- | --- |
| `perusil-aec` | PUCP portal release (July 2022); 5 signs, 107 instances, split 85 train / 22 hold-out by the authors' scripts | PUCP data portal, downloaded 2026-12-14 | CC0 1.0 per the portal; mirroring approved at gate `perusil-data-cloud-use` | `perusil-aec/portal` | 2 videos; 2,311 segmented clips; `MANIFEST.sha256` = `696296840b339d272e5cc3394aa9efcf8eebf19c035deab897ba5ae73900be6b` | `aec-holdout`, `mediapipe-version` |
| `pucp-dgi` | 27 videos with sign SRTs from the pinned repository; test only | authors-repo at the pinned commit, copied 2026-12-14 | CC0 1.0 per the PUCP portal; gate `perusil-data-cloud-use` | `pucp-dgi` | 27 videos (790,325,790 bytes), 30 SRT files, 3,686 segmented clips, 147 instances of the five signs; `MANIFEST.sha256` = `edeabaa902b7981c58829b0c35e6a5787d15c1f8b59bc76ba95e92c367728055` | `pucp-test-set`, `mediapipe-version` |

The datasets contain sign language interpretation videos that were published openly under CC0. This attempt involves no new participants.

## Environment and patches

**Container.** The image is defined in `modal_app.py` (`env_image`). It is not the study base image, because the authors' code needs Python 3.9 with torch 1.7.1, and the base image ships a recent NGC PyTorch. It is built as follows:
- `debian_slim` (Python 3.11) with git, libgl1, libglib2.0-0, libarchive-tools and ffmpeg;
- a uv-installed CPython 3.9.7 virtual environment at `/opt/py39`, holding the authors' `enviroment.yml` versions: torch 1.7.1+cu110, torchvision 0.8.2+cu110, pytorch-lightning 1.5.2, torchmetrics 0.6.0, numpy 1.21.2, pandas 1.3.4, scikit-learn 1.0.1, opencv 4.5.4.58, pysrt 1.1.2, scenedetect 0.5.6.1 and av 12.0.0;
- a separate `/opt/mp` environment with mediapipe 0.10.15, used only for `ConvertVideoToDict.py`.

**Hardware.** Training ran on a Modal A10G GPU; data preparation ran on CPU.

**Shared cache.** The shared `huggingface-cache` Volume is mounted at `/cache/huggingface` with `HF_HOME` and `HF_HUB_CACHE` set. torchvision weights land under `TORCH_HOME=/cache/huggingface/torch`. No Hugging Face Hub artifacts are used.

**Patches.** No patches were applied to the authors' code. `prep.sh` adds two kinds of glue:
- `mkdir -p` for `Data/*/Dataset`, because the authors' `createFolder()` uses a non-recursive `os.mkdir` and their own checkout already had these folders;
- copies of `utils/` into the script folders, as their generation scripts do.

## Execution evidence

All runs used Modal profile `repro-sign` (environment `main`), and `reproduction-agent` executed each of them.

| Run ID / agent IDs | Attempt / max | Kind / targets | Platform / hardware | Seed/config | Start/end (UTC) | Exit / terminal state / reason | Failure class | Stop ceilings | Logs/artifacts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `populate-dataset-1` / `reproduction-agent` | 1/1 | data population | Modal CPU; apps `ap-Jyw5WtdGzSsSXAMna026DJ`, `ap-vkb9CcTyNiKsE56SjquUck` | none | 2026-12-14 15:25 to 15:26 | 0 / succeeded / completed | none | declared in record | dataset manifests |
| `prep-preflight-1` / `reproduction-agent` | 1/3 | preflight | Modal CPU + A10G; 5 apps (see record) | rn18/15/1e-4/1, seed 11 | 2026-12-14 15:34 to 17:07 | failed / command_failed | deterministic_code | 12 h, 2 GPU-h, USD 10 | USD 0.73 |
| `prep-preflight-2` / `reproduction-agent` | 2/3 | preflight | `ap-sskCKdv4Nhtck2IRWJiAsN` | same | 2026-12-15 08:52 to 09:11 | 0 / stopped / invalid_run | invalid_run | 12 h, 2 GPU-h, USD 10 | USD 0.15 |
| `prep-preflight-3` / `reproduction-agent` | 3/3 | preflight | `ap-vVdcZ3eNWnqfgMs4j2Mc1c`; CPU 8 for keypoints, A10G for training | same | 2026-12-15 09:12 to 19:56 | 0 / succeeded / completed | none | 24 h, 2 GPU-h, USD 20 | `prep-preflight-3-summary`, `prep-preflight-3-predictions`; 0.139 GPU-h, USD 13.82 |
| `full-1` / `reproduction-agent` | 1/2 | full, all 48 targets | `ap-lWhOXmvTzYZiAibtf6Opix`, call `fc-01MA1NFES1WC96YK6NRR8M07C7`; 72 parallel A10G containers | 24 configurations × seeds 11, 21, 31 | 2026-12-17 09:31 to 09:36 | 0 / succeeded / completed | none | 24 h, 24 GPU-h, USD 60 | `full-1-summaries`; 3.07 GPU-h, USD 5.05 (billing read about 40 min after the run) |

Predictions (`predOutputs.csv`), training logs and checkpoints for every run are kept under `modal://perusil-2022-results/full/`, one folder per training (for example `full_rn18_l10_lr1e-4_s1_seed11`).

**Total cost.** The runs listed here were billed USD 19.75 in total.

## Guesses and deviations

| ID | Kind | Description | Paper says | This attempt used | Basis | Effect | Scope | Status | Evidence | Related IDs | Affects | Dataset IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `five-sign-list` | paper_code_conflict | Which five signs, with which label indices | Sec. 5.2: think, see, feel, say, do/make | PENSAR 0, VER 1, SENTIR 2, DECIR 3, HACER 4 | The pinned commit has no 5-word list; a later `list5.csv` has APRENDER instead of SENTIR; the 2022-01-15 prediction files match the paper | None expected |  | adopted before the runs |  |  | data | perusil-aec, pucp-dgi |
| `mediapipe-version` | code_deviation | Keypoint extractor version | MediaPipe Holistic; `enviroment.yml` pins 0.8.9 | mediapipe 0.10.15 with the unchanged `ConvertVideoToDict.py`, in its own environment | Gate `mediapipe-unavailable` (0.8.9 deleted from PyPI) | Unknown; landmark values differ between versions, changing pose flow and hand crops |  | adopted before the runs |  |  | preprocess | perusil-aec, pucp-dgi |
| `torch-cuda-build` | code_deviation | CUDA build of torch 1.7.1 | torch 1.7.1 for CUDA 10.1, Python 3.9.7 | torch 1.7.1+cu110, torchvision 0.8.2+cu110, uv-installed Python 3.9.7 | Compatibility only (Ampere GPUs need CUDA 11) | None expected beyond floating-point differences |  | adopted before the runs |  |  | train |  |
| `pyav-version` | code_deviation | PyAV behind `read_video` | av 8.0.3 | av 12.0.0 | Compatibility only; 8.0.3 has no wheel | None expected if frames decode identically; not verified frame by frame |  | adopted before the runs |  |  | train, evaluate |  |
| `pucp-test-set` | paper_deviation | PUCP-DGI test set of the five signs | Sec. 5.2.2: glosses of some variants changed by hand; Table 3: 168 instances | Glosses as published at the pinned commit: 147 instances (pensar 105, decir 13, ver 9, sentir 13, hacer 7) | The manual gloss changes are not published | Changes every PUCP-DGI target: 21 fewer instances, all ver or decir |  | adopted before the runs |  |  | evaluate | pucp-dgi |
| `aec-holdout` | paper_deviation | Which 22 AEC instances form the hold-out | `DictToSample.py` seed 52 shuffle, `excel.py` `train_test_split(train_size=0.8, random_state=42, stratify=y)` | The same scripts and seeds: 85 train, 22 hold-out, but numbered in the file listing order of the Modal Volume | Instance IDs follow `os.listdir` order, which the authors did not record | Changes every AEC target and, through training data and checkpoint, every PUCP-DGI target |  | adopted before the runs |  |  | data, evaluate | perusil-aec |

## Noncompliance

None.

## Attempts, failures, and dead ends

- **`prep-preflight-1` (failed).** Four launches failed while building the image:
  - Modal no longer offers Python 3.9;
  - adding Python to `python:3.9-slim` collided with the existing interpreter;
  - mediapipe 0.8.9 has been deleted from PyPI (gate `mediapipe-unavailable`);
  - av 8.0.3 has no wheel (`pyav-version`).

  The fifth launch segmented both datasets, then stopped because the authors' non-recursive `os.mkdir` could not create `Data/AEC/Dataset/dict/`. Fix kept: `mkdir -p` in `prep.sh`, and `prep.sh` made resumable.
- **`prep-preflight-2` (stopped).** Keypoint extraction ran at about 5 clips per minute. Doing both datasets one after the other would have taken about 19 hours, beyond the 12-hour ceiling. A study team member chose separate parallel containers for the two datasets (gate `keypoint-runtime`).
- **`prep-preflight-3` (succeeded).** The keypoint containers restarted three times with no error in the logs, probably preempted, and each restart redid its dataset from the start. AEC keypoints finished at 14:41 UTC and PUCP-DGI at 19:48 UTC. The preflight training then took 3.3 minutes.
- **`full-1` (succeeded).** All 72 trainings ran in parallel; none failed.

## Candidate flags, ethics, and human evaluation

**Queue warnings.** The queue lists copied scores as "no", which matches the paper: Table 2 is its own runs. The queue notes that the abstract says "accuracy" where the main text says F1 micro. Sec. 5.2.1 equates the two for this single-label task.

**Ethics and participants.** The data are openly published (CC0) interpretation videos. No new participants or human evaluation were involved, and no ethics gate was needed.

## Author and team contact

**Decision:** `pending_human`. The authors could identify the AEC hold-out and the PUCP-DGI gloss edits, and both change every target. The questions below were drafted after run `full-1` for a human to decide on and send; none of them includes a reproduced value. Draft questions:

1. Which 22 AEC instances formed the validation set behind Table 2? A list of the clip names, or the train/val label CSV written by `excel.py`, would let us use the same hold-out. Our attempt used `DictToSample.py` (seed 52) and `excel.py` (random_state 42) as published, but instance numbering follows the file listing order of the machine that ran `ConvertVideoToDict.py`. (Related: `aec-holdout`)
2. Which manual gloss changes produced the 168 PUCP-DGI test instances (Sec. 5.2.2)? The published SRT files give 147 instances of the five signs; the edited SRT files, or the list of variant glosses mapped to VER and DECIR, would settle it. (Related: `pucp-test-set`)
3. Which MediaPipe version extracted the keypoints for Table 2? The environment file pins mediapipe 0.8.9, which is no longer installable; our attempt used 0.10.15. (Related: `mediapipe-version`)

No contacts were made.
