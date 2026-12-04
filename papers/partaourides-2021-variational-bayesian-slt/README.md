# Partaourides 2021 — Variational Bayesian Seq2Seq for Memory-Efficient SLT — reproduction

**Paper ID:** `dbf0205f1d29b109ad5e29d6824ed965b511598a`

**Citation:** Partaourides, H., Voskou, A., Kosmopoulos, D., Chatzis, S., Metaxas, D.N.
*Variational Bayesian Sequence-to-Sequence Networks for Memory-Efficient Sign Language
Translation.* In: Pattern Recognition. ICPR International Workshops and Challenges 2020,
LNCS 12536, pp. 251–262. Springer (2021). arXiv:2102.06143v1 [stat.ML] 11 Feb 2021.

**Paper:** https://arxiv.org/abs/2102.06143 · **Code/artifacts:** none found after search (see Source provenance)

**Preference level:** 3

**Pipeline status:** `partial` — the Baseline row produced comparable values; the five variational / weight-compression rows were not produced (protocol under-specified) and are retained as conditional evidence.

**Numerical agreement:** `does_not_agree` — under a strict basis: the paper's reported one-decimal precision, since it gives no seeds or variance. The four produced Baseline values (run `train-plain-e400`, length-aware encoder, 400-epoch cap) are close to the paper: dev BLEU-4 16.55 vs 16.3 (+0.25); test 15.91 vs 16.3 (−0.39); dev ROUGE 39.18 vs 40.3 (−1.12); test 38.02 vs 40.7 (−2.68). A reviewer applying a seed-variance tolerance may judge otherwise.

**Attempt date:** 2026-09-08 (Baseline re-run 2026-11-20)

> **Attempt closed 2026-09-30 — final.** Per the assignment instruction ("try the full
> reproduction, but if it requires a lot of debugging, stop and re-evaluate given the
> results"), the attempt was stopped after one round of fixes. All four models trained to
> a dev-BLEU-4 plateau and all 24 numbers were computed, but every row — including the
> well-specified Baseline — is ~4x below Table 1, and the Baseline plateaued rather than
> merely undertrained. The author-contact email listing every missing hyperparameter was
> sent 2026-09-08 and went unanswered for 22 days, so the unspecified variational
> hyperparameters could not be resolved and no further debugging was authorised. The
> reimplementation stands as evidence that the SB-GRU protocol is under-specified; the
> gap on the Baseline row is documented but unexplained.

> **Reopened 2026-11-20 for the Baseline only.** The project coordinator found, while
> migrating guesses (#102), that the encoder ignored `src_len`: right-padded batches went
> through an unpacked `nn.GRU` and the top SB-GRU loop ran over every padded step, so the
> decoder (no attention) received the encoder state *after* the padding. Run
> `drift-plain-prefix` measured it on the retained Baseline checkpoint: in shuffled
> training batches 99% of sentences were padded (mean 13.8 steps) and their final states
> differed from the same sentence encoded alone by a relative L2 of 0.8–1.5 per layer.
> The encoder now packs the lower layers and freezes the SB-GRU state after each
> sentence's true length, as the [10] reference code does (`nslt/model.py`:
> `dynamic_rnn(..., sequence_length=source_sequence_length)`); `drift-plain-lenfix`
> confirms the drift is gone (~1e-4, numerical noise). Retrained with nothing else changed,
> the Baseline went from dev BLEU-4 4.66 to 13.89, and it had not converged at the
> 250-epoch cap. Retrained with the script's default 400-epoch cap (all four models, same
> early stopping), the Baseline reached dev/test BLEU-4 16.55 / 15.91 against the paper's
> 16.3 / 16.3. The cap bound again (best epoch 392), but dev BLEU-4 moved only between
> 16.27 and 16.55 over the last ~20 epochs. Conditionally, GRU_bp now learns (dev BLEU-4
> 15.76 vs 18.4), while GRU_repar and SB-GRU still plateau at ~3.8 as in September, so
> their problem lies elsewhere. Earlier runs are kept as superseded attempts.

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
| `report-maintenance-agent` | Claude Sonnet 5 | unknown | Attempt closure and report maintenance: the 2026-09-30 commits that resolved the author-contact gate and corrected its send date. | `Co-Authored-By: Claude Sonnet 5` trailer on commits [`e000aed`](https://github.com/sign-language-processing/reproduction/commit/e000aed) and [`e8f513e`](https://github.com/sign-language-processing/reproduction/commit/e8f513e). The trailer names no agent application, so the harness is unknown. |
| `length-fix-agent` | Claude Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.329 | 2026-11-20 padding follow-up: drift diagnostic, length-aware encoder fix, runs `drift-plain-prefix`, `preflight-lenfix`, `train-plain-lenfix`, `drift-plain-lenfix`, the four `train-*-e400` runs, the two `eval-*-wc-e400` runs, the four `weights-*-e400` diagnostics, and the report update. | Session metadata (model ID, `claude --version`); commit trailer `Co-Authored-By: Claude Opus 5.5`. |
| `report-update-agent` | Claude Opus 5.5 (`claude-opus-5-5`) | Claude Code 2.1.332 | 2026-11-30 report maintenance and code inspection only: billed usage for `weights-*-e400`, `kl-per-token-scaling`, wording corrections. Executed no runs. | Session metadata (model ID, `claude --version`). |
| `original-reproduction-agent` | unknown | unknown | Implementation of the SB-GRU reimplementation and execution of all six retained runs. | Audited 2026-11-06: the introducing commit [`d492605`](https://github.com/sign-language-processing/reproduction/commit/d492605) and the run commits `b0dcb8f` / `7acaab7` carry no attribution trailer, and [PR #47](https://github.com/sign-language-processing/reproduction/pull/47) does not identify the executor in its body, commits, comments or reviews. |

Mirrors `reproduction.json.agents`. No model or application has been inferred from a human
author or a branch name. Each of the six September runs therefore carries `agent_ids: []` with an
`agent_attribution_note`: the Sonnet 5 trailer appears only on the later attempt-closure commits,
and `AGENTS.md` does not treat a commit coauthor as execution attribution.

## Scope and target contract

`what_to_reproduce` = "Table 1 on page 9". Table 1 ("Performance Metrics") reports Dev and
Test **BLEU-4** and **ROUGE** for six systems on the RWTH-PHOENIX-Weather 2014T
**Gloss2Text** task. 24 numbers → 24 targets (`table1-{system}-{split}-{metric}`).

**System semantics** (paper §4.2): `Baseline` = the Camgoz 2018 [10] Gloss2Text GRU
*without attention*; `GRU_repar` = Gaussian weight-posterior reparameterization on the GRU
non-gate weights only; `GRU_bp` = IBP stick-breaking prior on the non-gate weight utility
indicators only; `SB-GRU` = both (the proposed model); the `,wc` rows re-evaluate the same
trained model after post-hoc weight compression, so only four models are trained.

**Architecture** (paper §4): from [10] — 4 encoder + 4 decoder layers, 1000 units per
layer, GRU, no attention; the last encoder layer is replaced by the proposed recurrent
variant. Adam, lr 1e-5, batch 128, dropout 0.2, "until convergence". Implemented by the
authors in TensorFlow; **reimplemented here in PyTorch** (framework deviation; Eqs. 1–15
are framework-independent).

**Metrics:** the paper says only "BLUE and ROUGE" with no implementation citation. Scored
here with `sacrebleu` (BLEU-4, `tok:13a`, `lc`; signature
`nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.4.3`) and `rouge-score` ROUGE-L F1;
exact upstream implementations unknown (guess).

**Ambiguity / resolution:** target *identity* is unambiguous. The *protocol* for the five
non-baseline rows is not — see the resolved gate `sbgru-protocol` and "Guesses and deviations".
Per the reproduction contract those rows are conditional evidence, not produced targets,
independent of numerical closeness.

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| Paper PDF | https://arxiv.org/pdf/2102.06143 | `5fe99055e474d9109e3d2b75e1b00c56380f82234cf859e6ad38c2a649436b5b` | Target table and protocol |
| Published code | — | — | **None exists** (see below) |
| Reference [10] code | https://github.com/neccam/nslt | commit `06951580b58f04b9cd64efcf61aeca36011031d3` | Architectural reference for the Baseline row; consulted, not run |

**Source search performed (2026-09-08), nothing found:** arXiv abstract + PDF (no code/data
link, body only says "We implement our model in TensorFlow [1]"); Springer chapter landing
page (paywalled, no code-availability statement); first author GitHub
`github.com/Partaourides` (`SERN`, `CUT_SDGs_Keyword-Mapping` — unrelated); co-author
A. Voskou (no public repo for this work); web / GitHub searches for "Stick-Breaking
Recurrent", "SB-GRU", the exact title. → preference level 3 (reimplement from the paper).

## Results

All numbers on a 0–100 scale. Differences are `reproduced − original`. Baseline values are
from `train-plain-e400` (2026-11-20, length-aware encoder, 400-epoch cap). The variational
rows are conditional values from the 2026-11-20 `train-*-e400` / `eval-*-wc-e400` runs, which use the
same encoder and cap, with the September value alongside.

| Target | System | Split | Metric | Original | Reproduced | Diff | Status / reason |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| table1-baseline-dev-bleu4 | Baseline | dev | BLEU-4 | 16.3 | 16.55 | +0.25 | **produced** · does_not_agree (superseded: `train-plain` 4.66, `train-plain-lenfix` 13.89) |
| table1-baseline-dev-rouge | Baseline | dev | ROUGE-L | 40.3 | 39.18 | −1.12 | **produced** · does_not_agree (superseded: `train-plain` 19.35, `train-plain-lenfix` 35.34) |
| table1-baseline-test-bleu4 | Baseline | test | BLEU-4 | 16.3 | 15.91 | −0.39 | **produced** · does_not_agree (superseded: `train-plain` 3.82, `train-plain-lenfix` 13.75) |
| table1-baseline-test-rouge | Baseline | test | ROUGE-L | 40.7 | 38.02 | −2.68 | **produced** · does_not_agree (superseded: `train-plain` 16.75, `train-plain-lenfix` 34.89) |
| table1-gru-repar-dev-bleu4 | GRU_repar | dev | BLEU-4 | 16.7 | 3.86 | −12.84 | not_produced · protocol_ambiguous (conditional; September 3.68) |
| table1-gru-repar-dev-rouge | GRU_repar | dev | ROUGE-L | 41.1 | 11.81 | −29.29 | not_produced · protocol_ambiguous (conditional; September 11.66) |
| table1-gru-repar-test-bleu4 | GRU_repar | test | BLEU-4 | 17.0 | 4.13 | −12.87 | not_produced · protocol_ambiguous (conditional; September 4.06) |
| table1-gru-repar-test-rouge | GRU_repar | test | ROUGE-L | 41.5 | 11.18 | −30.32 | not_produced · protocol_ambiguous (conditional; September 11.29) |
| table1-gru-repar-wc-dev-bleu4 | GRU_repar,wc | dev | BLEU-4 | 16.2 | 3.86 | −12.34 | not_produced · protocol_ambiguous (conditional; September 3.68) |
| table1-gru-repar-wc-dev-rouge | GRU_repar,wc | dev | ROUGE-L | 40.6 | 11.81 | −28.79 | not_produced · protocol_ambiguous (conditional; September 11.66) |
| table1-gru-repar-wc-test-bleu4 | GRU_repar,wc | test | BLEU-4 | 16.7 | 4.12 | −12.57 | not_produced · protocol_ambiguous (conditional; September 4.06) |
| table1-gru-repar-wc-test-rouge | GRU_repar,wc | test | ROUGE-L | 40.7 | 11.18 | −29.52 | not_produced · protocol_ambiguous (conditional; September 11.29) |
| table1-gru-bp-dev-bleu4 | GRU_bp | dev | BLEU-4 | 18.4 | 15.76 | −2.64 | not_produced · protocol_ambiguous (conditional; September 3.35) |
| table1-gru-bp-dev-rouge | GRU_bp | dev | ROUGE-L | 43.9 | 37.75 | −6.15 | not_produced · protocol_ambiguous (conditional; September 12.51) |
| table1-gru-bp-test-bleu4 | GRU_bp | test | BLEU-4 | 17.0 | 15.70 | −1.30 | not_produced · protocol_ambiguous (conditional; September 3.66) |
| table1-gru-bp-test-rouge | GRU_bp | test | ROUGE-L | 43.1 | 37.11 | −5.99 | not_produced · protocol_ambiguous (conditional; September 11.92) |
| table1-sb-gru-dev-bleu4 | SB-GRU | dev | BLEU-4 | 17.9 | 3.83 | −14.07 | not_produced · protocol_ambiguous (conditional; September 3.76) |
| table1-sb-gru-dev-rouge | SB-GRU | dev | ROUGE-L | 43.0 | 12.06 | −30.94 | not_produced · protocol_ambiguous (conditional; September 12.09) |
| table1-sb-gru-test-bleu4 | SB-GRU | test | BLEU-4 | 18.1 | 4.12 | −13.98 | not_produced · protocol_ambiguous (conditional; September 3.99) |
| table1-sb-gru-test-rouge | SB-GRU | test | ROUGE-L | 43.5 | 11.55 | −31.95 | not_produced · protocol_ambiguous (conditional; September 11.46) |
| table1-sb-gru-wc-dev-bleu4 | SB-GRU,wc | dev | BLEU-4 | 17.7 | 3.83 | −13.87 | not_produced · protocol_ambiguous (conditional; September 3.76) |
| table1-sb-gru-wc-dev-rouge | SB-GRU,wc | dev | ROUGE-L | 43.0 | 12.06 | −30.94 | not_produced · protocol_ambiguous (conditional; September 12.09) |
| table1-sb-gru-wc-test-bleu4 | SB-GRU,wc | test | BLEU-4 | 17.8 | 4.12 | −13.68 | not_produced · protocol_ambiguous (conditional; September 3.99) |
| table1-sb-gru-wc-test-rouge | SB-GRU,wc | test | ROUGE-L | 42.8 | 11.55 | −31.25 | not_produced · protocol_ambiguous (conditional; September 11.46) |

No original scores were copied from earlier work (queue `copied_scores = no`; the paper
re-evaluates the [10] no-attention baseline itself). The Baseline reproduction does **not**
reproduce [10]'s reported ~16 BLEU-4 either, though after the padding fix it is within
2.5 BLEU-4 of it and still improving at the epoch cap.

**Diagnosis.**
- *Baseline after the padding fix:* with a 250-epoch cap (`train-plain-lenfix`) dev
  BLEU-4 was still rising at 13.89. With the 400-epoch default (`train-plain-e400`) it
  reached 16.55 at epoch 392 (train NLL 1.37 at 400). The 400 cap bound too, but the last
  ~20 epochs were 16.27–16.55. BLEU-4 is now within 0.4 of the paper; ROUGE-L stays
  1.1 (dev) and 2.7 (test) below. The `no-attention-bridging` / `residual-connections` /
  `source-reversal` / `lr-schedule` guesses remain untested.
- *Variational rows with the fixed encoder (`train-*-e400`, conditional):* `repar`
  early-stopped at epoch 122 (best 82) with dev BLEU-4 3.86; `sb` at 138 (best 98) with 3.83.
  Both match their September plateau, so the padding bug was not what held them back.
  `bp` now learns despite KL/N ≈ 3050 and ran to the 400 cap, at dev BLEU-4 15.76 (paper
  18.4). The two variants that still fail share the Gaussian weight posterior on W_y;
  `bp` does not use it.
- *Why `repar` / `sb` plateau (`weights-*-e400` diagnostics):* the posterior σ on W_y is
  still at its initial 1.0 (p05–p95 0.999–1.001; median |ρ − ρ_init| ≈ 5e-4), while |μ| ≈ 0.022. At the
  tanh pre-activation of Eq. 7, the sampled-weight noise therefore has std ≈ 3.5 against a
  posterior-mean signal of ≈ 0.06–0.07: noise ≈ 50× signal, with ~55% of units saturating
  at random in every training step. At inference (posterior mean) the layer's
  pre-activation is ~45× smaller than in `plain` / `bp` (median 2.6 / 3.1, 62–68%
  saturated), so the top encoder state carries little source information either way.
  σ has little room to shrink: Adam at lr 1e-5 moves ρ by ~1e-5 per step, so ~0.05 over the
  ~5k steps to the best checkpoints, and the N(0,1) prior's KL pulls σ back to 1. The earlier alternative, σ-init ≈ 0.007, made the KL ≈ 140k. Both
  failure modes follow from choices the paper leaves unstated (σ init, prior scale, KL
  scaling; see `kl-per-token-scaling`); these runs measure the mechanism and tune nothing.
- *Superseded Baseline / `plain` (September, padding-unaware encoder):* dev BLEU-4 rose from ~0 to ~4.3 by epoch 70 then stayed flat
  (4.0–4.7) through epoch 134; ROUGE ~19. Decoded output is fluent weather-domain German
  only loosely tied to the gloss (e.g. gloss `MITTWOCH REGEN KOENNEN NORDWEST … WIND` →
  "am samstag regnet es im süden und süden teilweise freundlich"). This is a functioning
  but content-weak seq2seq that has *converged to a plateau* far below the paper — not an
  interrupted run. Cause found 2026-11-20: the decoder received the encoder state after
  the padding steps, not at each sentence's end (see the reopening note above).
- *`repar`:* Gaussian-posterior KL is well-behaved (~0.09 after the σ-init fix); still
  plateaus at ~3.7 BLEU-4, tracking the baseline problem. Trained with the padding-unaware
  encoder; not re-run.
- *`bp` / `sb`:* with α=1 the IBP stick-breaking KL term is ~3170 after dividing by N
  (vs NLL ≈ 5.5), so it dominates the loss ~500×; dev BLEU-4 freezes (identical values for
  60+ epochs) — the variational last encoder layer stops learning. This is the
  `sbgru-protocol` gate.
- *`,wc` rows:* 2-bit post-hoc quantisation of one weight matrix moved the scores by
  ≤0.01 — unsurprising for an already-degenerate layer.

## How to repeat this

```bash
# 0. Modal auth (once): modal setup  -> workspace repro-sign
S=.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh
APP=papers/partaourides-2021-variational-bayesian-slt/modal_app.py

$S run $APP::check_env
$S run $APP::preflight                                   # tiny 4-mode end-to-end check on real data

# September runs (padding-unaware encoder): check out commit 5b53d7c first.
for m in plain repar bp sb; do
  $S run --detach $APP::train --mode "$m" --max-epochs 250   # writes /outputs/$m/{results.json,best.pt}
done

# 2026-11-20 padding follow-up (current code):
$S run $APP::drift --run-dir plain                                   # drift of a checkpoint -> /outputs/plain/drift_{first 12 hex of sbgru_slt.py sha256}.json
$S run --detach $APP::train --mode plain --max-epochs 250 --out-name plain-lenfix
$S run $APP::drift --run-dir plain-lenfix
for m in plain repar bp sb; do                                       # --max-epochs 0 = GUESSES default 400
  $S run --detach $APP::train --mode "$m" --max-epochs 0 --out-name "$m-lenfix-e400"
done
$S run $APP::evaluate --mode repar --quantize-bits 2 --run-dir repar-lenfix-e400
$S run $APP::evaluate --mode sb    --quantize-bits 2 --run-dir sb-lenfix-e400
for m in plain repar bp sb; do $S run $APP::weights --run-dir "$m-lenfix-e400"; done   # top-layer weight/noise diagnostic

$S run --detach $APP::evaluate --mode repar --quantize-bits 2   # -> /outputs/repar/eval_q2/eval.json
$S run --detach $APP::evaluate --mode sb    --quantize-bits 2
```

Results land on the Modal Volume `partaourides-2021-results` (`{mode}/results.json`,
`{mode}/best.pt`, `{mode}/run_meta.json`). Local smoke test (no GPU):
`python sbgru_slt.py preflight --data-dir DIR` where `DIR` holds the three
`PHOENIX-2014-T.{train,dev,test}.corpus.csv` files. Training resumes from scratch (no
checkpoint-resume implemented); each run is independent and idempotent per output dir.

## Data provenance and permissions

| Dataset | Version/subset/splits | Source and access date | License / cloud-use basis | Path in Volume `datasets` | Counts | Deviations |
| --- | --- | --- | --- | --- | --- | --- |
| RWTH-PHOENIX-Weather 2014T | Gloss2Text: `orth` → `translation`, text only (no video/features) | https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/ (2026-09-08) | Queue record: CC BY-SA 3.0; version page links CC BY-NC-SA 3.0. Text-only non-commercial research on project cloud — permitted under either. | `rwth-phoenix-2014-t/annotations/PHOENIX-2014-T.{train,dev,test}.corpus.csv` | train 7096 / dev 519 / test 642 | none for data identity |

Split counts exactly match the paper (§4.1, total 8257). German training vocabulary = 2887
types / 1077 singletons — **exact** match to the paper. Gloss training vocabulary =
1085 types / 355 singletons on raw whitespace split vs the paper's 1066 / 337; the ~19-type
gap is attributed to an unspecified gloss-cleaning / frequency-cutoff step (guess).

File SHA-256: train `cc3dc2461f0a222b92f3927c24ac21c1467f3e5428b406ee7fe40bca1b0b8d44`,
dev `1085141d0ed6f28c6de6196a271b72c07366ed3fe5470c9717bd44640737f00b`,
test `632b19c9a87fb9c98b0821e04861750565348bce20a069c6dea1bba5bda27879`.

## Environment and patches

Base image `nvcr.io/nvidia/pytorch:26.04-py3` (repo `Dockerfile`) + `sacrebleu==2.4.3`,
`rouge-score==0.1.2`. Single **NVIDIA A10G**, driver 580.95.05, CUDA minor-version
compatibility mode (image CUDA 13.2 on driver CUDA 13.0 — benign). HF cache mounted at
`/cache/huggingface` with `HF_HOME` / `HF_HUB_CACHE` set (nothing is fetched from the Hub).
No upstream code is patched — there is no upstream code; the reimplementation is
`sbgru_slt.py`.

## Execution evidence

Modal profile `repro-sign`, app `partaourides-2021-variational-bayesian-slt`, results
Volume `partaourides-2021-results`. All twenty runs exited 0.

| Run | App ID | function-call | Start → End (UTC) | GPU | Terminal |
| --- | --- | --- | --- | --- | --- |
| train-plain | `ap-0TID6xKjXXNhbwYMP1njUJ` | `fc-01M20QAAJ3CRB2QTCZB4270W6V` | 14:39:28 → 14:55:35 | A10G | succeeded / completed (early-stop plateau, best epoch 94/134) |
| train-repar | `ap-ZpAxljsKew8rsKOAT5Abhv` | `fc-01M20QAD1JBS07PTC7KNM8KN37` | 14:39:10 → 14:57:21 | A10G | succeeded / completed (best epoch 116/156) |
| train-bp | `ap-SRVwv8HXPaM0xtwKlrEaFN` | `fc-01M20QAG46B32E7BBZBEF44W4P` | 14:39:11 → 14:49:19 | A10G | succeeded / completed (best epoch 42/82; KL-frozen) |
| train-sb | `ap-KcpysRyUJ9PAbuxskpyxNY` | `fc-01M20QAK0XJTPWCXEXWABMM124` | 14:39:13 → 14:55:04 | A10G | succeeded / completed (best epoch 94/134; KL-frozen) |
| eval-repar-wc | `ap-DTPMdzded597fvvZWMOCu9` | `fc-01M20S2E08Y08DAZZMR358QH7P` | 15:09:52 → 15:10:07 | A10G | succeeded / completed (2-bit quant) |
| eval-sb-wc | `ap-0uFwmdSWXHnYOJx5K8s32Y` | `fc-01M20S2DYA246DF60KMF34FWDR` | 15:09:45 → 15:10:00 | A10G | succeeded / completed (2-bit quant) |
| drift-plain-prefix | `ap-8mb9q7VJKSIlGuu9rlR9pO` | not recorded | 2026-11-20 14:42:22 → 14:42:51 | A10G | succeeded / completed (padding drift on the `train-plain` checkpoint, old encoder) |
| preflight-lenfix | `ap-32bmKVdlWTSknRmuLFoyZm` | not recorded | 2026-11-20 14:43:30 → 14:44:16 | A10G | succeeded / completed (4-mode preflight, fixed encoder) |
| train-plain-lenfix | `ap-Agw0513z8sa8ZrwaF7ZTAP` | `fc-01M7WPMZX340KC3XDJKNC62G81` | 2026-11-20 14:44:39 → 15:13:49 | A10G | succeeded / completed (250-epoch cap, best epoch 248, still improving) |
| drift-plain-lenfix | `ap-h2ppgj8UEm2MdGuk1m6Bzx` | not recorded | 2026-11-20 15:15:29 → 15:21:59 | A10G | succeeded / completed (drift ~1e-4 after fix) |
| train-plain-e400 | `ap-3gG3NrVYD6o49WD7QvbnTT` | `fc-01M7WS8HFFQ9E4YPVK086ST548` | 2026-11-20 15:39:55 → 16:26:10 | A10G | succeeded / completed (400-epoch cap, best epoch 392) |
| train-repar-e400 | `ap-BYvwThujmG6r5wnd783dBZ` | `fc-01M7WS8HP4W29Q2H4EKXTGE4HM` | 2026-11-20 15:38:35 → 15:52:49 | A10G | succeeded / completed (early stop at 122, best 82) |
| train-bp-e400 | `ap-kyDr28k1d4TC0jnLM6rJ7X` | `fc-01M7WS8HCKGKEJD6T2JNB3KNNV` | 2026-11-20 15:30:38 → 16:22:11 | A10G | succeeded / completed (400-epoch cap, best epoch 390) |
| train-sb-e400 | `ap-yb5acS4T1ebGmbjKkzlRVy` | `fc-01M7WS8HSFKD163JXWJ0Z3V8XG` | 2026-11-20 15:31:00 → 15:48:40 | A10G | succeeded / completed (early stop at 138, best 98) |
| eval-repar-wc-e400 | `ap-l5wniiMuvwWhaeDolCuRoG` | `fc-01M7WWG961SNGJ4SXHF9XRZ72Z` | 2026-11-20 16:26:53 → 16:27:08 | A10G | succeeded / completed (2-bit quant) |
| eval-sb-wc-e400 | `ap-tCMgkxmXyXW928Q6F6G4IS` | `fc-01M7WWG98KR62RR9E251Y9H01W` | 2026-11-20 16:26:55 → 16:27:09 | A10G | succeeded / completed (2-bit quant) |
| weights-plain-e400 | `ap-uqsJYnRjbiOREyQJ1uhYQv` | not recorded | 2026-11-20 16:39:53 → 16:40:20 | A10G | succeeded / completed (top-layer diagnostic) |
| weights-repar-e400 | `ap-dqhjpSgLVx5Oa7Z2EIOfX5` | not recorded | 2026-11-20 16:39:53 → 16:40:18 | A10G | succeeded / completed (σ stuck at 1.0; noise ≈ 56× signal) |
| weights-bp-e400 | `ap-kNDyCxw2UlLsgN7YMtxMFe` | not recorded | 2026-11-20 16:39:53 → 16:40:20 | A10G | succeeded / completed (top-layer diagnostic) |
| weights-sb-e400 | `ap-EICmZJUkeJrg7mPow4eCHV` | not recorded | 2026-11-20 16:39:53 → 16:40:19 | A10G | succeeded / completed (σ stuck at 1.0; noise ≈ 48× signal) |

The September runs are dated 2026-09-08. Billed usage of the 2026-11-20 runs: 0.0069,
0.0114, 0.5316 and 0.0087 USD (0.006 / 0.010 / 0.458 / 0.008 A10G GPU-hours) for the padding
follow-up, then 0.90 / 0.28 / 1.00 / 0.35 USD for `train-{plain,repar,bp,sb}-e400` and
0.007 USD each for the two `-e400` compression evals. The four
`weights-*-e400` diagnostics were billed 0.005 USD each (read 2026-11-30). Total billed for
2026-11-20: 3.13 USD.

Ceilings declared before launch: 24 h wall / 12 GPU-h / 15 CHF per training group, 3
attempts; none approached (longest run 18 min, ~0.3 GPU-h). Raw metrics: artifacts
`plain-results`, `repar-results`, `bp-results`, `sb-results`, `repar-wc-eval`, `sb-wc-eval`,
and from 2026-11-20 `drift-plain-prefix`, `plain-lenfix-results`, `plain-lenfix-checkpoint`,
`drift-plain-lenfix`, `{plain,repar,bp,sb}-e400-results` / `-checkpoint`, `{repar,sb}-wc-e400-eval`, `weights-{plain,repar,bp,sb}-e400` (`modal://partaourides-2021-results/...`, SHA-256 in `reproduction.json`).

## Guesses and deviations

| ID | Kind | Description | Paper says | This attempt used | Basis | Effect | Scope | Status | Evidence | Related IDs | Affects | Dataset IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `framework` | `paper_deviation` | Implementation framework. | "We implement our model in TensorFlow" (§4) | PyTorch reimplementation |  | Should be behaviour-neutral; unverifiable without author code |  |  |  |  |  |  |
| `embedding-dim` | `guess` | Embedding dimension. | Not restated; the paper takes its architecture from [10] (§4: "We use the model architecture from [10]"; the baseline is "the Gloss2Text GRU model without attention used in [10]") | 1000 |  | Model capacity |  |  |  |  |  |  |
| `encoder-directionality` | `guess` | Encoder directionality. | Not restated; the paper takes its architecture from [10] (§4: "We use the model architecture from [10]"; the baseline is "the Gloss2Text GRU model without attention used in [10]") | unidirectional 4-layer GRU |  | Content transfer capacity |  |  |  |  |  |  |
| `no-attention-bridging` | `guess` | How the encoder connects to the decoder without attention. | "the Gloss2Text GRU model without attention used in [10]" (§4.2); the bridging itself is not restated | decoder layers initialised from final encoder-layer states, no other connection |  | **Likely material** to the baseline gap |  |  |  |  |  |  |
| `residual-connections` | `guess` | Residual connections between the stacked GRU layers. | Not restated; the paper takes its architecture from [10] (§4: "We use the model architecture from [10]"; the baseline is "the Gloss2Text GRU model without attention used in [10]") | No residual connections | [10]'s published NSLT recipe (neccam/nslt, reproduced in papers/camgoz-2018-nslt) uses residual GRU layers; whether its Gloss2Text configuration does too is not confirmed |  |  |  | sbgru_slt.py Seq2Seq: plain stacked nn.GRU encoder and decoder; papers/camgoz-2018-nslt/reproduction.json run configuration: "residual": true | `no-attention-bridging` |  |  |
| `source-reversal` | `guess` | Whether the source sequence is reversed. | Not restated; the paper takes its architecture from [10] (§4: "We use the model architecture from [10]"; the baseline is "the Gloss2Text GRU model without attention used in [10]") | Source not reversed | [10]'s published NSLT recipe (neccam/nslt, reproduced in papers/camgoz-2018-nslt) uses a reversed source; whether its Gloss2Text configuration does too is not confirmed |  |  |  | sbgru_slt.py make_batches: glosses in original order; papers/camgoz-2018-nslt/reproduction.json run configuration: "source_reverse": true | `no-attention-bridging` |  |  |
| `convergence-criterion` | `guess` | Convergence criterion. | "until convergence" | early stop on dev BLEU-4, patience 20 evals; epoch cap 250 (September runs, train-plain-lenfix) and 400, the GUESSES default (2026-11-20 *-e400 runs) |  | With the padding-unaware encoder (train-plain) the Baseline plateaued ~epoch 70 and early-stopped at 134. With the length-aware encoder the Baseline did not early-stop at a 250-epoch cap (dev BLEU-4 13.89, still rising) nor at 400 (best 16.55 at epoch 392; 16.27-16.55 over the last ~20 epochs). The reported Baseline values therefore depend on the cap; GRU_bp likewise ran to 400, while GRU_repar and SB-GRU early-stopped |  |  |  |  |  |  |
| `lr-schedule` | `guess` | Learning-rate schedule. | "Adam [20], with learning rate 0.00001" (§4); no schedule | constant 1e-5, no warmup/decay |  | Possible cause of the plateau |  |  |  |  |  |  |
| `checkpoint-selection` | `guess` | Checkpoint selection. | Not stated | best dev BLEU-4 |  | Standard |  |  |  |  |  |  |
| `beam-search` | `guess` | Beam width and length penalty. | Not restated; the paper takes its architecture from [10] (§4: "We use the model architecture from [10]"; the baseline is "the Gloss2Text GRU model without attention used in [10]") | beam 3, lp 0 | [10]'s published recipe uses beam width 3 | Minor; greedy gives near-identical output |  |  |  |  |  |  |
| `metric-implementation` | `guess` | BLEU and ROUGE implementation. | "BLUE and ROUGE" | sacrebleu 13a/lc; rouge-score ROUGE-L F1 |  | Scale/offset vs the paper's unknown scripts |  |  |  |  |  |  |
| `gloss-preprocessing` | `guess` | Gloss preprocessing. | "a glosses vocabulary size of 1066 (337 singletons)", with "auxiliary words ... used to stand for non-manual information" (§4.1); no preprocessing described | raw whitespace split |  | vocab 1085 vs 1066 |  |  |  |  |  | `phoenix-2014t-gloss2text` |
| `ibp-alpha` | `guess` | IBP innovation α. | Not stated | 1.0 |  | **Material** — drives the KL that freezes `bp`/`sb` |  |  |  |  |  |  |
| `cutoff-tau` | `guess` | Cutoff threshold τ. | "a cut-off threshold, τ" (§3.3); no value | 0.5 |  | Inference sparsity |  |  |  |  |  |  |
| `gumbel-lambda-schedule` | `guess` | Gumbel-Softmax λ schedule. | "we anneal the values of the hyperparameter λ similar to [19]" (§3.2) | 1.0 → 0.5 linear over 20k steps |  | Relaxation tightness |  |  |  |  |  |  |
| `mc-samples` | `guess` | MC samples in the ELBO. | "All the posterior expectations in the ELBO are computed by drawing MC samples" (§3.2); no sample count | 1 |  | Gradient variance |  |  |  |  |  |  |
| `kl-warmup` | `guess` | KL warm-up. | Not stated | linear 0→1 over 2000 steps |  | Did not prevent KL domination |  |  |  |  |  |  |
| `kl-per-token-scaling` | `paper_deviation` | Relative scale of the KL terms and the translation loss. | ELBO = NLL − KL terms (Eqs. 13–15); no separate KL weight stated | NLL averaged over non-pad target tokens (`CrossEntropyLoss` mean) + KL / N with N = number of training sentences |  | Relative to the per-token ELBO (KL / total target tokens) the KL is over-weighted by the mean target tokens per sentence. Affects the conditional `repar`/`bp`/`sb` runs; effect on scores not measured. `plain` has no KL term and is unaffected |  | found by code inspection 2026-11-30, after all retained runs; recorded, not changed |  |  |  |  |
| `kumaraswamy-init` | `guess` | Kumaraswamy a,b initialisation. | Not stated | a=10, b=1 (sticks near 1 at init) |  | Changed from a=b=1 after preflight underflow of π_k |  |  |  |  |  |  |
| `gaussian-sigma-init` | `guess` | Gaussian σ initialisation. | Not stated | σ≈1 (`wy_sigma_init=1.0`) |  | **Fix** — the initial −5 rho gave KL_w≈140k and crushed `repar`; corrected to the Bayes-by-Backprop convention |  |  |  |  |  |  |
| `kl-z-estimator` | `paper_deviation` | KL(q(z)‖p(z)) estimator. | MC (Eq. 14) | analytic Bernoulli KL |  | Deviation for numerical stability; same quantity in expectation |  |  |  |  |  |  |
| `weight-compression-rule` | `paper_deviation` | Weight-compression rule. | "we employ a unit round off", "achieved by means of the mean of the weight variance [22]" (§3.3); "reduce the weight memory footprint by a factor of 16, with a required bit precision of 1" (§4.2) | uniform per-matrix 2-bit quantisation of the last encoder layer's effective W_y | The paper's rule is under-specified; the uniform rule does not use the posterior variance the paper's rule is based on | **Material & under-specified**; `,wc` rows conditional |  |  |  |  |  |  |
| `seed` | `guess` | Seed policy. | Not stated | single seed = 1 |  | Paper reports one value per cell |  |  |  |  |  |  |

## Noncompliance

- `ceilings-not-declared-2026-11-20` — `drift-plain-prefix` and `preflight-lenfix` were
  launched without GPU-hour or USD ceilings; only the 3600 s Modal function timeout limited
  them (≤1 GPU-hour on one A10G). Their `declared_at_utc` is the smoke-test script's
  modification time, which bounds when that timeout was fixed. Budget control only:
  billed 0.0069 and 0.0114 USD. Recorded, not backfilled; the later runs declared ceilings.

## Attempts, failures, and dead ends

1. **Local preflight (CPU).** `plain` end-to-end OK. `repar`/`bp`/`sb`: KL ≈ 140k–480k;
   `repar` traced to `W_y_rho` init −5 (σ≈0.007) giving a huge `−2 log σ` KL. *Fix kept:*
   `wy_sigma_init = 1.0`. `bp`/`sb` KL still large → traced to π_k underflow (Kumaraswamy
   a=b=1 over 1000 sticks). *Fixes kept:* `kuma_a_init = 10`, analytic Bernoulli KL_z.
2. **Modal preflight (A10G, real PHOENIX data).** All four modes: data checksum verified,
   train steps + checkpoint save/reload + real eval + metrics + 2-bit quant eval all pass.
3. **Full runs (A10G, ≤250 epochs).** All four exit 0 and reach evaluation. `plain` dev
   BLEU-4 plateaus at ~4.4 from epoch ~70; `repar` ~3.7; `bp`/`sb` frozen at ~3.4–3.7 with
   KL/N ≈ 3170 ≫ NLL. Decoded samples are fluent but low-content.
4. **Weight-compression evals.** 2-bit quant of the last encoder candidate weight changes
   scores by ≤0.01.
5. **Stopped here** per the assignment's re-evaluation instruction. Not attempted: LR
   schedule / much longer training / alternative no-attention bridging for the baseline;
   an α / τ / λ / KL-weight sweep for the variational layer (would be score-seeking against
   an unspecified protocol without author input).
6. **Padding follow-up (2026-11-20, coordinator issue from #102).** Hypothesis: the
   decoder gets encoder states from after the padding. *Test:* new `drift` subcommand
   compares each sentence's final state in its padded batch with the same sentence
   encoded alone (`drift-plain-prefix`, old encoder): relative L2 0.8–1.5 in training
   batches, 0.33–0.38 in dev batches, ≤2.3e-4 for unpadded sentences. *Kept:* pack the
   lower `nn.GRU` and stop the SB-GRU update past `src_len` (matches [10]); CPU check on all
   four modes and `drift-plain-lenfix` on GPU both bring the drift to noise level.
   `preflight-lenfix` passed. `train-plain-lenfix` (otherwise identical): dev BLEU-4
   4.66 → 13.89, test 3.82 → 13.75, still improving at the 250-epoch cap. The
   `train-plain` values are kept as a superseded attempt.
7. **Longer training (2026-11-20, at the user's request).** All four modes retrained with
   the fixed encoder and `--max-epochs 0` (the existing 400-epoch default); early stopping
   unchanged; fresh runs, since the checkpoints hold no optimizer state to resume from.
   Baseline: dev/test BLEU-4 16.55 / 15.91, ROUGE-L 39.18 / 38.02 (cap bound, best epoch 392).
   Conditional: `bp` 15.76 / 15.70 BLEU-4 (cap bound); `repar` 3.86 / 4.13 and `sb`
   3.83 / 4.12 (early-stopped, unchanged from September). 2-bit compression again moved
   `repar` / `sb` by <0.01. Not done: a cap beyond 400, a seed sweep for Baseline variance,
   or diagnosing the `repar` / `sb` plateau (Gaussian posterior on W_y).
8. **Checkpoint diagnostic for the `repar` / `sb` plateau (2026-11-20).** Hypothesis: the
   sampled noise on W_y swamps the signal and σ cannot shrink. New `weights` subcommand,
   run on all four `-e400` checkpoints: σ = 1.000 everywhere (drift ≈ 5e-4); noise ≈ 50×
   the posterior-mean signal at the pre-activation; `plain` / `bp` show no such noise and
   ~45× larger signals. Hypothesis supported. Measurement only, nothing retrained. Not done:
   the follow-up experiments (smaller σ init with KL warm-up, a separate ρ learning rate).
   They would be new guesses on conditional rows.
9. **KL-scaling check (2026-11-30, code inspection only).** The loss adds a per-token mean
   NLL to KL / N with N = training sentences, so the KL is over-weighted by the mean target
   tokens per sentence (`kl-per-token-scaling`). Recorded, not changed: correcting it changes
   the objective of the conditional rows and would need new runs. Not re-run.

## Candidate flags, ethics, and human evaluation

Queue flags: `includes_human_evaluation = no`, `potential_ethical_concerns = no`,
`copied_scores = no`. Gloss2Text uses only released text annotations — no participant
interaction, no sensitive data. Queue `comments` note "PHOENIX-2014-T … subset gloss2text";
confirmed this is the standard 2014T release and the paper's own dataset (§4.1). No ethics
gate applies.

## Author and team contact

**Decision:** `contacted`. The authors were asked after the independent attempt for every missing hyperparameter and for code. The attempt was closed on 2026-09-30 without a reply. The later encoder fix and re-runs came from an internal review (issue #103), not from the authors.

- `author-questions-1` (`post_attempt_author_clarification`): The paper's four authors: c.partaourides@cut.ac.cy and sotirios.chatzis@cut.ac.cy, cc ai.voskou@edu.cut.ac.cy and dkosmo@upatras.gr. Sent: 2026-09-08, by: study team member. Request the unspecified training and SB-GRU hyperparameters and ask whether code is available. Lists every guessed value and the reproduced-vs-paper numbers. Sent from a personal mail client outside this repository; the text at author-contact.md is the email sent. No reply as of 2026-09-30. Reproduced values were disclosed. Changed: Nothing. No author information reached this attempt, so every hyperparameter in guesses_and_deviations remains an independent inference from the paper text.
