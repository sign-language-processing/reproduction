# Evidence, retries, and terminal decisions

## Evidence bundle

Every meaningful retained attempt that changes the reproduction's state or informs a terminal decision needs a small entry in `reproduction.json.runs`. Use stable unique IDs such as `compatibility-check-001`, `full-seed-42`, and `eval-seed-42`. A disposable preflight superseded by a successful full run does not need a permanent entry. Keep bounded small evidence in the entry and put large logs/results on permitted external storage with immutable URIs and hashes.

Capture:

- executing `agent_ids`, linked to model/application identity and evidence in `agents`; explicit attribution gaps for historical runs;
- purpose/hypothesis and run kind;
- exact command and working directory as a repo-relative or container path, with local home paths removed before recording; UTC timestamps, duration, and exit code;
- repository commit plus dirty-diff hash, upstream revision, patch hashes;
- container image reference/digest and dependency lock/freeze artifact;
- config, seed, precision, effective batch, checkpoint input/output;
- dataset volume/version/splits/counts/checksums;
- hardware, GPU count/type, peak memory, wall time, and actual GPU-hours and cost in `compute.usage` (see `stopping-criteria.md`);
- Modal profile `repro-sign`, environment, app and function-call/run IDs, and links when applicable;
- shared cache mount `huggingface-cache`, its mount path, and Hugging Face cache environment when the run uses Modal;
- bounded stdout/stderr and immutable references/hashes for large logs or outputs;
- target results linked to the run and raw metric artifacts produced;
- observed result and whether the hypothesis was supported.

Never place credentials, private URLs with embedded tokens, dataset samples, restricted content, operator identity, or email addresses in evidence. Operator identity includes local home paths, account names, and chat quotes that transparency does not require. Email addresses include reviewer and assignee addresses copied from a queue export. Redact those from commands, log excerpts, and the stored queue record before recording them.

## Attempt ledger

Put human-readable attempt summaries in `README.md` and link their run IDs. Before changing anything, write the current hypothesis and cheapest discriminating test. After the test, record actual behavior. Keep or revert the change; do not stack untested fixes.

### Retry classes

Use the canonical `failure_class` values from
[stopping-criteria.md](stopping-criteria.md); do not replace them with ad hoc
synonyms.

| `failure_class` | Response |
| --- | --- |
| `auth_workspace` | No retry or fallback. Ask the user to run `modal setup` and select `repro-sign`. |
| `license_access` | No workaround. Use the data gate. |
| `budget_protocol` | Do not shrink the experiment silently. Use the compute/protocol gate. |
| `transient_infrastructure` | Retry at most three times with bounded backoff; count cost and record each attempt. |
| `deterministic_code` | One scoped fix per hypothesis; rerun the smallest failing path. |
| `oom_resource` | Measure cause; preserve effective optimization semantics or request a protocol decision. |
| `numerical_instability` | Reproduce declared seeds/precision first; inspect loss, gradients, inputs, and implementation. Do not tune toward the paper. |
| `interrupted_full_run` | Resume only from a checkpoint already proven reloadable; otherwise diagnose before paying for restart. |
| `invalid_run` | Preserve the evidence, stop the invalid path, and form a new hypothesis before another attempt. |

A retry ceiling is a maximum, not a target. Stop early when a retry cannot test a new hypothesis.

A metric mismatch is a produced result, not a run failure class. Audit the
split, preprocessing, checkpoint, decoding, aggregation, metric
implementation/version, and copied-score provenance without changing the
terminal run classification or tuning toward the paper.

## Terminal target states

Each target embeds one terminal `result` using the schema in
[stopping-criteria.md](stopping-criteria.md):

- `produced`: a sufficiently specified implementation of the requested pipeline emitted a traceable, comparable value; or
- `not_produced`: no comparable value was emitted, with a controlled reason code, specific detail, and evidence.

Set each target's `in_scope` field before running it. Copied comparison rows may remain in the target ledger with `in_scope: false` when the assignment requires accounting for the whole table but does not require rerunning prior work. Only `in_scope: true` targets determine pipeline coverage.

Do not use numerical closeness to assign target states. If a split, aggregation, feature-reduction rule, or other behavior-changing protocol detail is unresolved, a run using an invented choice is conditional evidence, not a produced target result—even when its number is close to the paper. Preserve the conditional run, artifact, observed value, and difference in the evidence ledger and README. Store comparable reproduced values, mechanically computed deltas, run IDs, and artifact IDs beside the target contract without repeating the target in another file.

Choose `status.pipeline` from in-scope target coverage and the actual blocker:

- all targets produced → `complete`;
- only some produced → `partial`;
- none produced because exact data is unavailable/impermissible → `blocked_on_data`;
- none produced after reviewed out-of-budget requirements → `blocked_on_compute`;
- none produced because no executable path survives documented attempts → `blocked_on_code`;
- none produced because essential target/protocol details remain unknowable → `insufficient_information`.

If multiple blockers exist, report all and choose the earliest blocker that independently prevents the requested target pipeline. Explain the choice.

Choose `status.numerical_agreement` only after target eligibility is settled:

- no in-scope targets produced → `not_assessed`;
- at least one comparable target produced and the assessed values agree under the documented basis → `agrees`;
- at least one comparable target produced and any assessed value does not agree under the documented basis → `does_not_agree`.

Record that basis in `status.numerical_agreement_basis`, including the assessed target scope and any tolerance, reported precision, uncertainty, or reviewer judgment used. Numerical agreement summarizes values, not protocol fidelity or overall reproducibility.

## Guesses, deviations and noncompliance

Every `reproduction.json` carries two arrays: `guesses_and_deviations` and `noncompliance`, present even when empty (`[]` states "none" explicitly; a missing key is invalid).

`guesses_and_deviations` records fidelity to the paper and its released artifacts. Each entry needs a unique `id`, a `kind`, and a `description`:

| `kind` | Use when |
| --- | --- |
| `guess` | The paper is silent and this attempt chose a value. |
| `paper_deviation` | This attempt departs from what the paper states. |
| `code_deviation` | This attempt departs from what the released code does. |
| `paper_code_conflict` | The paper and the released code disagree, and this attempt followed one of them. |
| `paper_internal_conflict` | The paper contradicts itself — two sections, or a table and the text, give incompatible values — and this attempt followed one reading. |

The paper and its code contradicting each other is common, and so is the paper contradicting itself. Neither is a guess or a deviation from the paper; record them as `paper_code_conflict` and `paper_internal_conflict` rather than forcing them into either.

Optional fields, with these spellings and no others: `paper_says` (what the paper or code states), `used` (what this attempt did instead), `basis` (why), `effect` (the consequence for interpretation or comparability), `scope` (which part of the protocol the entry covers), `status` (free-form, e.g. "adopted before the run"), `evidence` (array of strings), `related_ids` (other entries in this array), `affects` (pipeline stages, e.g. `["train", "evaluate"]`), and `dataset_ids` (entries in `datasets`, for a deviation that concerns one or more datasets). Datasets carry no deviation fields of their own.

`noncompliance` records the points where this attempt did not meet a requirement of the study's own contract — a ceiling not declared before launch, a required environment variable not set, a compute discussion skipped. It concerns the process, not the paper, and never goes in `guesses_and_deviations`. Each entry needs a unique `id`, a `description`, and a `requirement` citing the rule that was not met. Optional: `run_ids` (empty or absent when the lapse concerns the plan rather than a run), `contact_ids` (entries in `contacts`), `effect`, and `resolution`. Record the lapse here rather than backfilling a value that was never set. A required key is never removed. A lapse keeps the key and records itself in the value, and the validator accepts these values only for runs whose IDs the entry's `run_ids` include:

- `stop_policy.max_gpu_hours` and the cost ceiling (`max_cost_chf` or `max_cost_usd`): `null`, for ceilings not declared before launch;
- `compute.modal_app_ids`: `[]`, for an app ID that was not recorded;
- `compute.shared_cache`: `null`, for a cache that was not mounted or whose setup was not recorded;
- `HF_HOME` and `HF_HUB_CACHE` in `compute.shared_cache.environment`: `null`, for variables that were not set.
- `artifacts[].uri`: `null`, for an artifact whose hash was recorded but whose bytes were never committed or stored, such as code that ran from an uncommitted working copy. Keep the recorded `sha256` and `size_bytes`. The entry must name a run that lists the artifact in its `artifact_ids`. A local `uri` must match its file's `sha256` and `size_bytes`, so never point it at a different version.

A missing key is always an error. Every other field keeps its usual rules.

```json
"guesses_and_deviations": [
  {
    "id": "training-epochs",
    "kind": "paper_code_conflict",
    "description": "The paper and the released config give different epoch counts.",
    "paper_says": "Sec. 4.2: 120 epochs; configs/baseline.yaml: 80 epochs",
    "used": "120 epochs, following the paper",
    "basis": "The paper states the protocol behind the reported table.",
    "effect": "Training cost exceeds the released config's.",
    "affects": ["train"]
  }
],
"noncompliance": [
  {
    "id": "ceilings-not-declared",
    "description": "Two GPU runs were launched with only the Modal function timeout.",
    "requirement": "stopping-criteria.md: a contemporaneous GPU run declares GPU-hour and USD ceilings before launch.",
    "run_ids": ["full-1", "full-2"],
    "effect": "Budget control only; the reported values are unaffected.",
    "resolution": "Recorded rather than backfilled; no re-run."
  }
]
```

## Author contact

Every record carries `author_contact_decision` and `contacts` (`[]` when nobody was contacted), whatever its outcome. There is no other field for contact data.

`author_contact_decision` has a `detail` saying why, and one `reason_code`:

| `reason_code` | Use when | The validator also requires |
| --- | --- | --- |
| `contacted` | The study asked the paper's authors. | An entry in `contacts` of kind `post_attempt_author_clarification` or `author_artifact_request`. |
| `not_needed_agrees` | The values agree, so there is nothing to ask. | `numerical_agreement` is `agrees`. |
| `not_needed_artifacts_sufficient` | The paper and released artifacts specify the protocol. | `pipeline` is neither `insufficient_information` nor `blocked_on_data`. |
| `third_party_blocker` | Someone other than the authors controls the blocker. | `pipeline` is `blocked_on_data`. |
| `human_declined` | A human decided against contact. | `evidence`: an array of strings naming who decided (by role), when, and where that can be checked, such as a resolved gate ID or a PR comment. No names, no quoted chat. |
| `pending_human` | The authors could answer something and nobody has asked yet. | `questions`: an array of objects with `text` and non-empty `related_ids`. |

`evidence` and `questions` are allowed only with those codes. An agent never chooses `human_declined` by itself, and "not authorized" is not a reason: record `pending_human` and raise the questions with a human. `pending_human` is not a gate and does not stop a record from being merged.

Each entry in `contacts` has exactly these fields: `id`; `kind` (`post_attempt_author_clarification`, `author_artifact_request`, or `data_access` for any request for data, whoever sent it and whoever holds the data; data requests may precede the independent attempt and never count as `contacted`); `party` (who was contacted); `sent_at`; `sent_by_role` (a role, never a name); `purpose` (one or two sentences: why, and what an answer would settle); `related_ids` (gates and guesses, may be empty); `results_disclosed`; `response`; `response_at`; `no_reply_as_of`; and `changed` (what the response changed, required once there is one). Dates are `YYYY-MM-DD`; `sent_at` and `response_at` are `null` when the date is unknown, and `purpose` says so. An entry has either a `response` or a `no_reply_as_of` date.

Never disclose reproduced values, or their difference from the paper, to the authors: not in questions, messages, attachments or links. This keeps their answers independent of our results. Ask about the protocol, stating what this attempt assumed. Values printed in the paper may be quoted. `results_disclosed: true` records that it happened anyway; for a message sent on or after 2026-12-01, or on an unknown date, a `noncompliance` entry must name the contact in `contact_ids`.

Write every author message from the study's [email template](https://docs.google.com/document/d/1sGFp4CN1c-r4TfG3TN2GlYelf0ejPdMQ_ouGpjIH3xw/edit?tab=t.uhqyw88pivx5), filled in for this paper rather than written from scratch. In its order, the message:

1. introduces REPRO-SIGN and what it studies, on behalf of the collaboration;
2. names the paper and the table, model or result being reproduced;
3. asks in general for the experiment code, implementation details and supplementary material, even when the paper links to some code, since what was released may not be what produced the results; leave out the request for code only when the published repository already holds the code of the reproduced experiments, which this attempt ran;
4. lists the specific questions from `author_contact_decision.questions`, each stating what this attempt assumed;
5. says that shared code will be published with our results, with full attribution to the authors;
6. is signed by the sender, on behalf of the collaboration, with the project coordinators named in the template.

The general request for code is part of the message, not of `questions`. Do not copy the template's text or the coordinators' names into the repository; link the template instead. If the authors attach conditions to what they share, record them in the contact's `response` and ask a human before publishing anything.

After a reply, fill `response`, `response_at` and `changed`. If it replaces a guess or resolves a gate, reopen the attempt. If no reply has come, move `no_reply_as_of` forward when the record is next edited.

```json
"author_contact_decision": {
  "reason_code": "contacted",
  "detail": "The test split is unpublished and only the authors know it."
},
"contacts": [
  {
    "id": "author-questions-1",
    "kind": "post_attempt_author_clarification",
    "party": "The paper's authors",
    "sent_at": "2026-12-02",
    "sent_by_role": "study team member",
    "purpose": "Ask which signers form the test set. An answer would replace the guessed split.",
    "related_ids": ["signer-split"],
    "results_disclosed": false,
    "response": null,
    "response_at": null,
    "no_reply_as_of": "2026-12-20",
    "changed": null
  }
]
```

## Final consistency checks

Before handoff:

- every target ID is unique and has one terminal result;
- every result points to an existing run and raw artifact by internal ID;
- paper/candidate IDs agree across JSON files;
- `reproduction.json` and `README.md` use the same overall status and preference level;
- commands, hashes, pins, data identity, guesses and deviations, noncompliance, patches, dead ends, contacts, runtime, and compute identifiers are complete;
- templates contain no examples, alternatives, or placeholder markers;
- the retained full run reaches metric parsing, or a representative preflight does when the full run is gated.

Run the validator, fix all errors, and inspect the final diff. The validator checks structure and cross-file invariants; it does not replace scientific review.
