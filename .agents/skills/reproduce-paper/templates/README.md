# <paper short name> reproduction

**Paper ID:** `<paper_id>`

**Citation:** <full citation>

**Paper:** <canonical URL> · **Code/artifacts:** <URLs or none found after search>

**Preference level:** <1, 2, or 3>

**Pipeline status:** `<pipeline_status>`

**Numerical agreement:** `<agrees, does_not_agree, or not_assessed>` — <assessment basis>

**Attempt date:** <date>

## Reproduction agents

| Agent ID | Model and version | Agent application | Contribution | Attribution evidence / unknowns |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

Mirror `reproduction.json.agents`; include exact model IDs and application versions when known. Link each run through its `agent_ids`. Distinguish execution from implementation and later editing. State unknowns explicitly, including historical runs whose executor cannot be recovered from commit/PR evidence.

## Scope and target contract

How the assignment was resolved into `reproduction.json.targets`. Quote the user only for the initial assignment when that wording is needed for transparency. Cite the table/figure/section, rows, systems, datasets/splits, metric definitions and versions, aggregation, seeds, checkpoint rules, and published values. Explain any ambiguity and its resolution. Keep this README as the complete human-readable report; do not create a second report or model-card file.

## Source provenance

| Artifact | Canonical source | Pinned revision / SHA-256 | Role |
| --- | --- | --- | --- |
| Paper PDF |  |  | Target and protocol |
| Published code |  |  |  |
| Weights/configs/supplements |  |  |  |

List all sources considered, including searches performed when the candidate said no code was available, and explain why the selected artifacts are authoritative.

## Results

| Target ID | Paper location | System | Dataset/split | Metric + version | Original | Reproduced | Difference | Terminal reason / evidence |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
|  |  |  |  |  |  |  |  |  |

Account for every target, including numbers not produced. State which original scores were copied from earlier work and whether this attempt reproduced those baselines.

When no target was produced, state the selected `status.blocker` reason code and why it is the earliest blocker that independently prevents the requested pipeline. Report other blockers separately rather than hiding them behind the selected one.

Pipeline completeness and numerical agreement are separate. Conditional runs with behavior-changing invented choices remain evidence, not produced target values, regardless of numerical closeness. Report all observed differences without declaring scientific success or failure.

## How to repeat this

```bash
# Exact setup, data, build, train, and evaluation commands from a fresh checkout.
```

State expected inputs, mounts, outputs, checkpoint/resume procedure, and the one command that reaches each target metric.

## Data provenance and permissions

| Dataset | Version/subset/splits | Source and access date | License/permission and cloud-use basis | Path in Volume `datasets` | Counts / manifest / checksum | Deviations |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |

Document unavailable, mismatched, private, or substituted data explicitly. Never include restricted data or credentials.

## Environment and patches

Container base and digest, resolved dependency manifest, upstream revisions, patch hashes, and relevant host/GPU/driver details. For Modal, record the `huggingface-cache` mount and Hugging Face cache environment; list pinned Hub repositories/revisions rather than treating cached files as provenance.

| Patch | Demonstrated failure | Hypothesis | Why necessary | Behavioral effect | Evidence |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |

If no patches were needed, say so.

## Execution evidence

| Run ID / agent IDs | Attempt / max | Kind / targets | Platform / hardware | Seed/config | Start/end | Exit / terminal state / reason | Failure class | Stop ceilings | Logs/artifacts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |  |

For Modal runs, record profile `repro-sign`, environment, app/function-call IDs, and dashboard links. State the predefined terminal reason code and its specific detail, not an improvised synonym. Link raw metric outputs for every score.

## Guesses and deviations

| ID | Kind | Description | Paper says | This attempt used | Basis | Effect | Scope | Status | Evidence | Related IDs | Affects | Dataset IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |  |  |  |  |

Mirror `reproduction.json.guesses_and_deviations`: one column per field the validator allows, one row per entry, and an empty cell where an entry lacks an optional field. Write each ID in backticks; the validator checks that every ID appears under its heading. Include every missing detail filled in and every departure from the published protocol or released code, even if it seems harmless. Kind is `guess` (the paper is silent), `paper_deviation`, `code_deviation`, `paper_code_conflict` (the paper and the released code disagree), or `paper_internal_conflict` (the paper contradicts itself). Write "None." when the list is empty.

## Noncompliance

| ID | Description | Requirement | Run IDs | Contact IDs | Effect | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |

Mirror `reproduction.json.noncompliance` the same way, one column per allowed field: every point where this attempt did not meet a requirement of the study's own contract, such as a ceiling not declared before launch. These concern the process, not fidelity to the paper, so they never belong under Guesses and deviations. Write "None." when the list is empty.

## Attempts, failures, and dead ends

For each meaningful attempt: hypothesis, cheapest test, observed result, evidence, and whether the change was kept or reverted. Include transient retries, OOMs, build failures, invalid runs, interrupted full runs, and unresolved blockers.

## Candidate flags, ethics, and human evaluation

Record how queue comments, copied-score, ethics, and human-evaluation flags were investigated. State any privacy/ethics gate and whether the reproduction used participants or sensitive data.

## Author and team contact

**Decision:** the `reason_code` from `reproduction.json.author_contact_decision` in backticks, then its detail, and its evidence or draft questions if it has them.

| ID | Kind | Party | Sent | Sent by (role) | Purpose | Related IDs | Results disclosed | Response and date, or no reply as of | Changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |  |

Mirror `reproduction.json.contacts`, with each ID in backticks; write "No contacts were made." when it is empty. Never write reproduced values into questions or messages to authors.
