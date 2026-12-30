# Versioned Research Experiments

Versioned mode reserves a new experiment directory, routes its outputs there,
and writes `manifest.planned.json` and `manifest.final.json`. It does not alter
historical artifacts. The manifest includes input paths and SHA-256 hashes,
declared output paths and hashes of produced files (excluding both manifests),
runtime/dependency versions, command arguments, workflow metadata, execution
status and caught failure details. Fields use `field_status` to distinguish
available, unavailable, unknown and not-applicable values; `unknown_reasons`
explains unknown or unavailable values. Do not infer missing provenance or
reuse an experiment ID after a failure.

## Supported versioned commands

Use the research environment and an existing experiment root, outside the
input directories and protected project `data`, `models`, `reports`, and
`docs` paths. Every execution needs a fresh ID:

```powershell
python -m src.training.run_experiment train --dataset diabetes --experiment-id diabetes-v2 --experiment-root C:\path\to\existing\experiments
python -m src.training.run_experiment compare --dataset diabetes --experiment-id diabetes-compare-v2 --experiment-root C:\path\to\existing\experiments
python -m src.training.compare_brfss_models --experiment-id brfss-compare-v2 --experiment-root C:\path\to\existing\experiments
python -m src.training.validate_brfss_external --experiment-id brfss-external-v2 --experiment-root C:\path\to\existing\experiments
python -m src.training.summarize_metrics --experiment-id metrics-summary-v2 --experiment-root C:\path\to\existing\experiments
python -m src.features.brfss_2024 --experiment-id brfss-prepare-v2 --experiment-root C:\path\to\existing\experiments
python -m src.features.public_disease_benchmarks --experiment-id public-prepare-v2 --experiment-root C:\path\to\existing\experiments
python -m src.training.evaluate_liver --experiment-id ilpd-grouped-v1 --experiment-root C:\path\to\existing\experiments
```

Replace the example IDs and root. The root must already exist. The generic
runner handles one configured dataset per run; `--data-dir` selects prepared
input, and comparison-only `--models-dir` selects read-only reference configs.
Its training options are `--random-state` and `--max-iter`. The specialized
BRFSS comparison reads existing configs, schemas, metrics and serving pipelines
but sends candidate models, selected pipelines, configs, schemas, reports and
figures to the experiment directory. External-year evaluation reads frozen
models/configs/schemas and preserves saved thresholds. The metrics summarizer
reads metrics only. Both preparation CLIs route prepared datasets, provenance,
reports and figures to the run directory.

For versioned BRFSS external evaluation, the planned manifest records the
source and per-task model/config/schema hashes, model families, ordered
schemas, thresholds, and evaluation configuration before scoring. The
evaluator rechecks inputs before and after scoring and before completion,
and rejects a report whose provenance, feature order, or thresholds disagree
with the plan. Failures are recorded in the final manifest where possible.
Versioned mode rejects missing model family, feature columns, or selected
threshold and rejects a non-finite or out-of-range threshold before reserving
the run; the unversioned CLI retains its existing threshold fallback.
The source revision is recorded only when the source SHA-256 matches the
pinned 2023 conversion; otherwise the revision is unknown, not inferred from
the path. The historical unversioned CLI remains available and does not
provide these manifest checks.

These are before/after checks, not immutable filesystem snapshots: they cannot
rule out an input being changed and restored between checks. Use trusted,
access-controlled input directories. Prepared cohorts are generated in memory
from the hashed source; no separate prepared-file checksum is claimed.

Output path overrides that conflict with versioned paths are rejected. The
BRFSS comparison, external evaluator, summarizer and preparation commands keep
their historical defaults when versioning flags are omitted, so those legacy
commands can overwrite their historical outputs. The legacy preprocessing
notebook, direct generic comparison/training commands and user-specified
inference `--output` are also outside this protocol. Inspect their output paths
before running them.

The final manifest status is `completed` or `failed`; a comparison is failed
if any candidate or test evaluation fails. Caught failures record partial
output hashes and error details. Process termination, disk errors, or manifest
write failures can leave only planned metadata or partial artifacts. Input
hashes are checked after execution for supported workflows.

Atomic reservation and resolved-path containment prevent ordinary collisions
and path escapes. They do not protect against malicious concurrent filesystem
changes, junction replacement after validation, disk failure, or unrelated
commands writing to the run directory. Use a trusted, access-controlled
experiment root and inspect partial outputs after failures.

## Manual protocol for unsupported workflows

1. Select an existing experiment root outside historical data, model and report
   directories, and reserve one new directory with
   `reserve_experiment_directory(root, experiment_id)` from
   `src.training.experiment_safety`. The root must already exist. IDs contain
   1-64 lowercase ASCII letters, digits, hyphens or underscores, starting with
   a letter or digit. Reservation fails if the name exists. It does not guard
   later writes or stop other commands using different paths.
2. Explicitly direct every candidate, model, JSON, Markdown and figure output
   into that reserved directory. Check all command defaults first. Never pass
   existing historical model directories to a command that can write to them.
   The supported BRFSS comparison versioned mode writes candidates and config
   updates only under its experiment directory; do not use its legacy mode for
   a sensitivity run that must preserve serving artifacts.
3. Before execution, create a manifest in the reserved directory using exclusive
   creation (`open("x")`); record a planned status. After outputs are complete,
   create a separate final manifest exclusively, without changing the planned
   manifest. Record unknown values as `null` with an explanation, not guesses.
   The manifest is not automatically generated by the reservation helper.
4. Record: experiment ID; dataset version, source and prepared-input SHA-256;
   target definition; ordered feature schema; split strategy, group definition,
   row/group assignments or fingerprints, class counts and random seed; model
   family and hyperparameters; validation selection metric; calibration method;
   decision threshold and its selection partition; Python and all relevant
   library versions; exact command; output paths; and SHA-256 for each output
   artifact. State explicitly when calibration or thresholds do not apply.
5. Freeze selection and threshold decisions before inspecting test results.
   Compare historical results only with their original split and protocol
   caveats, and report any missing provenance.

The dedicated liver evaluator pins the [Phase 2B protocol](../research/PHASE-2B-LIVER-EVALUATION-PROTOCOL.md)
by SHA-256 and checks the source and prepared input hashes. It saves candidate
pipelines, split assignments, development results, a frozen validation decision,
and winner-only test metrics beneath the new run. It does not accept output
overrides or modify the historical public benchmark comparison. Grouping exact
profiles does not establish patient identity. The
[Phase 2B report](../reports/PHASE-2B-LIVER-EVALUATION-REPORT.md) records the
original execution and limitations.
