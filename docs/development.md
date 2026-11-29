# Implementation and existing environment

The scientific README and protocol are locked. Their hashes are checked by
`effect_pretraining.integrity.verify_release`; implementation instructions are kept here.

`resolved_environment.json` records inspected dependency paths and exact source/model
revisions. `scripts/run.py` creates ignored local pointers to those installed sources,
selects existing OSMesa libraries for CPU rendering, and runs commands through `uv`.
It does not install packages, change another checkout, or alter shared software.
The public checkpoint is loaded strictly using official LeRobot source. The nearby
AxisGuide model fork is excluded.

Run from the repository root:

```bash
python3 scripts/run.py -m pytest -q
python3 scripts/run.py -m ruff check src tests scripts
python3 scripts/run.py -m ruff format --check src tests scripts
```

The native correctness check additionally takes `--checkpoint` and `--vlm-assets`,
using the corresponding inspected paths in `resolved_environment.json`:

```bash
python3 scripts/run.py -m effect_pretraining.checks --checkpoint CHECKPOINT --vlm-assets VLM_ASSETS
```

The fixed numerical collector is:

```bash
python3 scripts/run.py -m effect_pretraining.collection --artifacts ARTIFACT_DIRECTORY
```

It refuses to overwrite an existing collection marker. It records 100 native reset
attempts, ten fixed warm-up actions per attempt, capped contact setup on odd episodes,
and at most 200 retained actions per episode. It never retries to improve contact or
residual outcomes. Full artifacts belong in ignored `artifacts/` or another verified
storage location; small manifests and factual results belong in `audit/`.

`NumericalFlow` preserves native SmolVLA time/noise sampling, decoder/expert computation
and denoising, while adding a linear effect token after the state. Causal prefix blocks
and an attention padding mask isolate masked effects. Loss averages the seven physical
action coordinates. Only native action-generation weights are exported for transfer.
The shared effect transform and initial RMS calibration use complete nominal TRAIN
windows and a separate paired projector RNG. No training entry point may run before
both prescribed profiles, valid data, storage and resource admission are established.

`effect_pretraining.residuals` executes the fixed 400 reference replays and single ridge
diagnostic; `effect_pretraining.plots` renders its two-panel figure and source CSV.
`effect_pretraining.preparation` computes training-only effects and initial projector RMS.
These programs take the same `--artifacts` directory.

The acquisition runner, `effect_pretraining.training`, admits only complete measured
profiles and balanced six-fit 250-update rounds. The persistent entry point
`effect_pretraining.campaign` keeps one CUDA context alive through those rounds,
the fixed acquisition evaluation and the admitted S fit/evaluation. The full reservation,
including CPU replay between accelerator phases, counts once against the ceiling.
Actual completion is recorded in `audit/status.json` and the per-component JSON/CSV
outputs; successful CPU checks alone do not establish production completion.

The initial CUDA profile failed before its first update. Its failed record and platform
diagnostics are retained. After the prerequisite is repaired, an explicit
`--recover-pre-update-fault` flag on `effect_pretraining.profiling` preserves the failed
record before attempting the original profiles. It refuses to overwrite completed
profiles. It changes no schedule, condition, effective batch, objective or precision.

Raw official LIBERO observations are post-action. The S loader pairs observation row j
with actions[j+1:j+17] and excludes the final incomplete window. Both camera images use
the source-verified native 180-degree rotation and native SmolVLA resize/pixel processing.
Trainable action/state master parameters and Adam moments stay FP32 under BF16 autocast;
the frozen VLM keeps its native dtypes.

The final read-only checkpoint and paired-stream audits are:

```bash
python3 scripts/run.py -m effect_pretraining.training_audit --require-final
python3 scripts/run.py -m effect_pretraining.training_audit --baseline --require-final
python3 scripts/run.py -m effect_pretraining.plots --artifacts ARTIFACT_DIRECTORY --component neural
python3 scripts/run.py -m effect_pretraining.reporting --artifacts ARTIFACT_DIRECTORY
```

The baseline audit is used only if S completed; partial or deferred components must
retain their actual status. Reporting can summarize an interrupted evaluation's
existing episode CSV without additional rollouts, and distinguishes unperformed
episodes from measured failures.

`scripts/watch_campaign.py` is an immediate, one-shot backup for the active campaign's
hard deadline. It verifies the owned process and reservation identity, exits when the
campaign exits, and creates no scheduled continuation. It does not control unrelated
processes. The internal reserve guard also refuses a new phase within the final
180 seconds; the external guard covers the already-loaded campaign revision.

After committing implementation and small results, run `scripts/package_review.py`
directly through the existing `uv run --no-project --no-config` interpreter with
`PYTHONPATH=src`. Do not wrap packaging with `scripts/run.py`, because that logger
would create an uncommitted command record during the clean-result check. The bundle
records committed code/results revisions and full-artifact hashes, includes the five
fixed replay examples, and receives an external SHA256 file. Unrelated worktree files
are preserved. No remote push is part of this workflow.

## Stage 2 tiered storage

Storage preparation is separate from production authorization. The operational policy
is `configs/stage2_storage.json`; the storage plan is approved, while the final
production review remains separate. The Stage 2 controller connects the native workers
and verified archival hooks. None of the storage commands starts training, collection,
or confirmatory evaluation.

`scripts/stage2.py` reuses the pinned interpreter, official native sources, and OSMesa
settings while keeping new state under `artifacts/stage2-storage` and `audit/stage2`.
Do not use the Stage 1 command logger to add new preparation records to old evidence.

The actual NAS is the CIFS mount `/mnt/Sirius`, source `//10.12.20.200/Sirius`.
The dedicated namespace is `/mnt/Sirius/PGX/projects/can-llms-learn-physical-data`.
`MountGuard` checks the live mount table, source, filesystem and device, and uses
directory-bound file descriptors. An unmounted NAS cannot silently become a local
mountpoint-directory destination. The access grant uses the `labuser` group. Sessions
started before that grant must refresh their group membership; for this session use:

```bash
sg labuser -c 'python3 scripts/stage2.py storage-bind --mount /mnt/Sirius --archive-root /mnt/Sirius/PGX/projects/can-llms-learn-physical-data'
python3 scripts/stage2.py storage-audit
python3 scripts/stage2.py storage-migrate
sg labuser -c 'python3 scripts/stage2.py storage-migrate --apply'
python3 scripts/stage2.py storage-test --all
python3 scripts/stage2.py storage-dry-run
```

The migration command permits only this project's completed Stage 1 checkpoints and
review bundle, checks their historical SHA256 manifest and current usage, and never
migrates another repository's data. Other repositories and model caches appear only
in the candidate report. Source files remain intact until a temporary NAS copy is
fsynced, size/hash verified, finalized, and registered both locally and on the NAS.
Original paths then become exact-byte compatibility symlinks. Retrying an interrupted
command is idempotent. The registry is
`artifacts/stage2-storage/archive_registry.json`; its independent NAS records support
`TieredStore.recover_registry()` if local metadata is lost.

`CheckpointRepository` has two formats. Scientific checkpoints contain exact original
precision trainable parameters, architecture/base references, progress, digests and
provenance. They exclude optimizer state and the unchanged frozen backbone. Active
resumable checkpoints contain those parameters plus complete optimizer, scheduler,
Python/NumPy/CPU/CUDA RNG and progress state. Only two verified rolling recovery
slots remain for the active job, with capacity reserved for the next atomic write.
Superseding an older rolling slot does not remove any required scientific checkpoint.

Numerical scientific weights at 1,000/2,500/5,000 updates and downstream early/final
weights are always retained. On job completion, final resumable state is archived as
an immutable two-object bundle: the already archived final scientific weights and
the optimizer/scheduler/RNG state. Both parts are checksum-bound and verified before
local full-state copies are removed. This avoids storing the final weights twice.
`final_payload()` reconstructs the complete state, and `restore_payload()` restores it.
Earlier numerical weights supply downstream transfer directly through an in-memory
key selection; no separate persistent copy of each numerical export is needed.

`TieredStore.local()` verifies and stages archived data on SSD, leases the staging
copy, and removes it only after the persistent copy is verified. Models and the
shared demonstration datasets stay local and read-only through their existing native
loaders. `SharedAssets` records one immutable source per asset; changing an asset
causes checksum validation to fail. No per-regime demonstration or VLM copies are made.

`StorageAwareManager` admits one worker, accounts for existing files, next atomic writes,
staging and reserves, and drains pending completed-job archival before another job.
A NAS failure leaves the newest local recovery state; a different job cannot bypass
pending recovery. Completed milestone evidence is bundled losslessly to reduce NAS
small-file traffic. Analysis JSON stays local. Raw files are evicted only after the
milestone and its consumers are complete; `staged_milestone()` restores them on demand.
The production controller uses these worker/checkpoint hooks for every admitted job.

The measured storage report and current review gate are in `audit/stage2/STORAGE_REPORT.md`
and `audit/stage2/storage_gate.json`. Current full-campaign readiness is recorded in
`audit/stage2/READINESS_REPORT.md`. A dry run is not authorization to execute production.


## Stage 2 execution and review

`research/STAGE2_PROTOCOL.md` and `research/STAGE2_ANALYSIS_PLAN.md` implement the
v5.6 commitments separately from Stage 1. `configs/stage2_locked.json`, the committed
run manifest, frozen input mirrors, and `STAGE2_RESEARCH_LOCK.json` bind all seeds,
inputs, code, profiles and common asset digests. Run `prepare` to reconstruct local
input manifests, and `freeze` only after completing the documented validation. The
controller rechecks the lock and dependency outputs at milestone boundaries.

Preparation commands (these do not authorize production):

```bash
python3 scripts/stage2.py prepare
python3 scripts/stage2.py dry-run
python3 scripts/stage2.py validate
python3 scripts/stage2.py status
```

Completed engineering profiles are preserved and not silently repeated. The bounded
validation entrypoints are `engineering-collect`, `profile-hardware`, `profile-rollout-io`,
`validate-cameras` and `validate-optimized-rollout`; their existing evidence is in
`audit/stage2`. The reviewed pre-update CUDA recovery flag preserves its failed record.
No production corpus or confirmatory trained policy is created by those commands.

The exact production command, with the reviewed lock digest and measured resource
ceilings, is in `audit/stage2/READINESS_REPORT.md`. `launch` requires that explicit final
review confirmation. The runtime authorization is stored separately from the frozen
configuration. After authorization, resume without repeating approval:

```bash
sg labuser -c 'python3 scripts/stage2.py resume --artifacts artifacts/stage2-v1 --max-wall-hours 600 --max-accelerator-hours 600'
python3 scripts/stage2.py status --artifacts artifacts/stage2-v1
```

`milestone JOB_ID` accepts the same resource flags and requires completed dependencies
and existing production authorization. Graceful SIGINT/SIGTERM requests stop at a safe
boundary. Resume verifies recovery state and never repeats a valid evaluation failure.
A technical evaluation case has one identical retry, with its fault history retained.
Resource accounting includes full GPU-worker reservations, model construction and
archival; wall accounting includes CPU milestones. Abrupt process death conservatively
charges the unclosed reservation gap. Native admission needs 12 GiB available host
memory; the live monitor keeps a 2 GiB memory reserve and the approved SSD reserve.

Camera sensors retain native sampling/filter/delay clocks. Only RGB renders for unused
intermediate actions and warmup observations are skipped; the policy still receives
exact native frames at every four-action boundary. All-task byte-identical RGB and
trajectory parity plus a native optimized rollout validate this change. No rollout
horizon, action, noise, precision or outcome definition changes.

`make_diagnostic` / `run_diagnostic` in `stage2/diagnostics.py` prepare separately reviewed
optional calibrated-nominal and dose cases. They reuse the ordinary trainers, transfer,
evaluation, storage and resume paths. They require their own manifest confirmation and
prior production authorization, and never enter the primary DAG or primary result glob.
Calibrated labels use the shared primary action targets and TRAIN-only SO(3) correction.

`package_evidence` verifies every bundle member, archives to the NAS, and recovers
interruption after registration/eviction. It captures scientifically complete results
while the controller finalizes packaging status. The immutable NAS registry and bundle
manifest reference large datasets, weights, optimizer states and simulation evidence.
Shared backup assets keep their original SSD copies; resolution prefers the verified
SSD source and stages the archive only when the local source is absent.
