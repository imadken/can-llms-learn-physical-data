# Stage 2 readiness report

**Ready for final author review and explicit production launch. Production remains paused.**
No implementation or native-validation blocker remains. No confirmatory corpus episode,
fit or task rollout has been launched. The long production schedules are deliberately
unexecuted; validation uses disposable engineering schedules and synthetic matrices.

- Repository: `imadken/can-llms-learn-physical-data`
- Local branch: `research/effect-pretraining-stage2-v1`
- Authoritative reference: `a3d3ebad05a3a6a05793c6863634cf5b6c15fa01`
- Implementation: `4183ae26094928dcc192b913953396628ad17088`
- Protocol lock SHA256: `99bb66da1a72b6cd3c7fb481c489f69bb5c34ba3b1278b29d72ba56a0cb317f1`

Preserved storage commits: `92074cd`, `a5ff75f`. Nothing has been pushed publicly.

## Implemented and exercised

The 225-job controller executes dependency-checked environment validation, protocol
locking, one-attempt corpus collection, numerical preparation, 18 numerical fits,
compute allocation, 18 acquisition jobs, 60 downstream fits, 120 early/final evaluation
jobs, analysis and NAS evidence packaging. Six fresh paired seeds, all ten tasks,
nested 10/40 demo budgets, 100,000-transition target and 36,000 task rollouts are unchanged.

Native workers reuse the validated numerical and ordinary model primitives. They
preserve paired counter-derived windows/noise/time/masks, the full learning-rate
trajectory, frozen VLMs, FP32 trainable/Adam states and BF16 autocast. Transfer checks
source identity, lock, frozen base, exact keys, dtypes and parameter values, excludes
the temporary interface, and resets the optimizer. The native chained fixture ran the
actual numerical/task workers for two/three updates, including calibrated labels,
state-projector learning, required scientific points and final NAS resume bundles.

The deterministic collector retains all valid attempts, raw/controller/contact
information, integration traces and full numerical snapshots. Its final engineering
fixture completed eight episodes: contact-attempt episodes recorded 44, 20, 162 and
181 retained contact steps. The earlier interface-serialization fault and its attempts
remain preserved. The already validated contact geometry was reused without retuning.

Acquisition freezes same-context target pairs before fitting, evaluates native
matched/masked/mismatched/P controls, original and supplied-goal errors, common measured
goals and zero displacement. The conservative criterion checks both continuous-error
channels against P and masking separately for each seed; all six decisions are reported.
Acquisition does not select downstream training.

Demonstration manifests select 40 TRAIN plus five separate validation trajectories per
task, with the first ten nested. Reset indices 20–49 and source hashes are frozen for
both checkpoints. Raw demonstration/reset matches are reported; independence after
conversion/warmup is explicitly unresolved, not claimed. Technical faults preserve
partial evidence and have one identical retry; valid task failures are never rerun.

E uses the first P seed's actual retained 5,000-update training duration and the locked
measured task-update rate separately by budget. Its allocation freezes before task
outcomes. Current forecasts are 11,986 / 11,955 total task updates for budgets 10/40;
these are provisional, not substituted for the production timing. Checkpoint/I/O and
construction overhead are excluded from productive-update matching and included in
resource accounting; recovery overhead stays in the resource ledger.

Analysis rejects incomplete, duplicate, faulted or mismatched matrices. C1/C2 use six
paired seed differences and two-sided 97.5% Student intervals; secondary comparisons
are descriptive. CSV/PDF/PNG generation is exercised on a complete 36,000-cell synthetic
matrix. [Synthetic artifacts](synthetic_validation/PROVENANCE.json) are explicitly
marked and are not scientific results. Optional TRAIN-only SO(3) calibrated-nominal
and earlier-dose workers are implemented separately, including ordinary transfer and
evaluation, and require their own reviewed diagnostic plan. They do not enter the
primary DAG or its result glob.

## Validation evidence

- **62 tests passed**, plus lint and formatting. The complete controller DAG was
  exercised with interruption/resume; all 174 scientific points and 78 final fit
  archives were preserved in synthetic execution.
- Native GPU numerical and multimodal resumed updates preserved exact parameters and
  optimizer state. Masked-goal invariance, strict transfer and conditioning removal
  passed; both demo budgets and native acquisition replay were exercised.
- Native ordinary rollout execution passed on preliminary resets with success scoring
  disabled. The optimized production loop also passed an eight-action native check.
- All ten tasks passed exact policy-visible RGB and integration-state parity when
  omitting only unused renders. No actions, horizons, noise, camera conventions or
  policy-visible pixels change. Mean control I/O fell from 152 ms to 42 ms.
- Packaging verifies member hashes, copies/registers/evicts safely and recovers a crash
  after NAS registration. Technical-fault evaluation retry and shared SSD preference
  are tested. Stage 1 locks, manuscript, old audit and original user files are unchanged.

Evidence: [full validation](readiness_validation.json), [test log](readiness_tests.log),
[native profiles](hardware_profile.json), [worker chain](native_worker_chain.json),
[camera parity](camera_equivalence.json), [source/input lock](../../STAGE2_RESEARCH_LOCK.json).

## Measured resources and planning duration

| Path | Mean update | Peak CUDA allocation | Peak CUDA reservation |
|---|---:|---:|---:|
| Numerical, effective batch 128 | 0.410 s | 2.86 GiB | 3.08 GiB |
| Task, 10 demos, effective batch 32 | 1.031 s | 3.91 GiB | 4.01 GiB |
| Task, 40 demos, effective batch 32 | 1.047 s | 3.91 GiB | 4.01 GiB |

Native admission requires 12 GiB available host/unified memory; live monitoring retains
2 GiB and the approved disk reserve. The initial CUDA allocation failure preceded its
first update; the author's cache flush/compaction repaired it. Its record is preserved.
Future faults pause safely; long-run hardware availability is not guaranteed.

Training projects to **190.3 hours (7.9 days)**. Full 300-action evaluation projects to
**251.1 hours (10.5 days)** with the validated render optimization. Corpus collection
projects to 22.5 minutes. The plan adds five hours for checkpoint/NAS work and 25%
contingency. Timing assumes the profiled workload and steady inference; cold starts
and archival are covered by the allowance.

| Average rollout length scenario | Total planning duration with allowance/contingency |
|---|---:|
| 100 actions | 15.9 days |
| 200 actions | 19.6 days |
| 300 actions, full horizon | **23.3 days / 558.5 hours** |

These are extrapolations, not observed completion times or predicted success. The
proposed explicit ceilings are 600 wall hours and 600 GPU-worker reservation hours.
Limits and signals stop at safe boundaries; an abrupt crash is conservatively charged
until recovery. Operational ceilings may be reviewed again if throughput changes.

Storage remains **32 GiB working envelope + 10 GiB free reserve = 42 GiB local headroom**.
Measured local availability is 166.6 GiB and NAS availability
1.59 TiB. The actual CIFS mount is `/mnt/Sirius`, source
`//10.12.20.200/Sirius`; namespace:
`/mnt/Sirius/PGX/projects/can-llms-learn-physical-data`.

The unchanged primary checkpoint estimate is 131.8 GB cumulative. Provision **230 GB
NAS total** for primary output, preserved history, reserves, shared-asset backups and
bounded engineering evidence. All 23 shared model/config/demo assets now have verified
NAS backups; all active SSD originals remain. Training reads stay local. The prior
26-file migration and 27.9 GiB recovery remain intact.

## Author-reviewed launch, resume and monitoring

Do not run the launch command until the final review is approved. Its confirmation
argument is the exact reviewed lock digest; the command creates runtime authorization.

```bash
sg labuser -c 'python3 scripts/stage2.py launch --artifacts artifacts/stage2-v1 --max-wall-hours 600 --max-accelerator-hours 600 --confirm-production-review 99bb66da1a72b6cd3c7fb481c489f69bb5c34ba3b1278b29d72ba56a0cb317f1'
```

After authorization, resume the same campaign without repeating approval:

```bash
sg labuser -c 'python3 scripts/stage2.py resume --artifacts artifacts/stage2-v1 --max-wall-hours 600 --max-accelerator-hours 600'
python3 scripts/stage2.py status --artifacts artifacts/stage2-v1
```

`milestone JOB_ID` with the same resource flags executes only a dependency-ready job
under the existing authorization. `dry-run` verifies the graph without execution;
`validate` runs tests and frozen-source checks. SIGINT/SIGTERM requests a safe stop.
Operational details are in [development instructions](../../docs/development.md).
The final readiness bundle receipt records its verified NAS object and checksum.

**Remaining requirement: final author readiness review. Production and optional
production diagnostics remain unlaunched; no public push has been made.**
