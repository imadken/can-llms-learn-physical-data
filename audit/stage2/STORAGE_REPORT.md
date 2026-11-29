# Stage 2 storage review — 29 November 2026

Storage implementation and historical migration are complete. **Production remains
paused pending author review.** The interrupted full Stage 2 production controller
and trainers still need implementation and native integration validation; this report
does not declare the entire scientific campaign ready.

Reference: `a3d3ebad05a3a6a05793c6863634cf5b6c15fa01`, branch
`research/effect-pretraining-stage2-v1`. Changes are local only; no public push.
Storage implementation: `92074cd4608c5f1e1ac1002784f1c2df47af5e10`.
The subsequent local evidence commit contains this report and measured manifests.

## Actual storage and migration

The live filesystem identifies `/mnt/Sirius` as CIFS from
`//10.12.20.200/Sirius`. Archives use the dedicated namespace
`/mnt/Sirius/PGX/projects/can-llms-learn-physical-data`. The granted `labuser` group
passes a real write/fsync/remove probe; this older session uses `sg labuser`.

| Measured after migration | Available |
|---|---:|
| Local SSD | 178.88 GB / 166.59 GiB |
| NAS | 1,759.09 GB / 1.60 TiB |

Before migration, this project's completed checkpoints occupied 29.96 GB;
demonstrations occupied 6.37 GB and other retained numerical/replay evidence about
80.76 MB logically. Pinned model/tokenizer assets add about 0.91 GB outside the
checkout. Demonstrations and model assets remain on SSD, shared across all jobs.
No production Stage 2 corpus exists yet; its numerical-data allowance is 2 GiB.

Migrated **25 completed Stage 1 checkpoints and one review bundle**, preserving all
29,965,034,582 source bytes. Net local allocation recovered, after compatibility-link
blocks: **29,965,127,680 bytes / 27.91 GiB**. Each file was copied, size/SHA256 verified,
registered on both storage tiers, and only then replaced locally with an exact-byte
NAS symlink. Existing manifests, protected science, manuscript and user files remain
unchanged. The small replay files stay local. No unrelated files, caches,
environments or Git history were removed.

[Migration manifest](migration_manifest.json) records every source, destination, size
and digest. [Candidate report](migration_candidates.json) lists other projects for
owner review only: ARGLLM artifacts 104.03 GB, Phyver outputs 68.79 GB, ESANN2027
cache/results 53.67/32.88 GB, NeuroSymAgent artifacts 18.12 GB, and prior AxisGuide
artifacts 43.89 GB. These are directories, not verified inactive runs. The HF cache
contains at least 40.06 GB, chiefly different Qwen models; one unreadable directory
prevents a complete total. No duplicate of the active SmolVLA model was established.

## Revised capacity plan

GB denotes decimal bytes; GiB denotes 2^30 bytes. This separates cumulative output
from additional local working storage; existing shared assets are already provisioned.

| Cumulative Stage 2 checkpoint storage | Estimate |
|---|---:|
| Previous retention: all 174 points with full Adam state | 208.54 GB |
| Exact scientific weights at all 174 points | 69.51 GB |
| Final optimizer/scheduler/RNG state for 78 completed fits | 62.32 GB |
| Optimized total, reusing final scientific weights | **131.83 GB** |

Measured native files are about **0.400 GB scientific / 1.199 GB resumable**, with
original precision unchanged. Final resume bundles reference the existing final
weights and add training state once. Two rolling full checkpoints cover the active
job; all required 1,000/2,500/5,000 numerical and early/final downstream weights remain.

The original **250 GB** figure was a rough cumulative forecast. A measurement-based
reconstruction is 208.54 GB full-state checkpoints + 36.66 GB conservative
uncompressed rollout evidence + 2.15 GB numerical data = **247.34 GB**, before small
outputs/reserves. It was not a measured peak SSD requirement.

The revised peak model totals **9.58 GiB additional local work**: two recovery slots,
the next atomic full-state write, a scientific write, final training-state temporary,
SSD staging, numerical data, one milestone's outputs, logs and manifests. Adding the
10 GiB free reserve gives a 19.58 GiB admission floor. The operational policy is more
conservative: **32 GiB working envelope + 10 GiB reserve = 42 GiB local headroom**
(45.10 GB). Active jobs are sequential. Actual files and temporary writes are checked
before admission; exhausted capacity pauses progress instead of dropping evidence.

Plan for **171.72 GB additional NAS output**, including the 36,000-rollout bound,
numerical data and a 1 GiB logs/metadata/serialization allowance. Including migrated
history and a 10 GiB NAS reserve requires **212.42 GB total NAS allocation**. Rounding
to **220 GB** also covers an optional one-time 7.28 GB backup of shared model/data
assets; that optional backup has not been made. The historical 29.97 GB is already
allocated, so it is not an additional free-space requirement now. Optional extra
diagnostic fits require their own capacity estimate.

## Implementation, validation and throughput

The store verifies live mount identity and uses directory-bound I/O to prevent writes
into an unmounted local mountpoint. Checksummed objects, mirrored registries and
journals support retry/recovery. On-demand checkpoint reads stage to SSD; redundant
staging copies are removed only after NAS verification. Completed jobs archive before
the next worker; completed evidence is bundled losslessly after its consumers finish.
Shared immutable asset manifests prevent per-regime model/dataset duplication.
Rolling cleanup also recovers from interruption after recording supersession.

**43 tests passed**, plus Ruff lint/format checks. Tests cover exact resume with Adam,
scheduler and Torch/NumPy/Python RNG; original dtype preservation; interruption,
corruption, missing NAS, staging, registry recovery, shared assets, two-slot retention,
and admission accounting. All 78 fits and 174 scientific points traverse the complete
synthetic storage DAG. NAS outage tests simulate mount disappearance; the live share
was not unmounted. [Validation evidence](storage_tests.log) and
[preservation checks](preservation_validation.json) are retained.

Real native numerical and ordinary multimodal checkpoint reconstructions each
preserved all 155 trainable keys, frozen-base digests and optimizer state, with
**bit-identical fixed-input/noise CPU inference**. No native optimizer update or
production rollout was performed. Real NAS-to-SSD staging restored a 1.20 GB
historical checkpoint and removed its verified redundant staging copy afterward.

Historical archival averaged **33.68 MiB/s**, including repeated checksum reads;
the real staging context took 30.93 seconds including checks and cleanup. This is
storage validation, not measured training throughput. Training samples and model
execution stay on SSD. NAS transfers add milestone latency and should be amortized
across a fit; checkpoint staging occurs once per consumer job, not per update.

Storage capacity is no longer a blocker. Author review remains required before
production. Completing the interrupted scientific locks, production workers,
evaluation/transfer integration and bounded resource profiling remains necessary
before an execution-ready campaign claim. Six paired seeds, five regimes, both demo
budgets, corpus size, schedules, precision, statistics and 36,000 rollouts are unchanged.
See [development instructions](../../docs/development.md) for the storage commands;
none launches production training.
