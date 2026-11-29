# Stage 2 protocol

Authority: Stage 1 manuscript v5.6, commit
`a3d3ebad05a3a6a05793c6863634cf5b6c15fa01`, and the author's Stage 2 preparation
instructions. This separate protocol preserves the Stage 1 submission and evidence.
The author approved storage preparation on 29 November 2026. Full production still
requires the final readiness review and explicit launch authorization.

## Fixed design

Use the pinned public SmolVLA base and official LIBERO-Goal, all ten tasks. Numerical
conditions are P/K/D; ordinary downstream conditions are P/K/D/S/E. Fresh paired
training seeds are 11001, 12002, 13003, 14004, 15005 and 16006. Numerical fits are
shared across the 10- and 40-demonstration budgets. No preliminary trained policy
counts as a confirmatory replicate.

The primary DAG contains 18 numerical fits, 60 downstream fits, 18 acquisition jobs,
120 early/final evaluation jobs and 36,000 task rollouts. Auxiliary environment,
locking, collection, preparation, compute, barrier, analysis and packaging milestones
give 225 total jobs. Acquisition outcomes never select which fits proceed.

Numerical fits have 5,000 updates, batch 128; ordinary task fits have 10,000 updates,
batch 32. Horizon/state/action/effect dimensions are 16/8/7/6. Use the established
AdamW recipe (1e-4 peak, betas .9/.95, epsilon 1e-8, weight decay 1e-10, gradient norm
cap 10), ten-percent linear warmup and cosine decay to 2.5e-6. Trainable masters and
Adam moments stay FP32; BF16 autocast and native frozen dtypes remain unchanged.
Microbatches 16/8 preserve the full effective batches. Noise, flow time, mask and
sample streams depend explicitly on seed and update, paired within each comparison.

## Numerical corpus and conditioning

Schedule exactly 500 native reset attempts with 200 retained transitions each, targeting
100,000 transitions. Alternate intended free motion and geometry-assisted contact
attempts. Episodes 0–399 train, 400–449 develop and 450–499 evaluate, giving balanced
categories within the 80/10/10 episode split. Split before extracting complete windows.
The immutable schedule records reset seed 1942026 + episode and action SeedSequence
[1942026, episode]. Contact setup uses the already validated collision-geometry
approach, 240-action cap and 10 mm waypoint arrival tolerance, after ten warmup actions.
The interaction generator is fixed before outcomes and uses no demonstrations or
task-success objective. Keep all valid scheduled trajectories, including no-contact
contact attempts. Log actual movable-object pairs at every physics substep.

Save raw states/actions, endpoint poses, integration-state traces, controller details,
XML, intended categories, timing, checksums, and full controller/simulator snapshots
at offsets 0/32/64/96/128/160 in development/evaluation episodes. A failed native reset,
nonfinite state or interrupted attempt is recorded separately, with partial evidence;
never replace it with another episode. Report any shortfall from the target. An
interrupted process resumes at the next unattempted scheduled ID. Empty required
data/bank strata block execution rather than trigger replacement sampling.

The ideal map uses initial pose and commands only, with the verified controller
scaling, clipping, frame and limits. Realized controller targets are diagnostic evidence,
never inputs to nominal labels. Measured rotation is Log(R_initial^T R_endpoint).
Use nominal TRAIN-only mean and population standard deviation with 1 mm / 1 degree
scale floors. Calibrate each seed's paired linear projector using the fixed evenly
spaced subset of at most 512 TRAIN windows and RNG 800000 + seed. Keep native state
projection and VLM frozen during numerical fitting. Mask the numerical token with
probability .2, preventing state tokens from relaying the masked goal.

## Acquisition bank and operational criterion

Freeze selection using RNG 1962026 before fitting: 16 scheduled evaluation snapshots
per intended category, 32 snapshots total. Choose independently of observed contact,
motion or success. An invalid selected episode blocks acquisition; do not select a
replacement. At each snapshot, retain two same-context reference chunks: the collected
chunk and one independently seeded fixed excitation. Execute both from the identical
complete restored snapshot to define paired nominal and measured goals.

Use identical generation noise within each seed/snapshot across regimes and target
interventions. K receives nominal goals; score its native test through the ideal map.
D receives measured goals; score its native test by executing all 16 generated actions
from the restored snapshot. Evaluate matched, masked and same-context mismatched
goals. Score mismatch relative to both original and supplied goals. P is the neutral
reference in each space. Report a common measured-goal comparison separately, including
K's changed conditioning distribution, plus the analytic zero-displacement reference.

The prespecified conservative continuous-error interpretation requires matched
conditioning to reduce **both mean translation and mean rotation error relative to
both P and masking**, as well as at least ten percentage points more joint attainment
than each comparator. Joint tolerance is 10 mm and 5 degrees. Report all six seed
decisions; acquisition is established across this replication only if all six meet the
criterion. Mismatched supplied-goal following is a separate descriptive result. This
rule is frozen before confirmatory acquisition outputs; acquisition is never a
training-selection gate. Saved doses 1,000/2,500/5,000 can use this same bank.

## Demonstrations, transfer and evaluation

For each task, deterministically permute official trajectory IDs using SeedSequence
[1972026, task_id], validate trajectories, take 40 valid training trajectories and the
next five valid validation trajectories. The first ten training trajectories form the
nested smaller budget. Record all technical exclusions; training and validation IDs
are disjoint before window extraction. Preserve post-action observation alignment
obs[j] → actions[j+1:j+17], camera rotations, native preprocessing and coordinates.
Use one immutable shared HDF5 source per task, with identical sampling within paired
regimes. Validation examples never enter training or schedule selection.

P/K/D transfer only the native action-generation parameters from their matching
seed's 5,000-update numerical checkpoint. Assert exact key/value/dtype coverage,
remove all numerical tokens/projectors, and reset Adam. S/E start from the common
base. Train ordinary state projection and action generation, freezing the VLM in all
conditions. Save the 5,000-update task checkpoint on the same final training trajectory.

For E, use the first prespecified P numerical fit (seed 11001) as the actual complete
5,000-update timing source. Synchronized update time includes data sampling and
optimizer updates, excluding construction, checkpoints and acquisition. Divide its
measured duration by the locked engineering mean task-update duration separately for
each demonstration budget; round with floor(ratio + .5). E's total is 10,000 plus that
many updates, from the common base with the same demos and a lengthened schedule.
Freeze this allocation before task evaluation. Preparation profiles provide a forecast,
not a substitute for the actual full numerical duration. Record realized E extra-update
time and matching discrepancy without revising the allocation after observing success.

Use official reset indices 20–49 for each task at early and final checkpoints; all
conditions share these banks. Hash the source files, selected states and BDDL. These
indices differ from preliminary indices 0–19. Check raw demonstration initial-state
matches and report them; absence of exact matches does not establish independence
after warmup/conversion. Execute ten warmup actions, then at most 300 policy actions,
four per replan and ten flow steps. Counter-derived evaluation noise is paired across
regimes, budgets and checkpoints for the same training seed/task/reset/replan.
Native RGB sampling clocks remain unchanged; rendering is skipped only for frames
that no policy consumes. All ten tasks pass byte-identical policy-frame and physical
trajectory parity against rendering every action. The first policy frame and every
four-action boundary retain the native camera output; action and outcome logic is
unchanged. This avoids unnecessary CPU rendering without changing the experiment.

Valid task failures are retained and never rerun. Technical faults retain partial
evidence and block inference. A resumed worker may retry the identical technical case
once with identical policy/state/noise; preserve the original fault record. A second
technical failure blocks for review. Never impute failure or silently change reset IDs.
Terminal monitoring reports completion/resources/correctness, not method rankings.

## Storage, resume, diagnostics and authorization

Use the approved tiered store: one active worker, two verified rolling recovery points,
all required exact-precision scientific weights, and final complete optimizer/scheduler/
RNG bundles on the mounted NAS. Stage archived checkpoints once on SSD per consumer.
Archive completed raw corpus/evaluation evidence after its consumers finish. Keep shared
model assets and active datasets on SSD. The 32 GiB working envelope plus 10 GiB free
reserve and mount-bound copy/verify/register/evict mechanisms remain in force.

Optional calibrated-nominal conditioning fits a fixed ridge (1.0) on TRAIN episodes only,
using initial state and command chunk, and composes rotational corrections on SO(3).
Report held-out free-motion/contact strata separately without tuning to them. Its C
label array shares primary action targets, transform and initialization; it never
replaces K/D. The ordinary trainer accepts earlier numerical transfer doses through
the same strict transfer path. Optional fit/acquisition plans stay outside the primary
DAG and require separate author authorization; none runs during preparation.

`STAGE2_RESEARCH_LOCK.json` binds protocol, analysis plan, source, configuration,
manifests, pinned assets and measured profiles. The controller verifies dependencies,
hashes, capacity, memory and user-specified wall/accelerator ceilings. Stage 1's expired
cutoff does not apply. Graceful signals stop at safe boundaries; interrupted work
resumes only under the same lock. The explicit production command requires the lock
digest as confirmation of the final author review. Preparation and bounded engineering
validation do not create that authorization.
