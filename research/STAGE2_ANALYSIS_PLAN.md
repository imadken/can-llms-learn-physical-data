# Stage 2 analysis plan

This prespecified plan implements manuscript v5.6. No confirmatory outcomes were
opened to choose these rules. Primary data consist of the complete 36,000-record
matrix: P/K/D/S/E × six paired training seeds × two demonstration budgets × early/final
checkpoints × ten tasks × 30 reset indices. Duplicate/missing cells, technical faults,
mixed reset-bank hashes or multiple policy hashes within a condition block analysis.

For each trained policy, average binary success within each task, then average the ten
task rates equally. Independent replication is the six training-seed differences;
rollouts are not independent trained-policy replicates.

Primary endpoints are the final checkpoint at ten demonstrations: C1 = K − P and
C2 = D − K. For each contrast, use the mean of six paired differences with a two-sided
97.5% Student interval, five degrees of freedom. Bonferroni gives at least 95%
simultaneous coverage under the paired-seed model. Report all differences and effect
sizes in percentage points. The implementation is checked against an independent
SciPy t-test confidence-interval calculation.

An interval strictly above zero supports a positive contrast; one strictly below zero
supports a negative contrast. An upper bound at most zero is nonpositive (negative
is the more specific label when strictly below zero). Other intervals touching or
crossing zero remain unresolved. Unresolved does not mean equivalent. Interpret C1/C2
according to manuscript Table II; an attribution to acquired conditioning additionally
requires the relevant prespecified acquisition criterion. An acquisition failure does
not discard downstream fits or results.

Secondary results are descriptive: C1/C2 at 40 demonstrations; early versus final
differences; P/K/D against S and E; D − P; task-level heterogeneity; and sensitivity
excluding collection-scene task 5 (plate pushing). Report per-seed differences and
task rates without secondary significance labels or inferential preference claims.
No secondary multiplicity-based claims are authorized by this plan; such claims
require a separately prespecified correction before outcomes are used.

Acquisition reporting retains all six seeds, native and common measured-goal tests,
matched/masked/mismatched/P controls, errors against original and supplied goals,
and the zero-displacement analytic reference. The exact native criterion and the
conservative all-six aggregation are in STAGE2_PROTOCOL.md. Describe acquisition
separately from downstream success and avoid treating target repeats as seed replicates.

Residual/calibration reporting separates intended interaction category from observed
contact. Fit the nominal transformation and ridge correction on TRAIN episodes only;
report development/evaluation strata without retuning. Compose rotations on SO(3).
The optional calibrated-nominal and dose comparisons do not add primary regimes or
change the interpretation of C1/C2.

Generate validated JSON, CSV tables, and figures directly from the complete records.
Keep primary intervals, task rates, secondary descriptive comparisons, persistence,
sensitivity, acquisition, runtime and compute-matching provenance together. During
preparation, all generated analysis examples are explicitly synthetic and stored
outside production result directories. No scientific results are invented for the
separate Stage 2 manuscript outline.
