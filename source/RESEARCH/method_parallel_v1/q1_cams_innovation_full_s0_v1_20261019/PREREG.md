# CAMS innovation reconstruction: full-budget seed-0 development experiment

2026-10-19. User explicitly requests a complete single-seed experiment after
the 600-step screen. Prior screen results have been viewed and remain archived.
This is a NEW development experiment, not a pristine confirmation or guarantee
of new literature-level innovation. Existing packages are not modified.

## Fixed model and data

Preserve the exact backbone, initialization, interpolation, cross-variable
bridge, observation innovation kernel and loss from the V2 pilot. No model or
learning-rate tuning after new scores. Train from scratch, seed 0, all arms.

2022–2023 gradient training and climatology/bridge fitting; 2024 development
and checkpoint selection; NO 2025 scoring. Only past observations may be
history inputs; 2021 may be history but not fitted targets. Exclude protected
dates from fitting, targets, donors AND history. No PRD/fenwei.

Full data scope: EVERY date with target availability >=8% in the assigned
year(s), one deterministic same-year/month donor selected by the existing
donor_dates function. Skip donor==target and cases with <50 visible or <50
hidden valid pixels. Unlike the pilot this is not two target days/month.
Require every region/month to have >=2 distinct dev target dates. Report all
coverage exclusions, protected exclusions, self-donor and unscoreable cases.
Same cached masks/cases for every arm. Natural gaps are not ground truth.

Fit both bridges on the exact same training pixel sample (<=128 valid
pixels/day, RNG seed 20261019): CAMS bridge [1, log10(CAMS)+5, climate] and
climate-only bridge [1, climate]. Ridge penalties [1e-6,1,1] / [1e-6,1].
All fit dates must be 2022/2023 and unprotected. No dev label calibration.
CAMS GEE native grid, prior-day12UTC +18h, kg/m2; log before bilinear
interpolation. Target edge cells within native footprints use nearest-edge
extension as in the pilot. No future forecasts, arbitrary time switching,
new downloads, hidden-label-derived features, auxiliary losses or experts.

Observation correction is A = b + G(keep*(observed-b))/(G(keep)+0.02),
Gaussian sigma=4 target-grid pixels, zero outside. Features computed on the
full field BEFORE crops/tiles and use retained observations only. Empty
support gives the bridged prior. Interpolation does not add spatial detail.
GEE source integrity and strict ADS numerical equivalence remain separate;
this experiment uses GEE consistently and does not pretend all ADS checks pass.

## Five predeclared arms, same parameter count and initial weights

* unet: all original satellite/history/season inputs, extras zero.
* unet_cams: same backbone plus [CAMS bridge, A, support] as input, ordinary
  base + unrestricted residual. This intentionally strong control sees the
  SAME engineered features as the proposed model.
* innovation_fixed: same CAMS inputs, .5*base + .5*A + learned residual.
* innovation: same CAMS inputs, base + sigmoid(gate)*(A-base) + residual.
* innovation_climate: IDENTICAL learned architecture to innovation; replace
  CAMS bridge by separately training-fitted climate-only bridge everywhere.
  No CAMS values enter its forward input, anchor or learned features.

InputUNet width=24/base=24/depth=3; same residual/gate heads and seed-0
initialization. Inactive heads retained in controls. Residual initialized 0,
gate weights0/bias-2. All copy observed outputs exactly. Loss: log10-MAE on
artificially hidden valid pixels only. Adam lr=1e-3, batch4, patch40, uniform
region sampling and then uniform case, same RNG crop stream up to each stop.

## Full budget and stopping fixed before scores

Max4800 updates, eval0 and every200; strict min_delta0. At step0 establish the
best score and checkpoint. Each subsequent non-improvement increments bad
checks, improvement resets to0; bad_checks>=4 stops, restore best weights.
If cap and early stopping coincide record both. Save selected.pt and last.pt,
training losses, every dev evaluation, actual step, best step, number of
validation opportunities and stopping reason. Record best_step>3600 at cap as
recent-best/possible undertraining, do not autoextend budget. Early stopping
is not proof of global convergence.

Primary metric: equal region/equal month macro log10-MAE. All groups/months
must be present. This is development checkpoint selection; not an unbiased
test of the min-over-checkpoints. Report differing validation counts, selected
and last scores, plus latest fixed step common to every arm. Never compare
this expanded-data result directly against old sparse-pilot metrics.

Report per-region paired differences, overall paired date-cluster bootstrap
95% intervals (2000 draws, seed20261019, same date multiplier across regions;
recompute equal-region/month macro; repeat a draw if any cell is empty),
parameter counts, time, seed and fit/cache hashes. Intervals describe date
variation conditional on this trained seed; they do not measure seed variance.

Gate for further multi-seed planning, NOT a significance threshold: innovation
improves >=1% over unet_cams, no region worse by >1%, improves >=0.5% over
innovation_fixed, AND improves >=0.5% over innovation_climate. Also separately
report gain vs no-CAMS U-Net. All outcomes retained; do not optimize a failed
arm after scores. No automatic formal multi-seed training or 2025 evaluation.

## Predeclared diagnostics (do not select checkpoints)

All selected CAMS models: within-region/month half-cycle rank permutation of distinct
target-date CAMS, keeping CURRENT climatology and observations, rebuild A.
Report selected versus shuffled scores; do not call this causal proof.
Report fixed no-network CAMS prior, corrected A, .5 blend, and corresponding
climate-only versions on the same dev masks. These can expose a mechanism
that is only simple preprocessing. Report gain vs strongest fixed solver.
If learned method loses to a fixed solver, flag this limitation even if the
neural-comparison gate passes. Neither threshold nor model is retuned.

## Implementation gates / freeze

Run hidden-label/future input invariance, observed copy, finite gradients,
identical parameter/initialization checks, float32 edge regression, cached
base sampler regression, climate-only independence from supplied CAMS,
and exact early-stopping boundary sequence tests. Real hidden-label rebuild
in every region and BOTH train/dev splits must pass. Verify GEE hashes.
Freeze protocol and source before GPU dev scoring, plus separately freeze
prepared case manifest and all case identities. Atomic per-run completion,
no overwrite of incomplete runs, process lock prevents duplicate queues.
Outputs stay under this package / RESEARCH/runs; no shared source changes.
