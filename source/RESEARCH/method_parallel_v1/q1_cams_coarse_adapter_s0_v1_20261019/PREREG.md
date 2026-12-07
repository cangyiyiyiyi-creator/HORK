# Frozen-U-Net coarse residual adapter: structural revision

2026-10-19. User explicitly requests a structural improvement, not only longer
training. This is a new 2024 development screen, separate from the completed
failed2025 confirmation. No guarantee of a positive result or journal novelty.

## Rationale and limits

The previous learned anchor is tied to an RBF base, and jointly changes the
background-trust path and decoder. There is no established input bug or proven
causal explanation for failure. We test a different, falsifiable inductive
bias: preserve the already-trained ordinary U-Net and learn only a small
additional correction. CAMS is much coarser than target pixels; restrict the
proposed correction to a low-frequency subspace. This is a hypothesis, not a
claim that fine structure was proven to cause prior errors.

Teacher: original full-budget plain U-Net selected by2024 (step4600), trained
only2022/23. Freeze all its weights. All four adapters initialize exactly at
zero correction, hence reproduce the SAME teacher at step0. No experts, no
learned mixture gate, no joint modification of teacher features or weights.

The latent correction is reconstructed from an approximately eight-pixel
coarse grid by orthonormal DCT spectral lifting into modes k<ceil(size/8),
matching the coarse prior's available scale. This is an explicit low-frequency
path, not increased CAMS resolution. Final observed-pixel copying is shared:
exact frequency preservation applies to the latent correction BEFORE copying;
masking/copying can introduce spectral edges. Do not claim the entire final
output has unchanged high-frequency coefficients.

## Same data and causal feature construction

Reuse EXACTLY1861 training/903 dev cases from the full experiment. 2022–2023
train,2024 development; NO2025 data loading/scoring in this package. No new
downloads. Source-case hashes and frozen teacher checkpoint verified.

Precompute frozen tiled40/stride20 predictions on every case, using the exact
old blend weights and batch12. Require all903 teacher dev per-case MAEs to
match the old selected U-Net rows within1e-10 BEFORE adapter scoring.
Store teacher prediction asfloat64 to preserve the old evaluation arithmetic.
Also capture the raw pre-copy neural output via the residual-head hook.
Observation innovation must use that RAW output: copied visible predictions
would equal observations and give an identically-zero, invalid diagnostic.

Ten observable feature channels: (0) bridged CAMS minus teacher prediction;
(1) observation-corrected CAMS minus teacher; (2) keep mask; (3) local visible
support; (4) retained-observation minus RAW teacher output, zero outside keep;
(5) normalized Gaussian propagation of channel4, sigma4/denominator+0.02;
(6) harmonic climate minus teacher; (7) preceding-history mean minus teacher;
(8) distance score; (9) retained QA. Climate-control replaces ONLY0/1 with
its already training-fitted climate equivalents. Satellite-control zeros0/1.
No hidden target or target-derived concentration stratum is a feature.
Per-channel mean/std fitted on train inputs only, floorstd0.01; normalize
climate0/1 separately on its train inputs, shared6 etc unchanged.

## Four matched adapters plus fixed references

All trainable networks: conv10->16 k3 / GroupNorm1 / GELU / conv16->16 k3 /
GroupNorm1 / GELU / zero-initialized conv16->1 k1. Same trainable parameter
count, initial tensors, seed0. Teacher is a separate frozen nontrainable asset.

* satellite_coarse: no CAMS0/1, coarse-grid network + DCT correction.
* climate_coarse: climate0/1, identical proposed architecture.
* cams_coarse: CAMS0/1, proposed coarse-grid network + DCT correction.
* cams_fine: SAME CAMS inputs and SAME parameter count; network runs at full
  resolution with no coarse pooling/DCT constraint (strong mechanism control).

Prediction = frozen teacher + correction, then copy retained observations.
No tanh amplitude bound, oracle gate, auxiliary loss or fitted test-time rule.
Teacher reference and ALL five existing fixed4800-budget development models
are reported. For success compare against the BEST existing audit model,
not a weaker selected baseline. Audit may finish before this queue executes;
its outcome does not alter adapter design, schedule or thresholds.

## Budget and predeclared decision

Wait for the ongoing fixed-budget audit to complete to avoid GPU/RAM contention.
Train adapters2400 fixed updates, no early stopping, Adam1e-3, same hidden
log10-MAE. Full-field batch4, choose one region uniformly then4 cases uniformly
within it so every batch has identical shapes. All adapters share the RNG
sampling stream. This differs from the teacher's original patch training and
is controlled by the matched satellite/climate/fine adapters; do not call total
optimization budgets identical to the frozen reference model.

Validate0/200/.../2400, select only2024, retain step0 as an explicit no-benefit
fallback. Report selected and fixed2400 scores, all regions, trajectories,
fixed teacher and best frozen audit references. Equal region/month macro MAE.
Predeclared operational advance rule (not significance): cams_coarse improves
>=1% vs best frozen audit2024 model, >=0.5% vs EACH matched adapter control,
and no region>1% worse than the frozen teacher. Otherwise stop this revision.
Date-cluster bootstrap95% intervals,2000 draws,seed20261019 describe date
variation conditional on this seed, not seed robustness or confirmation.
No automatic hyperparameter sweep, multiseed launch or2025 re-evaluation.

## Required gates / freeze

Freeze teacher, original source/cache manifest and new sources/protocol before
feature preparation; freeze derived feature cache manifest/identities before
adapter scoring. Verify original input case hashes on reading.
Required: exact zero-init teacher identity, finite gradients for all arms,
same trainable initialization/count, coarse latent correction's out-of-band
energy near numerical zero, no claim of that property after hard copying,
exact observed copy, feature function does not accept labels/miss, and zero
source0/1 dependence for satellite/climate controls. Validate normalization
contains training cases only. Every selected teacher dev score must replay.
Old sources/results/freezes untouched. All outputs in new RESEARCH package.
