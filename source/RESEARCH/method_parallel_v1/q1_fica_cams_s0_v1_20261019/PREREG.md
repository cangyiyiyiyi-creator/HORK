# FiCA — Forecast-conditioned Cross-scale Feature Adaptation

2026-10-19, new mechanism authorized under continued development search. CORA
failed; CTT main score0.122152725 has already missed its0.5% OSLR threshold,
regardless of controls still completing. Those experiments remain unchanged.
No2025 access, no downloads, no automatic formal training. This protocol precedes
FiCA dev scoring. Single seed2024 development is not independent confirmation.

## Distinct mechanism

OSLR adds a low-frequency output correction. FiCA instead learns LOW-FREQUENCY
spatial coefficients that multiply HIGH-RESOLUTION frozen teacher feature maps,
plus a low-frequency additive term. This enables coarse forecast context to
modulate existing satellite-derived detail; it does NOT claim CAMS observes fine
structure. Preserve a frozen baseline and zero initialization.
Feature-wise conditioning is established: FiLM abstract retrieved directly HTTP200
and read, https://arxiv.org/abs/1709.07871 . This candidate is not a claim to have
invented FiLM, cross-scale fusion, frozen adaptation or spectral lifting.

Use original plain U-Net, trained2022/23 and selected2024, same weights/cases as
OSLR. Extract its24 final feature channels BEFORE1x1 residual head, using EXACT
40patch/20stride/12batch overlap blending. Reconstructed teacher prediction must
match old cached p0 <=1e-10 for every case before FiCA training. Save featuremaps
float32 (no quantization); fit per-channel mean/std using training cases only.
Feature extraction never fits teacher or accesses y values; source case labels
are not loaded by extractor. Predicted teacher fields are preexisting inputs.

## Architecture and arms

Same normalized10 observable input features as prior OSLR. Pool ceil(H/8),ceil(W/8),
conv10->16 k3 / GN / GELU / conv16->16 k3 / GN / GELU / zero head16->25 k1.
Lift all25 coarse coefficient maps using fixed orthonormal DCT as OSLR.
Delta = beta + sum_j(gamma_j * normalized_frozen_feature_j)/sqrt(24).
Prediction=p0+delta then same retained observation copy. Initial exact teacher.
No bound/clipping on correction amplitude, no auxiliary losses or label features.

Four matched arms, same registered initial tensors, same minibatches:
* fica: CAMS0/1, full spatial low-frequency gamma and beta.
* satellite_fica: zero CAMS0/1 after channel-independent normalization.
* cams_additive: CAMS, gamma suppressed, beta only (24 gamma head rows inactive).
* cams_global: CAMS, gamma spatially averaged then broadcast, beta remains spatial.
Report effective parameter differences rather than calling inactive rows active.
The frozen features are determined by same satellite/history inputs already in
teacher, not new observations; CAMS is total column vs target tropospheric column.

## Budget and predeclared gate

Reuse exact1861 train2022/23,903 dev2024 target/donor masks. Adam1e-3,2400 fixed
updates, seed0, full-field batch4, uniform region/case sampling as previous arms.
Evaluate0/200/.../2400, select2024 checkpoint inclstep0; report best+last+regions.
No parameter/rank/lr sweeps. Wait until CTT completes before GPU feature extraction.

Pass ALL: >=1% better strongest frozen fixed4800 U-Net reference; >=0.5% better
OSLR AND old cams_coarse AND each of three new controls; no region>1% worse OSLR;
paired date-cluster bootstrap2000 seed20261019 lower95%>0 versusOSLR and each
matched new control. Conditional development estimates, not selection-adjusted
or seed-robust intervals. Failed gate stays failed; don't rename small gain success.

## Integrity

Freeze source/protocol/teacher/original sources and cached case manifests before
extraction; freeze all derived feature SHA+normalization statistics before scoring.
Verify p0 replay, input/source hashes, no2025 dates, exact initial teacher output,
finite differentiable training, exact retained observation copy, satellite CAMS
independence, hidden-observation-value independence, same registered initialization,
teacher parameters frozen. Final direct per-case macro recomputation and hashes.
All outputs new directory, all previous experiments and gates untouched.
