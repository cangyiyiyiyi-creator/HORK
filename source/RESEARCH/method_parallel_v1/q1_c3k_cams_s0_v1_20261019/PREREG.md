# C3K — CAMS Conditional Kernel Calibration

2026-10-19. User explicitly requests preserving overall best models and continuing
strict screening of independent CAMS benefit. Four prior mechanisms failed their
gates; none is reclassified. This fifth mechanism calibrates CAMS with current
retained observations using a learned low-rank kernel and honest spatial block
leave-out reliability. Same2022/23 train,2024 dev,1861/903 cases. No2025 reads,
new downloads or formal multiseed launch. No guarantee of success or novelty.

## Key distinction from CORA and prior reliability diagnostics

CORA conditioned on RAW teacher errors at observed points. Those network inputs
already include the observations; their residual skill need not transfer to gaps.
Here the CALIBRATION DESIGN FEATURES and PRIOR are independent of CURRENT observed
VALUES: only CAMS, raw harmonic climate, genuinely observed past seven days,
past masks, coordinates and calendar. No RBF base, adjusted climate/global shift,
current teacher features or current-observation propagation enters kernel design.
Current retained values enter only as regression responses.

At inference fit residuals observed_log-prior in a learned9-dimensional feature
basis (constant + eight neural features). Positive ridge makes solve finite.
Sixteen fixed4x4 spatial blocks: for each block remove its responses entirely
from the fit, and score its retained observations. Because the design and prior
are current-value independent, this is a valid held-block conditional diagnostic,
not leave-one-out with the target still hidden in input construction. Block sizes
depend on region size; this is a reliability feature, not true-gap validation.

## Inputs / architecture

Historical satellite values/masks xt12:19/19:26 from original frozen cases, reversed
lags1..7. Means over valid first3 and7 days, fallback RAW harmonic climate xc0;
never use adjusted-climate fallback stored at invalid history locations.
Nine base channels: past3-climate and past7-climate scaled0.1, availability3/7,
raw climate/0.3, normalized latitude/longitude, annual sine/cosine.
10th kernel input is (prior-rawclimate)/0.1. Prior is original extra0 train-bridged
CAMS (independent of keep values), climate arm uses extra_climate0. Kernel is
conv10->16 k1 / GELU / conv16->8 k1, append constant1; learned9 ridge strengths
softplus(log_lambda)+0.01, init log_lambda0. Observed weights uniform keep/nkeep.

G=Phi' W Phi, b=Phi' W(observed-prior), a=solve(G+diag(lambda),b).
Posterior=prior+Phi*a. For each of16 blocks solve using G-G_block,b-b_block;
average absolute held-block error over retained observations only. Keep the full
observation-count normalizer for blocked fits as explicitly defined regularization.
No hidden target y or miss enters analysis/forward. No uncertainty calibration claim.

Frozen U-Net p0 and24 featuremaps from FiCA. New conditioner input: normalized10
common channels plus (posterior-p0)/0.1 plus held-block MAE/0.1 broadcast. Two
conv layers12->16->16 / GN / GELU; zero head16->25, DCT lift as FiCA, low-frequency
gamma multiplies normalized frozen24features; add beta and p0, copy observations.
Thus kernel features are current-value independent while final reconstruction
legitimately uses all retained observations. Initial exact teacher guaranteed.

## Four matched arms

* calibrated_cams: full CAMS kernel posterior and blocked reliability.
* calibrated_climate: ALL CAMS replaced by climate prior and climate common pair;
  no CAMS input to kernel/decoder; strongest no-CAMS calibration comparator.
* cams_no_cv: full CAMS posterior, reliability feature zero (isolates block score).
* cams_unconditioned: original CAMS prior, reliability zero, no observation fit;
  same registered parameters but kernel321 parameters inactive; disclose count.
All same registered parameter initialization and batch stream. Direct background
replacement is not claimed total-to-tropospheric physical equivalence.

## Budget / predeclared decision

Seed0 fixed2400 Adam1e-3 updates, full-field batch4, same balanced region sampler,
eval0/200/.../2400, select2024 inclstep0 fallback; report selected+last+regions.
No LR/rank/ridge sweeps. Success ALL: >=1% better strongest fixed4800 U-Net;
>=0.5% better OSLR,old cams_coarse0.122249966 and EACH new control; beat BEST of
all four prior screens' arms (including controls, currently GCA local_cams
0.121968215217). No region>1% worse OSLR. Paired date2000 bootstrap seed20261019
lower95%>0 versusOSLR and every matched new control. Development decision only,
not selection-adjusted or independent confirmation. Failed gate remains failed;
best-overall checkpoint retained separately even if the mechanism gate fails.

## Integrity tests / freeze

Freeze sources/protocol, original source/cache/teacher/FiCA latent manifests and
all four prior results BEFORE new scoring. Freeze kernel-feature caches, hashes
and explicit source dates before training. Required exactteacher init/copy;
finite gradients; same registered init/count; held-block coefficients unchanged
when block responses are perturbed; hidden observation value changes masked away;
climate branch invariant to CAMS changes; no-observation solve finite; training-only
normalization; all cases2022..2024; kernel design builder accepts no current xs0
or labels; raw prior construction independent of current visible values.
Final independent macro recomputation, source/input/weights SHA checks.

Pre-score implementation note: CUDA adaptive-average-pool backward lacks a
deterministic implementation for this learned-input path. Express the exact
same adaptive-average windows as fixed matrix multiplication; require CPU forward
AND backward agreement<=1e-6. This was caught in synthetic selftest before any
source freeze, case preparation or dev score; no experimental outcome changed.
Blocked leave-out is conditional on the fixed learned design and train-fitted
climatology; training-set scores are not independent validation of fitted assets.

The method uses established differentiable optimization / learned-feature ridge
principles, not a claim those principles are new:
https://arxiv.org/abs/1909.04866 . Publication novelty remains to be assessed.
