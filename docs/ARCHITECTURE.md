# Enter-LDSC Mathematical & Engineering Architecture

## 1. Standing Structural Invariants

1. **`BAR_INCREMENT = 0` (`enter_ldsc/types.py`, `enter_ldsc/governance/ledger.py`)**:
   Every `Result[T]` carries `bar_increment = 0` and refuses `EvidenceTier.H3_CLINICAL_NEVER_PROMOTED`. The `Oai280-C` algebraic verifier (`verify_bar_increment_gate`) re-hashes every ledger leaf, checks `VII-J` DAG acyclicity, and confirms `BAR_INCREMENT == 0` globally.
2. **`⊥_MISS ≠ 0.0` (`Oai290-A`)**:
   `MissingSentinel` raises `TypeError` on `__bool__`, `__float__`, `__int__`, arithmetic operators, ordering comparisons, and numeric format specifiers. `Lifted[T]` wraps observed and missing scalars with provenance witnesses. `enter_ldsc/governance/ast_guard.py` statically forbids `.fillna(0)`, `np.nan_to_num(..., nan=0)`, `.get(k, 0)`, `.where(c, 0)`, `.mask(c, 0)`, `getattr(..., 0)`, and `defaultdict(int)` across production code.
3. **`Enter-Q` Static Quarantine (`ADR-005`)**:
   Experimental estimators (such as `enter_ldsc.experimental.cat0_ancestry_ld_curvature`) reside in `enter_ldsc/experimental/`. Production modules are statically barred from importing `enter_ldsc.experimental`.

## 2. Five-Stage Mathematical Specification

### Stage 1 · SUMMIT+ Paving-Certified Random-Projection LD (`enter_ldsc/ld/summit_rp.py`)
- Computes PC-residualized genotypes $X_{\perp\mathrm{PC}} = (I - UU^T)X$ and estimates genome-wide LD scores across $B$ Rademacher or randomized Sylvester-Hadamard probes:
  $$\tilde{\ell}_{j,c}^{(\mathrm{RP})} = \frac{1}{B} \sum_{b=1}^B \left[\frac{1}{N_{\mathrm{eff}}} X_{\perp}^T \left(X_{\perp}(\sqrt{a_c} \odot z_b)\right)\right]_j^2$$
  with exact finite-sample noise-bias subtraction.
- Attaches `Oai300PavingCertificate` ($\varepsilon_{\mathrm{RP}} = \sqrt{2\log(2M)/B}$ and Sylvester-Hadamard Hilbert-Schmidt vs operator-norm ratio), `GramSchurCertificate` (`P2-GramRate-ST`), `P1-Cheb-A` passband screen, and optional `FramePerturbationCertificate` (`Enter-Frame-Perturb-A`).

### Stage 2 · LDSC++ IMS-Localized Segmented & INFO-Weighted WLS (`enter_ldsc/regress/segmented_ims.py`)
- Weights SNPs continuously by $w(I_j) = I_j^\gamma \in (0, 1]$ from `Lifted[float]` INFO scores, excluding missing INFO without zero-imputation.
- Constructs an exact `X-Kernel-IMS-A` quadratic partition of unity $\sum_{b=1}^S \chi_b(j)^2 = 1$ with smooth cosine collars and explicit boundary-commutator residual $\delta_{\mathrm{IMS}}(j) = \sum_b |\nabla \chi_b(j)|^2 \cdot \mathrm{disp}_b$.
- Applies `Enter-Voronoi-Cone-A` Huber–Voronoi $L_2/L_1$ robust weights so mega-loci (MHC 6p21, chr3p21) cannot hijack segment slopes.
- Provides `Oai280-B` finite-confidence envelopes for cross-trait genetic covariance comparisons under unequal SNP overlap and Genomic SEM `S` / `V` covariance assembly with PSD eigenvalue checks.

### Stage 3 · Dual-Ledger Chrono-AFT Survival Extension (`enter_ldsc/survival/aft_chrono.py`)
- Scales effective sample size $N_{\mathrm{eff}}$ under Weibull and log-normal Accelerated Failure Time right censoring.
- Enforces `Dual-Ledger-Temporal-A` non-identification: `PROSPECTIVE_HAZARD` and `RETROSPECTIVE_ASCERTAINMENT` ledgers cannot be silently merged in `fit_aft_ldsc_rg`.
- Runs `X-Fisher-Clock-ST` / `P1-TwoClock-A` early-vs-late clock roughness audits, logs `Chrono-Extract-A` snapshots, and flags `X-Stokes-Resurgence-GS-A` tail instability above 65% censoring.

### Stage 4 · LDSPEC+ Sign-Cancellation & Holonomy Pair-LDSC (`enter_ldsc/pair/ldspec_cancel.py`)
- Separates diagonal single-SNP LD scores $\ell_j$ from off-diagonal proximal pair scores $\ell_{j,k}^{(\mathrm{pair})} = \mathrm{diag}(R A_k R)$ (`Masullo-Causal-Disp-A`), with `Enter-Coupled-Block-Split-A` half-weight boundary assignment guaranteeing `double_count_residual == 0.0`.
- Computes blockwise Relative Sign-Cancellation Index $\mathrm{RSCI} = 1 - |\sum_b \hat{\omega}_b| / \sum_b |\hat{\omega}_b|$ (`P2-Rel-Cancel-ST`) and overlapping-window holonomy sign consistency (`P2-Holonomy-ST`).

### Stage 5 · PHBC & J-PEP Subspace-Certified Partitioning (`enter_ldsc/pleiotropy/phbc_jpep.py`)
- Enforces `Oai282-A` scale-conformal typing (`OBSERVED`, `LIABILITY` via Robertson-Lee transform, refusing `Z_SCORE`).
- Audits collinear auxiliary traits via `P1-Subspace-A` effective rank & condition number, bounds sample-overlap intercept-to-slope leakage via `P12-Seesaw-ST` / `X-Horizon-Slack-ST`, projects partitioned variances onto the nonnegative cone with KKT dual certificates (`Pos-Split-A` / `I-C-CERT`), and prunes low-energy epigenomic annotations via `VPVNP-Tower-Cut-A`.
