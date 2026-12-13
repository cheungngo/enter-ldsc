# Known Limitations & Scope Boundaries (Enter-LDSC v2.0.0)

This document explicitly enumerates what Enter-LDSC v2.0.0 validates, what remains exploratory or unvalidated, and which external reference checks are outside the package's self-contained scope.

## 1. Epistemic Ceiling (`BAR_INCREMENT = 0`)
- All outputs from `enter-ldsc` represent **statistical genetic associations, heritability estimates, genetic correlations, or variance-partitioning diagnostics** (`EvidenceTier.H1_HERITABILITY_OR_RG`).
- `enter-ldsc` never elevates any estimate to causal, mechanistic, or clinical proof (`mechanistic_claim_established = False`, `clinical_claim_established = False`, `BAR_INCREMENT = 0`).

## 2. Classical LDSC vs. Enter Extensions
- **Classical LDSC (`RegressionMode.CLASSICAL_LDSC`):** Implements Bulik-Sullivan / CBIIT two-step WLS (`two_step_threshold=30.0`), separate regression vs. weighting LD scores (`weight_ld_scores`), ratio-jackknife `rg`, and chromosome-aware block jackknife. Exact parity against external `CBIIT/ldsc` binaries on full 1000G EUR + UK Biobank summary statistics requires external reference datasets not bundled in this repository.
- **SUMMIT+ Random Projection LD (`compute_summit_rp_ld_scores`):** Approximates full-genome LD via batched Sylvester-Hadamard or Rademacher probes. For $M > 4096$, tiled Sylvester-Hadamard probes are explicitly labeled `sylvester_hadamard_tiled` and audited against an exact empirical subset (`RPValidationReport`). For standard windowed LD scores, `compute_windowed_ld_scores` provides bounded-memory exact computation without dense $M \times M$ allocation.
- **AFT-LDSC+ (`enter_ldsc/survival/aft_chrono.py`):**
  - Weibull and Exponential effective sample-size scaling (`shape_k > 0`) are validated on synthetic right-censored benchmarks.
  - **Log-normal AFT (`distribution="lognormal"`)** is explicitly tagged `ValidationStatus.UNVALIDATED` / `InterpretationScope.EXPERIMENTAL_DIAGNOSTIC` because closed-form Fisher-information attenuation under arbitrary right-censoring depends on censoring-time distribution assumptions not verified here.
  - Early-vs-late clock drift requires explicit stratum effective sample sizes (`early_n_eff`, `late_n_eff`); when omitted, `clock_audit` returns `Lifted.missing(MissingReason.CLOCK_COMPARISON_NOT_EVALUABLE)` rather than fabricating a 50/50 split.
- **LDSPEC+ (`enter_ldsc/pair/ldspec_cancel.py`):**
  - Pair-LD score estimation requires a `PairScoreDesign` (or explicit `CoupledBlockSplitAudit`) to certify zero double counting; otherwise `block_split` is reported as `Lifted.missing(NOT_EVALUATED)`.
  - `relative_sign_cancellation_index` classifies high-SNR opposite-sign block effects as `OPPOSING_SIGN_PATTERN` (with Cochran's $Q$ and $I^2$), and low-SNR blocks as `NO_DETECTABLE_LOCAL_SIGNAL`. It is a statistical heterogeneity diagnostic, not proof of stabilizing selection.
- **PHBC & J-PEP (`enter_ldsc/pleiotropy/phbc_jpep.py`):**
  - Unconstrained J-PEP uses raw $\chi^2 - 1$ without zero-clipping. Constrained simplex-QP (`PartitionConstraint.NONNEGATIVE_COMPONENTS`) projects onto the nonnegative simplex with KKT verification (`ConeDualCertificate`), which introduces boundary shrinkage near zero.
  - PHBC refuses double liability transformation when `ScaleMetadata` indicates the input is already on the liability scale (`DOUBLE_LIABILITY_TRANSFORM_BLOCKED`).

## 3. Sheet Registry Verification Level
- The built-in 1,518-sheet registry (`enter_ldsc/governance/sheet_registry.py`) verifies **aggregate cluster counts** (`verification_level = "AGGREGATE_COUNTS_VERIFIED"`), reconciling 1,385 public catalog records (649 `/browse` + 719 `/openai` + 17 `/problems`) plus 133 auxiliary/excerpt records = 1,518 total.
- Row-level verification (`ROW_LEVEL_VERIFIED`) requires supplying an external row-level manifest CSV via `--manifest`.

## 4. Quarantined Modules
- `enter_ldsc/experimental/cat0_ancestry.py` emits `ExperimentalWarning` on every call and is strictly excluded from gating or decision pathways.
