# Enter-LDSC v2.0.0

**Audited, floor-free Linkage Disequilibrium Score Regression (`h2`, `rg`, Genomic SEM `S/V`, bounded-memory LD, survival AFT-LDSC+, pair-LD LDSPEC+, and partitioned pleiotropy PHBC/J-PEP) with deterministic Merkle provenance and epistemic governance.**

## Key Scientific & Engineering Capabilities

- **Classical & CBIIT-Compatible LDSC (`enter_ldsc/regress/segmented_ims.py`):**
  - Default two-step WLS (`two_step_threshold=30.0`), separate regression vs. weighting LD scores (`weight_ld_scores`), chromosome-aware delete-block jackknife, and unclipped ratio-jackknife `rg` with full $q \times q$ Genomic SEM sampling covariance $V$.
  - Optional continuous INFO-attenuated segmented LDSC++ with estimator-matched segmented jackknife and Huber-MAD outlier downweighting.
- **Signed Allele Harmonization & Variant Accounting (`enter_ldsc/io/harmonize.py`):**
  - Mandatory signed alignment for cross-trait `rg` (exact, swapped, complement, complement-swapped), ambiguous palindromic exclusion, genome-build mismatch rejection, and explicit `VariantUniverse` accounting (`M_model` vs. `M_regression`).
- **Floor-Free QR/SVD Numerics (`enter_ldsc/numerics/wls.py`, `enter_ldsc/uncertainty/jackknife.py`):**
  - Exact exclusion of zero-weight rows, rank/conditioning diagnostics, and `Lifted[T]` missingness (`\bot_MISS != 0.0`) with zero synthetic SE floors.
- **Bounded-Memory LD & SUMMIT+ Random Projection (`enter_ldsc/ld/summit_rp.py`, `enter_ldsc/compute/planner.py`):**
  - Chunked exact windowed LD matching dense calculation to machine precision without allocating $M \times M$ matrices, plus batched Sylvester-Hadamard / Rademacher RP-LD with empirical subset validation (`RPValidationReport`) and memory-budget planning (`enter-ldsc plan`).
- **Survival, Pair-LD, and Partitioned Pleiotropy Modules:**
  - **AFT-LDSC+ (`enter_ldsc/survival/aft_chrono.py`):** Right-censored Weibull/Exponential heritability with dual-ledger orientation guard, explicit-`n_eff` clock drift audit, and `UNVALIDATED` tagging for log-normal mode.
  - **LDSPEC+ (`enter_ldsc/pair/ldspec_cancel.py`):** `PairScoreDesign` with pair-count conservation audit and uncertainty-aware opposing-sign diagnostics (RSCI + Cochran's $Q$).
  - **PHBC & J-PEP (`enter_ldsc/pleiotropy/phbc_jpep.py`):** Unbiased null J-PEP (no $\chi^2 - 1$ zero-clipping), annotation collinearity/overlap diagnostics, KKT-verified simplex-QP projection, and double-liability-transform guard.
- **Epistemic Governance & Deterministic Provenance (`enter_ldsc/governance/`):**
  - Standing epistemic locks: **`BAR_INCREMENT = 0`** (no statistical association is promoted to causal/clinical proof) and **$\perp_{\text{MISS}} \neq 0.0$**.
  - AST static guard (`0` violations), exhaustive $2^{14} = 16{,}384$-state governance truth table, 9-case VPVNP-Bridge-0 negative controls, Monte Carlo null calibration, Merkle DAG ledger with `CANONICAL_JSON_IDENTICAL` replay, transactional output bundles with SHA-256 checksums, and static HTML diagnostic reports (Panels A–H).

## Quickstart

```bash
pip install -e ".[dev]"

# Environment & dependency diagnostics
enter-ldsc doctor

# Memory-budget planner for large GWAS / LD panels
enter-ldsc plan --n-samples 500 --n-snps 100000 --memory-mb 512

# Run classical two-step LDSC h2 or harmonized cross-trait rg
enter-ldsc h2 --sumstats trait1.sumstats.gz --ld eur_w_ld_chr.l2.ldscore.gz --m-file eur_w_ld_chr.l2.M
enter-ldsc rg --sumstats1 trait1.sumstats.gz --sumstats2 trait2.sumstats.gz --ld eur_w_ld_chr.l2.ldscore.gz

# Run audited 5-stage synthetic demo + transactional bundle + HTML report
enter-ldsc demo --out ./demo_bundle
enter-ldsc verify-ledger ./demo_bundle/ledger.json

# Governance & release-readiness verification
enter-ldsc lint enter_ldsc
enter-ldsc truth-table
enter-ldsc verify-controls --calibrate
enter-ldsc readiness
```

## Documentation

- [Mathematical & Statistical Specification](docs/mathematics/METHODS_SPEC.md)
- [Known Limitations & Scope Boundaries](docs/KNOWN_LIMITATIONS.md)
- [Release Criteria & Verification Gates](docs/RELEASE_CRITERIA.md)
- [Machine-Readable Claims Registry](docs/claims/claims.yaml)

## Testing & Benchmarks

```bash
pytest -v
python benchmarks/run_phase_benchmarks.py --quick
```
