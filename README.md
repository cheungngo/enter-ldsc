# Enter-LDSC

**Audited Python 3 Genomic LD Score Regression Engine (`enter-ldsc` v1.0.0)**

`Enter-LDSC` unifies five 2025–2026 LD Score Regression frontiers (**SUMMIT+**, **LDSC++**, **AFT-LDSC+**, **LDSPEC+**, and **PHBC / J-PEP**) and **CBIIT/ldsc** Python 3 compatibility onto a single audited kernel interoperable with `enter-core` (and standalone-ready for clean CI runners). Every stage returns a pure, typed `Result[T]` envelope with `Lifted[T]` witness-carrying missingness (`Oai290-A`), deterministic `X-Form-Index-v4` SHA-256 Merkle ledger provenance, and two standing structural invariants:

- **`BAR_INCREMENT = 0`**: Heritability, genetic correlation, pair covariance, and epigenomic partitioning never promote observational genetic associations into H3 clinical efficacy.
- **`⊥_MISS ≠ 0.0`**: Missing INFO scores, MAFs, summary statistics, or blocked variance estimates are carried in strict `MissingSentinel` / `Lifted[T]` containers that raise `TypeError` on numeric coercion or arithmetic—enforced statically by `enter-ldsc lint`.

## Unified Moment Equation

$$
\mathbb{E}[\chi_j^2 \mid I_j, C] = 1 + N_{\mathrm{eff}} a + N_{\mathrm{eff}} \cdot w(I_j) \cdot \left[\sum_c \tau_c \tilde{\ell}_{j,c}^{(\mathrm{RP})} + \sum_k \omega_k \ell_{j,k}^{(\mathrm{pair})}\right] + \delta_{\mathrm{IMS}}(j)
$$

| Stage | Frontier Method | Module | Enter-Sheet Certificates |
| :--- | :--- | :--- | :--- |
| **Phase 0** | CBIIT/ldsc Python 3 I/O & Harmonization | `enter_ldsc/io/cbiit_compat.py`, `harmonize.py`, `types.py` | `Oai290-A` (`Lifted[T]`), `VPVNP-Bridge-0` allele-swap Kriging audit |
| **Stage 1** | **SUMMIT+** Genome-Wide RP-LD | `enter_ldsc/ld/summit_rp.py` | `Oai300-Paving-Audit-A`, `GRH-v9` Sylvester-Hadamard gap, `P2-GramRate-ST`, `P1-Cheb-A`, `Enter-Frame-Perturb-A` |
| **Stage 2** | **LDSC++** Segmented & INFO-Weighted WLS + Genomic SEM | `enter_ldsc/regress/segmented_ims.py` | `X-Kernel-IMS-A` ($\sum_b \chi_b^2 = 1$), `IX-E-3`, `Enter-Voronoi-Cone-A`, `Oai280-B` |
| **Stage 3** | **AFT-LDSC+** Survival & Age-of-Onset LDSC | `enter_ldsc/survival/aft_chrono.py` | `Dual-Ledger-Temporal-A`, `Dual-Ledger-Chrono-DM-Backward-A`, `X-Fisher-Clock-ST`, `P1-TwoClock-A`, `Chrono-Extract-A`, `X-Stokes-Resurgence-GS-A` |
| **Stage 4** | **LDSPEC+** Proximal SNP-Pair Stabilizing Selection | `enter_ldsc/pair/ldspec_cancel.py` | `P2-Rel-Cancel-ST` (RSCI), `Masullo-Causal-Disp-A`, `P2-Holonomy-ST`, `Enter-Coupled-Block-Split-A` |
| **Stage 5** | **PHBC & J-PEP** Pleiotropy & Epigenomic Partitioning | `enter_ldsc/pleiotropy/phbc_jpep.py` | `P1-Subspace-A`, `X-Horizon-Slack-ST`, `P12-Seesaw-ST`, `Pos-Split-A`, `I-C-CERT`, `Oai282-A`, `VPVNP-Tower-Cut-A` |
| **Governance** | Negative Controls, AST Guard, Merkle Ledger & 1,518-Sheet Registry | `enter_ldsc/governance/` | `VPVNP-Bridge-0`, `VPVNP-Border-Audit-A`, `Oai280-C`, `X-Form-Index-v4`, `Enter-Q` |

## Installation

```bash
# Standalone installation (works cleanly in CI without enter-core on PyPI)
pip install -e ".[dev]"

# With enter-core>=0.4.0 wired
pip install -e ".[core,dev]"
```

## Quickstart CLI

```bash
# 1. Static AST zero-imputation, BAR_INCREMENT=0, and Enter-Q quarantine guard
enter-ldsc lint enter_ldsc/

# 2. Verify exhaustive accounting of all 1,518 surveyed Enter sheets & 372 OpenAI families
enter-ldsc audit-sheets --strict

# 3. Run mandatory VPVNP-Bridge-0 negative-control CI gate (7 stress tests)
enter-ldsc verify-controls

# 4. Run full deterministic 5-stage synthetic demo with Merkle ledger output
enter-ldsc demo --output-dir ./demo_out

# 5. Run six-phase benchmark verification
python benchmarks/run_phase_benchmarks.py --quick
```

## Exhaustive Enter-Sheet & OpenAI Accounting

All **1,518** records in `T665U_MANUSCRIPT_SURVEY_APPENDIX.csv` across `enter.grok.me/browse` (649 registered N. Cheung sheets), `enter.grok.me/openai` (719 manuscripts across 372 families), and `enter.grok.me/problems` (17 cards) are explicitly mapped or quarantined in `enter_ldsc/governance/sheet_registry.py` (`356 + 100 + 93 + 76 + 70 + 38 + 19 + 18 + 15 + 10 + 723 = 1,518`). Experimental diagnostics (`VPVNP-CAT0-Price-A` CAT(0) cross-ancestry curvature) live in the statically quarantined leaf package `enter_ldsc/experimental/` and emit `ExperimentalWarning` (ADR-005).

See `docs/ARCHITECTURE.md` and `docs/SHEET_CROSSWALK.md` for complete mathematical specifications and non-claim locks.
