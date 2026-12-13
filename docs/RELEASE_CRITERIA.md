# Release Criteria & Verification Gates (Enter-LDSC v2.0.0)

Every release of `enter-ldsc` must pass all five machine-verifiable gates evaluated by `enter-ldsc readiness` (`enter_ldsc.governance.readiness.evaluate_release_readiness`) plus the full pytest and benchmark suites.

| Gate | Command | Pass Criterion |
|---|---|---|
| **G1: AST Governance Guard** | `enter-ldsc lint enter_ldsc` | `0` violations (`BAR_INCREMENT = 0`, $\perp_{\text{MISS}} \neq 0.0$, no synthetic SE floors $\le 10^{-17}$, no response clipping bias) |
| **G2: Exhaustive Truth Table** | `enter-ldsc truth-table` | All $2^{14} = 16{,}384$ governance states checked with `0` bar-increment, tier-ceiling, or hard-lock bypass violations |
| **G3: VPVNP-Bridge-0 Controls** | `enter-ldsc verify-controls` | `9/9` negative-control stress tests pass (pure null, permuted LD, intercept absorption, allele swap, opposing-sign trap, dual-ledger merge block, scale conflation block, J-PEP null unbiasedness, signed trait-pair flip) |
| **G4: Null Monte Carlo Calibration** | `enter-ldsc verify-controls --calibrate` | Empirical null false positive rate $\le 0.10$ at $\alpha = 0.05$ with finite SE ratio and exact Clopper-Pearson upper bound reported |
| **G5: Canonical Deterministic Replay** | `enter-ldsc replay left.json right.json` | `CANONICAL_JSON_IDENTICAL` with matching SHA-256 Merkle roots, unique step IDs, acyclic DAG, and valid Oai280-C verification |
| **Unit & Contract Suite** | `pytest -v` | 100% pass across Phases 0–5 and `tests/test_v2_comprehensive.py` (`EL-001`..`EL-030`) |
| **Phase Benchmark Suite** | `python benchmarks/run_phase_benchmarks.py` | `all_phases_passed == true` across Phases 0–5 |
