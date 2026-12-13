"""Phase 1 / Stage 1 tests: SUMMIT+ RP-LD scores, Oai300 paving, Gram-Schur, and Weyl frame stability."""

from __future__ import annotations

import numpy as np

from enter_ldsc.ld.summit_rp import (
    SummitLDResult,
    compute_summit_rp_ld_scores,
    compute_windowed_ld_scores,
)


def _sim_ld_genotypes(n: int = 200, m: int = 80, rho: float = 0.65, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, m))
    for j in range(1, m):
        g[:, j] = rho * g[:, j - 1] + np.sqrt(1.0 - rho * rho) * g[:, j]
    return (g > -0.35).astype(np.float64) + (g > 0.75).astype(np.float64)


def test_summit_rp_matches_exact_full_genome_ld_and_certifies_oai300() -> None:
    geno = _sim_ld_genotypes(n=220, m=80, rho=0.65, seed=101)
    pos = np.arange(80, dtype=np.float64) * 5_000.0
    exact = compute_windowed_ld_scores(geno, positions=pos, window_size=1e12, unbiased=True)

    res = compute_summit_rp_ld_scores(
        geno,
        n_pcs=0,
        n_probes=128,
        probe_family="sylvester_hadamard",
        unbiased=True,
        seed=101,
    )
    assert res.ok
    val = res.value
    assert isinstance(val, SummitLDResult)
    corr = float(np.corrcoef(exact, val.ld_scores[:, 0])[0, 1])
    assert corr > 0.92
    assert val.paving_cert.certified
    assert val.paving_cert.theoretical_eps_rp > 0.0
    assert val.paving_cert.hs_to_op_paving_ratio >= 1.0
    assert val.gram_cert.positive_definite


def test_summit_pc_adjustment_and_frame_perturbation_flag() -> None:
    geno_eur = _sim_ld_genotypes(n=160, m=60, rho=0.80, seed=1)
    geno_afr = _sim_ld_genotypes(n=160, m=60, rho=0.15, seed=2)

    res = compute_summit_rp_ld_scores(
        geno_eur,
        n_pcs=4,
        n_probes=64,
        probe_family="rademacher",
        target_genotypes=geno_afr,
        weyl_threshold=0.05,  # strict threshold to trigger Weyl flag on mismatched ancestry
        seed=7,
    )
    val = res.value
    assert isinstance(val, SummitLDResult)
    assert val.n_pcs_removed == 4
    assert val.frame_cert is not None
    assert not val.frame_cert.stable
    assert res.has_flag("FRAME_PERTURBATION_EXCEEDED")
