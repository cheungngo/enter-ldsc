"""Phase 4 / Stages 4 & 5 tests: LDSPEC+ pair-LDSC and PHBC/J-PEP cone-constrained partitioning."""

from __future__ import annotations

import numpy as np
import pytest

from enter_ldsc.pair.ldspec_cancel import (
    LDSPECResult,
    compute_proximal_pair_ld_scores,
    fit_ldspec_pair_ldsc,
    relative_sign_cancellation_index,
)
from enter_ldsc.pleiotropy.phbc_jpep import (
    JPEPResult,
    PHBCResult,
    fit_jpep_epigenomic_partition,
    fit_phbc_pleiotropy,
)
from enter_ldsc.types import EvidenceScale


def test_ldspec_stabilizing_selection_and_block_split_zero_double_count() -> None:
    rng = np.random.default_rng(55)
    m = 100
    idx = np.arange(m)
    r_mat = 0.70 ** np.abs(idx[:, None] - idx[None, :])
    pos = idx.astype(np.float64) * 5_000.0

    l_s, l_p, split = compute_proximal_pair_ld_scores(
        r_mat, pos, pair_distance_bins=((0.0, 15_000.0),)
    )
    assert split.double_count_residual == 0.0
    assert split.n_straddling_pairs > 0

    n_vec = np.full(m, 50_000.0)
    chi2 = np.maximum(
        1.0 + n_vec * (0.0020 * l_s - 0.00035 * l_p[:, 0]) + rng.normal(0.0, 0.15, size=m),
        0.05,
    )
    res = fit_ldspec_pair_ldsc(chi2, l_s, l_p, n_vec, n_blocks=5)
    val = res.value
    assert isinstance(val, LDSPECResult)
    assert val.omega_pair[0] < 0.0
    assert val.stabilizing_selection_detected

    # P2-Rel-Cancel-ST separates true null from opposing-sign cancellation
    null_c = relative_sign_cancellation_index([0.001, -0.001, 0.0005, -0.0005], [0.01] * 4)
    opp_c = relative_sign_cancellation_index([0.05, -0.05, 0.04, -0.04], [0.005] * 4)
    coh_c = relative_sign_cancellation_index([-0.04, -0.05, -0.03, -0.04], [0.005] * 4)
    assert null_c.classification == "NO_DETECTABLE_LOCAL_SIGNAL"
    assert opp_c.classification == "OPPOSING_SIGN_PATTERN"
    assert coh_c.classification == "COHERENT_SIGN"


def test_phbc_cone_rank_collapse_and_oai282a_scale_guard() -> None:
    # Collinear auxiliary traits trigger P1-Subspace-A rank-collapse warning
    res = fit_phbc_pleiotropy(
        h2_target=0.30,
        gcov_target_aux=np.array([0.09, 0.09]),
        gcov_aux_aux=np.array([[0.25, 0.249], [0.249, 0.25]]),
        aux_trait_names=("TraitA", "TraitB"),
        input_scale=EvidenceScale.LIABILITY,
    )
    assert res.ok
    val = res.value
    assert isinstance(val, PHBCResult)
    assert val.subspace_audit.rank_collapsed
    assert res.has_flag("SUBSPACE_RANK_COLLAPSE")
    assert val.cone_cert.primal_nonnegative
    assert all(v >= 0.0 for v in val.auxiliary_contributions.values())
    assert val.h2_shared_pleiotropic + val.h2_unique_target == pytest.approx(val.h2_target_liability)

    # OBSERVED scale without prevalences K, P must be BLOCKED (Oai282-A)
    blocked = fit_phbc_pleiotropy(
        h2_target=0.15,
        gcov_target_aux=np.array([0.05]),
        gcov_aux_aux=np.array([[0.20]]),
        aux_trait_names=("Aux1",),
        input_scale=EvidenceScale.OBSERVED,
    )
    assert not blocked.ok
    assert blocked.has_flag("SCALE_CONVERSION_PARAMS_MISSING")


def test_jpep_nonnegative_cone_and_tower_cut_pruning() -> None:
    rng = np.random.default_rng(88)
    m = 300
    ld_enh = rng.uniform(0.5, 10.0, size=m)
    ld_noise = rng.uniform(0.1, 2.0, size=m)
    n = np.full(m, 40_000.0)
    chi2 = np.maximum(1.0 + n * (0.0005 * ld_enh) + rng.normal(0.0, 0.3, size=m), 0.1)

    res = fit_jpep_epigenomic_partition(
        chi2=chi2,
        ld_annotations=np.column_stack([ld_enh, ld_noise]),
        n_sample=n,
        m_per_annotation=np.array([150.0, 150.0]),
        annotation_names=("Brain_Enhancer", "Noise_Track"),
        min_relative_energy=0.05,
        input_scale=EvidenceScale.LIABILITY,
    )
    assert res.ok
    val = res.value
    assert isinstance(val, JPEPResult)
    assert all(v >= 0.0 for v in val.partitioned_h2.values())
    assert val.cone_cert.primal_nonnegative
    assert "Brain_Enhancer" in val.retained_annotations
