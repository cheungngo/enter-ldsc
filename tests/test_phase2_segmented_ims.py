"""Phase 2 / Stage 2 tests: LDSC++ IMS partition of unity, INFO weighting, Huber-Voronoi, and Genomic SEM."""

from __future__ import annotations

import numpy as np
import pytest

from enter_ldsc.regress.segmented_ims import (
    BaselineH2Result,
    SegmentedLDSCResult,
    assemble_genomic_sem_sv,
    build_ims_partition_of_unity,
    cross_trait_covariance_oai280b,
    fit_ldsc_pp_segmented,
    ldsc_h2_baseline,
)
from enter_ldsc.types import Lifted, MissingReason


def test_ims_partition_of_unity_exact_identity() -> None:
    ims = build_ims_partition_of_unity(n_snps=200, n_segments=6, collar_width=6)
    row_sums = np.sum(ims.chi ** 2, axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12)
    assert ims.max_unity_error < 1e-12
    assert float(np.sum(ims.grad_sq)) > 0.0


def test_ldsc_pp_info_weighting_and_huber_voronoi_mhc_resistance() -> None:
    rng = np.random.default_rng(42)
    m = 1000
    ld = rng.uniform(1.0, 20.0, size=m)
    info = rng.uniform(0.35, 0.98, size=m)
    n = np.full(m, 50_000.0)
    true_h2 = 0.30
    chi2 = rng.chisquare(df=1, size=m) * (1.0 + (n * true_h2 / float(m)) * info * ld)
    # Inject extreme MHC-like outlier SNPs
    chi2[50:55] *= 40.0

    # Mark 20 SNPs with missing INFO (must be excluded without zero coercion)
    info_lifted = [
        Lifted.missing(MissingReason.MISSING_INFO_SCORE, detail="missing") if i < 20 else Lifted.observed(float(v))
        for i, v in enumerate(info)
    ]

    naive = ldsc_h2_baseline(chi2[20:], ld[20:], n[20:], m_total=float(m - 20), n_blocks=40).value
    seg_res = fit_ldsc_pp_segmented(
        chi2, ld, n, info_scores=info_lifted, m_total=float(m - 20), n_segments=6, n_blocks=40
    )
    seg = seg_res.value
    assert isinstance(naive, BaselineH2Result) and isinstance(seg, SegmentedLDSCResult)
    assert seg.n_missing_info_excluded == 20
    assert seg.n_huber_downweighted >= 5
    assert abs(seg.h2_total - true_h2) < abs(naive.h2 - true_h2)
    assert seg.delta_ims_total > 0.0
    assert seg_res.has_flag("MISSING_INFO_EXCLUDED_WITNESSED")
    assert seg_res.has_flag("HUBER_VORONOI_OUTLIERS_DOWNWEIGHTED")


def test_oai280b_unequal_overlap_and_genomic_sem_sv() -> None:
    comp = cross_trait_covariance_oai280b(
        gcov_a=0.18,
        se_a=0.02,
        snps_a=[f"rs{i}" for i in range(100)],
        gcov_b=0.10,
        se_b=0.02,
        snps_b=[f"rs{i}" for i in range(60, 160)],
    )
    assert comp.value.overlap_jaccard == pytest.approx(40 / 160)
    assert comp.has_flag("UNEQUAL_SNP_OVERLAP_WIDENED_CI")

    rng = np.random.default_rng(9)
    m = 400
    ld = rng.uniform(1.0, 15.0, size=m)
    shared = rng.standard_normal(m) * np.sqrt(1.0 + 0.05 * ld)
    z1 = shared + rng.standard_normal(m) * 0.5
    z2 = 0.8 * shared + rng.standard_normal(m) * 0.6
    z3 = -0.5 * shared + rng.standard_normal(m) * 0.8
    sem = assemble_genomic_sem_sv(
        np.column_stack([z1, z2, z3]),
        np.full((m, 3), 30_000.0),
        ld,
        m_total=float(m),
        n_blocks=20,
    )
    assert sem.value["S"].shape == (3, 3)
    assert sem.value["V_diag"].shape == (6, 6)
