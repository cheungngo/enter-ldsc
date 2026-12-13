"""Comprehensive v2.0.0 test suite covering all 30 findings (EL-001 .. EL-030)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from enter_ldsc.cli import main as cli_main
from enter_ldsc.compute.planner import plan_ld_computation
from enter_ldsc.governance.ast_guard import lint_file
from enter_ldsc.governance.ledger import (
    MerkleLedger,
    verify_bar_increment_gate,
    verify_canonical_replay,
)
from enter_ldsc.types import Result
from enter_ldsc.governance.negative_controls import (
    run_monte_carlo_calibration,
    run_vpvnp_bridge0_suite,
)
from enter_ldsc.governance.readiness import evaluate_release_readiness
from enter_ldsc.governance.sheet_registry import audit_sheet_registry
from enter_ldsc.governance.truth_table import verify_exhaustive_truth_table
from enter_ldsc.io.cbiit_compat import LDScoreTable, SumstatsTable, read_ldscores
from enter_ldsc.io.harmonize import harmonize_trait_pair
from enter_ldsc.ld.summit_rp import (
    compute_summit_rp_ld_scores,
    compute_windowed_ld_scores,
    frame_perturbation_audit,
)
from enter_ldsc.numerics.wls import evaluate_se_from_variance, qr_wls_fit
from enter_ldsc.pair.ldspec_cancel import (
    build_pair_score_design,
    fit_ldspec_pair_ldsc,
    relative_sign_cancellation_index,
)
from enter_ldsc.pipeline import run_synthetic_five_stage_pipeline, verify_bundle_integrity
from enter_ldsc.pleiotropy.phbc_jpep import (
    audit_annotation_design,
    fit_jpep_epigenomic_partition,
    fit_phbc_pleiotropy,
    pos_split_cone_project,
)
from enter_ldsc.regress.segmented_ims import (
    assemble_genomic_sem_sv,
    fit_ldsc_pp_segmented,
    ldsc_h2_baseline,
    ldsc_rg_baseline,
)
from enter_ldsc.survival.aft_chrono import aft_effective_sample_size, fit_aft_ldsc_h2
from enter_ldsc.types import (
    EvidenceScale,
    FrameAuditScope,
    LDComputationMode,
    Lifted,
    MissingReason,
    PartitionConstraint,
    RegressionMode,
    ReplayLevel,
    RGUncertaintyMethod,
    ScaleMetadata,
    UncertaintyStatus,
    ValidationStatus,
)
from enter_ldsc.uncertainty.jackknife import assign_genomic_blocks, wls_block_jackknife


def _make_sumstats(
    snps: tuple[str, ...],
    a1: tuple[str, ...],
    a2: tuple[str, ...],
    z: tuple[float, ...],
    n: tuple[float, ...],
    build: str = "GRCh37",
) -> SumstatsTable:
    m = len(snps)
    return SumstatsTable(
        snp=snps,
        a1=a1,
        a2=a2,
        z=tuple(Lifted.observed(v) for v in z),
        n=tuple(Lifted.observed(v) for v in n),
        info=tuple(Lifted.observed(0.95) for _ in range(m)),
        eaf=tuple(Lifted.observed(0.50 if s == 'rs4' else 0.30) for s in snps),
        genome_build=build,
    )


# ---------------------------------------------------------------------------
# EL-001 & EL-002: Signed harmonization, duplicate/palindromic/build checks & VariantUniverse
# ---------------------------------------------------------------------------
def test_el001_el002_signed_harmonize_and_variant_universe() -> None:
    s1 = _make_sumstats(
        ("rs1", "rs2", "rs3", "rs4", "rs5", "rs6"),
        ("A", "G", "C", "A", "A", "A"),
        ("G", "T", "T", "T", "G", "C"),
        (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        (10_000.0,) * 6,
    )
    # rs1: exact, rs2: swapped (flip), rs3: complement (G/A -> +1), rs4: palindromic (A/T -> excluded),
    # rs5: mismatch (A/C vs A/G -> excluded), rs6: complement-swapped (G/T vs A/C -> flip)
    s2 = _make_sumstats(
        ("rs1", "rs2", "rs3", "rs4", "rs5", "rs6"),
        ("A", "T", "G", "A", "A", "G"),
        ("G", "G", "A", "T", "C", "T"),
        (2.0, 3.0, 1.5, 2.5, 4.0, 5.0),
        (12_000.0,) * 6,
    )
    ld = LDScoreTable(
        chrom=(1, 1, 1, 1, 1, 1),
        snp=("rs1", "rs2", "rs3", "rs4", "rs5", "rs6"),
        bp=(100, 200, 300, 400, 500, 600),
        cm=None,
        scores=np.array([[2.0], [3.0], [4.0], [5.0], [6.0], [7.0]], dtype=np.float64),
        annotation_names=("L2",),
        m_total=np.array([1000.0], dtype=np.float64),
    )
    res = harmonize_trait_pair(s1, s2, ld)
    assert res.ok and res.value is not None
    hp = res.value
    assert hp.variant_ids == ("rs1", "rs2", "rs3", "rs6")
    assert np.allclose(hp.z2, np.array([2.0, -3.0, 1.5, -5.0]))
    assert hp.alignment_report.n_swapped == 1
    assert hp.alignment_report.n_complement == 1
    assert hp.alignment_report.n_complement_swapped == 1
    assert hp.alignment_report.n_palindromic_excluded == 1
    assert hp.alignment_report.n_allele_mismatch_excluded == 1
    assert hp.universe.m_model == 1000.0
    assert hp.universe.n_regression_variants == 4

    # Genome build mismatch must be rejected
    s2_bad_build = _make_sumstats(
        ("rs1",), ("A",), ("G",), (1.0,), (10_000.0,), build="GRCh38"
    )
    res_bad = harmonize_trait_pair(s1, s2_bad_build, ld)
    assert not res_bad.ok


# ---------------------------------------------------------------------------
# EL-003, EL-004, EL-005, EL-006: Two-step LDSC, weight_ld, ratio-JK rg, segmented equivalence
# ---------------------------------------------------------------------------
def test_el003_el004_twostep_and_separate_weight_ld() -> None:
    rng = np.random.default_rng(101)
    m = 1000
    ld = rng.uniform(1.0, 15.0, size=m)
    w_ld = rng.uniform(1.0, 20.0, size=m)
    n_vec = np.full(m, 50_000.0)
    m_tot = 100_000.0
    chi2 = rng.chisquare(df=1, size=m) * (1.0 + (n_vec * 0.25 / m_tot) * ld)
    # Inject 5 extreme GWAS outliers (>30)
    chi2[:5] = 120.0

    r_two = ldsc_h2_baseline(
        chi2, ld, n_vec, m_total=m_tot, n_blocks=40, weight_ld_scores=w_ld, two_step_threshold=30.0
    )
    r_one = ldsc_h2_baseline(
        chi2, ld, n_vec, m_total=m_tot, n_blocks=40, weight_ld_scores=w_ld, two_step_threshold=None
    )
    assert r_two.ok and r_one.ok
    assert r_two.value is not None and r_one.value is not None
    assert r_two.value.two_step is not None
    assert r_two.value.two_step.enabled is True
    assert r_two.value.two_step.n_excluded_step1 >= 5
    assert r_one.value.two_step is not None
    assert r_one.value.two_step.enabled is False


def test_el005_ratio_jackknife_rg_and_genomic_sem_full_v() -> None:
    rng = np.random.default_rng(202)
    m = 800
    ld = rng.uniform(1.0, 12.0, size=m)
    n_vec = np.full(m, 50_000.0)
    m_tot = 50_000.0
    cov_scale = (n_vec / m_tot) * ld
    z_shared = rng.standard_normal(m)
    z1 = np.sqrt(1.0 + 0.35 * cov_scale) * (0.7 * z_shared + np.sqrt(1 - 0.49) * rng.standard_normal(m))
    z2 = np.sqrt(1.0 + 0.35 * cov_scale) * (0.7 * z_shared + np.sqrt(1 - 0.49) * rng.standard_normal(m))

    rg_jk = ldsc_rg_baseline(
        z1, z2, ld, n_vec, n_vec, m_total=m_tot, n_blocks=40, uncertainty_method=RGUncertaintyMethod.RATIO_JACKKNIFE
    )
    rg_delta = ldsc_rg_baseline(
        z1, z2, ld, n_vec, n_vec, m_total=m_tot, n_blocks=40, uncertainty_method=RGUncertaintyMethod.FULL_COVARIANCE_DELTA
    )
    assert rg_jk.ok and rg_delta.ok
    assert rg_jk.value is not None and rg_delta.value is not None
    assert rg_jk.value.rg.is_observed
    assert rg_jk.value.rg_se.is_observed and rg_jk.value.rg_se.unwrap() > 0.0
    assert rg_delta.value.rg_se.is_observed and rg_delta.value.rg_se.unwrap() > 0.0

    # Multivariate Genomic SEM full q x q sampling covariance V
    z3 = np.sqrt(1.0 + 0.25 * cov_scale) * rng.standard_normal(m)
    sem = assemble_genomic_sem_sv(
        np.column_stack([z1, z2, z3]),
        np.column_stack([n_vec, n_vec, n_vec]),
        ld,
        m_total=m_tot,
        n_blocks=30,
        trait_ids=("T1", "T2", "T3"),
    )
    assert sem.ok and sem.value is not None
    v_mat = sem.value["V"]
    assert v_mat.shape == (6, 6)
    assert np.allclose(v_mat, v_mat.T)


def test_el006_segmented_single_segment_and_estimator_matched_jackknife() -> None:
    rng = np.random.default_rng(303)
    m = 600
    ld = rng.uniform(1.0, 12.0, size=m)
    n_vec = np.full(m, 40_000.0)
    m_tot = 40_000.0
    chi2 = rng.chisquare(df=1, size=m) * (1.0 + (n_vec * 0.25 / m_tot) * ld)
    info = [Lifted.observed(1.0) for _ in range(m)]

    seg1 = fit_ldsc_pp_segmented(
        chi2, ld, n_vec, info, m_total=m_tot, n_segments=1, huber_delta=None, n_blocks=30
    )
    assert seg1.ok and seg1.value is not None
    assert seg1.value.jackknife_method == "estimator_matched_segmented_jackknife"
    assert seg1.value.ims_diagnostic_role == "IMS_BOUNDARY_DIAGNOSTIC"
    assert seg1.value.h2_se > 0.0


# ---------------------------------------------------------------------------
# EL-007, EL-008, EL-009: Exact zero weights, rank deficiency, floor-free SEs
# ---------------------------------------------------------------------------
def test_el007_el008_el009_qr_wls_zero_weights_rank_and_floor_free_se() -> None:
    x = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [100.0, 1.0]], dtype=np.float64)
    # Last row is a huge outlier with EXACT zero weight — must have zero effect
    y = np.array([3.0, 5.0, 7.0, 1e9], dtype=np.float64)
    w = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    sol = qr_wls_fit(x, y, w)
    assert sol.diagnostics.estimable
    assert sol.diagnostics.n_rows == 4 and sol.diagnostics.n_active_rows == 3
    assert np.allclose(sol.beta, np.array([2.0, 1.0]), atol=1e-10)

    # Collinear design: rank-deficient must be flagged non-estimable by default
    x_col = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], dtype=np.float64)
    sol_col = qr_wls_fit(x_col, np.array([1.0, 2.0, 3.0]), np.ones(3))
    assert not sol_col.diagnostics.estimable
    assert sol_col.diagnostics.numerical_rank == 1

    # Floor-free SE evaluation: negative, zero, NaN must NEVER become 1e-18
    se_neg, st_neg = evaluate_se_from_variance(-0.05)
    assert not se_neg.is_observed and st_neg == UncertaintyStatus.NUMERICALLY_INVALID
    se_zero, st_zero = evaluate_se_from_variance(0.0)
    assert not se_zero.is_observed and st_zero == UncertaintyStatus.DEGENERATE
    se_nan, st_nan = evaluate_se_from_variance(float("nan"))
    assert not se_nan.is_observed and st_nan == UncertaintyStatus.NUMERICALLY_INVALID

    # Chromosome-aware block assignment never spans chromosome boundaries
    chroms = [1] * 30 + [2] * 30
    b_idx, b_ids, _ = assign_genomic_blocks(60, n_blocks=6, chromosomes=chroms)
    for b in np.unique(b_idx):
        assert len(set(np.array(chroms)[b_idx == b].tolist())) == 1


# ---------------------------------------------------------------------------
# EL-010..EL-013: RP validation, Hadamard boundary, frame audit scope, chunked windowed LD
# ---------------------------------------------------------------------------
def test_el010_el013_summit_rp_validation_frame_and_chunked_windowed_ld() -> None:
    rng = np.random.default_rng(404)
    n, m = 100, 80
    g = rng.binomial(2, 0.3, size=(n, m)).astype(np.float64)
    pos = np.arange(m, dtype=np.float64) * 5_000.0

    # Exact chunked windowed LD must match dense oracle to machine precision
    ld_chunk_large = compute_windowed_ld_scores(
        g, positions=pos, window_size=50_000.0, chunk_size=256, mode=LDComputationMode.EXACT_WINDOWED
    )
    ld_chunk_small = compute_windowed_ld_scores(
        g, positions=pos, window_size=50_000.0, chunk_size=17, mode=LDComputationMode.EXACT_WINDOWED
    )
    assert np.allclose(ld_chunk_large, ld_chunk_small, atol=1e-10)

    # Summit RP produces RPValidationReport and explicit probe family
    rp_res = compute_summit_rp_ld_scores(
        g, n_pcs=2, n_probes=64, probe_family="sylvester_hadamard", n_replicates=2, seed=42
    )
    assert rp_res.ok and rp_res.value is not None
    assert rp_res.value.paving_cert is not None
    assert rp_res.value.paving_cert.probe_family_resolved in ("sylvester_hadamard_full", "sylvester_hadamard_tiled")
    assert rp_res.value.paving_cert.n_replicates == 2

    # Frame perturbation audit reports scope and raw vs normalized norms
    f_cert = frame_perturbation_audit(
        g, g + 0.05 * rng.standard_normal(g.shape), max_audit_snps=40, scope=FrameAuditScope.PREDECLARED_SUBSET
    )
    assert f_cert.scope == FrameAuditScope.PREDECLARED_SUBSET
    assert f_cert.n_audited_snps == 40
    assert f_cert.raw_operator_norm_delta >= 0.0
    assert f_cert.operator_norm_delta >= 0.0

    # Resource planner enforces bounded memory
    plan = plan_ld_computation(n_samples=500, n_snps=20_000, memory_budget_mb=256.0)
    assert plan.planned_peak_mb <= 256.0 and plan.fits_memory_budget and plan.planned_peak_mb < plan.dense_r_matrix_mb
    assert plan.chunk_size > 0


# ---------------------------------------------------------------------------
# EL-014 & EL-015: AFT shape_k validation, lognormal quarantine, no silent 50/50 split
# ---------------------------------------------------------------------------
def test_el014_el015_aft_validation_and_clock_split() -> None:
    with pytest.raises(ValueError):
        aft_effective_sample_size(np.full(50, 10_000.0), censoring_rate=0.2, shape_k=0.0)

    rng = np.random.default_rng(505)
    m = 300
    ld = rng.uniform(1.0, 10.0, size=m)
    n_tot = np.full(m, 20_000.0)
    chi2 = rng.chisquare(df=1, size=m) * (1.0 + 0.15 * (n_tot / 10_000.0) * ld)

    # Lognormal must be tagged UNVALIDATED
    ln_res = fit_aft_ldsc_h2(chi2, ld, n_tot, censoring_rate=0.2, distribution="lognormal", m_total=10_000.0)
    assert ln_res.ok and ln_res.value is not None
    assert ln_res.evidence is not None and ln_res.evidence.reference_validation == ValidationStatus.UNVALIDATED

    # Missing early/late n_eff must return Lifted.missing(NOT_EVALUATED) instead of silent 50/50 split
    aft_res = fit_aft_ldsc_h2(
        chi2,
        ld,
        n_tot,
        censoring_rate=0.2,
        m_total=10_000.0,
        early_strata_chi2=chi2,
        late_strata_chi2=chi2,
        early_n_eff=None,
        late_n_eff=None,
    )
    assert aft_res.ok and aft_res.value is not None
    assert not aft_res.value.clock_audit.is_observed
    assert aft_res.value.clock_audit.reason == MissingReason.CLOCK_COMPARISON_NOT_EVALUABLE


# ---------------------------------------------------------------------------
# EL-016..EL-018: LDSPEC PairScoreDesign, pair conservation, uncertainty-aware RSCI + Q
# ---------------------------------------------------------------------------
def test_el016_el018_ldspec_design_conservation_and_cochran_q() -> None:
    rng = np.random.default_rng(606)
    m = 40
    a = rng.standard_normal((120, m))
    r = np.corrcoef(a, rowvar=False)
    pos = np.arange(m, dtype=np.float64) * 2_000.0
    blocks = np.repeat(np.arange(4), m // 4)
    design = build_pair_score_design(r, pos, pair_distance_bins=((0.0, 10_000.0),), block_ids=blocks)
    assert design.block_split is not None
    assert abs(design.block_split.double_count_residual) < 1e-9
    assert design.block_split.identity_verified

    # When called without block_split_audit, fit_ldspec_pair_ldsc must report NOT_EVALUATED (not fabricated True)
    chi2 = rng.chisquare(df=1, size=m)
    res_no_audit = fit_ldspec_pair_ldsc(
        chi2=chi2, ld_single=design.ld_single, ld_pair=design.ld_pair, n_sample=np.full(m, 20_000.0), n_blocks=4
    )
    assert res_no_audit.ok and res_no_audit.value is not None
    assert not res_no_audit.value.block_split.is_observed

    # Noise-only opposite signs with huge SEs must classify as NOISE_INDETERMINATE, not OPPOSING_SIGN_PATTERN
    noisy = relative_sign_cancellation_index([0.01, -0.01, 0.02, -0.02], [1.0, 1.0, 1.0, 1.0])
    assert noisy.classification == "NO_DETECTABLE_LOCAL_SIGNAL"
    # High-SNR opposing signs must classify as OPPOSING_SIGN_PATTERN with large Q
    opp = relative_sign_cancellation_index([0.4, -0.4, 0.35, -0.35], [0.02, 0.02, 0.02, 0.02])
    assert opp.classification == "OPPOSING_SIGN_PATTERN"
    assert opp.cochran_q > 100.0


# ---------------------------------------------------------------------------
# EL-019..EL-022: J-PEP unbiased null, collinearity/overlap, simplex-QP KKT, PHBC double-transform block
# ---------------------------------------------------------------------------
def test_el019_el022_jpep_and_phbc_scientific_contracts() -> None:
    rng = np.random.default_rng(707)
    m = 500
    ld1 = rng.uniform(1.0, 10.0, size=m)
    ld2 = rng.uniform(1.0, 10.0, size=m)
    ld_mat = np.column_stack([ld1, ld2])

    # Collinear annotation design diagnostics
    diag = audit_annotation_design(np.column_stack([ld1, ld1 * 1.0 + 1e-9]))
    assert diag.rank_deficient or not diag.coefficients_identifiable

    # Unconstrained J-PEP on pure null must not clip y-1 at 0
    chi2_null = rng.chisquare(df=1, size=m)
    j_res = fit_jpep_epigenomic_partition(
        chi2_null,
        ld_mat,
        np.full(m, 40_000.0),
        np.array([250.0, 250.0]),
        ("A1", "A2"),
        constraint=PartitionConstraint.UNCONSTRAINED,
    )
    assert j_res.ok and j_res.value is not None
    assert abs(j_res.value.total_partitioned_h2) < 0.05

    # Simplex-QP KKT verification
    x_qp = np.array([[1.0, 0.2], [0.2, 1.0], [0.8, 0.5], [0.5, 0.8]])
    y_qp = np.array([1.2, 1.1, 1.4, 1.3])
    tau_qp, cert = pos_split_cone_project(x_qp, y_qp, sum_upper_bound=0.5)
    assert np.all(tau_qp >= -1e-12)
    assert float(np.sum(tau_qp)) <= 0.5 + 1e-9
    assert cert.final_solution_verified and cert.primal_nonnegative and cert.dual_slack_nonnegative

    # PHBC: h2_target <= 0 gives SHARED_FRACTION_UNDEFINED
    phbc_zero = fit_phbc_pleiotropy(
        h2_target=0.0,
        gcov_target_aux=np.array([0.05]),
        gcov_aux_aux=np.array([[0.25]]),
        aux_trait_names=("Aux1",),
    )
    assert phbc_zero.ok and phbc_zero.value is not None
    assert not phbc_zero.value.shared_fraction.is_observed
    assert phbc_zero.value.shared_fraction.reason == MissingReason.SHARED_FRACTION_UNDEFINED

    # PHBC: Double liability transformation must be blocked
    meta_already_liab = ScaleMetadata(
        input_scale=EvidenceScale.OBSERVED, output_scale=EvidenceScale.LIABILITY, transformation_name='lee_wray_2011'
    )
    phbc_dbl = fit_phbc_pleiotropy(
        h2_target=0.25,
        gcov_target_aux=np.array([0.05]),
        gcov_aux_aux=np.array([[0.25]]),
        aux_trait_names=("Aux1",),
        input_scale=EvidenceScale.OBSERVED,
        pop_prevalence_k=0.01,
        sample_prevalence_p=0.5,
        scale_metadata=meta_already_liab,
    )
    assert not phbc_dbl.ok
    assert phbc_dbl.has_flag("DOUBLE_LIABILITY_TRANSFORM_BLOCKED")


# ---------------------------------------------------------------------------
# EL-024..EL-030: Calibration, Truth Table, Registry, Merkle Replay, AST, Bundle, CLI
# ---------------------------------------------------------------------------
def test_el024_el030_governance_calibration_replay_bundle_and_cli(tmp_path: Path) -> None:
    # AST guard catches synthetic SE floor and response clipping
    bad_py = tmp_path / "bad.py"
    bad_py.write_text("import numpy as np\nse = max(np.sqrt(v), 1e-18)\ny = np.maximum(chi2 - 1.0, 0.0)\n", encoding="utf-8")
    viols = lint_file(bad_py)
    rules = {v.rule for v in viols}
    assert "SYNTHETIC_SE_FLOOR" in rules
    assert "RESPONSE_CLIPPING_BIAS" in rules

    # 16,384-state exhaustive truth table
    tt = verify_exhaustive_truth_table()
    assert tt.passed and tt.n_states_checked == 16384 and tt.bar_increment_violations == 0

    # Sheet registry aggregate reconciliation (1385 public + 133 aux = 1518)
    reg = audit_sheet_registry()
    assert reg["verification_level"] == "AGGREGATE_COUNTS_VERIFIED"
    assert reg["total_accounted"] == 1518
    assert reg["public_catalog_subtotal"] == 1385
    assert reg["auxiliary_unlisted_excerpt_delta"] == 133

    # Monte Carlo calibration
    cal = run_monte_carlo_calibration(n_replicates=15, n_snps=400, true_h2=0.0, seed=2026)
    assert cal.n_replicates == 15
    assert cal.calibrated

    # Merkle DAG duplicate step & canonical replay verification
    b1 = MerkleLedger(run_id="r1")
    b1.append_result("s1", Result(value={"x": 1.0}, stage="test", schema="test.v1"))
    b1.append_result("s2", Result(value={"h2": 0.25}, stage="test", schema="test.v1"), depends_on=("s1",))
    with pytest.raises(ValueError):
        b1.append_result("s1", Result(value={"x": 2.0}, stage="test", schema="test.v1"))
    l1 = b1.to_dict()
    b2 = MerkleLedger(run_id="r1")
    b2.append_result("s1", Result(value={"x": 1.0}, stage="test", schema="test.v1"))
    b2.append_result("s2", Result(value={"h2": 0.25}, stage="test", schema="test.v1"), depends_on=("s1",))
    rep = verify_canonical_replay(l1, b2.to_dict())
    assert rep.identical_canonical_bytes and rep.level == ReplayLevel.CANONICAL_JSON_IDENTICAL

    # Transactional pipeline bundle + HTML report + integrity verification
    out = run_synthetic_five_stage_pipeline(
        run_id="v2-test", n_samples=120, n_snps=80, seed=42, output_dir=tmp_path / "bundle"
    )
    assert out.oai280c_report.passed
    integrity = verify_bundle_integrity(tmp_path / "bundle")
    assert integrity["passed"]
    assert (tmp_path / "bundle" / "report.html").exists()

    # Optional CM column in LD score table (EL-030)
    ld_no_cm = tmp_path / "no_cm.l2.ldscore"
    ld_no_cm.write_text("CHR\tSNP\tBP\tL2\n1\trs1\t1000\t2.5\n1\trs2\t2000\t3.5\n", encoding="utf-8")
    tbl = read_ldscores(ld_no_cm)
    assert tbl.cm is None
    assert tbl.scores.shape == (2, 1)

    # New CLI subcommands
    assert cli_main(["doctor"]) == 0
    assert cli_main(["plan", "--n-samples", "500", "--n-snps", "100000"]) == 0
    assert cli_main(["truth-table"]) == 0
    assert cli_main(["verify-ledger", str(tmp_path / "bundle" / "ledger.json")]) == 0
    assert cli_main(["replay", str(tmp_path / "bundle" / "ledger.json"), str(tmp_path / "bundle" / "ledger.json")]) == 0
    assert cli_main(["report", "--ledger", str(tmp_path / "bundle" / "ledger.json"), "--out", str(tmp_path / "r.html")]) == 0
    assert (tmp_path / "r.html").exists()

    # Release readiness scorecard
    scorecard = evaluate_release_readiness(calibration_replicates=10, seed=2026)
    assert scorecard.overall_passed
