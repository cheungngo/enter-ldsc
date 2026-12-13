"""Six-phase validation and benchmark suite for Enter-LDSC v2.0.0.

Exercises every objective exit gate from Phases 0 through 5 on deterministic synthetic
genomic benchmarks, verifies Monte Carlo null calibration, chunked exact LD oracle
parity, canonical Merkle replay, 16,384-state governance truth table, and release
readiness scorecard.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np

from enter_ldsc.governance.ast_guard import lint_directory
from enter_ldsc.governance.ledger import verify_canonical_replay
from enter_ldsc.governance.negative_controls import (
    run_monte_carlo_calibration,
    run_vpvnp_bridge0_suite,
)
from enter_ldsc.governance.readiness import evaluate_release_readiness
from enter_ldsc.governance.sheet_registry import audit_sheet_registry
from enter_ldsc.governance.truth_table import verify_exhaustive_truth_table
from enter_ldsc.ld.summit_rp import (
    SummitLDResult,
    compute_summit_rp_ld_scores,
    compute_windowed_ld_scores,
)
from enter_ldsc.pair.ldspec_cancel import (
    LDSPECResult,
    build_pair_score_design,
    fit_ldspec_pair_ldsc,
    relative_sign_cancellation_index,
)
from enter_ldsc.pipeline import run_synthetic_five_stage_pipeline
from enter_ldsc.pleiotropy.phbc_jpep import (
    JPEPResult,
    PHBCResult,
    fit_jpep_epigenomic_partition,
    fit_phbc_pleiotropy,
)
from enter_ldsc.regress.segmented_ims import (
    BaselineH2Result,
    SegmentedLDSCResult,
    fit_ldsc_pp_segmented,
    ldsc_h2_baseline,
)
from enter_ldsc.survival.aft_chrono import AFTH2Result, fit_aft_ldsc_h2
from enter_ldsc.types import (
    EvidenceScale,
    LDComputationMode,
    LedgerOrientation,
    Lifted,
    ReplayLevel,
)


def run_all_phase_benchmarks(quick: bool = False) -> Dict[str, object]:
    rng = np.random.default_rng(2026)
    n_samples = 180 if quick else 320
    n_snps = 120 if quick else 240
    n_probes = 64 if quick else 128

    results: Dict[str, object] = {"version": "2.0.0"}

    # Phase 0: AST zero-imputation / floor-free check
    violations = lint_directory("enter_ldsc")
    results["phase0_ast_violations"] = len(violations)
    results["phase0_passed"] = len(violations) == 0

    # Phase 1: Chunked windowed LD exact parity + SUMMIT+ RP-LD correlation with exact r^2
    latent = rng.standard_normal((n_samples, 5))
    raw_g = latent @ rng.normal(0.0, 0.4, size=(5, n_snps)) + rng.standard_normal((n_samples, n_snps))
    for j in range(1, n_snps):
        raw_g[:, j] = 0.6 * raw_g[:, j - 1] + np.sqrt(1.0 - 0.36) * raw_g[:, j]
    geno = (raw_g > -0.3).astype(np.float64) + (raw_g > 0.8).astype(np.float64)
    pos = np.arange(n_snps, dtype=np.float64) * 5_000.0

    exact_full = compute_windowed_ld_scores(
        geno, positions=pos, window_size=1e12, unbiased=True, chunk_size=512, mode=LDComputationMode.EXACT_WINDOWED
    )
    exact_chunked = compute_windowed_ld_scores(
        geno, positions=pos, window_size=1e12, unbiased=True, chunk_size=19, mode=LDComputationMode.EXACT_WINDOWED
    )
    chunk_max_diff = float(np.max(np.abs(exact_full - exact_chunked)))
    summit_res = compute_summit_rp_ld_scores(
        geno, n_pcs=0, n_probes=n_probes, probe_family="sylvester_hadamard", unbiased=True, seed=2026
    )
    s1 = summit_res.value
    assert isinstance(s1, SummitLDResult)
    corr_rp = float(np.corrcoef(exact_full, s1.ld_scores[:, 0])[0, 1])
    results["phase1_chunked_ld_max_diff"] = chunk_max_diff
    results["phase1_summit_corr_with_exact"] = corr_rp
    results["phase1_oai300_eps_rp"] = s1.paving_cert.theoretical_eps_rp
    results["phase1_passed"] = bool(chunk_max_diff < 1e-10 and corr_rp > 0.90 and s1.paving_cert.certified)

    # Phase 2: LDSC++ continuous INFO weighting vs naive unadjusted regression under low INFO (0.35-0.95)
    m2 = 800 if quick else 1600
    ld2 = rng.uniform(1.0, 18.0, size=m2)
    info2 = rng.uniform(0.35, 0.95, size=m2)
    n2 = np.full(m2, 50_000.0)
    m_tot_2 = 100_000.0
    true_h2 = 0.30
    chi2_low_info = rng.chisquare(df=1, size=m2) * (1.0 + (n2 * true_h2 / m_tot_2) * info2 * ld2)
    naive = ldsc_h2_baseline(chi2_low_info, ld2, n2, m_total=m_tot_2, n_blocks=40).value
    seg = fit_ldsc_pp_segmented(
        chi2_low_info,
        ld2,
        n2,
        info_scores=[Lifted.observed(float(v)) for v in info2],
        m_total=m_tot_2,
        n_segments=6,
        huber_delta=None,
        n_blocks=40,
    ).value
    assert isinstance(naive, BaselineH2Result) and isinstance(seg, SegmentedLDSCResult)
    naive_bias = abs(naive.h2 - true_h2)
    seg_bias = abs(seg.h2_total - true_h2)
    results["phase2_naive_h2"] = naive.h2
    results["phase2_ldsc_pp_h2"] = seg.h2_total
    results["phase2_delta_ims_total"] = seg.delta_ims_total
    results["phase2_passed"] = bool(seg_bias < naive_bias and seg.delta_ims_total >= 0.0)

    # Phase 3: AFT-LDSC+ unbiased recovery at 50% right censoring + explicit-N_eff clock-drift trigger
    cens = 0.50
    n3_tot = np.full(m2, 60_000.0)
    n3_eff = n3_tot * (1.0 - cens)
    chi2_aft = rng.chisquare(df=1, size=m2) * (1.0 + (n3_eff * 0.25 / m_tot_2) * ld2)
    early_c = rng.chisquare(df=1, size=m2) * (1.0 + (0.5 * n3_eff * 0.45 / m_tot_2) * ld2)
    late_c = rng.chisquare(df=1, size=m2) * (1.0 + (0.5 * n3_eff * 0.08 / m_tot_2) * ld2)
    aft_res = fit_aft_ldsc_h2(
        chi2=chi2_aft,
        ld_scores=ld2,
        n_total=n3_tot,
        censoring_rate=cens,
        orientation=LedgerOrientation.PROSPECTIVE_HAZARD,
        m_total=m_tot_2,
        n_blocks=40,
        early_strata_chi2=early_c,
        late_strata_chi2=late_c,
        early_n_eff=0.5 * n3_eff,
        late_n_eff=0.5 * n3_eff,
    )
    a3 = aft_res.value
    assert isinstance(a3, AFTH2Result)
    results["phase3_aft_h2"] = a3.h2_aft
    results["phase3_clock_drift_triggered"] = aft_res.has_flag("CLOCK_DRIFT_DETECTED")
    results["phase3_passed"] = bool(abs(a3.h2_aft - 0.25) < 0.08 and aft_res.has_flag("CLOCK_DRIFT_DETECTED"))

    # Phase 4: LDSPEC+ PairScoreDesign & opposing-sign separation + PHBC + well-conditioned J-PEP
    x_s = (geno - np.mean(geno, axis=0)) / np.maximum(np.std(geno, axis=0, ddof=1), 1e-8)
    r_mat = (x_s.T @ x_s) / float(n_samples - 1)
    pair_design = build_pair_score_design(r_mat, pos, pair_distance_bins=((0.0, 15_000.0),))
    chi2_stab = np.maximum(
        1.0 + 40_000.0 * (0.002 * pair_design.ld_single - 0.0003 * pair_design.ld_pair[:, 0])
        + rng.normal(0.0, 0.2, size=n_snps),
        0.05,
    )
    ldspec = fit_ldspec_pair_ldsc(
        chi2=chi2_stab,
        n_sample=np.full(n_snps, 40_000.0),
        n_blocks=6,
        pair_design=pair_design,
    ).value
    assert isinstance(ldspec, LDSPECResult)
    opp_check = relative_sign_cancellation_index([0.03, -0.03, 0.04, -0.04], [0.004] * 4)

    # Rank-collapsed collinear auxiliary traits for PHBC
    g_aa_collinear = np.array([[0.25, 0.249], [0.249, 0.25]])
    phbc_res = fit_phbc_pleiotropy(
        h2_target=0.30,
        gcov_target_aux=np.array([0.10, 0.10]),
        gcov_aux_aux=g_aa_collinear,
        aux_trait_names=("Collinear_A", "Collinear_B"),
        input_scale=EvidenceScale.LIABILITY,
    )
    p4_phbc = phbc_res.value
    assert isinstance(p4_phbc, PHBCResult)

    # Well-conditioned (non-collinear) J-PEP annotations (EL-020)
    enh_ld = rng.uniform(0.5, 8.0, size=200)
    bg_ld = rng.uniform(1.0, 12.0, size=200)
    chi2_jpep = rng.chisquare(df=1, size=200) * (1.0 + (n2[:200] / 200.0) * (0.18 * enh_ld / 100.0 + 0.10 * bg_ld / 100.0))
    jpep_res = fit_jpep_epigenomic_partition(
        chi2=chi2_jpep,
        ld_annotations=np.column_stack([enh_ld, bg_ld]),
        n_sample=n2[:200],
        m_per_annotation=np.array([100.0, 100.0]),
        annotation_names=("Enhancer", "Background"),
        input_scale=EvidenceScale.LIABILITY,
    )
    p4_jpep = jpep_res.value
    assert isinstance(p4_jpep, JPEPResult)
    assert pair_design.block_split is not None
    results["phase4_ldspec_omega"] = float(ldspec.omega_pair[0])
    results["phase4_double_count_residual"] = pair_design.block_split.double_count_residual
    results["phase4_phbc_rank_collapsed"] = p4_phbc.subspace_audit.rank_collapsed
    results["phase4_jpep_all_nonneg"] = all(v >= 0.0 for v in p4_jpep.partitioned_h2.values())
    results["phase4_jpep_cond"] = p4_jpep.design_diagnostics.condition_number
    results["phase4_passed"] = bool(
        ldspec.omega_pair[0] < 0.0
        and abs(pair_design.block_split.double_count_residual) < 1e-9
        and opp_check.classification == "OPPOSING_SIGN_PATTERN"
        and p4_phbc.subspace_audit.rank_collapsed
        and all(v >= 0.0 for v in p4_jpep.partitioned_h2.values())
        and p4_jpep.design_diagnostics.coefficients_identifiable
    )

    # Phase 5: VPVNP-Bridge-0 + Calibration + 16,384-state truth table + Canonical Replay + Readiness
    nc = run_vpvnp_bridge0_suite(seed=2026)
    cal = run_monte_carlo_calibration(n_replicates=15 if quick else 30, n_snps=500, true_h2=0.0, seed=2026)
    tt = verify_exhaustive_truth_table()
    sheets = audit_sheet_registry()
    run_a = run_synthetic_five_stage_pipeline(run_id="bench-replay", n_samples=120, n_snps=80, seed=7)
    run_b = run_synthetic_five_stage_pipeline(run_id="bench-replay", n_samples=120, n_snps=80, seed=7)
    replay = verify_canonical_replay(run_a.ledger_dict, run_b.ledger_dict)
    readiness = evaluate_release_readiness(calibration_replicates=12 if quick else 20, seed=2026)

    results["phase5_negative_controls"] = f"{nc.n_passed}/{nc.n_total}"
    results["phase5_null_calibration_fpr"] = cal.false_positive_rate
    results["phase5_truth_table_states"] = tt.n_states_checked
    results["phase5_sheets_accounted"] = sheets["total_accounted"]
    results["phase5_sheets_verification_level"] = sheets["verification_level"]
    results["phase5_replay_level"] = replay.level.value
    results["phase5_readiness_gates"] = f"{readiness.n_gates_passed}/{readiness.n_gates_total}"
    results["phase5_passed"] = bool(
        nc.passed
        and cal.calibrated
        and tt.passed
        and sheets["aggregate_counts_match"]
        and replay.level == ReplayLevel.CANONICAL_JSON_IDENTICAL
        and readiness.overall_passed
    )

    results["all_phases_passed"] = all(bool(results[f"phase{i}_passed"]) for i in range(6))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Enter-LDSC v2.0.0 Phases 0-5 benchmark verification.")
    parser.add_argument("--quick", action="store_true", help="Run fast CI-sized benchmark.")
    args = parser.parse_args()
    out = run_all_phase_benchmarks(quick=args.quick)
    print(json.dumps(out, indent=2))
    return 0 if out["all_phases_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
