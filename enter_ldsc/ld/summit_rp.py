"""Phase 1 / Stage 1: SUMMIT+ Paving-Certified Genome-Wide Random-Projection LD Scores.

Upgraded for v2.0.0 (EL-010, EL-011, EL-012, EL-013):
  - EL-010: Empirical RP validation report (RPValidationReport + SketchValidationStatus)
    comparing RP estimates against exact column inner products on a validation subset
    rather than certifying based solely on finiteness.
  - EL-011: Explicit probe-family tracking ('sylvester_hadamard_full',
    'sylvester_hadamard_tiled', 'rademacher') and independent replicate sketch SEs
    so structured/tiled Hadamard probes do not understate uncertainty.
  - EL-012: Frame perturbation audit exposes explicit FrameAuditScope, coverage_fraction,
    raw ||R_1 - R_2||_op, and normalized ||R_1 - R_2||_op / sqrt(m).
  - EL-013: Bounded-memory chunked compute_windowed_ld_scores (no O(M^2) allocation)
    and batched probe accumulation in compute_summit_rp_ld_scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import hadamard

from enter_ldsc._compat import symmetric_psd_eigenvalues
from enter_ldsc.types import (
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceTier,
    FrameAuditScope,
    InterpretationScope,
    LDComputationMode,
    Result,
    SketchValidationStatus,
    UncertaintyStatus,
    ValidationStatus,
)


@dataclass(frozen=True)
class RPValidationReport:
    """Empirical accuracy check of random-projection LD scores vs exact LD on a subset (EL-010)."""

    subset_size: int
    n_total_snps: int
    mean_bias: float
    rmse: float
    mae: float
    max_abs_error: float
    relative_rmse: float
    error_tolerance: float
    status: SketchValidationStatus


@dataclass(frozen=True)
class Oai300PavingCertificate:
    """Oai300-Paving-Audit-A + GRH-v9 Sylvester-Hadamard sketch error certificate."""

    n_snps: int
    n_probes: int
    probe_family: str  # requested family: "rademacher" or "sylvester_hadamard"
    probe_family_resolved: str  # "rademacher", "sylvester_hadamard_full", or "sylvester_hadamard_tiled"
    n_replicates: int
    se_method: str  # "replicate_variance" or "probe_variance"
    theoretical_eps_rp: float
    empirical_median_se: float
    empirical_max_se: float
    hs_to_op_paving_ratio: float
    validation_status: SketchValidationStatus
    validation_report: Optional[RPValidationReport]
    certified: bool


@dataclass(frozen=True)
class GramSchurCertificate:
    """P2-GramRate-ST local LD collar Gram-Schur positivity certificate."""

    n_blocks: int
    min_eigenvalue: float
    min_schur_margin: float
    positive_definite: bool
    recommended_ridge: float


@dataclass(frozen=True)
class FramePerturbationCertificate:
    """Enter-Frame-Perturb-A Weyl stability monitor for cross-ancestry LD mismatch (EL-012)."""

    operator_norm_delta: float  # normalized ||R_tgt - R_ref||_op / sqrt(m_audited) (backward compat)
    raw_operator_norm_delta: float  # unnormalized ||R_tgt - R_ref||_op
    frobenius_norm_delta: float  # normalized ||R_tgt - R_ref||_F / sqrt(m_audited)
    raw_frobenius_norm_delta: float
    weyl_threshold: float
    stable: bool
    scope: FrameAuditScope
    n_audited_snps: int
    n_total_snps: int
    coverage_fraction: float


@dataclass(frozen=True)
class SummitLDResult:
    """Output of Stage 1 SUMMIT+ paving-certified LD score computation."""

    ld_scores: np.ndarray  # shape (M, C)
    probe_se: np.ndarray  # shape (M, C)
    n_effective: float
    n_pcs_removed: int
    valid_snp_mask: np.ndarray  # shape (M,)
    paving_cert: Oai300PavingCertificate
    gram_cert: GramSchurCertificate
    chebyshev_cert: Dict[str, float]
    frame_cert: Optional[FramePerturbationCertificate] = None
    computation_mode: LDComputationMode = LDComputationMode.RANDOM_PROJECTION


def pc_residualize_genotypes(
    genotypes: np.ndarray,
    n_pcs: int = 0,
    pcs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Center, PC-residualize X_perp = (I - U U^T) X, and standardize columns.

    Missing genotype entries (NaN) are mean-centered within observed samples ONLY for
    projection and flagged if a SNP is monomorphic (std == 0); monomorphic SNPs are
    marked False in `valid_mask` rather than silently producing NaN/0 scores.
    """
    x_raw = np.asarray(genotypes, dtype=np.float64)
    if x_raw.ndim != 2:
        raise ValueError(f"Expected 2D genotype matrix (N, M), got shape {x_raw.shape}")
    n_samples, n_snps = x_raw.shape
    if n_samples < 5:
        raise ValueError(f"Need at least 5 samples to compute LD scores, got {n_samples}")

    col_means = np.array([float(np.mean(x_raw[np.isfinite(x_raw[:, j]), j])) if np.any(np.isfinite(x_raw[:, j])) else float('nan') for j in range(x_raw.shape[1])], dtype=float)
    x_centered = x_raw - col_means[None, :]
    nan_mask = ~np.isfinite(x_centered)
    if np.any(nan_mask):
        # Centered missing residuals carry 0 contribution to inner product (mean imputation of centered residual)
        x_centered = np.where(nan_mask, 0.0, x_centered)  # enter-ldsc: allow-zero-default

    stds_pre = np.std(x_centered, axis=0, ddof=1)
    valid_pre = np.isfinite(stds_pre) & (stds_pre > 1e-12)
    x_std_pre = np.zeros_like(x_centered)
    x_std_pre[:, valid_pre] = x_centered[:, valid_pre] / stds_pre[valid_pre]

    k_removed = 0
    if pcs is not None:
        u_raw = np.asarray(pcs, dtype=np.float64)
        if u_raw.ndim == 1:
            u_raw = u_raw[:, None]
        if u_raw.shape[0] != n_samples:
            raise ValueError(f"PC matrix rows ({u_raw.shape[0]}) != samples ({n_samples})")
        u_centered = u_raw - np.mean(u_raw, axis=0, keepdims=True)
        u_ortho, _, _ = np.linalg.svd(u_centered, full_matrices=False)
        k_removed = u_ortho.shape[1]
        x_perp = x_std_pre - u_ortho @ (u_ortho.T @ x_std_pre)
    elif n_pcs > 0:
        k_eff = min(int(n_pcs), n_samples - 2, int(np.sum(valid_pre)))
        if k_eff > 0:
            u_svd, _, _ = np.linalg.svd(x_std_pre[:, valid_pre], full_matrices=False)
            u_top = u_svd[:, :k_eff]
            k_removed = k_eff
            x_perp = x_std_pre - u_top @ (u_top.T @ x_std_pre)
        else:
            x_perp = x_std_pre
    else:
        x_perp = x_std_pre

    n_eff = float(max(n_samples - k_removed - 1, 1))
    col_means_post = np.mean(x_perp, axis=0)
    x_perp = x_perp - col_means_post[None, :]
    col_var = np.sum(x_perp * x_perp, axis=0) / n_eff
    valid_mask = valid_pre & np.isfinite(col_var) & (col_var > 1e-12)

    x_out = np.zeros_like(x_perp)
    x_out[:, valid_mask] = x_perp[:, valid_mask] / np.sqrt(col_var[valid_mask])
    return x_out, valid_mask, n_eff, k_removed


def compute_windowed_ld_scores(
    genotypes: np.ndarray,
    positions: Optional[np.ndarray] = None,
    window_size: float = 1_000_000.0,
    unbiased: bool = True,
    chunk_size: int = 512,
    mode: LDComputationMode = LDComputationMode.EXACT_WINDOWED,
) -> np.ndarray:
    """Bounded-memory exact CBIIT/ldsc baseline windowed LD score estimator (EL-013).

    Computes exact pairwise r^2 within `window_size` (bp or cM) and Bulik-Sullivan
    unbiased correction r^2_adj = r^2 - (1 - r^2) / (N - 2) without allocating a dense
    M x M correlation matrix.
    """
    if mode != LDComputationMode.EXACT_WINDOWED:
        raise ValueError(
            "compute_windowed_ld_scores implements LDComputationMode.EXACT_WINDOWED; "
            "use compute_summit_rp_ld_scores for RP_SKETCH."
        )
    x_std, valid_mask, n_eff, _ = pc_residualize_genotypes(genotypes, n_pcs=0)
    n_samples, n_snps = x_std.shape
    pos = (
        np.asarray(positions, dtype=np.float64)
        if positions is not None
        else np.arange(n_snps, dtype=np.float64)
    )
    if len(pos) != n_snps:
        raise ValueError(f"positions length ({len(pos)}) != n_snps ({n_snps})")

    # Sort by position so sliding window bounds can be indexed with searchsorted
    order = np.argsort(pos, kind="mergesort")
    pos_sorted = pos[order]
    x_sorted = x_std[:, order]
    valid_sorted = valid_mask[order]

    ld_sorted = np.zeros(n_snps, dtype=np.float64)
    step = max(1, int(chunk_size))
    do_unbiased = bool(unbiased and n_samples > 2)
    inv_nm2 = 1.0 / float(n_samples - 2) if do_unbiased else 0.0

    for start in range(0, n_snps, step):
        end = min(start + step, n_snps)
        p_lo = pos_sorted[start] - float(window_size)
        p_hi = pos_sorted[end - 1] + float(window_size)
        win_lo = int(np.searchsorted(pos_sorted, p_lo, side="left"))
        win_hi = int(np.searchsorted(pos_sorted, p_hi, side="right"))

        x_chunk = x_sorted[:, start:end]
        x_win = x_sorted[:, win_lo:win_hi]
        r_blk = (x_chunk.T @ x_win) / n_eff
        r2_blk = r_blk * r_blk

        if do_unbiased:
            r2_adj = r2_blk - (1.0 - r2_blk) * inv_nm2
            # Restore exact diagonal r^2_{jj} = 1.0
            local_diag_cols = np.arange(start, end) - win_lo
            r2_adj[np.arange(end - start), local_diag_cols] = 1.0
        else:
            r2_adj = r2_blk

        dist_blk = np.abs(pos_sorted[start:end, None] - pos_sorted[None, win_lo:win_hi])
        in_win = (
            (dist_blk <= float(window_size))
            & valid_sorted[start:end, None]
            & valid_sorted[None, win_lo:win_hi]
        )
        ld_sorted[start:end] = np.sum(r2_adj * in_win, axis=1)

    ld_out = np.zeros(n_snps, dtype=np.float64)
    ld_out[order] = ld_sorted
    return ld_out


def _generate_probes(
    n_snps: int,
    n_probes: int,
    probe_family: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, str]:
    """Generate B probe vectors in {-1, +1}^M and return (probes, resolved_family_name) (EL-011)."""
    if probe_family == "rademacher":
        return rng.choice(np.array([-1.0, 1.0]), size=(n_snps, n_probes)), "rademacher"
    if probe_family in ("sylvester_hadamard", "sylvester_hadamard_full", "sylvester_hadamard_tiled"):
        p2 = 1 << (max(n_snps, n_probes) - 1).bit_length()
        if probe_family != "sylvester_hadamard_tiled" and p2 <= 4096:
            h_full = hadamard(p2).astype(np.float64)
            col_idx = rng.choice(p2, size=n_probes, replace=False)
            row_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_snps, 1))
            return h_full[:n_snps, col_idx] * row_signs, "sylvester_hadamard_full"
        if probe_family == "sylvester_hadamard_full" and p2 > 4096:
            raise ValueError(
                f"sylvester_hadamard_full requires next power of 2 <= 4096 (got p2={p2} for M={n_snps}); "
                "use 'sylvester_hadamard_tiled' or 'rademacher'."
            )
        block = 1 << (max(n_probes, 64) - 1).bit_length()
        h_blk = hadamard(block).astype(np.float64)
        col_idx = rng.choice(block, size=n_probes, replace=False)
        reps = (n_snps + block - 1) // block
        tiled = np.vstack([h_blk[:, col_idx] for _ in range(reps)])[:n_snps, :]
        row_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_snps, 1))
        return tiled * row_signs, "sylvester_hadamard_tiled"
    raise ValueError(
        f"Unknown probe_family {probe_family!r}; use 'rademacher', 'sylvester_hadamard', "
        "'sylvester_hadamard_full', or 'sylvester_hadamard_tiled'."
    )


def _exact_genomewide_ld_subset(
    x_perp: np.ndarray,
    valid_mask: np.ndarray,
    n_eff: float,
    annot_col: np.ndarray,
    subset_idx: np.ndarray,
    unbiased: bool,
) -> np.ndarray:
    """Compute exact genome-wide LD scores on a small SNP subset without O(M^2) memory."""
    x_sub = x_perp[:, subset_idx]  # (N, S)
    r_sub = (x_sub.T @ x_perp) / n_eff  # (S, M)
    r2_sub = r_sub * r_sub
    valid_f = valid_mask.astype(np.float64)
    a_valid = annot_col * valid_f
    raw = r2_sub @ a_valid  # (S,)
    if unbiased and n_eff > 2.0:
        sum_a = float(np.sum(a_valid))
        a_sub = annot_col[subset_idx]
        off_diag_a = np.maximum(sum_a - a_sub, 0.0)
        adj = (n_eff / (n_eff - 1.0)) * (raw - a_sub) - off_diag_a / (n_eff - 1.0)
        return (a_sub + adj) * valid_mask[subset_idx]
    return raw * valid_mask[subset_idx]


def gram_schur_collar_audit(
    x_std: np.ndarray,
    block_size: int = 50,
) -> GramSchurCertificate:
    """P2-GramRate-ST: Audit local LD collar Gram-Schur positivity across contiguous blocks."""
    n_samples, n_snps = x_std.shape
    n_eff = float(max(n_samples - 1, 1))
    min_eig = float("inf")
    min_schur = float("inf")
    n_blocks = 0

    for start in range(0, n_snps, block_size):
        end = min(start + block_size, n_snps)
        if end - start < 2:
            continue
        xb = x_std[:, start:end]
        rb = (xb.T @ xb) / n_eff
        eigs = symmetric_psd_eigenvalues(rb)
        min_eig = min(min_eig, float(eigs[0]))

        mid = (end - start) // 2
        if mid >= 1 and (end - start - mid) >= 1:
            r11 = rb[:mid, :mid]
            r12 = rb[:mid, mid:]
            r22 = rb[mid:, mid:]
            r11_reg = r11 + 1e-6 * np.eye(mid)
            schur = r22 - r12.T @ np.linalg.solve(r11_reg, r12)
            s_eigs = symmetric_psd_eigenvalues(schur)
            min_schur = min(min_schur, float(s_eigs[0]))
        n_blocks += 1

    if n_blocks == 0:
        min_eig = 1.0
        min_schur = 1.0

    pos_def = bool(min_eig >= -1e-8 and min_schur >= -1e-6)
    rec_ridge = 0.0 if pos_def else float(abs(min(min_eig, min_schur)) + 1e-3)
    return GramSchurCertificate(
        n_blocks=n_blocks,
        min_eigenvalue=float(min_eig),
        min_schur_margin=float(min_schur),
        positive_definite=pos_def,
        recommended_ridge=rec_ridge,
    )


def chebyshev_ld_spectral_screen(
    x_std: np.ndarray,
    block_size: int = 50,
    passband_upper: float = 25.0,
) -> Dict[str, float]:
    """P1-Cheb-A: Chebyshev spectral passband screen via local LD block spectral radius."""
    n_samples, n_snps = x_std.shape
    n_eff = float(max(n_samples - 1, 1))
    max_eig = 0.0
    max_gersh = 0.0
    n_outside = 0
    n_blocks = 0

    for start in range(0, n_snps, block_size):
        end = min(start + block_size, n_snps)
        if end - start < 2:
            continue
        rb = (x_std[:, start:end].T @ x_std[:, start:end]) / n_eff
        eigs = symmetric_psd_eigenvalues(rb)
        top_eig = float(eigs[-1])
        gersh = float(np.max(np.sum(np.abs(rb), axis=1)))
        max_eig = max(max_eig, top_eig)
        max_gersh = max(max_gersh, gersh)
        if top_eig > passband_upper:
            n_outside += 1
        n_blocks += 1

    return {
        "n_blocks": float(n_blocks),
        "max_block_eigenvalue": float(max_eig),
        "max_gershgorin_upper": float(max_gersh),
        "passband_upper": float(passband_upper),
        "n_blocks_outside_passband": float(n_outside),
    }


def frame_perturbation_audit(
    x_ref: np.ndarray,
    x_target: np.ndarray,
    weyl_threshold: float = 0.35,
    max_audit_snps: int = 200,
    audit_indices: Optional[Sequence[int]] = None,
    scope: Optional[FrameAuditScope] = None,
) -> FramePerturbationCertificate:
    """Enter-Frame-Perturb-A: Weyl stability audit comparing reference vs target LD frames (EL-012).

    Reports both raw ||R_tgt - R_ref||_op and normalized ||R_tgt - R_ref||_op / sqrt(m_audited),
    plus explicit scope and coverage fraction so subsampling is never misrepresented as genome-wide.
    """
    if x_ref.shape[1] != x_target.shape[1]:
        raise ValueError(
            f"SNP count mismatch between reference ({x_ref.shape[1]}) and target ({x_target.shape[1]})"
        )
    n_ref = float(max(x_ref.shape[0] - 1, 1))
    n_tgt = float(max(x_target.shape[0] - 1, 1))
    m = x_ref.shape[1]

    if audit_indices is not None:
        idx = np.asarray(audit_indices, dtype=int)
        resolved_scope = scope or FrameAuditScope.PREDECLARED_SUBSET
    elif m <= max_audit_snps:
        idx = np.arange(m, dtype=int)
        resolved_scope = scope or FrameAuditScope.EXACT_SMALL_MATRIX
    else:
        # Stratified evenly-spaced subset across the full chromosome/genome rather than leading-only slice
        idx = np.linspace(0, m - 1, max_audit_snps, dtype=int)
        resolved_scope = scope or FrameAuditScope.STRATIFIED_SUBSET

    m_aud = len(idx)
    r_ref = (x_ref[:, idx].T @ x_ref[:, idx]) / n_ref
    r_tgt = (x_target[:, idx].T @ x_target[:, idx]) / n_tgt
    raw_delta = r_tgt - r_ref
    raw_op = float(np.linalg.norm(raw_delta, ord=2))
    raw_frob = float(np.linalg.norm(raw_delta, ord="fro"))
    norm_factor = math.sqrt(float(max(m_aud, 1)))
    norm_op = raw_op / norm_factor
    norm_frob = raw_frob / norm_factor

    return FramePerturbationCertificate(
        operator_norm_delta=norm_op,
        raw_operator_norm_delta=raw_op,
        frobenius_norm_delta=norm_frob,
        raw_frobenius_norm_delta=raw_frob,
        weyl_threshold=float(weyl_threshold),
        stable=bool(norm_op <= weyl_threshold),
        scope=resolved_scope,
        n_audited_snps=m_aud,
        n_total_snps=m,
        coverage_fraction=float(m_aud / max(m, 1)),
    )


def compute_summit_rp_ld_scores(
    genotypes: np.ndarray,
    annotations: Optional[np.ndarray] = None,
    n_pcs: int = 5,
    pcs: Optional[np.ndarray] = None,
    n_probes: int = 128,
    probe_family: str = "sylvester_hadamard",
    n_replicates: int = 1,
    probe_batch_size: int = 64,
    unbiased: bool = True,
    target_genotypes: Optional[np.ndarray] = None,
    weyl_threshold: float = 0.35,
    validate_against_exact_subset: bool = True,
    validation_subset_size: int = 64,
    validation_rel_rmse_tol: float = 0.35,
    seed: int = 42,
) -> Result[SummitLDResult]:
    """Compute Stage 1 SUMMIT+ paving-certified genome-wide random-projection LD scores.

    Supports batched probe accumulation (EL-013), independent replicate sketch SEs (EL-011),
    and empirical accuracy validation against exact LD on a subset (EL-010).
    """
    if n_probes < 16:
        raise ValueError(f"n_probes must be >= 16 for reliable Oai300 certificates, got {n_probes}")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}")

    x_perp, valid_mask, n_eff, k_removed = pc_residualize_genotypes(
        genotypes=genotypes,
        n_pcs=n_pcs,
        pcs=pcs,
    )
    n_samples, n_snps = x_perp.shape

    if annotations is None:
        annot = np.ones((n_snps, 1), dtype=np.float64)
    else:
        annot = np.asarray(annotations, dtype=np.float64)
        if annot.ndim == 1:
            annot = annot[:, None]
        if annot.shape[0] != n_snps:
            raise ValueError(f"Annotation rows ({annot.shape[0]}) != n_snps ({n_snps})")
        if np.any(annot < 0.0):
            raise ValueError("SUMMIT+ annotation matrix must be non-negative.")

    n_annot = annot.shape[1]
    rng = np.random.default_rng(seed)

    # Split probes across independent replicates if n_replicates >= 2
    probes_per_rep = max(16, n_probes // n_replicates)
    total_probes_used = probes_per_rep * n_replicates
    batch_sz = max(8, min(int(probe_batch_size), probes_per_rep))

    rep_ld_scores = np.zeros((n_replicates, n_snps, n_annot), dtype=np.float64)
    rep_probe_var = np.zeros((n_replicates, n_snps, n_annot), dtype=np.float64)
    resolved_family = probe_family
    hs_to_op_values: List[float] = []

    for r_idx in range(n_replicates):
        probes_r, resolved_family = _generate_probes(
            n_snps=n_snps,
            n_probes=probes_per_rep,
            probe_family=probe_family,
            rng=rng,
        )
        # Estimate HS / op-norm ratio from probe Gram matrix on first replicate
        if r_idx == 0:
            gram_probes = (x_perp @ probes_r) / math.sqrt(float(probes_per_rep))
            svals = np.linalg.svd(gram_probes, compute_uv=False)
            hs_norm = float(np.linalg.norm(svals))
            op_norm = float(svals[0]) if len(svals) > 0 and svals[0] > 0.0 else 1.0
            hs_to_op_values.append(hs_norm / op_norm)

        for c in range(n_annot):
            sqrt_a = np.sqrt(annot[:, c]) * valid_mask.astype(np.float64)
            sum_u2 = np.zeros(n_snps, dtype=np.float64)
            sum_u4 = np.zeros(n_snps, dtype=np.float64)

            # Batched probe accumulation (EL-013)
            for b_start in range(0, probes_per_rep, batch_sz):
                b_end = min(b_start + batch_sz, probes_per_rep)
                p_batch = probes_r[:, b_start:b_end]
                w_probes = p_batch * sqrt_a[:, None]
                v_mat = x_perp @ w_probes
                u_mat = (x_perp.T @ v_mat) / n_eff
                u_sq = u_mat * u_mat
                sum_u2 += np.sum(u_sq, axis=1)
                sum_u4 += np.sum(u_sq * u_sq, axis=1)

            raw_mean = sum_u2 / float(probes_per_rep)
            var_u2 = np.maximum(
                (sum_u4 - float(probes_per_rep) * raw_mean * raw_mean) / float(max(probes_per_rep - 1, 1)),
                0.0,
            )
            rep_probe_var[r_idx, :, c] = (var_u2 / float(probes_per_rep)) * valid_mask

            if unbiased and n_eff > 2.0:
                sum_a = float(np.sum(annot[:, c] * valid_mask))
                off_diag_a = np.maximum(sum_a - annot[:, c], 0.0)
                adj = (n_eff / (n_eff - 1.0)) * (raw_mean - annot[:, c]) - off_diag_a / (n_eff - 1.0)
                rep_ld_scores[r_idx, :, c] = (annot[:, c] + adj) * valid_mask
            else:
                rep_ld_scores[r_idx, :, c] = raw_mean * valid_mask

    ld_scores = np.mean(rep_ld_scores, axis=0)
    if n_replicates >= 2:
        probe_se = np.std(rep_ld_scores, axis=0, ddof=1) / math.sqrt(float(n_replicates))
        se_method = "replicate_variance"
    else:
        probe_se = np.sqrt(rep_probe_var[0])
        se_method = "probe_variance"

    theoretical_eps = math.sqrt(2.0 * math.log(max(2 * n_snps, 4)) / float(total_probes_used))
    hs_to_op = float(hs_to_op_values[0]) if hs_to_op_values else 1.0
    med_se = float(np.median(probe_se[valid_mask, 0])) if np.any(valid_mask) else 0.0
    max_se = float(np.max(probe_se[valid_mask, 0])) if np.any(valid_mask) else 0.0

    # EL-010: Empirical validation against exact LD scores on a check subset
    val_report: Optional[RPValidationReport] = None
    if validate_against_exact_subset and np.any(valid_mask):
        valid_indices = np.flatnonzero(valid_mask)
        sub_n = min(int(validation_subset_size), len(valid_indices))
        sub_idx = valid_indices[np.linspace(0, len(valid_indices) - 1, sub_n, dtype=int)]
        exact_sub = _exact_genomewide_ld_subset(
            x_perp=x_perp,
            valid_mask=valid_mask,
            n_eff=n_eff,
            annot_col=annot[:, 0],
            subset_idx=sub_idx,
            unbiased=unbiased,
        )
        rp_sub = ld_scores[sub_idx, 0]
        err = rp_sub - exact_sub
        mean_bias = float(np.mean(err))
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        max_ae = float(np.max(np.abs(err)))
        denom_exact = float(np.sqrt(np.mean(exact_sub * exact_sub)))
        rel_rmse = float(rmse / max(denom_exact, 1e-12))
        if np.isfinite(rel_rmse) and rel_rmse <= validation_rel_rmse_tol:
            val_status = SketchValidationStatus.ERROR_WITHIN_TOLERANCE
        else:
            val_status = SketchValidationStatus.FAILED
        val_report = RPValidationReport(
            subset_size=sub_n,
            n_total_snps=n_snps,
            mean_bias=mean_bias,
            rmse=rmse,
            mae=mae,
            max_abs_error=max_ae,
            relative_rmse=rel_rmse,
            error_tolerance=float(validation_rel_rmse_tol),
            status=val_status,
        )
    else:
        val_status = SketchValidationStatus.FINITE

    paving_cert = Oai300PavingCertificate(
        n_snps=n_snps,
        n_probes=total_probes_used,
        probe_family=probe_family,
        probe_family_resolved=resolved_family,
        n_replicates=n_replicates,
        se_method=se_method,
        theoretical_eps_rp=theoretical_eps,
        empirical_median_se=med_se,
        empirical_max_se=max_se,
        hs_to_op_paving_ratio=hs_to_op,
        validation_status=val_status,
        validation_report=val_report,
        certified=bool(val_status == SketchValidationStatus.ERROR_WITHIN_TOLERANCE),
    )

    gram_cert = gram_schur_collar_audit(x_perp)
    cheb_cert = chebyshev_ld_spectral_screen(x_perp)

    flags: List[AuditFlag] = []
    if val_status == SketchValidationStatus.FAILED and val_report is not None:
        flags.append(
            AuditFlag(
                code="RP_SKETCH_EXCEEDS_ERROR_TOLERANCE",
                severity="WARNING",
                sheet_id="Oai300-Paving-Audit-A",
                message=(
                    f"RP LD sketch relative RMSE {val_report.relative_rmse:.3f} exceeds tolerance "
                    f"{validation_rel_rmse_tol:.3f}; increase n_probes or use EXACT_WINDOWED."
                ),
                metrics={
                    "relative_rmse": val_report.relative_rmse,
                    "mae": val_report.mae,
                    "tolerance": validation_rel_rmse_tol,
                },
            )
        )
    if resolved_family == "sylvester_hadamard_tiled" and n_replicates < 2:
        flags.append(
            AuditFlag(
                code="TILED_HADAMARD_SINGLE_REPLICATE",
                severity="INFO",
                sheet_id="GRH-v9",
                message=(
                    "Using sylvester_hadamard_tiled with n_replicates=1; use n_replicates>=2 "
                    "for calibrated replicate-variance probe SEs."
                ),
                metrics={"n_snps": n_snps, "n_probes": total_probes_used},
            )
        )
    if not gram_cert.positive_definite:
        flags.append(
            AuditFlag(
                code="GRAM_SCHUR_ILL_CONDITIONED",
                severity="WARNING",
                sheet_id="P2-GramRate-ST",
                message="Local LD collar Gram-Schur margin below zero; ridge stabilization advised.",
                metrics={
                    "min_eigenvalue": gram_cert.min_eigenvalue,
                    "recommended_ridge": gram_cert.recommended_ridge,
                },
            )
        )

    frame_cert: Optional[FramePerturbationCertificate] = None
    if target_genotypes is not None:
        x_tgt, _, _, _ = pc_residualize_genotypes(target_genotypes, n_pcs=n_pcs)
        frame_cert = frame_perturbation_audit(x_perp, x_tgt, weyl_threshold=weyl_threshold)
        if not frame_cert.stable:
            flags.append(
                AuditFlag(
                    code="FRAME_PERTURBATION_EXCEEDED",
                    severity="WARNING",
                    sheet_id="Enter-Frame-Perturb-A",
                    message=(
                        f"Ancestry LD frame perturbation {frame_cert.operator_norm_delta:.4f} "
                        f"(raw={frame_cert.raw_operator_norm_delta:.4f}, scope={frame_cert.scope.value}) "
                        f"exceeds Weyl threshold {weyl_threshold:.4f}."
                    ),
                    metrics={
                        "operator_norm_delta": frame_cert.operator_norm_delta,
                        "raw_operator_norm_delta": frame_cert.raw_operator_norm_delta,
                        "coverage_fraction": frame_cert.coverage_fraction,
                        "weyl_threshold": weyl_threshold,
                    },
                )
            )

    summit_res = SummitLDResult(
        ld_scores=ld_scores,
        probe_se=probe_se,
        n_effective=n_eff,
        n_pcs_removed=k_removed,
        valid_snp_mask=valid_mask,
        paving_cert=paving_cert,
        gram_cert=gram_cert,
        chebyshev_cert=cheb_cert,
        frame_cert=frame_cert,
        computation_mode=LDComputationMode.RANDOM_PROJECTION,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED if paving_cert.certified else EstimateStatus.ESTIMATED_UNSTABLE,
        uncertainty_status=(
            UncertaintyStatus.ESTIMATED if n_replicates >= 2 or resolved_family == "rademacher" else UncertaintyStatus.DEGENERATE
        ),
        reference_validation=(
            ValidationStatus.INTERNAL_TESTED
            if val_status == SketchValidationStatus.ERROR_WITHIN_TOLERANCE
            else ValidationStatus.UNVALIDATED
        ),
        interpretation_scope=InterpretationScope.DESCRIPTIVE,
    )
    return Result(
        value=summit_res,
        stage="stage1_summit_rp_ld",
        schema="enter_ldsc/summit_rp@2",
        flags=tuple(flags),
        certificates={
            "oai300_paving": paving_cert,
            "p2_gram_schur": gram_cert,
            "p1_chebyshev": cheb_cert,
            "frame_perturbation": frame_cert,
        },
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
        evidence=ev,
    )
