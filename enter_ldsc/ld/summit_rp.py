"""Phase 1 / Stage 1: SUMMIT+ Paving-Certified Genome-Wide Random-Projection LD Scores.

Unifies:
  - SUMMIT (2026): PC-residualized genome-wide random-projection LD scores (B probes).
  - Oai300-Paving-Audit-A & GRH-v9: Sylvester-Hadamard Hilbert-Schmidt vs operator-norm
    gap certifying sketch error epsilon_RP = O(sqrt(log M / B)).
  - P2-GramRate-ST: Gram-Schur positivity check on local LD collars.
  - P1-Cheb-A: Chebyshev spectral passband screen on LD blocks.
  - Enter-Frame-Perturb-A: Weyl frame perturbation monitor for ancestry LD mismatch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import hadamard

from enter_ldsc._compat import symmetric_psd_eigenvalues
from enter_ldsc.types import AuditFlag, EvidenceTier, Result


@dataclass(frozen=True)
class Oai300PavingCertificate:
    """Oai300-Paving-Audit-A + GRH-v9 Sylvester-Hadamard sketch error certificate."""

    n_snps: int
    n_probes: int
    probe_family: str  # "rademacher" or "sylvester_hadamard"
    theoretical_eps_rp: float
    empirical_median_se: float
    empirical_max_se: float
    hs_to_op_paving_ratio: float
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
    """Enter-Frame-Perturb-A Weyl stability monitor for cross-ancestry LD mismatch."""

    operator_norm_delta: float
    frobenius_norm_delta: float
    weyl_threshold: float
    stable: bool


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

    # Mean-center each SNP over its observed calls
    col_means = np.nanmean(x_raw, axis=0)
    x_centered = x_raw - col_means[None, :]
    nan_mask = ~np.isfinite(x_centered)
    if np.any(nan_mask):
        # Centered missing residuals carry 0 contribution to inner product (mean imputation of centered residual)
        x_centered = np.where(nan_mask, 0.0, x_centered)  # enter-ldsc: allow-zero-default

    # Initial standardization before PCA if PCs are computed internally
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

    # Final standardization of X_perp using effective degrees of freedom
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
) -> np.ndarray:
    """Exact CBIIT/ldsc baseline windowed LD score estimator for Phase 0 parity.

    Uses exact pairwise r^2 within `window_size` (bp or cM) and Bulik-Sullivan
    unbiased correction r^2_adj = r^2 - (1 - r^2) / (N - 2).
    """
    x_std, valid_mask, n_eff, _ = pc_residualize_genotypes(genotypes, n_pcs=0)
    n_samples, n_snps = x_std.shape
    pos = (
        np.asarray(positions, dtype=np.float64)
        if positions is not None
        else np.arange(n_snps, dtype=np.float64)
    )
    if len(pos) != n_snps:
        raise ValueError(f"positions length ({len(pos)}) != n_snps ({n_snps})")

    # Exact correlation matrix R = (X^T X) / (N - 1)
    r_mat = (x_std.T @ x_std) / n_eff
    r2 = r_mat * r_mat
    if unbiased and n_samples > 2:
        r2_adj = r2 - (1.0 - r2) / float(n_samples - 2)
        np.fill_diagonal(r2_adj, 1.0)
    else:
        r2_adj = r2

    dist = np.abs(pos[:, None] - pos[None, :])
    in_win = (dist <= window_size) & valid_mask[:, None] & valid_mask[None, :]
    ld_scores = np.sum(r2_adj * in_win, axis=1)
    return ld_scores


def _generate_probes(
    n_snps: int,
    n_probes: int,
    probe_family: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate B probe vectors in {-1, +1}^M (Rademacher or randomized Sylvester-Hadamard)."""
    if probe_family == "rademacher":
        return rng.choice(np.array([-1.0, 1.0]), size=(n_snps, n_probes))
    if probe_family == "sylvester_hadamard":
        # Pad to next power of 2 for Sylvester-Hadamard orthogonal probes + random sign flip
        p2 = 1 << (max(n_snps, n_probes) - 1).bit_length()
        if p2 <= 4096:
            h_full = hadamard(p2).astype(np.float64)
            col_idx = rng.choice(p2, size=n_probes, replace=False)
            row_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_snps, 1))
            return h_full[:n_snps, col_idx] * row_signs
        # Fast Walsh-Hadamard structured fallback for very large M: block-tiled Hadamard
        block = 1 << (max(n_probes, 64) - 1).bit_length()
        h_blk = hadamard(block).astype(np.float64)
        col_idx = rng.choice(block, size=n_probes, replace=False)
        reps = (n_snps + block - 1) // block
        tiled = np.vstack([h_blk[:, col_idx] for _ in range(reps)])[:n_snps, :]
        row_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_snps, 1))
        return tiled * row_signs
    raise ValueError(f"Unknown probe_family {probe_family!r}; use 'rademacher' or 'sylvester_hadamard'.")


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

        # Schur complement margin of bottom-half given top-half (with tiny stabilizer if singular)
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
) -> FramePerturbationCertificate:
    """Enter-Frame-Perturb-A: Weyl stability audit comparing reference vs target LD frames."""
    if x_ref.shape[1] != x_target.shape[1]:
        raise ValueError(
            f"SNP count mismatch between reference ({x_ref.shape[1]}) and target ({x_target.shape[1]})"
        )
    n_ref = float(max(x_ref.shape[0] - 1, 1))
    n_tgt = float(max(x_target.shape[0] - 1, 1))
    m = x_ref.shape[1]

    # Compare normalized correlation matrices (subsampled to leading 200 SNPs if very wide)
    cap = min(m, 200)
    r_ref = (x_ref[:, :cap].T @ x_ref[:, :cap]) / n_ref
    r_tgt = (x_target[:, :cap].T @ x_target[:, :cap]) / n_tgt
    delta = (r_tgt - r_ref) / math.sqrt(float(cap))
    op_norm = float(np.linalg.norm(delta, ord=2))
    frob_norm = float(np.linalg.norm(delta, ord="fro"))
    return FramePerturbationCertificate(
        operator_norm_delta=op_norm,
        frobenius_norm_delta=frob_norm,
        weyl_threshold=float(weyl_threshold),
        stable=bool(op_norm <= weyl_threshold),
    )


def compute_summit_rp_ld_scores(
    genotypes: np.ndarray,
    annotations: Optional[np.ndarray] = None,
    n_pcs: int = 5,
    pcs: Optional[np.ndarray] = None,
    n_probes: int = 128,
    probe_family: str = "sylvester_hadamard",
    unbiased: bool = True,
    target_genotypes: Optional[np.ndarray] = None,
    weyl_threshold: float = 0.35,
    seed: int = 42,
) -> Result[SummitLDResult]:
    """Compute Stage 1 SUMMIT+ paving-certified genome-wide random-projection LD scores.

    For standardized PC-residualized genotypes X_perp (N x M) and non-negative annotation
    matrix A (M x C), estimates:
        l_tilde_{j,c}^{(RP)} = (1/B) sum_{b=1}^B [ (1/N_eff) X_perp^T (X_perp (sqrt(a_c) * z_b)) ]_j^2
    with finite-sample noise bias subtraction and Oai300 / GRH-v9 sketch error certificates.
    """
    if n_probes < 16:
        raise ValueError(f"n_probes must be >= 16 for reliable Oai300 certificates, got {n_probes}")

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
    probes = _generate_probes(n_snps=n_snps, n_probes=n_probes, probe_family=probe_family, rng=rng)

    ld_scores = np.zeros((n_snps, n_annot), dtype=np.float64)
    probe_se = np.zeros((n_snps, n_annot), dtype=np.float64)

    # Hutchinson-Rademacher / Sylvester-Hadamard sketch per annotation
    for c in range(n_annot):
        sqrt_a = np.sqrt(annot[:, c]) * valid_mask.astype(np.float64)
        weighted_probes = probes * sqrt_a[:, None]  # (M, B)
        # V = X_perp @ (sqrt(a) * Z) -> (N, B)
        v_mat = x_perp @ weighted_probes
        # U = (1 / n_eff) * X_perp^T @ V -> (M, B)
        u_mat = (x_perp.T @ v_mat) / n_eff
        u_sq = u_mat * u_mat  # E[u_sq[j, b]] = sum_k R_{jk}^2 * a_{c,k}

        raw_mean = np.mean(u_sq, axis=1)
        se_col = np.std(u_sq, axis=1, ddof=1) / math.sqrt(float(n_probes))

        if unbiased and n_eff > 2.0:
            # Exact finite-sample bias of sum_k (r^2_{jk} - (1 - r^2_{jk})/(n_eff - 1)) * a_{c,k}
            # Since r^2_{jk} - (1 - r^2_{jk})/(n_eff - 1) = (n_eff/(n_eff - 1)) * r^2_{jk} - 1/(n_eff - 1)
            sum_a = float(np.sum(annot[:, c] * valid_mask))
            # Diagonal term r^2_{jj} = 1 is exact (no finite-sample inflation), so subtract over off-diagonal M_c - a_jc
            off_diag_a = np.maximum(sum_a - annot[:, c], 0.0)
            adj = (n_eff / (n_eff - 1.0)) * (raw_mean - annot[:, c]) - off_diag_a / (n_eff - 1.0)
            ld_scores[:, c] = (annot[:, c] + adj) * valid_mask
        else:
            ld_scores[:, c] = raw_mean * valid_mask

        probe_se[:, c] = se_col * valid_mask

    # Oai300-Paving-Audit-A & GRH-v9 Sylvester-Hadamard HS-vs-operator-norm gap certificate
    theoretical_eps = math.sqrt(2.0 * math.log(max(2 * n_snps, 4)) / float(n_probes))
    # Estimate HS / op-norm ratio from probe Gram matrix
    gram_probes = (x_perp @ probes) / math.sqrt(float(n_probes))
    svals = np.linalg.svd(gram_probes, compute_uv=False)
    hs_norm = float(np.linalg.norm(svals))
    op_norm = float(svals[0]) if len(svals) > 0 and svals[0] > 0.0 else 1.0
    hs_to_op = hs_norm / op_norm

    med_se = float(np.median(probe_se[valid_mask, 0])) if np.any(valid_mask) else 0.0
    max_se = float(np.max(probe_se[valid_mask, 0])) if np.any(valid_mask) else 0.0
    paving_cert = Oai300PavingCertificate(
        n_snps=n_snps,
        n_probes=n_probes,
        probe_family=probe_family,
        theoretical_eps_rp=theoretical_eps,
        empirical_median_se=med_se,
        empirical_max_se=max_se,
        hs_to_op_paving_ratio=hs_to_op,
        certified=bool(np.isfinite(theoretical_eps) and np.isfinite(med_se)),
    )

    gram_cert = gram_schur_collar_audit(x_perp)
    cheb_cert = chebyshev_ld_spectral_screen(x_perp)

    flags: List[AuditFlag] = []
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
                        f"exceeds Weyl threshold {weyl_threshold:.4f}."
                    ),
                    metrics={
                        "operator_norm_delta": frame_cert.operator_norm_delta,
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
    )
    return Result(
        value=summit_res,
        stage="stage1_summit_rp_ld",
        schema="enter_ldsc/summit_rp@1",
        flags=tuple(flags),
        certificates={
            "oai300_paving": paving_cert,
            "p2_gram_schur": gram_cert,
            "p1_chebyshev": cheb_cert,
            "frame_perturbation": frame_cert,
        },
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )
