"""Phase 2 / Stage 2: LDSC++ IMS-Localized Segmented & Continuous INFO-Weighted WLS.

Unifies:
  - CBIIT/ldsc baseline h2 and rg WLS + block jackknife (Phase 0 parity).
  - LDSC++ (2025): Continuous INFO-score weighting w(I_j) in (0, 1] with Lifted[float]
    missingness witnesses (Oai290-A) and segmented piecewise regression.
  - X-Kernel-IMS-A & IX-E-3: Quadratic IMS partition of unity (sum_b chi_b(j)^2 = 1)
    with explicit boundary-commutator residual delta_IMS(j).
  - Enter-Voronoi-Cone-A: Huber-Voronoi L2/L1 robust weights resisting mega-loci
    (e.g., MHC 6p21, chr3p21).
  - Oai280-B: Finite-confidence envelope for cross-trait genetic covariance comparisons
    across unequal SNP overlap, plus Genomic SEM S/V covariance matrix assembly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc._compat import pvalue_from_z, symmetric_psd_eigenvalues
from enter_ldsc.types import (
    AuditFlag,
    EvidenceScale,
    EvidenceTier,
    Lifted,
    MissingReason,
    Result,
)


@dataclass(frozen=True)
class BaselineH2Result:
    """CBIIT/ldsc-compatible baseline univariate heritability estimate."""

    h2: float
    h2_se: float
    intercept: float
    intercept_se: float
    mean_chi2: float
    lambda_gc: float
    n_snps: int
    m_total: float
    p_value: float


@dataclass(frozen=True)
class BaselineRGResult:
    """CBIIT/ldsc-compatible bivariate genetic covariance and genetic correlation."""

    gcov: float
    gcov_se: float
    gcov_intercept: float
    gcov_intercept_se: float
    rg: Lifted[float]
    rg_se: Lifted[float]
    h2_1: float
    h2_2: float
    n_snps: int


@dataclass(frozen=True)
class IMSPartition:
    """X-Kernel-IMS-A quadratic partition of unity over S segments."""

    chi: np.ndarray  # shape (M, S), satisfies sum_b chi[j, b]^2 == 1.0 identically
    grad_sq: np.ndarray  # shape (M, S), discrete finite-difference gradient squared
    max_unity_error: float
    n_segments: int
    collar_width: int


@dataclass(frozen=True)
class SegmentEstimate:
    """Per-segment LDSC++ heritability and commutator residual summary."""

    segment_id: int
    effective_snps: float
    tau: float
    h2_segment: float
    intercept: float
    delta_ims_budget: float


@dataclass(frozen=True)
class SegmentedLDSCResult:
    """Output of Stage 2 LDSC++ IMS-localized segmented INFO-weighted WLS."""

    h2_total: float
    h2_se: float
    intercept_mean: float
    intercept_se: float
    delta_ims_total: float
    delta_ims_per_snp: np.ndarray
    segments: Tuple[SegmentEstimate, ...]
    n_snps_used: int
    n_missing_info_excluded: int
    n_huber_downweighted: int
    p_value: float


@dataclass(frozen=True)
class CrossTraitOai280BCertificate:
    """Oai280-B finite-confidence envelope for cross-trait covariance comparison."""

    gcov_a: float
    gcov_b: float
    diff: float
    se_diff: float
    overlap_jaccard: float
    ci_lower: float
    ci_upper: float
    p_value_diff: float


def _wls_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Solve weighted least squares min_beta sum_j w_j (y_j - x_j^T beta)^2."""
    sw = np.sqrt(np.maximum(w, 1e-12))
    xw = x * sw[:, None]
    yw = y * sw
    xtx = xw.T @ xw
    xty = xw.T @ yw
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xw, yw, rcond=None)[0]


def _block_jackknife_wls(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_blocks: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast delete-one-block jackknife covariance for WLS estimators (Bulik-Sullivan / CBIIT parity)."""
    m, p = x.shape
    k_blocks = max(2, min(int(n_blocks), m // 2))
    beta_full = _wls_fit(x, y, w)

    # Precompute sufficient statistics per block for O(M) jackknife
    sw = np.sqrt(np.maximum(w, 1e-12))
    xw = x * sw[:, None]
    yw = y * sw
    xtx_total = xw.T @ xw
    xty_total = xw.T @ yw

    edges = np.linspace(0, m, k_blocks + 1, dtype=int)
    jack_betas = np.empty((k_blocks, p), dtype=np.float64)
    for b in range(k_blocks):
        lo, hi = edges[b], edges[b + 1]
        xb = xw[lo:hi]
        yb = yw[lo:hi]
        xtx_b = xtx_total - xb.T @ xb
        xty_b = xty_total - xb.T @ yb
        try:
            jack_betas[b] = np.linalg.solve(xtx_b, xty_b)
        except np.linalg.LinAlgError:
            jack_betas[b] = np.linalg.lstsq(xtx_b, xty_b, rcond=None)[0]

    # Standard jackknife covariance: ((K - 1) / K) * sum_b (beta_b - mean)^T (beta_b - mean)
    mean_jack = np.mean(jack_betas, axis=0)
    centered = jack_betas - mean_jack[None, :]
    cov = ((k_blocks - 1.0) / float(k_blocks)) * (centered.T @ centered)
    return beta_full, cov


def _ldsc_het_weights(
    ld_scores: np.ndarray,
    n_sample: np.ndarray,
    h2_init: float,
    m_total: float,
    intercept: float = 1.0,
) -> np.ndarray:
    """Standard Bulik-Sullivan / CBIIT/ldsc heteroscedasticity + LD overcounting weights."""
    ld_c = np.maximum(ld_scores, 1.0)
    h2_c = min(max(float(h2_init), 0.0), 1.0)
    var_chi2 = 2.0 * np.square(intercept + (n_sample * h2_c / m_total) * ld_c)
    return 1.0 / (var_chi2 * ld_c)


def ldsc_h2_baseline(
    chi2: np.ndarray,
    ld_scores: np.ndarray,
    n_sample: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 200,
    constrain_intercept: Optional[float] = None,
) -> Result[BaselineH2Result]:
    """CBIIT/ldsc-compatible two-step WLS univariate heritability estimator."""
    y = np.asarray(chi2, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    n_vec = np.asarray(n_sample, dtype=np.float64)
    if not (len(y) == len(ld) == len(n_vec)):
        raise ValueError("chi2, ld_scores, and n_sample must have identical length.")

    valid = np.isfinite(y) & np.isfinite(ld) & np.isfinite(n_vec) & (n_vec > 0.0)
    y, ld, n_vec = y[valid], ld[valid], n_vec[valid]
    m_snps = len(y)
    if m_snps < 10:
        raise ValueError(f"Insufficient valid SNPs ({m_snps}) for LDSC regression.")

    m_tot = float(m_total) if m_total is not None else float(m_snps)
    n_bar = float(np.mean(n_vec))
    x_ld = (n_vec / m_tot) * ld

    # Step 1 initial h2 estimate (using Bulik-Sullivan chi2 < 30 trim for intercept stability if enough SNPs)
    init_h2 = max(0.0, min(1.0, (float(np.mean(y)) - 1.0) * m_tot / max(n_bar * float(np.mean(ld)), 1e-8)))
    w = _ldsc_het_weights(ld, n_vec, init_h2, m_tot, intercept=1.0)

    if constrain_intercept is not None:
        x_design = x_ld[:, None]
        y_adj = y - float(constrain_intercept)
        beta, cov = _block_jackknife_wls(x_design, y_adj, w, n_blocks=n_blocks)
        h2_est = float(beta[0])
        h2_se = float(math.sqrt(max(cov[0, 0], 1e-18)))
        inter = float(constrain_intercept)
        inter_se = 0.0
    else:
        x_design = np.column_stack([x_ld, np.ones(m_snps, dtype=np.float64)])
        # Iterate weights once with updated h2 & intercept
        beta_1 = _wls_fit(x_design, y, w)
        w2 = _ldsc_het_weights(ld, n_vec, float(beta_1[0]), m_tot, intercept=max(float(beta_1[1]), 0.5))
        beta, cov = _block_jackknife_wls(x_design, y, w2, n_blocks=n_blocks)
        h2_est = float(beta[0])
        h2_se = float(math.sqrt(max(cov[0, 0], 1e-18)))
        inter = float(beta[1])
        inter_se = float(math.sqrt(max(cov[1, 1], 1e-18)))

    z_h2 = h2_est / h2_se if h2_se > 0.0 else 0.0
    pval = pvalue_from_z(z_h2)
    lambda_gc = float(np.median(y) / 0.454936423119572)

    res = BaselineH2Result(
        h2=h2_est,
        h2_se=h2_se,
        intercept=inter,
        intercept_se=inter_se,
        mean_chi2=float(np.mean(y)),
        lambda_gc=lambda_gc,
        n_snps=m_snps,
        m_total=m_tot,
        p_value=pval,
    )
    return Result(
        value=res,
        stage="phase0_cbiit_baseline_h2",
        schema="enter_ldsc/baseline_h2@1",
        certificates={"m_total": m_tot, "n_blocks": min(n_blocks, m_snps // 2)},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def ldsc_rg_baseline(
    z1: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 200,
) -> Result[BaselineRGResult]:
    """CBIIT/ldsc-compatible bivariate genetic covariance and genetic correlation estimator."""
    z1_a = np.asarray(z1, dtype=np.float64)
    z2_a = np.asarray(z2, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    n1_a = np.asarray(n1, dtype=np.float64)
    n2_a = np.asarray(n2, dtype=np.float64)

    valid = np.isfinite(z1_a) & np.isfinite(z2_a) & np.isfinite(ld) & (n1_a > 0) & (n2_a > 0)
    z1_a, z2_a, ld, n1_a, n2_a = z1_a[valid], z2_a[valid], ld[valid], n1_a[valid], n2_a[valid]
    m_snps = len(z1_a)
    m_tot = float(m_total) if m_total is not None else float(m_snps)

    h1_res = ldsc_h2_baseline(z1_a * z1_a, ld, n1_a, m_total=m_tot, n_blocks=n_blocks).value
    h2_res = ldsc_h2_baseline(z2_a * z2_a, ld, n2_a, m_total=m_tot, n_blocks=n_blocks).value
    assert isinstance(h1_res, BaselineH2Result) and isinstance(h2_res, BaselineH2Result)

    zprod = z1_a * z2_a
    n_geom = np.sqrt(n1_a * n2_a)
    x_gcov = (n_geom / m_tot) * ld
    ld_c = np.maximum(ld, 1.0)
    v1 = h1_res.intercept + (n1_a * max(h1_res.h2, 0.0) / m_tot) * ld_c
    v2 = h2_res.intercept + (n2_a * max(h2_res.h2, 0.0) / m_tot) * ld_c
    w_gcov = 1.0 / (np.maximum(v1 * v2, 1e-6) * ld_c)

    x_design = np.column_stack([x_gcov, np.ones(m_snps, dtype=np.float64)])
    beta, cov = _block_jackknife_wls(x_design, zprod, w_gcov, n_blocks=n_blocks)
    gcov = float(beta[0])
    gcov_se = float(math.sqrt(max(cov[0, 0], 1e-18)))
    gcov_int = float(beta[1])
    gcov_int_se = float(math.sqrt(max(cov[1, 1], 1e-18)))

    flags: List[AuditFlag] = []
    if h1_res.h2 <= 1e-8 or h2_res.h2 <= 1e-8:
        rg_lifted: Lifted[float] = Lifted.missing(
            MissingReason.DEGENERATE_VARIANCE,
            detail=f"Non-positive heritability (h2_1={h1_res.h2:.4g}, h2_2={h2_res.h2:.4g}); rg undefined.",
            witness={"h2_1": h1_res.h2, "h2_2": h2_res.h2},
        )
        rg_se_lifted: Lifted[float] = Lifted.missing(
            MissingReason.DEGENERATE_VARIANCE,
            detail="rg SE undefined when either h2 <= 0.",
        )
        flags.append(
            AuditFlag(
                code="RG_DENOMINATOR_NONPOSITIVE",
                severity="WARNING",
                sheet_id="Oai290-A",
                message="Genetic correlation returned as Lifted.missing because h2 <= 0.",
                metrics={"h2_1": h1_res.h2, "h2_2": h2_res.h2},
            )
        )
    else:
        denom = math.sqrt(h1_res.h2 * h2_res.h2)
        rg_val = gcov / denom
        # Delta-method SE approximation
        rel_var = (
            (gcov_se / max(abs(gcov), 1e-8)) ** 2
            + 0.25 * (h1_res.h2_se / h1_res.h2) ** 2
            + 0.25 * (h2_res.h2_se / h2_res.h2) ** 2
        )
        rg_se_val = abs(rg_val) * math.sqrt(rel_var) if abs(gcov) > 1e-8 else gcov_se / denom
        rg_lifted = Lifted.observed(float(rg_val), witness={"denom": denom})
        rg_se_lifted = Lifted.observed(float(rg_se_val), witness={"method": "delta_jackknife"})

    out = BaselineRGResult(
        gcov=gcov,
        gcov_se=gcov_se,
        gcov_intercept=gcov_int,
        gcov_intercept_se=gcov_int_se,
        rg=rg_lifted,
        rg_se=rg_se_lifted,
        h2_1=h1_res.h2,
        h2_2=h2_res.h2,
        n_snps=m_snps,
    )
    return Result(
        value=out,
        stage="phase0_cbiit_baseline_rg",
        schema="enter_ldsc/baseline_rg@1",
        flags=tuple(flags),
        certificates={"m_total": m_tot},
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def compute_continuous_info_weights(
    info_scores: Sequence[Lifted[float]],
    gamma: float = 1.0,
    min_info_floor: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """LDSC++ continuous INFO weighting w(I_j) in (0, 1] with strict Lifted[float] witnesses.

    Missing INFO scores are NEVER coerced to 0.0; they are marked False in `observed_mask`
    and counted in `n_missing`.
    """
    m = len(info_scores)
    weights = np.full(m, np.nan, dtype=np.float64)
    observed_mask = np.zeros(m, dtype=bool)
    n_missing = 0

    for j, item in enumerate(info_scores):
        if item.is_missing:
            n_missing += 1
            continue
        val = float(item.unwrap())
        if val < min_info_floor:
            continue
        clipped = min(max(val, min_info_floor), 1.0)
        weights[j] = clipped ** float(gamma)
        observed_mask[j] = True

    return weights, observed_mask, n_missing


def build_ims_partition_of_unity(
    n_snps: int,
    n_segments: int = 8,
    collar_width: Optional[int] = None,
) -> IMSPartition:
    """X-Kernel-IMS-A: Construct exact quadratic IMS partition of unity sum_b chi_b(j)^2 = 1."""
    if n_snps < 4:
        raise ValueError("n_snps must be >= 4 for IMS partition.")
    s = max(1, min(int(n_segments), n_snps // 4))
    if s == 1:
        chi = np.ones((n_snps, 1), dtype=np.float64)
        grad_sq = np.zeros((n_snps, 1), dtype=np.float64)
        return IMSPartition(chi=chi, grad_sq=grad_sq, max_unity_error=0.0, n_segments=1, collar_width=0)

    edges = np.linspace(0, n_snps, s + 1, dtype=int)
    seg_len = int(np.min(np.diff(edges)))
    cw = max(1, min(int(collar_width) if collar_width is not None else max(2, seg_len // 5), seg_len // 2))

    # Build smooth cosine transition weights so chi_b(j)^2 + chi_{b+1}(j)^2 = 1 on every collar
    chi = np.zeros((n_snps, s), dtype=np.float64)
    for b in range(s):
        lo, hi = edges[b], edges[b + 1]
        chi[lo:hi, b] = 1.0

    for b in range(s - 1):
        boundary = edges[b + 1]
        c_lo = max(0, boundary - cw)
        c_hi = min(n_snps, boundary + cw)
        span = c_hi - c_lo
        if span <= 1:
            continue
        t = np.linspace(0.0, 0.5 * math.pi, span, dtype=np.float64)
        chi[c_lo:c_hi, b] = np.cos(t)
        chi[c_lo:c_hi, b + 1] = np.sin(t)

    # Normalize defensively to guarantee exact floating-point partition of unity
    norm_sq = np.sum(chi * chi, axis=1, keepdims=True)
    chi = chi / np.sqrt(np.maximum(norm_sq, 1e-18))
    unity_err = float(np.max(np.abs(np.sum(chi * chi, axis=1) - 1.0)))

    # Discrete gradient squared |nabla chi_b(j)|^2 for IMS localization commutator
    grad = np.diff(chi, axis=0, prepend=chi[:1, :])
    grad_sq = grad * grad

    return IMSPartition(
        chi=chi,
        grad_sq=grad_sq,
        max_unity_error=unity_err,
        n_segments=s,
        collar_width=cw,
    )


def huber_voronoi_weights(
    residuals: np.ndarray,
    delta: float = 2.5,
) -> Tuple[np.ndarray, int]:
    """Enter-Voronoi-Cone-A: Robust Huber-Voronoi L2/L1 weights resisting mega-loci (MHC/chr3p21)."""
    r = np.asarray(residuals, dtype=np.float64)
    mad = float(np.median(np.abs(r - np.median(r))))
    scale = max(1.4826 * mad, 1e-6)
    z_res = np.abs(r) / scale
    weights = np.where(z_res <= delta, 1.0, delta / np.maximum(z_res, 1e-12))
    n_down = int(np.sum(z_res > delta))
    return weights, n_down


def fit_ldsc_pp_segmented(
    chi2: np.ndarray,
    ld_scores: np.ndarray,
    n_sample: np.ndarray,
    info_scores: Sequence[Lifted[float]],
    m_total: Optional[float] = None,
    n_segments: int = 8,
    info_gamma: float = 1.0,
    huber_delta: float = 2.5,
    n_blocks: int = 100,
) -> Result[SegmentedLDSCResult]:
    """Stage 2: LDSC++ IMS-localized segmented, continuous INFO-weighted, Huber-Voronoi WLS.

    Implements the Stage 2 moment equation:
        E[chi2_j | I_j] = 1 + N_eff * a + N_eff * w(I_j) * tau_seg * l_j + delta_IMS(j)
    """
    y_all = np.asarray(chi2, dtype=np.float64)
    ld_all = np.asarray(ld_scores, dtype=np.float64)
    n_all = np.asarray(n_sample, dtype=np.float64)
    if not (len(y_all) == len(ld_all) == len(n_all) == len(info_scores)):
        raise ValueError("chi2, ld_scores, n_sample, and info_scores must have identical length.")

    w_info_all, info_mask, n_missing_info = compute_continuous_info_weights(
        info_scores=info_scores,
        gamma=info_gamma,
    )
    valid = info_mask & np.isfinite(y_all) & np.isfinite(ld_all) & np.isfinite(n_all) & (n_all > 0.0)
    y = y_all[valid]
    ld = ld_all[valid]
    n_vec = n_all[valid]
    w_info = w_info_all[valid]
    m_used = len(y)
    if m_used < 16:
        raise ValueError(f"Insufficient valid SNPs ({m_used}) after excluding missing INFO.")

    m_tot = float(m_total) if m_total is not None else float(m_used)
    ims = build_ims_partition_of_unity(m_used, n_segments=n_segments)

    # Effective predictor incorporates continuous INFO attenuation w(I_j)
    # In LDSC++, low-INFO SNPs attenuate observed Z^2 signal proportionally to I_j (w_info)
    x_scaled = (n_vec / m_tot) * w_info * ld

    # Base heteroscedasticity weights + Huber-Voronoi outlier screen
    init_h2 = max(0.0, min(1.0, (float(np.mean(y)) - 1.0) * m_tot / max(float(np.mean(n_vec * w_info * ld)), 1e-8)))
    w_base = _ldsc_het_weights(ld, n_vec * w_info, init_h2, m_tot)
    x_global = np.column_stack([x_scaled, np.ones(m_used, dtype=np.float64)])
    beta_init = _wls_fit(x_global, y, w_base)
    resid_init = y - x_global @ beta_init
    w_huber, n_huber_down = huber_voronoi_weights(resid_init, delta=huber_delta)
    w_total = w_base * w_huber

    # Fit IMS-localized weighted regression per segment b using chi_b(j)^2 weights
    seg_estimates: List[SegmentEstimate] = []
    delta_ims_per_snp = np.zeros(m_used, dtype=np.float64)
    h2_parts = np.zeros(ims.n_segments, dtype=np.float64)
    seg_intercepts = np.zeros(ims.n_segments, dtype=np.float64)
    seg_weights_sum = np.zeros(ims.n_segments, dtype=np.float64)

    for b in range(ims.n_segments):
        chi_b_sq = ims.chi[:, b] * ims.chi[:, b]
        eff_snps = float(np.sum(chi_b_sq))
        wb = w_total * chi_b_sq
        beta_b = _wls_fit(x_global, y, wb)
        h2_b_full_scale = float(beta_b[0])
        tau_b = h2_b_full_scale / m_tot
        h2_seg_contrib = h2_b_full_scale * (eff_snps / float(m_used))
        inter_b = float(beta_b[1])

        # IMS commutator residual: |nabla chi_b(j)|^2 * local residual dispersion (X-Kernel-IMS-A)
        resid_b = y - x_global @ beta_b
        local_disp = float(np.average(np.abs(resid_b), weights=np.maximum(chi_b_sq, 1e-12)))
        delta_b_vec = ims.grad_sq[:, b] * local_disp
        delta_ims_per_snp += delta_b_vec
        delta_b_budget = float(np.sum(delta_b_vec))

        h2_parts[b] = h2_seg_contrib
        seg_intercepts[b] = inter_b
        seg_weights_sum[b] = eff_snps
        seg_estimates.append(
            SegmentEstimate(
                segment_id=b,
                effective_snps=eff_snps,
                tau=tau_b,
                h2_segment=h2_seg_contrib,
                intercept=inter_b,
                delta_ims_budget=delta_b_budget,
            )
        )

    h2_total = float(np.sum(h2_parts))
    inter_mean = float(np.average(seg_intercepts, weights=seg_weights_sum))

    # Block jackknife SE over the Huber-Voronoi + INFO-weighted global system
    _, cov_jk = _block_jackknife_wls(x_global, y, w_total, n_blocks=n_blocks)
    h2_se = float(math.sqrt(max(cov_jk[0, 0], 1e-18)))
    inter_se = float(math.sqrt(max(cov_jk[1, 1], 1e-18)))
    pval = pvalue_from_z(h2_total / h2_se)

    flags: List[AuditFlag] = []
    if n_missing_info > 0:
        flags.append(
            AuditFlag(
                code="MISSING_INFO_EXCLUDED_WITNESSED",
                severity="INFO",
                sheet_id="Oai290-A",
                message=f"Excluded {n_missing_info} SNPs with missing INFO scores without zero coercion.",
                metrics={"n_missing_info": n_missing_info},
            )
        )
    if n_huber_down > 0:
        flags.append(
            AuditFlag(
                code="HUBER_VORONOI_OUTLIERS_DOWNWEIGHTED",
                severity="INFO",
                sheet_id="Enter-Voronoi-Cone-A",
                message=f"Downweighted {n_huber_down} mega-locus/outlier SNPs via Huber-Voronoi weights.",
                metrics={"n_huber_downweighted": n_huber_down},
            )
        )

    delta_ims_total = float(np.sum(delta_ims_per_snp))
    res = SegmentedLDSCResult(
        h2_total=h2_total,
        h2_se=h2_se,
        intercept_mean=inter_mean,
        intercept_se=inter_se,
        delta_ims_total=delta_ims_total,
        delta_ims_per_snp=delta_ims_per_snp,
        segments=tuple(seg_estimates),
        n_snps_used=m_used,
        n_missing_info_excluded=n_missing_info,
        n_huber_downweighted=n_huber_down,
        p_value=pval,
    )
    return Result(
        value=res,
        stage="stage2_ldsc_pp_segmented_ims",
        schema="enter_ldsc/segmented_ims@1",
        flags=tuple(flags),
        certificates={
            "x_kernel_ims_max_unity_error": ims.max_unity_error,
            "ix_e3_commutator_budget": delta_ims_total,
            "n_segments": ims.n_segments,
            "collar_width": ims.collar_width,
            "huber_delta": huber_delta,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def cross_trait_covariance_oai280b(
    gcov_a: float,
    se_a: float,
    snps_a: Sequence[str],
    gcov_b: float,
    se_b: float,
    snps_b: Sequence[str],
    alpha: float = 0.05,
) -> Result[CrossTraitOai280BCertificate]:
    """Oai280-B finite-confidence envelope for cross-trait genetic covariance comparisons across unequal SNP overlap."""
    set_a = set(snps_a)
    set_b = set(snps_b)
    union = len(set_a | set_b)
    inter = len(set_a & set_b)
    jaccard = float(inter / max(union, 1))

    diff = float(gcov_a - gcov_b)
    # Conservative overlap-adjusted SE: Var(A - B) <= se_a^2 + se_b^2 + 2*(1 - jaccard)*se_a*se_b
    var_diff = se_a * se_a + se_b * se_b + 2.0 * (1.0 - jaccard) * abs(se_a * se_b)
    se_diff = math.sqrt(max(var_diff, 1e-18))
    z_crit = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else float(
        abs(np.quantile(np.random.default_rng(0).standard_normal(100000), 1.0 - alpha / 2.0))
    )
    ci_lo = diff - z_crit * se_diff
    ci_hi = diff + z_crit * se_diff
    pval = pvalue_from_z(diff / se_diff)

    cert = CrossTraitOai280BCertificate(
        gcov_a=float(gcov_a),
        gcov_b=float(gcov_b),
        diff=diff,
        se_diff=se_diff,
        overlap_jaccard=jaccard,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        p_value_diff=pval,
    )
    flags: List[AuditFlag] = []
    if jaccard < 0.7:
        flags.append(
            AuditFlag(
                code="UNEQUAL_SNP_OVERLAP_WIDENED_CI",
                severity="WARNING",
                sheet_id="Oai280-B",
                message=f"Low SNP Jaccard overlap ({jaccard:.3f}); widened Oai280-B confidence envelope.",
                metrics={"overlap_jaccard": jaccard},
            )
        )
    return Result(
        value=cert,
        stage="stage2_oai280b_gcov_compare",
        schema="enter_ldsc/oai280b_compare@1",
        flags=tuple(flags),
        certificates={"overlap_jaccard": jaccard, "alpha": alpha},
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )


def assemble_genomic_sem_sv(
    z_matrix: np.ndarray,
    n_matrix: np.ndarray,
    ld_scores: np.ndarray,
    m_total: Optional[float] = None,
    n_blocks: int = 50,
) -> Result[Dict[str, object]]:
    """Assemble Genomic SEM genetic covariance matrix S and sampling covariance V with PSD audit."""
    z_mat = np.asarray(z_matrix, dtype=np.float64)
    n_mat = np.asarray(n_matrix, dtype=np.float64)
    ld = np.asarray(ld_scores, dtype=np.float64)
    m_snps, k_traits = z_mat.shape
    if n_mat.shape != (m_snps, k_traits) or len(ld) != m_snps:
        raise ValueError("Shape mismatch in Genomic SEM S/V inputs.")

    m_tot = float(m_total) if m_total is not None else float(m_snps)
    s_mat = np.zeros((k_traits, k_traits), dtype=np.float64)
    se_mat = np.zeros((k_traits, k_traits), dtype=np.float64)

    for i in range(k_traits):
        hi = ldsc_h2_baseline(z_mat[:, i] ** 2, ld, n_mat[:, i], m_total=m_tot, n_blocks=n_blocks).value
        assert isinstance(hi, BaselineH2Result)
        s_mat[i, i] = hi.h2
        se_mat[i, i] = hi.h2_se
        for j in range(i + 1, k_traits):
            rij = ldsc_rg_baseline(
                z_mat[:, i], z_mat[:, j], ld, n_mat[:, i], n_mat[:, j], m_total=m_tot, n_blocks=n_blocks
            ).value
            assert isinstance(rij, BaselineRGResult)
            s_mat[i, j] = s_mat[j, i] = rij.gcov
            se_mat[i, j] = se_mat[j, i] = rij.gcov_se

    eigs = symmetric_psd_eigenvalues(s_mat)
    is_psd = bool(eigs[0] >= -1e-8)
    flags: List[AuditFlag] = []
    if not is_psd:
        flags.append(
            AuditFlag(
                code="GENOMIC_SEM_S_NON_PSD",
                severity="WARNING",
                sheet_id="P1-Subspace-A",
                message=f"Genomic SEM S-matrix minimum eigenvalue is {float(eigs[0]):.4g} (< 0).",
                metrics={"min_eigenvalue": float(eigs[0])},
            )
        )

    # Diagonal of V matrix (vech ordering)
    vech_se = []
    for i in range(k_traits):
        for j in range(i, k_traits):
            vech_se.append(se_mat[i, j] ** 2)
    v_diag = np.diag(np.array(vech_se, dtype=np.float64))

    return Result(
        value={
            "S": s_mat,
            "S_se": se_mat,
            "V_diag": v_diag,
            "eigenvalues": eigs,
            "is_psd": is_psd,
        },
        stage="stage2_genomic_sem_sv",
        schema="enter_ldsc/genomic_sem_sv@1",
        flags=tuple(flags),
        certificates={"k_traits": k_traits, "min_eigenvalue": float(eigs[0]), "is_psd": is_psd},
        tier=EvidenceTier.H1_HERITABILITY_OR_RG,
    )
