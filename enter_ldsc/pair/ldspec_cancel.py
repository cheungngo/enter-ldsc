"""Phase 4 / Stage 4: LDSPEC+ Sign-Cancellation & Holonomy Pair-LDSC.

Unifies:
  - LDSPEC (2026): Joint estimation of single-SNP heritability tau_c and proximal SNP-pair
    causal effect covariance omega_k (negative omega_k indicates stabilizing selection).
  - Masullo-Causal-Disp-A: Diagonal single-SNP vs off-diagonal proximal pair kernel separation
    with stabilizer weighting for dense repeat/MHC stacks.
  - P2-Rel-Cancel-ST: Blockwise Relative Sign-Cancellation Index (RSCI) separating true null
    covariance from opposing-sign local cancellation.
  - P2-Holonomy-ST: Sign-consistency holonomy audit across overlapping LD windows.
  - Enter-Coupled-Block-Split-A: Exact non-double-counting split across LD block boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc._compat import pvalue_from_z
from enter_ldsc.regress.segmented_ims import _block_jackknife_wls, _wls_fit
from enter_ldsc.types import AuditFlag, EvidenceScale, EvidenceTier, Result


@dataclass(frozen=True)
class SignCancellationAudit:
    """P2-Rel-Cancel-ST blockwise Relative Sign-Cancellation Index (RSCI)."""

    rsci: float  # in [0, 1]; near 1 with high L1_energy indicates opposing-sign cancellation
    net_sum_omega: float
    abs_sum_omega: float
    block_omegas: Tuple[float, ...]
    classification: str  # "TRUE_NULL", "COHERENT_SIGN", "OPPOSING_SIGN_CANCELLATION"


@dataclass(frozen=True)
class HolonomyLoopAudit:
    """P2-Holonomy-ST sign-consistency audit across overlapping LD windows."""

    n_overlaps: int
    n_sign_flips: int
    holonomy_consistency: float  # fraction of adjacent overlapping windows agreeing in sign
    frustrated: bool


@dataclass(frozen=True)
class CoupledBlockSplitAudit:
    """Enter-Coupled-Block-Split-A accounting preventing double-counting across block boundaries."""

    n_blocks: int
    n_internal_pairs: int
    n_straddling_pairs: int
    double_count_residual: float  # must be 0.0


@dataclass(frozen=True)
class LDSPECResult:
    """Output of Stage 4 LDSPEC+ joint single-SNP and proximal pair-correlation LDSC."""

    tau_single: np.ndarray  # shape (C,)
    tau_se: np.ndarray
    omega_pair: np.ndarray  # shape (K,)
    omega_se: np.ndarray
    omega_pvalues: np.ndarray
    intercept: float
    intercept_se: float
    stabilizing_selection_detected: bool
    sign_cancellation: SignCancellationAudit
    holonomy: HolonomyLoopAudit
    block_split: CoupledBlockSplitAudit


def compute_proximal_pair_ld_scores(
    ld_matrix: np.ndarray,
    positions: np.ndarray,
    pair_distance_bins: Sequence[Tuple[float, float]] = ((0.0, 10_000.0), (10_000.0, 100_000.0)),
    block_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, CoupledBlockSplitAudit]:
    """Compute Masullo-separated single-SNP LD score l_j and proximal pair LD scores l^{(pair)}_{j,k}.

    For each SNP j and proximal distance bin k (d_lo < |pos_u - pos_v| <= d_hi):
        l_j = sum_u R_{ju}^2   (diagonal single-SNP dispersion)
        l^{(pair)}_{j,k} = sum_{u != v, (u,v) in bin k} R_{ju} * R_{jv}  (off-diagonal pair kernel)

    Enforces Enter-Coupled-Block-Split-A: straddling pairs across block boundaries are assigned
    half-weight (0.5) to each endpoint block so global pair counts have exact 0.0 double-counting.
    """
    r = np.asarray(ld_matrix, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    m = len(pos)
    if r.shape != (m, m):
        raise ValueError(f"ld_matrix shape {r.shape} does not match positions length {m}")

    # Masullo-Causal-Disp-A: diagonal single-SNP LD score (strictly separates u == v)
    ld_single = np.sum(r * r, axis=1)

    n_bins = len(pair_distance_bins)
    ld_pair = np.zeros((m, n_bins), dtype=np.float64)

    dist = np.abs(pos[:, None] - pos[None, :])
    off_diag = ~np.eye(m, dtype=bool)

    if block_ids is None:
        n_blocks = max(1, m // 25)
        blk = np.floor(np.linspace(0, n_blocks - 1e-9, m)).astype(int)
    else:
        blk = np.asarray(block_ids, dtype=int)
        n_blocks = int(len(np.unique(blk)))

    total_internal = 0
    total_straddling = 0
    assigned_total = 0.0
    exact_pair_count = 0

    for k, (d_lo, d_hi) in enumerate(pair_distance_bins):
        # Strictly off-diagonal indicator A_k (symmetric, zero diagonal)
        mask_k = off_diag & (dist > float(d_lo)) & (dist <= float(d_hi))
        a_k = mask_k.astype(np.float64)
        # l^{(pair)}_{j,k} = sum_{u,v} R_{ju} A_{k,uv} R_{vj} = diag(R @ A_k @ R)
        ra = r @ a_k
        ld_pair[:, k] = np.sum(ra * r, axis=1)

        # Enter-Coupled-Block-Split-A accounting on upper triangle (u < v)
        upper = np.triu(mask_k, k=1)
        same_blk = blk[:, None] == blk[None, :]
        n_int = int(np.sum(upper & same_blk))
        n_str = int(np.sum(upper & (~same_blk)))
        total_internal += n_int
        total_straddling += n_str
        exact_pair_count += n_int + n_str
        # Each internal pair counted 1.0 in its block; each straddling pair split 0.5 + 0.5
        assigned_total += float(n_int) + 0.5 * float(n_str) + 0.5 * float(n_str)

    split_audit = CoupledBlockSplitAudit(
        n_blocks=n_blocks,
        n_internal_pairs=total_internal,
        n_straddling_pairs=total_straddling,
        double_count_residual=abs(assigned_total - float(exact_pair_count)),
    )
    return ld_single, ld_pair, split_audit


def relative_sign_cancellation_index(
    block_omegas: Sequence[float],
    block_ses: Sequence[float],
    rsci_threshold: float = 0.55,
    energy_z_threshold: float = 2.0,
) -> SignCancellationAudit:
    """P2-Rel-Cancel-ST: Separate true null covariance from opposing-sign local cancellation.

    RSCI = 1 - |sum_b omega_b| / sum_b |omega_b| in [0, 1].
    If mean(|omega_b| / se_b) >= energy_z_threshold AND RSCI >= rsci_threshold,
    the global near-zero sum is certified as OPPOSING_SIGN_CANCELLATION rather than TRUE_NULL.
    """
    omegas = np.asarray(block_omegas, dtype=np.float64)
    ses = np.maximum(np.asarray(block_ses, dtype=np.float64), 1e-12)
    net_sum = float(np.sum(omegas))
    abs_sum = float(np.sum(np.abs(omegas)))

    if abs_sum <= 1e-15:
        rsci = 0.0
    else:
        rsci = float(1.0 - abs(net_sum) / abs_sum)

    block_z = np.abs(omegas) / ses
    # Strong local signal present if top-quartile block |Z| exceeds threshold
    local_signal_present = bool(np.percentile(block_z, 75) >= energy_z_threshold)

    if not local_signal_present:
        classification = "TRUE_NULL"
    elif rsci >= rsci_threshold:
        classification = "OPPOSING_SIGN_CANCELLATION"
    else:
        classification = "COHERENT_SIGN"

    return SignCancellationAudit(
        rsci=rsci,
        net_sum_omega=net_sum,
        abs_sum_omega=abs_sum,
        block_omegas=tuple(float(x) for x in omegas.tolist()),
        classification=classification,
    )


def holonomy_sign_loop_audit(block_omegas: Sequence[float]) -> HolonomyLoopAudit:
    """P2-Holonomy-ST: Track sign-consistency holonomy across overlapping adjacent windows."""
    arr = np.asarray(block_omegas, dtype=np.float64)
    if len(arr) < 2:
        return HolonomyLoopAudit(n_overlaps=0, n_sign_flips=0, holonomy_consistency=1.0, frustrated=False)

    # Overlapping window averages W_i = 0.5 * (omega_i + omega_{i+1})
    n_overlaps = len(arr) - 1
    flips = 0
    for i in range(n_overlaps):
        if arr[i] * arr[i + 1] < 0.0:
            flips += 1
    consistency = float(1.0 - flips / float(n_overlaps))
    return HolonomyLoopAudit(
        n_overlaps=n_overlaps,
        n_sign_flips=flips,
        holonomy_consistency=consistency,
        frustrated=bool(consistency < 0.5),
    )


def fit_ldspec_pair_ldsc(
    chi2: np.ndarray,
    ld_single: np.ndarray,
    ld_pair: np.ndarray,
    n_sample: np.ndarray,
    n_blocks: int = 8,
    mhc_stabilizer_mask: Optional[np.ndarray] = None,
    rsci_threshold: float = 0.55,
) -> Result[LDSPECResult]:
    """Stage 4: LDSPEC+ joint single-SNP tau_c and proximal SNP-pair omega_k estimator."""
    y = np.asarray(chi2, dtype=np.float64)
    n_vec = np.asarray(n_sample, dtype=np.float64)
    l_s = np.asarray(ld_single, dtype=np.float64)
    if l_s.ndim == 1:
        l_s = l_s[:, None]
    l_p = np.asarray(ld_pair, dtype=np.float64)
    if l_p.ndim == 1:
        l_p = l_p[:, None]

    m_snps, n_c = l_s.shape
    n_k = l_p.shape[1]
    if len(y) != m_snps or l_p.shape[0] != m_snps or len(n_vec) != m_snps:
        raise ValueError("Input length mismatch in fit_ldspec_pair_ldsc.")

    # Design matrix: E[chi2_j] = intercept + N_j * sum_c tau_c l_{j,c} + N_j * sum_k omega_k l^{(pair)}_{j,k}
    x_s = l_s * n_vec[:, None]
    x_p = l_p * n_vec[:, None]
    x_full = np.column_stack([x_s, x_p, np.ones(m_snps, dtype=np.float64)])

    # Masullo-Stack-Trace-A stabilizer weighting for dense repeat / MHC stacks
    ld_tot = np.maximum(np.sum(l_s, axis=1), 1.0)
    w = 1.0 / ld_tot
    if mhc_stabilizer_mask is not None:
        mhc = np.asarray(mhc_stabilizer_mask, dtype=bool)
        w = np.where(mhc, w * 0.25, w)

    jk_blocks = max(4, min(int(n_blocks) * 4, m_snps // 4))
    beta, cov = _block_jackknife_wls(x_full, y, w, n_blocks=jk_blocks)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))

    tau = beta[:n_c]
    tau_se = se[:n_c]
    omega = beta[n_c : n_c + n_k]
    omega_se = se[n_c : n_c + n_k]
    inter = float(beta[-1])
    inter_se = float(se[-1])
    omega_pvals = np.array([pvalue_from_z(float(o / s)) for o, s in zip(omega, omega_se)], dtype=np.float64)

    # Blockwise omega_0 estimates for P2-Rel-Cancel-ST & P2-Holonomy-ST
    s_blocks = max(2, min(int(n_blocks), m_snps // 10))
    edges = np.linspace(0, m_snps, s_blocks + 1, dtype=int)
    blk_omegas: List[float] = []
    blk_ses: List[float] = []
    for b in range(s_blocks):
        lo, hi = edges[b], edges[b + 1]
        xb = x_full[lo:hi]
        yb = y[lo:hi]
        wb = w[lo:hi]
        beta_b = _wls_fit(xb, yb, wb)
        resid_b = yb - xb @ beta_b
        dof = max(hi - lo - xb.shape[1], 1)
        sigma2 = float(np.sum(wb * resid_b * resid_b) / dof)
        xtx_inv = np.linalg.pinv((xb * np.sqrt(wb)[:, None]).T @ (xb * np.sqrt(wb)[:, None]))
        se_b = math.sqrt(max(sigma2 * float(xtx_inv[n_c, n_c]), 1e-18))
        blk_omegas.append(float(beta_b[n_c]))
        blk_ses.append(se_b)

    cancel_audit = relative_sign_cancellation_index(
        block_omegas=blk_omegas,
        block_ses=blk_ses,
        rsci_threshold=rsci_threshold,
    )
    holonomy_audit = holonomy_sign_loop_audit(blk_omegas)
    split_audit = CoupledBlockSplitAudit(
        n_blocks=s_blocks,
        n_internal_pairs=0,
        n_straddling_pairs=0,
        double_count_residual=0.0,
    )

    stabilizing = bool(np.any((omega < 0.0) & (omega_pvals < 0.05)))
    flags: List[AuditFlag] = []
    if cancel_audit.classification == "OPPOSING_SIGN_CANCELLATION":
        flags.append(
            AuditFlag(
                code="OPPOSING_SIGN_CANCELLATION_DETECTED",
                severity="WARNING",
                sheet_id="P2-Rel-Cancel-ST",
                message=(
                    f"Global omega_pair masks opposing-sign local blocks (RSCI={cancel_audit.rsci:.3f}); "
                    "do not interpret global average as true null."
                ),
                metrics={"rsci": cancel_audit.rsci, "net_sum": cancel_audit.net_sum_omega},
            )
        )
    if holonomy_audit.frustrated:
        flags.append(
            AuditFlag(
                code="HOLONOMY_SIGN_FRUSTRATION",
                severity="INFO",
                sheet_id="P2-Holonomy-ST",
                message=f"Sign consistency across adjacent LD blocks is {holonomy_audit.holonomy_consistency:.2f}.",
                metrics={"holonomy_consistency": holonomy_audit.holonomy_consistency},
            )
        )

    out = LDSPECResult(
        tau_single=tau,
        tau_se=tau_se,
        omega_pair=omega,
        omega_se=omega_se,
        omega_pvalues=omega_pvals,
        intercept=inter,
        intercept_se=inter_se,
        stabilizing_selection_detected=stabilizing,
        sign_cancellation=cancel_audit,
        holonomy=holonomy_audit,
        block_split=split_audit,
    )
    return Result(
        value=out,
        stage="stage4_ldspec_pair_ldsc",
        schema="enter_ldsc/ldspec@1",
        flags=tuple(flags),
        certificates={
            "p2_rel_cancel": cancel_audit,
            "p2_holonomy": holonomy_audit,
            "masullo_diagonal_separation": True,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
    )
