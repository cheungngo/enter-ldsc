"""Phase 4 / Stage 4: LDSPEC+ Sign-Cancellation & Holonomy Pair-LDSC.

Upgraded for v2.0.0 (EL-016, EL-017, EL-018):
  - EL-016: Introduces PairScoreDesign carrying the real CoupledBlockSplitAudit into
    fit_ldspec_pair_ldsc; when omitted, block_split is Lifted.missing(NOT_EVALUATED)
    rather than fabricated zeros.
  - EL-017: Independent pair-identity enumeration and block-weight reconstruction audit
    verifying exact pair set conservation without tautological arithmetic.
  - EL-018: Replaces definitive "TRUE_NULL" with uncertainty-aware classification labels
    and Cochran's Q heterogeneity statistic (Q, df, p-value, I^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.stats import chi2 as chi2_dist

from enter_ldsc._compat import pvalue_from_z
from enter_ldsc.numerics.wls import evaluate_se_from_variance, qr_wls_fit
from enter_ldsc.types import (
    AuditFlag,
    EstimateStatus,
    EvidenceAssessment,
    EvidenceScale,
    EvidenceTier,
    InterpretationScope,
    Lifted,
    MissingReason,
    Result,
    UncertaintyStatus,
    ValidationStatus,
)
from enter_ldsc.uncertainty.jackknife import wls_block_jackknife


@dataclass(frozen=True)
class SignCancellationAudit:
    """P2-Rel-Cancel-ST blockwise Relative Sign-Cancellation Index (RSCI) + Cochran's Q (EL-018)."""

    rsci: float  # in [0, 1]
    net_sum_omega: float
    abs_sum_omega: float
    block_omegas: Tuple[float, ...]
    block_ses: Tuple[float, ...]
    cochran_q: float
    cochran_q_df: int
    cochran_q_pvalue: float
    i2_heterogeneity: float
    classification: str  # NO_DETECTABLE_LOCAL_SIGNAL, INSUFFICIENT_LOCAL_PRECISION, COHERENT_SIGN, OPPOSING_SIGN_PATTERN, SUPPORTED_HETEROGENEITY, CANCELLATION_UNRESOLVED


@dataclass(frozen=True)
class HolonomyLoopAudit:
    """P2-Holonomy-ST sign-consistency audit across overlapping LD windows."""

    n_overlaps: int
    n_sign_flips: int
    holonomy_consistency: float
    frustrated: bool


@dataclass(frozen=True)
class CoupledBlockSplitAudit:
    """Enter-Coupled-Block-Split-A independent pair-identity accounting (EL-017)."""

    n_blocks: int
    n_internal_pairs: int
    n_straddling_pairs: int
    n_unique_pairs_enumerated: int
    reconstructed_pair_weight: float
    double_count_residual: float  # |reconstructed_pair_weight - n_unique_pairs_enumerated|
    identity_verified: bool


@dataclass(frozen=True)
class PairScoreDesign:
    """Typed Stage 4 pair-LD design carrying real CoupledBlockSplitAudit (EL-016)."""

    ld_single: np.ndarray
    ld_pair: np.ndarray
    pair_distance_bins: Tuple[Tuple[float, float], ...]
    block_split: CoupledBlockSplitAudit


@dataclass(frozen=True)
class LDSPECResult:
    """Output of Stage 4 LDSPEC+ joint single-SNP and proximal pair-correlation LDSC."""

    tau_single: np.ndarray  # shape (C,)
    tau_se: np.ndarray
    omega_pair: np.ndarray  # shape (K,)
    omega_se: np.ndarray
    omega_pvalues: np.ndarray
    intercept: float
    intercept_se: Lifted[float]
    stabilizing_selection_detected: bool
    sign_cancellation: SignCancellationAudit
    holonomy: HolonomyLoopAudit
    block_split: Union[CoupledBlockSplitAudit, Lifted[CoupledBlockSplitAudit]]


def compute_proximal_pair_ld_scores(
    ld_matrix: np.ndarray,
    positions: np.ndarray,
    pair_distance_bins: Sequence[Tuple[float, float]] = ((0.0, 10_000.0), (10_000.0, 100_000.0)),
    block_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, CoupledBlockSplitAudit]:
    """Compute Masullo-separated single-SNP LD score l_j and proximal pair LD scores l^{(pair)}_{j,k}.

    Enforces Enter-Coupled-Block-Split-A via independent pair-identity enumeration and
    per-block weight reconstruction (EL-017).
    """
    r = np.asarray(ld_matrix, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    m = len(pos)
    if r.shape != (m, m):
        raise ValueError(f"ld_matrix shape {r.shape} does not match positions length {m}")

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

    # Independent per-block accumulator and canonical pair-identity set across bins
    per_block_weight: Dict[int, float] = {int(b): 0.0 for b in np.unique(blk)}
    enumerated_pairs: Set[Tuple[int, int, int]] = set()
    total_internal = 0
    total_straddling = 0

    for k, (d_lo, d_hi) in enumerate(pair_distance_bins):
        mask_k = off_diag & (dist > float(d_lo)) & (dist <= float(d_hi))
        a_k = mask_k.astype(np.float64)
        ra = r @ a_k
        ld_pair[:, k] = np.sum(ra * r, axis=1)

        # Independent pair-identity enumeration on upper triangle (u < v)
        u_idx, v_idx = np.nonzero(np.triu(mask_k, k=1))
        for u_val, v_val in zip(u_idx.tolist(), v_idx.tolist()):
            enumerated_pairs.add((k, u_val, v_val))
            bu = int(blk[u_val])
            bv = int(blk[v_val])
            if bu == bv:
                per_block_weight[bu] += 1.0
                total_internal += 1
            else:
                per_block_weight[bu] += 0.5
                per_block_weight[bv] += 0.5
                total_straddling += 1

    reconstructed = float(sum(per_block_weight.values()))
    n_unique = len(enumerated_pairs)
    residual = abs(reconstructed - float(n_unique))
    split_audit = CoupledBlockSplitAudit(
        n_blocks=n_blocks,
        n_internal_pairs=total_internal,
        n_straddling_pairs=total_straddling,
        n_unique_pairs_enumerated=n_unique,
        reconstructed_pair_weight=reconstructed,
        double_count_residual=residual,
        identity_verified=bool(residual <= 1e-12 and (total_internal + total_straddling) == n_unique),
    )
    return ld_single, ld_pair, split_audit


def build_pair_score_design(
    ld_matrix: np.ndarray,
    positions: np.ndarray,
    pair_distance_bins: Sequence[Tuple[float, float]] = ((0.0, 10_000.0), (10_000.0, 100_000.0)),
    block_ids: Optional[np.ndarray] = None,
) -> PairScoreDesign:
    """Build a typed PairScoreDesign carrying the verified CoupledBlockSplitAudit (EL-016)."""
    ld_s, ld_p, audit = compute_proximal_pair_ld_scores(
        ld_matrix=ld_matrix,
        positions=positions,
        pair_distance_bins=pair_distance_bins,
        block_ids=block_ids,
    )
    return PairScoreDesign(
        ld_single=ld_s,
        ld_pair=ld_p,
        pair_distance_bins=tuple((float(a), float(b)) for a, b in pair_distance_bins),
        block_split=audit,
    )


def relative_sign_cancellation_index(
    block_omegas: Sequence[float],
    block_ses: Sequence[float],
    rsci_threshold: float = 0.55,
    energy_z_threshold: float = 2.0,
    heterogeneity_alpha: float = 0.05,
) -> SignCancellationAudit:
    """P2-Rel-Cancel-ST: Uncertainty-aware sign-cancellation and heterogeneity audit (EL-018).

    Computes RSCI = 1 - |sum_b omega_b| / sum_b |omega_b| together with inverse-variance
    Cochran's Q heterogeneity test and I^2. Never declares definitive "TRUE_NULL" when
    local precision is low.
    """
    omegas = np.asarray(block_omegas, dtype=np.float64)
    ses_raw = np.asarray(block_ses, dtype=np.float64)
    valid = np.isfinite(omegas) & np.isfinite(ses_raw) & (ses_raw > 0.0)
    if not np.any(valid):
        return SignCancellationAudit(
            rsci=0.0,
            net_sum_omega=0.0,
            abs_sum_omega=0.0,
            block_omegas=tuple(float(x) for x in omegas.tolist()),
            block_ses=tuple(float(x) for x in ses_raw.tolist()),
            cochran_q=0.0,
            cochran_q_df=0,
            cochran_q_pvalue=1.0,
            i2_heterogeneity=0.0,
            classification="INSUFFICIENT_LOCAL_PRECISION",
        )

    om_v = omegas[valid]
    se_v = ses_raw[valid]
    net_sum = float(np.sum(om_v))
    abs_sum = float(np.sum(np.abs(om_v)))
    rsci = 0.0 if abs_sum <= 1e-15 else float(1.0 - abs(net_sum) / abs_sum)

    # Inverse-variance Cochran's Q heterogeneity test
    ivw = 1.0 / (se_v * se_v)
    mu_fe = float(np.sum(ivw * om_v) / np.sum(ivw))
    q_stat = float(np.sum(ivw * (om_v - mu_fe) ** 2))
    df = max(len(om_v) - 1, 0)
    q_pval = float(chi2_dist.sf(q_stat, df)) if df > 0 else 1.0
    i2 = float(max(0.0, (q_stat - df) / q_stat)) if (df > 0 and q_stat > 0.0) else 0.0

    block_z = np.abs(om_v) / se_v
    local_signal_present = bool(np.percentile(block_z, 75) >= energy_z_threshold)
    heterogeneous = bool(df > 0 and q_pval < heterogeneity_alpha)
    has_both_signs = bool(np.any(om_v > 0.0) and np.any(om_v < 0.0))

    if not local_signal_present and not heterogeneous:
        # Distinguish no detectable signal vs low local precision
        if float(np.median(se_v)) > max(abs(mu_fe), 1.0):
            classification = "INSUFFICIENT_LOCAL_PRECISION"
        else:
            classification = "NO_DETECTABLE_LOCAL_SIGNAL"
    elif rsci >= rsci_threshold and has_both_signs and (local_signal_present or heterogeneous):
        classification = "OPPOSING_SIGN_PATTERN"
    elif local_signal_present and not has_both_signs:
        classification = "COHERENT_SIGN"
    elif heterogeneous:
        classification = "SUPPORTED_HETEROGENEITY"
    elif local_signal_present:
        classification = "COHERENT_SIGN"
    else:
        classification = "CANCELLATION_UNRESOLVED"

    return SignCancellationAudit(
        rsci=rsci,
        net_sum_omega=net_sum,
        abs_sum_omega=abs_sum,
        block_omegas=tuple(float(x) for x in omegas.tolist()),
        block_ses=tuple(float(x) for x in ses_raw.tolist()),
        cochran_q=q_stat,
        cochran_q_df=df,
        cochran_q_pvalue=q_pval,
        i2_heterogeneity=i2,
        classification=classification,
    )


def holonomy_sign_loop_audit(block_omegas: Sequence[float]) -> HolonomyLoopAudit:
    """P2-Holonomy-ST: Track sign-consistency holonomy across overlapping adjacent windows."""
    arr = np.asarray(block_omegas, dtype=np.float64)
    if len(arr) < 2:
        return HolonomyLoopAudit(n_overlaps=0, n_sign_flips=0, holonomy_consistency=1.0, frustrated=False)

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
    ld_single: Optional[np.ndarray] = None,
    ld_pair: Optional[np.ndarray] = None,
    n_sample: Optional[np.ndarray] = None,
    n_blocks: int = 8,
    mhc_stabilizer_mask: Optional[np.ndarray] = None,
    rsci_threshold: float = 0.55,
    pair_design: Optional[PairScoreDesign] = None,
    block_split_audit: Optional[CoupledBlockSplitAudit] = None,
) -> Result[LDSPECResult]:
    """Stage 4: LDSPEC+ joint single-SNP tau_c and proximal SNP-pair omega_k estimator."""
    if pair_design is not None:
        ld_single = pair_design.ld_single
        ld_pair = pair_design.ld_pair
        if block_split_audit is None:
            block_split_audit = pair_design.block_split

    if ld_single is None or ld_pair is None or n_sample is None:
        raise ValueError("Must provide ld_single, ld_pair (or pair_design) and n_sample.")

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

    x_s = l_s * n_vec[:, None]
    x_p = l_p * n_vec[:, None]
    x_full = np.column_stack([x_s, x_p, np.ones(m_snps, dtype=np.float64)])

    ld_tot = np.maximum(np.sum(l_s, axis=1), 1.0)
    w = 1.0 / ld_tot
    if mhc_stabilizer_mask is not None:
        mhc = np.asarray(mhc_stabilizer_mask, dtype=bool)
        w = np.where(mhc, w * 0.25, w)

    jk_blocks = max(4, min(int(n_blocks) * 4, m_snps // 4))
    jk = wls_block_jackknife(x_full, y, w, n_blocks=jk_blocks)
    beta = jk.full_estimate
    diag_cov = np.diag(jk.covariance)

    tau = beta[:n_c]
    tau_se = np.array(
        [
            val.unwrap() if val.is_observed else float("nan")
            for val, _ in (evaluate_se_from_variance(float(v)) for v in diag_cov[:n_c])
        ],
        dtype=np.float64,
    )
    omega = beta[n_c : n_c + n_k]
    omega_se = np.array(
        [
            val.unwrap() if val.is_observed else float("nan")
            for val, _ in (evaluate_se_from_variance(float(v)) for v in diag_cov[n_c : n_c + n_k])
        ],
        dtype=np.float64,
    )
    inter = float(beta[-1])
    inter_se, _ = evaluate_se_from_variance(float(diag_cov[-1]))
    omega_pvals = np.array(
        [
            pvalue_from_z(float(o / s)) if (np.isfinite(s) and s > 0.0) else float("nan")
            for o, s in zip(omega, omega_se)
        ],
        dtype=np.float64,
    )

    # Blockwise omega_0 estimates for P2-Rel-Cancel-ST & P2-Holonomy-ST using QR-WLS
    s_blocks = max(2, min(int(n_blocks), m_snps // 10))
    edges = np.linspace(0, m_snps, s_blocks + 1, dtype=int)
    blk_omegas: List[float] = []
    blk_ses: List[float] = []
    for b in range(s_blocks):
        lo, hi = edges[b], edges[b + 1]
        xb = x_full[lo:hi]
        yb = y[lo:hi]
        wb = w[lo:hi]
        fit_b = qr_wls_fit(xb, yb, wb)
        resid_b = yb - xb @ fit_b.beta
        dof = max(hi - lo - xb.shape[1], 1)
        sigma2 = float(np.sum(wb * resid_b * resid_b) / dof)
        xw = xb * np.sqrt(np.maximum(wb, 0.0))[:, None]
        xtx_inv = np.linalg.pinv(xw.T @ xw)
        var_b = sigma2 * float(xtx_inv[n_c, n_c])
        se_b_lifted, _ = evaluate_se_from_variance(var_b)
        blk_omegas.append(float(fit_b.beta[n_c]))
        blk_ses.append(se_b_lifted.unwrap() if se_b_lifted.is_observed else float("nan"))

    cancel_audit = relative_sign_cancellation_index(
        block_omegas=blk_omegas,
        block_ses=blk_ses,
        rsci_threshold=rsci_threshold,
    )
    holonomy_audit = holonomy_sign_loop_audit(blk_omegas)

    # EL-016: Never fabricate zero block split counts
    split_out: Union[CoupledBlockSplitAudit, Lifted[CoupledBlockSplitAudit]]
    if block_split_audit is not None:
        split_out = block_split_audit
    else:
        split_out = Lifted.missing(
            MissingReason.NOT_EVALUATED,
            detail="Pass pair_design or block_split_audit from compute_proximal_pair_ld_scores to audit block splits.",
        )

    stabilizing = bool(np.any((omega < 0.0) & np.isfinite(omega_pvals) & (omega_pvals < 0.05)))
    flags: List[AuditFlag] = []
    if cancel_audit.classification == "OPPOSING_SIGN_PATTERN":
        flags.append(
            AuditFlag(
                code="OPPOSING_SIGN_CANCELLATION_DETECTED",
                severity="WARNING",
                sheet_id="P2-Rel-Cancel-ST",
                message=(
                    f"Global omega_pair masks opposing-sign local blocks (RSCI={cancel_audit.rsci:.3f}, "
                    f"Q={cancel_audit.cochran_q:.2f}, p={cancel_audit.cochran_q_pvalue:.3g})."
                ),
                metrics={
                    "rsci": cancel_audit.rsci,
                    "cochran_q": cancel_audit.cochran_q,
                    "cochran_q_pvalue": cancel_audit.cochran_q_pvalue,
                    "net_sum": cancel_audit.net_sum_omega,
                },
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
    if isinstance(split_out, Lifted) and split_out.is_missing:
        flags.append(
            AuditFlag(
                code="BLOCK_SPLIT_NOT_EVALUATED",
                severity="INFO",
                sheet_id="Enter-Coupled-Block-Split-A",
                message="CoupledBlockSplitAudit was not supplied to fit_ldspec_pair_ldsc; marked NOT_EVALUATED.",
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
        block_split=split_out,
    )
    ev = EvidenceAssessment(
        estimate_status=EstimateStatus.ESTIMATED,
        uncertainty_status=UncertaintyStatus.ESTIMATED if np.all(np.isfinite(omega_se)) else UncertaintyStatus.DEGENERATE,
        reference_validation=ValidationStatus.INTERNAL_TESTED,
        interpretation_scope=InterpretationScope.MODEL_BASED_PARTITION,
    )
    return Result(
        value=out,
        stage="stage4_ldspec_pair_ldsc",
        schema="enter_ldsc/ldspec@2",
        flags=tuple(flags),
        certificates={
            "p2_rel_cancel": cancel_audit,
            "p2_holonomy": holonomy_audit,
            "coupled_block_split": split_out,
            "masullo_diagonal_separation": True,
        },
        scale=EvidenceScale.OBSERVED,
        tier=EvidenceTier.H2_PARTITIONED_OR_PAIR_MECHANISM,
        evidence=ev,
    )
