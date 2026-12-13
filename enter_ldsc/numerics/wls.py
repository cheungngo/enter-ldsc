"""Numerically stable QR/SVD weighted least-squares kernel with exact zero-weight semantics.

Resolves EL-007 (exact zero-weight preservation), EL-008 (rank-deficiency detection
without silent unidentifiable fallback), and EL-009 (elimination of artificial 1e-18 SE floors).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from enter_ldsc.types import Lifted, MissingReason, UncertaintyStatus


@dataclass(frozen=True)
class WLSFitDiagnostics:
    """Conditioning, rank, and identifiability diagnostics for a WLS solve."""

    n_rows: int
    n_active_rows: int
    n_parameters: int
    numerical_rank: int
    condition_number: float
    minimum_singular_value: float
    effective_sample_size: float
    solver: str
    converged: bool
    residual_norm: float
    orthogonality_residual: float
    estimable: bool
    identifiability_status: str  # "IDENTIFIABLE", "RANK_DEFICIENT", "INSUFFICIENT_ACTIVE_ROWS"


@dataclass(frozen=True)
class WLSSolution:
    """Weighted least squares coefficient estimate paired with full conditioning diagnostics."""

    beta: np.ndarray
    diagnostics: WLSFitDiagnostics


def qr_wls_fit(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    rcond: float = 1e-10,
    allow_rank_deficient_min_norm: bool = False,
) -> WLSSolution:
    """Solve min_beta sum_{j: w_j > 0} w_j (y_j - x_j^T beta)^2 via QR/SVD.

    Exact zero weights (w_j == 0) are strictly excluded from the active design matrix
    rather than floored to a tiny positive constant (EL-007).
    Negative or non-finite weights raise ValueError immediately.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)

    n_rows, n_params = x_arr.shape
    if len(y_arr) != n_rows or len(w_arr) != n_rows:
        raise ValueError(
            f"Dimension mismatch in qr_wls_fit: x={x_arr.shape}, y={y_arr.shape}, w={w_arr.shape}"
        )
    if np.any(~np.isfinite(w_arr)):
        raise ValueError("Non-finite regression weights are forbidden.")
    if np.any(w_arr < 0.0):
        raise ValueError("Negative regression weights are forbidden.")
    if np.any(~np.isfinite(x_arr)) or np.any(~np.isfinite(y_arr)):
        raise ValueError("Non-finite design matrix or response values in qr_wls_fit.")

    active = w_arr > 0.0
    n_active = int(np.sum(active))
    if n_active == 0:
        diag = WLSFitDiagnostics(
            n_rows=n_rows,
            n_active_rows=0,
            n_parameters=n_params,
            numerical_rank=0,
            condition_number=float("inf"),
            minimum_singular_value=0.0,
            effective_sample_size=0.0,
            solver="none",
            converged=False,
            residual_norm=float("nan"),
            orthogonality_residual=float("nan"),
            estimable=False,
            identifiability_status="INSUFFICIENT_ACTIVE_ROWS",
        )
        return WLSSolution(beta=np.full(n_params, np.nan, dtype=np.float64), diagnostics=diag)

    w_act = w_arr[active]
    sw = np.sqrt(w_act)
    xw = x_arr[active] * sw[:, None]
    yw = y_arr[active] * sw

    # Kish effective sample size of weights: (sum w)^2 / sum(w^2)
    sum_w = float(np.sum(w_act))
    sum_w2 = float(np.sum(w_act * w_act))
    eff_n = float((sum_w * sum_w) / sum_w2) if sum_w2 > 0.0 else 0.0

    # SVD for exact rank and conditioning without squaring condition number
    u_mat, svals, vt_mat = np.linalg.svd(xw, full_matrices=False)
    s_max = float(svals[0]) if len(svals) > 0 else 0.0
    s_min = float(svals[-1]) if len(svals) > 0 else 0.0
    tol = max(n_active, n_params) * rcond * max(s_max, 1e-15)
    num_rank = int(np.sum(svals > tol))
    cond = float(s_max / s_min) if (s_min > 0.0 and s_max > 0.0) else float("inf")

    if n_active < n_params or num_rank < n_params:
        ident_status = (
            "INSUFFICIENT_ACTIVE_ROWS" if n_active < n_params else "RANK_DEFICIENT"
        )
        if allow_rank_deficient_min_norm and num_rank > 0:
            inv_s = np.where(svals > tol, 1.0 / np.maximum(svals, 1e-30), 0.0)  # enter-ldsc: allow-zero-default enter-ldsc: allow-floor
            beta = vt_mat.T @ (inv_s * (u_mat.T @ yw))
            resid = yw - xw @ beta
            res_norm = float(np.linalg.norm(resid))
            orth_res = float(np.linalg.norm(xw.T @ resid))
            converged = True
        else:
            beta = np.full(n_params, np.nan, dtype=np.float64)
            res_norm = float("nan")
            orth_res = float("nan")
            converged = False
        diag = WLSFitDiagnostics(
            n_rows=n_rows,
            n_active_rows=n_active,
            n_parameters=n_params,
            numerical_rank=num_rank,
            condition_number=cond,
            minimum_singular_value=s_min,
            effective_sample_size=eff_n,
            solver="svd_rank_deficient",
            converged=converged,
            residual_norm=res_norm,
            orthogonality_residual=orth_res,
            estimable=False,
            identifiability_status=ident_status,
        )
        return WLSSolution(beta=beta, diagnostics=diag)

    # Full column rank: QR solve for high accuracy and speed
    q_mat, r_mat = np.linalg.qr(xw, mode="reduced")
    beta = np.linalg.solve(r_mat, q_mat.T @ yw)
    resid = yw - xw @ beta
    res_norm = float(np.linalg.norm(resid))
    orth_res = float(np.linalg.norm(xw.T @ resid))
    diag = WLSFitDiagnostics(
        n_rows=n_rows,
        n_active_rows=n_active,
        n_parameters=n_params,
        numerical_rank=num_rank,
        condition_number=cond,
        minimum_singular_value=s_min,
        effective_sample_size=eff_n,
        solver="qr",
        converged=True,
        residual_norm=res_norm,
        orthogonality_residual=orth_res,
        estimable=True,
        identifiability_status="IDENTIFIABLE",
    )
    return WLSSolution(beta=beta, diagnostics=diag)


def evaluate_se_from_variance(
    variance: float,
    roundoff_tol: float = -1e-15,
    degenerate_tol: float = 1e-24,
) -> Tuple[Lifted[float], UncertaintyStatus]:
    """Convert an estimated variance into a witness-carrying SE without artificial 1e-18 floors.

    Distinguishes:
      - Valid positive variance -> Lifted.observed(sqrt(v)), UncertaintyStatus.ESTIMATED
      - Exact zero / tiny positive degenerate variance -> Lifted.missing(DEGENERATE_VARIANCE), DEGENERATE
      - Tiny negative floating-point roundoff -> Lifted.missing(DEGENERATE_VARIANCE), DEGENERATE
      - Material negative or non-finite variance -> Lifted.missing(INVALID_VARIANCE), NUMERICALLY_INVALID
    """
    if not np.isfinite(variance):
        return (
            Lifted.missing(
                MissingReason.INVALID_VARIANCE,
                detail=f"Non-finite variance estimate: {variance!r}",
                witness={"variance": str(variance)},
            ),
            UncertaintyStatus.NUMERICALLY_INVALID,
        )
    if variance < roundoff_tol:
        return (
            Lifted.missing(
                MissingReason.INVALID_VARIANCE,
                detail=f"Materially negative variance estimate: {variance:.4e}",
                witness={"variance": float(variance)},
            ),
            UncertaintyStatus.NUMERICALLY_INVALID,
        )
    if variance <= degenerate_tol:
        return (
            Lifted.missing(
                MissingReason.DEGENERATE_VARIANCE,
                detail=f"Degenerate zero variance estimate ({variance:.4e}); SE unavailable.",
                witness={"variance": float(variance)},
            ),
            UncertaintyStatus.DEGENERATE,
        )
    return (
        Lifted.observed(float(math.sqrt(variance)), witness={"variance": float(variance)}),
        UncertaintyStatus.ESTIMATED,
    )
