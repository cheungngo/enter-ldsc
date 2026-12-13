"""Reusable genomic block-jackknife engine retaining full deletion values and pseudo-values.

Resolves EL-005 (coordinated delete-values for ratio-jackknife rg), EL-006 (estimator-matched
segmented jackknife), and EL-009 (no silent zero/floor substitution on failed blocks).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from enter_ldsc.numerics.wls import evaluate_se_from_variance, qr_wls_fit
from enter_ldsc.types import Lifted, UncertaintyStatus


@dataclass(frozen=True)
class JackknifeResult:
    """First-class genomic block-jackknife result retaining all deletion statistics."""

    full_estimate: np.ndarray
    delete_estimates: np.ndarray  # shape (B_valid, P)
    pseudo_values: np.ndarray  # shape (B_valid, P)
    covariance: np.ndarray  # shape (P, P)
    standard_errors: Tuple[Lifted[float], ...]
    se_statuses: Tuple[UncertaintyStatus, ...]
    block_ids: Tuple[str, ...]
    n_requested_blocks: int
    n_valid_blocks: int
    failed_blocks: Tuple[str, ...]
    estimator_id: str
    weighting_policy: str
    status: UncertaintyStatus
    block_definition_hash: str


def assign_genomic_blocks(
    n_variants: int,
    n_blocks: int = 200,
    chromosomes: Optional[Sequence[int]] = None,
    explicit_block_ids: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Tuple[str, ...], str]:
    """Assign each variant to a deterministic genomic jackknife block.

    Supports explicit user-supplied block labels, chromosome-aware contiguous blocks
    (never spanning chromosome boundaries when chromosomes are provided), or contiguous
    equal-count blocks.
    """
    if explicit_block_ids is not None:
        if len(explicit_block_ids) != n_variants:
            raise ValueError(
                f"explicit_block_ids length ({len(explicit_block_ids)}) != n_variants ({n_variants})"
            )
        labels = np.array([str(b) for b in explicit_block_ids], dtype=object)
        unique_order: List[str] = []
        seen: set[str] = set()
        for lbl in labels:
            if lbl not in seen:
                seen.add(lbl)
                unique_order.append(lbl)
        idx_map = {lbl: i for i, lbl in enumerate(unique_order)}
        codes = np.array([idx_map[lbl] for lbl in labels], dtype=int)
        h = hashlib.sha256(",".join(labels.tolist()).encode("utf-8")).hexdigest()[:16]
        return codes, tuple(unique_order), h

    k_req = max(2, min(int(n_blocks), max(n_variants // 2, 2)))
    if chromosomes is None:
        edges = np.linspace(0, n_variants, k_req + 1, dtype=int)
        codes = np.zeros(n_variants, dtype=int)
        block_names: List[str] = []
        actual_idx = 0
        for b in range(k_req):
            lo, hi = int(edges[b]), int(edges[b + 1])
            if hi <= lo:
                continue
            codes[lo:hi] = actual_idx
            block_names.append(f"block_{actual_idx:03d}")
            actual_idx += 1
    else:
        chr_arr = np.asarray(chromosomes, dtype=int)
        if len(chr_arr) != n_variants:
            raise ValueError(f"chromosomes length ({len(chr_arr)}) != n_variants ({n_variants})")
        unique_chrs = list(dict.fromkeys(chr_arr.tolist()))
        codes = np.zeros(n_variants, dtype=int)
        block_names = []
        actual_idx = 0
        for ch in unique_chrs:
            pos_idx = np.where(chr_arr == ch)[0]
            n_ch = len(pos_idx)
            k_ch = max(1, int(round(k_req * (n_ch / float(n_variants)))))
            k_ch = min(k_ch, n_ch)
            edges = np.linspace(0, n_ch, k_ch + 1, dtype=int)
            for b in range(k_ch):
                lo, hi = int(edges[b]), int(edges[b + 1])
                if hi <= lo:
                    continue
                codes[pos_idx[lo:hi]] = actual_idx
                block_names.append(f"chr{ch}_b{b:03d}")
                actual_idx += 1

    h = hashlib.sha256(codes.tobytes()).hexdigest()[:16]
    return codes, tuple(block_names), h


def genomic_block_jackknife(
    n_variants: int,
    estimator_fn: Callable[[np.ndarray], Optional[np.ndarray]],
    n_blocks: int = 200,
    chromosomes: Optional[Sequence[int]] = None,
    explicit_block_ids: Optional[Sequence[str]] = None,
    estimator_id: str = "generic",
    weighting_policy: str = "estimator_matched",
) -> JackknifeResult:
    """General delete-one-block genomic jackknife for any vector-valued estimator.

    `estimator_fn(keep_mask)` receives a boolean mask of length `n_variants` and returns
    a 1D float array of parameter estimates, or `None` if the delete-block fit is
    rank-deficient / unidentifiable. Failed deletions are recorded explicitly and never
    coerced to zero.
    """
    full_mask = np.ones(n_variants, dtype=bool)
    full_est_opt = estimator_fn(full_mask)
    block_codes, block_names, blk_hash = assign_genomic_blocks(
        n_variants=n_variants,
        n_blocks=n_blocks,
        chromosomes=chromosomes,
        explicit_block_ids=explicit_block_ids,
    )
    n_req = len(block_names)

    if full_est_opt is None or not np.all(np.isfinite(full_est_opt)):
        p = 1 if full_est_opt is None else len(full_est_opt)
        se_lifted = tuple(
            evaluate_se_from_variance(float("nan"))[0] for _ in range(p)
        )
        se_stat = tuple(UncertaintyStatus.NUMERICALLY_INVALID for _ in range(p))
        return JackknifeResult(
            full_estimate=np.full(p, np.nan, dtype=np.float64),
            delete_estimates=np.empty((0, p), dtype=np.float64),
            pseudo_values=np.empty((0, p), dtype=np.float64),
            covariance=np.full((p, p), np.nan, dtype=np.float64),
            standard_errors=se_lifted,
            se_statuses=se_stat,
            block_ids=block_names,
            n_requested_blocks=n_req,
            n_valid_blocks=0,
            failed_blocks=block_names,
            estimator_id=estimator_id,
            weighting_policy=weighting_policy,
            status=UncertaintyStatus.NUMERICALLY_INVALID,
            block_definition_hash=blk_hash,
        )

    full_est = np.asarray(full_est_opt, dtype=np.float64).ravel()
    p = len(full_est)
    del_list: List[np.ndarray] = []
    valid_names: List[str] = []
    failed_names: List[str] = []

    for b_idx, b_name in enumerate(block_names):
        keep = block_codes != b_idx
        est_b = estimator_fn(keep)
        if est_b is None:
            failed_names.append(b_name)
            continue
        est_arr = np.asarray(est_b, dtype=np.float64).ravel()
        if len(est_arr) != p or not np.all(np.isfinite(est_arr)):
            failed_names.append(b_name)
            continue
        del_list.append(est_arr)
        valid_names.append(b_name)

    n_valid = len(del_list)
    if n_valid < 2 or len(failed_names) > 0 and n_valid < max(2, int(0.8 * n_req)):
        del_arr = np.vstack(del_list) if del_list else np.empty((0, p), dtype=np.float64)
        se_lifted = tuple(
            evaluate_se_from_variance(float("nan"))[0] for _ in range(p)
        )
        se_stat = tuple(UncertaintyStatus.INSUFFICIENT_BLOCKS for _ in range(p))
        return JackknifeResult(
            full_estimate=full_est,
            delete_estimates=del_arr,
            pseudo_values=np.empty((0, p), dtype=np.float64),
            covariance=np.full((p, p), np.nan, dtype=np.float64),
            standard_errors=se_lifted,
            se_statuses=se_stat,
            block_ids=tuple(valid_names),
            n_requested_blocks=n_req,
            n_valid_blocks=n_valid,
            failed_blocks=tuple(failed_names),
            estimator_id=estimator_id,
            weighting_policy=weighting_policy,
            status=UncertaintyStatus.INSUFFICIENT_BLOCKS,
            block_definition_hash=blk_hash,
        )

    del_arr = np.vstack(del_list)  # (B, P)
    pseudo = float(n_valid) * full_est[None, :] - float(n_valid - 1) * del_arr
    mean_del = np.mean(del_arr, axis=0)
    centered = del_arr - mean_del[None, :]
    cov = ((n_valid - 1.0) / float(n_valid)) * (centered.T @ centered)

    se_list: List[Lifted[float]] = []
    status_list: List[UncertaintyStatus] = []
    for j in range(p):
        se_j, st_j = evaluate_se_from_variance(float(cov[j, j]))
        se_list.append(se_j)
        status_list.append(st_j)

    overall_status = (
        UncertaintyStatus.ESTIMATED
        if all(st == UncertaintyStatus.ESTIMATED for st in status_list)
        else (
            UncertaintyStatus.NUMERICALLY_INVALID
            if any(st == UncertaintyStatus.NUMERICALLY_INVALID for st in status_list)
            else UncertaintyStatus.DEGENERATE
        )
    )
    return JackknifeResult(
        full_estimate=full_est,
        delete_estimates=del_arr,
        pseudo_values=pseudo,
        covariance=cov,
        standard_errors=tuple(se_list),
        se_statuses=tuple(status_list),
        block_ids=tuple(valid_names),
        n_requested_blocks=n_req,
        n_valid_blocks=n_valid,
        failed_blocks=tuple(failed_names),
        estimator_id=estimator_id,
        weighting_policy=weighting_policy,
        status=overall_status,
        block_definition_hash=blk_hash,
    )


def wls_block_jackknife(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_blocks: int = 200,
    chromosomes: Optional[Sequence[int]] = None,
    explicit_block_ids: Optional[Sequence[str]] = None,
    estimator_id: str = "wls_fixed_weight",
) -> JackknifeResult:
    """Fast delete-one-block jackknife for fixed-weight WLS preserving exact zero weights.

    Uses QR for the full fit and validated sufficient-statistic block subtraction with
    explicit rank/conditioning checks (falling back to QR on any poorly conditioned block).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    n_rows, n_params = x_arr.shape

    full_sol = qr_wls_fit(x_arr, y_arr, w_arr)
    block_codes, block_names, blk_hash = assign_genomic_blocks(
        n_variants=n_rows,
        n_blocks=n_blocks,
        chromosomes=chromosomes,
        explicit_block_ids=explicit_block_ids,
    )
    n_req = len(block_names)

    if not full_sol.diagnostics.estimable:
        se_lifted = tuple(evaluate_se_from_variance(float("nan"))[0] for _ in range(n_params))
        se_stat = tuple(UncertaintyStatus.NUMERICALLY_INVALID for _ in range(n_params))
        return JackknifeResult(
            full_estimate=full_sol.beta,
            delete_estimates=np.empty((0, n_params), dtype=np.float64),
            pseudo_values=np.empty((0, n_params), dtype=np.float64),
            covariance=np.full((n_params, n_params), np.nan, dtype=np.float64),
            standard_errors=se_lifted,
            se_statuses=se_stat,
            block_ids=block_names,
            n_requested_blocks=n_req,
            n_valid_blocks=0,
            failed_blocks=block_names,
            estimator_id=estimator_id,
            weighting_policy="fixed_wls",
            status=UncertaintyStatus.NUMERICALLY_INVALID,
            block_definition_hash=blk_hash,
        )

    # Exact zero-weight masking: zero-weight rows contribute 0 to sufficient statistics
    active = w_arr > 0.0
    sw = np.zeros(n_rows, dtype=np.float64)
    sw[active] = np.sqrt(w_arr[active])
    xw = x_arr * sw[:, None]
    yw = y_arr * sw
    xtx_total = xw.T @ xw
    xty_total = xw.T @ yw

    del_list: List[np.ndarray] = []
    valid_names: List[str] = []
    failed_names: List[str] = []

    for b_idx, b_name in enumerate(block_names):
        in_blk = block_codes == b_idx
        xb = xw[in_blk]
        yb = yw[in_blk]
        xtx_b = xtx_total - xb.T @ xb
        xty_b = xty_total - xb.T @ yb
        cond_b = float(np.linalg.cond(xtx_b))
        if np.isfinite(cond_b) and cond_b < 1e10:
            try:
                beta_b = np.linalg.solve(xtx_b, xty_b)
                if np.all(np.isfinite(beta_b)):
                    del_list.append(beta_b)
                    valid_names.append(b_name)
                    continue
            except np.linalg.LinAlgError:
                pass
        # Fallback to exact QR on kept rows to check true rank
        keep = ~in_blk
        sol_b = qr_wls_fit(x_arr[keep], y_arr[keep], w_arr[keep])
        if sol_b.diagnostics.estimable and np.all(np.isfinite(sol_b.beta)):
            del_list.append(sol_b.beta)
            valid_names.append(b_name)
        else:
            failed_names.append(b_name)

    n_valid = len(del_list)
    if n_valid < 2 or (len(failed_names) > 0 and n_valid < max(2, int(0.8 * n_req))):
        del_arr = np.vstack(del_list) if del_list else np.empty((0, n_params), dtype=np.float64)
        se_lifted = tuple(evaluate_se_from_variance(float("nan"))[0] for _ in range(n_params))
        se_stat = tuple(UncertaintyStatus.INSUFFICIENT_BLOCKS for _ in range(n_params))
        return JackknifeResult(
            full_estimate=full_sol.beta,
            delete_estimates=del_arr,
            pseudo_values=np.empty((0, n_params), dtype=np.float64),
            covariance=np.full((n_params, n_params), np.nan, dtype=np.float64),
            standard_errors=se_lifted,
            se_statuses=se_stat,
            block_ids=tuple(valid_names),
            n_requested_blocks=n_req,
            n_valid_blocks=n_valid,
            failed_blocks=tuple(failed_names),
            estimator_id=estimator_id,
            weighting_policy="fixed_wls",
            status=UncertaintyStatus.INSUFFICIENT_BLOCKS,
            block_definition_hash=blk_hash,
        )

    del_arr = np.vstack(del_list)
    pseudo = float(n_valid) * full_sol.beta[None, :] - float(n_valid - 1) * del_arr
    mean_del = np.mean(del_arr, axis=0)
    centered = del_arr - mean_del[None, :]
    cov = ((n_valid - 1.0) / float(n_valid)) * (centered.T @ centered)

    se_list: List[Lifted[float]] = []
    status_list: List[UncertaintyStatus] = []
    for j in range(n_params):
        se_j, st_j = evaluate_se_from_variance(float(cov[j, j]))
        se_list.append(se_j)
        status_list.append(st_j)

    overall_status = (
        UncertaintyStatus.ESTIMATED
        if all(st == UncertaintyStatus.ESTIMATED for st in status_list)
        else (
            UncertaintyStatus.NUMERICALLY_INVALID
            if any(st == UncertaintyStatus.NUMERICALLY_INVALID for st in status_list)
            else UncertaintyStatus.DEGENERATE
        )
    )
    return JackknifeResult(
        full_estimate=full_sol.beta,
        delete_estimates=del_arr,
        pseudo_values=pseudo,
        covariance=cov,
        standard_errors=tuple(se_list),
        se_statuses=tuple(status_list),
        block_ids=tuple(valid_names),
        n_requested_blocks=n_req,
        n_valid_blocks=n_valid,
        failed_blocks=tuple(failed_names),
        estimator_id=estimator_id,
        weighting_policy="fixed_wls",
        status=overall_status,
        block_definition_hash=blk_hash,
    )
