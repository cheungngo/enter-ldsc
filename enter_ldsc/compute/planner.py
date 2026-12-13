"""Resource & memory planner for exact windowed vs random-projection LD computation (EL-013)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from enter_ldsc.types import LDComputationMode


@dataclass(frozen=True)
class ResourcePlan:
    """Explicit compute and memory plan for LD score computation."""

    n_samples: int
    n_snps: int
    n_annotations: int
    n_probes: int
    recommended_mode: LDComputationMode
    chunk_size: int
    probe_batch_size: int
    dense_r_matrix_mb: float
    planned_peak_mb: float
    memory_budget_mb: float
    fits_memory_budget: bool
    notes: str


def plan_ld_computation(
    n_samples: int,
    n_snps: int,
    n_annotations: int = 1,
    n_probes: int = 128,
    avg_window_snps: int = 500,
    memory_budget_mb: float = 512.0,
    requested_mode: Optional[LDComputationMode] = None,
) -> ResourcePlan:
    """Estimate memory footprint and select chunk/batch sizes to avoid O(M^2) allocation."""
    if n_samples <= 0 or n_snps <= 0 or n_annotations <= 0:
        raise ValueError("n_samples, n_snps, and n_annotations must be positive.")

    bytes_per_f64 = 8.0
    mb = 1024.0 * 1024.0
    dense_r_mb = (float(n_snps) * float(n_snps) * bytes_per_f64) / mb
    genotype_mb = (float(n_samples) * float(n_snps) * bytes_per_f64) / mb

    if requested_mode is not None:
        mode = requested_mode
    elif n_snps <= 2000 and dense_r_mb <= 0.25 * memory_budget_mb:
        mode = LDComputationMode.EXACT_WINDOWED
    elif avg_window_snps <= 2000:
        mode = LDComputationMode.EXACT_WINDOWED
    else:
        mode = LDComputationMode.RANDOM_PROJECTION

    # Choose chunk_size so chunk_size * (chunk_size + 2 * avg_window_snps) * 8 bytes stays well under budget
    avail_mb = max(memory_budget_mb - genotype_mb, 32.0)
    target_chunk_bytes = avail_mb * 0.25 * mb
    est_width = max(avg_window_snps * 2, 256)
    chunk_size = int(max(64, min(n_snps, target_chunk_bytes / (est_width * bytes_per_f64))))
    chunk_size = min(chunk_size, 1024)

    # Choose probe batch size so (n_snps * probe_batch_size) * 8 bytes stays bounded
    probe_batch_size = int(max(8, min(n_probes, (avail_mb * 0.25 * mb) / max(n_snps * bytes_per_f64, 1.0))))
    probe_batch_size = min(probe_batch_size, n_probes)

    if mode == LDComputationMode.EXACT_WINDOWED:
        working_mb = (float(chunk_size) * float(min(n_snps, chunk_size + 2 * avg_window_snps)) * bytes_per_f64) / mb
        planned_peak = genotype_mb + working_mb * 2.0
        notes = (
            f"Chunked exact windowed LD avoids {dense_r_mb:.1f} MB dense M x M matrix; "
            f"using chunk_size={chunk_size}."
        )
    else:
        working_mb = (
            (float(n_samples) * float(probe_batch_size) + float(n_snps) * float(probe_batch_size))
            * bytes_per_f64
            / mb
        )
        planned_peak = genotype_mb + working_mb * 2.0
        notes = (
            f"Batched random-projection LD avoids {dense_r_mb:.1f} MB dense M x M matrix; "
            f"using probe_batch_size={probe_batch_size} across {n_probes} probes."
        )

    return ResourcePlan(
        n_samples=int(n_samples),
        n_snps=int(n_snps),
        n_annotations=int(n_annotations),
        n_probes=int(n_probes),
        recommended_mode=mode,
        chunk_size=chunk_size,
        probe_batch_size=probe_batch_size,
        dense_r_matrix_mb=float(dense_r_mb),
        planned_peak_mb=float(planned_peak),
        memory_budget_mb=float(memory_budget_mb),
        fits_memory_budget=bool(planned_peak <= memory_budget_mb),
        notes=notes,
    )
