"""End-to-end audited Enter-LDSC five-stage pipeline orchestrator (v2.0.0).

Executes Stages 1 -> 5 in deterministic topological order (VII-J DAG), records every
Result[T] in an X-Form-Index-v4 Merkle ledger, verifies BAR_INCREMENT == 0 via Oai280-C,
and writes transactional output bundles (ledger.json, oai280c_verification.json,
report.html, checksums.sha256, COMPLETE sentinel) when `output_dir` is provided.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from enter_ldsc.governance.ledger import (
    MerkleLedger,
    Oai280CVerificationReport,
    verify_bar_increment_gate,
)
from enter_ldsc.ld.summit_rp import SummitLDResult, compute_summit_rp_ld_scores
from enter_ldsc.pair.ldspec_cancel import build_pair_score_design, fit_ldspec_pair_ldsc
from enter_ldsc.pleiotropy.phbc_jpep import fit_jpep_epigenomic_partition, fit_phbc_pleiotropy
from enter_ldsc.regress.segmented_ims import fit_ldsc_pp_segmented
from enter_ldsc.survival.aft_chrono import fit_aft_ldsc_h2
from enter_ldsc.types import (
    BAR_INCREMENT,
    EvidenceScale,
    LedgerOrientation,
    Lifted,
    MissingReason,
)
from enter_ldsc.visualization.report import generate_html_report


@dataclass(frozen=True)
class PipelineRunOutput:
    """Complete verified output of an end-to-end Enter-LDSC five-stage run."""

    run_id: str
    merkle_root: str
    oai280c_report: Oai280CVerificationReport
    ledger_dict: Dict[str, Any]
    ledger_path: Optional[Path] = None
    report_path: Optional[Path] = None
    checksums_path: Optional[Path] = None
    complete_sentinel_path: Optional[Path] = None
    bar_increment: int = BAR_INCREMENT


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle_integrity(bundle_dir: Union[str, Path]) -> Dict[str, Any]:
    """Verify transactional output bundle: COMPLETE sentinel, checksums.sha256, and Oai280-C ledger."""
    bdir = Path(bundle_dir)
    sentinel = bdir / "COMPLETE"
    checksums_file = bdir / "checksums.sha256"
    ledger_file = bdir / "ledger.json"

    errors: List[str] = []
    if not sentinel.exists():
        errors.append("Missing COMPLETE sentinel file.")
    if not checksums_file.exists():
        errors.append("Missing checksums.sha256 manifest.")
    if not ledger_file.exists():
        errors.append("Missing ledger.json.")

    checked_files = 0
    if checksums_file.exists():
        for line in checksums_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"Malformed checksum line: {line!r}")
                continue
            expected_hex, rel_name = parts
            target = bdir / rel_name
            if not target.exists():
                errors.append(f"Checksum target missing: {rel_name}")
            else:
                actual_hex = _file_sha256(target)
                if actual_hex != expected_hex:
                    errors.append(f"Checksum mismatch for {rel_name}")
                checked_files += 1

    oai_passed = False
    if ledger_file.exists():
        ledger_dict = json.loads(ledger_file.read_text(encoding="utf-8"))
        rep = verify_bar_increment_gate(ledger_dict)
        oai_passed = rep.passed
        if not rep.passed:
            errors.extend(rep.violations)

    return {
        "passed": bool(len(errors) == 0 and oai_passed),
        "checked_files": checked_files,
        "oai280c_passed": oai_passed,
        "errors": errors,
    }


def run_synthetic_five_stage_pipeline(
    run_id: str = "enter-ldsc-demo",
    n_samples: int = 240,
    n_snps: int = 160,
    seed: int = 2026,
    output_dir: Optional[Union[str, Path]] = None,
) -> PipelineRunOutput:
    """Run all five certified Enter-LDSC stages on a deterministic synthetic cohort."""
    rng = np.random.default_rng(seed)

    # Generate structured multi-ancestry genotypes with local + long-range LD
    latent = rng.standard_normal((n_samples, 6))
    loadings = rng.normal(0.0, 0.35, size=(6, n_snps))
    raw_g = latent @ loadings + rng.standard_normal((n_samples, n_snps))
    for j in range(1, n_snps):
        raw_g[:, j] = 0.55 * raw_g[:, j - 1] + np.sqrt(1.0 - 0.55 ** 2) * raw_g[:, j]
    genotypes = (raw_g > -0.4).astype(np.float64) + (raw_g > 0.7).astype(np.float64)
    positions = np.arange(n_snps, dtype=np.float64) * 5_000.0

    ledger = MerkleLedger(run_id=run_id)

    # Stage 1: SUMMIT+ Paving-Certified Random-Projection LD (with empirical validation)
    stage1 = compute_summit_rp_ld_scores(
        genotypes=genotypes,
        n_pcs=3,
        n_probes=64,
        n_replicates=2,
        probe_family="sylvester_hadamard",
        seed=seed,
    )
    ledger.append_result("stage1_summit_rp", stage1, depends_on=())
    s1_val = stage1.value
    assert isinstance(s1_val, SummitLDResult)
    ld_rp = np.maximum(s1_val.ld_scores[:, 0], 1.0)

    # Stage 2: LDSC++ IMS-Localized Segmented & Continuous INFO-Weighted WLS
    n_gwas = np.full(n_snps, 40_000.0, dtype=np.float64)
    info_raw = rng.uniform(0.45, 0.99, size=n_snps)
    info_lifted = [
        Lifted.missing(MissingReason.MISSING_INFO_SCORE, detail="Synthetic missing INFO")
        if idx % 37 == 0
        else Lifted.observed(float(val), witness={"snp_idx": idx})
        for idx, val in enumerate(info_raw)
    ]
    true_h2 = 0.28
    expected_chi2 = 1.0 + (n_gwas * true_h2 / float(n_snps)) * info_raw * ld_rp
    chi2_obs = rng.chisquare(df=1, size=n_snps) * expected_chi2
    chi2_obs[15] *= 25.0

    stage2 = fit_ldsc_pp_segmented(
        chi2=chi2_obs,
        ld_scores=ld_rp,
        n_sample=n_gwas,
        info_scores=info_lifted,
        m_total=float(n_snps),
        n_segments=4,
        n_blocks=32,
    )
    ledger.append_result("stage2_ldsc_pp_ims", stage2, depends_on=("stage1_summit_rp",))

    # Stage 3: Dual-Ledger Chrono-AFT Survival LDSC
    censoring = 0.40
    n_aft_total = np.full(n_snps, 35_000.0, dtype=np.float64)
    n_aft_eff = n_aft_total * (1.0 - censoring)
    chi2_aft = rng.chisquare(df=1, size=n_snps) * (1.0 + (n_aft_eff * 0.22 / float(n_snps)) * ld_rp)
    stage3 = fit_aft_ldsc_h2(
        chi2=chi2_aft,
        ld_scores=ld_rp,
        n_total=n_aft_total,
        censoring_rate=censoring,
        orientation=LedgerOrientation.PROSPECTIVE_HAZARD,
        distribution="weibull",
        m_total=float(n_snps),
        n_blocks=32,
    )
    ledger.append_result("stage3_aft_chrono", stage3, depends_on=("stage1_summit_rp",))

    # Stage 4: LDSPEC+ Sign-Cancellation & Holonomy Pair-LDSC (carrying real PairScoreDesign)
    x_std = (genotypes - np.mean(genotypes, axis=0)) / np.maximum(np.std(genotypes, axis=0, ddof=1), 1e-8)
    r_mat = (x_std.T @ x_std) / float(n_samples - 1)
    pair_design = build_pair_score_design(
        ld_matrix=r_mat,
        positions=positions,
        pair_distance_bins=((0.0, 15_000.0),),
    )
    chi2_pair = np.maximum(
        1.0
        + n_gwas * (0.0015 * pair_design.ld_single - 0.00018 * pair_design.ld_pair[:, 0])
        + rng.normal(0.0, 0.25, size=n_snps),
        0.05,
    )
    stage4 = fit_ldspec_pair_ldsc(
        chi2=chi2_pair,
        n_sample=n_gwas,
        n_blocks=6,
        pair_design=pair_design,
    )
    ledger.append_result("stage4_ldspec_pair", stage4, depends_on=("stage1_summit_rp",))

    # Stage 5: PHBC & J-PEP Subspace-Certified Pleiotropy & Epigenomic Partitioning
    stage5_phbc = fit_phbc_pleiotropy(
        h2_target=0.30,
        gcov_target_aux=np.array([0.09, 0.06, 0.04]),
        gcov_aux_aux=np.array(
            [
                [0.24, 0.05, 0.02],
                [0.05, 0.20, 0.03],
                [0.02, 0.03, 0.18],
            ]
        ),
        aux_trait_names=("Aux_MDD", "Aux_SCZ", "Aux_Cognition"),
        input_scale=EvidenceScale.LIABILITY,
    )
    ledger.append_result("stage5_phbc", stage5_phbc, depends_on=("stage2_ldsc_pp_ims",))

    # Non-collinear epigenomic annotations (EL-020 / EL-023: distinct SNP memberships)
    idx_arr = np.arange(n_snps)
    m_enh = (idx_arr % 3 == 0).astype(np.float64)
    m_pro = (idx_arr % 3 == 1).astype(np.float64)
    m_bg = (idx_arr % 3 == 2).astype(np.float64)
    ann_weights = np.column_stack(
        [
            ld_rp * (0.1 + 0.9 * m_enh),
            ld_rp * (0.1 + 0.9 * m_pro),
            ld_rp * (0.1 + 0.9 * m_bg),
        ]
    )
    stage5_jpep = fit_jpep_epigenomic_partition(
        chi2=chi2_obs,
        ld_annotations=ann_weights,
        n_sample=n_gwas,
        m_per_annotation=np.array([float(np.sum(m_enh)), float(np.sum(m_pro)), float(np.sum(m_bg))]),
        annotation_names=("Brain_Enhancer", "Glia_Promoter", "Background"),
        input_scale=EvidenceScale.LIABILITY,
    )
    ledger.append_result("stage5_jpep", stage5_jpep, depends_on=("stage2_ldsc_pp_ims", "stage5_phbc"))

    ledger_dict = ledger.to_dict()
    oai280c = verify_bar_increment_gate(ledger_dict)

    out_path: Optional[Path] = None
    report_path: Optional[Path] = None
    checksums_path: Optional[Path] = None
    sentinel_path: Optional[Path] = None

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = ledger.write_atomic(out_dir / "ledger.json")
        oai_path = out_dir / "oai280c_verification.json"
        oai_path.write_text(
            json.dumps(
                {
                    "passed": oai280c.passed,
                    "n_entries_checked": oai280c.n_entries_checked,
                    "bar_increment_global": oai280c.bar_increment_global,
                    "merkle_root": ledger.merkle_root,
                    "merkle_root_valid": oai280c.merkle_root_valid,
                    "dag_acyclic": oai280c.dag_acyclic,
                    "schema_valid": oai280c.schema_valid,
                    "unique_step_ids": oai280c.unique_step_ids,
                    "violations": list(oai280c.violations),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        report_path = out_dir / "report.html"
        generate_html_report(ledger_dict, output_path=report_path)

        # Write deterministic checksums.sha256 and COMPLETE sentinel
        checksum_lines = [
            f"{_file_sha256(p)}  {p.name}"
            for p in (out_path, oai_path, report_path)
        ]
        checksums_path = out_dir / "checksums.sha256"
        checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

        sentinel_path = out_dir / "COMPLETE"
        sentinel_path.write_text(f"run_id={run_id}\nmerkle_root={ledger.merkle_root}\n", encoding="utf-8")

    return PipelineRunOutput(
        run_id=run_id,
        merkle_root=ledger.merkle_root,
        oai280c_report=oai280c,
        ledger_dict=ledger_dict,
        ledger_path=out_path,
        report_path=report_path,
        checksums_path=checksums_path,
        complete_sentinel_path=sentinel_path,
    )
