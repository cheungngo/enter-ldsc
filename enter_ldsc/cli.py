"""Command-line interface (`enter-ldsc`) for the Enter-LDSC v3.0.0 audited genomic engine.

Upgraded for v3.0.0 (ENTER-SIS 2.0 / Study 103E):
  - `h2` defaults to `--mode classical` (CBIIT two-step parity), supports explicit `--ld-col`
    selection (no silent column 0), and enforces explicit `--m-file` unless `--allow-inferred-m`.
  - `rg` performs signed allele harmonization via `harmonize_trait_pair` (EL-001).
  - `summit-ld` exports `.l2.ldscore.gz` and `.l2.M` when `--out` is specified.
  - Preserves v2.x subcommands: `doctor`, `plan`, `harmonize`, `report`, `verify-ledger`,
    `replay`, `truth-table`, and `readiness`.
  - Adds ENTER-SIS 2.0 subcommands (Section 14.2): `audit-annotations`, `validate-reference`,
    `audit-null`, `audit-overlap`, and `compare-engines`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from enter_ldsc import ENTER_CORE_VERSION, ENTER_CORE_WIRED, __version__
from enter_ldsc.compute.planner import plan_ld_computation
from enter_ldsc.enrichment_engines import (
    BinningMode,
    EnrichmentEngine,
    assert_engine_claim_compatible,
    validate_ld_reference_usage,
)
from enter_ldsc.governance.ast_guard import lint_directory
from enter_ldsc.governance.ledger import verify_bar_increment_gate, verify_canonical_replay
from enter_ldsc.governance.negative_controls import (
    run_monte_carlo_calibration,
    run_vpvnp_bridge0_suite,
)
from enter_ldsc.governance.readiness import evaluate_release_readiness
from enter_ldsc.governance.sheet_registry import SHEET_CLUSTERS, audit_sheet_registry
from enter_ldsc.governance.truth_table import verify_exhaustive_truth_table
from enter_ldsc.io.cbiit_compat import read_ldscores, read_plink_bed, read_sumstats
from enter_ldsc.io.harmonize import harmonize_trait_pair
from enter_ldsc.ld.summit_rp import SummitLDResult, compute_summit_rp_ld_scores
from enter_ldsc.null_and_influence import (
    GeneFeatureRecord,
    ReplacementPolicy,
    compare_null_models,
    run_matched_null_enrichment,
)
from enter_ldsc.pipeline import run_synthetic_five_stage_pipeline, verify_bundle_integrity
from enter_ldsc.regress.segmented_ims import (
    fit_ldsc_pp_segmented,
    ldsc_h2_baseline,
    ldsc_rg_baseline,
)
from enter_ldsc.replication_and_chrx import (
    GWASStudyMetadata,
    ReplicationClassification,
    ReplicationGateway,
)
from enter_ldsc.stratified import (
    AnnotationDefinition,
    OverlapPolicy,
    SelectionIndependence,
)
from enter_ldsc.survival.aft_chrono import fit_aft_ldsc_h2
from enter_ldsc.types import BAR_INCREMENT, LedgerOrientation, RegressionMode, serialize_value
from enter_ldsc.visualization.report import generate_html_report


def _load_structured_file(path_str: str) -> Dict[str, Any]:
    """Load a JSON or YAML study/results file cleanly."""
    p = Path(path_str)
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load .yaml/.yml files; use JSON or install pyyaml.") from exc
        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected top-level mapping in {path_str}, got {type(loaded).__name__}")
    return loaded


def _align_sumstats_and_ld(
    sumstats_path: str,
    ld_path: str,
    m_path: Optional[str] = None,
    ld_col: Optional[str] = None,
    allow_inferred_m: bool = False,
):
    ss = read_sumstats(sumstats_path)
    ld = read_ldscores(ld_path, m_path=m_path)
    ld_vec_all, col_idx = ld.select_column(ld_col)
    ld_map = {snp: idx for idx, snp in enumerate(ld.snp)}

    z_vals: List[float] = []
    n_vals: List[float] = []
    ld_vals: List[float] = []
    info_lifted = []
    for i, snp in enumerate(ss.snp):
        if snp not in ld_map:
            continue
        if ss.z[i].is_missing or ss.n[i].is_missing:
            continue
        z_vals.append(ss.z[i].unwrap())
        n_vals.append(ss.n[i].unwrap())
        ld_vals.append(float(ld_vec_all[ld_map[snp]]))
        info_lifted.append(ss.info[i])

    m_total: Optional[float] = None
    if ld.m_total is not None:
        m_total = float(ld.m_total[col_idx])
    elif allow_inferred_m:
        m_total = float(len(ld_vals))
    return (
        np.array(z_vals, dtype=np.float64),
        np.array(n_vals, dtype=np.float64),
        np.array(ld_vals, dtype=np.float64),
        info_lifted,
        m_total,
    )


def _cmd_h2(args: argparse.Namespace) -> int:
    z, n_vec, ld, info_lifted, m_tot = _align_sumstats_and_ld(
        args.sumstats,
        args.ld,
        m_path=args.m_file,
        ld_col=args.ld_col,
    )
    if args.mode == "segmented":
        res = fit_ldsc_pp_segmented(
            chi2=z * z,
            ld_scores=ld,
            n_sample=n_vec,
            info_scores=info_lifted,
            m_total=m_tot,
            n_segments=args.segments,
        )
    else:
        reg_mode = (
            RegressionMode.CLASSICAL_LDSC
            if args.mode in ("classical", "two_step")
            else RegressionMode.CBIIT_COMPATIBLE
        )
        res = ldsc_h2_baseline(
            chi2=z * z,
            ld_scores=ld,
            n_sample=n_vec,
            m_total=m_tot,
            mode=reg_mode,
        )
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_rg(args: argparse.Namespace) -> int:
    ss1 = read_sumstats(args.sumstats1)
    ss2 = read_sumstats(args.sumstats2)
    ld = read_ldscores(args.ld, m_path=args.m_file)
    ld_vec_all, col_idx = ld.select_column(args.ld_col)

    harm_res = harmonize_trait_pair(ss1, ss2, ld_table=ld, ld_col_index=col_idx)
    if not harm_res.ok or harm_res.value is None:
        print(json.dumps(serialize_value(harm_res.to_dict()), indent=2))
        return 1

    pair = harm_res.value
    m_tot: Optional[float] = float(ld.m_total[col_idx]) if ld.m_total is not None else None
    res = ldsc_rg_baseline(
        z1=pair.z1,
        z2=pair.z2,
        ld_scores=pair.ld_scores if pair.ld_scores is not None else ld_vec_all[: len(pair.z1)],
        n1=pair.n1,
        n2=pair.n2,
        m_total=m_tot,
    )
    out = serialize_value(res.to_dict())
    out["harmonization"] = serialize_value(pair.alignment_report)
    print(json.dumps(out, indent=2))
    return 0 if res.ok else 1


def _cmd_summit_ld(args: argparse.Namespace) -> int:
    plink = read_plink_bed(args.bfile)
    res = compute_summit_rp_ld_scores(
        genotypes=plink.genotypes,
        n_pcs=args.pcs,
        n_probes=args.probes,
        n_replicates=args.replicates,
        probe_family=args.probe_family,
        seed=args.seed,
    )
    written_files: List[str] = []
    if args.out and res.ok and isinstance(res.value, SummitLDResult):
        out_prefix = Path(args.out)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        ldscore_path = Path(f"{out_prefix}.l2.ldscore.gz")
        m_path = Path(f"{out_prefix}.l2.M")
        s1 = res.value
        with gzip.open(ldscore_path, "wt", encoding="utf-8") as gz:
            gz.write("CHR\tSNP\tBP\tL2\n")
            for idx, snp_id in enumerate(plink.snp):
                chr_val = plink.chrom[idx]
                bp_val = plink.bp[idx]
                l2_val = float(s1.ld_scores[idx, 0])
                gz.write(f"{chr_val}\t{snp_id}\t{bp_val}\t{l2_val:.6f}\n")
        m_valid = int(np.sum(s1.valid_snp_mask))
        m_path.write_text(f"{m_valid}\n", encoding="utf-8")
        written_files.extend([str(ldscore_path), str(m_path)])

    summary = {
        "stage": res.stage,
        "ok": res.ok,
        "n_snps": len(plink.snp),
        "n_samples": len(plink.sample_ids),
        "written_files": written_files,
        "certificates": serialize_value(res.certificates),
        "flags": [f.to_dict() for f in res.flags],
    }
    print(json.dumps(summary, indent=2))
    return 0 if res.ok else 1


def _cmd_aft(args: argparse.Namespace) -> int:
    z, n_vec, ld, _, m_tot = _align_sumstats_and_ld(
        args.sumstats,
        args.ld,
        m_path=args.m_file,
        ld_col=args.ld_col,
    )
    orient = (
        LedgerOrientation.PROSPECTIVE_HAZARD
        if args.orientation == "prospective"
        else LedgerOrientation.RETROSPECTIVE_ASCERTAINMENT
    )
    res = fit_aft_ldsc_h2(
        chi2=z * z,
        ld_scores=ld,
        n_total=n_vec,
        censoring_rate=args.censoring_rate,
        orientation=orient,
        distribution=args.distribution,
        shape_k=args.shape_k,
        m_total=m_tot,
    )
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_harmonize(args: argparse.Namespace) -> int:
    ss1 = read_sumstats(args.sumstats1)
    ss2 = read_sumstats(args.sumstats2)
    ld = read_ldscores(args.ld) if args.ld else None
    res = harmonize_trait_pair(ss1, ss2, ld_table=ld)
    print(json.dumps(serialize_value(res.to_dict()), indent=2))
    return 0 if res.ok else 1


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = plan_ld_computation(
        n_samples=args.n_samples,
        n_snps=args.n_snps,
        n_annotations=args.n_annotations,
        n_probes=args.probes,
        memory_budget_mb=args.memory_mb,
    )
    print(json.dumps(serialize_value(plan), indent=2))
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import scipy

    info = {
        "enter_ldsc_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "enter_core_wired": ENTER_CORE_WIRED,
        "enter_core_version": ENTER_CORE_VERSION,
        "bar_increment": BAR_INCREMENT,
        "platform": platform.platform(),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    violations = lint_directory(args.target)
    if violations:
        for v in violations:
            print(f"{v.file_path}:{v.line} [{v.rule}] {v.message}", file=sys.stderr)
        print(f"FAILED: {len(violations)} AST governance violation(s) found.", file=sys.stderr)
        return 1
    print(f"PASSED: 0 AST violations under {args.target} (BAR_INCREMENT={BAR_INCREMENT}, bot_MISS!=0.0).")
    return 0


def _cmd_verify_controls(args: argparse.Namespace) -> int:
    report = run_vpvnp_bridge0_suite(seed=args.seed)
    for case in report.cases:
        status = "PASS" if case.passed else "FAIL"
        print(f"[{status}] {case.name} ({case.sheet_id}): {case.detail}")
    print(f"VPVNP-Bridge-0 summary: {report.n_passed}/{report.n_total} passed.")
    if args.calibrate:
        cal = run_monte_carlo_calibration(n_replicates=args.replicates, seed=args.seed)
        print(
            f"Monte Carlo Null Calibration (n={cal.n_replicates}): "
            f"bias={cal.bias:.4f}, rmse={cal.rmse:.4f}, se_ratio={cal.se_ratio:.2f}, "
            f"cov95={cal.coverage_95:.2f}, zero_fp_ub95={cal.zero_fp_upper_bound_95:.3f}"
        )
        return 0 if (report.passed and cal.calibrated) else 1
    return 0 if report.passed else 1


def _cmd_audit_sheets(args: argparse.Namespace) -> int:
    summary = audit_sheet_registry(row_manifest_csv=args.manifest)
    if args.json:
        print(json.dumps({"summary": summary, "clusters": [serialize_value(c) for c in SHEET_CLUSTERS]}, indent=2))
    else:
        print(
            f"Enter-LDSC Sheet Registry: {summary['total_accounted']}/{summary['expected_total']} "
            f"[{summary['verification_level']}] "
            f"(active={summary['active_mapped_records']}, quarantined={summary['quarantined_records']}, "
            f"public_subtotal={summary['public_catalog_subtotal']}, aux_delta={summary['auxiliary_unlisted_excerpt_delta']})"
        )
        for c in SHEET_CLUSTERS:
            print(f"  - {c.cluster_id:8s} | {c.record_count:4d} | {c.disposition.value:14s} | {c.title}")
    if args.strict and not summary["aggregate_counts_match"]:
        return 1
    return 0


def _cmd_truth_table(_args: argparse.Namespace) -> int:
    rep = verify_exhaustive_truth_table()
    print(json.dumps(serialize_value(rep), indent=2))
    return 0 if rep.passed else 1


def _cmd_readiness(args: argparse.Namespace) -> int:
    card = evaluate_release_readiness(calibration_replicates=args.replicates, seed=args.seed)
    payload = serialize_value(card)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if card.overall_passed else 1


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    p = Path(args.path)
    if p.is_dir():
        res = verify_bundle_integrity(p)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    ledger_dict = json.loads(p.read_text(encoding="utf-8"))
    rep = verify_bar_increment_gate(ledger_dict)
    print(json.dumps(serialize_value(rep), indent=2))
    return 0 if rep.passed else 1


def _cmd_replay(args: argparse.Namespace) -> int:
    left = json.loads(Path(args.left).read_text(encoding="utf-8"))
    right = json.loads(Path(args.right).read_text(encoding="utf-8"))
    rep = verify_canonical_replay(left, right)
    print(json.dumps(serialize_value(rep), indent=2))
    return 0 if rep.identical_scientific_root else 1


def _cmd_report(args: argparse.Namespace) -> int:
    ledger_dict = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    generate_html_report(ledger_dict, output_path=args.out)
    print(f"Wrote diagnostic HTML report (Panels A-H) to {args.out}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out = run_synthetic_five_stage_pipeline(
        run_id=args.run_id,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "version": __version__,
                "enter_core_wired": ENTER_CORE_WIRED,
                "enter_core_version": ENTER_CORE_VERSION,
                "run_id": out.run_id,
                "merkle_root": out.merkle_root,
                "oai280c_passed": out.oai280c_report.passed,
                "n_entries": out.oai280c_report.n_entries_checked,
                "bar_increment": out.bar_increment,
                "ledger_path": str(out.ledger_path) if out.ledger_path else None,
                "report_path": str(out.report_path) if out.report_path else None,
                "checksums_path": str(out.checksums_path) if out.checksums_path else None,
            },
            indent=2,
        )
    )
    return 0 if out.oai280c_report.passed else 1


# ---------------------------------------------------------------------------
# v3.0.0 ENTER-SIS 2.0 CLI subcommands (Section 14.2)
# ---------------------------------------------------------------------------


def _cmd_audit_annotations(args: argparse.Namespace) -> int:
    cfg = _load_structured_file(args.config)
    raw_annots = cfg["annotations"] if "annotations" in cfg else []
    audited: List[Dict[str, Any]] = []
    any_block = False

    for item in raw_annots:
        sel_ind_raw = item["selection_independence"] if "selection_independence" in item else "unknown"
        ov_raw = item["overlap_policy"] if "overlap_policy" in item else "allow_overlap_joint_model"
        excl = tuple(item["excluded_regions"]) if "excluded_regions" in item else ()
        adef = AnnotationDefinition(
            name=str(item["name"]) if "name" in item else "",
            version=str(item["version"]) if "version" in item else "",
            construction_method=str(item["construction_method"]) if "construction_method" in item else "",
            genomic_build=str(item["genomic_build"]) if "genomic_build" in item else "",
            gene_source=str(item["gene_source"]) if "gene_source" in item else "",
            gene_selection_basis=str(item["gene_selection_basis"]) if "gene_selection_basis" in item else "",
            selection_independence=SelectionIndependence(sel_ind_raw),
            interval_definition=str(item["interval_definition"]) if "interval_definition" in item else "",
            ancestry=str(item["ancestry"]) if "ancestry" in item else "",
            reference_panel=str(item["reference_panel"]) if "reference_panel" in item else "",
            overlap_policy=OverlapPolicy(ov_raw),
            excluded_regions=excl,
            scientific_scope=str(item["scientific_scope"]) if "scientific_scope" in item else "",
            is_baseline=bool(item["is_baseline"]) if "is_baseline" in item else False,
        )
        fl = adef.validate()
        blocked = any(f.severity == "BLOCK" for f in fl)
        if blocked:
            any_block = True
        audited.append(
            {
                "name": adef.name,
                "passed": not blocked,
                "flags": [f.to_dict() for f in fl],
            }
        )

    payload = {
        "command": "audit-annotations",
        "version": __version__,
        "n_annotations": len(audited),
        "passed": (len(audited) > 0) and (not any_block),
        "bar_increment": BAR_INCREMENT,
        "annotations": audited,
    }
    print(json.dumps(serialize_value(payload), indent=2))
    return 0 if payload["passed"] else 1


def _cmd_validate_reference(args: argparse.Namespace) -> int:
    cfg = _load_structured_file(args.config)
    ref_panel = cfg["reference_panel"] if "reference_panel" in cfg else None
    filename_hint = bool(cfg["filename_hint_only"]) if "filename_hint_only" in cfg else False
    ld_scores_arr = np.asarray(cfg["ld_scores"], dtype=np.float64) if ("ld_scores" in cfg and cfg["ld_scores"] is not None) else None
    ld_blocks = cfg["ld_block_ids"] if ("ld_block_ids" in cfg and cfg["ld_block_ids"] is not None) else None
    r_mat = np.asarray(cfg["r_matrix"], dtype=np.float64) if ("r_matrix" in cfg and cfg["r_matrix"] is not None) else None

    audit = validate_ld_reference_usage(
        reference_panel=ref_panel,
        ld_scores=ld_scores_arr,
        ld_block_ids=ld_blocks,
        r_matrix=r_mat,
        filename_hint_only=filename_hint,
    )
    payload = {
        "command": "validate-reference",
        "version": __version__,
        "passed": audit.ld_data_validated,
        "bar_increment": BAR_INCREMENT,
        "ld_audit": serialize_value(audit),
    }
    print(json.dumps(payload, indent=2))
    return 0 if audit.ld_data_validated else 1


def _cmd_audit_null(args: argparse.Namespace) -> int:
    cfg = _load_structured_file(args.results)
    null_audit_obj = None
    null_res_dict: Optional[Dict[str, Any]] = None

    if "targets" in cfg and "background" in cfg:
        targets = [
            GeneFeatureRecord(
                gene_id=str(r["gene_id"]),
                chi2_stat=float(r["chi2_stat"]),
                gene_length=float(r["gene_length"]),
                n_variants=int(r["n_variants"]),
                mean_ld_score=float(r["mean_ld_score"]),
                chrom=str(r["chrom"]) if "chrom" in r else "1",
                ld_block_id=str(r["ld_block_id"]) if ("ld_block_id" in r and r["ld_block_id"] is not None) else None,
            )
            for r in cfg["targets"]
        ]
        background = [
            GeneFeatureRecord(
                gene_id=str(r["gene_id"]),
                chi2_stat=float(r["chi2_stat"]),
                gene_length=float(r["gene_length"]),
                n_variants=int(r["n_variants"]),
                mean_ld_score=float(r["mean_ld_score"]),
                chrom=str(r["chrom"]) if "chrom" in r else "1",
                ld_block_id=str(r["ld_block_id"]) if ("ld_block_id" in r and r["ld_block_id"] is not None) else None,
            )
            for r in cfg["background"]
        ]
        n_perm = int(cfg["n_permutations"]) if "n_permutations" in cfg else 200
        policy_raw = str(cfg["replacement_policy"]) if "replacement_policy" in cfg else "without_replacement"
        seed = int(cfg["seed"]) if "seed" in cfg else 42
        min_bg = int(cfg["min_eligible_background"]) if "min_eligible_background" in cfg else 250
        res = run_matched_null_enrichment(
            targets=targets,
            background=background,
            n_permutations=n_perm,
            replacement_policy=ReplacementPolicy(policy_raw),
            seed=seed,
            min_eligible_background=min_bg,
        )
        null_res_dict = serialize_value(res.to_dict())
        if res.ok and not isinstance(res.value, type(None)):
            null_audit_obj = res.value

    comp_dict: Optional[Dict[str, Any]] = None
    ceiling = False
    if "parametric_p" in cfg or "empirical_p" in cfg:
        p_param = float(cfg["parametric_p"]) if ("parametric_p" in cfg and cfg["parametric_p"] is not None) else None
        p_emp = float(cfg["empirical_p"]) if ("empirical_p" in cfg and cfg["empirical_p"] is not None) else None
        n_perm_c = int(cfg["n_permutations"]) if "n_permutations" in cfg else 1000
        locus_dom = bool(cfg["locus_dominated"]) if "locus_dominated" in cfg else False
        comp = compare_null_models(
            parametric_p=p_param,
            empirical_p=p_emp,
            n_permutations=n_perm_c,
            matched_null_audit=null_audit_obj,  # type: ignore[arg-type]
            locus_dominated=locus_dom,
        )
        comp_dict = serialize_value(comp)
        ceiling = comp.evidence_ceiling_imposed

    support_ok = True if null_audit_obj is None else bool(getattr(null_audit_obj, "support_adequate", False))
    passed = support_ok and (not ceiling)
    payload = {
        "command": "audit-null",
        "version": __version__,
        "passed": passed,
        "bar_increment": BAR_INCREMENT,
        "matched_null": null_res_dict,
        "null_comparison": comp_dict,
    }
    print(json.dumps(serialize_value(payload), indent=2))
    return 0 if passed else 1


def _cmd_audit_overlap(args: argparse.Namespace) -> int:
    cfg = _load_structured_file(args.config)
    d_raw = cfg["discovery"]
    r_raw = cfg["replication"] if "replication" in cfg else None

    disc = GWASStudyMetadata(
        accession=str(d_raw["accession"]),
        phenotype=str(d_raw["phenotype"]),
        ancestry=str(d_raw["ancestry"]),
        genomic_build=str(d_raw["genomic_build"]),
        constituent_cohorts=tuple(d_raw["constituent_cohorts"]) if "constituent_cohorts" in d_raw else (),
        artifact_available=bool(d_raw["artifact_available"]) if "artifact_available" in d_raw else True,
        http_status=int(d_raw["http_status"]) if ("http_status" in d_raw and d_raw["http_status"] is not None) else None,
    )
    rep: Optional[GWASStudyMetadata] = None
    if r_raw is not None:
        rep = GWASStudyMetadata(
            accession=str(r_raw["accession"]),
            phenotype=str(r_raw["phenotype"]),
            ancestry=str(r_raw["ancestry"]),
            genomic_build=str(r_raw["genomic_build"]),
            constituent_cohorts=tuple(r_raw["constituent_cohorts"]) if "constituent_cohorts" in r_raw else (),
            artifact_available=bool(r_raw["artifact_available"]) if "artifact_available" in r_raw else True,
            http_status=int(r_raw["http_status"]) if ("http_status" in r_raw and r_raw["http_status"] is not None) else None,
        )

    gw = ReplicationGateway()
    res = gw.audit_replication(
        discovery=disc,
        replication=rep,
        discovery_effect=float(cfg["discovery_effect"]) if ("discovery_effect" in cfg and cfg["discovery_effect"] is not None) else None,
        replication_effect=float(cfg["replication_effect"]) if ("replication_effect" in cfg and cfg["replication_effect"] is not None) else None,
        replication_p=float(cfg["replication_p"]) if ("replication_p" in cfg and cfg["replication_p"] is not None) else None,
        claimed_independent=bool(cfg["claimed_independent"]) if "claimed_independent" in cfg else False,
    )
    audit_val = res.value
    is_ind = (
        res.ok
        and hasattr(audit_val, "classification")
        and audit_val.classification == ReplicationClassification.INDEPENDENT_REPLICATION  # type: ignore[union-attr]
    )
    payload = {
        "command": "audit-overlap",
        "version": __version__,
        "passed": bool(is_ind),
        "bar_increment": BAR_INCREMENT,
        "result": serialize_value(res.to_dict()),
    }
    print(json.dumps(payload, indent=2))
    return 0 if is_ind else 1


def _cmd_compare_engines(args: argparse.Namespace) -> int:
    cfg = _load_structured_file(args.results)
    runs = cfg["runs"] if "runs" in cfg else []
    checked: List[Dict[str, Any]] = []
    any_block = False

    for entry in runs:
        eng = EnrichmentEngine(str(entry["engine"]))
        bmode = BinningMode(str(entry["binning_mode"]))
        claim_h2 = bool(entry["claimed_partitioned_heritability"]) if "claimed_partitioned_heritability" in entry else False
        claim_ld = bool(entry["claimed_empirical_ld"]) if "claimed_empirical_ld" in entry else False
        h_label = str(entry["hypothesis_label"]) if ("hypothesis_label" in entry and entry["hypothesis_label"] is not None) else None
        fl = assert_engine_claim_compatible(
            engine=eng,
            binning_mode=bmode,
            claimed_partitioned_heritability=claim_h2,
            claimed_empirical_ld=claim_ld,
            hypothesis_label=h_label,
        )
        blocked = any(f.severity == "BLOCK" for f in fl)
        if blocked:
            any_block = True
        checked.append(
            {
                "engine": eng.value,
                "binning_mode": bmode.value,
                "enrichment_ratio": entry["enrichment_ratio"] if "enrichment_ratio" in entry else None,
                "compatible": not blocked,
                "flags": [f.to_dict() for f in fl],
            }
        )

    payload = {
        "command": "compare-engines",
        "version": __version__,
        "n_runs": len(checked),
        "passed": (len(checked) > 0) and (not any_block),
        "bar_increment": BAR_INCREMENT,
        "runs": checked,
    }
    print(json.dumps(serialize_value(payload), indent=2))
    return 0 if payload["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enter-ldsc",
        description="Enter-LDSC v3.0.0: Audited Python 3 Genomic LD Score Regression Engine (ENTER-SIS 2.0, BAR_INCREMENT=0).",
    )
    parser.add_argument("--version", action="version", version=f"enter-ldsc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_h2 = sub.add_parser("h2", help="Estimate univariate heritability (default: classical two-step CBIIT parity).")
    p_h2.add_argument("--sumstats", required=True)
    p_h2.add_argument("--ld", required=True)
    p_h2.add_argument("--m-file", default=None)
    p_h2.add_argument("--ld-col", default=None, help="Explicit LD score column name for multi-column LD tables.")
    p_h2.add_argument(
        "--mode",
        choices=("classical", "baseline", "two_step", "segmented"),
        default="classical",
    )
    p_h2.add_argument("--segments", type=int, default=8)
    p_h2.add_argument("--allow-inferred-m", action="store_true")
    p_h2.set_defaults(func=_cmd_h2)

    p_rg = sub.add_parser("rg", help="Estimate bivariate genetic covariance and genetic correlation with allele harmonization.")
    p_rg.add_argument("--sumstats1", required=True)
    p_rg.add_argument("--sumstats2", required=True)
    p_rg.add_argument("--ld", required=True)
    p_rg.add_argument("--m-file", default=None)
    p_rg.add_argument("--ld-col", default=None)
    p_rg.add_argument("--allow-inferred-m", action="store_true")
    p_rg.set_defaults(func=_cmd_rg)

    p_sum = sub.add_parser("summit-ld", help="Stage 1: SUMMIT+ random-projection LD scores from PLINK1 .bed.")
    p_sum.add_argument("--bfile", required=True, help="PLINK1 prefix (.bed/.bim/.fam)")
    p_sum.add_argument("--out", default=None, help="Output prefix for .l2.ldscore.gz and .l2.M")
    p_sum.add_argument("--pcs", type=int, default=5)
    p_sum.add_argument("--probes", type=int, default=128)
    p_sum.add_argument("--replicates", type=int, default=2)
    p_sum.add_argument(
        "--probe-family",
        choices=("rademacher", "sylvester_hadamard", "sylvester_hadamard_full", "sylvester_hadamard_tiled"),
        default="sylvester_hadamard",
    )
    p_sum.add_argument("--seed", type=int, default=42)
    p_sum.set_defaults(func=_cmd_summit_ld)

    p_aft = sub.add_parser("aft", help="Stage 3: Dual-Ledger Chrono-AFT survival LDSC.")
    p_aft.add_argument("--sumstats", required=True)
    p_aft.add_argument("--ld", required=True)
    p_aft.add_argument("--m-file", default=None)
    p_aft.add_argument("--ld-col", default=None)
    p_aft.add_argument("--censoring-rate", type=float, required=True)
    p_aft.add_argument("--shape-k", type=float, default=1.0)
    p_aft.add_argument("--orientation", choices=("prospective", "retrospective"), default="prospective")
    p_aft.add_argument("--distribution", choices=("weibull", "lognormal"), default="weibull")
    p_aft.add_argument("--allow-inferred-m", action="store_true")
    p_aft.set_defaults(func=_cmd_aft)

    p_harm = sub.add_parser("harmonize", help="Harmonize alleles between two GWAS summary statistics files.")
    p_harm.add_argument("--sumstats1", required=True)
    p_harm.add_argument("--sumstats2", required=True)
    p_harm.add_argument("--ld", default=None)
    p_harm.set_defaults(func=_cmd_harmonize)

    p_plan = sub.add_parser("plan", help="Estimate bounded-memory LD computation plan (exact vs RP).")
    p_plan.add_argument("--n-samples", type=int, required=True)
    p_plan.add_argument("--n-snps", type=int, required=True)
    p_plan.add_argument("--n-annotations", type=int, default=1)
    p_plan.add_argument("--probes", type=int, default=128)
    p_plan.add_argument("--memory-mb", type=float, default=512.0)
    p_plan.set_defaults(func=_cmd_plan)

    p_doc = sub.add_parser("doctor", help="Inspect runtime environment, versions, and epistemic lock state.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_lint = sub.add_parser("lint", help="Run AST zero-imputation, SE-floor, response-clipping, BAR_INCREMENT=0, and Enter-Q linter.")
    p_lint.add_argument("target", nargs="?", default="enter_ldsc")
    p_lint.set_defaults(func=_cmd_lint)

    p_vc = sub.add_parser("verify-controls", help="Run VPVNP-Bridge-0 negative-control gate and optional Monte Carlo calibration.")
    p_vc.add_argument("--seed", type=int, default=2026)
    p_vc.add_argument("--calibrate", action="store_true")
    p_vc.add_argument("--replicates", type=int, default=25)
    p_vc.set_defaults(func=_cmd_verify_controls)

    p_sh = sub.add_parser("audit-sheets", help="Verify aggregate 1,518-sheet registry and optional row-level CSV manifest.")
    p_sh.add_argument("--manifest", default=None, help="Optional CSV path for row-level verification.")
    p_sh.add_argument("--strict", action="store_true")
    p_sh.add_argument("--json", action="store_true")
    p_sh.set_defaults(func=_cmd_audit_sheets)

    p_tt = sub.add_parser("truth-table", help="Verify exhaustive 2^14 = 16,384-state governance invariant truth table.")
    p_tt.set_defaults(func=_cmd_truth_table)

    p_rd = sub.add_parser("readiness", help="Evaluate all release readiness gates and emit JSON scorecard.")
    p_rd.add_argument("--replicates", type=int, default=20)
    p_rd.add_argument("--seed", type=int, default=2026)
    p_rd.add_argument("--out", default=None)
    p_rd.set_defaults(func=_cmd_readiness)

    p_vl = sub.add_parser("verify-ledger", help="Verify a ledger.json or transactional output bundle directory.")
    p_vl.add_argument("path")
    p_vl.set_defaults(func=_cmd_verify_ledger)

    p_rep = sub.add_parser("replay", help="Verify canonical byte-identical replay between two ledger.json files.")
    p_rep.add_argument("left")
    p_rep.add_argument("right")
    p_rep.set_defaults(func=_cmd_replay)

    p_html = sub.add_parser("report", help="Generate static HTML diagnostic report (Panels A-H) from a ledger.json.")
    p_html.add_argument("--ledger", required=True)
    p_html.add_argument("--out", required=True)
    p_html.set_defaults(func=_cmd_report)

    p_demo = sub.add_parser("demo", help="Run deterministic synthetic 5-stage Enter-LDSC pipeline.")
    p_demo.add_argument("--run-id", default="enter-ldsc-demo")
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.add_argument("--output-dir", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    # Section 14.2 ENTER-SIS 2.0 subcommands
    p_aa = sub.add_parser("audit-annotations", help="Validate AnnotationDefinition contracts and selection independence (LDSC-02).")
    p_aa.add_argument("config", help="Path to study annotation config (.json or .yaml)")
    p_aa.set_defaults(func=_cmd_audit_annotations)

    p_vr = sub.add_parser("validate-reference", help="Validate that LD reference data were read and verified (LDSC-04).")
    p_vr.add_argument("config", help="Path to LD reference config (.json or .yaml)")
    p_vr.set_defaults(func=_cmd_validate_reference)

    p_an = sub.add_parser("audit-null", help="Audit matched-null support and parametric vs empirical null disagreement (LDSC-05/06).")
    p_an.add_argument("results", help="Path to null-audit results/inputs (.json or .yaml)")
    p_an.set_defaults(func=_cmd_audit_null)

    p_ao = sub.add_parser("audit-overlap", help="Audit GWAS cohort membership and replication sample overlap (LDSC-08 / E103-22).")
    p_ao.add_argument("config", help="Path to replication provenance config (.json or .yaml)")
    p_ao.set_defaults(func=_cmd_audit_overlap)

    p_ce = sub.add_parser("compare-engines", help="Compare enrichment engines and enforce ESI-010/ESI-011 boundaries (LDSC-01/04).")
    p_ce.add_argument("results", help="Path to engine comparison results (.json or .yaml)")
    p_ce.set_defaults(func=_cmd_compare_engines)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
