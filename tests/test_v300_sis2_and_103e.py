"""Comprehensive v3.0.0 (ENTER-SIS 2.0) test suite covering LDSC-01..09, E103-19..24, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import enter_ldsc
from enter_ldsc.cli import main as cli_main
from enter_ldsc.enrichment_engines import (
    BackendExecutionStatus,
    BinningMode,
    EnrichmentEngine,
    compare_enrichment_engines,
    run_cis_window_chi2_enrichment,
    run_ld_aware_competitive_enrichment,
    validate_ld_reference_usage,
)
from enter_ldsc.null_and_influence import (
    GeneFeatureRecord,
    LeaveOneOutMode,
    NullDisagreementClass,
    ReplacementPolicy,
    compare_null_models,
    run_leave_one_out_sensitivity,
    run_matched_null_enrichment,
)
from enter_ldsc.replication_and_chrx import (
    ChromosomeDomain,
    ChromosomeDomainScope,
    ChromosomeMissingReason,
    GWASStudyMetadata,
    ReplicationClassification,
    ReplicationGateway,
    audit_gene_chromosome_domain,
)
from enter_ldsc.stratified import (
    AnnotationDefinition,
    IdentifiabilityStatus,
    OverlapPolicy,
    SelectionIndependence,
    compute_annotation_ld_scores,
    run_stratified_ldsc,
)
from enter_ldsc.types import BAR_INCREMENT, EvidenceTier, MissingReason, Result


def _sample_annot_def(
    name: str,
    is_baseline: bool = False,
    sel_ind: SelectionIndependence = SelectionIndependence.CELL_MARKER_DERIVED_NO_GWAS,
    build: str = "GRCh38",
) -> AnnotationDefinition:
    return AnnotationDefinition(
        name=name,
        version="3.0.0",
        construction_method="cis_window_50kb",
        genomic_build=build,
        gene_source="GENCODE_v39",
        gene_selection_basis="scRNA_marker_panel",
        selection_independence=sel_ind,
        interval_definition="TSS_minus_50kb_to_TES_plus_50kb",
        ancestry="EUR",
        reference_panel="1000G_EUR_Phase3",
        overlap_policy=OverlapPolicy.ALLOW_OVERLAP_JOINT_MODEL,
        excluded_regions=("MHC_chr6_25M_34M",),
        scientific_scope="discovery_enrichment",
        is_baseline=is_baseline,
    )


# ---------------------------------------------------------------------------
# LDSC-01 & LDSC-04 + Benchmark E103-19
# ---------------------------------------------------------------------------


def test_ldsc01_and_e103_19_engine_and_binning_separation() -> None:
    rng = np.random.default_rng(103)
    chi2 = rng.chisquare(df=1.0, size=200)
    in_target = np.zeros(200, dtype=bool)
    in_target[:40] = True
    chi2[:40] += 4.5
    positions = np.arange(200, dtype=np.int64) * 2_500

    # Valid descriptive cis-window run with physical bins
    res = run_cis_window_chi2_enrichment(
        chi2=chi2,
        in_target=in_target,
        positions=positions,
        bin_size_bp=10_000,
        use_physical_bins=True,
        hypothesis_label="H_5_CIS_CHI2_PERSISTENCE_HERITABILITY",
    )
    assert res.ok
    assert res.value.engine == EnrichmentEngine.CIS_WINDOW_CHI2
    assert res.value.binning_mode == BinningMode.PHYSICAL_BIN_BALANCED_CHI2
    assert res.value.estimates_partitioned_heritability is False
    assert res.value.uses_empirical_ld is False
    assert res.value.hypothesis_label == "H_5_CIS_WINDOW_GWAS_ENRICHMENT"
    assert res.has_flag("LDSC_01_LEGACY_HERITABILITY_LABEL_RENAMED")
    assert res.value.enrichment_ratio.unwrap() > 2.0

    # ESI-011: Claiming partitioned heritability on cis-window chi2 must block
    blocked_h2 = run_cis_window_chi2_enrichment(
        chi2=chi2,
        in_target=in_target,
        claimed_partitioned_heritability=True,
    )
    assert not blocked_h2.ok
    assert blocked_h2.has_flag("ESI_011_HERITABILITY_CLAIM_BLOCKED")

    # E103-19 / ESI-010: Claiming empirical LD from physical bins must block
    blocked_ld = run_cis_window_chi2_enrichment(
        chi2=chi2,
        in_target=in_target,
        positions=positions,
        use_physical_bins=True,
        claimed_empirical_ld=True,
    )
    assert not blocked_ld.ok
    assert blocked_ld.has_flag("ESI_010_PHYSICAL_BIN_AS_LD_BLOCKED")


def test_ldsc04_filename_heuristic_rejected_and_ld_aware_executed() -> None:
    # Filename heuristic alone (`any("eur" in p.name.lower() ...)`) is NEVER validated
    fake_audit = validate_ld_reference_usage(
        reference_panel="eur_w_ld_chr",
        filename_hint_only=True,
    )
    assert fake_audit.ld_data_read is False
    assert fake_audit.ld_data_validated is False
    assert fake_audit.execution_status == BackendExecutionStatus.REFERENCE_UNVALIDATED
    assert fake_audit.filename_heuristic_only is True

    rng = np.random.default_rng(2026)
    chi2 = rng.chisquare(df=1.0, size=120)
    in_target = np.zeros(120, dtype=bool)
    in_target[:30] = True
    chi2[:30] += 3.0

    # Fail-closed when LD is only a filename hint
    fail_res = run_ld_aware_competitive_enrichment(
        chi2=chi2,
        in_target=in_target,
        reference_panel="eur_w_ld_chr",
        filename_hint_only=True,
    )
    assert not fail_res.ok
    assert fail_res.has_flag("LD_REFERENCE_NOT_VALIDATED")

    # Succeeds when genuine empirical LD blocks are supplied and validated
    ld_blocks = [f"blk_{i // 5}" for i in range(120)]
    ok_res = run_ld_aware_competitive_enrichment(
        chi2=chi2,
        in_target=in_target,
        ld_block_ids=ld_blocks,
        reference_panel="1000G_EUR_Berisa_Pickrell",
    )
    assert ok_res.ok
    assert ok_res.value.engine == EnrichmentEngine.LD_AWARE_COMPETITIVE
    assert ok_res.value.binning_mode == BinningMode.EMPIRICAL_LD_BLOCK_ENRICHMENT
    assert ok_res.value.uses_empirical_ld is True
    assert ok_res.value.ld_audit.execution_status == BackendExecutionStatus.VALIDATED
    assert ok_res.value.estimates_partitioned_heritability is False

    cis_res = run_cis_window_chi2_enrichment(chi2=chi2, in_target=in_target)
    comp = compare_enrichment_engines([cis_res.value, ok_res.value])
    assert comp["n_engines"] == 2
    assert comp["any_empirical_ld_executed"] is True
    assert comp["any_partitioned_heritability_estimated"] is False


# ---------------------------------------------------------------------------
# LDSC-02 & LDSC-03: Annotation contract & genuine Stratified LDSC
# ---------------------------------------------------------------------------


def test_ldsc02_annotation_contract_and_circularity_warning() -> None:
    good = _sample_annot_def("ILC2_markers")
    assert len(good.validate()) == 0

    circ = _sample_annot_def(
        "AD_known_hits",
        sel_ind=SelectionIndependence.PRIOR_DISEASE_ASSOCIATION_INFORMED,
    )
    circ_flags = circ.validate()
    assert any(f.code == "SELECTION_CIRCULARITY_RISK" for f in circ_flags)

    bad_build = _sample_annot_def("BadBuild", build="hg18")
    assert any(f.severity == "BLOCK" and f.code == "ANNOTATION_BUILD_UNRECOGNIZED" for f in bad_build.validate())


def test_ldsc03_stratified_ldsc_recovers_tau_and_gates_small_annotation() -> None:
    rng = np.random.default_rng(77)
    n_blocks = 20
    snps_per_blk = 15
    m = n_blocks * snps_per_blk  # 300 SNPs across 20 independent LD blocks

    # Build block-diagonal LD correlation matrix R
    r_mat = np.eye(m, dtype=np.float64)
    block_ids = []
    for b in range(n_blocks):
        lo = b * snps_per_blk
        hi = lo + snps_per_blk
        block_ids.extend([f"ldblk_{b:02d}"] * snps_per_blk)
        rho = 0.25 + 0.65 * (b / float(n_blocks - 1))
        for i in range(lo, hi):
            for j in range(lo, hi):
                r_mat[i, j] = rho ** abs(i - j)

    # Category 0: baseline (all 1s); Category 1: well-distributed functional annotation (40% of SNPs)
    annot = np.zeros((m, 2), dtype=np.float64)
    annot[:, 0] = 1.0
    annot[:, 1] = (rng.random(m) < 0.4).astype(np.float64)

    l_mat = compute_annotation_ld_scores(r_mat, annot)
    assert l_mat.shape == (m, 2)
    assert np.all(l_mat[:, 0] >= 1.0)

    # True data-generating S-LDSC model: E[chi2] = 1.05 + N * (tau0 * l0 + tau1 * l1)
    n_val = 50_000.0
    tau_true = np.array([1e-4, 4e-4])
    expected_chi2 = 1.05 + n_val * (l_mat @ tau_true)
    chi2 = expected_chi2 + rng.normal(0.0, 0.25, size=m)
    chi2 = np.maximum(chi2, 0.05)

    defs = [
        _sample_annot_def("base", is_baseline=True),
        _sample_annot_def("functional_target", is_baseline=False),
    ]
    res = run_stratified_ldsc(
        chi2=chi2,
        n_sample=np.full(m, n_val),
        annotation_matrix=annot,
        annotation_definitions=defs,
        r_matrix=r_mat,
        explicit_block_ids=block_ids,
        n_blocks=n_blocks,
        min_effective_blocks=10.0,
        min_annotated_snps=20,
        reference_panel="synthetic_block_ld",
    )
    assert res.ok
    val = res.value
    assert val.identifiability_status == IdentifiabilityStatus.IDENTIFIABLE
    assert abs(val.intercept.unwrap() - 1.05) < 0.15
    cat1 = val.categories[1]
    assert cat1.identifiability_status == IdentifiabilityStatus.IDENTIFIABLE
    assert abs(cat1.tau.unwrap() - 4e-4) < 1e-4
    assert cat1.tau_se.is_observed and cat1.tau_se.unwrap() > 0.0
    assert cat1.enrichment.is_observed and cat1.enrichment.unwrap() > 1.2

    # Small-annotation gate: 10-gene panel concentrated in only 3 LD blocks -> INSUFFICIENT_EFFECTIVE_LD_BLOCKS
    annot_small = np.zeros((m, 2), dtype=np.float64)
    annot_small[:, 0] = 1.0
    annot_small[:30, 1] = 1.0  # Only blocks 0 and 1 (2 effective blocks < 10)
    res_small = run_stratified_ldsc(
        chi2=chi2,
        n_sample=np.full(m, n_val),
        annotation_matrix=annot_small,
        annotation_definitions=defs,
        r_matrix=r_mat,
        explicit_block_ids=block_ids,
        n_blocks=n_blocks,
        min_effective_blocks=10.0,
    )
    assert res_small.value.identifiability_status == IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS
    assert res_small.value.categories[1].identifiability_status == IdentifiabilityStatus.INSUFFICIENT_EFFECTIVE_LD_BLOCKS
    assert res_small.value.categories[1].tau.is_missing
    assert res_small.has_flag("INSUFFICIENT_EFFECTIVE_LD_BLOCKS")


# ---------------------------------------------------------------------------
# LDSC-05, LDSC-06, LDSC-07 + Benchmarks E103-20 & E103-21
# ---------------------------------------------------------------------------


def test_ldsc05_e103_20_matched_null_audit_and_extrapolation_warning() -> None:
    rng = np.random.default_rng(10320)
    targets = [
        GeneFeatureRecord(
            gene_id=f"ILC2_{i}",
            chi2_stat=float(4.5 + rng.normal(0.0, 0.5)),
            gene_length=float(50_000 + i * 2_000),
            n_variants=120 + i * 5,
            mean_ld_score=15.0 + i * 0.5,
            ld_block_id=f"t_blk_{i}",
        )
        for i in range(8)
    ]

    # Small background (40 genes, analogous to 103EvC 187-gene pilot) -> extrapolation warning (E103-20)
    small_bg = [
        GeneFeatureRecord(
            gene_id=f"BG_{i}",
            chi2_stat=float(1.1 + rng.normal(0.0, 0.2)),
            gene_length=float(45_000 + (i % 10) * 3_000),
            n_variants=100 + (i % 10) * 6,
            mean_ld_score=14.0 + (i % 5),
            ld_block_id=f"bg_blk_{i}",
        )
        for i in range(40)
    ]
    res_small = run_matched_null_enrichment(
        targets=targets,
        background=small_bg,
        n_permutations=200,
        replacement_policy=ReplacementPolicy.WITHOUT_REPLACEMENT,
        seed=42,
    )
    assert res_small.ok
    assert res_small.value.extrapolation_warning is True
    assert res_small.value.support_adequate is False
    assert res_small.value.replacement_frequency == 0.0
    assert res_small.has_flag("MATCHED_NULL_EXTRAPOLATION_WARNING")

    # Compare with WITH_REPLACEMENT: duplicates occur
    res_rep = run_matched_null_enrichment(
        targets=targets,
        background=small_bg,
        n_permutations=200,
        k_neighbors=5,
        replacement_policy=ReplacementPolicy.WITH_REPLACEMENT,
        seed=42,
    )
    assert res_rep.value.replacement_frequency > 0.0

    # LDSC-06: Study 103EvC ILC2 disagreement (parametric p=0.1028 vs empirical p=0.0002)
    comp = compare_null_models(
        parametric_p=0.102845,
        empirical_p=0.0002,
        n_permutations=4999,
        matched_null_audit=res_small.value,
    )
    assert comp.disagreement_classification == NullDisagreementClass.MATCHING_SUPPORT_LIMITED
    assert comp.evidence_ceiling_imposed is True

    # Consistent case
    comp_ok = compare_null_models(
        parametric_p=0.008,
        empirical_p=0.010,
        n_permutations=1000,
    )
    assert comp_ok.disagreement_classification == NullDisagreementClass.CONSISTENT
    assert comp_ok.evidence_ceiling_imposed is False


def test_ldsc07_e103_21_leave_one_out_granularity_and_block() -> None:
    rng = np.random.default_rng(10321)
    n = 120
    chi2 = rng.chisquare(df=1.0, size=n) + 0.5
    in_target = np.zeros(n, dtype=bool)
    in_target[:30] = True
    # Dominant signal in LD block 0 (SNPs 0..14)
    chi2[:15] += 18.0
    chi2[15:30] += 1.0

    gene_ids = [f"GENE_{i // 10}" for i in range(n)]
    region_ids = [f"REG_{i // 15}" for i in range(n)]
    ld_block_ids = [f"LDBLK_{i // 15}" for i in range(n)]

    # E103-21: Gene deletion labeled as locus deletion MUST be blocked
    blocked = run_leave_one_out_sensitivity(
        chi2=chi2,
        in_target=in_target,
        snp_gene_ids=gene_ids,
        mode=LeaveOneOutMode.LEAVE_ONE_GENE_OUT,
        claimed_locus_deletion=True,
    )
    assert not blocked.ok
    assert blocked.has_flag("E103_21_GENE_DELETION_NOT_LOCUS_DELETION")

    # Proper LEAVE_ONE_LD_BLOCK_OUT detects locus dominance
    res_ld = run_leave_one_out_sensitivity(
        chi2=chi2,
        in_target=in_target,
        snp_gene_ids=gene_ids,
        snp_region_ids=region_ids,
        snp_ld_block_ids=ld_block_ids,
        mode=LeaveOneOutMode.LEAVE_ONE_LD_BLOCK_OUT,
    )
    assert res_ld.ok
    assert res_ld.value.mode == LeaveOneOutMode.LEAVE_ONE_LD_BLOCK_OUT
    assert res_ld.value.locus_dominated is True
    assert res_ld.value.max_effect_change > 2.0


# ---------------------------------------------------------------------------
# LDSC-08 & LDSC-09 + Benchmarks E103-22, E103-23, E103-24
# ---------------------------------------------------------------------------


def test_ldsc08_e103_22_e103_24_replication_gateway() -> None:
    gw = ReplicationGateway()
    finngen = GWASStudyMetadata(
        accession="FINNGEN_R12",
        phenotype="atopic_dermatitis",
        ancestry="EUR",
        genomic_build="GRCh38",
    )
    budu_aggrey = GWASStudyMetadata(
        accession="GCST90244787",
        phenotype="atopic_dermatitis",
        ancestry="EUR",
        genomic_build="GRCh38",
    )

    # E103-22: Automatically detects FinnGen inside GCST90244787
    ov = gw.audit_replication(
        discovery=finngen,
        replication=budu_aggrey,
        discovery_effect=0.5,
        replication_effect=0.45,
        replication_p=1e-6,
        claimed_independent=True,
    )
    assert not ov.ok  # BLOCK because claimed_independent=True on overlapping cohort
    assert ov.value.classification == ReplicationClassification.OVERLAPPING_COHORT_CONFIRMATION
    assert "FINNGEN" in ov.value.overlapping_cohorts
    assert ov.value.independent_replication_count == 0

    # HTTP 404 -> SOURCE_UNAVAILABLE, not cacheable as success (P0-10 / ESI-017 / E103-23)
    missing_src = GWASStudyMetadata(
        accession="GCST90244787",
        phenotype="atopic_dermatitis",
        ancestry="EUR",
        genomic_build="GRCh38",
        artifact_available=False,
        http_status=404,
    )
    unavail = gw.audit_replication(discovery=finngen, replication=missing_src)
    assert unavail.value.classification == ReplicationClassification.SOURCE_UNAVAILABLE
    assert unavail.value.cacheable_as_success is False
    assert unavail.value.independent_replication_count == 0

    # Independent cohort (BBJ) -> INDEPENDENT_REPLICATION
    bbj = GWASStudyMetadata(
        accession="BBJ_EAS",
        phenotype="atopic_dermatitis",
        ancestry="EAS",
        genomic_build="GRCh38",
    )
    ind = gw.audit_replication(
        discovery=finngen,
        replication=bbj,
        discovery_effect=0.5,
        replication_effect=0.4,
        replication_p=0.002,
    )
    assert ind.ok
    assert ind.value.classification == ReplicationClassification.INDEPENDENT_REPLICATION
    assert ind.value.independent_replication_count == 1

    # E103-24: Clinical annotation must NEVER alter statistical evidence or BAR_INCREMENT
    bbj_clinical = GWASStudyMetadata(
        accession="BBJ_EAS",
        phenotype="atopic_dermatitis",
        ancestry="EAS",
        genomic_build="GRCh38",
        clinical_annotation="FDA_APPROVED_DRUG_TARGET",
    )
    ind_clin = gw.audit_replication(
        discovery=finngen,
        replication=bbj_clinical,
        discovery_effect=0.5,
        replication_effect=0.4,
        replication_p=0.002,
    )
    assert ind_clin.value.classification == ind.value.classification
    assert ind_clin.value.independent_replication_count == ind.value.independent_replication_count
    assert ind_clin.bar_increment == 0
    with pytest.raises(ValueError):
        Result(
            value=ind_clin.value,
            stage="test",
            schema="test",
            tier=EvidenceTier.H3_CLINICAL_NEVER_PROMOTED,
        )


def test_ldsc09_chromosome_domain_scope_six_states() -> None:
    scope_no_par = ChromosomeDomainScope(
        domain=ChromosomeDomain.CHR_X_NON_PAR,
        genomic_build="GRCh38",
        method_validated_for_domain=False,
        par_reference_available=False,
    )

    # 1. CRLF2 with unresolved coordinates -> COORDINATE_UNRESOLVED (NEVER inferred as PAR1!)
    r1 = audit_gene_chromosome_domain(
        gene_symbol="CRLF2",
        chrom="chrX",
        start=None,
        end=None,
        gene_build="GRCh38",
        scope=scope_no_par,
    )
    assert not r1.evaluable
    assert r1.missing_reason == ChromosomeMissingReason.COORDINATE_UNRESOLVED
    assert r1.inferred_from_chrom_only is False

    # 2. Assembly mismatch
    r2 = audit_gene_chromosome_domain(
        gene_symbol="CRLF2",
        chrom="chrX",
        start=1_190_000,
        end=1_210_000,
        gene_build="GRCh37",
        scope=scope_no_par,
    )
    assert r2.missing_reason == ChromosomeMissingReason.ASSEMBLY_MISMATCH

    # 3. Verified PAR1 coordinates without PAR reference -> PAR_REFERENCE_UNAVAILABLE
    r3 = audit_gene_chromosome_domain(
        gene_symbol="CRLF2",
        chrom="chrX",
        start=1_190_000,
        end=1_210_000,
        gene_build="GRCh38",
        scope=scope_no_par,
    )
    assert r3.domain == ChromosomeDomain.CHR_X_PAR1
    assert r3.missing_reason == ChromosomeMissingReason.PAR_REFERENCE_UNAVAILABLE

    # 4. Non-PAR chrX unsupported
    r4 = audit_gene_chromosome_domain(
        gene_symbol="CYSLTR1",
        chrom="chrX",
        start=78_272_000,
        end=78_329_000,
        gene_build="GRCh38",
        scope=scope_no_par,
    )
    assert r4.domain == ChromosomeDomain.CHR_X_NON_PAR
    assert r4.missing_reason == ChromosomeMissingReason.CHROMOSOME_X_UNSUPPORTED

    # 5 & 6. Autosomal NO_VARIANTS_IN_REGION and NO_VALID_VARIANTS_AFTER_QC
    scope_auto = ChromosomeDomainScope(domain=ChromosomeDomain.AUTOSOMAL, genomic_build="GRCh38")
    r5 = audit_gene_chromosome_domain(
        gene_symbol="IL13",
        chrom="5",
        start=132_656_000,
        end=132_661_000,
        gene_build="GRCh38",
        scope=scope_auto,
        n_raw_variants=0,
        n_qc_variants=0,
    )
    assert r5.missing_reason == ChromosomeMissingReason.NO_VARIANTS_IN_REGION

    r6 = audit_gene_chromosome_domain(
        gene_symbol="IL13",
        chrom="5",
        start=132_656_000,
        end=132_661_000,
        gene_build="GRCh38",
        scope=scope_auto,
        n_raw_variants=50,
        n_qc_variants=0,
    )
    assert r6.missing_reason == ChromosomeMissingReason.NO_VALID_VARIANTS_AFTER_QC


# ---------------------------------------------------------------------------
# Section 14.2 CLI subcommands
# ---------------------------------------------------------------------------


def test_v300_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert enter_ldsc.__version__ == "3.0.0"
    assert BAR_INCREMENT == 0

    # 1. audit-annotations
    ann_file = tmp_path / "annotations.json"
    ann_file.write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "name": "ILC2_50kb",
                        "version": "1.0",
                        "construction_method": "cis_window",
                        "genomic_build": "GRCh38",
                        "gene_source": "GENCODE_v39",
                        "gene_selection_basis": "marker_panel",
                        "selection_independence": "cell_marker_derived_no_gwas",
                        "interval_definition": "50kb",
                        "ancestry": "EUR",
                        "reference_panel": "1000G_EUR",
                        "overlap_policy": "allow_overlap_joint_model",
                        "excluded_regions": ["MHC"],
                        "scientific_scope": "discovery",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["audit-annotations", str(ann_file)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True

    # 2. validate-reference (fail on filename heuristic, pass on real LD scores)
    ref_bad = tmp_path / "ref_bad.json"
    ref_bad.write_text(json.dumps({"reference_panel": "eur_ld", "filename_hint_only": True}), encoding="utf-8")
    assert cli_main(["validate-reference", str(ref_bad)]) == 1
    out_rb = json.loads(capsys.readouterr().out)
    assert out_rb["passed"] is False

    ref_ok = tmp_path / "ref_ok.json"
    ref_ok.write_text(json.dumps({"reference_panel": "1000G_EUR", "ld_scores": [1.2, 2.5, 3.1]}), encoding="utf-8")
    assert cli_main(["validate-reference", str(ref_ok)]) == 0
    out_ro = json.loads(capsys.readouterr().out)
    assert out_ro["passed"] is True

    # 3. audit-null
    null_file = tmp_path / "null.json"
    null_file.write_text(
        json.dumps({"parametric_p": 0.1028, "empirical_p": 0.0002, "n_permutations": 4999}),
        encoding="utf-8",
    )
    assert cli_main(["audit-null", str(null_file)]) == 1
    out_n = json.loads(capsys.readouterr().out)
    assert out_n["null_comparison"]["evidence_ceiling_imposed"] is True

    # 4. audit-overlap (E103-22 FinnGen vs GCST90244787 -> exit 1)
    ov_file = tmp_path / "overlap.json"
    ov_file.write_text(
        json.dumps(
            {
                "discovery": {
                    "accession": "FINNGEN_R12",
                    "phenotype": "atopic_dermatitis",
                    "ancestry": "EUR",
                    "genomic_build": "GRCh38",
                },
                "replication": {
                    "accession": "GCST90244787",
                    "phenotype": "atopic_dermatitis",
                    "ancestry": "EUR",
                    "genomic_build": "GRCh38",
                },
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["audit-overlap", str(ov_file)]) == 1
    out_ov = json.loads(capsys.readouterr().out)
    assert out_ov["result"]["value"]["classification"] == "OVERLAPPING_COHORT_CONFIRMATION"

    # 5. compare-engines (block E103-19 physical bins as empirical LD -> exit 1)
    ce_file = tmp_path / "engines.json"
    ce_file.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "engine": "cis_window_chi2",
                        "binning_mode": "physical_bin_balanced_chi2",
                        "enrichment_ratio": 6.02,
                        "claimed_empirical_ld": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["compare-engines", str(ce_file)]) == 1
    out_ce = json.loads(capsys.readouterr().out)
    assert out_ce["passed"] is False
