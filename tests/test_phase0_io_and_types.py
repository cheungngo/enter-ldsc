"""Phase 0 tests: core invariants, Lifted[T], CBIIT/ldsc I/O, PLINK .bed, and allele harmonization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enter_ldsc import BAR_INCREMENT, EvidenceTier, Lifted, MissingReason, MissingSentinel, Result, is_missing
from enter_ldsc.io.cbiit_compat import (
    LDScoreTable,
    SumstatsTable,
    read_ldlink_table,
    read_ldscores,
    read_plink_bed,
    read_sumstats,
    write_ldscores,
    write_plink_bed,
    write_sumstats,
)
from enter_ldsc.io.harmonize import detect_allele_swaps, harmonize_sumstats_with_reference


def test_bar_increment_and_missing_sentinel_strictness() -> None:
    assert BAR_INCREMENT == 0
    s = MissingSentinel(MissingReason.MISSING_INFO_SCORE, detail="no INFO")
    assert is_missing(s)
    assert s != 0.0
    assert s != 0

    with pytest.raises(TypeError):
        bool(s)
    with pytest.raises(TypeError):
        float(s)
    with pytest.raises(TypeError):
        int(s)
    with pytest.raises(TypeError):
        _ = s + 1.0
    with pytest.raises(TypeError):
        _ = f"{s:.2f}"

    l_obs = Lifted.observed(0.95, witness={"snp": "rs1"})
    l_miss = Lifted.missing(MissingReason.MISSING_INFO_SCORE, detail="absent")
    assert l_obs.is_observed and l_obs.unwrap() == pytest.approx(0.95)
    assert l_miss.is_missing and is_missing(l_miss)
    with pytest.raises(TypeError):
        l_miss.unwrap()

    # H3 clinical tier is structurally forbidden
    with pytest.raises(ValueError):
        Result(value=1.0, stage="test", schema="t@1", tier=EvidenceTier.H3_CLINICAL_NEVER_PROMOTED)
    with pytest.raises(ValueError):
        Result(value=1.0, stage="test", schema="t@1", bar_increment=1)


def test_cbiit_sumstats_ldscore_and_ldlink_roundtrip(tmp_path: Path) -> None:
    ss = SumstatsTable(
        snp=("rs1", "rs2", "rs3"),
        a1=("A", "C", "G"),
        a2=("G", "T", "A"),
        z=(Lifted.observed(2.1), Lifted.observed(-1.4), Lifted.missing(MissingReason.MISSING_SUMMARY_STAT)),
        n=(Lifted.observed(50000.0), Lifted.observed(50000.0), Lifted.observed(50000.0)),
        info=(Lifted.observed(0.98), Lifted.missing(MissingReason.MISSING_INFO_SCORE), Lifted.observed(0.85)),
        eaf=(Lifted.observed(0.25), Lifted.observed(0.49), Lifted.observed(0.15)),
    )
    ss_path = write_sumstats(ss, tmp_path / "test.sumstats.gz")
    ss_back = read_sumstats(ss_path)
    assert ss_back.snp == ("rs1", "rs2", "rs3")
    assert ss_back.z[0].unwrap() == pytest.approx(2.1)
    assert ss_back.z[2].is_missing
    assert ss_back.info[1].is_missing  # never silently coerced to 0.0

    ld = LDScoreTable(
        snp=("rs1", "rs2", "rs3"),
        chrom=(1, 1, 1),
        bp=(1000, 2000, 3000),
        cm=(0.01, 0.02, 0.03),
        annotation_names=("L2",),
        scores=np.array([[3.5], [4.2], [2.1]]),
        m_total=np.array([3.0]),
    )
    ld_path = write_ldscores(ld, tmp_path / "eur.l2.ldscore.gz", m_path=tmp_path / "eur.l2.M")
    ld_back = read_ldscores(ld_path, m_path=tmp_path / "eur.l2.M")
    assert np.allclose(ld_back.scores, ld.scores)
    assert ld_back.m_total is not None and ld_back.m_total[0] == pytest.approx(3.0)

    ldlink_file = tmp_path / "ldlink.tsv"
    ldlink_file.write_text("RS_Number\tChromosome\tCoord\tLD_Score\nrs1\tchr1\t1000\t3.5\n", encoding="utf-8")
    ldlink_tbl = read_ldlink_table(ldlink_file)
    assert ldlink_tbl.snp == ("rs1",)
    assert ldlink_tbl.scores[0, 0] == pytest.approx(3.5)


def test_plink_bed_roundtrip_preserves_missing_as_nan(tmp_path: Path) -> None:
    geno = np.array(
        [
            [0.0, 1.0, 2.0, np.nan],
            [2.0, np.nan, 1.0, 0.0],
            [1.0, 2.0, 0.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [2.0, 1.0, np.nan, 0.0],
        ],
        dtype=np.float64,
    )
    prefix = tmp_path / "toy_plink"
    write_plink_bed(
        prefix,
        geno,
        snp=["rs1", "rs2", "rs3", "rs4"],
        chrom=[1, 1, 1, 1],
        bp=[100, 200, 300, 400],
        a1=["A", "C", "G", "T"],
        a2=["G", "T", "A", "C"],
    )
    loaded = read_plink_bed(prefix)
    assert loaded.genotypes.shape == geno.shape
    assert np.array_equal(np.isnan(loaded.genotypes), np.isnan(geno))
    obs = ~np.isnan(geno)
    assert np.allclose(loaded.genotypes[obs], geno[obs])


def test_harmonize_palindromic_incompatible_and_allele_swap() -> None:
    ss = SumstatsTable(
        snp=("rs_exact", "rs_flip", "rs_pal_ambig", "rs_incompat"),
        a1=("A", "G", "A", "A"),
        a2=("G", "A", "T", "C"),
        z=(Lifted.observed(3.0), Lifted.observed(2.5), Lifted.observed(4.0), Lifted.observed(1.5)),
        n=(Lifted.observed(10000.0),) * 4,
        info=(Lifted.observed(0.95),) * 4,
        eaf=(Lifted.observed(0.2), Lifted.observed(0.3), Lifted.observed(0.50), Lifted.observed(0.2)),
    )
    ref = {
        "rs_exact": ("A", "G"),
        "rs_flip": ("A", "G"),
        "rs_pal_ambig": ("A", "T"),
        "rs_incompat": ("A", "G"),
    }
    ref_eaf = {"rs_exact": 0.2, "rs_flip": 0.7, "rs_pal_ambig": 0.50, "rs_incompat": 0.2}
    res = harmonize_sumstats_with_reference(ss, ref, ref_eaf=ref_eaf)
    rep = res.value
    assert rep.n_retained == 2
    assert rep.n_flipped == 1
    assert rep.n_palindromic_dropped == 1
    assert rep.n_incompatible_dropped == 1
    by_snp = {r.snp: r for r in rep.records}
    assert by_snp["rs_exact"].z_aligned.unwrap() == pytest.approx(3.0)
    assert by_snp["rs_flip"].z_aligned.unwrap() == pytest.approx(-2.5)
    assert by_snp["rs_pal_ambig"].z_aligned.reason == MissingReason.PALINDROMIC_AMBIGUOUS
    assert by_snp["rs_incompat"].z_aligned.reason == MissingReason.ALLELE_MISMATCH

    # Allele-swap detection
    p = 16
    idx = np.arange(p)
    r_mat = 0.85 ** np.abs(idx[:, None] - idx[None, :])
    z = np.full(p, 4.0)
    z[7] = -4.0
    swap = detect_allele_swaps(z, r_mat)
    assert 7 in swap.value["swapped_indices"]
