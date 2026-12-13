"""Phase 0: CBIIT/ldsc Python 3 drop-in I/O for .sumstats.gz, .l2.ldscore.gz, LDlink, and PLINK .bed.

All potentially missing SNP-level fields (INFO, MAF/EAF, Z, N) are wrapped in
Oai290-A witness-carrying Lifted[float] containers rather than silently coerced to 0.0.
Missing genetic map (CM) columns are preserved as None rather than fabricated zero arrays (EL-030).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from enter_ldsc.types import Lifted, MissingReason


@dataclass(frozen=True)
class SumstatsTable:
    """Typed GWAS summary statistics table with witness-carrying INFO/MAF/Z/N."""

    snp: Tuple[str, ...]
    a1: Tuple[str, ...]
    a2: Tuple[str, ...]
    z: Tuple[Lifted[float], ...]
    n: Tuple[Lifted[float], ...]
    info: Tuple[Lifted[float], ...]
    eaf: Tuple[Lifted[float], ...]
    chrom: Optional[Tuple[int, ...]] = None
    bp: Optional[Tuple[int, ...]] = None
    genome_build: Optional[str] = None

    def __len__(self) -> int:
        return len(self.snp)

    def to_dataframe(self) -> pd.DataFrame:
        """Export observed values to a DataFrame (missing entries stay NaN, never 0.0)."""
        data: Dict[str, List[object]] = {
            "SNP": list(self.snp),
            "A1": list(self.a1),
            "A2": list(self.a2),
            "Z": [x.unwrap() if x.is_observed else np.nan for x in self.z],
            "N": [x.unwrap() if x.is_observed else np.nan for x in self.n],
            "INFO": [x.unwrap() if x.is_observed else np.nan for x in self.info],
            "EAF": [x.unwrap() if x.is_observed else np.nan for x in self.eaf],
        }
        if self.chrom is not None:
            data["CHR"] = list(self.chrom)
        if self.bp is not None:
            data["BP"] = list(self.bp)
        return pd.DataFrame(data)


@dataclass(frozen=True)
class LDScoreTable:
    """Typed CBIIT/ldsc-compatible LD score table.

    `cm` is Optional (None when absent in the source file) so undefined genetic map
    positions are never conflated with genuine 0.0 cM coordinates (EL-030).
    """

    snp: Tuple[str, ...]
    chrom: Tuple[int, ...]
    bp: Tuple[int, ...]
    cm: Optional[Tuple[float, ...]]
    annotation_names: Tuple[str, ...]
    scores: np.ndarray  # shape (M, C)
    m_total: Optional[np.ndarray] = None  # shape (C,)
    genome_build: Optional[str] = None

    def __len__(self) -> int:
        return len(self.snp)

    @property
    def has_genetic_map(self) -> bool:
        return self.cm is not None

    def select_column(self, column: Optional[str] = None) -> Tuple[int, str]:
        """Resolve a single LD annotation column unambiguously (EL-029).

        When multiple annotation columns are present, raises ValueError unless
        `column` is explicitly specified.
        """
        if column is None:
            if len(self.annotation_names) == 1:
                return 0, self.annotation_names[0]
            raise ValueError(
                f"Ambiguous multi-column LD score table with columns {self.annotation_names!r}; "
                "specify `ld_column` explicitly rather than silently selecting column 0 (EL-029)."
            )
        if column not in self.annotation_names:
            raise ValueError(
                f"Requested LD column {column!r} not found in {self.annotation_names!r}."
            )
        idx = self.annotation_names.index(column)
        return idx, column


@dataclass(frozen=True)
class PlinkGenotypes:
    """In-memory PLINK1 binary genotype matrix (samples x SNPs) with witness metadata."""

    genotypes: np.ndarray  # float64 shape (N, M), NaN for missing calls (never 0.0)
    snp: Tuple[str, ...]
    chrom: Tuple[int, ...]
    bp: Tuple[int, ...]
    cm: Optional[Tuple[float, ...]]
    a1: Tuple[str, ...]
    a2: Tuple[str, ...]
    sample_ids: Tuple[str, ...]
    missing_call_rate: np.ndarray  # shape (M,)


def _lift_numeric_series(
    df: pd.DataFrame,
    col_candidates: Sequence[str],
    reason: MissingReason,
    snp_ids: Sequence[str],
) -> Tuple[Lifted[float], ...]:
    found_col = None
    upper_map = {c.upper(): c for c in df.columns}
    for cand in col_candidates:
        if cand.upper() in upper_map:
            found_col = upper_map[cand.upper()]
            break

    if found_col is None:
        return tuple(
            Lifted.missing(
                reason=reason,
                detail=f"Column {col_candidates[0]} absent in source file",
                witness={"snp": sid, "column": col_candidates[0]},
            )
            for sid in snp_ids
        )

    out: List[Lifted[float]] = []
    raw_vals = pd.to_numeric(df[found_col], errors="coerce").to_numpy(dtype=np.float64)
    for sid, val in zip(snp_ids, raw_vals):
        if np.isfinite(val):
            out.append(Lifted.observed(float(val), witness={"snp": sid, "column": found_col}))
        else:
            out.append(
                Lifted.missing(
                    reason=reason,
                    detail=f"Non-finite or missing {found_col} for {sid}",
                    witness={"snp": sid, "column": found_col},
                )
            )
    return tuple(out)


def read_sumstats(path: Union[str, Path], genome_build: Optional[str] = None) -> SumstatsTable:
    """Read a CBIIT/ldsc or bulik/ldsc .sumstats[.gz] file with Lifted[T] witnesses."""
    p = Path(path)
    df = pd.read_csv(p, sep=r"\s+", compression="infer")
    upper_map = {c.upper(): c for c in df.columns}
    for req in ("SNP", "A1", "A2"):
        if req not in upper_map:
            raise ValueError(f"Required column {req!r} missing from {p}")

    snps = tuple(df[upper_map["SNP"]].astype(str).tolist())
    a1 = tuple(df[upper_map["A1"]].astype(str).str.upper().tolist())
    a2 = tuple(df[upper_map["A2"]].astype(str).str.upper().tolist())

    if "Z" in upper_map:
        z_lifted = _lift_numeric_series(df, ("Z",), MissingReason.MISSING_SUMMARY_STAT, snps)
    elif "BETA" in upper_map and "SE" in upper_map:
        betas = pd.to_numeric(df[upper_map["BETA"]], errors="coerce").to_numpy(dtype=np.float64)
        ses = pd.to_numeric(df[upper_map["SE"]], errors="coerce").to_numpy(dtype=np.float64)
        z_list: List[Lifted[float]] = []
        for sid, b, s in zip(snps, betas, ses):
            if np.isfinite(b) and np.isfinite(s) and s > 0.0:
                z_list.append(Lifted.observed(float(b / s), witness={"snp": sid, "source": "BETA/SE"}))
            else:
                z_list.append(
                    Lifted.missing(
                        MissingReason.MISSING_SUMMARY_STAT,
                        detail=f"Invalid BETA/SE for {sid}",
                        witness={"snp": sid},
                    )
                )
        z_lifted = tuple(z_list)
    else:
        z_lifted = tuple(
            Lifted.missing(MissingReason.MISSING_SUMMARY_STAT, detail="No Z or BETA/SE column", witness={"snp": sid})
            for sid in snps
        )

    n_lifted = _lift_numeric_series(df, ("N", "NEFF", "N_EFF"), MissingReason.MISSING_SAMPLE_SIZE, snps)
    info_lifted = _lift_numeric_series(df, ("INFO", "RSQ", "IMPINFO"), MissingReason.MISSING_INFO_SCORE, snps)
    eaf_lifted = _lift_numeric_series(df, ("EAF", "FRQ", "FREQ", "MAF"), MissingReason.MISSING_MAF, snps)

    chrom = (
        tuple(int(x) for x in pd.to_numeric(df[upper_map["CHR"]], errors="raise").tolist())
        if "CHR" in upper_map
        else None
    )
    bp = (
        tuple(int(x) for x in pd.to_numeric(df[upper_map["BP"]], errors="raise").tolist())
        if "BP" in upper_map
        else None
    )

    return SumstatsTable(
        snp=snps,
        a1=a1,
        a2=a2,
        z=z_lifted,
        n=n_lifted,
        info=info_lifted,
        eaf=eaf_lifted,
        chrom=chrom,
        bp=bp,
        genome_build=genome_build,
    )


def write_sumstats(table: SumstatsTable, path: Union[str, Path]) -> Path:
    """Write a SumstatsTable to CBIIT/ldsc .sumstats or .sumstats.gz format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = table.to_dataframe()
    compression = "gzip" if p.suffix == ".gz" else None
    df.to_csv(p, sep="\t", index=False, na_rep="NA", compression=compression)
    return p


def read_ldscores(
    path: Union[str, Path],
    m_path: Optional[Union[str, Path]] = None,
    genome_build: Optional[str] = None,
) -> LDScoreTable:
    """Read a CBIIT/ldsc or bulik/ldsc .l2.ldscore[.gz] file and optional .M/.M_5_50 file.

    Preserves missing CM columns as None rather than fabricating 0.0 arrays (EL-030).
    """
    p = Path(path)
    df = pd.read_csv(p, sep=r"\s+", compression="infer")
    for req in ("CHR", "SNP", "BP"):
        if req not in df.columns:
            raise ValueError(f"Required LD score column {req!r} missing from {p}")

    if "CM" in df.columns:
        cm_raw = pd.to_numeric(df["CM"], errors="coerce").to_numpy(dtype=np.float64)
        cm_tuple: Optional[Tuple[float, ...]] = (
            tuple(float(x) for x in cm_raw.tolist()) if np.all(np.isfinite(cm_raw)) else None
        )
    else:
        cm_tuple = None

    meta_cols = {"CHR", "SNP", "BP", "CM", "MAF"}
    annot_cols = [c for c in df.columns if c not in meta_cols]
    if not annot_cols:
        raise ValueError(f"No LD score annotation columns found in {p}")

    scores = df[annot_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"Non-finite LD scores detected in {p}; bot_MISS != 0.0 forbids silent fill.")

    m_total = read_m_file(m_path) if m_path is not None else None
    if m_total is not None and len(m_total) != len(annot_cols):
        raise ValueError(
            f"M file length ({len(m_total)}) does not match annotation columns ({len(annot_cols)})"
        )

    return LDScoreTable(
        snp=tuple(df["SNP"].astype(str).tolist()),
        chrom=tuple(int(x) for x in df["CHR"].tolist()),
        bp=tuple(int(x) for x in df["BP"].tolist()),
        cm=cm_tuple,
        annotation_names=tuple(annot_cols),
        scores=scores,
        m_total=m_total,
        genome_build=genome_build,
    )


def write_ldscores(
    table: LDScoreTable,
    path: Union[str, Path],
    m_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Write an LDScoreTable to CBIIT/ldsc .l2.ldscore[.gz] format (and optional .M file)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, object] = {
        "CHR": list(table.chrom),
        "SNP": list(table.snp),
        "BP": list(table.bp),
    }
    if table.cm is not None:
        data["CM"] = list(table.cm)
    for idx, col in enumerate(table.annotation_names):
        data[col] = table.scores[:, idx]
    df = pd.DataFrame(data)
    compression = "gzip" if p.suffix == ".gz" else None
    df.to_csv(p, sep="\t", index=False, compression=compression)

    if m_path is not None and table.m_total is not None:
        mp = Path(m_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("\t".join(f"{float(v):.6f}" for v in table.m_total) + "\n", encoding="utf-8")
    return p


def read_m_file(path: Union[str, Path]) -> np.ndarray:
    """Read a CBIIT/ldsc .M or .M_5_50 whitespace-separated annotation count file."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty M file: {path}")
    return np.array([float(tok) for tok in text.split()], dtype=np.float64)


def read_ldlink_table(path: Union[str, Path]) -> LDScoreTable:
    """Read an LDlink / CBIIT LD score browser TSV export into an LDScoreTable."""
    p = Path(path)
    df = pd.read_csv(p, sep="\t", compression="infer")
    rename_map = {
        "RS_Number": "SNP",
        "rsid": "SNP",
        "Coord": "BP",
        "Chromosome": "CHR",
        "LD_Score": "L2",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    if "CHR" not in df.columns:
        df["CHR"] = 1
    if "BP" not in df.columns:
        df["BP"] = np.arange(1, len(df) + 1)
    cm_tuple: Optional[Tuple[float, ...]] = (
        tuple(float(x) for x in pd.to_numeric(df["CM"], errors="raise").tolist())
        if "CM" in df.columns
        else None
    )
    score_cols = [c for c in df.columns if c not in {"CHR", "SNP", "BP", "CM", "MAF", "Alleles"}]
    if not score_cols:
        raise ValueError(f"No LD score columns found in LDlink table {p}")
    return LDScoreTable(
        snp=tuple(df["SNP"].astype(str).tolist()),
        chrom=tuple(int(str(x).replace("chr", "")) for x in df["CHR"].tolist()),
        bp=tuple(int(str(x).split(":")[-1]) for x in df["BP"].tolist()),
        cm=cm_tuple,
        annotation_names=tuple(score_cols),
        scores=df[score_cols].to_numpy(dtype=np.float64),
    )


def write_plink_bed(
    prefix: Union[str, Path],
    genotypes: np.ndarray,
    snp: Sequence[str],
    chrom: Sequence[int],
    bp: Sequence[int],
    a1: Sequence[str],
    a2: Sequence[str],
    cm: Optional[Sequence[float]] = None,
    sample_ids: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path, Path]:
    """Write a standard PLINK1 SNP-major binary fileset (.bed, .bim, .fam).

    Genotypes are encoded in {0, 1, 2} allele dosages; NaN encodes missing calls (code 0b01).
    """
    base = Path(prefix)
    base.parent.mkdir(parents=True, exist_ok=True)
    geno = np.asarray(genotypes, dtype=np.float64)
    n_samples, n_snps = geno.shape

    bed_path = base.with_suffix(".bed")
    bim_path = base.with_suffix(".bim")
    fam_path = base.with_suffix(".fam")

    cm_seq = list(cm) if cm is not None else [0.0] * n_snps
    fam_ids = list(sample_ids) if sample_ids is not None else [f"IND{i + 1}" for i in range(n_samples)]

    with open(bim_path, "w", encoding="utf-8") as fbim:
        for i in range(n_snps):
            fbim.write(f"{int(chrom[i])}\t{snp[i]}\t{float(cm_seq[i])}\t{int(bp[i])}\t{a1[i]}\t{a2[i]}\n")

    with open(fam_path, "w", encoding="utf-8") as ffam:
        for sid in fam_ids:
            ffam.write(f"{sid}\t{sid}\t0\t0\t0\t-9\n")

    bytes_per_snp = (n_samples + 3) // 4
    buf = bytearray([0x6C, 0x1B, 0x01])
    for j in range(n_snps):
        col = geno[:, j]
        snp_bytes = bytearray(bytes_per_snp)
        for i in range(n_samples):
            val = col[i]
            if not np.isfinite(val):
                code = 0b01
            elif val >= 1.5:
                code = 0b00
            elif val >= 0.5:
                code = 0b10
            else:
                code = 0b11
            snp_bytes[i // 4] |= code << (2 * (i % 4))
        buf.extend(snp_bytes)

    bed_path.write_bytes(bytes(buf))
    return bed_path, bim_path, fam_path


def read_plink_bed(prefix: Union[str, Path]) -> PlinkGenotypes:
    """Read a PLINK1 SNP-major .bed/.bim/.fam fileset without silently imputing missing calls."""
    base = Path(prefix)
    bed_path = base.with_suffix(".bed")
    bim_path = base.with_suffix(".bim")
    fam_path = base.with_suffix(".fam")

    bim = pd.read_csv(
        bim_path,
        sep=r"\s+",
        header=None,
        names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
    )
    fam = pd.read_csv(
        fam_path,
        sep=r"\s+",
        header=None,
        names=["FID", "IID", "PAT", "MAT", "SEX", "PHENO"],
    )
    n_samples = len(fam)
    n_snps = len(bim)

    raw = bed_path.read_bytes()
    if len(raw) < 3 or raw[:3] != b"\x6c\x1b\x01":
        raise ValueError(f"Unsupported or corrupt PLINK1 SNP-major .bed magic header in {bed_path}")

    bytes_per_snp = (n_samples + 3) // 4
    expected_len = 3 + n_snps * bytes_per_snp
    if len(raw) != expected_len:
        raise ValueError(f"PLINK .bed length mismatch: expected {expected_len}, got {len(raw)}")

    payload = np.frombuffer(raw, dtype=np.uint8, offset=3).reshape(n_snps, bytes_per_snp)
    codes = np.empty((n_snps, bytes_per_snp * 4), dtype=np.uint8)
    codes[:, 0::4] = payload & 0b11
    codes[:, 1::4] = (payload >> 2) & 0b11
    codes[:, 2::4] = (payload >> 4) & 0b11
    codes[:, 3::4] = (payload >> 6) & 0b11
    codes = codes[:, :n_samples]

    lut = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
    geno = lut[codes].T
    missing_rate = np.mean(~np.isfinite(geno), axis=0)

    cm_vals = pd.to_numeric(bim["CM"], errors="coerce").to_numpy(dtype=np.float64)
    cm_tuple: Optional[Tuple[float, ...]] = (
        tuple(float(x) for x in cm_vals.tolist())
        if np.all(np.isfinite(cm_vals)) and np.any(cm_vals != 0.0)
        else None
    )

    return PlinkGenotypes(
        genotypes=geno,
        snp=tuple(bim["SNP"].astype(str).tolist()),
        chrom=tuple(int(x) for x in bim["CHR"].tolist()),
        bp=tuple(int(x) for x in bim["BP"].tolist()),
        cm=cm_tuple,
        a1=tuple(bim["A1"].astype(str).str.upper().tolist()),
        a2=tuple(bim["A2"].astype(str).str.upper().tolist()),
        sample_ids=tuple(fam["IID"].astype(str).tolist()),
        missing_call_rate=missing_rate,
    )
