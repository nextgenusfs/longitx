"""Real-world benchmark on NCBI GEO GSE41834 (S. cerevisiae PE-2 industrial fermentation).

Design:
    13 Illumina Genome Analyzer II samples, unreplicated (1 v 1) with asynchronous timepoints:
      - typical (TF1..TF6):    1, 4, 7, 10, 12, 15 hours
      - flocculate (FL1..FL7): 3, 6, 9, 12, 15, 18, 21 hours

Note:
    Because timepoints are asynchronous and n=1 per group, standard discrete-factor
    DESeq2 time-course LRT cannot run on this design. longitx uses continuous natural
    splines in exploratory fixed-effects + EB mode to generate testable hypotheses and
    DTW shape decomposition to separate amplitude, timing (phase lag), and both shifts.
"""

from __future__ import annotations

import gzip
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import longitx as ltx

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GEO_DIR = DATA_DIR / "gse41834_geo"
CDNA_FA = DATA_DIR / "Saccharomyces_cerevisiae.R64-1-1.cdna.all.fa.gz"
OUT_DIR = ROOT / "out"
BUNDLE_DIR = OUT_DIR / "gse41834_geo_bundle"

SAMPLE_META = [
    ("TF1", "GSM1025309_rpkm_TF1.txt.gz", "typical", 1.0),
    ("TF2", "GSM1025310_rpkm_TF2.txt.gz", "typical", 4.0),
    ("TF3", "GSM1025311_rpkm_TF3.txt.gz", "typical", 7.0),
    ("TF4", "GSM1025312_rpkm_TF4.txt.gz", "typical", 10.0),
    ("TF5", "GSM1025313_rpkm_TF5.txt.gz", "typical", 12.0),
    ("TF6", "GSM1025314_rpkm_TF6.txt.gz", "typical", 15.0),
    ("FL1", "GSM1025315_rpkm_FL1.txt.gz", "flocculate", 3.0),
    ("FL2", "GSM1025316_rpkm_FL2.txt.gz", "flocculate", 6.0),
    ("FL3", "GSM1025317_rpkm_FL3.txt.gz", "flocculate", 9.0),
    ("FL4", "GSM1025318_rpkm_FL4.txt.gz", "flocculate", 12.0),
    ("FL5", "GSM1025319_rpkm_FL5.txt.gz", "flocculate", 15.0),
    ("FL6", "GSM1025320_rpkm_FL6.txt.gz", "flocculate", 18.0),
    ("FL7", "GSM1025321_rpkm_FL7.txt.gz", "flocculate", 21.0),
]


def parse_yeast_cdna_annotations(fa_gz: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """Parse Ensembl S. cerevisiae cDNA FASTA headers into tx2gene and gene annotations."""
    tx2gene: dict[str, str] = {}
    gene_info: dict[str, dict[str, str]] = {}
    gene_re = re.compile(r"gene:(\S+)")
    bio_re = re.compile(r"gene_biotype:(\S+)")
    sym_re = re.compile(r"gene_symbol:(\S+)")
    with gzip.open(fa_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            parts = line[1:].strip().split()
            tx_id = parts[0]
            rest = " ".join(parts[1:])
            gm = gene_re.search(rest)
            gid = gm.group(1) if gm else tx_id
            bm = bio_re.search(rest)
            sm = sym_re.search(rest)
            tx2gene[tx_id] = gid
            if gid not in gene_info:
                gene_info[gid] = {
                    "symbol": sm.group(1) if sm else gid,
                    "biotype": bm.group(1) if bm else "unknown",
                }
    ann_df = pd.DataFrame.from_dict(gene_info, orient="index")
    ann_df.index.name = "gene_id"
    return tx2gene, ann_df


def build_yeast_pathway_sets(gene_ids: pd.Index, ann_df: pd.DataFrame) -> dict[str, list[str]]:
    """Build curated symbol-pattern yeast fermentation/stress pathway sets."""
    patterns = {
        "Flocculation_CellWall": r"^(FLO|CWP|DAN|TIR|SED|SCW|CCW|PIR|GAS|CRH|FKS|MNN|ECM)\d*",
        "HeatShock_Stress": r"^(HSP|SSA|SSB|SSE|HSF|TPS|TSL|CTT|SOD|PRX|TRX|GLR|GRE)\d*",
        "Ribosome_RPL_RPS": r"^(RPL|RPS|RPP)\d+[A-Z]?$",
        "Ergosterol_ERG": r"^ERG\d+$",
        "Glycolysis_Fermentation": r"^(HXT|HXK|GLK|PGI|PFK|FBA|TPI|TDH|PGK|GPM|ENO|CDC19|PYK|PDC|ADH|ALD|GPD)\d*$",
        "Autophagy_ATG": r"^ATG\d+$",
        "AminoAcid_Biosynthesis": r"^(HIS|LEU|TRP|MET|LYS|ARG|THR|SER|ILV|ARO|GLN|ASN|GDH)\d+$",
        "Mitochondrial_Translation": r"^(MRPL|MRPS|MRP|RSM|MTF)\d+",
    }
    sym_map = {str(g): str(ann_df.loc[g, "symbol"]) if g in ann_df.index else str(g) for g in gene_ids}
    gene_sets: dict[str, list[str]] = {}
    for name, pat in patterns.items():
        rx = re.compile(pat)
        members = [g for g, sym in sym_map.items() if rx.match(sym)]
        if len(members) >= 8:
            gene_sets[name] = sorted(members)
    return gene_sets


def load_gse41834_geo(ann_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols: dict[str, pd.Series] = {}
    obs_rows = []
    for sid, fname, cond, hour in SAMPLE_META:
        df = pd.read_csv(GEO_DIR / fname, sep="\t")
        gcol, vcol = df.columns[0], df.columns[1]
        s = pd.Series(
            pd.to_numeric(df[vcol], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            index=df[gcol].astype(str).to_numpy(),
            name=sid,
        )
        s = s.groupby(level=0).sum()
        cols[sid] = s
        obs_rows.append(
            {
                "sample_id": sid,
                "condition": cond,
                "hour": hour,
                "fermentation_run": f"{cond}_run1",
            }
        )
    rpkm_df = pd.DataFrame(cols).fillna(0.0).clip(lower=0.0)
    rpkm_df.index.name = "gene_id"
    obs_df = pd.DataFrame(obs_rows).set_index("sample_id")
    obs_df.index = obs_df.index.astype(str)
    var_df = ann_df.reindex(rpkm_df.index).copy()
    var_df["symbol"] = var_df["symbol"].fillna(pd.Series(rpkm_df.index, index=rpkm_df.index)).astype(str)
    var_df["biotype"] = var_df["biotype"].fillna("unknown").astype(str)
    return rpkm_df, obs_df, var_df


def print_top_by_regime(res: ltx.LongitxResult, cname: str, var_df: pd.DataFrame, regime: str, n: int = 10) -> None:
    sort_by = "ltx_amplitude_shift" if regime == "amplitude" else "ltx_phase_lag" if regime == "timing" else "ltx_pval"
    df = res.table(cname, regime=regime, sort_by=sort_by, ascending=(regime == "both"), top_n=n)
    if regime == "timing":
        all_t = res.table(cname, regime="timing")
        if not all_t.empty:
            df = all_t.assign(_abs_lag=all_t["ltx_phase_lag"].abs()).sort_values("_abs_lag", ascending=False).head(n)
    print(f"\n=== Top {regime.upper()} genes in [{cname}] ===")
    if df.empty:
        print("  (none)")
        return
    print(f"  {'gene_id':<12} {'symbol':<10} {'F_stat':>7} {'pval':>10} {'qval':>10} {'amp':>7} {'lag':>8} {'warp%':>6}")
    for gid, r in df.iterrows():
        sym = str(var_df.loc[gid, "symbol"]) if gid in var_df.index else str(gid)
        wr = float(r.get("ltx_warp_reduction", np.nan))
        wr_s = f"{wr * 100:5.0f}%" if np.isfinite(wr) else "  NaN"
        print(
            f"  {str(gid):<12} {sym[:9]:<10} {float(r['ltx_de_stat']):>7.2f} "
            f"{float(r['ltx_pval']):>10.2e} {float(r['ltx_qval']):>10.2e} "
            f"{float(r['ltx_amplitude_shift']):>7.3f} {float(r['ltx_phase_lag']):>+8.2f} {wr_s:>6}"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _tx2gene, ann_df = parse_yeast_cdna_annotations(CDNA_FA)
    rpkm_df, obs_df, var_df = load_gse41834_geo(ann_df)
    print(f"Loaded GSE41834 GEO RPKM: {rpkm_df.shape[0]} genes x {rpkm_df.shape[1]} samples ({time.perf_counter() - t0:.2f}s)")
    print(f"Ensembl annotation matched: {int((var_df['biotype'] != 'unknown').sum())} / {len(var_df)} genes")

    # Full asynchronous time window (1..21h, 1 v 1 exploratory fixed-effects + EB)
    adata = ltx.io.from_length_scaled_tpm(
        rpkm_df,
        obs_df,
        var=var_df,
        prior=1.0,
        normalize="median_of_ratios",
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
    )
    t1 = time.perf_counter()
    ltx.tl.fit_trajectories(
        adata,
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
        reference_group="typical",
        df=2,
        weights="voom",
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=0.5,
    )
    ltx.tl.decompose_dynamics(adata, qval_thresh=0.05, amplitude_thresh=0.5, phase_thresh=1.0)
    t_fit = time.perf_counter() - t1

    res = ltx.LongitxResult.from_anndata(adata, name="full_df2_voom")
    res.add_contrast(
        "full_df3_voom",
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
        reference_group="typical",
        df=3,
        weights="voom",
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=0.5,
        qval_thresh=0.05,
        amplitude_thresh=0.5,
        phase_thresh=1.0,
    )
    res.add_contrast(
        "full_df2_unweighted",
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
        reference_group="typical",
        df=2,
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=0.5,
        qval_thresh=0.05,
        amplitude_thresh=0.5,
        phase_thresh=1.0,
    )

    for cn in ("full_df2_voom", "full_df3_voom", "full_df2_unweighted"):
        cr = res.contrasts[cn]
        df = cr.stats
        print(f"\n--- Contrast: {cn} ---")
        print(f"  formula:        {cr.meta['formula']} | mode={cr.meta['inference_mode']} | weights={cr.meta['weights_mode']}")
        print(f"  warnings:       {cr.meta['small_n_warnings']}")
        print(f"  status counts:  {df['ltx_status'].astype(str).value_counts().to_dict()}")
        print(f"  regime counts:  {df['ltx_regime'].astype(str).value_counts().to_dict()}")
        print(f"  q<=0.05: {int((df['ltx_qval'] <= 0.05).sum())} | p<=0.01: {int((df['ltx_pval'] <= 0.01).sum())}")

    print(f"\nfull_df2_voom runtime (fit+DTW): {t_fit:.2f}s")

    # Overlap-window sensitivity check (hour <= 15.0, avoiding 15->21h extrapolation on typical)
    ov_obs = obs_df[obs_df["hour"] <= 15.0]
    ad_ov = ltx.io.from_length_scaled_tpm(
        rpkm_df[list(ov_obs.index)],
        ov_obs,
        var=var_df,
        prior=1.0,
        normalize="median_of_ratios",
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
    )
    ltx.tl.fit_trajectories(
        ad_ov, time_col="hour", group_col="condition", subject_col="fermentation_run",
        reference_group="typical", df=2, weights="voom", eb=True, eb_trend=True,
        test="omnibus", min_expr_mean=0.5,
    )
    ltx.tl.decompose_dynamics(ad_ov, qval_thresh=0.05, amplitude_thresh=0.5, phase_thresh=1.0)
    print(f"\n--- Overlap window (1..15h, 11 samples, df=2 voom) ---")
    print(f"  regime counts:  {ad_ov.var['ltx_regime'].astype(str).value_counts().to_dict()}")
    print(f"  q<=0.05: {int((ad_ov.var['ltx_qval'] <= 0.05).sum())} | p<=0.01: {int((ad_ov.var['ltx_pval'] <= 0.01).sum())}")

    # Curated yeast fermentation pathway enrichment
    gene_sets = build_yeast_pathway_sets(adata.var_names, var_df)
    print(f"\nYeast pathway sets: { {k: len(v) for k, v in gene_sets.items()} }")
    pw_df = res.add_pathways(
        "full_df2_voom", gene_sets, key="yeast_pathways", method="competitive", use_vif=True
    )
    print("\n=== Yeast Pathway Enrichment (full_df2_voom, competitive + residual VIF) ===")
    cols_show = ["pathway", "n_genes", "vif", "mean_omnibus_stat", "omnibus_qval", "amplitude_qval", "phase_qval", "pathway_regime"]
    print(pw_df[cols_show].to_string(index=False))

    for reg in ("amplitude", "timing", "both"):
        print_top_by_regime(res, "full_df2_voom", var_df, reg, n=10)

    # Save bundle + interactive HTML explorer with Pattern Discovery Cards
    res.save_bundle(
        BUNDLE_DIR,
        format="parquet",
        include_expression=True,
        include_report=True,
        float32_trajectories=True,
        report_covariate=None,
        report_max_genes=300,
    )
    plt.close(ltx.pl.dynamics_map(res, contrast="full_df2_voom", color_by="regime", save=str(OUT_DIR / "gse41834_geo_dynamics_map.png")))
    plt.close(ltx.pl.qc_variance(res, contrast="full_df2_voom", save=str(OUT_DIR / "gse41834_geo_qc.png")))
    # Save summary stats CSV for direct kallisto comparison
    res.table("full_df2_voom").to_csv(OUT_DIR / "gse41834_geo_full_df2_voom.csv")
    pw_df.to_csv(OUT_DIR / "gse41834_geo_pathways.csv", index=False)
    print(f"\nSaved GEO bundle & report to {BUNDLE_DIR}")


if __name__ == "__main__":
    main()
