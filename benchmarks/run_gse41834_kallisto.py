"""End-to-end kallisto quantification + longitx benchmark on GSE41834 (SRP014755).

Pipeline:
  1. Downloads each of the 13 Illumina single-end FASTQs from ENA HTTPS one at a time.
  2. Measures actual read length on the first 1,000 reads of the run to pick sensible `-l`/`-s`.
  3. Quantifies with `kallisto quant --single` against Ensembl S. cerevisiae R64-1-1 cDNA.
  4. Deletes the raw `.fastq.gz` immediately after `abundance.tsv` is produced (<1.2 GB peak disk).
  5. Loads all 13 `abundance.tsv` via `ltx.io.read_kallisto_quant` (exact tximport lengthScaledTPM).
  6. Runs longitx (`df=2`, `weights="voom"`, `eb_trend=True`, DTW shape decomposition, yeast pathways)
     and directly compares against the GEO RPKM benchmark (`run_gse41834_geo.py`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import longitx as ltx
from run_gse41834_geo import (
    CDNA_FA,
    GEO_DIR,
    build_yeast_pathway_sets,
    load_gse41834_geo,
    parse_yeast_cdna_annotations,
    print_top_by_regime,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IDX_PATH = DATA_DIR / "yeast_r64.idx"
KALLISTO_DIR = DATA_DIR / "gse41834_kallisto"
TMP_FASTQ_DIR = DATA_DIR / "tmp_fastq"
OUT_DIR = ROOT / "out"
BUNDLE_DIR = OUT_DIR / "gse41834_kallisto_bundle"

# Exact verified mapping from NCBI SRA Open Data (AWS S3) + GEO GSM series matrix
RUNS = [
    ("TF1", "SRR535782", "typical", 1.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR535782/SRR535782"),
    ("TF2", "SRR535787", "typical", 4.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR535787/SRR535787"),
    ("TF3", "SRR535788", "typical", 7.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR535788/SRR535788"),
    ("TF4", "SRR535789", "typical", 10.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR535789/SRR535789"),
    ("TF5", "SRR540369", "typical", 12.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540369/SRR540369"),
    ("TF6", "SRR540370", "typical", 15.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540370/SRR540370"),
    ("FL1", "SRR540423", "flocculate", 3.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540423/SRR540423"),
    ("FL2", "SRR540589", "flocculate", 6.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540589/SRR540589"),
    ("FL3", "SRR540590", "flocculate", 9.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540590/SRR540590"),
    ("FL4", "SRR540631", "flocculate", 12.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540631/SRR540631"),
    ("FL5", "SRR540632", "flocculate", 15.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540632/SRR540632"),
    ("FL6", "SRR540633", "flocculate", 18.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540633/SRR540633"),
    ("FL7", "SRR540824", "flocculate", 21.0, "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR540824/SRR540824"),
]


def _measure_read_length(fq_path: Path, n_reads: int = 1000) -> tuple[float, float]:
    lengths = []
    opener = gzip.open if fq_path.suffix == ".gz" else open
    with opener(fq_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i % 4 == 1:
                lengths.append(len(line.strip()))
                if len(lengths) >= n_reads:
                    break
    arr = np.asarray(lengths, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


def quantify_all(threads: int = 8, dl_workers: int = 4) -> None:
    if not IDX_PATH.exists():
        raise FileNotFoundError(f"Missing kallisto index: {IDX_PATH}")
    KALLISTO_DIR.mkdir(parents=True, exist_ok=True)
    TMP_FASTQ_DIR.mkdir(parents=True, exist_ok=True)

    pending = [r for r in RUNS if not (KALLISTO_DIR / r[0] / "abundance.tsv").exists()]
    if not pending:
        print("All 13 samples already quantified.")
        return

    proc_lock = threading.Lock()

    def _run_one(item: tuple[str, str, str, float, str]) -> None:
        sid, srr, cond, hour, url = item
        out_sample = KALLISTO_DIR / sid
        sra_path = TMP_FASTQ_DIR / f"{srr}.sra"
        fq_path = TMP_FASTQ_DIR / f"{srr}.fastq"

        t0 = time.perf_counter()
        print(f"[DOWN] {sid} ({srr}, {cond} {hour}h) from NCBI S3 ...", flush=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-C", "-", url, "-o", str(sra_path)],
            check=True,
        )
        t_dl = time.perf_counter() - t0
        sz_mb = sra_path.stat().st_size / (1024.0 * 1024.0)
        print(f"[DLOK] {sid} ({srr}): {sz_mb:.0f} MB in {t_dl:.1f}s ({sz_mb / max(t_dl, 0.1):.1f} MB/s)", flush=True)

        with proc_lock:
            t1 = time.perf_counter()
            subprocess.run(
                [
                    "fasterq-dump",
                    "--threads",
                    str(threads),
                    "--outdir",
                    str(TMP_FASTQ_DIR),
                    "--temp",
                    str(TMP_FASTQ_DIR),
                    "--force",
                    str(sra_path),
                ],
                check=True,
            )
            if not fq_path.exists():
                # Handle unexpected split naming fallback
                matches = sorted(TMP_FASTQ_DIR.glob(f"{srr}*.fastq"))
                if not matches:
                    raise FileNotFoundError(f"fasterq-dump produced no FASTQ for {srr}")
                fq_path = matches[0]

            mean_len, sd_len = _measure_read_length(fq_path)
            frag_l = 180.0 if mean_len <= 60.0 else 200.0
            frag_s = 30.0
            out_sample.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "kallisto",
                    "quant",
                    "-i",
                    str(IDX_PATH),
                    "-o",
                    str(out_sample),
                    "--single",
                    "-l",
                    f"{frag_l:.0f}",
                    "-s",
                    f"{frag_s:.0f}",
                    "-t",
                    str(threads),
                    str(fq_path),
                ],
                check=True,
            )
            t_q = time.perf_counter() - t1

            # Clean temporary SRA and FASTQ immediately to keep disk footprint minimal
            sra_path.unlink(missing_ok=True)
            for p in TMP_FASTQ_DIR.glob(f"{srr}*.fastq"):
                p.unlink(missing_ok=True)

            info_path = out_sample / "run_info.json"
            if info_path.exists():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                print(
                    f"[DONE] {sid} ({srr}): len={mean_len:.1f}±{sd_len:.1f} | "
                    f"{info.get('n_pseudoaligned', 0):,} / {info.get('n_processed', 0):,} "
                    f"({info.get('p_pseudoaligned', 0):.1f}%) in {t_q:.1f}s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=dl_workers) as pool:
        futs = [pool.submit(_run_one, item) for item in pending]
        for fut in as_completed(futs):
            fut.result()


def analyze_and_compare() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tx2gene, ann_df = parse_yeast_cdna_annotations(CDNA_FA)

    abundance_paths: dict[str, Path] = {}
    obs_rows = []
    print("=== kallisto Pseudoalignment Summary ===")
    print(f"  {'sample':<6} {'SRR':<11} {'cond':<11} {'hr':>4} {'processed':>12} {'aligned':>12} {'%aln':>6}")
    for sid, srr, cond, hour, _url in RUNS:
        ab = KALLISTO_DIR / sid / "abundance.tsv"
        if not ab.exists():
            raise FileNotFoundError(f"Missing {ab}; run with --quantify first.")
        abundance_paths[sid] = ab
        info = json.loads((KALLISTO_DIR / sid / "run_info.json").read_text(encoding="utf-8"))
        print(
            f"  {sid:<6} {srr:<11} {cond:<11} {hour:>4.0f} "
            f"{info.get('n_processed', 0):>12,} {info.get('n_pseudoaligned', 0):>12,} "
            f"{info.get('p_pseudoaligned', 0):>5.1f}%"
        )
        obs_rows.append(
            {
                "sample_id": sid,
                "condition": cond,
                "hour": hour,
                "fermentation_run": f"{cond}_run1",
                "p_pseudoaligned": float(info.get("p_pseudoaligned", np.nan)),
            }
        )
    obs_df = pd.DataFrame(obs_rows).set_index("sample_id")
    obs_df.index = obs_df.index.astype(str)

    # Ingest exact tximport lengthScaledTPM from kallisto!
    t0 = time.perf_counter()
    adata = ltx.io.read_kallisto_quant(
        abundance_paths,
        obs_df,
        tx2gene=tx2gene,
        prior=1.0,
        normalize="median_of_ratios",
        time_col="hour",
        group_col="condition",
        subject_col="fermentation_run",
    )
    var_df = ann_df.reindex(adata.var_names).copy()
    var_df["symbol"] = var_df["symbol"].fillna(pd.Series(adata.var_names, index=adata.var_names)).astype(str)
    var_df["biotype"] = var_df["biotype"].fillna("unknown").astype(str)
    for c in ("symbol", "biotype"):
        adata.var[c] = var_df[c].to_numpy()
    t_ing = time.perf_counter() - t0
    print(f"\nIngested kallisto lengthScaledTPM: {adata.n_obs} obs x {adata.n_vars} genes ({t_ing:.2f}s)")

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

    res = ltx.LongitxResult.from_anndata(adata, name="kal_df2_voom")
    res.add_contrast(
        "kal_df3_voom",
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

    print(f"kal_df2_voom runtime (fit+DTW): {t_fit:.2f}s")
    for cn in ("kal_df2_voom", "kal_df3_voom"):
        cr = res.contrasts[cn]
        df = cr.stats
        print(f"\n--- Contrast: {cn} ---")
        print(f"  formula:        {cr.meta['formula']} | mode={cr.meta['inference_mode']} | weights={cr.meta['weights_mode']}")
        print(f"  warnings:       {cr.meta['small_n_warnings']}")
        print(f"  status counts:  {df['ltx_status'].astype(str).value_counts().to_dict()}")
        print(f"  regime counts:  {df['ltx_regime'].astype(str).value_counts().to_dict()}")
        print(f"  q<=0.05: {int((df['ltx_qval'] <= 0.05).sum())} | p<=0.01: {int((df['ltx_pval'] <= 0.01).sum())}")

    gene_sets = build_yeast_pathway_sets(adata.var_names, var_df)
    pw_df = res.add_pathways(
        "kal_df2_voom", gene_sets, key="yeast_pathways", method="competitive", use_vif=True
    )
    print("\n=== Yeast Pathway Enrichment (kal_df2_voom, competitive + residual VIF) ===")
    cols_show = ["pathway", "n_genes", "vif", "mean_omnibus_stat", "omnibus_qval", "amplitude_qval", "phase_qval", "pathway_regime"]
    print(pw_df[cols_show].to_string(index=False))

    for reg in ("amplitude", "timing", "both"):
        print_top_by_regime(res, "kal_df2_voom", var_df, reg, n=10)

    # Direct comparison against GEO RPKM benchmark
    geo_csv = OUT_DIR / "gse41834_geo_full_df2_voom.csv"
    if geo_csv.exists() and GEO_DIR.exists():
        geo_stats = pd.read_csv(geo_csv, index_col=0)
        kal_stats = res.table("kal_df2_voom")
        shared = geo_stats.index.intersection(kal_stats.index)
        g_s = geo_stats.loc[shared]
        k_s = kal_stats.loc[shared]

        print(f"\n=== Direct Comparison: GEO RPKM vs End-to-End kallisto lengthScaledTPM ({len(shared)} shared genes) ===")
        for col, label in [
            ("ltx_de_stat", "F-stat"),
            ("ltx_amplitude_shift", "Amplitude shift"),
            ("ltx_phase_lag", "Phase lag"),
        ]:
            ok = np.isfinite(g_s[col].to_numpy(dtype=float)) & np.isfinite(k_s[col].to_numpy(dtype=float))
            rho, pval = stats.spearmanr(g_s.loc[ok, col], k_s.loc[ok, col])
            print(f"  {label:<18}: Spearman rho={rho:.4f} (n={int(np.sum(ok))}, p={pval:.2e})")

        sig_geo = set(g_s.index[g_s["ltx_qval"] <= 0.05])
        sig_kal = set(k_s.index[k_s["ltx_qval"] <= 0.05])
        overlap = sig_geo & sig_kal
        print(
            f"  q<=0.05 overlap   : GEO={len(sig_geo)}, kallisto={len(sig_kal)}, "
            f"shared={len(overlap)} ({100.0 * len(overlap) / max(1, len(sig_geo | sig_kal)):.1f}% Jaccard)"
        )
        # Regime confusion matrix across shared genes
        ct = pd.crosstab(g_s["ltx_regime"].astype(str), k_s["ltx_regime"].astype(str), rownames=["GEO"], colnames=["kallisto"])
        print("\n  Regime agreement (GEO rows vs kallisto cols):")
        print(ct.to_string())

        # Per-sample log2 expression correlation
        geo_rpkm, geo_obs, _ = load_gse41834_geo(ann_df)
        ad_geo = ltx.io.from_length_scaled_tpm(
            geo_rpkm, geo_obs, prior=1.0, normalize="median_of_ratios",
            time_col="hour", group_col="condition", subject_col="fermentation_run",
        )
        g_genes = ad_geo.var_names.intersection(adata.var_names)
        g_idx = [int(ad_geo.var_names.get_loc(x)) for x in g_genes]
        k_idx = [int(adata.var_names.get_loc(x)) for x in g_genes]
        sample_rs = []
        for s_i, s_name in enumerate(adata.obs_names):
            gi_row = int(ad_geo.obs_names.get_loc(s_name))
            r = float(np.corrcoef(ad_geo.X[gi_row, g_idx], adata.X[s_i, k_idx])[0, 1])
            sample_rs.append(r)
        print(
            f"\n  Per-sample log2 expr Pearson r (kallisto vs GEO): "
            f"min={min(sample_rs):.4f}, median={np.median(sample_rs):.4f}, max={max(sample_rs):.4f}"
        )

    res.save_bundle(
        BUNDLE_DIR,
        format="parquet",
        include_expression=True,
        include_report=True,
        float32_trajectories=True,
        report_covariate=None,
        report_max_genes=300,
    )
    plt.close(ltx.pl.dynamics_map(res, contrast="kal_df2_voom", color_by="regime", save=str(OUT_DIR / "gse41834_kallisto_dynamics_map.png")))
    plt.close(ltx.pl.qc_variance(res, contrast="kal_df2_voom", save=str(OUT_DIR / "gse41834_kallisto_qc.png")))
    print(f"\nSaved kallisto bundle & report to {BUNDLE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantify", action="store_true", help="Download ENA FASTQs and run kallisto")
    parser.add_argument("--analyze", action="store_true", help="Run longitx and compare with GEO RPKM")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.quantify and not args.analyze:
        args.quantify = True
        args.analyze = True
    if args.quantify:
        quantify_all(threads=args.threads)
    if args.analyze:
        analyze_and_compare()


if __name__ == "__main__":
    main()
