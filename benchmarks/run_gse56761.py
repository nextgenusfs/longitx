"""Real-world benchmark on NCBI GEO GSE56761 (S. pombe osmotic stress time course).

Compares:
  1. pcTPM + unweighted REML (df=5, baseline before upgrades)
  2. median_of_ratios (protein_coding anchor) + voom precision weights + df="saturated"
  3. median_of_ratios + voom weights + df="saturated" + rep_batch covariate
  4. median_of_ratios + voom weights + df=3 (verifies spline_df_underfit_detected warning)

Exports a clean, offline interactive HTML explorer (`report_covariate=None` by default)
with `symbol` and `biotype` annotations and float32-compressed Parquet trajectories.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import longitx as ltx

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "GSE56761_RPKM_expressions.txt.gz"
OUT_DIR = ROOT / "out"
BUNDLE_DIR = OUT_DIR / "gse56761_bundle"

SAMPLE_RE = re.compile(r"^(WT|atf21del)_(\d+)_(r\d+)$")
BENCHMARK_GENES = [
    ("SPBC2F12.09c", "atf21"),
    ("SPAC1002.18", "urg3"),
    ("SPAC1002.19", "urg1"),
    ("SPAC1002.17c", "urg2"),
]


def _dir_size_kb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1024.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024.0


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    raw = pd.read_csv(DATA_PATH, sep="\t", low_memory=False)
    sample_cols = [c for c in raw.columns if SAMPLE_RE.match(str(c))]
    expr_raw = raw[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    ids = pd.Index(raw["pombase_id"].astype(str), name="pombase_id")
    expr_raw.index = ids
    pc_mask = (raw["biotype"].astype(str) == "protein_coding").to_numpy()
    pc_sums = expr_raw.loc[pc_mask].sum(axis=0)
    all_sums = expr_raw.sum(axis=0)

    var_df = raw[["symbol", "biotype", "chromosome", "strand"]].copy()
    var_df.index = ids
    for c in var_df.columns:
        var_df[c] = var_df[c].astype(str)

    obs_rows = []
    for sname in sample_cols:
        strain, minute_str, rep = SAMPLE_RE.match(sname).groups()
        minute = float(minute_str)
        obs_rows.append(
            {
                "sample_id": sname,
                "strain": strain,
                "minute": minute,
                "replicate_culture": f"{strain}_{rep}",
                "rep_batch": rep,
                "trna_rrna_ratio": float(
                    expr_raw.loc[raw["biotype"].isin(["tRNA", "rRNA"]).to_numpy(), sname].sum()
                    / pc_sums[sname]
                ),
                "lib_rpkm_sum": float(all_sums[sname]),
            }
        )
    obs_df = pd.DataFrame(obs_rows).set_index("sample_id")
    obs_df.index = obs_df.index.astype(str)
    return expr_raw, obs_df, var_df, pc_mask


def print_contrast_summary(res: ltx.LongitxResult, name: str) -> None:
    cr = res.contrasts[name]
    meta = cr.meta
    df = cr.stats
    qv = df["ltx_qval"].to_numpy(dtype=np.float64)
    pv = df["ltx_pval"].to_numpy(dtype=np.float64)
    print(f"\n--- Contrast: {name} ---")
    print(f"  formula:         {meta.get('formula')} | weights={meta.get('weights_mode')}")
    print(f"  eb_prior_df:     {meta.get('eb_prior_df'):.3f} | consensus_icc: {meta.get('consensus_icc'):.3f}")
    print(f"  warnings:        {meta.get('small_n_warnings')}")
    print(f"  status counts:   {df['ltx_status'].astype(str).value_counts().to_dict()}")
    print(f"  regime counts:   {df['ltx_regime'].astype(str).value_counts().to_dict()}")
    print(
        f"  sig genes:       q<=0.05: {int(np.sum(np.isfinite(qv) & (qv <= 0.05)))} | "
        f"q<=0.10: {int(np.sum(np.isfinite(qv) & (qv <= 0.10)))} | "
        f"p<=0.001: {int(np.sum(np.isfinite(pv) & (pv <= 1e-3)))}"
    )


def print_benchmark_comparison(entries: list[tuple[str, pd.DataFrame]]) -> None:
    print("\n=== Before vs After on Bioconductor `fission` Benchmark Genes ===")
    for label, df in entries:
        pv = df["ltx_pval"].to_numpy(dtype=np.float64)
        order = np.argsort(np.where(np.isfinite(pv), pv, np.inf))
        ranks = np.empty(len(df), dtype=int)
        ranks[order] = np.arange(1, len(df) + 1)
        rmap = dict(zip(df.index.astype(str), ranks))
        print(f"\n  [{label}]  (q<=0.05: {int((df['ltx_qval'] <= 0.05).sum())} | q<=0.10: {int((df['ltx_qval'] <= 0.10).sum())})")
        print(f"  {'pombase_id':<14} {'sym':<6} {'rank':>5} {'F_stat':>8} {'pval':>11} {'qval':>11} {'status':<13} {'regime':<10} {'amp':>7} {'lag':>7}")
        for gid, sym in BENCHMARK_GENES:
            r = df.loc[gid]
            print(
                f"  {gid:<14} {sym:<6} {rmap[gid]:>5} "
                f"{float(r['ltx_de_stat']):>8.2f} {float(r['ltx_pval']):>11.3e} {float(r['ltx_qval']):>11.3e} "
                f"{str(r['ltx_status']):<13} {str(r['ltx_regime']):<10} "
                f"{float(r.get('ltx_amplitude_shift', np.nan)):>7.3f} {float(r.get('ltx_phase_lag', np.nan)):>+7.2f}"
            )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    expr_raw, obs_df, var_df, pc_mask = load_tables()

    # Baseline (before upgrades): pcTPM + unweighted df=5
    pc_sums = expr_raw.loc[pc_mask].sum(axis=0)
    tpm_pc = expr_raw.div(pc_sums, axis=1) * 1e6
    ad_base = ltx.io.from_length_scaled_tpm(
        tpm_pc, obs_df, var=var_df, prior=1.0,
        time_col="minute", group_col="strain", subject_col="replicate_culture",
    )
    ltx.tl.fit_trajectories(
        ad_base, time_col="minute", group_col="strain", subject_col="replicate_culture",
        reference_group="WT", df=5, eb=True, eb_trend=True, test="interaction", min_expr_mean=0.5,
    )
    ltx.tl.decompose_dynamics(ad_base)

    # Upgraded: DESeq2 median_of_ratios (anchored on protein_coding) + voom precision weights + df="saturated"
    ad_mor = ltx.io.from_length_scaled_tpm(
        expr_raw, obs_df, var=var_df, prior=1.0,
        normalize="median_of_ratios", norm_feature_mask=pc_mask,
        time_col="minute", group_col="strain", subject_col="replicate_culture",
    )
    t1 = time.perf_counter()
    ltx.tl.fit_trajectories(
        ad_mor, time_col="minute", group_col="strain", subject_col="replicate_culture",
        reference_group="WT", df="saturated", weights="voom", eb=True, eb_trend=True,
        test="interaction", min_expr_mean=0.5,
    )
    t_voom = time.perf_counter() - t1
    t2 = time.perf_counter()
    ltx.tl.decompose_dynamics(ad_mor)
    t_dtw = time.perf_counter() - t2

    res = ltx.LongitxResult.from_anndata(ad_mor, name="mor_voom_sat")
    res.add_contrast(
        "mor_voom_sat_rep",
        time_col="minute", group_col="strain", subject_col="replicate_culture",
        covariates=["rep_batch"], reference_group="WT",
        df="saturated", weights="voom", eb=True, eb_trend=True,
        test="interaction", min_expr_mean=0.5,
    )
    res.add_contrast(
        "mor_voom_df3",
        time_col="minute", group_col="strain", subject_col="replicate_culture",
        reference_group="WT",
        df=3, weights="voom", eb=True, eb_trend=True,
        test="interaction", min_expr_mean=0.5,
    )
    res.add_contrast(
        "mor_unweighted_sat",
        time_col="minute", group_col="strain", subject_col="replicate_culture",
        reference_group="WT",
        df="saturated", eb=True, eb_trend=True,
        test="interaction", min_expr_mean=0.5,
    )

    print(f"Loaded & built in {time.perf_counter() - t0:.2f}s | mor_voom_sat fit={t_voom:.2f}s | dtw={t_dtw:.2f}s")
    for cn in ("mor_voom_sat", "mor_voom_sat_rep", "mor_unweighted_sat", "mor_voom_df3"):
        print_contrast_summary(res, cn)

    print_benchmark_comparison(
        [
            ("baseline: pcTPM unweighted df=5", ad_base.var),
            ("mor_unweighted_sat (MoR only)", res.contrasts["mor_unweighted_sat"].stats),
            ("mor_voom_sat (MoR + voom)", res.contrasts["mor_voom_sat"].stats),
            ("mor_voom_sat_rep (MoR + voom + rep)", res.contrasts["mor_voom_sat_rep"].stats),
            ("mor_voom_df3 (under-fit check)", res.contrasts["mor_voom_df3"].stats),
        ]
    )

    # Top 15 hits with symbol + biotype in mor_voom_sat
    top_df = res.table("mor_voom_sat", sort_by="ltx_pval", top_n=15)
    print("\n=== Top 15 hits in [mor_voom_sat] ===")
    print(f"  {'pombase_id':<14} {'symbol':<13} {'biotype':<15} {'F_stat':>7} {'pval':>10} {'qval':>10} {'regime':<10} {'amp':>6} {'lag':>7}")
    for gid, r in top_df.iterrows():
        sym = str(var_df.loc[gid, "symbol"])
        bt = str(var_df.loc[gid, "biotype"])
        print(
            f"  {str(gid):<14} {sym[:12]:<13} {bt[:14]:<15} "
            f"{float(r['ltx_de_stat']):>7.2f} {float(r['ltx_pval']):>10.2e} {float(r['ltx_qval']):>10.2e} "
            f"{str(r['ltx_regime']):<10} {float(r['ltx_amplitude_shift']):>6.3f} {float(r['ltx_phase_lag']):>+7.2f}"
        )

    # Biotype enrichment (should emit zero RuntimeWarnings)
    biotype_sets = {str(bt): grp.index.astype(str).tolist() for bt, grp in var_df.groupby("biotype") if len(grp) >= 10}
    pw_df = res.add_pathways("mor_voom_sat", biotype_sets, key="biotype", method="competitive", use_vif=True)
    print("\n=== Biotype Enrichment (mor_voom_sat, competitive + residual VIF) ===")
    cols_show = ["pathway", "n_genes", "vif", "mean_omnibus_stat", "omnibus_qval", "amplitude_qval", "phase_qval", "pathway_regime"]
    print(pw_df[cols_show].to_string(index=False))

    # Save float32-trajectory bundle with clean default HTML report (covariate=(none)!)
    t_s0 = time.perf_counter()
    res.save_bundle(
        BUNDLE_DIR,
        format="parquet",
        include_expression=True,
        include_report=True,
        float32_trajectories=True,
        report_covariate=None,
        report_max_genes=250,
    )
    t_save = time.perf_counter() - t_s0
    t_l0 = time.perf_counter()
    loaded_lite = ltx.LongitxResult.load_bundle(BUNDLE_DIR, load_expression=False)
    t_load_lite = time.perf_counter() - t_l0
    assert loaded_lite.var_annotations is not None and "symbol" in loaded_lite.var_annotations.columns

    print(f"\nBundle round-trip (4 contrasts, float32 trajectories): save={t_save:.2f}s | load_lite={t_load_lite:.2f}s")
    print(f"  Total bundle:     {_dir_size_kb(BUNDLE_DIR):,.1f} KB")
    print(f"  expression.h5ad:  {_dir_size_kb(BUNDLE_DIR / 'expression.h5ad'):,.1f} KB")
    print(f"  report.html:      {_dir_size_kb(BUNDLE_DIR / 'report.html'):,.1f} KB")
    print(f"  trajectories/:    {_dir_size_kb(BUNDLE_DIR / 'trajectories'):,.1f} KB")
    print(f"  tables/:          {_dir_size_kb(BUNDLE_DIR / 'tables'):,.1f} KB")

    # Export updated diagnostic PNGs
    plt.close(ltx.pl.qc_variance(res, contrast="mor_voom_sat", save=str(OUT_DIR / "qc_variance.png")))
    plt.close(ltx.pl.dynamics_map(res, contrast="mor_voom_sat", color_by="regime", top_n_labels=10, save=str(OUT_DIR / "dynamics_map.png")))
    top_genes = list(top_df.index.astype(str)[:6])
    plt.close(ltx.pl.gene_grid(res, top_genes, contrasts=["mor_voom_sat", "mor_unweighted_sat"], save=str(OUT_DIR / "top_genes_grid_voom_vs_unw.png")))
    print("\nSaved diagnostic PNGs to benchmarks/out/")


if __name__ == "__main__":
    main()
