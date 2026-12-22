# longitx

**Zero-R, Python (`AnnData`) + Rust longitudinal bulk RNA-seq trajectory analysis.**

`longitx` compares gene and pathway expression trajectories across experimental conditions or groups—from exploratory `1 v 1` runs and small-$n$ duplicates (`2 v 2` or `3 v 3`) to large repeated-measures cohorts (`n = 10–50+`/group)—with fully user-customizable sample-level covariates and a fast, deterministic Rust core (`faer` + `rayon`).

## What Questions Does `longitx` Answer?

1. **Which genes and pathways diverge over time?**
   Natural cubic spline mixed-effects REML regression (or fixed-effects + EB moderation for `1 v 1` hypothesis generation) with `voom`-style precision weights and Smyth Empirical Bayes variance moderation.
2. **How do they diverge — *amplitude*, *timing/phase*, or *both*?**
   Constrained Sakoe–Chiba Dynamic Time Warping (DTW) decomposes every fitted trajectory pair into an amplitude shift and a signed phase lag (with automatic low-warp cleanup and asynchronous overlap-window guards).
3. **What persists beyond time-varying covariates?**
   Dual-contrast modeling (`total` vs `covariate_adjusted`) conditions on any numeric or categorical `.obs` covariates you specify—separating intrinsic transcriptional rewiring from shifts explained by external measurements.

## End-to-End Workflow

```mermaid
flowchart LR
    A["Raw FASTQ / SRA"] --> B["kallisto or Salmon<br/>quantification"]
    B --> C["longitx init &amp; check<br/>(metadata + overlap guard)"]
    M["Merged TPM/RPKM Matrix<br/>(nf-core / GEO)"] --> C
    C --> D["longitx run<br/>(REML/EB + DTW + Pathways)"]
    D --> E["Parquet / TSV Bundle<br/>+ manifest.json"]
    D --> F["Interactive report.html<br/>(100% offline)"]
    E --> G["longitx table / plot<br/>pathways / Python API"]
```

## 60-Second Quickstart

=== "CLI (zero scripting)"

    ```bash
    # 1. Scaffold a sample sheet (and starter TOML config) from a matrix or quant folder
    longitx init --from-matrix tpm.tsv -o samples.csv --with-config

    # 2. Validate sample IDs, replicate counts, time overlap, and covariates before fitting
    longitx check --samples samples.csv --matrix tpm.tsv --covariates batch

    # 3. Run the full pipeline -> Parquet/TSV bundle + self-contained interactive report.html
    longitx run --config longitx.toml

    # 4. Inspect timing-shifted genes and export publication figures
    longitx table longitx_out --regime timing --max-q 0.05 --top 15
    longitx plot longitx_out --kind gene --genes GENE_A,GENE_B --scale linear -o figs/
    ```

=== "Python API (`AnnData`)"

    ```python
    import longitx as ltx

    # Run on a synthetic fixture or your own ingested AnnData
    adata = ltx.datasets.make_small_n_covariate_fixture()

    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)

    res = dual.to_result()
    print(res.table("total", regime="timing", max_qval=0.05).head())

    # Open-standard Parquet/TSV bundle + offline interactive HTML explorer
    res.save_bundle("longitx_out", report_covariate="covariate_a")
    ```

## Next Steps

- **[Installation](getting-started/installation.md)** — set up Python, Rust, `longitx`, and optional `kallisto`/`salmon`.
- **[Formatting Input Data](getting-started/input-formatting.md)** — prepare `samples.csv`, external covariates, `tx2gene.tsv`, gene annotations, and `.gmt` pathway files.
- **[Raw Reads to longitx](tutorials/raw-reads-to-longitx.md)** — complete guide from FASTQ/SRA through `kallisto` or `Salmon`.
- **[Real-World Use Case: GSE41834](tutorials/gse41834-use-case.md)** — worked CLI walkthrough on 13 real yeast fermentation RNA-seq runs with generated figures and outputs.
- **[Replicated Bacterial Use Case: GSE189556](tutorials/gse189556-use-case.md)** — end-to-end `kallisto → longitx` walkthrough on 41 *B. subtilis* fed-batch bioreactor runs with promoter clustering and GEO concordance analysis.
- **[Use Cases & Package Comparisons](methods/use-cases-and-comparisons.md)** — how `longitx` compares with DESeq2, limma-voom, dream, ImpulseDE2, and maSigPro.
