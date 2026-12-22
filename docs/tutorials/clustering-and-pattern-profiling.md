# Expression Pattern Profiling & Clustering (Promoter / Candidate Selection)

Whether you are searching for **native promoters with a target temporal expression profile** (e.g., strong constitutive, early-on/late-off, mid-phase pulse, or late-inducible) or grouping co-expressed modules over time, `longitx cluster` (and `ltx.tl.cluster_trajectories`) solves two tasks in one step:

1. **Clusters genes by temporal *shape*** (z-scored fitted curves, so clustering groups genes by Pearson correlation regardless of baseline magnitude).
2. **Ranks candidates *within each cluster* by expression strength** (`tpm_amplitude`, `peak_tpm`, `mean_tpm`, `dynamic_range`, `fold_change`, or `corr_to_centroid`).

Genes with flat, stable expression (`dynamic_range_log2 < --min-dynamic-range`) are automatically separated into a dedicated **`constitutive`** cluster (`C0`), ranked by mean TPM.

## Quickstart

=== "CLI"

    ```bash
    # Profile all expressed genes in a single condition, filter out noisy/low hits,
    # and export one ranked TSV per pattern cluster + multi-panel figure
    longitx cluster results/ \
      --mode group \
      --group typical \
      --min-peak-tpm 10 \
      --min-corr 0.8 \
      --rank-by peak_tpm \
      -o promoter_profiles/
    ```

=== "Python API"

    ```python
    import longitx as ltx

    # Works even on lightweight bundles without expression.h5ad!
    res = ltx.LongitxResult.load_bundle("results/", load_expression=False)

    cl = ltx.tl.cluster_trajectories(
        res,
        mode="group",
        group="typical",
        n_clusters="auto",
        min_dynamic_range=0.5,
        min_peak_tpm=10.0,
        min_corr=0.8,
        rank_by="peak_tpm",
    )

    print(cl.summary)
    mid_pulse = cl.assignments[cl.assignments["cluster_label"].str.contains("mid_peak")]
    print(mid_pulse[["gene", "symbol", "rank_in_cluster", "corr_to_centroid", "peak_tpm", "fold_change"]].head(10))

    # Multi-panel plot in zscore (shape), log2, or linear TPM scale
    ltx.pl.clusters(cl, scale="zscore")
    ```

## Output Files (`-o promoter_profiles/`)

```text
promoter_profiles/
├── cluster_report.html             # 100% offline interactive HTML explorer (cards, sparklines, overlay, CSV export)
├── clusters_summary.tsv            # One row per cluster: shape label, n_genes, peak_time, top 5 hits
├── clusters_ranked.tsv             # Every retained gene, ordered by (cluster, rank_in_cluster)
├── cluster_profiles.png            # Multi-panel grid: member traces + IQR ribbon + top hits
└── per_cluster/
    ├── constitutive.tsv            # Flat genes ranked by mean_tpm
    ├── C1_mid_valley.tsv           # Each dynamic shape cluster has its own ranked TSV
    ├── C2_early_falling.tsv
    └── ...
```

Open `promoter_profiles/cluster_report.html` in any browser to click between pattern cards with inline sparklines, inspect any candidate overlaid on its cluster IQR ribbon (in Z-score, log2, or length-de-biased linear TPM) with optional **`±1.96 SE` ribbons**, search across gene IDs/symbols/aliases/nested GFF3 annotations, filter by **Min Peak TPM**, **Max Basal** (leakiness), fold-change, or correlation, pin **2–5 promoters** into the shortlist cart to overlay them on a shared scale, export SVG/PNG directly from the browser, and download filtered or shortlist candidates as CSV. (Pass `--no-html` to skip generating it, or `--max-html-genes-per-cluster N` to control the embedded cap.)

## Choosing Clustering & Ranking Options

| Goal | Recommended Flags |
| :--- | :--- |
| **Strong constitutive promoters** | Look at `per_cluster/constitutive.tsv` (`C0`, with `constitutive_tier` tertiles `low`/`medium`/`high` and `corr_to_centroid = NaN`; adjust `--min-dynamic-range 0.3` for stricter flatness) |
| **Most stable constitutive promoters** | `--rank-by stability` (combines `temporal_cv`, `replicate_cv`, and `cross_group_range_log2`) or `--rank-by temporal_cv` (ascending) |
| **Inducible / switch-on promoters with biggest swing** | `--rank-by tpm_amplitude` (or `--rank-by fold_change` for strict on/off ratio); check **`t½` (`t_half_max`)** for induction timing |
| **Low-leakiness inducible promoters** | Filter `Max Basal` in `cluster_report.html` (or `min_tpm` column in TSVs) alongside `--min-peak-tpm` |
| **Cleanest textbook shape matches** | Add `--min-corr 0.85` (or `--rank-by corr_to_centroid`) |
| **Cluster *treatment-vs-control* divergence patterns** | `--mode diff --max-q 0.05` (groups genes by how `B - A` unfolds over time; `*_tpm` and `fold_change` are set to `NaN` and ranking uses `dynamic_range_log2`) |
| **Cluster joint two-condition shapes** | `--mode joint --max-q 0.05` (concatenates `[f_A(t), f_B(t)]`) |
| **Avoid low-count noise** | `--min-peak-tpm 10` (or `50` when selecting high-strength promoters) |
| **Fixed number of modules** | `--n-clusters 6` (default `auto` selects $K$ via Calinski–Harabasz score) |
| **Control extrapolation domain** | `--eval-domain observed` (default: clips `mode=group` to that group's observed time range) vs `--eval-domain full` |

## Real Example: Yeast Promoter Panel from GSE41834

Running the command above directly on the GSE41834 `kallisto` bundle (6,197 expressed genes passing `min_peak_tpm=10` and `min_corr=0.8`) automatically recovers classic yeast promoter families grouped by exact temporal profile:

| Cluster | Label | Genes | Peak Time (h) | Median Fold-Change | Top Ranked Candidates (`peak_tpm`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `C0` | **`constitutive`** | 382 | — | 1.26× | `PRY1`, `GLT1`, `CHC1`, `APE2`, `CYR1` |
| `C1` | `C1_mid_valley` | 276 | 1.0 | 2.64× | `PMA1`, `FKS1`, `PDI1`, `TIR2`, `RPP0` |
| `C2` | **`C2_early_falling`** | 479 | 1.0 | 3.18× | `TAR1`, **`ENO2`**, **`FBA1`**, **`TEF1`**, **`TDH2`** |
| `C3` | **`C3_late_falling`** | 1,461 | 6.3 | 6.35× | **`PGK1`**, `TIR4`, `HPF1`, `YCR013C`, `YLR154W-E` |
| `C4` | **`C4_mid_peak`** | 598 | 9.2 | 3.45× | `TIP1`, `OLE1`, **`FAS1`**, **`ACC1`**, **`FAS2`** |
| `C5` | **`C5_mid_peak_2`** | 219 | 12.0 | 2.14× | `NCA3`, **`CTT1`**, `MSC1`, `PLB1`, **`SOD2`** |
| `C6` | **`C6_late_rising`** | 1,627 | 21.0 | 7.52× | **`HSP30`**, **`ISF1`**, `YHR054C`, **`BTN2`**, `YBL111C` |
| `C7` | `C7_mid_valley_2` | 582 | 21.0 | 4.17× | `CWP2`, `HXT4`, `CIS3`, `CDC19`, `ADH1` |
| `C8` | **`C8_late_rising_2`** | 573 | 21.0 | 3.43× | `SPI1`, **`HXT6`**, **`YGP1`**, **`GDB1`**, **`GPH1`** |

![GSE41834 Expression Pattern Clusters](../assets/gse41834/cluster_profiles.png)

!!! tip "Observed-Window Clipping & Length De-biasing"
    By default, `longitx cluster` uses `--eval-domain observed` to clip each group's fitted curve to its own observed time range (preventing asynchronous extrapolation artifacts such as `typical` yeast peaking at `21 h` when only sampled `1–15 h`). When ingested from Salmon or kallisto with count columns, `peak_tpm` / `min_tpm` / `tpm_amplitude` automatically apply `ltx_tpm_scale` so short and long genes are compared on true length-normalized TPM. (Pass `--eval-domain full` only if you explicitly want the shared full grid.)
