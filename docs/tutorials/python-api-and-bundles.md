# Python API & Open-Standard Output Bundles

Every `longitx run` CLI execution produces the exact same open-standard directory bundle consumed by `LongitxResult` in Python, Jupyter, R, DuckDB, or Polars.

## Bundle Layout

```text
results/
├── manifest.json                   # Schema version, format, contrast metadata, paths
├── obs.parquet                     # Sample metadata (+ size factors)
├── var_annotations.parquet         # Optional symbol / biotype columns
├── expression.h5ad                 # Full AnnData (omitted with --no-expression)
├── report.html                     # 100% offline interactive SVG explorer
├── tables/
│   ├── contrast_total.parquet      # Per-gene REML/EB + DTW stats
│   ├── contrast_adjusted.parquet   # (when dual-contrast enabled)
│   ├── comparison_*.parquet        # total vs adjusted comparison
│   └── pathways_*.parquet          # Pathway enrichment + direction + ORA
└── trajectories/
    ├── fitted_curves.parquet       # Tidy (contrast, gene, group, time, mean, se)
    ├── diff_curves.parquet         # Tidy (contrast, gene, time, diff)
    ├── dtw_lag_profiles.parquet    # Tidy (contrast, gene, time, lag)
    └── spline_coefs_*.npy          # Fitted fixed-effect coefficients
```

Pass `--format tsv` (or omit `pyarrow`) to write plain TSV files instead of Parquet.

## Loading a CLI Bundle in Python

```python
import longitx as ltx

# Full load (includes expression.h5ad for replicate spaghetti points & residual VIF)
res = ltx.LongitxResult.load_bundle("results/")

# Lightweight load (stats + curves only — tiny memory footprint, works for all plots!)
res_light = ltx.LongitxResult.load_bundle("results/", load_expression=False)

# Filter & sort in one line
timing = res.table("total", regime=["timing", "both"], max_qval=0.05, sort_by="ltx_phase_lag")
print(timing[["ltx_de_stat", "ltx_qval", "ltx_amplitude_shift", "ltx_phase_lag"]].head())
```

## Multi-Contrast Analysis with Zero Matrix Duplication

`LongitxResult` shares one underlying `AnnData.X` across any number of contrasts:

```python
# Add an interaction-only test (ignores constant baseline offsets) without copying .X
res.add_contrast("interaction_only", test="interaction", df=3)

# Re-run DTW shape decomposition with custom thresholds directly on TrajectoryTensor
# (works even when load_expression=False!)
res.decompose_contrast("total", eval_domain="overlap", amplitude_thresh=0.5, qval_thresh=0.05)

# Compare any two registered contrasts gene by gene
comp = res.compare("total", "interaction_only")
print(comp["dual_regime"].value_counts())
```

## Tidy Exports for Custom Plotting (`seaborn`, `plotly`, `altair`, `xarray`)

```python
genes = timing.index[:4].tolist()
obs_df, fit_df = res.tidy_gene(genes, baseline_center=False)

# feed directly into seaborn / plotly / altair
import seaborn as sns
sns.relplot(data=fit_df, x="time", y="mean", hue="group", col="gene", kind="line", col_wrap=2)

# Optional xarray DataArray view of the 3D (gene, group, time) tensor
ds = res.contrasts["total"].trajectories.to_xarray()
```

## Re-saving Compact Bundles

For sharing or archiving huge cohorts, drop `expression.h5ad` and cast fitted trajectory curves to `float32`:

```python
res.save_bundle(
    "results_compact/",
    format="parquet",
    include_expression=False,
    float32_trajectories=True,
    report_scale="linear",
)
```
