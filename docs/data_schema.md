# longitx AnnData Schema Contract

All ingestion pipelines (`lengthScaledTPM` from Salmon, kallisto, or `nf-core/rnaseq`) normalize into a single, validated `AnnData` schema.

## 1. Expression Matrices (`.X` and `.layers`)

| Slot | Dtype & Layout | Contents |
| :--- | :--- | :--- |
| `.X` | Contiguous `float64` | Primary modeling matrix (`log2(lengthScaledTPM + prior)` or variance-stabilized values). |
| `.layers["length_scaled_tpm"]` | `float64` | Preserved raw `lengthScaledTPM` (count-scale) values for auditability and within-gene DE/`voom`. |
| `.layers["tpm"]` | `float64` (optional) | True length-normalized gene-level TPM persisted by `read_salmon_quant` / `read_kallisto_quant` when count columns are present. |
| `.layers["ltx_weights"]` | `float64` (optional) | Per-observation precision weights when `fit_trajectories(..., weights="voom")` or custom weights are used. |

## 2. Sample Metadata & User-Defined Covariates (`.obs`)

### Required Columns
Column names default to the names below and may be customized via `subject_col`, `group_col`, and `time_col`:
- `subject_id` (categorical/str): Unique subject, donor, replicate, or run identifier.
- `group` (categorical/str): Experimental condition or group label (2 or more groups).
- `time` (float64): Numeric sampling time (or any continuous progression axis chosen by the user).
- `ltx_size_factor` (float64, optional): Sample scaling factor written when `normalize="median_of_ratios"` or `"tmm"` is enabled during ingestion.

### User-Defined Covariates (Optional)
`longitx` does not hardcode or assume domain-specific covariate names. Any additional `.obs` column may be supplied via `covariates=[...]`:
- **Numeric (`float64`):** Mean-centered and scaled automatically prior to fitting (e.g., physiological measurements, clinical scores, dosing/exposure levels, library quality metrics, or bioprocess readouts such as biomass/productivity).
- **Categorical / string:** One-hot encoded relative to the alphabetically first reference level (e.g., batch, site, lot, or plate identifiers).

## 3. Per-Gene Results Table (`.var`)

| Column | Dtype | Description |
| :--- | :--- | :--- |
| `ltx_de_stat` | `float64` | Moderated omnibus `group × time` test statistic. |
| `ltx_eb_f_stat` | `float64` | Empirical Bayes moderated F-statistic (preserved alongside permutation stats). |
| `ltx_perm_stat` | `float64` (optional) | Subject-block permutation test statistic when permutations are run. |
| `ltx_pval` | `float64` | Raw or permutation p-value for the active contrast. |
| `ltx_qval` | `float64` | Multiple-testing adjusted q-value (BH FDR). |
| `ltx_eb_var` | `float64` | Empirical Bayes moderated residual variance estimate. |
| `ltx_gene_mean` | `float64` | Per-gene mean expression computed during REML fitting (enables lightweight QC without `.h5ad`). |
| `ltx_gene_length` | `float64` (optional) | Cross-sample average effective gene length (bp) from Salmon/kallisto ingestion. |
| `ltx_tpm_scale` | `float64` (optional) | Per-gene scale factor converting normalized count-scale curves back to length-de-biased TPM. |
| `ltx_status` | `str` | One of `ok`, `boundary_var`, `low_expr`, `underpowered_n`. |
| `ltx_amplitude_shift` | `float64` | Magnitude of value-axis divergence after warping alignment. |
| `ltx_signed_amplitude` | `float64` | Signed time-averaged difference (`group_b - group_a`) after alignment. |
| `ltx_phase_lag` | `float64` | Slope-weighted timing shift derived from constrained DTW warping. |
| `ltx_dtw_dist` | `float64` | $\sqrt{T}$-normalized constrained Sakoe–Chiba DTW distance between group mean curves. |
| `ltx_max_signed_log2fc` | `float64` | Largest signed log2 fold-change between `group_b` and `group_a` inside the overlap window. |
| `ltx_t_max_diff` | `float64` | Time point inside the overlap window attaining `ltx_max_signed_log2fc`. |
| `ltx_t_onset` | `float64` | First overlap time point where `|diff|` reaches `max(amplitude_thresh, 0.20 * max_abs_diff)`. |
| `ltx_t_peak_a`, `ltx_t_peak_b` | `float64` | Fitted peak times for `group_a` and `group_b` restricted to the overlap window. |
| `ltx_delta_peak_time` | `float64` | Peak time shift (`ltx_t_peak_b - ltx_t_peak_a`) inside the overlap window. |
| `ltx_direction` | `str` | One of `up`, `down`, `biphasic`, or `none`. |
| `ltx_regime` | `str` | Classification: `amplitude`, `timing`, `both`, `omnibus` (FDR-significant, sub-threshold), or `null`. |

## 4. Dense Trajectory Arrays (`.varm`)

- `ltx_group_means`: Fitted mean trajectories per group across the evaluation time grid (`(n_genes, n_groups * T)`).
- `ltx_group_se`: Pointwise standard errors for fitted group mean trajectories (`(n_genes, n_groups * T)`).
- `ltx_spline_coefs`: Per-gene spline fixed-effect coefficients (`(n_genes, p)`).
- `ltx_diff_curve`: Estimated difference curve (`group_b - group_a`) across the evaluation time grid (`(n_genes, T)`).
- `ltx_dtw_path`: Per-gene DTW lag profile along the evaluation time grid (`(n_genes, T)`).

## 5. Provenance & Model Metadata (`.uns["longitx"]`)

- `schema_version`: Semantic version of the `longitx` contract.
- `formula`: Model formula string (e.g., `~ group * ns(time, df=3) + (1 | subject_id)`).
- `contrast_type`: `total` or `covariate_adjusted`.
- `inference_mode`: One of `exploratory_fixed_effects_eb` (`1 v 1`), `small_n_eb_unbalanced` (`1 v 2+`), `small_n_eb` (`2 v 2+`), `full_reml_eb` (`>= 3/group`), or `full_reml_eb_perm` (with subject-block permutations).
- `rng_seed`: Integer seed used for deterministic fixtures and resampling.
- `dtw_window`: Sakoe–Chiba band constraint parameter (or `None` before shape decomposition).
- `n_permutations`: Number of executed permutations (or `None` when skipped in small-$n$ mode).
- `small_n_warnings`: List of active diagnostic flags (e.g., `["n_per_group_lt_3_using_eb_only"]`).
- `time_col`, `group_col`, `subject_col`: Column names used from `.obs`.
- `covariates`: List of user-supplied covariate column names included in the fit.
- `expression_unit`, `has_true_tpm`: Tracks whether `.X` originates from count-scale `length_scaled_counts` or TPM and whether length-de-biased TPM scaling is available.
- `median_lag1_autocorr`: Median within-subject lag-1 residual autocorrelation (triggers `within_subject_autocorrelation_detected` warning when `> 0.30`).

Dual-contrast comparison tables (`comparison_<a__vs__b>.<ext>`) include continuous `effect_attenuation` (`1 - stat_b / stat_a` alongside trajectory norm ratios) in addition to binary `dual_regime` labels.

## 6. Multi-Contrast View (`LongitxResult`) & Open-Standard Output Bundle

Alongside single-contrast `.h5ad` archival, `longitx` provides a lightweight `LongitxResult` facade wrapping one shared `AnnData` (zero `.X`/`.layers` duplication) with typed `ContrastResult` and 3D `TrajectoryTensor` `(gene, group, time)` views, plus an open-standard directory bundle exported via `res.save_bundle(out_dir, format="parquet"|"tsv")`:

```text
out_dir/
├── manifest.json                 # Schema version, format, contrast metadata, small-N warnings, seed
├── obs.<parquet|tsv>             # Sample metadata and user covariates
├── var_annotations.<parquet|tsv> # Optional non-ltx gene annotations (e.g. symbol, biotype)
├── tables/
│   ├── contrast_<name>.<ext>     # Per-gene DE + DTW statistics
│   ├── comparison_<a__vs__b>.<ext>
│   └── pathways_<contrast>_<key>.<ext>
├── trajectories/
│   ├── fitted_curves.<ext>       # Tidy (contrast, gene, group, time, mean, se); CI bounds computed on demand by to_tidy()
│   ├── diff_curves.<ext>         # Tidy (contrast, gene, time, diff)
│   ├── dtw_lag_profiles.<ext>    # Tidy (contrast, gene, time, lag)
│   └── spline_coefs_<name>.npy
├── expression.h5ad               # Optional (omitted when include_expression=False)
└── report.html                   # Self-contained interactive HTML explorer (zero external assets)
```
