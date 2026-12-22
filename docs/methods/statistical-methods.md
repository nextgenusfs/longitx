# Statistical Methods & Guardrails

`longitx` combines proven repeated-measures linear mixed-effects modeling, Empirical Bayes variance moderation, constrained Dynamic Time Warping, and residual-adjusted pathway enrichment inside a deterministic Rust core (`longitx-core`).

## 1. Normalization & Precision Weights

- **Aggregation (`lengthScaledTPM`) & true TPM preservation:** Per-sample Salmon `quant.sf` and kallisto `abundance.tsv` files are aggregated to gene level using exact `tximport(..., countsFromAbundance="lengthScaledTPM")` math in pure Python (zero R). Because `lengthScaledTPM` is **count-scale** (multiplied by average gene length and rescaled to total library mapped reads), it is ideal for within-gene DE and `voom` variance modeling—but **not** comparable across genes of different lengths. When count columns are present, `longitx` automatically persists true length-normalized gene TPM in `.layers["tpm"]`, average effective gene lengths in `.var["ltx_gene_length"]`, and per-gene de-biasing factors in `.var["ltx_tpm_scale"]`. Cross-gene promoter ranking and `scale="linear"` plots apply `ltx_tpm_scale` when available; when true TPM is absent, linear axes are labeled `"Normalized abundance"` honestly.
- **Composition normalization (`--normalize`):**
  - `median_of_ratios`: DESeq2-style geometric-mean ratio scaling (falls back to features positive in $\ge 50\%$ of samples if few genes are strictly positive everywhere).
  - `tmm`: Robinson & Oshlack trimmed mean of M-values (30% M-trim, 5% A-trim).
- **Log transform:** $y = \log_2(x_{\text{norm}} + \text{prior})$ (default `prior = 1.0`). Setting `scale="linear"` in plots/reports back-transforms fitted means, asymmetric confidence ribbons (representing **geometric-mean** scale bounds rather than arithmetic means), and difference curves using `ltx_tpm_scale` when stored.
- **`voom` precision weights (`--weights voom`):** Library-size-aware robust LOWESS mean–variance trend estimation (Tukey biweight smoothing over $\hat{\mu} + \log_2(\text{size factor})$) passed as observation weights into the Rust weighted REML solver.

## 2. Spline Mixed-Effects Model (REML + EB)

For each gene $g$, the fitted model is:

$$y_{g,i} = \mathbf{x}_i^\top \boldsymbol{\beta}_g + u_{g, s(i)} + \varepsilon_{g,i}, \qquad u_{g,s} \sim \mathcal{N}(0, \sigma_{u,g}^2), \quad \varepsilon_{g,i} \sim \mathcal{N}(0, \sigma_{e,g}^2 / w_{g,i})$$

where $\mathbf{x}_i$ contains the intercept, a QR-orthogonalized natural cubic spline basis `ns(time, df)` (spanning the same column space as R's `splines::ns` after QR orthogonalization), group × spline interaction terms, and any user-specified numeric (standardized or spline) or categorical (one-hot) covariates. An explicit SVD rank check validates full column rank before fitting and raises an error on collinear designs. The mixed model uses **random intercepts only** `(1 | subject_id)` (not random slopes).

- **Tests:**
  - `omnibus` (default): tests both baseline group offset and `group × ns(time)` trajectory shape jointly.
  - `interaction`: tests `group × ns(time)` shape divergence only (ignoring constant vertical offsets).
- **Spline `df` selection & residual diagnostics:** `df="auto"` picks $\min(3, \max(1, n_{\text{unique }t} - 2))$; `df="saturated"` uses $n_{\text{unique }t} - 1$. When `df < n_unique - 1`, `longitx` runs an automatic **spline under-fit diagnostic** against within-subject REML residual variance (`sigma2_e`) and appends `spline_df_underfit_detected` when sharp spikes/valleys are missed. It also computes median within-subject lag-1 residual autocorrelation (`median_lag1_autocorr`) and warns with `within_subject_autocorrelation_detected` when `> 0.30`.
- **Empirical Bayes moderation:** Robust Smyth-style shrinkage (`eb_robust=True`, 5%-Winsorized variance rescaled for Fisher consistency) using within-subject degrees of freedom $df_W$ toward a common prior variance $s_0^2$ (or a quantile local-linear mean–variance trend with `--eb-trend`), gaining substantial power in small-$N$ studies without letting outlier genes collapse `prior_df`.
- **Random-effect shrinkage & Satterthwaite df:** Estimates a 10%-trimmed Fisher-$z$ consensus ICC, evaluates unbiased $\hat{\sigma}_{e,g}^2$ at the shrunk variance ratio, and computes Satterthwaite denominator degrees of freedom from the exact **analytical expected REML Fisher Information Matrix** (strictly positive-definite even off-MLE for `boundary_var` genes).

## 3. Replicate Design Tiers & Honest Small-$N$ Flags

`longitx` never silently hides low-replicate limitations. It adapts automatically and records flags in `.var["ltx_status"]` and `.uns["longitx"]["small_n_warnings"]`:

| Replicates / Group | `inference_mode` | Model & Status Behavior |
| :--- | :--- | :--- |
| **`1 v 1`** | `exploratory_fixed_effects_eb` | Drops collinear `(1 \| subject_id)`, fits fixed-effects spline + EB moderation, marks valid genes `underpowered_n`, emits hypothesis-generating warnings |
| **`1 v 2+`** | `small_n_eb_unbalanced` | Fits REML + EB with `unreplicated_group_present_n_eq_1` warning |
| **`2 v 2`** | `small_n_eb` | Full REML + EB; skips permutations (since $\binom{4}{2} = 6$ unique subject permutations) |
| **`3+ v 3+`** | `full_reml_eb` / `full_reml_eb_perm` | Full REML + EB plus optional deterministic `rayon`-parallelized subject-block permutations (`--n-permutations`) |

Status flags in `.var["ltx_status"]`: `ok`, `underpowered_n`, `boundary_var` (collapsed $\hat{\sigma}_u^2 = 0$), and `low_expr` (filtered/zero-variance gene).

## 4. Constrained Sakoe–Chiba DTW Shape Decomposition

On the fitted group mean trajectories $(\hat{f}_A(t), \hat{f}_B(t))$, `longitx-core` computes min-max normalized Sakoe–Chiba band-constrained Dynamic Time Warping (parallelized across genes with `rayon`):

- **Asynchronous overlap guard (`eval_domain="overlap"`, default):** When groups span unequal time windows (e.g., `1–15 h` vs `3–21 h`), `longitx` emits `asynchronous_time_range_extrapolation`, runs DTW strictly on the shared overlap (`[3, 15]` h), and pads `.varm["ltx_dtw_path"]` with `NaN` outside the overlap.
- **$\sqrt{T}$-normalized distance (`ltx_dtw_dist`):** Divided by $\sqrt{T}$ so distance magnitudes stay comparable across evaluation grid resolutions.
- **Slope-weighted signed phase lag (`ltx_phase_lag`):** Positive = later in `group_b`; negative = earlier in `group_b`.
- **Anti-inversion & flat-mismatch guards:** Flat or anti-correlated curves (`Pearson r < -0.25`) skip warping so opposite-direction fold changes are never misclassified as phase lags.
- **Min-max shape-space `warp_reduction`:** Computed in min-max normalized shape space (invariant to both additive offsets and multiplicative scaling). When warping reduces residual shape RMS error by `< 20%` (`warp_reduction < 0.20`), `phase_lag` and `lag_profile` are zeroed out and `amplitude_shift` equals raw average absolute difference (`raw_abc`), keeping pure-amplitude genes cleanly near `x = 0` on the Dynamics Map.
- **Directionality & harvest-time metrics (overlap-restricted):** Reports `ltx_signed_amplitude`, `ltx_max_signed_log2fc`, `ltx_t_max_diff`, `ltx_t_onset`, `ltx_t_peak_a`, `ltx_t_peak_b`, `ltx_delta_peak_time`, and `ltx_direction` (`up`, `down`, `biphasic`, or `none`).
- **Regime classification (`ltx_regime`):** Among FDR-significant genes (`ltx_qval <= qval_thresh`):
  - `amplitude`: `amplitude_shift >= amplitude_thresh` only
  - `timing`: `|phase_lag| >= phase_thresh` and `warp_reduction >= 0.20` only
  - `both`: satisfies both criteria
  - `omnibus`: FDR-significant gene falling below both effect-size cutoffs
  - `null`: not FDR-significant

## 5. Pathway-Level Trajectory Enrichment

`longitx` tests each gene set across three axes (competitive rank-normal CAMERA-style t-test or self-contained Stouffer/shift z-test):

1. **Omnibus divergence** (`omnibus_qval`)
2. **Amplitude shift** (`amplitude_qval`)
3. **Timing / |phase lag|** (`phase_qval`)

Plus three small-$N$-ready diagnostics:

- **Whitened residual VIF (`use_vif=True` default, `max_vif=None`):** Estimates inter-gene correlation strictly on **whitened model residuals** $V_i^{-1/2}(Y - X\hat{\beta})$ (removing shared subject random intercepts so correlation reflects genuine residual dependence), using **unsigned** $\overline{\rho^2} - 1/n_{\text{eff}}$ correlation for unsigned omnibus/amplitude/phase magnitude tests and Wu & Smyth sample degrees of freedom `df = df_resid - 1`. (Signed `vif_signed` is also reported.)
- **Signed amplitude & phase directionality:** Two-sided tests on signed `ltx_signed_amplitude` (`amplitude_direction`: `up`, `down`, or `mixed`; `amp_dir_qval`) and signed `ltx_phase_lag` (`phase_direction`: `later`, `earlier`, or `mixed`; `phase_dir_qval`).
- **Regime ORA:** One-sided Fisher's exact test checking over-representation of gene-level `amplitude`/`both` (`ora_amp_qval`) and `timing`/`both` (`ora_timing_qval`) genes. **Note:** Fisher ORA treats genes as independent and does **not** adjust for residual VIF; prioritize the VIF-adjusted competitive tests when pathways are tightly co-regulated.

## 6. Determinism & Memory Contract

- All arrays crossing `PyO3` into `faer` are contiguous `float64` (`C` or `F` order, zero-copy at `_core`; high-level APIs copy safely when needed).
- Seeded Rust `rayon` permutation loops assign deterministic per-permutation RNG streams indexed by permutation ID, producing **bit-for-bit identical** results regardless of thread count (`--threads`).
