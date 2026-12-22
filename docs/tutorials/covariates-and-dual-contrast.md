# Covariates & Dual-Contrast Modeling

In longitudinal bulk RNA-seq, groups often differ not only in the biological condition of interest, but also in **time-varying covariates** (e.g., batch, cell viability, growth rate, clinical score, or environmental measurements).

## Why Not Just Adjust for Covariates in One Model?

A single adjusted model mixes up two very different biological scenarios:

- **Confounding:** a nuisance covariate (like batch or library quality) creates fake group differences.
- **Mediation:** the group genuinely changes a covariate over time (e.g., slower growth or altered physiology), which in turn drives downstream transcription. Blindly conditioning on it erases real biology!

`longitx` solves this with **side-by-side dual-contrast modeling**:

1. **Total Group Effect (`total`):**
   `~ group * ns(time, df) + (1 | subject_id)`
   Captures *everything* differing between groups over time.
2. **Covariate-Adjusted Effect (`adjusted`):**
   `~ group * ns(time, df) + <your covariates> + (1 | subject_id)`
   Tests what *persists* after conditioning on your user-specified numeric or categorical `.obs` columns.

Comparing both contrasts assigns every gene to an interpretable `dual_regime`:

| `dual_regime` | Significant in `total`? | Significant in `adjusted`? | Biological Interpretation |
| :--- | :---: | :---: | :--- |
| **`persistent`** | Yes | Yes | Intrinsic group rewiring beyond the covariates |
| **`covariate_explained`** | Yes | No | Signal tracked by / potentially mediated by the covariates |
| **`masked`** | No | Yes | Hidden difference revealed once covariate variance is removed |
| **`null`** | No | No | No strong divergence in either model |

## Running Dual-Contrast

Passing `--covariates` to `longitx run` automatically enables dual-contrast mode (use `--no-dual-contrast` to fit only the adjusted model).

=== "CLI"

    ```bash
    # Numeric and/or categorical covariates directly from samples.csv or --merge-covariates
    longitx run \
      --samples samples.csv \
      --matrix tpm.tsv \
      --merge-covariates covs.csv \
      --covariates batch,covariate_a \
      --spline-covariates covariate_a \
      --report-covariate covariate_a \
      -o results/

    # Compare the two contrasts visually
    longitx plot results/ --kind dual -o figs/dual_contrast.png

    # Inspect genes in each contrast
    longitx table results/ --contrast total --max-q 0.05 --top 15
    longitx table results/ --contrast adjusted --max-q 0.05 --top 15
    ```

=== "Python API"

    ```python
    import longitx as ltx

    adata = ltx.datasets.make_small_n_covariate_fixture()

    dual = ltx.tl.run_dual_contrast(
        adata,
        covariates=["covariate_a"],
        spline_covariates=None,  # or ["covariate_a"] for nonlinear adjustment
        df=3,
    )
    print(dual.comparison["dual_regime"].value_counts())

    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)
    res = dual.to_result()

    # Cross-contrast diagnostic plot & gene grid
    ltx.pl.dual_contrast(res, contrast_a="total", contrast_b="adjusted")
    ltx.pl.gene_grid(res, res.table("total", top_n=4).index.tolist(), contrasts=["total", "adjusted"])
    ```

## Nonlinear Covariate Terms (`--spline-covariates`)

By default, numeric covariates enter linearly (standardized to mean 0, SD 1) and categorical covariates are one-hot encoded. When a continuous covariate has a curved relationship with expression, pass `--spline-covariates covariate_a` to model it with a centered natural cubic spline (`df = 2`).

!!! warning "Small-$N$ Degrees-of-Freedom Budget"
    Each extra covariate (or spline term) consumes residual degrees of freedom. Use `longitx check` to verify sample count relative to model complexity, and keep covariate sets parsimonious when `n = 2`–`3` subjects per group.

!!! warning "Interpreting `dual_regime`: Threshold Caveat & Collider Bias"
    - **Gelman–Stern threshold caveat:** `dual_regime` classifies genes using binary FDR cutoffs (`q <= 0.05`), so a gene moving from `q = 0.049` to `0.051` flips labels without a real change in effect. Always inspect the continuous **`effect_attenuation`** column (`1 - stat_b / stat_a` and trajectory norm ratios) alongside `dual_regime`.
    - **Post-treatment collider bias:** Conditioning on a time-varying readout that is itself affected by the experimental condition *and* shares unmeasured causes with expression can create spurious **`masked`** genes (false positives induced by adjustment). Treat newly appearing `masked` genes cautiously unless the covariate is a known pre-treatment or technical nuisance variable.
    - **Categorical covariate marginalization:** When predicting fitted group curves in the presence of categorical covariates (such as batch or site), `longitx` marginalizes over the **observed sample proportions** of each category rather than pinning predictions to an arbitrary alphabetically first reference level.
