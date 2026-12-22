# longitx

*Pronounced **"lon-jih-TEX"** (`/ˌlɒndʒɪˈtɛks/`) — short for **longi**tudinal **tx** (transcriptomics).*

`longitx` is a general-purpose Python (`AnnData`) + Rust (`PyO3`, `maturin`, `faer`, `rayon`) package for longitudinal bulk RNA-seq. It compares gene and pathway trajectories across experimental conditions or groups—adapting flexibly across unreplicated exploratory `1 v 1` comparisons (fixed-effects + EB for hypothesis generation), unbalanced `1 v 2+`, small-$n$ duplicates (`2 v 2+`), and large repeated-measures cohorts (`n >= 3` to `50+`/group)—with fully user-customizable sample-level covariates.

## Architecture

- **`crates/longitx-core`**: Standalone, interpreter-independent Rust crate housing `faer`-backed random-intercept REML mixed-effects regression, Empirical Bayes variance moderation, constrained Sakoe–Chiba DTW shape decomposition, and deterministic `rayon`-parallelized subject-block permutation resampling.
- **`crates/longitx-py`**: Thin `PyO3` + `numpy` boundary enforcing contiguous `float64` memory layouts (`C` or `F` order, zero-copy) and explicit dtype checks.
- **`python/longitx`**: High-level `AnnData` workflow API (`ltx.io`, `ltx.schema`, `ltx.design`, `ltx.tl`, `ltx.pl`, `ltx.datasets`).

## Memory Layout Contract

Arrays crossing the `PyO3` boundary into `longitx-core` must be contiguous `float64` (`C`-order or `F`-order):
- Direct calls to `longitx._core.*` reject non-`float64` dtypes with `TypeError` and non-contiguous arrays (e.g., strided slices `X[::2, ::2]`) with `ValueError`.
- High-level `longitx.tl.*` functions safely copy non-contiguous or convertible inputs to contiguous `float64` before crossing into Rust.

## Installation

Requires Rust (`rustc >= 1.82`), Python `>= 3.10`, and `uv` (or `pip`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy scipy pandas anndata statsmodels scikit-learn matplotlib pytest
.venv/bin/maturin develop --release
```

## Quickstart

### CLI (`longitx <subcmd>`)

```bash
longitx init --from-matrix tpm.tsv -o samples.csv --with-config
longitx check --samples samples.csv --matrix tpm.tsv
longitx run --config longitx.toml
longitx table longitx_out --regime timing --max-q 0.05 --top 15
longitx plot longitx_out --kind gene --genes GENE1,GENE2 --scale linear -o figs/
```

### Python API (Dual-Contrast Workflow with Custom Covariates)

```python
import longitx as ltx

adata = ltx.datasets.make_small_n_covariate_fixture()

# Side-by-side total group effect vs covariate-adjusted effect
# Pass any numeric or categorical .obs columns you want to condition on.
dual = ltx.tl.run_dual_contrast(
    adata,
    covariates=["covariate_a"],
    df=3,
)
print(dual.total.uns["longitx"]["small_n_warnings"])
print(dual.comparison["dual_regime"].value_counts())

# Shape decomposition (amplitude vs phase/lag shift) via Sakoe-Chiba DTW
ltx.tl.decompose_dynamics(dual.total)
print(dual.total.var["ltx_regime"].value_counts())

# Convert to a multi-contrast LongitxResult sharing one underlying AnnData
res = dual.to_result()
res.add_contrast(
    "interaction_only", covariates=["covariate_a"], test="interaction", df=3
)

# One-line tidy filtering & cross-contrast comparison
timing_hits = res.table("total", regime="timing", max_qval=0.05)
obs_df, fit_df = res.tidy_gene(timing_hits.index[:3].tolist())

# Export open-standard Parquet/TSV bundle + self-contained interactive HTML explorer
res.save_bundle("results_bundle", format="parquet", report_covariate="covariate_a")

# Reload later (even without expression.h5ad)
loaded = ltx.LongitxResult.load_bundle("results_bundle", load_expression=False)

# Plotting utilities
ltx.pl.dual_contrast(res, contrast_a="total", contrast_b="adjusted")
ltx.pl.gene_grid(res, timing_hits.index[:4].tolist(), contrasts=["total", "adjusted"])
ltx.pl.qc_variance(res, contrast="total")
```

## Documentation

Full MkDocs Material documentation (GitHub Pages-ready via `mkdocs build --strict` and [.github/workflows/docs.yml](.github/workflows/docs.yml)):

- [docs/index.md](docs/index.md): Overview, workflow diagram, and 60-second quickstart.
- [docs/getting-started/installation.md](docs/getting-started/installation.md): Installing `longitx`, `kallisto`/`salmon`, and docs extras.
- [docs/getting-started/input-formatting.md](docs/getting-started/input-formatting.md): Metadata sheets, external covariates, matrix/quant formats, GMT auto-mapping, and `longitx.toml`.
- [docs/tutorials/raw-reads-to-longitx.md](docs/tutorials/raw-reads-to-longitx.md): Raw FASTQ/SRA through `kallisto`/`salmon` into `longitx`.
- [docs/tutorials/gse41834-use-case.md](docs/tutorials/gse41834-use-case.md): Worked real-world CLI walkthrough on GSE41834 with generated figures.
- [docs/tutorials/covariates-and-dual-contrast.md](docs/tutorials/covariates-and-dual-contrast.md): Dual-contrast covariate modeling.
- [docs/tutorials/python-api-and-bundles.md](docs/tutorials/python-api-and-bundles.md): `LongitxResult`, tidy exports, and Parquet/TSV bundles.
- [docs/reference/cli.md](docs/reference/cli.md): Complete CLI `<subcmd>` reference.
- [docs/methods/statistical-methods.md](docs/methods/statistical-methods.md): Statistical model, guardrails, DTW, and pathway enrichment.
- [docs/methods/use-cases-and-comparisons.md](docs/methods/use-cases-and-comparisons.md): Comparisons vs DESeq2, limma-voom, dream, ImpulseDE2, and maSigPro.
- [docs/data_schema.md](docs/data_schema.md): `AnnData` schema contract.
- [docs/parity_test_matrix.md](docs/parity_test_matrix.md): Reference parity and plasmode test matrix (Suites A–E).
- [AGENTS.md](AGENTS.md) · [ROADMAP.md](ROADMAP.md): Engineering guide and roadmap.

## Running Tests

```bash
cargo test                         # Pure Rust longitx-core unit tests
.venv/bin/pytest -m "not slow" -v  # PR fast gate (< 30 s)
.venv/bin/pytest -m slow -v        # Nightly / statistical benchmark gate
```
