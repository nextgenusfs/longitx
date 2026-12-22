# Use Cases & Package Comparisons

## Picking the Right `longitx` Setup for Your Design

| Experimental Design | Recommended Settings | What You Get |
| :--- | :--- | :--- |
| **Exploratory `1 v 1` time course** | `--normalize median_of_ratios --weights voom --df 2 --eval-domain overlap` | Hypothesis-generating rankings, `underpowered_n` honesty flags, amplitude vs timing DTW decomposition |
| **Small-$n$ duplicates (`2 v 2`)** | `--normalize median_of_ratios --weights voom --df auto` | REML + EB moderation, explicit `boundary_var` flags, no misleading permutations |
| **Replicate cohorts (`3–5/group`)** | REML+EB for `3–4/group`; add `--n-permutations 500` at `5+/group` (optional `--covariates ...`) | Exact combinatorial permutation floor is $p_{\min}=1/\binom{6}{3}=0.05$ ($0.10$ two-sided) at `3v3` and $0.029$ at `4v4`; use REML+EB for FDR resolution below `5/group`, and subject-block permutations for empirical calibration at `5+/group` |
| **Large irregular cohorts (`10–50+/group`, 15–25% dropout)** | `--df 3 --eb-trend --n-permutations 1000` | No dropped subjects, exact unbalanced REML, calibrated FDR |
| **Multi-group (`3+` conditions)** | `--contrast-groups B,C` or `res.add_contrast(...)` in Python | Shared `.X` matrix across all pairwise & omnibus contrasts |

## Comparison with Other Longitudinal RNA-seq Tools

No single tool is best for every problem. Here is an honest tradeoff comparison:

| Capability | **`longitx`** | **DESeq2 (LRT)** | **edgeR / limma-voom** | **dream (`variancePartition`)** | **ImpulseDE2 / tradeSeq** | **maSigPro** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Runtime stack** | Python + Rust (zero R) | R / Bioconductor | R / Bioconductor | R / Bioconductor | R / Bioconductor | R / Bioconductor |
| **Exact count GLM (NB)** | No (log-scale + `voom`) | **Yes (native NB)** | **Yes (QL / NB)** | No (voom) | Yes (NB) | Optional |
| **Subject random intercepts** | **Yes (REML + EB)** | No (fixed subject IDs only) | Approx (`duplicateCorrelation`) | **Yes (`lme4`)** | Limited / fixed | No |
| **Irregular times & dropouts** | **Yes (continuous splines)** | Coarse (factors/splines) | Yes (splines) | Yes (splines) | Yes (impulse/GAM) | Yes (polynomials) |
| **Amplitude vs timing decomposition** | **Yes (Sakoe–Chiba DTW)** | No | No | No | Partial (impulse params) | No |
| **Async time-window overlap guard** | **Yes (built-in + shaded)** | Manual | Manual | Manual | Manual | Manual |
| **Dual-contrast covariate guard** | **Yes (built-in)** | Manual | Manual | Manual | Manual | Manual |
| **Pathway timing vs amplitude** | **Yes (VIF + ORA + dir)** | External | External (`camera`) | External (`zenith`) | External | External |
| **Offline interactive HTML explorer** | **Yes (built-in SVG)** | No | Glimma (separate) | No | No | No |
| **CLI `<cmd> <subcmd>` workflow** | **Yes** | No | No | No | No | No |

### When to Choose `longitx`

- You want to **separate *timing/phase shifts* from *amplitude shifts*** at both gene and pathway levels—not just get a single omnibus p-value.
- You have **repeated measures with irregular sampling, dropouts, or asynchronous time windows** across groups.
- You need **dual-contrast modeling** to avoid accidentally regressing out a biological covariate that mediates your treatment effect.
- You want a **fast, zero-R Python/CLI pipeline** that reads Salmon/kallisto directly and outputs an open Parquet/TSV bundle plus a shareable offline HTML explorer.

### When Another Tool May Be Better

- **Very low integer counts (0–5 reads across most genes):** Negative-binomial GLMs (`DESeq2`, `edgeR`) model discrete zeros directly without a log prior.
- **Simple two-group endpoint DE (no time axis):** `DESeq2` or `edgeR` is simpler and the community standard.
- **Complex nested random effects (e.g., `(1 | site/donor)` or random slopes):** R's `dream` (`lme4`) supports arbitrary random-effect hierarchies beyond random intercepts.
- **Single-cell pseudotime trajectories (tens of thousands of sparse cells):** `tradeSeq` or scRNA-specific tools are built for sparse count manifolds.

## Real-World Benchmark Validation

- **GSE56761 (*S. pombe* osmotic stress, `3 v 3`, 6 timepoints, 7,039 features):**
  Reproduces the canonical Bioconductor `fission` DESeq2 top hits (`atf21` #1 `q=1.07e-4`, `urg3` #2 `q=8.03e-4` after `median_of_ratios + voom`, `SPAC186.02c` #3 `q=1.04e-2`, `urg1` #4 `q=7.58e-2`, `urg2` #9). The spline under-fit diagnostic automatically flags `df=3` on the sharp stress spike.
- **GSE41834 (*S. cerevisiae* fermentation, `1 v 1` asynchronous `1–15 h` vs `3–21 h`):**
  Direct comparison of GEO RPKM vs end-to-end `kallisto 0.52.0` (`SRP014755`, 5,791 shared genes) yields Spearman **ρ = 0.950** for `F-stat`, **ρ = 0.940** for amplitude shift, **ρ = 0.900** for phase lag, and **74.3% Jaccard overlap** at `q ≤ 0.05` with **zero** `amplitude → timing` flips. See the full walkthrough in **[Real-World Use Case: GSE41834](../tutorials/gse41834-use-case.md)**.
