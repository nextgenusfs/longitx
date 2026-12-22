# Phase 0 Reference Parity & Plasmode Test Matrix

Every test fixture is deterministic (fixed RNG seed recorded in `.uns["longitx"]["rng_seed"]`) and emitted as a standard `AnnData` object consumed identically by both Python baselines and the Rust (`PyO3` + `faer`) engine.

## 1. Core Test Suites

| Suite | Regime / Scenario | Design Parameters | Reference Baseline | Primary Pass Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **A. Parity — Balanced Null** | No group × time effect; pure subject random intercept + i.i.d. noise | 20–30 subjects (2 groups), 5 balanced timepoints, 500 genes | Python `statsmodels` / `scipy` natural-spline LMM (REML) | Coefficient diff $\le 10^{-5}$; log-likelihood diff $\le 10^{-4}$; uniform null p-value check (KS test $p > 0.05$) |
| **B. Parity — Irregular / Dropout** | Unbalanced timepoints with 15–25% random subject-timepoint dropouts | 24 subjects, 6 scheduled timepoints (jittered), random missingness | `statsmodels` LMM (mixed-effects with subject ID) | Estimates agree within tolerance; zero silent dropping of subjects with $\ge 2$ observations |
| **C. Amplitude vs. Timing Shift** | Planted signals: (1) pure amplitude scaling, (2) pure phase/lag shift, (3) transient impulse; includes a `2 × 2` small-$n$ covariate subset with user-defined covariates | 40 subjects (plus `2 × 2` mini-fixture), 7 timepoints, 200 genes/regime + 400 null | Constrained DTW (naive Sakoe–Chiba DP) + spline AUC | DTW warping path isolates lag shifts from amplitude shifts; AUROC $\ge 0.90$ separating timing vs. amplitude classes |
| **D. Subject-Block Resampling** | High within-subject correlation ($\rho \approx 0.7$), small cohort | 12 subjects (6 vs. 6), 5 timepoints, 1,000 permutations | Brute-force Python subject-label permutation test | Rust `rayon` permutation p-values match Python reference distribution; FPR controlled near $\alpha = 0.05$ |
| **E. Plasmode Benchmark** | Bulk RNA-seq `lengthScaledTPM`-like heteroscedastic variance structure with injected group × time effects | Baseline expression across low/mid/high strata + planted multiplicative fold-changes / lags | Optional R `limma-voom` (spline) or Python LMM baseline | Well-calibrated FDR and competitive sensitivity across low/mid/high expression strata |
| **F. Null-FPR Stress Suite** | (1) `2v2`/`3v3` `boundary_var` + RE shrinkage; (2) AR(1) ($\rho=0.6$) + random slopes; (3) 10× heterogeneous depth `voom`; (4) correlated null pathways ($\rho\approx0.65$) with/without VIF; (5) `interaction`-only permutations with `+3.0` baseline offset | Deterministic seeds across `tests/test_suite_f_null_stress.py` | Nominal $\alpha = 0.05$ null calibration | Overall FPR $\le 0.08$ (`boundary_var` $\le 0.10$), `within_subject_autocorrelation_detected` fires, VIF cuts pathway null FPR below $0.12$ ($<0.5\times$ unadjusted) |

## 2. Mandatory Boundary Contract Checks

- **Memory & dtype boundary:** Assert contiguous `float64` (`C` or `F` order) before crossing `PyO3` into `faer`; test non-contiguous slices to confirm explicit error at `_core` and safe copy in high-level APIs.
- **Schema & covariate generality invariants:** Validate `.obs` (required columns, custom column names, and arbitrary user-supplied numeric/categorical covariates), `.var` (gene IDs and status enum), and `.uns["longitx"]` (formula, seed, DTW window, small-$n$ warnings).
- **Deterministic reproducibility:** Running Rust `rayon` permutation/bootstrap loops twice with the same seed must produce identical outputs regardless of thread count.

## 3. CI Tiering

1. **PR / fast gate (< 30 s):** Suites **A**, **B** (tiny slice), small-$n$ dual-contrast, and contract checks via `cargo test` + `pytest -m "not slow"`.
2. **Nightly / statistical gate:** Full Suites **C**, **D**, **E**, and **F** via `pytest -m slow`, emitting calibration, FPR, and timing-vs.-amplitude separation summaries.
