# longitx Build Plan & Specification

Updated: 2026-12-19

## 1. Mission & Core Deliverable

`longitx` is a general-purpose, zero-R, Python (`AnnData`) + Rust (`PyO3`, `maturin`, `faer`, `rayon`) package for longitudinal bulk RNA-seq. Rather than reinventing isolated statistical tests, it packages proven repeated-measures methods into one reproducible workflow that answers:

1. **Which genes and pathways diverge over time** between experimental conditions or groups?
2. **How do they diverge**—via an **amplitude shift** (stronger/weaker response) or a **timing/phase shift** (earlier/delayed switch)?
3. **What persists beyond user-supplied covariates**—separating intrinsic transcriptional rewiring from shifts explained by time-varying physiological, clinical, environmental, or process measurements?

## 2. Target Use Cases

| Priority | Use Case | Typical Experimental Design | Core Questions Answered |
| :--- | :--- | :--- | :--- |
| **P0 (Small-$N$)** | **Duplicate / Low-Replicate Time-Series** | 2 groups × 2–3 replicate subjects or runs, ~6–12 timepoints + optional user-defined covariates. | Which genes & pathways diverge over time? Which shifts are **amplitude** vs. **timing/phase**? Which persist after conditioning on user-specified covariates? |
| **P1 (Multi-Group)** | **Multi-Condition / Treatment Optimization** | 3+ conditions × 2–4 replicates each, regular or jittered timepoints. | Pairwise and omnibus `group × time` divergence, plus replicate-to-replicate variance diagnostics and dynamics clustering. |
| **P2 (General)** | **Standard Repeated-Measures Bulk RNA-seq** | 10–50+ subjects, 2+ groups, irregular sampling with 15–25% dropouts. | Full REML/EB trajectory DE, subject-block permutation calibration, and timing-vs.-amplitude decomposition. |

## 3. Architecture Overview

- **Python layer (`AnnData` ergonomics):** Ingestion of `lengthScaledTPM` (Salmon, kallisto, `nf-core/rnaseq`), schema validation, spline + user-defined covariate design specification, pathway aggregation, and `ltx.pl.*` visualization/reporting.
- **Rust core crate (`longitx-core`):** Interpreter-independent linear algebra and solvers built on `faer` and `rayon` (REML/EB spline mixed-effects, constrained Sakoe–Chiba DTW, subject-block resampling).
- **Bridge (`PyO3` + `maturin`):** Thin, zero-copy `float64` boundary enforcing contiguous memory layouts, explicit dtype checks, and deterministic RNG seeding across threads.

## 4. Statistical Guardrails (Small-$N$ Replicate Designs)

With only a few replicates per group, standard asymptotic assumptions fail silently unless explicitly guarded:

1. **Dual-Contrast Modeling (Prevent Accidental Mediation Loss):**
   - **Total Group Effect:** `~ group * ns(time, df) + (1 | subject_id)` captures everything differing between groups over time.
   - **Covariate-Adjusted Effect:** adds any user-specified `.obs` covariates (`covariates=[...]`, numeric or categorical) to separate intrinsic longitudinal rewiring from shifts explained by those covariates.
2. **Empirical Bayes Variance Moderation + Boundary Handling:**
   - Shrink noisy per-gene residual and random-effect variance estimates ($\hat{\sigma}^2_{\text{subject}}$) across genes.
   - Explicitly flag `boundary_var` and `underpowered_n` in `.var["ltx_status"]` instead of silently reporting inflated significance.
3. **Flexible Replicate Support & Honest Small-$N$ Resampling Bounds:**
   - **Unreplicated `1 v 1` (exploratory / hypothesis-generating):** Automatically switches to fixed-effects splines + Empirical Bayes moderation (`inference_mode="exploratory_fixed_effects_eb"`), omits the collinear `(1 | subject_id)` random intercept, marks genes `underpowered_n`, and emits explicit hypothesis-generating warnings while still enabling trajectory difference curves and DTW amplitude-vs.-timing decomposition.
   - **Unbalanced `1 v 2+`:** Runs REML + EB with an `unreplicated_group_present_n_eq_1` warning (`inference_mode="small_n_eb_unbalanced"`).
   - **Small-$N$ duplicates `2 v 2+`:** Uses Empirical Bayes moderated F-tests as the primary inferential engine and skips permutations (`inference_mode="small_n_eb"`), since a balanced $2 \times 2$ design has only $\binom{4}{2} = 6$ unique subject-label permutations.
   - **Full cohorts `>= 3/group`:** Full REML + EB (`inference_mode="full_reml_eb"`) with optional `rayon`-accelerated subject-block permutation p-values (`inference_mode="full_reml_eb_perm"`).
4. **Timing vs. Amplitude Decomposition:**
   - Compute Sakoe–Chiba band-constrained DTW between fitted group mean trajectories to output both a **phase/lag score** (time-axis warping) and an **amplitude score** (value-axis residual).
5. **Pathway-Level Trajectory Aggregation:**
   - Feed gene-level *omnibus*, *amplitude*, and *phase-lag* statistics into competitive or self-contained pathway tests so enrichment outputs distinguish amplitude-shifted pathways from timing-shifted pathways.

## 5. Phased Roadmap

### Phase 0 — Workspace, Schema & Synthetic Fixtures
- Initialize `maturin` mixed Python/Rust layout with `longitx-core` separated from the `PyO3` adapter.
- Wire `faer` and `rayon` into `longitx-core` and confirm `maturin develop` in a clean virtualenv.
- Add a minimal `PyO3` contract smoke test verifying contiguous `float64` zero-copy/shape/dtype checks.
- Build deterministic synthetic `AnnData` fixtures covering Suites A–E (see `docs/parity_test_matrix.md`).

### Phase 1 — Core REML/EB Engine & Dual-Contrast API
- Implement `faer`-backed spline + random-intercept REML solver with Empirical Bayes variance moderation.
- Emit `boundary_var`, `low_expr`, and `underpowered_n` status flags into `.var["ltx_status"]`.
- Expose the side-by-side runner for `total` vs. `covariate_adjusted` contrasts using user-supplied covariates.

### Phase 2 — DTW Shape Decomposition & Pathway Layer
- Implement Sakoe–Chiba constrained DTW in Rust (`rayon`-parallelized across genes).
- Write `ltx_amplitude_shift`, `ltx_phase_lag`, `ltx_dtw_dist`, and `ltx_regime` into `.var` and warping lag profiles into `.varm`.
- Add pathway-level longitudinal aggregation separating amplitude-shifted vs. timing-shifted pathways.

### Phase 3 — Diagnostics & Reporting (`ltx.pl.*`)
- `ltx.pl.gene`: run/subject-level spaghetti lines, group difference curves, baseline-centering toggle, and optional secondary-axis overlay for any user-specified numeric `.obs` covariate.
- `ltx.pl.dynamics_map`: scatter/heatmap of phase lag vs. amplitude shift colored by regime, pathway, or q-value, exportable to static figures and self-contained HTML reports.
