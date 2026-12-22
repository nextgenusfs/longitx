# AGENTS.md — longitx Engineering Guide

Read `ROADMAP.md`, `docs/data_schema.md`, and `docs/parity_test_matrix.md` before modifying code.

## Project Summary

`longitx` is a general-purpose, zero-R, Python (`AnnData`) + Rust (`PyO3`, `maturin`, `faer`, `rayon`) package for longitudinal bulk RNA-seq. It compares gene and pathway trajectories across experimental conditions or groups—from small-$n$ replicate designs ($n = 2$ subjects or runs per group) to large repeated-measures cohorts ($n = 10\text{–}50+$)—with fully user-customizable sample-level covariates.

## Hard Engineering Constraints

- **Crate separation:** Keep linear algebra, REML/EB, DTW, and resampling inside a standalone Rust core crate (`longitx-core`) independent of the Python interpreter and `PyO3` adapter.
- **Memory boundary:** Enforce contiguous `float64` (`C` or `F` order, explicitly documented) before crossing `PyO3` into `faer`; non-contiguous inputs must either copy safely in high-level APIs or raise an explicit error at `_core`.
- **Determinism:** Seeded Rust `rayon` permutation/bootstrap loops must produce reproducible, bit-for-bit identical outputs regardless of thread count.
- **Schema & generality invariants:** Preserve the `.X`/`.layers`/`.obs`/`.var`/`.varm`/`.uns["longitx"]` contract defined in `docs/data_schema.md`. Never hardcode domain-specific covariate names in library code; all covariates (numeric or categorical) must be user-specified via `covariates=[...]`.
- **Small-$N$ honesty:** Never silently hide small-replicate ($n = 2$/group) limitations; always emit `boundary_var` and `underpowered_n` status flags in `.var["ltx_status"]` and populate `.uns["longitx"]["small_n_warnings"]`.
- **Zero R dependency:** Core runtime and CI fast gates must run purely in Python + Rust.

## Verification Gates

1. `cargo test` — pure Rust `longitx-core` unit tests.
2. `.venv/bin/maturin develop --release --offline` — builds and installs `longitx._core`.
3. `.venv/bin/pytest -m "not slow" -v` — PR fast gate (< 30 s).
4. `.venv/bin/pytest -m slow -v` — nightly/statistical benchmark gate.
