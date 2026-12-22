"""Suite A: Balanced null REML parity vs statsmodels + uniform null p-value check."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

import longitx as ltx
from longitx.design import build_design_matrix


def test_suite_a_reml_parity_vs_statsmodels():
    adata = ltx.datasets.make_suite_a_balanced_null(
        n_subjects=24, n_timepoints=5, n_genes=20, seed=42
    )
    design = build_design_matrix(adata.obs, df=3)
    ltx.tl.fit_trajectories(adata, df=3, eb=False, compute_satterthwaite=False)

    groups_obs = adata.obs["subject_id"].to_numpy()
    max_coef_diff = 0.0
    max_ll_diff = 0.0

    for g in range(10):
        y = np.asarray(adata.X[:, g], dtype=np.float64)
        model = sm.MixedLM(endog=y, exog=design.x, groups=groups_obs)
        res = model.fit(reml=True, method="powell", ftol=1e-12)

        rust_coefs = adata.varm["ltx_spline_coefs"][g]
        rust_ll = float(adata.var["ltx_reml_loglik"].iloc[g])
        coef_diff = float(np.max(np.abs(rust_coefs - res.fe_params)))
        ll_diff = abs(rust_ll - float(res.llf))
        max_coef_diff = max(max_coef_diff, coef_diff)
        max_ll_diff = max(max_ll_diff, ll_diff)

    assert max_coef_diff <= 1e-5, f"max_coef_diff={max_coef_diff}"
    assert max_ll_diff <= 1e-4, f"max_ll_diff={max_ll_diff}"


def test_suite_a_null_pvalues_uniform():
    adata = ltx.datasets.make_suite_a_balanced_null(
        n_subjects=24, n_timepoints=5, n_genes=500, seed=42
    )
    ltx.tl.fit_trajectories(adata, df=3, eb=True)
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(pvals))
    ks = stats.kstest(pvals, "uniform")
    assert ks.pvalue > 0.05, f"Null p-values not uniform: KS stat={ks.statistic:.4f}, p={ks.pvalue:.4f}"


def test_suite_a_small_n_3v3_null_fpr_controlled():
    adata = ltx.datasets.make_suite_a_balanced_null(
        n_subjects=6, n_timepoints=5, n_genes=400, seed=101
    )
    ltx.tl.fit_trajectories(adata, df=2, eb=True, shrink_random_effect=True)
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(pvals))
    fpr = float(np.mean(pvals <= 0.05))
    assert fpr <= 0.08, f"Small-n 3v3 null FPR too high: {fpr:.4f}"
