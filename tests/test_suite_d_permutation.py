"""Suite D: Deterministic subject-block permutation parity and FPR calibration."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import longitx as ltx
from longitx import _core
from longitx.design import build_design_matrix


def test_permutation_thread_count_determinism():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=12, n_timepoints=5, n_genes=25, rho=0.7, seed=46
    )
    a1 = ltx.tl.fit_trajectories(adata, df=2, n_permutations=80, seed=99, num_threads=1, copy=True)
    a4 = ltx.tl.fit_trajectories(adata, df=2, n_permutations=80, seed=99, num_threads=4, copy=True)

    np.testing.assert_array_equal(
        a1.var["ltx_perm_pval"].to_numpy(), a4.var["ltx_perm_pval"].to_numpy()
    )
    np.testing.assert_array_equal(
        a1.var["ltx_perm_qval"].to_numpy(), a4.var["ltx_perm_qval"].to_numpy()
    )


def test_permutation_matches_python_reference_distribution():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=12, n_timepoints=5, n_genes=40, rho=0.7, seed=46
    )
    design = build_design_matrix(adata.obs, df=2)
    y = np.asfortranarray(adata.X, dtype=np.float64)

    rs = _core.subject_block_permutations(
        y,
        design.x_base,
        design.time_basis,
        design.subject_ids,
        design.subject_groups,
        2,
        200,
        42,
        num_threads=2,
    )
    rs_p = np.asarray(rs["perm_pval"], dtype=np.float64)

    # Brute-force Python OLS F-statistic permutation reference on same null cohort.
    rng = np.random.default_rng(777)
    p_base = design.x_base.shape[1]
    p_tb = design.time_basis.shape[1]
    p_tot = p_base + p_tb
    n_obs = y.shape[0]
    df_den = n_obs - p_tot

    def _f_stat(sg: np.ndarray) -> np.ndarray:
        g_ind = (sg[design.subject_ids] == 1).astype(np.float64)[:, None]
        xm = np.hstack([design.x_base, g_ind * design.time_basis])
        beta, _, _, _ = np.linalg.lstsq(xm, y, rcond=None)
        resid = y - xm @ beta
        rss = np.sum(resid * resid, axis=0)
        beta0, _, _, _ = np.linalg.lstsq(design.x_base, y, rcond=None)
        resid0 = y - design.x_base @ beta0
        rss0 = np.sum(resid0 * resid0, axis=0)
        return ((rss0 - rss) / p_tb) / (rss / df_den)

    obs_f = _f_stat(design.subject_groups)
    exceed = np.zeros(y.shape[1], dtype=np.int64)
    for _ in range(200):
        perm_sg = rng.permutation(design.subject_groups)
        exceed += (_f_stat(perm_sg) >= obs_f - 1e-12).astype(np.int64)
    py_p = (1.0 + exceed) / 201.0

    # Distributions agree (high correlation and non-significant KS difference).
    corr = float(stats.spearmanr(rs_p, py_p).statistic)
    ks = stats.ks_2samp(rs_p, py_p)
    assert corr > 0.70, f"Spearman correlation too low: {corr:.3f}"
    assert ks.pvalue > 0.05, f"KS 2-sample p={ks.pvalue:.4f}"


@pytest.mark.slow
def test_suite_d_fpr_calibration_1000_perms():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=12, n_timepoints=5, n_genes=100, rho=0.7, seed=46
    )
    ltx.tl.fit_trajectories(
        adata, df=2, n_permutations=1000, use_perm_pvals=True, seed=46
    )
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    fpr = float(np.mean(pvals <= 0.05))
    assert fpr <= 0.09, f"Empirical FPR={fpr:.3f} at alpha=0.05"


def test_permutation_interaction_only_ignores_constant_offset():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=16, n_timepoints=5, n_genes=20, rho=0.3, seed=50
    )
    x = np.array(adata.X, copy=True)
    g_ind = (adata.obs["group"].to_numpy() == "treat").astype(np.float64)
    t_vals = adata.obs["time"].to_numpy(dtype=np.float64)
    # Gene 0: pure constant vertical offset (big omnibus, NO interaction!)
    x[:, 0] += 4.0 * g_ind
    # Gene 1: strong slope divergence (big omnibus AND big interaction)
    x[:, 1] += 0.8 * g_ind * t_vals
    adata.X = np.asfortranarray(x, dtype=np.float64)

    ad_omni = ltx.tl.fit_trajectories(
        adata, df=2, test="omnibus", n_permutations=200, use_perm_pvals=True, seed=11, copy=True
    )
    ad_int = ltx.tl.fit_trajectories(
        adata, df=2, test="interaction", n_permutations=200, use_perm_pvals=True, seed=11, copy=True
    )
    assert float(ad_omni.var["ltx_perm_pval"].iloc[0]) < 0.05
    assert float(ad_int.var["ltx_perm_pval"].iloc[0]) > 0.10
    assert float(ad_int.var["ltx_perm_pval"].iloc[1]) < 0.05


def test_permutation_with_voom_weights_deterministic():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=12, n_timepoints=5, n_genes=25, rho=0.4, seed=55
    )
    ad1 = ltx.tl.fit_trajectories(
        adata, df=2, weights="voom", n_permutations=25, use_perm_pvals=True, seed=7, num_threads=1, copy=True
    )
    ad4 = ltx.tl.fit_trajectories(
        adata, df=2, weights="voom", n_permutations=25, use_perm_pvals=True, seed=7, num_threads=4, copy=True
    )
    assert "ltx_weights" in ad1.layers
    np.testing.assert_array_equal(
        ad1.var["ltx_perm_pval"].to_numpy(dtype=np.float64),
        ad4.var["ltx_perm_pval"].to_numpy(dtype=np.float64),
    )
    assert np.all(np.isfinite(ad1.var["ltx_perm_pval"].to_numpy(dtype=np.float64)))


def test_permutation_3v3_floor_warning_and_stat_match():
    adata = ltx.datasets.make_suite_d_subject_block(
        n_subjects=6, n_timepoints=5, n_genes=15, rho=0.4, seed=81
    )
    ltx.tl.fit_trajectories(
        adata, df=2, n_permutations=30, use_perm_pvals=True, seed=13
    )
    warns = adata.uns["longitx"]["small_n_warnings"]
    assert any(w.startswith("permutation_combinatorial_floor_gt_0.05:") for w in warns)
    assert "ltx_perm_stat" in adata.var.columns
    assert "ltx_eb_f_stat" in adata.var.columns
    np.testing.assert_array_equal(
        adata.var["ltx_de_stat"].to_numpy(dtype=np.float64),
        adata.var["ltx_perm_stat"].to_numpy(dtype=np.float64),
    )

