"""Suite E (slow): Plasmode benchmark across low/mid/high expression strata."""

from __future__ import annotations

import numpy as np
import pytest

import longitx as ltx


@pytest.mark.slow
def test_suite_e_plasmode_fdr_and_sensitivity():
    adata = ltx.datasets.make_suite_e_plasmode(
        n_subjects=20, n_timepoints=6, n_genes=600, seed=47
    )
    ltx.tl.fit_trajectories(adata, df=3, eb=True)
    ltx.tl.decompose_dynamics(adata)

    qvals = adata.var["ltx_qval"].to_numpy(dtype=np.float64)
    is_true_de = adata.var["is_true_de"].to_numpy(dtype=bool)
    strata = adata.var["expr_stratum"].to_numpy()

    called = np.isfinite(qvals) & (qvals <= 0.05)
    n_called = int(np.sum(called))
    assert n_called > 0
    fdr = float(np.sum(called & ~is_true_de) / n_called)
    assert fdr <= 0.08, f"Observed FDR={fdr:.4f} exceeded target"

    for stratum in ("low", "mid", "high"):
        s_mask = strata == stratum
        sens = float(np.sum(called & is_true_de & s_mask) / np.sum(is_true_de & s_mask))
        assert sens >= 0.80, f"Low sensitivity in {stratum} stratum: {sens:.3f}"


@pytest.mark.slow
def test_suite_e_plasmode_eb_trend():
    adata = ltx.datasets.make_suite_e_plasmode(
        n_subjects=20, n_timepoints=6, n_genes=600, seed=47
    )
    ltx.tl.fit_trajectories(adata, df=3, eb=True, eb_trend=True)
    assert adata.uns["longitx"]["eb_trend"] is True

    qvals = adata.var["ltx_qval"].to_numpy(dtype=np.float64)
    is_true_de = adata.var["is_true_de"].to_numpy(dtype=bool)
    strata = adata.var["expr_stratum"].to_numpy()
    called = np.isfinite(qvals) & (qvals <= 0.05)
    fdr = float(np.sum(called & ~is_true_de) / np.sum(called))
    assert fdr <= 0.08, f"Observed trended FDR={fdr:.4f} exceeded target"
    for stratum in ("low", "mid", "high"):
        s_mask = strata == stratum
        sens = float(np.sum(called & is_true_de & s_mask) / np.sum(is_true_de & s_mask))
        assert sens >= 0.80, f"Low trended sensitivity in {stratum} stratum: {sens:.3f}"
