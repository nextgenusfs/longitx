"""Suite B: Irregular/jittered timepoints with 20% random dropouts parity vs statsmodels."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

import longitx as ltx
from longitx.design import build_design_matrix


def test_suite_b_irregular_dropout_parity_and_no_dropped_subjects():
    adata = ltx.datasets.make_suite_b_irregular_dropout(
        n_subjects=24, n_timepoints=6, n_genes=20, dropout_rate=0.20, seed=43
    )
    # Confirm every subject retains >= 2 observations and none are silently dropped.
    counts = adata.obs.groupby("subject_id").size()
    assert int(counts.min()) >= 2
    assert len(counts) == 24

    design = build_design_matrix(adata.obs, df=3)
    assert len(design.subject_names) == 24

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
        max_coef_diff = max(max_coef_diff, float(np.max(np.abs(rust_coefs - res.fe_params))))
        max_ll_diff = max(max_ll_diff, abs(rust_ll - float(res.llf)))

    assert max_coef_diff <= 1e-5, f"max_coef_diff={max_coef_diff}"
    assert max_ll_diff <= 1e-4, f"max_ll_diff={max_ll_diff}"
    assert adata.var["ltx_de_stat"].notna().all()
