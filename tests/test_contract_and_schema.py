"""Contract tests for PyO3 memory boundary, schema validation, custom covariates, and h5ad round-trip."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest

import longitx as ltx
from longitx import _core


def test_smoke_check_c_and_f_contiguous():
    rng = np.random.default_rng(1)
    x_c = np.ascontiguousarray(rng.normal(size=(20, 5)), dtype=np.float64)
    x_c[:, 2] = 3.0  # constant column -> low_expr
    x_f = np.asfortranarray(x_c)

    st_c, lay_c = _core.smoke_check_matrix(x_c, min_var=1e-8)
    st_f, lay_f = _core.smoke_check_matrix(x_f, min_var=1e-8)

    assert lay_c == "C"
    assert lay_f == "F"
    assert st_c == ["ok", "ok", "low_expr", "ok", "ok"]
    assert st_f == st_c


def test_core_rejects_non_contiguous_and_wrong_dtype():
    x = np.arange(100, dtype=np.float64).reshape(10, 10)
    non_contig = x[::2, ::2]
    assert not non_contig.flags.c_contiguous and not non_contig.flags.f_contiguous
    with pytest.raises(ValueError, match="contiguous"):
        _core.smoke_check_matrix(non_contig)

    with pytest.raises(TypeError):
        _core.smoke_check_matrix(np.ones((6, 4), dtype=np.float32))

    with pytest.raises(TypeError):
        _core.smoke_check_matrix(np.ones((6, 4), dtype=np.int64))


def test_high_level_api_safely_copies_non_contiguous():
    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=12, n_timepoints=5, n_genes=20)
    # Create a strided non-contiguous view
    big = np.zeros((adata.n_obs * 2, adata.n_vars * 2), dtype=np.float64)
    big[::2, ::2] = np.asarray(adata.X)
    strided = big[::2, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
    adata.X = strided

    out = ltx.tl.fit_trajectories(adata, df=2, copy=True)
    ltx.schema.validate_adata(out, require_results=True)
    assert out.var["ltx_de_stat"].notna().all()


def test_custom_obs_columns_and_covariates():
    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=12, n_timepoints=5, n_genes=15)
    rng = np.random.default_rng(10)
    adata.obs = adata.obs.rename(
        columns={"subject_id": "donor", "group": "arm", "time": "day"}
    )
    adata.obs["my_numeric_cov"] = rng.normal(10.0, 2.5, size=adata.n_obs)
    adata.obs["site_code"] = rng.choice(["S1", "S2", "S3"], size=adata.n_obs)

    ltx.tl.fit_trajectories(
        adata,
        time_col="day",
        group_col="arm",
        subject_col="donor",
        covariates=["my_numeric_cov", "site_code"],
        df=2,
    )
    assert adata.uns["longitx"]["contrast_type"] == "covariate_adjusted"
    assert adata.uns["longitx"]["covariates"] == ["my_numeric_cov", "site_code"]
    assert "my_numeric_cov" in adata.uns["longitx"]["formula"]
    ltx.tl.decompose_dynamics(adata)
    ltx.schema.validate_adata(
        adata,
        time_col="day",
        group_col="arm",
        subject_col="donor",
        require_shape=True,
    )


def test_h5ad_roundtrip_schema_invariance(tmp_path):
    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=10, n_timepoints=5, n_genes=20)
    ltx.tl.fit_trajectories(adata, df=2, seed=123)
    ltx.tl.decompose_dynamics(adata)

    path = tmp_path / "roundtrip.h5ad"
    adata.write_h5ad(path)
    loaded = ad.read_h5ad(path)
    ltx.schema.validate_adata(loaded, require_shape=True)
    np.testing.assert_allclose(
        loaded.var["ltx_de_stat"].to_numpy(),
        adata.var["ltx_de_stat"].to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        loaded.varm["ltx_dtw_path"],
        adata.varm["ltx_dtw_path"],
        equal_nan=True,
    )
    assert loaded.uns["longitx"]["rng_seed"] == 123


def test_sparse_x_and_nan_handling():
    from scipy.sparse import csr_matrix

    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=10, n_timepoints=5, n_genes=15)
    adata_sp = adata.copy()
    adata_sp.X = csr_matrix(adata.X)
    with pytest.raises(TypeError):
        ltx.schema.validate_adata(adata_sp, strict_contiguous=True)

    ltx.tl.fit_trajectories(adata_sp, df=2)
    ltx.schema.validate_adata(adata_sp, require_results=True)
    fig = ltx.pl.gene(adata_sp, str(adata_sp.var_names[0]))
    import matplotlib.pyplot as plt
    plt.close(fig)

    # NaN entries handled cleanly via OwnedGeneStats fallback
    adata_nan = adata.copy()
    x_nan = np.array(adata_nan.X, copy=True)
    x_nan[0, 0] = np.nan
    x_nan[3, 0] = np.nan
    x_nan[1, 2] = np.nan
    adata_nan.X = np.asfortranarray(x_nan)
    ltx.tl.fit_trajectories(adata_nan, df=2)
    assert np.isfinite(adata_nan.var["ltx_de_stat"].iloc[0])
    assert np.isfinite(adata_nan.var["ltx_de_stat"].iloc[2])


def test_df_validation_and_multigroup_subject_error():
    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=10, n_timepoints=4, n_genes=10)
    with pytest.raises(ValueError, match="maximum identifiable df"):
        ltx.tl.fit_trajectories(adata, df=5)

    ltx.tl.fit_trajectories(adata, df="auto", copy=True)

    bad = adata.copy()
    # Force subject 0 to appear in both groups
    bad.obs.iloc[0, bad.obs.columns.get_loc("group")] = "treat"
    with pytest.raises(ValueError, match="multiple groups"):
        ltx.tl.fit_trajectories(bad, df=2)


def test_voom_weights_saturated_df_and_underfit_diagnostic():
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(202)
    t_pts = np.array([0.0, 15.0, 30.0, 60.0, 120.0, 180.0])
    rows = []
    for grp in ("ctrl", "treat"):
        for r in range(3):
            for t in t_pts:
                rows.append({"subject_id": f"{grp}_{r}", "group": grp, "time": float(t)})
    obs = pd.DataFrame(rows)
    obs.index = pd.Index([f"s{i}" for i in range(len(obs))], dtype=str)
    n_obs = len(obs)
    n_genes = 60
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_all = obs["group"].to_numpy()
    x = rng.normal(4.0, 0.15, size=(n_obs, n_genes))
    # Inject sharp single-timepoint spike at t=60 across 30 genes to trigger df=2 under-fit
    spike = np.where(t_all == 60.0, 4.0, 0.0)
    diff_spike = np.where((t_all == 60.0) & (g_all == "treat"), 2.0, 0.0)
    for g in range(30):
        x[:, g] += spike + diff_spike
    var = pd.DataFrame(index=pd.Index([f"g{i}" for i in range(n_genes)], dtype=str))
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=var)

    ad_low = ltx.tl.fit_trajectories(adata, df=2, copy=True)
    assert any(
        "spline_df_underfit_detected" in w for w in ad_low.uns["longitx"]["small_n_warnings"]
    )

    ad_sat = ltx.tl.fit_trajectories(adata, df="saturated", weights="voom", copy=True)
    assert ad_sat.uns["longitx"]["df"] == 5
    assert ad_sat.uns["longitx"]["weights_mode"] == "voom"
    assert "ltx_weights" in ad_sat.layers
    w = np.asarray(ad_sat.layers["ltx_weights"])
    assert w.shape == (n_obs, n_genes)
    assert np.all(np.isfinite(w)) and np.all(w > 0.0)
    assert int(np.sum(ad_sat.var["ltx_qval"].to_numpy() <= 0.05)) >= 20
    assert not any(
        "spline_df_underfit_detected" in w_s for w_s in ad_sat.uns["longitx"]["small_n_warnings"]
    )


def test_audit_batch_a_design_and_min_expr_guards():
    import pandas as pd
    from longitx.design import build_design_matrix

    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=8, n_timepoints=5, n_genes=10, seed=1)
    with pytest.raises(ValueError, match="single-group"):
        build_design_matrix(adata.obs, df=2, test="time")

    adata.obs["bad_num"] = np.nan
    with pytest.raises(ValueError, match="only missing"):
        build_design_matrix(adata.obs, df=2, covariates=["bad_num"])

    adata.obs["bad_cat"] = ["A"] * (adata.n_obs - 1) + [None]
    with pytest.raises(ValueError, match="missing"):
        build_design_matrix(adata.obs, df=2, covariates=["bad_cat"])

    with pytest.raises(ValueError, match="spline_covariates"):
        build_design_matrix(adata.obs, df=2, spline_covariates=["missing_cov"])

    ad_inf = ltx.tl.fit_trajectories(adata, df=2, min_expr_mean=np.inf, copy=True)
    assert set(ad_inf.var["ltx_status"].unique()) == {"low_expr"}

    # Duplicate gene IDs raise explicit ValueError
    dup_tpm = pd.DataFrame(
        {"s1": [1.0, 2.0], "s2": [3.0, 4.0]},
        index=pd.Index(["DUP_G", "DUP_G"]),
    )
    dup_obs = pd.DataFrame(
        {"subject_id": ["u1", "u2"], "group": ["A", "B"], "time": [0.0, 1.0]},
        index=pd.Index(["s1", "s2"]),
    )
    with pytest.raises(ValueError, match="Duplicate gene IDs"):
        ltx.io.from_length_scaled_tpm(dup_tpm, dup_obs)

    with pytest.raises(ValueError, match="n_genes >= 40"):
        ltx.datasets.make_small_n_covariate_fixture(n_genes=20)


def test_phase1_design_rank_marginal_voom_and_diagnostics():
    import pandas as pd
    from longitx.design import build_design_matrix
    from longitx.tl.de import _compute_voom_weights

    # 1. Rank-deficient collinear covariate raises ValueError
    adata = ltx.datasets.make_suite_a_balanced_null(n_subjects=12, n_timepoints=5, n_genes=30, seed=7)
    adata.obs["collinear_grp"] = (adata.obs["group"].astype(str) == "treat").astype(float)
    with pytest.raises(ValueError, match="rank-deficient"):
        build_design_matrix(adata.obs, df=2, covariates=["collinear_grp"])

    # 2. Categorical covariate marginalization uses sample proportions (not 0.0)
    rng = np.random.default_rng(11)
    # 75% B1, 25% B2 independent of group
    batch = np.tile(["B1", "B1", "B1", "B2"], int(np.ceil(adata.n_obs / 4)))[: adata.n_obs]
    adata.obs["batch"] = batch
    des = build_design_matrix(adata.obs, df=2, covariates=["batch"])
    b2_idx = des.coef_names.index("batch[B2]")
    expected_prop = float(np.mean(adata.obs["batch"].to_numpy() == "B2"))
    for g_mat in des.group_pred_x.values():
        np.testing.assert_allclose(g_mat[:, b2_idx], expected_prop, rtol=1e-12)

    # 3. Library-size-aware LOWESS voom weights give higher weight to deeper samples
    n_obs = 40
    n_genes = 60
    obs_v = pd.DataFrame(
        {
            "subject_id": [f"s{i // 4}" for i in range(n_obs)],
            "group": ["A" if i < 20 else "B" for i in range(n_obs)],
            "time": [float(i % 4) for i in range(n_obs)],
            "ltx_size_factor": np.where(np.arange(n_obs) % 2 == 0, 0.25, 4.0),
        },
        index=pd.Index([f"o{i}" for i in range(n_obs)], dtype=str),
    )
    x_v = rng.normal(3.0, 0.5, size=(n_obs, n_genes))
    # Decreasing variance with mean (RNA-seq log2 trend)
    scales = np.linspace(1.2, 0.15, n_genes)
    x_v = np.linspace(0.5, 10.0, n_genes)[None, :] + rng.normal(0.0, 1.0, size=(n_obs, n_genes)) * scales[None, :]
    ad_v = ad.AnnData(X=np.asfortranarray(x_v, dtype=np.float64), obs=obs_v)
    des_v = build_design_matrix(obs_v, df=2)
    pass1 = {
        "coefs": np.column_stack([np.linspace(0.5, 10.0, n_genes), np.zeros((n_genes, des_v.x.shape[1] - 1))]),
        "gene_mean": np.linspace(0.5, 10.0, n_genes),
        "sigma2_e": scales ** 2,
        "status": ["ok"] * n_genes,
    }
    w_mat, warn_lin = _compute_voom_weights(des_v.x, pass1, adata=ad_v, transform="log2")
    assert not warn_lin
    # Low-to-mid expression genes: deep samples (sf=4.0) should receive higher precision weight than shallow (sf=0.25)
    assert float(np.mean(w_mat[1::2, 10:30])) > float(np.mean(w_mat[0::2, 10:30]))

    # 4. Strong within-subject lag-1 AR(1) autocorrelation on a dense series (T=12) triggers warning
    rows_ar = []
    t_ar = np.arange(12, dtype=np.float64)
    for grp in ("A", "B"):
        for r in range(3):
            for t in t_ar:
                rows_ar.append({"subject_id": f"{grp}_{r}", "group": grp, "time": float(t)})
    obs_ar = pd.DataFrame(rows_ar, index=pd.Index([f"a{i}" for i in range(len(rows_ar))], dtype=str))
    x_ar = np.zeros((len(obs_ar), 40), dtype=np.float64)
    for s_i in range(6):
        sl = slice(s_i * 12, (s_i + 1) * 12)
        for g in range(40):
            e = np.zeros(12)
            for t_i in range(1, 12):
                e[t_i] = 0.85 * e[t_i - 1] + rng.normal(0.0, 0.3)
            x_ar[sl, g] = 5.0 + e
    ad_ar = ad.AnnData(X=np.asfortranarray(x_ar, dtype=np.float64), obs=obs_ar)
    ltx.tl.fit_trajectories(ad_ar, df=2)
    assert ad_ar.uns["longitx"]["median_lag1_autocorr"] is not None
    assert any(
        w.startswith("within_subject_autocorrelation_detected:")
        for w in ad_ar.uns["longitx"]["small_n_warnings"]
    )

