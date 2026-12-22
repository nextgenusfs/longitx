"""Suite F (slow): Null-FPR and calibration stress tests across tough regimes."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import longitx as ltx


def _make_obs(n_per_group: int, t_pts: np.ndarray) -> pd.DataFrame:
    rows = []
    for grp in ("A", "B"):
        for rep in range(n_per_group):
            for t in t_pts:
                rows.append({"subject_id": f"{grp}_{rep}", "group": grp, "time": float(t)})
    return pd.DataFrame(rows, index=pd.Index([f"s{i}" for i in range(len(rows))], dtype=str))


@pytest.mark.slow
@pytest.mark.parametrize("n_per_group", [2, 3])
def test_stress_small_n_2v2_and_3v3_boundary_var_null_fpr(n_per_group: int):
    rng = np.random.default_rng(400 + n_per_group)
    t_pts = np.linspace(0.0, 8.0, 5)
    obs = _make_obs(n_per_group, t_pts)
    n_obs = len(obs)
    n_genes = 500
    t_norm = obs["time"].to_numpy(dtype=np.float64) / 8.0

    subjs = obs["subject_id"].to_numpy()
    uniq_s = np.unique(subjs)
    s_idx = np.array([int(np.where(uniq_s == s)[0][0]) for s in subjs])

    # Tiny true subject variance (0.05) vs noise (0.4) -> many genes hit boundary_var
    base = rng.uniform(4.0, 9.0, size=n_genes)
    slope = rng.normal(0.0, 0.4, size=n_genes)
    u = rng.normal(0.0, 0.05, size=(len(uniq_s), n_genes))
    eps = rng.normal(0.0, 0.4, size=(n_obs, n_genes))
    y = base[None, :] + t_norm[:, None] * slope[None, :] + u[s_idx] + eps

    adata = ad.AnnData(
        X=np.asfortranarray(y, dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i:04d}" for i in range(n_genes)], dtype=str)),
    )
    ltx.tl.fit_trajectories(adata, df=2, eb=True, shrink_random_effect=True)

    status = adata.var["ltx_status"].astype(str).to_numpy()
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(pvals))
    bv_mask = status == "boundary_var"
    assert int(np.sum(bv_mask)) > 0, "Expected boundary_var genes under low sigma_u"
    fpr_all = float(np.mean(pvals <= 0.05))
    fpr_bv = float(np.mean(pvals[bv_mask] <= 0.05))
    assert fpr_all <= 0.08, f"n={n_per_group}/group overall null FPR={fpr_all:.4f} > 0.08"
    assert fpr_bv <= 0.10, f"n={n_per_group}/group boundary_var FPR={fpr_bv:.4f} > 0.10"


@pytest.mark.slow
def test_stress_ar1_serial_autocorrelation_and_random_slopes_null():
    rng = np.random.default_rng(412)
    t_pts = np.linspace(0.0, 9.0, 10)
    obs = _make_obs(6, t_pts)
    n_genes = 300
    n_subj = 12
    n_t = len(t_pts)
    rho = 0.6

    y = np.zeros((len(obs), n_genes), dtype=np.float64)
    base = rng.uniform(4.0, 8.0, size=n_genes)
    t_c = (t_pts - np.mean(t_pts)) / np.std(t_pts)
    innov_sd = np.sqrt(1.0 - rho * rho) * 0.35

    for si in range(n_subj):
        row0 = si * n_t
        u_int = rng.normal(0.0, 0.3, size=n_genes)
        u_slp = rng.normal(0.0, 0.15, size=n_genes)
        e_prev = rng.normal(0.0, 0.35, size=n_genes)
        for ti in range(n_t):
            if ti > 0:
                e_prev = rho * e_prev + rng.normal(0.0, innov_sd, size=n_genes)
            y[row0 + ti] = base + u_int + t_c[ti] * u_slp + e_prev

    adata = ad.AnnData(
        X=np.asfortranarray(y, dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i:04d}" for i in range(n_genes)], dtype=str)),
    )
    ltx.tl.fit_trajectories(
        adata,
        df=3,
        eb=True,
        n_permutations=200,
        use_perm_pvals=True,
        seed=412,
    )
    warns = adata.uns["longitx"]["small_n_warnings"]
    assert any(w.startswith("within_subject_autocorrelation_detected:") for w in warns), warns
    assert float(adata.uns["longitx"]["median_lag1_autocorr"]) > 0.30
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(pvals))
    fpr = float(np.mean(pvals <= 0.05))
    assert fpr <= 0.08, f"AR(1)+random-slope permutation null FPR={fpr:.4f} > 0.08"


@pytest.mark.slow
def test_stress_heterogeneous_depth_voom_null_fpr():
    rng = np.random.default_rng(423)
    t_pts = np.linspace(0.0, 8.0, 5)
    obs = _make_obs(4, t_pts)
    n_obs = len(obs)
    n_genes = 400
    # 10x library-size variation across samples (balanced across groups)
    depth_mult = np.geomspace(0.3, 3.0, n_obs)
    rng.shuffle(depth_mult)

    base_expr = rng.lognormal(mean=4.0, sigma=1.1, size=n_genes)
    mu_mat = depth_mult[:, None] * base_expr[None, :]
    # Negative-binomial overdispersion (alpha = 0.08)
    r_disp = 1.0 / 0.08
    p_nb = r_disp / (r_disp + mu_mat)
    counts = rng.negative_binomial(r_disp, p_nb).astype(np.float64)
    tpm_df = pd.DataFrame(
        counts.T,
        index=pd.Index([f"G{i:04d}" for i in range(n_genes)], dtype=str),
        columns=obs.index,
    )
    adata = ltx.io.from_length_scaled_tpm(tpm_df, obs, normalize="median_of_ratios")
    ltx.tl.fit_trajectories(adata, df=2, weights="voom", eb=True)

    w_layer = np.asarray(adata.layers["ltx_weights"], dtype=np.float64)
    assert np.all(np.isfinite(w_layer)) and np.all(w_layer > 0.0)
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    valid = adata.var["ltx_status"].astype(str).to_numpy() != "low_expr"
    fpr = float(np.mean(pvals[valid] <= 0.05))
    assert fpr <= 0.08, f"Heterogeneous-depth voom null FPR={fpr:.4f} > 0.08"


@pytest.mark.slow
def test_stress_correlated_null_pathways_vif_calibration():
    rng = np.random.default_rng(434)
    t_pts = np.linspace(0.0, 8.0, 5)
    obs = _make_obs(6, t_pts)
    n_obs = len(obs)
    n_pw = 30
    pw_size = 20
    n_genes = n_pw * pw_size

    # Pure null with strong shared residual factor inside each 20-gene module (rho ~ 0.65)
    y = np.zeros((n_obs, n_genes), dtype=np.float64)
    rho_target = 0.65
    sd_shared = np.sqrt(rho_target) * 0.4
    sd_indep = np.sqrt(1.0 - rho_target) * 0.4
    gene_sets: dict[str, list[str]] = {}
    gene_names = [f"G{i:04d}" for i in range(n_genes)]
    for p in range(n_pw):
        f_obs = rng.normal(0.0, sd_shared, size=(n_obs, 1))
        eps = rng.normal(0.0, sd_indep, size=(n_obs, pw_size))
        y[:, p * pw_size : (p + 1) * pw_size] = 5.0 + f_obs + eps
        gene_sets[f"PW_{p:02d}"] = gene_names[p * pw_size : (p + 1) * pw_size]

    adata = ad.AnnData(
        X=np.asfortranarray(y, dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(gene_names, dtype=str)),
    )
    ltx.tl.fit_trajectories(adata, df=2, eb=True)
    ltx.tl.decompose_dynamics(adata)

    res_novif = ltx.tl.pathway_enrichment(adata, gene_sets, method="competitive", use_vif=False)
    res_vif = ltx.tl.pathway_enrichment(adata, gene_sets, method="competitive", use_vif=True, max_vif=None)

    fpr_novif = float(np.mean(res_novif["omnibus_pval"].to_numpy(dtype=np.float64) <= 0.05))
    fpr_vif = float(np.mean(res_vif["omnibus_pval"].to_numpy(dtype=np.float64) <= 0.05))
    assert fpr_novif > 0.25, f"Expected unadjusted correlated null inflation, got {fpr_novif:.3f}"
    assert fpr_vif <= 0.12, f"Expected VIF to calibrate correlated null FPR <= 0.12, got {fpr_vif:.3f}"
    assert fpr_vif < fpr_novif * 0.5, f"VIF did not substantially reduce FPR: {fpr_vif:.3f} vs {fpr_novif:.3f}"


@pytest.mark.slow
def test_stress_interaction_only_permutation_with_nonzero_group_offset():
    rng = np.random.default_rng(445)
    t_pts = np.linspace(0.0, 8.0, 5)
    obs = _make_obs(5, t_pts)
    n_obs = len(obs)
    n_genes = 300
    is_b = (obs["group"].astype(str).to_numpy() == "B").astype(np.float64)
    t_norm = obs["time"].to_numpy(dtype=np.float64) / 8.0

    # Massive +3.0 constant group offset, identical time curve shape (zero interaction)
    subjs = obs["subject_id"].to_numpy()
    uniq_s = np.unique(subjs)
    s_idx = np.array([int(np.where(uniq_s == s)[0][0]) for s in subjs])
    u = rng.normal(0.0, 0.35, size=(len(uniq_s), n_genes))
    eps = rng.normal(0.0, 0.25, size=(n_obs, n_genes))
    y = 4.0 + 3.0 * is_b[:, None] + 1.5 * t_norm[:, None] + u[s_idx] + eps

    var = pd.DataFrame(index=pd.Index([f"G{i:04d}" for i in range(n_genes)], dtype=str))
    adata_perm = ad.AnnData(X=np.asfortranarray(y, dtype=np.float64), obs=obs.copy(), var=var.copy())
    adata_eb = ad.AnnData(X=np.asfortranarray(y.copy(), dtype=np.float64), obs=obs.copy(), var=var.copy())

    ltx.tl.fit_trajectories(
        adata_perm,
        df=2,
        test="interaction",
        eb=True,
        n_permutations=200,
        use_perm_pvals=True,
        seed=445,
    )
    ltx.tl.fit_trajectories(adata_eb, df=2, test="interaction", eb=True)

    fpr_perm = float(np.mean(adata_perm.var["ltx_pval"].to_numpy(dtype=np.float64) <= 0.05))
    fpr_eb = float(np.mean(adata_eb.var["ltx_pval"].to_numpy(dtype=np.float64) <= 0.05))
    assert fpr_perm <= 0.08, f"Interaction-only perm null FPR={fpr_perm:.4f} > 0.08"
    assert fpr_eb <= 0.08, f"Interaction-only EB null FPR={fpr_eb:.4f} > 0.08"
