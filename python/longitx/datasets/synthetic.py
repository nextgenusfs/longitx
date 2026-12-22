"""Deterministic synthetic AnnData fixture generators covering Suites A-E and P0 fermenters."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from ..schema import SCHEMA_VERSION


def _make_uns(seed: int, formula: str = "") -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "formula": formula,
        "contrast_type": "total",
        "rng_seed": int(seed),
        "dtw_window": None,
        "n_permutations": None,
        "small_n_warnings": [],
    }


def make_suite_a_balanced_null(
    *,
    n_subjects: int = 24,
    n_timepoints: int = 5,
    n_genes: int = 500,
    sigma_u: float = 0.8,
    sigma_e: float = 0.5,
    seed: int = 42,
) -> ad.AnnData:
    """Suite A: Balanced null with subject random intercept and i.i.d. noise."""
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 10.0, n_timepoints)
    rows = []
    for s in range(n_subjects):
        grp = "ctrl" if s < n_subjects // 2 else "treat"
        sid = f"{grp}_s{s:02d}"
        for t in t_pts:
            rows.append({"subject_id": sid, "group": grp, "time": float(t)})
    obs = pd.DataFrame(rows)
    obs.index = [f"obs_{i:04d}" for i in range(len(obs))]

    n_obs = len(obs)
    t_all = obs["time"].to_numpy(dtype=np.float64)
    subj_idx = np.repeat(np.arange(n_subjects), n_timepoints)

    # Shared gentle baseline time curve + subject random intercept + noise (no group x time effect).
    base_time = 0.6 * np.sin(0.35 * t_all) + 0.08 * t_all
    baselines = rng.uniform(4.0, 10.0, size=n_genes)
    u = rng.normal(0.0, sigma_u, size=(n_subjects, n_genes))
    eps = rng.normal(0.0, sigma_e, size=(n_obs, n_genes))
    x = np.asfortranarray(baselines[None, :] + base_time[:, None] + u[subj_idx, :] + eps)

    var = pd.DataFrame(
        {"true_regime": ["null"] * n_genes},
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0))
    adata.uns["longitx"] = _make_uns(seed)
    return adata


def make_suite_b_irregular_dropout(
    *,
    n_subjects: int = 24,
    n_timepoints: int = 6,
    n_genes: int = 100,
    dropout_rate: float = 0.20,
    jitter_sd: float = 0.20,
    sigma_u: float = 0.7,
    sigma_e: float = 0.45,
    seed: int = 43,
) -> ad.AnnData:
    """Suite B: Unbalanced jittered timepoints with 15-25% random dropouts."""
    rng = np.random.default_rng(seed)
    sched = np.linspace(0.0, 10.0, n_timepoints)
    rows = []
    subj_list = []
    t_list = []
    g_list = []

    for s in range(n_subjects):
        grp = "ctrl" if s < n_subjects // 2 else "treat"
        sid = f"{grp}_s{s:02d}"
        keep = rng.random(n_timepoints) >= dropout_rate
        # Guarantee every subject retains at least 2 observations.
        if int(np.sum(keep)) < 2:
            keep[rng.choice(n_timepoints, size=2, replace=False)] = True
        for k in np.where(keep)[0]:
            tj = float(np.clip(sched[k] + rng.normal(0.0, jitter_sd), 0.0, 10.0))
            rows.append({"subject_id": sid, "group": grp, "time": tj})
            subj_list.append(s)
            t_list.append(tj)
            g_list.append(0 if grp == "ctrl" else 1)

    obs = pd.DataFrame(rows)
    obs.index = [f"obs_{i:04d}" for i in range(len(obs))]
    n_obs = len(obs)
    subj_idx = np.array(subj_list, dtype=int)
    t_all = np.array(t_list, dtype=np.float64)
    g_all = np.array(g_list, dtype=np.float64)

    baselines = rng.uniform(4.0, 10.0, size=n_genes)
    base_time = 0.8 * np.sin(0.4 * t_all)
    u = rng.normal(0.0, sigma_u, size=(n_subjects, n_genes))
    eps = rng.normal(0.0, sigma_e, size=(n_obs, n_genes))
    x = baselines[None, :] + base_time[:, None] + u[subj_idx, :] + eps

    # Add moderate signal to first 25% of genes.
    n_de = n_genes // 4
    true_regime = ["null"] * n_genes
    for g in range(n_de):
        x[:, g] += g_all * (1.2 * (t_all / 10.0))
        true_regime[g] = "amplitude"

    x = np.asfortranarray(x, dtype=np.float64)
    var = pd.DataFrame(
        {"true_regime": true_regime},
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0))
    adata.uns["longitx"] = _make_uns(seed)
    return adata


def make_suite_c_amplitude_vs_timing(
    *,
    n_subjects: int = 40,
    n_timepoints: int = 7,
    n_per_regime: int = 200,
    n_null: int = 400,
    sigma_u: float = 0.35,
    sigma_e: float = 0.28,
    seed: int = 44,
) -> ad.AnnData:
    """Suite C: Planted pure amplitude scaling, pure phase/lag shift, impulse, and null genes."""
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 12.0, n_timepoints)
    rows = []
    subj_idx = []
    g_arr = []
    for s in range(n_subjects):
        grp = "strainA" if s < n_subjects // 2 else "strainB"
        sid = f"{grp}_r{s:02d}"
        for t in t_pts:
            rows.append({"subject_id": sid, "group": grp, "time": float(t)})
            subj_idx.append(s)
            g_arr.append(0 if grp == "strainA" else 1)

    obs = pd.DataFrame(rows)
    obs.index = [f"obs_{i:04d}" for i in range(len(obs))]
    n_obs = len(obs)
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_all = np.array(g_arr, dtype=np.float64)
    subj_idx = np.array(subj_idx, dtype=int)

    n_genes = 3 * n_per_regime + n_null
    x = np.zeros((n_obs, n_genes), dtype=np.float64)
    true_regime: list[str] = []
    true_lag = np.zeros(n_genes, dtype=np.float64)
    true_amp = np.zeros(n_genes, dtype=np.float64)

    def _sigmoid(t: np.ndarray, t0: float, k: float = 1.0, height: float = 2.8) -> np.ndarray:
        return height / (1.0 + np.exp(-k * (t - t0)))

    cursor = 0
    # 1. Pure amplitude shift (same switch time, different height)
    for _ in range(n_per_regime):
        base = rng.uniform(4.5, 8.5)
        t0 = rng.uniform(4.5, 7.0)
        h = rng.uniform(2.2, 3.4)
        scale = rng.uniform(1.75, 2.35)
        sign = rng.choice([-1.0, 1.0])
        c_a = base + sign * _sigmoid(t_all, t0, k=0.95, height=h)
        c_b = base + sign * scale * _sigmoid(t_all, t0, k=0.95, height=h)
        x[:, cursor] = np.where(g_all == 0, c_a, c_b)
        true_regime.append("amplitude")
        true_amp[cursor] = abs(scale - 1.0) * h * 0.5
        true_lag[cursor] = 0.0
        cursor += 1

    # 2. Pure phase/lag shift (identical height & shape, delayed/advanced switch time)
    for _ in range(n_per_regime):
        base = rng.uniform(4.5, 8.5)
        t0 = rng.uniform(4.0, 6.0)
        lag = rng.uniform(2.0, 3.2) * rng.choice([-1.0, 1.0])
        # Keep both inflection points comfortably inside [0, 12]
        if t0 + lag < 2.0:
            lag = abs(lag)
        elif t0 + lag > 10.0:
            lag = -abs(lag)
        h = rng.uniform(2.8, 3.8)
        c_a = base + _sigmoid(t_all, t0, k=1.05, height=h)
        c_b = base + _sigmoid(t_all, t0 + lag, k=1.05, height=h)
        x[:, cursor] = np.where(g_all == 0, c_a, c_b)
        true_regime.append("timing")
        true_lag[cursor] = lag
        true_amp[cursor] = 0.0
        cursor += 1

    # 3. Transient impulse difference (same baseline, transient peak in strainB)
    for _ in range(n_per_regime):
        base = rng.uniform(4.5, 8.5)
        t_peak = rng.uniform(4.0, 8.0)
        amp = rng.uniform(2.0, 3.2) * rng.choice([-1.0, 1.0])
        c_a = base + 0.1 * np.sin(0.5 * t_all)
        c_b = c_a + amp * np.exp(-0.5 * ((t_all - t_peak) / 1.4) ** 2)
        x[:, cursor] = np.where(g_all == 0, c_a, c_b)
        true_regime.append("impulse")
        true_amp[cursor] = abs(amp) * 0.4
        true_lag[cursor] = 0.0
        cursor += 1

    # 4. Null genes
    for _ in range(n_null):
        base = rng.uniform(4.5, 8.5)
        t0 = rng.uniform(3.5, 8.5)
        h = rng.uniform(0.5, 2.0)
        x[:, cursor] = base + _sigmoid(t_all, t0, k=0.8, height=h)
        true_regime.append("null")
        cursor += 1

    u = rng.normal(0.0, sigma_u, size=(n_subjects, n_genes))
    eps = rng.normal(0.0, sigma_e, size=(n_obs, n_genes))
    x = np.asfortranarray(x + u[subj_idx, :] + eps, dtype=np.float64)

    var = pd.DataFrame(
        {
            "true_regime": true_regime,
            "true_phase_lag": true_lag,
            "true_amplitude": true_amp,
        },
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0))
    adata.uns["longitx"] = _make_uns(seed)
    return adata


def make_small_n_covariate_fixture(
    *,
    n_timepoints: int = 8,
    n_genes: int = 200,
    seed: int = 45,
) -> ad.AnnData:
    """Small-N (2 x 2) fixture with user-defined covariates for dual-contrast testing.

    Includes:
    - ``covariate_driven`` genes explained by ``covariate_a`` (attenuated when adjusted)
    - ``persistent_amplitude`` genes persisting after covariate adjustment
    - ``persistent_timing`` genes with delayed switch persisting after adjustment
    - ``boundary`` genes (near-zero replicate variance)
    - ``low_expr`` genes (zero variance / unexpressed)
    - ``null`` genes
    """
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 48.0, n_timepoints)
    replicates = [
        ("groupA_rep1", "groupA", 1.0, 0.0, "batch1"),
        ("groupA_rep2", "groupA", 0.96, 1.0, "batch2"),
        ("groupB_rep1", "groupB", 1.38, -6.0, "batch1"),
        ("groupB_rep2", "groupB", 1.32, -5.0, "batch2"),
    ]
    rows = []
    for sid, grp, scale, lag_shift, batch in replicates:
        for t in t_pts:
            cov_a = 0.5 + (14.0 * scale) / (1.0 + np.exp(-0.18 * (t - (20.0 + lag_shift))))
            cov_b = 0.12 * cov_a + (0.04 if grp == "groupB" else 0.015) * max(0.0, t - 12.0)
            rows.append(
                {
                    "subject_id": sid,
                    "group": grp,
                    "time": float(t),
                    "covariate_a": float(cov_a + rng.normal(0.0, 0.15)),
                    "covariate_b": float(cov_b + rng.normal(0.0, 0.03)),
                    "batch": batch,
                }
            )
    obs = pd.DataFrame(rows)
    obs.index = [f"sample_{i:03d}" for i in range(len(obs))]

    n_obs = len(obs)
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_all = (obs["group"].to_numpy() == "groupB").astype(np.float64)
    cov_a_z = (obs["covariate_a"].to_numpy(dtype=np.float64) - obs["covariate_a"].mean()) / obs[
        "covariate_a"
    ].std()
    sid_codes = pd.Categorical(obs["subject_id"]).codes

    n_genes = int(n_genes)
    if n_genes < 40:
        raise ValueError(f"make_small_n_covariate_fixture requires n_genes >= 40, got {n_genes}")
    x = np.zeros((n_obs, n_genes), dtype=np.float64)
    true_class: list[str] = []

    n_cov = max(10, int(0.15 * n_genes))
    n_amp = max(10, int(0.15 * n_genes))
    n_tim = max(10, int(0.15 * n_genes))
    n_bnd = max(5, int(0.05 * n_genes))
    n_low = max(5, int(0.05 * n_genes))
    n_null = n_genes - (n_cov + n_amp + n_tim + n_bnd + n_low)

    cursor = 0
    # 1. Covariate-driven (proportional to covariate_a -> attenuated after adjustment)
    for _ in range(n_cov):
        base = rng.uniform(5.0, 8.0)
        beta_cov = rng.uniform(1.6, 2.4)
        u = rng.normal(0.0, 0.08, size=4)
        x[:, cursor] = base + beta_cov * cov_a_z + u[sid_codes] + rng.normal(0.0, 0.16, size=n_obs)
        true_class.append("covariate_driven")
        cursor += 1

    # 2. Persistent amplitude shift (independent of covariate_a)
    for _ in range(n_amp):
        base = rng.uniform(5.0, 8.0)
        eff = rng.uniform(2.2, 3.2)
        u = rng.normal(0.0, 0.10, size=4)
        curve = eff / (1.0 + np.exp(-0.16 * (t_all - 22.0)))
        x[:, cursor] = (
            base
            + g_all * curve
            + 0.15 * np.sin(t_all / 10.0)
            + u[sid_codes]
            + rng.normal(0.0, 0.18, size=n_obs)
        )
        true_class.append("persistent_amplitude")
        cursor += 1

    # 3. Persistent timing/phase shift (delayed switch in groupB)
    for _ in range(n_tim):
        base = rng.uniform(5.0, 8.0)
        h = rng.uniform(2.8, 3.8)
        u = rng.normal(0.0, 0.10, size=4)
        c_a = h / (1.0 + np.exp(-0.22 * (t_all - 18.0)))
        c_b = h / (1.0 + np.exp(-0.22 * (t_all - 30.0)))
        x[:, cursor] = (
            base
            + np.where(g_all == 0, c_a, c_b)
            + u[sid_codes]
            + rng.normal(0.0, 0.18, size=n_obs)
        )
        true_class.append("persistent_timing")
        cursor += 1

    # 4. Boundary-variance genes (alternating within-replicate residuals force sigma_u^2 = 0)
    for _ in range(n_bnd):
        base = rng.uniform(5.0, 7.0)
        alt = np.tile(np.array([0.8, -0.8]), n_timepoints // 2 + 1)[:n_timepoints]
        alt_full = np.tile(alt, 4)
        x[:, cursor] = base + alt_full + rng.normal(0.0, 0.08, size=n_obs)
        true_class.append("boundary")
        cursor += 1

    # 5. Low-expression / constant genes
    for _ in range(n_low):
        x[:, cursor] = 0.0
        true_class.append("low_expr")
        cursor += 1

    # 6. Null genes
    for _ in range(n_null):
        base = rng.uniform(5.0, 8.5)
        u = rng.normal(0.0, 0.25, size=4)
        x[:, cursor] = base + 0.3 * np.sin(t_all / 12.0) + u[sid_codes] + rng.normal(0.0, 0.22, size=n_obs)
        true_class.append("null")
        cursor += 1

    x = np.asfortranarray(x, dtype=np.float64)
    var = pd.DataFrame(
        {"true_class": true_class},
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0))
    adata.uns["longitx"] = _make_uns(seed)
    return adata


def make_suite_d_subject_block(
    *,
    n_subjects: int = 12,
    n_timepoints: int = 5,
    n_genes: int = 100,
    rho: float = 0.7,
    total_var: float = 1.0,
    seed: int = 46,
) -> ad.AnnData:
    """Suite D: High within-subject correlation null cohort for subject-block resampling."""
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 8.0, n_timepoints)
    rows = []
    subj_idx = []
    for s in range(n_subjects):
        grp = "ctrl" if s < n_subjects // 2 else "treat"
        sid = f"{grp}_s{s:02d}"
        for t in t_pts:
            rows.append({"subject_id": sid, "group": grp, "time": float(t)})
            subj_idx.append(s)

    obs = pd.DataFrame(rows)
    obs.index = [f"obs_{i:04d}" for i in range(len(obs))]
    n_obs = len(obs)
    subj_idx = np.array(subj_idx, dtype=int)
    t_all = obs["time"].to_numpy(dtype=np.float64)

    sigma_u = float(np.sqrt(rho * total_var))
    sigma_e = float(np.sqrt((1.0 - rho) * total_var))
    baselines = rng.uniform(5.0, 9.0, size=n_genes)
    u = rng.normal(0.0, sigma_u, size=(n_subjects, n_genes))
    eps = rng.normal(0.0, sigma_e, size=(n_obs, n_genes))
    x = np.asfortranarray(
        baselines[None, :] + 0.1 * t_all[:, None] + u[subj_idx, :] + eps,
        dtype=np.float64,
    )
    var = pd.DataFrame(
        {"true_regime": ["null"] * n_genes},
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0))
    adata.uns["longitx"] = _make_uns(seed)
    return adata


def make_suite_e_plasmode(
    *,
    n_subjects: int = 20,
    n_timepoints: int = 6,
    n_genes: int = 600,
    seed: int = 47,
) -> ad.AnnData:
    """Suite E: Plasmode lengthScaledTPM benchmark across low/mid/high expression strata."""
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 10.0, n_timepoints)
    rows = []
    subj_idx = []
    g_arr = []
    for s in range(n_subjects):
        grp = "ctrl" if s < n_subjects // 2 else "treat"
        sid = f"{grp}_s{s:02d}"
        for t in t_pts:
            rows.append({"subject_id": sid, "group": grp, "time": float(t)})
            subj_idx.append(s)
            g_arr.append(0 if grp == "ctrl" else 1)

    obs = pd.DataFrame(rows)
    obs.index = [f"obs_{i:04d}" for i in range(len(obs))]
    n_obs = len(obs)
    subj_idx = np.array(subj_idx, dtype=int)
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_all = np.array(g_arr, dtype=np.float64)

    strata = np.tile(["low", "mid", "high"], n_genes // 3 + 1)[:n_genes]
    base_mu = np.where(strata == "low", 2.5, np.where(strata == "mid", 6.0, 9.5))
    # Heteroscedastic RNA-seq-like noise (higher variance at low expression).
    noise_sd = np.where(strata == "low", 0.45, np.where(strata == "mid", 0.30, 0.22))

    u = rng.normal(0.0, 0.35, size=(n_subjects, n_genes))
    eps = rng.normal(0.0, 1.0, size=(n_obs, n_genes)) * noise_sd[None, :]
    x = base_mu[None, :] + 0.25 * np.sin(0.5 * t_all)[:, None] + u[subj_idx, :] + eps

    # Plant 20% true DE genes (10% amplitude, 10% timing) balanced across all expression strata.
    is_de = np.zeros(n_genes, dtype=bool)
    true_regime = np.full(n_genes, "null", dtype=object)
    n_de_each = n_genes // 10
    for stratum_i, sname in enumerate(("low", "mid", "high")):
        s_indices = np.where(strata == sname)[0]
        n_each_s = n_de_each // 3
        for j in range(n_each_s):
            g_amp = int(s_indices[j])
            g_tim = int(s_indices[n_each_s + j])
            x[:, g_amp] += g_all * (1.8 / (1.0 + np.exp(-0.9 * (t_all - 5.0))))
            is_de[g_amp] = True
            true_regime[g_amp] = "amplitude"

            c_a = 2.4 / (1.0 + np.exp(-1.0 * (t_all - 3.5)))
            c_b = 2.4 / (1.0 + np.exp(-1.0 * (t_all - 6.5)))
            x[:, g_tim] += np.where(g_all == 0, c_a, c_b)
            is_de[g_tim] = True
            true_regime[g_tim] = "timing"

    raw_tpm = np.asfortranarray(np.maximum(2.0**x - 1.0, 0.0), dtype=np.float64)
    x_log = np.asfortranarray(np.log2(raw_tpm + 1.0), dtype=np.float64)

    var = pd.DataFrame(
        {
            "expr_stratum": strata,
            "is_true_de": is_de,
            "true_regime": true_regime,
        },
        index=[f"gene_{g:04d}" for g in range(n_genes)],
    )
    adata = ad.AnnData(X=x_log, obs=obs, var=var)
    adata.layers["length_scaled_tpm"] = raw_tpm
    adata.uns["longitx"] = _make_uns(seed)
    return adata
