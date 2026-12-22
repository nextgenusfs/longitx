"""Suite C: Exact Sakoe-Chiba DTW parity and timing-vs-amplitude AUROC."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import longitx as ltx
from longitx import _core


def _python_sakoe_chiba_dtw(a: np.ndarray, b: np.ndarray, window: int) -> float:
    n, m = len(a), len(b)
    w = max(window, abs(n - m))
    dp = np.full((n, m), np.inf, dtype=np.float64)
    dp[0, 0] = (a[0] - b[0]) ** 2
    for i in range(n):
        for j in range(max(0, i - w), min(m, i + w + 1)):
            if i == 0 and j == 0:
                continue
            cost = (a[i] - b[j]) ** 2
            prev = np.inf
            if i > 0 and j > 0:
                prev = min(prev, dp[i - 1, j - 1])
            if i > 0:
                prev = min(prev, dp[i - 1, j])
            if j > 0:
                prev = min(prev, dp[i, j - 1])
            dp[i, j] = cost + prev
    return float(np.sqrt(dp[n - 1, m - 1]))


def test_sakoe_chiba_dtw_exact_parity():
    rng = np.random.default_rng(7)
    for window in (2, 5, 10):
        a = np.ascontiguousarray(rng.normal(size=20), dtype=np.float64)
        b = np.ascontiguousarray(rng.normal(size=18), dtype=np.float64)
        py_dist = _python_sakoe_chiba_dtw(a, b, window)
        rs_dist, path = _core.sakoe_chiba_dtw_pair(a, b, window)
        assert abs(py_dist - rs_dist) < 1e-12
        assert path[0] == (0, 0)
        assert path[-1] == (len(a) - 1, len(b) - 1)


def _check_suite_c_auroc(n_per_regime: int, n_null: int) -> None:
    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=40,
        n_timepoints=7,
        n_per_regime=n_per_regime,
        n_null=n_null,
        seed=44,
    )
    ltx.tl.fit_trajectories(adata, df=4)
    ltx.tl.decompose_dynamics(adata)

    true_reg = adata.var["true_regime"].to_numpy()
    mask = np.isin(true_reg, ["amplitude", "timing"])
    y_true = (true_reg[mask] == "timing").astype(int)
    phase_abs = np.abs(adata.var["ltx_phase_lag"].to_numpy(dtype=np.float64))[mask]
    auroc = float(roc_auc_score(y_true, phase_abs))
    assert auroc >= 0.90, f"Timing vs amplitude AUROC={auroc:.4f} < 0.90"


def test_suite_c_fast_slice():
    _check_suite_c_auroc(n_per_regime=30, n_null=40)


@pytest.mark.slow
def test_suite_c_full_benchmark():
    _check_suite_c_auroc(n_per_regime=200, n_null=400)


def test_inverted_curves_classified_as_amplitude():
    t_grid = np.linspace(0.0, 10.0, 40)
    sig = 2.5 / (1.0 + np.exp(-1.2 * (t_grid - 5.0)))
    ca = np.asfortranarray(sig[:, None], dtype=np.float64)
    cb = np.asfortranarray((2.5 - sig)[:, None], dtype=np.float64)
    res = _core.decompose_trajectories(ca, cb, t_grid, 10)
    assert float(res["phase_lag"][0]) == 0.0
    assert float(res["amplitude_shift"][0]) > 1.0


def test_multigroup_pairwise_contrast_and_key_added():
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(12)
    t_pts = np.linspace(0.0, 8.0, 6)
    rows = []
    subj_idx = []
    g_list = []
    s = 0
    for grp in ("A", "B", "C"):
        for _rep in range(4):
            for t in t_pts:
                rows.append({"subject_id": f"{grp}_{s}", "group": grp, "time": float(t)})
                subj_idx.append(s)
                g_list.append(grp)
            s += 1
    obs = pd.DataFrame(rows)
    obs.index = pd.Index([f"s{i}" for i in range(len(obs))], dtype=str)
    n_obs = len(obs)
    n_genes = 20
    var = pd.DataFrame(index=pd.Index([f"g{i}" for i in range(n_genes)], dtype=str))
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_arr = obs["group"].to_numpy()
    x = rng.normal(5.0, 0.2, size=(n_obs, n_genes))
    # Genes 0..9 differ between B and C (A and B identical)
    for g in range(10):
        x[:, g] += np.where(g_arr == "C", 2.5 * (t_all / 8.0), 0.0)
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=var)

    ltx.tl.fit_trajectories(adata, df=2, contrast_groups=("B", "C"))
    assert adata.uns["longitx"]["diff_group_a"] == "B"
    assert adata.uns["longitx"]["diff_group_b"] == "C"
    assert "ltx_group_se" in adata.varm

    ltx.tl.decompose_dynamics(adata, group_a="A", group_b="B")
    ltx.tl.decompose_dynamics(adata, group_a="B", group_b="C", key_added="C_vs_B")
    assert "ltx_C_vs_B_amplitude_shift" in adata.var.columns
    assert "ltx_C_vs_B_dtw_path" in adata.varm
    assert adata.var["ltx_C_vs_B_amplitude_shift"].iloc[:10].mean() > 0.8
    assert adata.var["ltx_amplitude_shift"].iloc[:10].mean() < 0.3


def test_asynchronous_overlap_guard_and_nan_padding():
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(19)
    rows = []
    # Group A sampled 1..15, Group B sampled 3..21 (overlap is [3, 15])
    for grp, times in (("A", [1.0, 4.0, 7.0, 10.0, 13.0, 15.0]), ("B", [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0])):
        for rep in range(2):
            for t in times:
                rows.append({"subject_id": f"{grp}_{rep}", "group": grp, "time": float(t)})
    obs = pd.DataFrame(rows)
    obs.index = pd.Index([f"s{i}" for i in range(len(obs))], dtype=str)
    n_genes = 16
    var = pd.DataFrame(index=pd.Index([f"g{i}" for i in range(n_genes)], dtype=str))
    t_all = obs["time"].to_numpy(dtype=np.float64)
    g_arr = obs["group"].to_numpy()
    x = rng.normal(4.0, 0.15, size=(len(obs), n_genes))
    x[:, :6] += np.where(g_arr == "B", 1.5 * np.sin(t_all / 4.0), 0.0)[:, None]
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=var)

    ltx.tl.fit_trajectories(adata, df=2)
    warns = adata.uns["longitx"]["small_n_warnings"]
    assert any(w.startswith("asynchronous_time_range_extrapolation:") for w in warns)
    assert adata.uns["longitx"]["overlap_time_range"] == [3.0, 15.0]

    ltx.tl.decompose_dynamics(adata, eval_domain="overlap")
    assert adata.uns["longitx"]["dtw_eval_domain"] == "overlap"
    assert adata.uns["longitx"]["dtw_overlap_range"] == [3.0, 15.0]
    t_grid = np.asarray(adata.uns["longitx"]["eval_time_grid"], dtype=np.float64)
    lag_mat = np.asarray(adata.varm["ltx_dtw_path"], dtype=np.float64)
    outside = (t_grid < 3.0 - 1e-9) | (t_grid > 15.0 + 1e-9)
    inside = ~outside
    assert np.any(outside) and np.any(inside)
    assert np.all(np.isnan(lag_mat[:, outside]))
    assert np.all(np.isfinite(lag_mat[:, inside]))

    # Explicit eval_domain='full' covers the entire grid
    ltx.tl.decompose_dynamics(adata, eval_domain="full", key_added="full")
    full_lag = np.asarray(adata.varm["ltx_full_dtw_path"], dtype=np.float64)
    assert np.all(np.isfinite(full_lag))
    assert adata.uns["longitx"]["dtw_pairwise"]["full"]["dtw_eval_domain"] == "full"

    import matplotlib.pyplot as plt
    fig = ltx.pl.gene(adata, "g0", show_diff=True)
    _, labels = fig.axes[0].get_legend_handles_labels()
    assert "extrapolated" in labels
    plt.close(fig)


def test_dtw_both_amplitude_and_timing_retains_phase_lag():
    t_grid = np.linspace(0.0, 10.0, 50)
    sig = 2.0 / (1.0 + np.exp(-1.5 * (t_grid - 5.0)))
    ca = np.asfortranarray(sig[:, None], dtype=np.float64)
    cb = np.asfortranarray((2.0 / (1.0 + np.exp(-1.5 * (t_grid - 6.5))) + 3.0)[:, None], dtype=np.float64)
    res = _core.decompose_trajectories(ca, cb, t_grid, 12)
    assert float(res["phase_lag"][0]) > 1.0
    assert float(res["amplitude_shift"][0]) > 2.5
    assert float(res["warp_reduction"][0]) > 0.5


def test_phase2_shape_directionality_harvest_and_omnibus_regime():
    from longitx.tl.shape import _decompose_from_means

    t_grid = np.linspace(0.0, 10.0, 21)
    # 5 genes x 2 groups (A, B) x 21 time points
    means = np.zeros((5, 2, len(t_grid)), dtype=np.float64)
    # 0: G_UP (B rises +2 above A)
    means[0, 0] = 4.0
    means[0, 1] = 4.0 + 2.0 * (t_grid / 10.0)
    # 1: G_DOWN (B drops -2 below A)
    means[1, 0] = 6.0
    means[1, 1] = 6.0 - 2.0 * (t_grid / 10.0)
    # 2: G_BI (biphasic: +1.5 at t=2, -1.5 at t=8)
    means[2, 0] = 5.0
    means[2, 1] = 5.0 + 1.5 * np.sin(2.0 * np.pi * t_grid / 10.0)
    # 3: G_OMNI (significant q=0.01, tiny diff 0.05 < amplitude_thresh=0.25)
    means[3, 0] = 5.0
    means[3, 1] = 5.05
    # 4: G_NULL (not significant q=0.80, tiny diff 0.05)
    means[4, 0] = 5.0
    means[4, 1] = 5.05

    qvals = np.array([0.001, 0.001, 0.001, 0.01, 0.80], dtype=np.float64)
    dec = _decompose_from_means(
        means,
        t_grid,
        ["A", "B"],
        qvals,
        amplitude_thresh=0.25,
        qval_thresh=0.05,
        eval_domain="overlap",
        group_time_ranges={"A": [1.0, 9.0], "B": [1.0, 9.0]},
    )

    assert list(dec["direction"]) == ["up", "down", "biphasic", "up", "none"]
    assert dec["regimes"][3] == "omnibus"
    assert dec["regimes"][4] == "null"
    assert dec["max_signed_log2fc"][0] == pytest.approx(1.8, abs=1e-9)
    assert dec["t_max_diff"][0] == pytest.approx(9.0, abs=1e-9)
    assert dec["max_signed_log2fc"][1] == pytest.approx(-1.8, abs=1e-9)
    assert np.isfinite(dec["t_onset"][0]) and 1.0 <= dec["t_onset"][0] <= 3.0
    assert np.isnan(dec["t_onset"][3])
    assert 1.0 <= dec["t_peak_b"][2] <= 3.0
    assert np.isfinite(dec["delta_peak_time"][2])


