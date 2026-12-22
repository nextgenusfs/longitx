"""Expression-pattern clustering and ranked-amplitude profiling for longitudinal trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from ..schema import to_linear_values, validate_adata

_VALID_MODES = ("group", "diff", "joint")
_VALID_RANK_BY = (
    "tpm_amplitude",
    "peak_tpm",
    "mean_tpm",
    "dynamic_range",
    "fold_change",
    "corr_to_centroid",
    "stability",
    "temporal_cv",
)


@dataclass
class ClusterResult:
    """Result of longitudinal expression-pattern clustering and within-cluster ranking."""

    assignments: pd.DataFrame
    summary: pd.DataFrame
    centroids: pd.DataFrame
    time_grid: np.ndarray
    mode: str
    group: str | None
    rank_by: str
    curves_raw: np.ndarray  # (n_assigned_genes, T_curve) aligned to assignments rows
    curves_z: np.ndarray  # (n_assigned_genes, T_curve) z-scored curves aligned to assignments rows
    transform: str = "log2"
    prior: float = 1.0
    curves_se: np.ndarray | None = None
    expression_unit: str = "tpm"
    has_true_tpm: bool = True
    tpm_scale: np.ndarray | None = None


def _kmeans_pp_deterministic(
    z_mat: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    max_iter: int = 30,
    n_init: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic k-means++ with Lloyd updates on row-standardized curves."""
    n, _t = z_mat.shape
    k = max(1, min(int(k), n))
    best_labels = np.zeros(n, dtype=np.int64)
    best_centers = np.zeros((k, z_mat.shape[1]), dtype=np.float64)
    best_inertia = float("inf")

    for _ in range(n_init):
        centers = np.empty((k, z_mat.shape[1]), dtype=np.float64)
        first = int(rng.integers(0, n))
        centers[0] = z_mat[first]
        d2 = np.sum((z_mat - centers[0]) ** 2, axis=1)
        for c in range(1, k):
            total = float(np.sum(d2))
            if total <= 1e-12:
                idx = int(rng.integers(0, n))
            else:
                probs = d2 / total
                idx = int(rng.choice(n, p=probs))
            centers[c] = z_mat[idx]
            new_d2 = np.sum((z_mat - centers[c]) ** 2, axis=1)
            d2 = np.minimum(d2, new_d2)

        labels = np.zeros(n, dtype=np.int64)
        for _it in range(max_iter):
            # Pairwise squared Euclidean distances: ||x||^2 + ||c||^2 - 2 x.c
            x2 = np.sum(z_mat * z_mat, axis=1, keepdims=True)
            c2 = np.sum(centers * centers, axis=1, keepdims=True).T
            dists = np.maximum(x2 + c2 - 2.0 * (z_mat @ centers.T), 0.0)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = np.mean(z_mat[mask], axis=0)
                else:
                    # Re-seed empty cluster at farthest point
                    min_d = np.min(dists, axis=1)
                    centers[c] = z_mat[int(np.argmax(min_d))]

        x2 = np.sum(z_mat * z_mat, axis=1, keepdims=True)
        c2 = np.sum(centers * centers, axis=1, keepdims=True).T
        final_d = np.maximum(x2 + c2 - 2.0 * (z_mat @ centers.T), 0.0)
        inertia = float(np.sum(final_d[np.arange(n), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers, best_inertia


def _choose_k_auto(z_mat: np.ndarray, seed: int) -> int:
    """Pick cluster count K using Calinski-Harabasz score over a practical range."""
    n = z_mat.shape[0]
    if n < 6:
        return max(1, min(2, n))
    k_max = min(8, max(3, n // 8))
    if k_max <= 3:
        return min(3, n)

    grand_mean = np.mean(z_mat, axis=0)
    tss = float(np.sum((z_mat - grand_mean) ** 2))
    if tss <= 1e-12:
        return 2

    best_k = 4 if k_max >= 4 else 3
    best_score = -1.0
    for k in range(3, k_max + 1):
        rng = np.random.default_rng(seed + k * 97)
        labels, centers, wss = _kmeans_pp_deterministic(z_mat, k, rng, n_init=2, max_iter=25)
        counts = np.bincount(labels, minlength=k)
        if np.any(counts == 0):
            continue
        bss = max(tss - wss, 0.0)
        denom = (wss / max(n - k, 1))
        ch = (bss / (k - 1)) / max(denom, 1e-12)
        if ch > best_score:
            best_score = ch
            best_k = k
    return int(best_k)


def _label_cluster_shape(centroid: np.ndarray, t_len: int) -> str:
    """Assign a concise, human-readable temporal pattern label to a cluster centroid."""
    if t_len < 3:
        return "pattern"
    pk = int(np.argmax(centroid))
    tr = int(np.argmin(centroid))
    pk_frac = pk / max(t_len - 1, 1)
    tr_frac = tr / max(t_len - 1, 1)
    delta = float(centroid[-1] - centroid[0])

    # Internal peak (bell / transient pulse)
    if 0.15 < pk_frac < 0.85 and centroid[pk] >= max(centroid[0], centroid[-1]) + 0.35:
        if pk_frac < 0.42:
            return "early_peak"
        if pk_frac > 0.62:
            return "late_peak"
        return "mid_peak"

    # Internal valley (transient dip / repression pulse)
    if 0.15 < tr_frac < 0.85 and centroid[tr] <= min(centroid[0], centroid[-1]) - 0.35:
        if tr_frac < 0.42:
            return "early_valley"
        if tr_frac > 0.62:
            return "late_valley"
        return "mid_valley"

    # Monotonic rise / fall
    if delta > 0.4:
        mid_frac = float(np.mean(centroid[t_len // 3 : (2 * t_len) // 3]) - centroid[0]) / max(delta, 1e-6)
        return "early_rising" if mid_frac > 0.6 else "late_rising"
    if delta < -0.4:
        mid_frac = float(centroid[0] - np.mean(centroid[t_len // 3 : (2 * t_len) // 3])) / max(-delta, 1e-6)
        return "early_falling" if mid_frac > 0.6 else "late_falling"

    return "cyclic"


def _row_corr_to_center(z_mat: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation of each row with its assigned centroid."""
    if z_mat.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    c_rows = centers[labels]
    a0 = z_mat - np.mean(z_mat, axis=1, keepdims=True)
    b0 = c_rows - np.mean(c_rows, axis=1, keepdims=True)
    num = np.sum(a0 * b0, axis=1)
    den = np.linalg.norm(a0, axis=1) * np.linalg.norm(b0, axis=1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def _compute_t_half_max(curves: np.ndarray, t_vals: np.ndarray) -> np.ndarray:
    """Linearly interpolate the first crossing of 0.5*(peak+trough) between peak and trough."""
    n_g, t_len = curves.shape
    out = np.full(n_g, np.nan, dtype=np.float64)
    if t_len < 2:
        return out
    for i in range(n_g):
        row = curves[i]
        if not np.all(np.isfinite(row)):
            continue
        idx_pk = int(np.argmax(row))
        idx_tr = int(np.argmin(row))
        pk = float(row[idx_pk])
        tr = float(row[idx_tr])
        if pk - tr <= 1e-9 or idx_pk == idx_tr:
            continue
        mid = 0.5 * (pk + tr)
        if idx_tr < idx_pk:
            # Rising branch: trough -> peak
            for j in range(idx_tr, idx_pk):
                v0, v1 = float(row[j]), float(row[j + 1])
                if v0 <= mid <= v1:
                    denom = v1 - v0
                    frac = (mid - v0) / denom if abs(denom) > 1e-12 else 0.0
                    out[i] = float(t_vals[j]) + frac * (float(t_vals[j + 1]) - float(t_vals[j]))
                    break
        else:
            # Falling branch: peak -> trough
            for j in range(idx_pk, idx_tr):
                v0, v1 = float(row[j]), float(row[j + 1])
                if v0 >= mid >= v1:
                    denom = v0 - v1
                    frac = (v0 - mid) / denom if abs(denom) > 1e-12 else 0.0
                    out[i] = float(t_vals[j]) + frac * (float(t_vals[j + 1]) - float(t_vals[j]))
                    break
    return out


def _compute_replicate_cv(
    adata_ref: ad.AnnData,
    gene_indices: np.ndarray,
    *,
    group_col: str,
    time_col: str,
    selected_group: str | None,
    transform_mode: str,
    prior: float,
    tpm_scale: np.ndarray | None,
) -> np.ndarray:
    """Compute median per-(group, time) replicate CV in linear scale for ``gene_indices``."""
    n_sel = len(gene_indices)
    out = np.full(n_sel, np.nan, dtype=np.float64)
    if n_sel == 0 or group_col not in adata_ref.obs.columns or time_col not in adata_ref.obs.columns:
        return out
    obs_g = adata_ref.obs[group_col].astype(str).to_numpy()
    obs_t = adata_ref.obs[time_col].to_numpy(dtype=np.float64)
    if selected_group is not None and selected_group != "mean":
        sample_mask = obs_g == str(selected_group)
    else:
        sample_mask = np.ones(len(obs_g), dtype=bool)
    if int(np.sum(sample_mask)) < 2:
        return out

    obs_g_s = obs_g[sample_mask]
    obs_t_s = obs_t[sample_mask]
    # Build replicate cell groups with >= 2 samples
    cell_indices: list[np.ndarray] = []
    keys_df = pd.DataFrame({"g": obs_g_s, "t": np.round(obs_t_s, 9)})
    for _, grp_idx in keys_df.groupby(["g", "t"], sort=False).groups.items():
        arr_i = np.asarray(grp_idx, dtype=np.intp)
        if arr_i.size >= 2:
            cell_indices.append(arr_i)
    if not cell_indices:
        return out

    x_sub = adata_ref.X[sample_mask][:, gene_indices]
    if hasattr(x_sub, "toarray"):
        x_sub = x_sub.toarray()
    x_sub = np.asarray(x_sub, dtype=np.float64)
    sc_sub = tpm_scale[gene_indices] if tpm_scale is not None else None
    lin_sub = to_linear_values(
        x_sub.T, transform=transform_mode, prior=prior, tpm_scale=sc_sub
    ).T  # (n_samples, n_sel)

    cvs = np.full((len(cell_indices), n_sel), np.nan, dtype=np.float64)
    for ci, idxs in enumerate(cell_indices):
        blk = lin_sub[idxs]
        mu = np.nanmean(blk, axis=0)
        sd = np.nanstd(blk, axis=0, ddof=1)
        valid = np.isfinite(mu) & np.isfinite(sd) & (mu > 1e-9)
        cvs[ci, valid] = sd[valid] / mu[valid]
    with np.errstate(all="ignore"):
        out = np.nanmedian(cvs, axis=0)
    return np.asarray(out, dtype=np.float64)


def cluster_trajectories(
    obj: ad.AnnData | Any,
    *,
    contrast: str | None = None,
    mode: str = "group",
    group: str | None = None,
    n_clusters: int | str = "auto",
    min_dynamic_range: float = 0.5,
    include_constitutive: bool = True,
    max_qval: float | None = None,
    min_peak_tpm: float | None = None,
    min_corr: float | None = None,
    rank_by: str = "tpm_amplitude",
    eval_domain: str = "observed",
    seed: int = 42,
    inplace: bool = True,
) -> ClusterResult:
    """Profile longitudinal gene trajectories into shape clusters ranked by expression amplitude.

    Designed for both co-expression module discovery and promoter/candidate selection:
    genes sharing the same temporal expression pattern are grouped together, then ranked
    within each cluster by linear TPM amplitude, peak TPM, mean TPM, fold change, stability,
    temporal CV, or shape correlation to the cluster centroid.

    Works on both fitted ``AnnData`` objects and lightweight ``LongitxResult`` bundles
    (even when ``expression.h5ad`` is not loaded).
    """
    from ..results import LongitxResult

    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got '{mode}'")
    if rank_by not in _VALID_RANK_BY:
        raise ValueError(f"rank_by must be one of {_VALID_RANK_BY}, got '{rank_by}'")
    if eval_domain not in ("observed", "full"):
        raise ValueError(f"eval_domain must be 'observed' or 'full', got '{eval_domain}'")

    var_ann: pd.DataFrame | None = None
    adata_ref: ad.AnnData | None = None
    tpm_scale_all: np.ndarray | None = None
    is_adata = isinstance(obj, ad.AnnData)
    if isinstance(obj, LongitxResult):
        cname = obj._default_contrast_name(contrast)
        cr = obj.contrasts[cname]
        traj = cr.trajectories
        meta = cr.meta
        stats_df = cr.stats
        genes = np.array(traj.genes, dtype=object)
        groups = list(traj.groups)
        t_grid = np.asarray(traj.time_grid, dtype=np.float64)
        means_3d = np.asarray(traj.means, dtype=np.float64)
        se_3d = np.asarray(traj.se, dtype=np.float64) if traj.se is not None else None
        diff_2d = np.asarray(traj.diff_curve, dtype=np.float64)
        var_ann = obj.var_annotations
        adata_ref = obj.adata
        if adata_ref is not None and "ltx_tpm_scale" in adata_ref.var.columns:
            tpm_scale_all = adata_ref.var["ltx_tpm_scale"].reindex(traj.genes).to_numpy(dtype=np.float64)
        if var_ann is None and adata_ref is not None:
            non_ltx = [c for c in adata_ref.var.columns if not str(c).startswith("ltx_")]
            if non_ltx:
                var_ann = adata_ref.var[non_ltx]
    else:
        meta0 = obj.uns.get("longitx", {})
        validate_adata(
            obj,
            time_col=str(meta0.get("time_col", "time")),
            group_col=str(meta0.get("group_col", "group")),
            subject_col=str(meta0.get("subject_col", "subject_id")),
            require_results=True,
            strict_contiguous=False,
        )
        meta = obj.uns["longitx"]
        stats_df = obj.var
        adata_ref = obj
        genes = np.array([str(g) for g in obj.var_names], dtype=object)
        groups = list(meta["groups"])
        t_grid = np.asarray(meta["eval_time_grid"], dtype=np.float64)
        gm = np.asarray(obj.varm["ltx_group_means"], dtype=np.float64)
        means_3d = gm.reshape(len(genes), len(groups), len(t_grid))
        se_3d = (
            np.asarray(obj.varm["ltx_group_se"], dtype=np.float64).reshape(
                len(genes), len(groups), len(t_grid)
            )
            if "ltx_group_se" in obj.varm
            else None
        )
        diff_2d = np.asarray(obj.varm["ltx_diff_curve"], dtype=np.float64)
        if "ltx_tpm_scale" in obj.var.columns:
            tpm_scale_all = obj.var["ltx_tpm_scale"].to_numpy(dtype=np.float64)
        non_ltx = [c for c in obj.var.columns if not str(c).startswith("ltx_")]
        if non_ltx:
            var_ann = obj.var[non_ltx]

    transform_mode = str(meta.get("transform", "log2"))
    prior = float(meta.get("prior", 1.0))
    expression_unit = str(meta.get("expression_unit", "tpm"))
    has_true_tpm = bool(expression_unit == "tpm" or tpm_scale_all is not None)
    gtr = meta.get("group_time_ranges")
    ov_range_meta = meta.get("dtw_overlap_range")

    def _observed_mask_for(grp_sel: str | None) -> np.ndarray:
        full_m = np.ones(len(t_grid), dtype=bool)
        if eval_domain != "observed" or len(t_grid) < 4:
            return full_m
        lo: float | None = None
        hi: float | None = None
        if grp_sel is not None and grp_sel != "mean" and isinstance(gtr, dict) and grp_sel in gtr:
            lo, hi = float(gtr[grp_sel][0]), float(gtr[grp_sel][1])
        elif isinstance(gtr, dict) and all(g in gtr for g in groups) and len(groups) >= 2:
            lo = max(float(gtr[g][0]) for g in groups)
            hi = min(float(gtr[g][1]) for g in groups)
        elif isinstance(ov_range_meta, (list, tuple)) and len(ov_range_meta) == 2:
            lo, hi = float(ov_range_meta[0]), float(ov_range_meta[1])
        if lo is not None and hi is not None and hi >= lo:
            cand = (t_grid >= lo - 1e-9) & (t_grid <= hi + 1e-9)
            if int(np.sum(cand)) >= 4:
                return cand
        return full_m

    selected_group: str | None = None
    se_all: np.ndarray | None = None
    if mode == "group":
        if group is not None:
            if str(group) not in groups:
                raise ValueError(f"group '{group}' not in fitted groups {groups}")
            selected_group = str(group)
            t_mask = _observed_mask_for(selected_group)
            gi_sel = groups.index(selected_group)
            curves_all = means_3d[:, gi_sel, :][:, t_mask]
            if se_3d is not None:
                se_all = se_3d[:, gi_sel, :][:, t_mask]
        elif len(groups) == 1:
            selected_group = groups[0]
            t_mask = _observed_mask_for(selected_group)
            curves_all = means_3d[:, 0, :][:, t_mask]
            if se_3d is not None:
                se_all = se_3d[:, 0, :][:, t_mask]
        else:
            selected_group = "mean"
            t_mask = _observed_mask_for("mean")
            curves_all = np.mean(means_3d[:, :, t_mask], axis=1)
            if se_3d is not None:
                with np.errstate(invalid="ignore"):
                    se_all = np.sqrt(np.mean(se_3d[:, :, t_mask] ** 2, axis=1) / max(len(groups), 1))
        eval_t = t_grid[t_mask]
    elif mode == "diff":
        if len(groups) < 2:
            selected_group = groups[0]
        t_mask = _observed_mask_for("mean")
        curves_all = diff_2d[:, t_mask]
        if se_3d is not None and len(groups) >= 2:
            ga = str(meta.get("dtw_group_a", meta.get("diff_group_a", groups[0])))
            gb = str(meta.get("dtw_group_b", meta.get("diff_group_b", groups[1])))
            ia = groups.index(ga) if ga in groups else 0
            ib = groups.index(gb) if gb in groups else 1
            se_all = np.sqrt(se_3d[:, ia, :][:, t_mask] ** 2 + se_3d[:, ib, :][:, t_mask] ** 2)
        eval_t = t_grid[t_mask]
    else:
        if len(groups) < 2:
            raise ValueError("mode='joint' requires >= 2 groups")
        t_mask = np.ones(len(t_grid), dtype=bool)
        curves_all = np.hstack([means_3d[:, i, :] for i in range(len(groups))])
        if se_3d is not None:
            se_all = np.hstack([se_3d[:, i, :] for i in range(len(groups))])
        eval_t = np.tile(t_grid, len(groups))

    n_genes = len(genes)
    finite_mask = np.all(np.isfinite(curves_all), axis=1)
    if max_qval is not None and "ltx_qval" in stats_df.columns:
        qv = stats_df["ltx_qval"].to_numpy(dtype=np.float64)
        finite_mask &= np.isfinite(qv) & (qv <= float(max_qval))

    def _to_tpm(arr: np.ndarray, scale_sub: np.ndarray | None = None) -> np.ndarray:
        if mode == "diff":
            return np.full_like(arr, np.nan, dtype=np.float64)
        return to_linear_values(arr, transform=transform_mode, prior=prior, tpm_scale=scale_sub)

    peak_log2 = np.full(n_genes, np.nan, dtype=np.float64)
    min_log2 = np.full(n_genes, np.nan, dtype=np.float64)
    mean_log2 = np.full(n_genes, np.nan, dtype=np.float64)
    dyn_range = np.full(n_genes, np.nan, dtype=np.float64)
    peak_tpm = np.full(n_genes, np.nan, dtype=np.float64)
    min_tpm = np.full(n_genes, np.nan, dtype=np.float64)
    mean_tpm = np.full(n_genes, np.nan, dtype=np.float64)
    tpm_amp = np.full(n_genes, np.nan, dtype=np.float64)
    peak_time = np.full(n_genes, np.nan, dtype=np.float64)
    trough_time = np.full(n_genes, np.nan, dtype=np.float64)
    t_half_max = np.full(n_genes, np.nan, dtype=np.float64)
    mean_se = np.full(n_genes, np.nan, dtype=np.float64)
    temporal_cv = np.full(n_genes, np.nan, dtype=np.float64)
    cross_group_range_log2 = np.full(n_genes, np.nan, dtype=np.float64)
    replicate_cv = np.full(n_genes, np.nan, dtype=np.float64)

    if np.any(finite_mask):
        cf = curves_all[finite_mask]
        pk = np.max(cf, axis=1)
        mn = np.min(cf, axis=1)
        peak_log2[finite_mask] = pk
        min_log2[finite_mask] = mn
        mean_log2[finite_mask] = np.mean(cf, axis=1)
        dyn_range[finite_mask] = pk - mn
        peak_time[finite_mask] = eval_t[np.argmax(cf, axis=1)]
        trough_time[finite_mask] = eval_t[np.argmin(cf, axis=1)]

        if mode != "joint":
            t_half_max[finite_mask] = _compute_t_half_max(cf, eval_t)

        if se_all is not None:
            se_f = se_all[finite_mask]
            with np.errstate(all="ignore"):
                mean_se[finite_mask] = np.nanmean(se_f, axis=1)

        if len(groups) >= 2:
            m_ov = means_3d[finite_mask][:, :, t_mask]
            with np.errstate(all="ignore"):
                xg = np.nanmax(m_ov, axis=1) - np.nanmin(m_ov, axis=1)
                cross_group_range_log2[finite_mask] = np.nanmax(xg, axis=1)

        if mode != "diff":
            sc_f = tpm_scale_all[finite_mask] if tpm_scale_all is not None else None
            cf_tpm = _to_tpm(cf, sc_f)
            pt = np.max(cf_tpm, axis=1)
            mt = np.min(cf_tpm, axis=1)
            mu_t = np.mean(cf_tpm, axis=1)
            sd_t = np.std(cf_tpm, axis=1)
            peak_tpm[finite_mask] = pt
            min_tpm[finite_mask] = mt
            mean_tpm[finite_mask] = mu_t
            tpm_amp[finite_mask] = pt - mt
            temporal_cv[finite_mask] = np.where(mu_t > 1e-9, sd_t / np.maximum(mu_t, 1e-9), np.nan)

    if min_peak_tpm is not None and mode != "diff":
        finite_mask &= np.isfinite(peak_tpm) & (peak_tpm >= float(min_peak_tpm))

    if mode != "diff":
        fold_change = np.where(np.isfinite(dyn_range), np.power(2.0, np.clip(dyn_range, 0.0, 50.0)), np.nan)
    else:
        fold_change = np.full(n_genes, np.nan, dtype=np.float64)

    # Compute replicate CV on remaining finite genes when expression matrix is available
    if adata_ref is not None and mode != "diff" and np.any(finite_mask):
        f_indices = np.flatnonzero(finite_mask)
        replicate_cv[f_indices] = _compute_replicate_cv(
            adata_ref,
            f_indices,
            group_col=str(meta.get("group_col", "group")),
            time_col=str(meta.get("time_col", "time")),
            selected_group=selected_group if mode == "group" else None,
            transform_mode=transform_mode,
            prior=prior,
            tpm_scale=tpm_scale_all,
        )

    rep_cv_term = np.where(np.isfinite(replicate_cv), replicate_cv, 0.0)
    xg_term = np.where(np.isfinite(cross_group_range_log2), cross_group_range_log2, 0.0)
    stability_score = np.where(
        np.isfinite(temporal_cv),
        1.0 / (1.0 + temporal_cv + 0.5 * rep_cv_term + 0.25 * xg_term),
        np.nan,
    )

    use_constit = bool(include_constitutive) and (mode == "group")
    if use_constit:
        constit_mask = finite_mask & (dyn_range < float(min_dynamic_range))
        dyn_mask = finite_mask & (dyn_range >= float(min_dynamic_range))
    else:
        constit_mask = np.zeros(n_genes, dtype=bool)
        dyn_mask = finite_mask & (dyn_range > 1e-6)

    dyn_idx = np.flatnonzero(dyn_mask)
    constit_idx = np.flatnonzero(constit_mask)

    # Row-standardize dynamic curves
    z_all = np.full_like(curves_all, np.nan, dtype=np.float64)
    if len(dyn_idx) > 0:
        dc = curves_all[dyn_idx]
        d_mean = np.mean(dc, axis=1, keepdims=True)
        d_std = np.std(dc, axis=1, keepdims=True)
        d_std = np.where(d_std > 1e-12, d_std, 1.0)
        z_all[dyn_idx] = (dc - d_mean) / d_std

    if len(constit_idx) > 0:
        cc = curves_all[constit_idx]
        c_mean = np.mean(cc, axis=1, keepdims=True)
        # Keep constitutive curves as mean-centered log2 deviations (bounded within ±min_dynamic_range/2)
        # rather than dividing by near-zero std, so they visually appear flat on the same ±2.5 axis.
        z_all[constit_idx] = cc - c_mean

    # Cluster dynamic genes
    dyn_cluster_ids = np.full(len(dyn_idx), "", dtype=object)
    dyn_cluster_labels = np.full(len(dyn_idx), "", dtype=object)
    dyn_corrs = np.full(len(dyn_idx), np.nan, dtype=np.float64)
    centroids_rows: list[dict[str, Any]] = []
    cluster_order: list[str] = []

    if len(dyn_idx) >= 2:
        z_dyn = z_all[dyn_idx]
        k = _choose_k_auto(z_dyn, int(seed)) if n_clusters == "auto" else int(n_clusters)
        k = max(1, min(k, len(dyn_idx)))
        rng = np.random.default_rng(int(seed))
        raw_labels, raw_centers, _inertia = _kmeans_pp_deterministic(z_dyn, k, rng)
        raw_corrs = _row_corr_to_center(z_dyn, raw_centers, raw_labels)

        # Order clusters chronologically by centroid peak time
        c_peak_idx = np.argmax(raw_centers, axis=1)
        order = np.argsort(c_peak_idx, kind="stable")
        shape_counts: dict[str, int] = {}

        for new_i, old_i in enumerate(order):
            cid = f"C{new_i + 1}"
            center = raw_centers[old_i]
            base_lbl = _label_cluster_shape(center, len(center)) if mode != "joint" else "joint_pattern"
            shape_counts[base_lbl] = shape_counts.get(base_lbl, 0) + 1
            suffix = f"_{shape_counts[base_lbl]}" if shape_counts[base_lbl] > 1 else ""
            clabel = f"{cid}_{base_lbl}{suffix}"
            mask = raw_labels == old_i
            dyn_cluster_ids[mask] = cid
            dyn_cluster_labels[mask] = clabel
            dyn_corrs[mask] = raw_corrs[mask]
            cluster_order.append(cid)
            row_c: dict[str, Any] = {"cluster_id": cid, "cluster_label": clabel}
            for ti, tv in enumerate(eval_t):
                row_c[f"t_{ti}"] = float(center[ti])
            centroids_rows.append(row_c)
    elif len(dyn_idx) == 1:
        dyn_cluster_ids[:] = "C1"
        dyn_cluster_labels[:] = "C1_pattern"
        dyn_corrs[:] = 1.0
        cluster_order.append("C1")
        row_c = {"cluster_id": "C1", "cluster_label": "C1_pattern"}
        for ti, tv in enumerate(eval_t):
            row_c[f"t_{ti}"] = float(z_all[dyn_idx[0], ti])
        centroids_rows.append(row_c)

    if len(constit_idx) > 0:
        cluster_order.insert(0, "C0")
        row_c = {"cluster_id": "C0", "cluster_label": "constitutive"}
        c_cent = np.mean(z_all[constit_idx], axis=0)
        for ti in range(len(eval_t)):
            row_c[f"t_{ti}"] = float(c_cent[ti])
        centroids_rows.insert(0, row_c)

    # Resolve all non-ltx annotation columns (prioritizing symbol, alias, biotype, product)
    sym_col = None
    ann_cols_ordered: list[str] = []
    ann_aligned = None
    if var_ann is not None and not var_ann.empty:
        ann_aligned = var_ann.copy()
        ann_aligned.index = ann_aligned.index.astype(str)
        ann_aligned = ann_aligned[~ann_aligned.index.duplicated(keep="first")]
        sym_col = next((c for c in ("symbol", "gene_name", "gene_symbol") if c in ann_aligned.columns), None)
        priority = ["symbol", "gene_name", "gene_symbol", "alias", "aliases", "Alias", "biotype", "gene_biotype", "product", "description"]
        seen_c: set[str] = set()
        for c in priority + [str(x) for x in ann_aligned.columns]:
            if c in ann_aligned.columns and c not in seen_c and not str(c).startswith("ltx_"):
                seen_c.add(c)
                ann_cols_ordered.append(c)

    q_arr = stats_df["ltx_qval"].to_numpy(dtype=np.float64) if "ltx_qval" in stats_df.columns else None
    reg_arr = stats_df["ltx_regime"].astype(str).to_numpy() if "ltx_regime" in stats_df.columns else None

    def _build_rows(indices: np.ndarray, cids: np.ndarray, clbls: np.ndarray, corrs: np.ndarray) -> list[dict[str, Any]]:
        ann_cols_data: dict[str, list[str]] = {}
        if ann_aligned is not None and ann_cols_ordered:
            req_idx = pd.Index([str(genes[gi]) for gi in indices], dtype=str)
            ann_re = ann_aligned.reindex(req_idx)
            for ac in ann_cols_ordered:
                vals = ann_re[ac].to_numpy()
                ann_cols_data[ac] = [str(v) if pd.notna(v) else "" for v in vals]
        else:
            empty_col = [""] * len(indices)
            for ac in ann_cols_ordered:
                ann_cols_data[ac] = empty_col

        out_rows: list[dict[str, Any]] = []
        for pos, gi in enumerate(indices):
            gname = str(genes[gi])
            rec: dict[str, Any] = {
                "gene": gname,
                "cluster_id": str(cids[pos]),
                "cluster_label": str(clbls[pos]),
                "corr_to_centroid": float(corrs[pos]) if np.isfinite(corrs[pos]) else np.nan,
                "dynamic_range_log2": float(dyn_range[gi]),
                "fold_change": float(fold_change[gi]),
                "peak_time": float(peak_time[gi]),
                "trough_time": float(trough_time[gi]),
                "t_half_max": float(t_half_max[gi]),
                "peak_expr_log2": float(peak_log2[gi]),
                "min_expr_log2": float(min_log2[gi]),
                "mean_expr_log2": float(mean_log2[gi]),
                "peak_tpm": float(peak_tpm[gi]),
                "min_tpm": float(min_tpm[gi]),
                "mean_tpm": float(mean_tpm[gi]),
                "tpm_amplitude": float(tpm_amp[gi]),
                "mean_se": float(mean_se[gi]),
                "temporal_cv": float(temporal_cv[gi]),
                "cross_group_range_log2": float(cross_group_range_log2[gi]),
                "replicate_cv": float(replicate_cv[gi]),
                "stability_score": float(stability_score[gi]),
                "constitutive_tier": "",
            }
            for ac in ann_cols_ordered:
                rec[ac] = ann_cols_data[ac][pos]
            if q_arr is not None:
                rec["ltx_qval"] = float(q_arr[gi])
            if reg_arr is not None:
                rec["ltx_regime"] = str(reg_arr[gi])
            out_rows.append(rec)
        return out_rows

    all_rows: list[dict[str, Any]] = []
    all_raw_list: list[np.ndarray] = []
    all_z_list: list[np.ndarray] = []
    all_se_list: list[np.ndarray] = []
    all_scale_list: list[np.ndarray] = []

    if len(constit_idx) > 0:
        c_ids = np.full(len(constit_idx), "C0", dtype=object)
        c_lbls = np.full(len(constit_idx), "constitutive", dtype=object)
        c_corrs = np.full(len(constit_idx), np.nan, dtype=np.float64)
        all_rows.extend(_build_rows(constit_idx, c_ids, c_lbls, c_corrs))
        all_raw_list.append(curves_all[constit_idx])
        all_z_list.append(z_all[constit_idx])
        if se_all is not None:
            all_se_list.append(se_all[constit_idx])
        if tpm_scale_all is not None:
            all_scale_list.append(tpm_scale_all[constit_idx])

    if len(dyn_idx) > 0:
        all_rows.extend(_build_rows(dyn_idx, dyn_cluster_ids, dyn_cluster_labels, dyn_corrs))
        all_raw_list.append(curves_all[dyn_idx])
        all_z_list.append(z_all[dyn_idx])
        if se_all is not None:
            all_se_list.append(se_all[dyn_idx])
        if tpm_scale_all is not None:
            all_scale_list.append(tpm_scale_all[dyn_idx])

    if not all_rows:
        empty_df = pd.DataFrame(
            columns=[
                "gene", "cluster_id", "cluster_label", "rank_in_cluster",
                "corr_to_centroid", "dynamic_range_log2", "fold_change",
                "peak_time", "trough_time", "t_half_max",
                "peak_expr_log2", "min_expr_log2", "mean_expr_log2",
                "peak_tpm", "min_tpm", "mean_tpm", "tpm_amplitude",
                "mean_se", "temporal_cv", "cross_group_range_log2",
                "replicate_cv", "stability_score", "constitutive_tier",
            ]
        )
        return ClusterResult(
            assignments=empty_df,
            summary=pd.DataFrame(),
            centroids=pd.DataFrame(),
            time_grid=eval_t,
            mode=mode,
            group=selected_group,
            rank_by=rank_by,
            curves_raw=np.empty((0, len(eval_t)), dtype=np.float64),
            curves_z=np.empty((0, len(eval_t)), dtype=np.float64),
            transform=transform_mode,
            prior=prior,
            curves_se=np.empty((0, len(eval_t)), dtype=np.float64) if se_all is not None else None,
            expression_unit=expression_unit,
            has_true_tpm=has_true_tpm,
            tpm_scale=np.empty(0, dtype=np.float64) if tpm_scale_all is not None else None,
        )

    assign_df = pd.DataFrame(all_rows)
    curves_raw_kept = np.vstack(all_raw_list)
    curves_z_kept = np.vstack(all_z_list)
    curves_se_kept = np.vstack(all_se_list) if all_se_list else None
    scale_kept = np.concatenate(all_scale_list) if all_scale_list else None

    # Optional correlation filter (only applied to dynamic clusters, never constitutive)
    if min_corr is not None:
        keep_mask = (
            (assign_df["cluster_id"] == "C0")
            | (assign_df["corr_to_centroid"].to_numpy(dtype=np.float64) >= float(min_corr))
        ).to_numpy()
        assign_df = assign_df.loc[keep_mask].copy()
        curves_raw_kept = curves_raw_kept[keep_mask]
        curves_z_kept = curves_z_kept[keep_mask]
        if curves_se_kept is not None:
            curves_se_kept = curves_se_kept[keep_mask]
        if scale_kept is not None:
            scale_kept = scale_kept[keep_mask]

    # Assign constitutive expression tertiles (low / medium / high) inside C0 when n >= 3
    c0_mask = (assign_df["cluster_id"] == "C0").to_numpy()
    if int(np.sum(c0_mask)) >= 3:
        c0_vals = assign_df.loc[c0_mask, "mean_tpm"].to_numpy(dtype=np.float64)
        if not np.any(np.isfinite(c0_vals)):
            c0_vals = assign_df.loc[c0_mask, "mean_expr_log2"].to_numpy(dtype=np.float64)
        q33, q67 = np.nanpercentile(c0_vals, [100.0 / 3.0, 200.0 / 3.0])
        tiers = np.full(len(c0_vals), "medium", dtype=object)
        tiers[np.isfinite(c0_vals) & (c0_vals <= q33)] = "low"
        tiers[np.isfinite(c0_vals) & (c0_vals >= q67)] = "high"
        tiers[~np.isfinite(c0_vals)] = ""
        assign_df.loc[c0_mask, "constitutive_tier"] = tiers

    # Map rank_by column (constitutive cluster supports stability/temporal_cv directly,
    # otherwise defaults to mean_tpm for amplitude/range/fc/corr metrics).
    rank_col_map = {
        "dynamic_range": "dynamic_range_log2",
        "stability": "stability_score",
        "temporal_cv": "temporal_cv",
    }
    rank_col = rank_col_map.get(rank_by, rank_by)
    if mode == "diff" and rank_col in ("tpm_amplitude", "peak_tpm", "mean_tpm", "fold_change"):
        rank_col = "dynamic_range_log2"
    sort_asc = rank_col == "temporal_cv"
    if rank_by in ("stability", "temporal_cv"):
        constit_rank_col = rank_col
    elif rank_col in ("tpm_amplitude", "dynamic_range_log2", "fold_change", "corr_to_centroid"):
        constit_rank_col = "mean_tpm"
    else:
        constit_rank_col = rank_col

    order_map = {cid: i for i, cid in enumerate(cluster_order)}
    assign_df["_c_ord"] = assign_df["cluster_id"].map(lambda c: order_map.get(c, 999))
    assign_df["_rank_val"] = np.where(
        assign_df["cluster_id"] == "C0",
        assign_df[constit_rank_col].to_numpy(dtype=np.float64),
        assign_df[rank_col].to_numpy(dtype=np.float64),
    )
    assign_df["_orig_pos"] = np.arange(len(assign_df), dtype=int)
    assign_df = assign_df.sort_values(
        ["_c_ord", "_rank_val", "gene"],
        ascending=[True, sort_asc, True],
        na_position="last",
    ).reset_index(drop=True)
    orig_perm = assign_df["_orig_pos"].to_numpy(dtype=int)
    curves_raw_kept = curves_raw_kept[orig_perm]
    curves_z_kept = curves_z_kept[orig_perm]
    if curves_se_kept is not None:
        curves_se_kept = curves_se_kept[orig_perm]
    if scale_kept is not None:
        scale_kept = scale_kept[orig_perm]
    assign_df["rank_in_cluster"] = assign_df.groupby("cluster_id", sort=False).cumcount() + 1
    assign_df = assign_df.drop(columns=["_c_ord", "_rank_val", "_orig_pos"])

    # Put key identifier & ranking columns up front
    front = ["gene"] + [c for c in ann_cols_ordered if c in assign_df.columns] + [
        c for c in ("cluster_id", "cluster_label", "rank_in_cluster", "corr_to_centroid") if c in assign_df.columns
    ]
    rest = [c for c in assign_df.columns if c not in front]
    assign_df = assign_df[front + rest]

    # Build per-cluster summary table
    def _safe_nanmedian(vals: np.ndarray) -> float:
        return float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else float("nan")

    def _safe_nanmax(vals: np.ndarray) -> float:
        return float(np.nanmax(vals)) if np.any(np.isfinite(vals)) else float("nan")

    sum_rows: list[dict[str, Any]] = []
    for cid in cluster_order:
        sub = assign_df[assign_df["cluster_id"] == cid]
        if sub.empty:
            continue
        clbl = str(sub["cluster_label"].iloc[0])
        top_names = []
        disp_sym_col = sym_col or "symbol"
        for _, r in sub.head(5).iterrows():
            sym = r.get(disp_sym_col, "")
            top_names.append(str(sym) if sym else str(r["gene"]))
        sum_rows.append(
            {
                "cluster_id": cid,
                "cluster_label": clbl,
                "n_genes": int(len(sub)),
                "peak_time": _safe_nanmedian(sub["peak_time"].to_numpy(dtype=np.float64)),
                "trough_time": _safe_nanmedian(sub["trough_time"].to_numpy(dtype=np.float64)),
                "median_dynamic_range_log2": _safe_nanmedian(sub["dynamic_range_log2"].to_numpy(dtype=np.float64)),
                "median_fold_change": _safe_nanmedian(sub["fold_change"].to_numpy(dtype=np.float64)),
                "median_peak_tpm": _safe_nanmedian(sub["peak_tpm"].to_numpy(dtype=np.float64)),
                "max_peak_tpm": _safe_nanmax(sub["peak_tpm"].to_numpy(dtype=np.float64)),
                "top_genes": ", ".join(top_names),
            }
        )
    summary_df = pd.DataFrame(sum_rows)
    centroids_df = pd.DataFrame(centroids_rows)

    # Optionally persist cluster labels on AnnData.var
    if is_adata and inplace:
        cid_map = dict(zip(assign_df["gene"], assign_df["cluster_id"]))
        clbl_map = dict(zip(assign_df["gene"], assign_df["cluster_label"]))
        obj.var["ltx_cluster"] = pd.Series(
            [cid_map.get(str(g), "unassigned") for g in obj.var_names],
            index=obj.var_names,
            dtype="object",
        )
        obj.var["ltx_cluster_label"] = pd.Series(
            [clbl_map.get(str(g), "unassigned") for g in obj.var_names],
            index=obj.var_names,
            dtype="object",
        )

    return ClusterResult(
        assignments=assign_df,
        summary=summary_df,
        centroids=centroids_df,
        time_grid=eval_t,
        mode=mode,
        group=selected_group,
        rank_by=rank_by,
        curves_raw=curves_raw_kept,
        curves_z=curves_z_kept,
        transform=transform_mode,
        prior=prior,
        curves_se=curves_se_kept,
        expression_unit=expression_unit,
        has_true_tpm=has_true_tpm,
        tpm_scale=scale_kept,
    )
