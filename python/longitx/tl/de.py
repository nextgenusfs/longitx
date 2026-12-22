"""Trajectory DE (REML/EB), subject-block permutation, and dual-contrast workflow."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

from .. import _core
from ..design import build_design_matrix
from ..schema import SCHEMA_VERSION, ensure_contiguous_f64, validate_adata


@dataclass
class DualContrastResult:
    """Side-by-side results for total group effect vs covariate-adjusted effect."""

    total: ad.AnnData
    adjusted: ad.AnnData
    comparison: pd.DataFrame
    covariates: list[str]
    qval_thresh: float = 0.05

    def to_result(
        self,
        *,
        total_name: str = "total",
        adjusted_name: str = "adjusted",
    ):
        """Convert to a multi-contrast ``LongitxResult`` sharing one underlying ``AnnData``."""
        from ..results import LongitxResult

        return LongitxResult.from_dual_contrast(
            self,
            total_name=total_name,
            adjusted_name=adjusted_name,
            qval_thresh=self.qval_thresh,
        )


def _predict_group_curves_and_se(
    coefs: np.ndarray,
    coef_cov: np.ndarray,
    group_pred_x: dict[str, np.ndarray],
    groups: list[str],
    diff_groups: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute fitted group means ``(G_n, G*T)``, pointwise SEs ``(G_n, G*T)``, and diff curve ``(G_n, T)``."""
    curves_map: dict[str, np.ndarray] = {}
    curves_list: list[np.ndarray] = []
    se_list: list[np.ndarray] = []
    for g in groups:
        xg = group_pred_x[g]  # (T, p)
        cg = coefs @ xg.T  # (n_genes, T)
        curves_map[g] = cg
        curves_list.append(cg)
        # Pointwise variance: diag(xg @ cov_g @ xg.T) = sum_{i,j} xg_{t,i} * cov_{g,i,j} * xg_{t,j}
        var_g = np.einsum("ti,gij,tj->gt", xg, coef_cov, xg, optimize=True)
        se_list.append(np.sqrt(np.maximum(var_g, 0.0)))

    group_means = np.ascontiguousarray(np.hstack(curves_list), dtype=np.float64)
    group_se = np.ascontiguousarray(np.hstack(se_list), dtype=np.float64)
    ga, gb = diff_groups
    if ga == gb:
        # Single-group time course: diff curve represents change relative to baseline t0
        diff_curve = np.ascontiguousarray(curves_map[ga] - curves_map[ga][:, :1], dtype=np.float64)
    else:
        diff_curve = np.ascontiguousarray(curves_map[gb] - curves_map[ga], dtype=np.float64)
    return group_means, group_se, diff_curve


def _lowess_grid_fit(
    x: np.ndarray,
    y: np.ndarray,
    grid_x: np.ndarray,
    *,
    frac: float = 0.5,
    n_iter: int = 2,
) -> np.ndarray:
    """Robust local-linear LOWESS curve evaluated on ``grid_x`` (pure NumPy, O(G_grid * N))."""
    n = len(x)
    if n < 5:
        return np.full_like(grid_x, float(np.median(y)), dtype=np.float64)
    k = max(5, min(n, int(math.ceil(frac * n))))
    x_sorted_idx = np.argsort(x)
    xs = x[x_sorted_idx]
    ys = y[x_sorted_idx]
    rob_w = np.ones(n, dtype=np.float64)
    grid_y = np.empty_like(grid_x, dtype=np.float64)

    for it in range(n_iter + 1):
        for gi, x0 in enumerate(grid_x):
            dists = np.abs(xs - x0)
            # Nearest-neighbor bandwidth at x0 (exact LOWESS span definition).
            h = float(np.partition(dists, k - 1)[k - 1])
            if h <= 1e-12:
                grid_y[gi] = float(np.median(ys))
                continue
            u = np.clip(dists / h, 0.0, 1.0)
            tw = (1.0 - u * u * u) ** 3
            w = tw * rob_w
            dx = xs - x0
            s0 = float(np.sum(w))
            s1 = float(np.sum(w * dx))
            s2 = float(np.sum(w * dx * dx))
            t0 = float(np.sum(w * ys))
            t1 = float(np.sum(w * dx * ys))
            det = s0 * s2 - s1 * s1
            if det > 1e-12 * max(s0, 1.0) * max(s2, 1.0):
                grid_y[gi] = (s2 * t0 - s1 * t1) / det
            elif s0 > 0.0:
                grid_y[gi] = t0 / s0
            else:
                grid_y[gi] = float(np.median(ys))
        if it < n_iter:
            fitted = np.interp(xs, grid_x, grid_y)
            resid = ys - fitted
            mad = float(np.median(np.abs(resid)))
            if mad <= 1e-12:
                break
            u_r = np.clip(resid / (6.0 * mad), -1.0, 1.0)
            rob_w = (1.0 - u_r * u_r) ** 2
    return grid_y


def _compute_voom_weights(
    design_x: np.ndarray,
    pass1_res: dict,
    *,
    adata: ad.AnnData | None = None,
    transform: str = "log2",
) -> tuple[np.ndarray, bool]:
    """Compute library-size-aware, robust LOWESS voom precision weights ``(N, G)``.

    Evaluates the fitted mean-variance trend at sample-depth-adjusted expected values
    ``mu_hat + log2_sf`` (matching Law et al. 2014) when sample size factors or
    ``length_scaled_tpm`` library totals are available.
    """
    n_obs = design_x.shape[0]
    coefs = np.asarray(pass1_res["coefs"], dtype=np.float64)
    n_genes = coefs.shape[0]
    gene_means = np.asarray(pass1_res["gene_mean"], dtype=np.float64)
    sigma2_e = np.asarray(pass1_res["sigma2_e"], dtype=np.float64)
    statuses = pass1_res["status"]

    non_low = np.array([s != "low_expr" for s in statuses], dtype=bool)
    valid = non_low & np.isfinite(gene_means) & np.isfinite(sigma2_e) & (sigma2_e > 0.0)
    if int(np.sum(valid)) < 20:
        return np.ones((n_obs, n_genes), dtype=np.float64, order="F"), False

    warn_linear = transform != "log2"
    m_valid = gene_means[valid]
    sqrt_sd = np.power(sigma2_e[valid], 0.25)  # sqrt(sd) = sigma_e^{1/2} = (sigma2_e)^{1/4}
    valid_coefs = np.where(np.isfinite(coefs), coefs, 0.0)
    mu_hat = design_x @ valid_coefs.T  # (N, G)

    if warn_linear:
        m_fit = np.log2(np.maximum(m_valid, 0.0) + 1.0)
        mu_fit = np.log2(np.maximum(mu_hat, 0.0) + 1.0)
    else:
        m_fit = m_valid
        mu_fit = mu_hat

    # Per-sample log2 sequencing depth offset for library-size-aware weighting
    log2_sf = np.zeros(n_obs, dtype=np.float64)
    if adata is not None:
        if "ltx_size_factor" in adata.obs.columns:
            sf = np.asarray(adata.obs["ltx_size_factor"], dtype=np.float64)
            if len(sf) == n_obs and np.all(np.isfinite(sf) & (sf > 0.0)):
                log2_sf = np.log2(sf)
                log2_sf -= float(np.median(log2_sf))
        elif "length_scaled_tpm" in adata.layers:
            raw_lst = np.asarray(adata.layers["length_scaled_tpm"], dtype=np.float64)
            if raw_lst.shape[0] == n_obs:
                lib = np.sum(np.maximum(raw_lst, 0.0), axis=1)
                if np.all(np.isfinite(lib) & (lib > 0.0)) and float(np.max(lib) / np.min(lib)) > 1.01:
                    log2_sf = np.log2(lib / float(np.median(lib)))

    grid_lo = float(np.min(m_fit))
    grid_hi = float(np.max(m_fit))
    if grid_hi <= grid_lo + 1e-9:
        return np.ones((n_obs, n_genes), dtype=np.float64, order="F"), warn_linear

    # Subsample deterministically if > 2000 genes to keep LOWESS fit fast (~10 ms at 10k genes)
    if len(m_fit) > 2000:
        order = np.argsort(m_fit)
        pick = order[np.linspace(0, len(m_fit) - 1, 2000, dtype=int)]
        m_sub = m_fit[pick]
        s_sub = sqrt_sd[pick]
    else:
        m_sub = m_fit
        s_sub = sqrt_sd

    grid_x = np.linspace(grid_lo, grid_hi, 120, dtype=np.float64)
    grid_f = np.maximum(_lowess_grid_fit(m_sub, s_sub, grid_x, frac=0.5, n_iter=2), 1e-2)

    mu_obs = mu_fit + log2_sf[:, None]
    pred_sqrt_sd = np.interp(mu_obs, grid_x, grid_f)
    raw_w = 1.0 / np.maximum(pred_sqrt_sd ** 4, 1e-8)

    w_med = float(np.nanmedian(raw_w[:, valid]))
    if not np.isfinite(w_med) or w_med <= 0.0:
        return np.ones((n_obs, n_genes), dtype=np.float64, order="F"), warn_linear

    scaled = np.clip(raw_w / w_med, 1e-3, 1e3)
    scaled[:, ~non_low] = 1.0
    scaled = np.where(np.isfinite(scaled), scaled, 1.0)
    return np.asfortranarray(scaled, dtype=np.float64), warn_linear


def _check_serial_autocorrelation(
    y_mat: np.ndarray,
    design_x: np.ndarray,
    coefs: np.ndarray,
    subject_ids: np.ndarray,
    times: np.ndarray,
    statuses: list[str],
) -> float:
    """Compute median lag-1 within-subject residual autocorrelation across valid genes."""
    valid_g = np.array([s != "low_expr" for s in statuses], dtype=bool)
    if int(np.sum(valid_g)) < 5:
        return float("nan")
    y_sub = y_mat[:, valid_g]
    c_sub = coefs[valid_g]
    complete = np.all(np.isfinite(y_sub), axis=0) & np.all(np.isfinite(c_sub), axis=1)
    if int(np.sum(complete)) < 5:
        return float("nan")
    resid = y_sub[:, complete] - design_x @ c_sub[complete].T  # (N, G_ok)

    # Demean residuals within each subject and collect consecutive (lag-1) pairs
    num = np.zeros(resid.shape[1], dtype=np.float64)
    den = np.zeros(resid.shape[1], dtype=np.float64)
    n_pairs = 0
    for sid in np.unique(subject_ids):
        idxs = np.flatnonzero(subject_ids == sid)
        if len(idxs) < 4:
            continue
        order = idxs[np.argsort(times[idxs])]
        r_s = resid[order]
        r_s = r_s - np.mean(r_s, axis=0, keepdims=True)
        num += np.sum(r_s[:-1] * r_s[1:], axis=0)
        den += np.sum(r_s * r_s, axis=0)
        n_pairs += len(order) - 1
    if n_pairs < 6:
        return float("nan")
    ok = den > 1e-12
    if not np.any(ok):
        return float("nan")
    r1 = num[ok] / den[ok]
    return float(np.median(r1))


def _check_spline_underfit(
    y_mat: np.ndarray,
    obs: pd.DataFrame,
    design_x: np.ndarray,
    coefs: np.ndarray,
    sigma2_e: np.ndarray,
    statuses: list[str],
    *,
    time_col: str,
    group_col: str,
    n_subjects: int,
    n_groups: int,
) -> bool:
    """Lack-of-fit test comparing spline residuals against within-subject REML sigma2_e."""
    n_obs, _n_genes = y_mat.shape
    p = design_x.shape[1]
    groups = obs[group_col].astype(str).to_numpy()
    times = obs[time_col].to_numpy(dtype=np.float64)
    cell_keys = pd.MultiIndex.from_arrays([groups, times])
    codes, uniques = pd.factorize(cell_keys)
    n_cells = len(uniques)
    df_lof = n_cells - p
    df_pe_within = max(n_obs - p - max(n_subjects - n_groups, 0), 2)
    if (n_obs - n_cells) < 2 or df_lof < 1:
        return False

    valid_g = np.array([s != "low_expr" for s in statuses], dtype=bool)
    if int(np.sum(valid_g)) < 10:
        return False
    y_sub = y_mat[:, valid_g]
    c_sub = coefs[valid_g]
    s2_sub = sigma2_e[valid_g]
    complete = (
        np.all(np.isfinite(y_sub), axis=0)
        & np.all(np.isfinite(c_sub), axis=1)
        & np.isfinite(s2_sub)
    )
    if int(np.sum(complete)) < 10:
        return False
    y_sub = y_sub[:, complete]
    c_sub = c_sub[complete]
    s2_sub = s2_sub[complete]

    resid = y_sub - design_x @ c_sub.T
    rss_spline = np.sum(resid * resid, axis=0)

    counts = np.bincount(codes, minlength=n_cells).astype(np.float64)
    cell_means = np.zeros((n_cells, y_sub.shape[1]), dtype=np.float64)
    np.add.at(cell_means, codes, y_sub)
    cell_means /= np.maximum(counts[:, None], 1.0)
    pe_resid = y_sub - cell_means[codes]
    rss_pe = np.sum(pe_resid * pe_resid, axis=0)

    ss_lof = np.maximum(rss_spline - rss_pe, 0.0)
    # Use within-subject REML sigma2_e as denominator so high ICC does not deflate LOF power.
    ms_pe = np.maximum(s2_sub, 1e-12)
    f_lof = (ss_lof / df_lof) / ms_pe
    p_lof = stats.f.sf(f_lof, df_lof, df_pe_within)
    frac_sig = float(np.mean(np.isfinite(p_lof) & (p_lof < 0.01)))
    return frac_sig >= 0.15


def _min_perm_pvalue(subj_group_counts: Sequence[int]) -> float:
    """Compute exact combinatorial minimum permutation p-value across subject-group counts."""
    counts = [int(c) for c in subj_group_counts if c > 0]
    total = sum(counts)
    if len(counts) < 2 or total < 2:
        return 1.0
    n_perm = math.factorial(total)
    for c in counts:
        n_perm //= math.factorial(c)
    if len(counts) == 2 and counts[0] == counts[1]:
        n_perm = max(1, n_perm // 2)
    return 1.0 / float(n_perm)


def _resolve_min_expr_mean(val: float) -> float:
    fval = float(val)
    if np.isnan(fval):
        raise ValueError("min_expr_mean cannot be NaN")
    if fval == -np.inf:
        return -1e30
    if fval == np.inf:
        return 1e30
    return fval


def fit_trajectories(
    adata: ad.AnnData,
    *,
    df: int | str = 3,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    covariates: Sequence[str] | None = None,
    spline_covariates: Sequence[str] | None = None,
    contrast_type: str | None = None,
    contrast_groups: tuple[str, str] | None = None,
    test: str = "omnibus",
    eb: bool = True,
    eb_trend: bool = False,
    eb_robust: bool = True,
    weights: str | np.ndarray | None = None,
    shrink_random_effect: bool = True,
    n_permutations: int | None = None,
    use_perm_pvals: bool = False,
    seed: int = 42,
    reference_group: str | None = None,
    eval_grid_size: int = 50,
    min_expr_mean: float = -np.inf,
    min_var: float = 1e-10,
    compute_satterthwaite: bool = True,
    num_threads: int | None = None,
    copy: bool = False,
) -> ad.AnnData:
    """Fit spline mixed-effects (REML + EB) or exploratory fixed-effects (1v1) trajectory DE model.

    Automatically adapts across flexible replicate designs:
    - ``1 v 1`` (no replicates): fixed-effects spline + EB moderation for hypothesis generation,
      omitting ``(1 | subject_id)``, flagging valid genes ``underpowered_n``, and emitting
      exploratory warnings.
    - Unbalanced ``1 v 2+``: REML + EB with unreplicated-group warning.
    - Small-$N$ ``2 v 2+``: REML + EB without permutations.
    - Larger cohorts ``>= 3/group``: full REML + EB and optional subject-block permutations.
    """
    cov_list = list(covariates) if covariates else []
    sp_cov_list = list(spline_covariates) if spline_covariates else []
    if contrast_type is None:
        resolved_contrast = "covariate_adjusted" if cov_list else "total"
    elif contrast_type in ("total", "covariate_adjusted"):
        resolved_contrast = contrast_type
    else:
        raise ValueError(
            f"contrast_type must be 'total' or 'covariate_adjusted', got '{contrast_type}'"
        )

    out = adata.copy() if copy else adata
    validate_adata(
        out,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        require_results=False,
        strict_contiguous=False,
    )

    n_uniq_t = int(out.obs[time_col].nunique())
    if isinstance(df, str):
        if df == "auto":
            resolved_df = min(3, max(1, n_uniq_t - 2))
        elif df == "saturated":
            resolved_df = max(1, n_uniq_t - 1)
        else:
            raise ValueError(f"df must be an int >= 1, 'auto', or 'saturated', got '{df}'")
    else:
        resolved_df = int(df)

    # Safely copy/convert non-contiguous or sparse matrices before crossing PyO3.
    y_mat = ensure_contiguous_f64(out.X, strict=False, prefer="F", name="adata.X")
    design = build_design_matrix(
        out.obs,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        df=resolved_df,
        covariates=cov_list,
        spline_covariates=sp_cov_list,
        reference_group=reference_group,
        contrast_groups=contrast_groups,
        test=test,
        eval_grid_size=eval_grid_size,
    )

    if design.x.shape[0] <= design.x.shape[1]:
        raise ValueError(
            f"Insufficient observations ({design.x.shape[0]}) for {design.x.shape[1]} fixed-effect "
            f"parameters (df={resolved_df}); reduce df or number of covariates."
        )

    subj_group_counts = [
        int(np.sum(design.subject_groups == gi)) for gi in range(len(design.groups))
    ]
    min_subj_per_group = int(min(subj_group_counts))
    max_subj_per_group = int(max(subj_group_counts))

    small_n_warnings: list[str] = []
    fixed_effects_only = False
    eff_shrink_re = shrink_random_effect
    formula_str = design.formula

    if max_subj_per_group == 1:
        fixed_effects_only = True
        eff_shrink_re = False
        inference_mode = "exploratory_fixed_effects_eb"
        formula_str = formula_str.replace(f" + (1 | {subject_col})", "")
        small_n_warnings.extend(
            [
                "exploratory_unreplicated_1v1_no_random_effect",
                "hypothesis_generating_only_no_biological_replicates",
            ]
        )
    elif min_subj_per_group == 1:
        inference_mode = "small_n_eb_unbalanced"
        small_n_warnings.extend(
            [
                "unreplicated_group_present_n_eq_1",
                "n_per_group_lt_3_using_eb_only",
            ]
        )
    elif min_subj_per_group < 3:
        inference_mode = "small_n_eb"
        small_n_warnings.append("n_per_group_lt_3_using_eb_only")
    else:
        inference_mode = "full_reml_eb"
        if min_subj_per_group < 6:
            small_n_warnings.append("n_per_group_lt_6_limited_permutations")

    min_expr_resolved = _resolve_min_expr_mean(min_expr_mean)
    weights_mode = "none"
    w_mat: np.ndarray | None = None
    if weights is None:
        pass
    elif isinstance(weights, str):
        if weights != "voom":
            raise ValueError(f"weights must be None, 'voom', or a 2D ndarray, got '{weights}'")
        pass1 = _core.fit_reml_eb(
            y_mat,
            design.x,
            design.subject_ids,
            design.contrast,
            min_subj_per_group,
            eb=False,
            shrink_random_effect=False,
            eb_trend=False,
            eb_robust=eb_robust,
            n_groups=len(design.groups),
            min_expr_mean=min_expr_resolved,
            min_var=float(min_var),
            compute_satterthwaite=False,
            fixed_effects_only=fixed_effects_only,
        )
        transform_mode = str(out.uns.get("longitx", {}).get("transform", "log2"))
        w_mat, warn_lin = _compute_voom_weights(
            design.x, pass1, adata=out, transform=transform_mode
        )
        if warn_lin:
            small_n_warnings.append("voom_weights_log2_adapted_for_linear_transform")
        weights_mode = "voom"
    else:
        w_mat = ensure_contiguous_f64(weights, strict=False, prefer="F", name="weights")
        if w_mat.shape != y_mat.shape:
            raise ValueError(f"weights shape {w_mat.shape} must match adata.X shape {y_mat.shape}")
        weights_mode = "custom"

    res = _core.fit_reml_eb(
        y_mat,
        design.x,
        design.subject_ids,
        design.contrast,
        min_subj_per_group,
        eb=eb,
        shrink_random_effect=eff_shrink_re,
        eb_trend=eb_trend,
        eb_robust=eb_robust,
        n_groups=len(design.groups),
        min_expr_mean=min_expr_resolved,
        min_var=float(min_var),
        compute_satterthwaite=compute_satterthwaite,
        fixed_effects_only=fixed_effects_only,
        weights=w_mat,
    )

    if w_mat is not None:
        out.layers["ltx_weights"] = w_mat

    statuses = list(res["status"])
    n_boundary = sum(1 for s in statuses if s == "boundary_var")
    if n_boundary > 0:
        small_n_warnings.append(f"boundary_var_genes:{n_boundary}")

    global_t_min = float(design.eval_time_grid[0])
    global_t_max = float(design.eval_time_grid[-1])
    ov_lo, ov_hi = design.overlap_time_range
    if ov_lo > global_t_min + 1e-9 or ov_hi < global_t_max - 1e-9:
        small_n_warnings.append(
            f"asynchronous_time_range_extrapolation:overlap=[{ov_lo:.3g},{ov_hi:.3g}]"
            f"_vs_full=[{global_t_min:.3g},{global_t_max:.3g}]"
        )

    coefs_fit = np.asarray(res["coefs"], dtype=np.float64)
    sigma2_e_fit = np.asarray(res["sigma2_e"], dtype=np.float64)
    if resolved_df < n_uniq_t - 1 and n_uniq_t >= 4 and not cov_list:
        if _check_spline_underfit(
            y_mat,
            out.obs,
            design.x,
            coefs_fit,
            sigma2_e_fit,
            statuses,
            time_col=time_col,
            group_col=group_col,
            n_subjects=len(design.subject_names),
            n_groups=len(design.groups),
        ):
            small_n_warnings.append("spline_df_underfit_detected:consider_higher_df_or_saturated")

    median_lag1_r = _check_serial_autocorrelation(
        y_mat,
        design.x,
        coefs_fit,
        design.subject_ids,
        out.obs[time_col].to_numpy(dtype=np.float64),
        statuses,
    )
    if np.isfinite(median_lag1_r) and median_lag1_r > 0.30 and n_uniq_t >= 4 and not fixed_effects_only:
        small_n_warnings.append(
            f"within_subject_autocorrelation_detected:median_lag1_r={median_lag1_r:.2f}"
        )

    applied_n_perm: int | None = None
    perm_stat = None
    perm_pval = None
    perm_qval = None
    if n_permutations is not None and int(n_permutations) > 0:
        if len(design.groups) < 2:
            small_n_warnings.append("permutations_skipped_single_group_design")
        elif min_subj_per_group < 3:
            small_n_warnings.append("permutations_skipped_n_per_group_lt_3")
        elif contrast_groups is not None and len(design.groups) > 2:
            small_n_warnings.append("permutations_skipped_for_pairwise_multigroup_contrast")
        else:
            min_p_floor = _min_perm_pvalue(subj_group_counts)
            if min_p_floor > 0.05:
                small_n_warnings.append(
                    f"permutation_combinatorial_floor_gt_0.05:min_p={min_p_floor:.3f}"
                )
            elif min_p_floor > 0.01:
                small_n_warnings.append(
                    f"permutation_limited_resolution:min_p={min_p_floor:.3f}"
                )
            perm_res = _core.subject_block_permutations(
                y_mat,
                design.x_base,
                design.time_basis,
                design.subject_ids,
                design.subject_groups,
                len(design.groups),
                int(n_permutations),
                int(seed),
                interaction_only=(test == "interaction"),
                num_threads=num_threads,
                weights=w_mat,
            )
            perm_stat = np.asarray(perm_res["obs_stat"], dtype=np.float64)
            perm_pval = np.asarray(perm_res["perm_pval"], dtype=np.float64)
            perm_qval = np.asarray(perm_res["perm_qval"], dtype=np.float64)
            applied_n_perm = int(n_permutations)
            inference_mode = "full_reml_eb_perm"

    eb_f_arr = np.asarray(res["eb_f_stat"], dtype=np.float64)
    out.var["ltx_eb_f_stat"] = eb_f_arr
    out.var["ltx_de_stat"] = (
        perm_stat if (use_perm_pvals and perm_stat is not None) else eb_f_arr
    )
    active_pval = (
        perm_pval
        if (use_perm_pvals and perm_pval is not None)
        else np.asarray(res["eb_pval"], dtype=np.float64)
    )
    active_qval = (
        perm_qval
        if (use_perm_pvals and perm_qval is not None)
        else np.asarray(res["eb_qval"], dtype=np.float64)
    )
    out.var["ltx_pval"] = active_pval
    out.var["ltx_qval"] = active_qval
    out.var["ltx_eb_var"] = np.asarray(res["eb_var"], dtype=np.float64)
    out.var["ltx_status"] = pd.Series(statuses, index=out.var_names, dtype="object")

    out.var["ltx_reml_sigma2_e"] = np.asarray(res["sigma2_e"], dtype=np.float64)
    out.var["ltx_reml_sigma2_u"] = np.asarray(res["sigma2_u"], dtype=np.float64)
    out.var["ltx_reml_loglik"] = np.asarray(res["loglik"], dtype=np.float64)
    out.var["ltx_raw_f_stat"] = np.asarray(res["raw_f_stat"], dtype=np.float64)
    out.var["ltx_raw_pval"] = np.asarray(res["raw_pval"], dtype=np.float64)
    out.var["ltx_df_num"] = np.asarray(res["df_num"], dtype=np.float64)
    out.var["ltx_df_den"] = np.asarray(res["df_den"], dtype=np.float64)
    out.var["ltx_gene_mean"] = np.asarray(res["gene_mean"], dtype=np.float64)
    if perm_stat is not None and perm_pval is not None and perm_qval is not None:
        out.var["ltx_perm_stat"] = perm_stat
        out.var["ltx_perm_pval"] = perm_pval
        out.var["ltx_perm_qval"] = perm_qval

    coefs = np.asarray(res["coefs"], dtype=np.float64)
    coef_cov = np.asarray(res["coef_cov"], dtype=np.float64)
    diff_groups = (
        (str(contrast_groups[0]), str(contrast_groups[1]))
        if contrast_groups is not None
        else (
            (design.groups[0], design.groups[0])
            if len(design.groups) == 1
            else (design.groups[0], design.groups[1])
        )
    )
    effective_test = "time" if len(design.groups) == 1 else test
    group_means, group_se, diff_curve = _predict_group_curves_and_se(
        coefs, coef_cov, design.group_pred_x, design.groups, diff_groups
    )
    out.varm["ltx_spline_coefs"] = np.ascontiguousarray(coefs, dtype=np.float64)
    out.varm["ltx_group_means"] = group_means
    out.varm["ltx_group_se"] = group_se
    out.varm["ltx_diff_curve"] = diff_curve

    existing_meta = dict(out.uns.get("longitx", {}))
    existing_meta.update(
        {
            "schema_version": SCHEMA_VERSION,
            "formula": formula_str,
            "contrast_type": resolved_contrast,
            "inference_mode": inference_mode,
            "test": effective_test,
            "df": int(design.spline_spec.df),
            "rng_seed": int(seed),
            "dtw_window": existing_meta.get("dtw_window", None),
            "n_permutations": applied_n_perm,
            "small_n_warnings": small_n_warnings,
            "time_col": time_col,
            "group_col": group_col,
            "subject_col": subject_col,
            "groups": list(design.groups),
            "reference_group": design.reference_group,
            "diff_group_a": diff_groups[0],
            "diff_group_b": diff_groups[1],
            "eval_time_grid": design.eval_time_grid.astype(np.float64),
            "group_time_ranges": {
                g: [float(lo), float(hi)] for g, (lo, hi) in design.group_time_ranges.items()
            },
            "overlap_time_range": [float(ov_lo), float(ov_hi)],
            "coef_names": list(design.coef_names),
            "covariates": list(design.covariate_names),
            "spline_covariates": list(design.spline_covariate_names),
            "subjects_per_group": {g: c for g, c in zip(design.groups, subj_group_counts)},
            "weights_mode": weights_mode,
            "eb_trend": bool(eb_trend),
            "eb_robust": bool(eb_robust),
            "eb_prior_df": float(res["prior_df"]),
            "eb_prior_var": float(res["prior_var"]) if np.isfinite(res["prior_var"]) else -1.0,
            "consensus_icc": float(res["consensus_icc"]) if np.isfinite(res["consensus_icc"]) else 0.0,
            "median_lag1_autocorr": float(median_lag1_r) if np.isfinite(median_lag1_r) else None,
        }
    )
    out.uns["longitx"] = existing_meta

    validate_adata(
        out,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        require_results=True,
        strict_contiguous=False,
    )
    return out


def run_dual_contrast(
    adata: ad.AnnData,
    *,
    covariates: Sequence[str],
    spline_covariates: Sequence[str] | None = None,
    df: int | str = 3,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    contrast_groups: tuple[str, str] | None = None,
    qval_thresh: float = 0.05,
    test: str = "omnibus",
    eb: bool = True,
    eb_trend: bool = False,
    eb_robust: bool = True,
    weights: str | np.ndarray | None = None,
    shrink_random_effect: bool = True,
    n_permutations: int | None = None,
    use_perm_pvals: bool = False,
    compute_satterthwaite: bool = True,
    seed: int = 42,
    reference_group: str | None = None,
    eval_grid_size: int = 50,
    min_expr_mean: float = -np.inf,
    min_var: float = 1e-10,
    num_threads: int | None = None,
) -> DualContrastResult:
    """Run total group effect vs user-specified covariate-adjusted effect side by side."""
    covs = list(covariates) if covariates is not None else []
    if not covs:
        raise ValueError("covariates must be a non-empty sequence of .obs column names")

    total_ad = fit_trajectories(
        adata,
        df=df,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        covariates=None,
        contrast_type="total",
        contrast_groups=contrast_groups,
        test=test,
        eb=eb,
        eb_trend=eb_trend,
        eb_robust=eb_robust,
        weights=weights,
        shrink_random_effect=shrink_random_effect,
        n_permutations=n_permutations,
        use_perm_pvals=use_perm_pvals,
        compute_satterthwaite=compute_satterthwaite,
        seed=seed,
        reference_group=reference_group,
        eval_grid_size=eval_grid_size,
        min_expr_mean=min_expr_mean,
        min_var=min_var,
        num_threads=num_threads,
        copy=True,
    )
    adj_ad = fit_trajectories(
        adata,
        df=df,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        covariates=covs,
        spline_covariates=spline_covariates,
        contrast_type="covariate_adjusted",
        contrast_groups=contrast_groups,
        test=test,
        eb=eb,
        eb_trend=eb_trend,
        eb_robust=eb_robust,
        weights=weights,
        shrink_random_effect=shrink_random_effect,
        n_permutations=n_permutations,
        use_perm_pvals=use_perm_pvals,
        compute_satterthwaite=compute_satterthwaite,
        seed=seed,
        reference_group=reference_group,
        eval_grid_size=eval_grid_size,
        min_expr_mean=min_expr_mean,
        min_var=min_var,
        num_threads=num_threads,
        copy=True,
    )

    q_tot = total_ad.var["ltx_qval"].to_numpy(dtype=np.float64)
    q_adj = adj_ad.var["ltx_qval"].to_numpy(dtype=np.float64)
    stat_tot = total_ad.var["ltx_de_stat"].to_numpy(dtype=np.float64)
    stat_adj = adj_ad.var["ltx_de_stat"].to_numpy(dtype=np.float64)

    sig_tot = np.isfinite(q_tot) & (q_tot <= qval_thresh)
    sig_adj = np.isfinite(q_adj) & (q_adj <= qval_thresh)

    dual_regime = np.full(adata.n_vars, "null", dtype=object)
    dual_regime[sig_tot & sig_adj] = "persistent"
    dual_regime[sig_tot & ~sig_adj] = "covariate_explained"
    dual_regime[~sig_tot & sig_adj] = "masked"

    with np.errstate(divide="ignore", invalid="ignore"):
        attenuation = np.where(stat_tot > 1e-12, 1.0 - stat_adj / stat_tot, np.nan)
    diff_tot = np.asarray(total_ad.varm["ltx_diff_curve"], dtype=np.float64)
    diff_adj = np.asarray(adj_ad.varm["ltx_diff_curve"], dtype=np.float64)
    norm_tot = np.linalg.norm(diff_tot, axis=1)
    norm_adj = np.linalg.norm(diff_adj, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        effect_attenuation = np.where(norm_tot > 1e-12, 1.0 - norm_adj / norm_tot, np.nan)

    comp = pd.DataFrame(
        {
            "total_stat": stat_tot,
            "total_pval": total_ad.var["ltx_pval"].to_numpy(dtype=np.float64),
            "total_qval": q_tot,
            "total_status": total_ad.var["ltx_status"].astype(str).to_numpy(),
            "adj_stat": stat_adj,
            "adj_pval": adj_ad.var["ltx_pval"].to_numpy(dtype=np.float64),
            "adj_qval": q_adj,
            "adj_status": adj_ad.var["ltx_status"].astype(str).to_numpy(),
            "stat_attenuation": attenuation,
            "effect_attenuation": effect_attenuation,
            "dual_regime": dual_regime,
        },
        index=adata.var_names,
    )

    return DualContrastResult(
        total=total_ad,
        adjusted=adj_ad,
        comparison=comp,
        covariates=covs,
        qval_thresh=float(qval_thresh),
    )
