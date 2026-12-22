"""Natural cubic spline basis and mixed-effects design matrix construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.interpolate import BSpline


@dataclass(frozen=True)
class NaturalSplineSpec:
    """Fitted natural cubic spline specification for evaluation on arbitrary grids."""

    df: int
    internal_knots: NDArray[np.float64]
    boundary_knots: tuple[float, float]
    all_knots: NDArray[np.float64]
    null_basis: NDArray[np.float64]  # shape (n_raw_basis, df)

    def transform(self, t: NDArray[np.float64] | Sequence[float]) -> NDArray[np.float64]:
        """Evaluate natural cubic spline basis at ``t`` (linear outside boundary knots)."""
        tv = np.asarray(t, dtype=np.float64).ravel()
        lo, hi = self.boundary_knots
        n_raw = self.null_basis.shape[0]
        raw = np.empty((len(tv), n_raw), dtype=np.float64)

        inside = (tv >= lo) & (tv <= hi)
        if np.any(inside):
            t_in = tv[inside]
            for j in range(n_raw):
                coeffs = np.zeros(n_raw, dtype=np.float64)
                coeffs[j] = 1.0
                spl = BSpline(self.all_knots, coeffs, k=3, extrapolate=False)
                raw[inside, j] = spl(t_in)

        # Exact linear extrapolation outside [lo, hi] since natural splines have f'' = 0 at boundaries.
        for side_mask, bound in ((tv < lo, lo), (tv > hi, hi)):
            if np.any(side_mask):
                dt = tv[side_mask] - bound
                for j in range(n_raw):
                    coeffs = np.zeros(n_raw, dtype=np.float64)
                    coeffs[j] = 1.0
                    spl = BSpline(self.all_knots, coeffs, k=3, extrapolate=True)
                    val = float(spl(bound))
                    slope = float(spl(bound, nu=1))
                    raw[side_mask, j] = val + slope * dt

        return raw @ self.null_basis


def fit_natural_spline(
    t: NDArray[np.float64] | Sequence[float],
    *,
    df: int = 3,
    knots: Sequence[float] | None = None,
    boundary_knots: tuple[float, float] | None = None,
) -> tuple[NDArray[np.float64], NaturalSplineSpec]:
    """Build a natural cubic spline basis matching R's ``splines::ns(t, df, intercept=False)``."""
    tv = np.asarray(t, dtype=np.float64).ravel()
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if len(tv) == 0:
        raise ValueError("time vector cannot be empty")
    n_unique = len(np.unique(tv))
    if n_unique < 2:
        raise ValueError("Need at least 2 unique timepoints to construct a spline basis")
    if knots is None and df > n_unique - 1:
        raise ValueError(
            f"Requested df={df} exceeds maximum identifiable df={n_unique - 1} "
            f"for {n_unique} unique timepoints. Reduce df or pass df='auto'."
        )

    lo, hi = (
        (float(boundary_knots[0]), float(boundary_knots[1]))
        if boundary_knots is not None
        else (float(np.min(tv)), float(np.max(tv)))
    )
    if hi <= lo:
        raise ValueError(f"boundary_knots must satisfy hi > lo, got ({lo}, {hi})")

    if knots is not None:
        ik = np.sort(np.asarray(knots, dtype=np.float64))
        ik = ik[(ik > lo) & (ik < hi)]
    else:
        n_internal = df - 1
        if n_internal > 0:
            probs = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
            ik = np.quantile(tv, probs)
            ik = np.unique(ik[(ik > lo + 1e-12) & (ik < hi - 1e-12)])
        else:
            ik = np.array([], dtype=np.float64)

    all_knots = np.concatenate([np.repeat(lo, 4), ik, np.repeat(hi, 4)])
    n_raw = len(ik) + 4

    const_mat = np.zeros((3, n_raw), dtype=np.float64)
    for j in range(n_raw):
        coeffs = np.zeros(n_raw, dtype=np.float64)
        coeffs[j] = 1.0
        spl = BSpline(all_knots, coeffs, k=3, extrapolate=True)
        const_mat[0, j] = float(spl(lo, nu=2))
        const_mat[1, j] = float(spl(hi, nu=2))
        const_mat[2, j] = float(spl(lo))

    _, _, vt = np.linalg.svd(const_mat, full_matrices=True)
    null_basis = vt[3:, :].T  # shape (n_raw, len(ik) + 1)

    spec = NaturalSplineSpec(
        df=null_basis.shape[1],
        internal_knots=ik,
        boundary_knots=(lo, hi),
        all_knots=all_knots,
        null_basis=null_basis,
    )
    basis = spec.transform(tv)

    if basis.shape[1] > 1:
        # Compute QR once and check numerical rank before inverting R.
        q_mat, r_mat = np.linalg.qr(basis, mode="reduced")
        diag_r = np.abs(np.diag(r_mat))
        max_d = float(np.max(diag_r)) if len(diag_r) > 0 else 0.0
        rank = int(np.sum(diag_r > 1e-10 * max(max_d, 1.0)))
        if rank < basis.shape[1]:
            # Clean SVD rank-truncation fallback avoids 1e15 blow-up in R^{-1}.
            u, s, vt_b = np.linalg.svd(basis, full_matrices=False)
            keep = s > 1e-10 * max(float(s[0]), 1.0)
            proj = vt_b[keep].T / s[keep][None, :]
            spec = NaturalSplineSpec(
                df=int(np.sum(keep)),
                internal_knots=ik,
                boundary_knots=(lo, hi),
                all_knots=all_knots,
                null_basis=null_basis @ proj,
            )
            basis = u[:, keep]
        else:
            r_inv = np.linalg.inv(r_mat)
            spec = NaturalSplineSpec(
                df=null_basis.shape[1],
                internal_knots=ik,
                boundary_knots=(lo, hi),
                all_knots=all_knots,
                null_basis=null_basis @ r_inv,
            )
            basis = q_mat

    return basis, spec


@dataclass
class DesignBundle:
    """Complete fixed-effect design, contrast, and evaluation grid bundle."""

    x: NDArray[np.float64]  # (n_obs, p)
    x_base: NDArray[np.float64]  # (n_obs, p_base) without group & group:time terms
    time_basis: NDArray[np.float64]  # (n_obs, 1 + df) = [1, ns(time)]
    coef_names: list[str]
    contrast: NDArray[np.float64]  # (q, p)
    subject_ids: NDArray[np.int64]  # (n_obs,) in 0..M-1
    subject_names: list[str]
    subject_groups: NDArray[np.int64]  # (M,) in 0..G-1
    groups: list[str]
    reference_group: str
    eval_time_grid: NDArray[np.float64]  # (T,)
    group_pred_x: dict[str, NDArray[np.float64]]  # group -> (T, p)
    spline_spec: NaturalSplineSpec
    covariate_names: list[str]
    spline_covariate_names: list[str]
    formula: str
    group_time_ranges: dict[str, tuple[float, float]]
    overlap_time_range: tuple[float, float]


def build_design_matrix(
    obs: pd.DataFrame,
    *,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    df: int = 3,
    covariates: Sequence[str] | None = None,
    spline_covariates: Sequence[str] | None = None,
    reference_group: str | None = None,
    contrast_groups: tuple[str, str] | None = None,
    test: str = "omnibus",
    eval_grid_size: int = 50,
) -> DesignBundle:
    """Build fixed-effect design matrix ``~ group * ns(time, df) + covariates``."""
    t_vals = np.asarray(obs[time_col], dtype=np.float64)
    g_raw = obs[group_col].astype(str)
    unique_groups = sorted(g_raw.unique().tolist())
    if len(unique_groups) < 1:
        raise ValueError(f"Expected >= 1 group in '{group_col}', found {unique_groups}")
    is_single_group = len(unique_groups) == 1

    if reference_group is None:
        ref = unique_groups[0]
    else:
        if str(reference_group) not in unique_groups:
            raise ValueError(
                f"reference_group '{reference_group}' not in groups {unique_groups}"
            )
        ref = str(reference_group)
    groups = [ref] + [g for g in unique_groups if g != ref]
    g_to_idx = {g: i for i, g in enumerate(groups)}
    g_idx = np.array([g_to_idx[g] for g in g_raw], dtype=np.int64)

    # Subject encoding + strict single-group-per-subject check
    s_raw = obs[subject_col].astype(str)
    subject_names = sorted(s_raw.unique().tolist())
    s_to_idx = {s: i for i, s in enumerate(subject_names)}
    subject_ids = np.array([s_to_idx[s] for s in s_raw], dtype=np.int64)
    subject_groups = np.full(len(subject_names), -1, dtype=np.int64)
    for row_idx, sid in enumerate(subject_ids):
        gi = g_idx[row_idx]
        if subject_groups[sid] == -1:
            subject_groups[sid] = gi
        elif subject_groups[sid] != gi:
            sname = subject_names[sid]
            raise ValueError(
                f"Subject '{sname}' appears in multiple groups "
                f"('{groups[subject_groups[sid]]}' and '{groups[gi]}'). "
                "Between-subject group comparisons require each subject to belong to a single group."
            )

    ns_basis, spline_spec = fit_natural_spline(t_vals, df=df)
    actual_df = ns_basis.shape[1]
    n_obs = len(obs)

    # Covariates (centered & scaled numeric, one-hot categorical, or optional nonlinear spline terms)
    cov_names = list(covariates) if covariates else []
    sp_cov_names = list(spline_covariates) if spline_covariates else []
    missing_sp = [c for c in sp_cov_names if c not in cov_names]
    if missing_sp:
        raise ValueError(f"spline_covariates {missing_sp} must also be listed in covariates")
    cov_cols: list[NDArray[np.float64]] = []
    cov_labels: list[str] = []
    cov_pred_vals: list[float] = []
    for cname in cov_names:
        if cname not in obs.columns:
            raise ValueError(f"Covariate '{cname}' not found in .obs")
        col = obs[cname]
        if pd.api.types.is_numeric_dtype(col.dtype) and not pd.api.types.is_bool_dtype(col.dtype):
            vals = np.asarray(col, dtype=np.float64)
            if not np.any(np.isfinite(vals)):
                raise ValueError(f"Numeric covariate '{cname}' contains only missing/non-finite values")
            mean = float(np.nanmean(vals))
            vals = np.where(np.isfinite(vals), vals, mean)
            if cname in sp_cov_names and len(np.unique(vals)) >= 3:
                sp_mat, _ = fit_natural_spline(vals, df=min(2, len(np.unique(vals)) - 1))
                sp_mat = sp_mat - np.mean(sp_mat, axis=0, keepdims=True)
                for k in range(sp_mat.shape[1]):
                    cov_cols.append(sp_mat[:, k])
                    cov_labels.append(f"ns({cname}, {sp_mat.shape[1]})[{k + 1}]")
                    cov_pred_vals.append(0.0)
            else:
                sd = float(np.std(vals))
                normed = (vals - mean) / sd if sd > 1e-12 else (vals - mean)
                cov_cols.append(normed)
                cov_labels.append(cname)
                cov_pred_vals.append(0.0)
        else:
            if col.isna().any():
                raise ValueError(
                    f"Categorical covariate '{cname}' contains missing (NaN) values; impute or drop rows first"
                )
            cats = sorted(col.astype(str).unique().tolist())
            for cat in cats[1:]:
                ind_c = (col.astype(str).to_numpy() == cat).astype(np.float64)
                cov_cols.append(ind_c)
                cov_labels.append(f"{cname}[{cat}]")
                # Marginalize categorical covariates across observed sample proportions.
                cov_pred_vals.append(float(np.mean(ind_c)))

    # Assemble base columns: [intercept, ns_1..ns_df, covariates...]
    base_parts = [np.ones((n_obs, 1), dtype=np.float64), ns_basis]
    base_names = ["(Intercept)"] + [f"ns(time, {actual_df})[{k}]" for k in range(1, actual_df + 1)]
    if cov_cols:
        base_parts.append(np.column_stack(cov_cols))
        base_names.extend(cov_labels)
    x_base = np.asfortranarray(np.hstack(base_parts), dtype=np.float64)

    time_basis = np.asfortranarray(
        np.hstack([np.ones((n_obs, 1), dtype=np.float64), ns_basis]),
        dtype=np.float64,
    )

    group_parts: list[NDArray[np.float64]] = []
    group_names: list[str] = []
    interaction_indices: list[int] = []
    p_base = x_base.shape[1]
    p_tb = 1 + actual_df
    col_cursor = p_base
    for gi, gname in enumerate(groups[1:], start=1):
        ind = (g_idx == gi).astype(np.float64)[:, None]
        block = ind * time_basis
        group_parts.append(block)
        group_names.append(f"group[{gname}]")
        for k in range(1, p_tb):
            group_names.append(f"group[{gname}]:ns(time, {actual_df})[{k}]")
            interaction_indices.append(col_cursor + k)
        col_cursor += p_tb

    x = np.asfortranarray(np.hstack([x_base] + group_parts), dtype=np.float64)
    coef_names = base_names + group_names
    p_total = x.shape[1]

    # Explicit rank check prevents silent ridge fallback on collinear covariates.
    if n_obs >= p_total and p_total > 0:
        sv = np.linalg.svd(x, compute_uv=False)
        if len(sv) > 0 and sv[-1] <= 1e-10 * max(float(sv[0]), 1.0):
            raise ValueError(
                "Design matrix is rank-deficient (collinear covariates or unidentifiable "
                "group/time terms); check for covariates confounded with group or time."
            )

    if test not in ("omnibus", "interaction", "time"):
        raise ValueError(f"Unsupported test '{test}'; expected 'omnibus', 'interaction', or 'time'")
    if not is_single_group and test == "time":
        raise ValueError(
            "test='time' is only valid for single-group time courses; "
            "use 'omnibus' or 'interaction' for multi-group designs"
        )

    if is_single_group:
        if contrast_groups is not None:
            raise ValueError("contrast_groups cannot be specified for a single-group time course")
        # Test the actual_df spline basis columns (1 .. 1 + actual_df) for non-flat trajectory over time
        contrast = np.zeros((actual_df, p_total), dtype=np.float64)
        for row_i in range(actual_df):
            contrast[row_i, 1 + row_i] = 1.0
        contrast = np.ascontiguousarray(contrast, dtype=np.float64)
    elif contrast_groups is not None:
        ga, gb = str(contrast_groups[0]), str(contrast_groups[1])
        if ga not in g_to_idx or gb not in g_to_idx:
            raise ValueError(f"contrast_groups ({ga}, {gb}) must be in groups {groups}")
        if ga == gb:
            raise ValueError("contrast_groups must specify two distinct groups")
        ia, ib = g_to_idx[ga], g_to_idx[gb]
        k_start = 0 if test == "omnibus" else 1
        n_rows = p_tb - k_start
        contrast = np.zeros((n_rows, p_total), dtype=np.float64)
        for r_i, k in enumerate(range(k_start, p_tb)):
            if ib > 0:
                contrast[r_i, p_base + (ib - 1) * p_tb + k] += 1.0
            if ia > 0:
                contrast[r_i, p_base + (ia - 1) * p_tb + k] -= 1.0
        contrast = np.ascontiguousarray(contrast, dtype=np.float64)
    else:
        test_cols = list(range(p_base, p_total)) if test == "omnibus" else interaction_indices
        contrast = np.zeros((len(test_cols), p_total), dtype=np.float64)
        for row_i, col_i in enumerate(test_cols):
            contrast[row_i, col_i] = 1.0
        contrast = np.ascontiguousarray(contrast, dtype=np.float64)

    t_grid = np.linspace(float(np.min(t_vals)), float(np.max(t_vals)), int(eval_grid_size))
    ns_grid = spline_spec.transform(t_grid)
    tb_grid = np.hstack([np.ones((len(t_grid), 1), dtype=np.float64), ns_grid])

    group_pred_x: dict[str, NDArray[np.float64]] = {}
    n_cov = len(cov_labels)
    for gi, gname in enumerate(groups):
        xg = np.zeros((len(t_grid), p_total), dtype=np.float64)
        xg[:, 0:p_tb] = tb_grid
        if n_cov > 0:
            xg[:, p_tb : p_tb + n_cov] = np.asarray(cov_pred_vals, dtype=np.float64)[None, :]
        if gi > 0:
            offset = (p_tb + n_cov) + (gi - 1) * p_tb
            xg[:, offset : offset + p_tb] = tb_grid
        group_pred_x[gname] = np.ascontiguousarray(xg, dtype=np.float64)

    cov_terms = [
        f"ns({c})" if c in sp_cov_names else c for c in cov_names
    ]
    if is_single_group:
        formula = f"~ ns({time_col}, df={actual_df})"
    else:
        formula = f"~ {group_col} * ns({time_col}, df={actual_df})"
    if cov_terms:
        formula += " + " + " + ".join(cov_terms)
    formula += f" + (1 | {subject_col})"

    group_time_ranges: dict[str, tuple[float, float]] = {}
    for gi, gname in enumerate(groups):
        tg = t_vals[g_idx == gi]
        group_time_ranges[gname] = (float(np.min(tg)), float(np.max(tg)))
    ov_lo = max(r[0] for r in group_time_ranges.values())
    ov_hi = min(r[1] for r in group_time_ranges.values())
    overlap_time_range = (float(ov_lo), float(ov_hi))

    return DesignBundle(
        x=x,
        x_base=x_base,
        time_basis=time_basis,
        coef_names=coef_names,
        contrast=contrast,
        subject_ids=subject_ids,
        subject_names=subject_names,
        subject_groups=subject_groups,
        groups=groups,
        reference_group=ref,
        eval_time_grid=t_grid,
        group_pred_x=group_pred_x,
        spline_spec=spline_spec,
        covariate_names=cov_names,
        spline_covariate_names=sp_cov_names,
        formula=formula,
        group_time_ranges=group_time_ranges,
        overlap_time_range=overlap_time_range,
    )
