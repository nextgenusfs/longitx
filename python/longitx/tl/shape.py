"""Sakoe-Chiba constrained DTW shape decomposition (amplitude vs phase/timing shift)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd

from .. import _core
from ..schema import ensure_contiguous_f64, validate_adata


def _decompose_from_means(
    means_3d: np.ndarray,
    time_grid: np.ndarray,
    groups: Sequence[str],
    qvals: np.ndarray,
    *,
    group_a: str | None = None,
    group_b: str | None = None,
    dtw_window: int | None = None,
    qval_thresh: float = 0.05,
    phase_thresh: float | None = None,
    amplitude_thresh: float = 0.25,
    use_qval_gate: bool = True,
    eval_domain: str = "overlap",
    group_time_ranges: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Run Sakoe-Chiba DTW decomposition on a 3D group-means tensor ``(n_genes, n_groups, T)``."""
    if eval_domain not in ("overlap", "full"):
        raise ValueError(f"eval_domain must be 'overlap' or 'full', got '{eval_domain}'")

    group_list = [str(g) for g in groups]
    if len(group_list) < 2:
        raise ValueError(
            "DTW shape decomposition requires >= 2 groups; "
            "for single-group time courses use ltx.tl.cluster_trajectories"
        )
    t_grid = np.ascontiguousarray(time_grid, dtype=np.float64)
    t_len = len(t_grid)

    ga = str(group_a) if group_a is not None else group_list[0]
    gb = str(group_b) if group_b is not None else group_list[1]
    if ga not in group_list or gb not in group_list:
        raise ValueError(f"Groups ({ga}, {gb}) must be in fitted groups {group_list}")
    idx_a = group_list.index(ga)
    idx_b = group_list.index(gb)

    in_ov = np.ones(t_len, dtype=bool)
    applied_domain = "full"
    dtw_overlap_range: list[float] | None = None
    if (
        eval_domain == "overlap"
        and group_time_ranges is not None
        and ga in group_time_ranges
        and gb in group_time_ranges
    ):
        ov_lo = max(float(group_time_ranges[ga][0]), float(group_time_ranges[gb][0]))
        ov_hi = min(float(group_time_ranges[ga][1]), float(group_time_ranges[gb][1]))
        cand_ov = (t_grid >= ov_lo - 1e-9) & (t_grid <= ov_hi + 1e-9)
        if int(np.sum(cand_ov)) >= 4:
            in_ov = cand_ov
            applied_domain = "overlap"
            dtw_overlap_range = [float(ov_lo), float(ov_hi)]

    t_sub = np.ascontiguousarray(t_grid[in_ov], dtype=np.float64)
    t_sub_len = len(t_sub)
    t_span = float(t_sub[-1] - t_sub[0]) if t_sub_len > 1 else 1.0

    curves_a = ensure_contiguous_f64(
        means_3d[:, idx_a, :][:, in_ov].T,
        strict=False,
        prefer="F",
        name="curves_a",
    )
    curves_b = ensure_contiguous_f64(
        means_3d[:, idx_b, :][:, in_ov].T,
        strict=False,
        prefer="F",
        name="curves_b",
    )

    win = int(dtw_window) if dtw_window is not None else max(3, int(round(0.25 * t_sub_len)))
    p_thresh = float(phase_thresh) if phase_thresh is not None else 0.05 * t_span

    res = _core.decompose_trajectories(curves_a, curves_b, t_sub, win)

    amp_shift = np.asarray(res["amplitude_shift"], dtype=np.float64)
    phase_lag = np.asarray(res["phase_lag"], dtype=np.float64)
    dtw_dist = np.asarray(res["dtw_dist"], dtype=np.float64)
    raw_abc = np.asarray(res["raw_abc"], dtype=np.float64)
    warp_red = np.asarray(res["warp_reduction"], dtype=np.float64)
    signed_amp = np.asarray(res["signed_amplitude"], dtype=np.float64)
    lag_sub = np.ascontiguousarray(res["lag_profile"], dtype=np.float64)

    n_genes = means_3d.shape[0]
    if bool(np.all(in_ov)):
        lag_profile = lag_sub
    else:
        lag_profile = np.full((n_genes, t_len), np.nan, dtype=np.float64)
        lag_profile[:, in_ov] = lag_sub

    qv = np.asarray(qvals, dtype=np.float64)
    sig_mask = (
        (np.isfinite(qv) & (qv <= qval_thresh))
        if use_qval_gate
        else np.ones(n_genes, dtype=bool)
    )
    is_timing = np.isfinite(phase_lag) & (np.abs(phase_lag) >= p_thresh) & (warp_red >= 0.20)
    is_amp = np.isfinite(amp_shift) & (amp_shift >= amplitude_thresh)

    regimes = np.full(n_genes, "null", dtype=object)
    regimes[sig_mask & ~is_amp & ~is_timing] = "omnibus"
    regimes[sig_mask & is_amp & ~is_timing] = "amplitude"
    regimes[sig_mask & is_timing & ~is_amp] = "timing"
    regimes[sig_mask & is_amp & is_timing] = "both"

    diff_curve = np.ascontiguousarray(
        means_3d[:, idx_b, :] - means_3d[:, idx_a, :],
        dtype=np.float64,
    )

    # Wet-lab directionality, harvest-time, and cascade metrics on the overlap domain.
    ma_sub = means_3d[:, idx_a, :][:, in_ov]  # (n_genes, t_sub_len)
    mb_sub = means_3d[:, idx_b, :][:, in_ov]
    diff_sub = mb_sub - ma_sub
    abs_diff = np.abs(diff_sub)

    all_nan_diff = ~np.any(np.isfinite(abs_diff), axis=1)
    safe_abs_diff = np.where(np.isfinite(abs_diff), abs_diff, -np.inf)
    idx_max_abs = np.argmax(safe_abs_diff, axis=1)
    row_arange = np.arange(n_genes)

    max_signed_log2fc = np.where(
        all_nan_diff, np.nan, diff_sub[row_arange, idx_max_abs]
    ).astype(np.float64)
    max_abs_diff = np.where(
        all_nan_diff, np.nan, abs_diff[row_arange, idx_max_abs]
    ).astype(np.float64)
    t_max_diff = np.where(all_nan_diff, np.nan, t_sub[idx_max_abs]).astype(np.float64)

    onset_thresh = np.maximum(float(amplitude_thresh), 0.20 * np.nan_to_num(max_abs_diff, nan=0.0))
    t_onset = np.full(n_genes, np.nan, dtype=np.float64)
    above_onset = np.isfinite(abs_diff) & (abs_diff >= onset_thresh[:, None])
    has_onset = (~all_nan_diff) & (max_abs_diff >= float(amplitude_thresh)) & np.any(above_onset, axis=1)
    if np.any(has_onset):
        first_idx = np.argmax(above_onset[has_onset], axis=1)
        t_onset[has_onset] = t_sub[first_idx]

    all_nan_a = ~np.any(np.isfinite(ma_sub), axis=1)
    all_nan_b = ~np.any(np.isfinite(mb_sub), axis=1)
    idx_pk_a = np.argmax(np.where(np.isfinite(ma_sub), ma_sub, -np.inf), axis=1)
    idx_pk_b = np.argmax(np.where(np.isfinite(mb_sub), mb_sub, -np.inf), axis=1)
    t_peak_a = np.where(all_nan_a, np.nan, t_sub[idx_pk_a]).astype(np.float64)
    t_peak_b = np.where(all_nan_b, np.nan, t_sub[idx_pk_b]).astype(np.float64)
    delta_peak_time = np.where(
        np.isfinite(t_peak_a) & np.isfinite(t_peak_b), t_peak_b - t_peak_a, np.nan
    ).astype(np.float64)

    safe_diff = np.where(np.isfinite(diff_sub), diff_sub, 0.0)
    max_pos = np.max(np.where(np.isfinite(diff_sub), safe_diff, -np.inf), axis=1)
    max_neg = np.max(np.where(np.isfinite(diff_sub), -safe_diff, -np.inf), axis=1)
    amp_thr = float(amplitude_thresh)
    direction = np.full(n_genes, "none", dtype=object)
    is_bi = (~all_nan_diff) & (max_pos >= amp_thr) & (max_neg >= amp_thr)
    is_up_strong = (~all_nan_diff) & (max_pos >= amp_thr) & ~is_bi
    is_dn_strong = (~all_nan_diff) & (max_neg >= amp_thr) & ~is_bi
    direction[is_bi] = "biphasic"
    direction[is_up_strong] = "up"
    direction[is_dn_strong] = "down"
    fallback_sig = sig_mask & (direction == "none") & np.isfinite(max_signed_log2fc)
    direction[fallback_sig & (max_signed_log2fc > 0.0)] = "up"
    direction[fallback_sig & (max_signed_log2fc < 0.0)] = "down"

    return {
        "group_a": ga,
        "group_b": gb,
        "dtw_window": win,
        "phase_thresh": p_thresh,
        "amplitude_thresh": float(amplitude_thresh),
        "dtw_eval_domain": applied_domain,
        "dtw_overlap_range": dtw_overlap_range,
        "amplitude_shift": amp_shift,
        "phase_lag": phase_lag,
        "dtw_dist": dtw_dist,
        "raw_abc": raw_abc,
        "warp_reduction": warp_red,
        "signed_amplitude": signed_amp,
        "max_signed_log2fc": max_signed_log2fc,
        "t_max_diff": t_max_diff,
        "t_onset": t_onset,
        "t_peak_a": t_peak_a,
        "t_peak_b": t_peak_b,
        "delta_peak_time": delta_peak_time,
        "direction": direction,
        "regimes": regimes,
        "lag_profile": lag_profile,
        "diff_curve": diff_curve,
    }


def decompose_dynamics(
    adata: ad.AnnData,
    *,
    group_a: str | None = None,
    group_b: str | None = None,
    dtw_window: int | None = None,
    qval_thresh: float = 0.05,
    phase_thresh: float | None = None,
    amplitude_thresh: float = 0.25,
    use_qval_gate: bool = True,
    eval_domain: str = "overlap",
    key_added: str | None = None,
    copy: bool = False,
) -> ad.AnnData:
    """Decompose fitted group mean trajectories into amplitude shift vs phase lag via DTW.

    By default writes canonical slots ``.var["ltx_amplitude_shift"]``, ``.var["ltx_phase_lag"]``,
    ``.var["ltx_dtw_dist"]``, ``.var["ltx_regime"]``, and ``.varm["ltx_dtw_path"]``.
    Pass ``key_added="C_vs_A"`` to store additional pairwise comparisons in multi-group
    studies without overwriting the primary slots.
    """
    out = adata.copy() if copy else adata
    meta0 = out.uns.get("longitx", {})
    validate_adata(
        out,
        time_col=str(meta0.get("time_col", "time")),
        group_col=str(meta0.get("group_col", "group")),
        subject_col=str(meta0.get("subject_col", "subject_id")),
        require_results=True,
        strict_contiguous=False,
    )

    meta = out.uns["longitx"]
    groups: list[str] = list(meta["groups"])
    if len(groups) < 2:
        raise ValueError(
            "DTW shape decomposition requires >= 2 groups; "
            "for single-group time courses use ltx.tl.cluster_trajectories"
        )
    t_grid = np.ascontiguousarray(meta["eval_time_grid"], dtype=np.float64)
    t_len = len(t_grid)

    ga = str(group_a) if group_a is not None else str(meta.get("diff_group_a", groups[0]))
    gb = str(group_b) if group_b is not None else str(meta.get("diff_group_b", groups[1]))

    gm = np.asarray(out.varm["ltx_group_means"], dtype=np.float64)
    means_3d = gm.reshape(out.n_vars, len(groups), t_len)
    qvals = out.var["ltx_qval"].to_numpy(dtype=np.float64)

    dec = _decompose_from_means(
        means_3d,
        t_grid,
        groups,
        qvals,
        group_a=ga,
        group_b=gb,
        dtw_window=dtw_window,
        qval_thresh=qval_thresh,
        phase_thresh=phase_thresh,
        amplitude_thresh=amplitude_thresh,
        use_qval_gate=use_qval_gate,
        eval_domain=eval_domain,
        group_time_ranges=meta.get("group_time_ranges"),
    )

    prefix = f"ltx_{key_added}_" if key_added else "ltx_"
    out.var[f"{prefix}amplitude_shift"] = dec["amplitude_shift"]
    out.var[f"{prefix}phase_lag"] = dec["phase_lag"]
    out.var[f"{prefix}dtw_dist"] = dec["dtw_dist"]
    out.var[f"{prefix}raw_abc"] = dec["raw_abc"]
    out.var[f"{prefix}warp_reduction"] = dec["warp_reduction"]
    out.var[f"{prefix}signed_amplitude"] = dec["signed_amplitude"]
    out.var[f"{prefix}max_signed_log2fc"] = dec["max_signed_log2fc"]
    out.var[f"{prefix}t_max_diff"] = dec["t_max_diff"]
    out.var[f"{prefix}t_onset"] = dec["t_onset"]
    out.var[f"{prefix}t_peak_a"] = dec["t_peak_a"]
    out.var[f"{prefix}t_peak_b"] = dec["t_peak_b"]
    out.var[f"{prefix}delta_peak_time"] = dec["delta_peak_time"]
    out.var[f"{prefix}direction"] = pd.Series(dec["direction"], index=out.var_names, dtype="object")
    out.var[f"{prefix}regime"] = pd.Series(dec["regimes"], index=out.var_names, dtype="object")

    out.varm[f"{prefix}dtw_path"] = dec["lag_profile"]
    out.varm[f"{prefix}diff_curve"] = dec["diff_curve"]

    if key_added is None:
        out.uns["longitx"]["dtw_window"] = dec["dtw_window"]
        out.uns["longitx"]["dtw_group_a"] = dec["group_a"]
        out.uns["longitx"]["dtw_group_b"] = dec["group_b"]
        out.uns["longitx"]["phase_thresh"] = dec["phase_thresh"]
        out.uns["longitx"]["amplitude_thresh"] = dec["amplitude_thresh"]
        out.uns["longitx"]["dtw_eval_domain"] = dec["dtw_eval_domain"]
        if dec["dtw_overlap_range"] is not None:
            out.uns["longitx"]["dtw_overlap_range"] = dec["dtw_overlap_range"]
        validate_adata(
            out,
            time_col=str(meta.get("time_col", "time")),
            group_col=str(meta.get("group_col", "group")),
            subject_col=str(meta.get("subject_col", "subject_id")),
            require_shape=True,
            strict_contiguous=False,
        )
    else:
        pairwise = dict(out.uns["longitx"].get("dtw_pairwise", {}))
        pairwise[key_added] = {
            "group_a": dec["group_a"],
            "group_b": dec["group_b"],
            "dtw_window": dec["dtw_window"],
            "dtw_eval_domain": dec["dtw_eval_domain"],
            "dtw_overlap_range": dec["dtw_overlap_range"],
        }
        out.uns["longitx"]["dtw_pairwise"] = pairwise
    return out
