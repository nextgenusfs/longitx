"""Pathway-level longitudinal trajectory envelope and phase-lag distribution plot."""

from __future__ import annotations

from typing import Mapping, Sequence

import anndata as ad
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np


def pathway_trajectories(
    data: ad.AnnData | object,
    genes: Sequence[str] | None = None,
    *,
    pathway: str | None = None,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    contrast: str | None = None,
    scale: str = "log2",
    baseline_center: bool = False,
    zscore: bool | None = None,
    show_individual: bool = True,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot pathway member trajectories with group median + IQR envelope and phase-lag histogram."""
    from ..results import LongitxResult

    if scale not in ("log2", "linear"):
        raise ValueError(f"scale must be 'log2' or 'linear', got '{scale}'")
    use_zscore = (scale != "linear") if zscore is None else bool(zscore)

    res = data if isinstance(data, LongitxResult) else LongitxResult.from_anndata(data)
    cname = res._default_contrast_name(contrast)
    cr = res.contrasts[cname]
    traj = cr.trajectories
    time_col = str(cr.meta.get("time_col", "time"))

    if genes is None:
        if pathway is not None and gene_sets is not None and pathway in gene_sets:
            req_genes = list(gene_sets[pathway])
        else:
            raise ValueError("Provide either `genes` or both `pathway` and `gene_sets`.")
    else:
        req_genes = list(genes)

    present = [str(g) for g in req_genes if str(g) in traj._gene_idx]
    if not present:
        raise ValueError("None of the requested pathway genes were found in the result.")

    g_idx = np.array([traj._gene_idx[g] for g in present], dtype=int)
    t_grid = traj.time_grid
    groups = list(traj.groups)
    sub_means = traj.means[g_idx].copy()  # (m, G, T)

    if scale == "linear" and str(cr.meta.get("transform", "log2")) == "log2":
        prior = float(cr.meta.get("prior", 1.0))
        sub_means = np.maximum(0.0, np.power(2.0, np.clip(sub_means, -50.0, 50.0)) - prior)
    if baseline_center:
        sub_means = sub_means - sub_means[:, :, :1]

    if use_zscore:
        flat = sub_means.reshape(len(present), -1)
        mu = np.nanmean(flat, axis=1, keepdims=True)
        sd = np.nanstd(flat, axis=1, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        sub_means = ((flat - mu) / sd).reshape(sub_means.shape)

    has_lag = "ltx_phase_lag" in cr.stats.columns
    if has_lag:
        fig, (ax, ax_lag) = plt.subplots(
            2,
            1,
            figsize=figsize or (7.6, 6.0),
            gridspec_kw={"height_ratios": [2.2, 1.0]},
        )
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize or (7.6, 4.2))
        ax_lag = None

    # Shade asynchronous extrapolation zones outside pairwise overlap
    gtr = cr.meta.get("group_time_ranges")
    ga_d, gb_d = str(traj.diff_groups[0]), str(traj.diff_groups[1])
    if isinstance(gtr, dict) and ga_d in gtr and gb_d in gtr and len(t_grid) > 1:
        t_lo, t_hi = float(t_grid[0]), float(t_grid[-1])
        ov_lo = max(float(gtr[ga_d][0]), float(gtr[gb_d][0]))
        ov_hi = min(float(gtr[ga_d][1]), float(gtr[gb_d][1]))
        if ov_lo > t_lo + 1e-9:
            ax.axvspan(t_lo, min(ov_lo, t_hi), color="#9ca3af", alpha=0.14, zorder=0, label="extrapolated")
        if ov_hi < t_hi - 1e-9:
            ax.axvspan(
                max(ov_hi, t_lo),
                t_hi,
                color="#9ca3af",
                alpha=0.14,
                zorder=0,
                label="extrapolated" if ov_lo <= t_lo + 1e-9 else None,
            )

    palette = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    )
    for gi, gname in enumerate(groups):
        col = palette[gi % len(palette)]
        mat_g = sub_means[:, gi, :]  # (m, T)
        if show_individual:
            for row in mat_g:
                ax.plot(t_grid, row, color=col, alpha=0.18, linewidth=0.9)
        med = np.nanmedian(mat_g, axis=0)
        q25 = np.nanpercentile(mat_g, 25, axis=0)
        q75 = np.nanpercentile(mat_g, 75, axis=0)
        ax.plot(t_grid, med, color=col, linewidth=2.5, label=f"{gname} (median)")
        ax.fill_between(t_grid, q25, q75, color=col, alpha=0.18, linewidth=0)

    title = f"Pathway Trajectories: {pathway} (n={len(present)})" if pathway else f"Gene-Set Trajectories (n={len(present)})"
    ax.set_title(title)
    if use_zscore:
        y_lbl = "Z-scored fitted expression"
    elif scale == "linear":
        y_lbl = "Δ TPM (baseline-centered)" if baseline_center else "Normalized TPM"
    else:
        y_lbl = "Δ Expression (baseline-centered)" if baseline_center else "Fitted expression (log2)"
    ax.set_ylabel(y_lbl)
    ax.set_xlabel(time_col.replace("_", " ").title())
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    if ax_lag is not None:
        lags = cr.stats.loc[present, "ltx_phase_lag"].to_numpy(dtype=np.float64)
        lags_valid = lags[np.isfinite(lags)]
        if len(lags_valid) > 0:
            ax_lag.hist(lags_valid, bins=min(20, max(5, len(lags_valid) // 2)), color="#3b82f6", alpha=0.72, edgecolor="#ffffff")
            med_lag = float(np.median(lags_valid))
            ax_lag.axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)
            ax_lag.axvline(med_lag, color="#dc2626", linestyle="--", linewidth=1.6, label=f"median lag={med_lag:+.2f}")
            ax_lag.legend(loc="best", fontsize=8, frameon=True)
        ax_lag.set_xlabel("Gene Phase Lag (DTW time shift)")
        ax_lag.set_ylabel("Gene count")
        ax_lag.grid(True, alpha=0.25)

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
