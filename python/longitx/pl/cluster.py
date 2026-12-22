"""Multi-panel visualization of longitudinal expression-pattern clusters."""

from __future__ import annotations

import math

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ..schema import linear_unit_label, to_linear_values
from ..tl.cluster import ClusterResult


def clusters(
    cluster_result: ClusterResult,
    *,
    scale: str = "zscore",
    zero_baseline: bool = True,
    max_members: int = 150,
    top_n_labels: int = 3,
    ncols: int = 3,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot temporal expression-pattern modules with centroid curve, IQR ribbon, and top hits."""
    if scale not in ("zscore", "log2", "linear"):
        raise ValueError(f"scale must be 'zscore', 'log2', or 'linear', got '{scale}'")

    assign = cluster_result.assignments
    summary = cluster_result.summary
    if assign.empty or summary.empty:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.text(0.5, 0.5, "No genes matched clustering filters", ha="center", va="center")
        ax.axis("off")
        return fig

    n_panels = len(summary)
    cols = max(1, min(int(ncols), n_panels))
    rows = int(math.ceil(n_panels / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=figsize or (4.1 * cols, 3.1 * rows),
        squeeze=False,
    )

    t_grid = np.asarray(cluster_result.time_grid, dtype=np.float64)
    is_joint = cluster_result.mode == "joint"
    x_vals = np.arange(len(t_grid), dtype=np.float64) if is_joint else t_grid

    lin_label = linear_unit_label(
        {"expression_unit": cluster_result.expression_unit},
        has_tpm_scale=cluster_result.tpm_scale is not None,
    )

    def _convert(mat: np.ndarray) -> np.ndarray:
        if scale == "zscore":
            return mat
        if scale == "linear" and cluster_result.mode != "diff":
            return to_linear_values(
                mat,
                transform=cluster_result.transform,
                prior=cluster_result.prior,
                tpm_scale=cluster_result.tpm_scale,
            )
        return mat

    base_mat = cluster_result.curves_z if scale == "zscore" else _convert(cluster_result.curves_raw)
    palette = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    )

    for pi, (_, srow) in enumerate(summary.iterrows()):
        ax = axes[pi // cols][pi % cols]
        cid = str(srow["cluster_id"])
        clbl = str(srow["cluster_label"])
        mask = (assign["cluster_id"] == cid).to_numpy()
        sub_df = assign.loc[mask]
        mat = base_mat[mask]
        color = "#6b7280" if cid == "C0" else palette[pi % len(palette)]

        if len(mat) > 0:
            # Plot up to max_members faint individual curves (prioritizing top ranked genes)
            show_n = min(len(mat), int(max_members))
            for i in range(show_n):
                ax.plot(x_vals, mat[i], color=color, alpha=0.14, linewidth=0.9)

            med = np.nanmedian(mat, axis=0)
            q25 = np.nanpercentile(mat, 25, axis=0)
            q75 = np.nanpercentile(mat, 75, axis=0)
            ax.fill_between(x_vals, q25, q75, color=color, alpha=0.22, linewidth=0)
            ax.plot(x_vals, med, color=color, linewidth=2.4)

            if scale == "zscore":
                if cid == "C0":
                    y_lo = min(-2.5, float(np.nanmin(mat)) - 0.15)
                    y_hi = max(2.5, float(np.nanmax(mat)) + 0.15)
                    ax.set_ylim(y_lo, y_hi)
            elif cluster_result.mode == "diff":
                ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
                if zero_baseline:
                    lo0 = min(0.0, float(np.nanmin(mat)))
                    hi0 = max(0.0, float(np.nanmax(mat)))
                    pad = max((hi0 - lo0) * 0.12, 0.1)
                    y_lo = min(lo0 - pad, -0.5)
                    y_hi = max(hi0 + pad, 0.5)
                    ax.set_ylim(y_lo, y_hi)
            elif zero_baseline:
                if scale == "linear":
                    hi = float(np.nanmax(mat))
                    hi = hi if np.isfinite(hi) else 1.0
                    ax.set_ylim(0.0, max(hi * 1.12, 1.0))
                elif scale == "log2":
                    lo = float(np.nanmin(mat))
                    hi = float(np.nanmax(mat))
                    if np.isfinite(lo) and np.isfinite(hi):
                        pad = max((hi - lo) * 0.12, 0.2)
                        y_lo = lo - pad
                        y_hi = hi + pad
                        if y_hi - y_lo < 2.0:
                            mid = 0.5 * (lo + hi)
                            y_lo = mid - 1.0
                            y_hi = mid + 1.0
                            if lo >= 0.0 and y_lo < 0.0:
                                y_lo = 0.0
                                y_hi = max(hi + 0.2, 2.0)
                        ax.set_ylim(y_lo, y_hi)

        if scale == "zscore":
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)

        # Highlight top exemplar labels in subtitle
        top_names = []
        for _, r in sub_df.head(top_n_labels).iterrows():
            sym = r.get("symbol", "")
            top_names.append(str(sym) if sym else str(r["gene"]))
        top_txt = ", ".join(top_names)
        pk_t = float(srow["peak_time"])
        pk_str = f"{pk_t:.0f}" if abs(pk_t - round(pk_t)) < 0.05 else f"{pk_t:.1f}"
        ax.set_title(
            f"{clbl} (n={int(srow['n_genes'])})\npeak≈{pk_str} | top: {top_txt}",
            fontsize=8.8,
        )
        ax.grid(True, alpha=0.22)
        if pi % cols == 0:
            if scale == "zscore":
                ylab = "Centered log2" if cid == "C0" else "Z-score"
            elif cluster_result.mode == "diff":
                ylab = "log2FC difference"
            else:
                ylab = lin_label if scale == "linear" else "Expression (log2)"
            ax.set_ylabel(ylab, fontsize=8.5)
        if pi // cols == rows - 1:
            ax.set_xlabel("Time index" if is_joint else "Time", fontsize=8.5)

    for pi in range(n_panels, rows * cols):
        axes[pi // cols][pi % cols].axis("off")

    grp_tag = f" ({cluster_result.group})" if cluster_result.group else ""
    fig.suptitle(
        f"Expression Pattern Clusters — mode={cluster_result.mode}{grp_tag} | ranked by {cluster_result.rank_by}",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
