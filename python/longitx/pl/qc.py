"""QC diagnostics for variance moderation, ICC distribution, and status breakdown."""

from __future__ import annotations

import anndata as ad
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ..schema import ensure_contiguous_f64, validate_adata


def qc_variance(
    adata: ad.AnnData | object,
    *,
    contrast: str | None = None,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot mean-variance moderation diagnostics, ICC distribution, and gene status counts."""
    from ..results import LongitxResult

    if isinstance(adata, LongitxResult):
        cname = adata._default_contrast_name(contrast)
        cr = adata.contrasts[cname]
        stats_df = cr.stats
        meta0 = cr.meta
        if "ltx_gene_mean" in stats_df.columns:
            gene_means = stats_df["ltx_gene_mean"].to_numpy(dtype=np.float64)
        elif adata.adata is not None:
            x = ensure_contiguous_f64(adata.adata.X, strict=False, prefer="F", name="adata.X")
            gene_means = np.nanmean(x, axis=0)
        else:
            gene_means = np.nanmean(cr.trajectories.means, axis=(1, 2))
    else:
        meta0 = adata.uns.get("longitx", {})
        validate_adata(
            adata,
            time_col=str(meta0.get("time_col", "time")),
            group_col=str(meta0.get("group_col", "group")),
            subject_col=str(meta0.get("subject_col", "subject_id")),
            require_results=True,
            strict_contiguous=False,
        )
        stats_df = adata.var
        if "ltx_gene_mean" in stats_df.columns:
            gene_means = stats_df["ltx_gene_mean"].to_numpy(dtype=np.float64)
        else:
            x = ensure_contiguous_f64(adata.X, strict=False, prefer="F", name="adata.X")
            gene_means = np.nanmean(x, axis=0)

    raw_var = stats_df["ltx_reml_sigma2_e"].to_numpy(dtype=np.float64)
    eb_var = stats_df["ltx_eb_var"].to_numpy(dtype=np.float64)
    sig_u = stats_df["ltx_reml_sigma2_u"].to_numpy(dtype=np.float64)
    statuses = stats_df["ltx_status"].astype(str).value_counts()

    fig, axes = plt.subplots(1, 3, figsize=figsize or (12.5, 3.8))

    # 1. Mean-variance trend (raw vs EB moderated)
    valid = np.isfinite(gene_means) & np.isfinite(raw_var) & (raw_var > 0)
    axes[0].scatter(
        gene_means[valid], np.log2(raw_var[valid]), s=10, alpha=0.35, color="#6b7280", label="raw REML"
    )
    valid_eb = np.isfinite(gene_means) & np.isfinite(eb_var) & (eb_var > 0)
    axes[0].scatter(
        gene_means[valid_eb], np.log2(eb_var[valid_eb]), s=10, alpha=0.55, color="#2563eb", label="EB moderated"
    )
    axes[0].set_xlabel("Mean expression")
    axes[0].set_ylabel("log2(residual variance)")
    axes[0].set_title("Mean-Variance & EB Shrinkage")
    axes[0].legend(fontsize=8, frameon=True)
    axes[0].grid(True, alpha=0.25)

    # 2. Subject-level ICC histogram
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = sig_u / (sig_u + raw_var)
    icc_valid = icc[np.isfinite(icc)]
    axes[1].hist(icc_valid, bins=20, range=(0.0, 1.0), color="#0d9488", edgecolor="#ffffff", alpha=0.85)
    cons_icc = float(meta0.get("consensus_icc", np.nan))
    if np.isfinite(cons_icc):
        axes[1].axvline(cons_icc, color="#dc2626", linestyle="--", linewidth=1.6, label=f"median={cons_icc:.2f}")
        axes[1].legend(fontsize=8, frameon=True)
    axes[1].set_xlabel("ICC = σ²_u / (σ²_u + σ²_e)")
    axes[1].set_ylabel("Gene count")
    axes[1].set_title("Random-Effect ICC Distribution")
    axes[1].grid(True, alpha=0.25)

    # 3. Gene status breakdown
    colors = {
        "ok": "#16a34a",
        "underpowered_n": "#d97706",
        "boundary_var": "#dc2626",
        "low_expr": "#6b7280",
    }
    labels = list(statuses.index)
    vals = [int(statuses[k]) for k in labels]
    axes[2].bar(labels, vals, color=[colors.get(k, "#4b5563") for k in labels], alpha=0.9)
    axes[2].set_ylabel("Gene count")
    axes[2].set_title("Gene Status Flags")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
