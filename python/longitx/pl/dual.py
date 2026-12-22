"""Dual-contrast attenuation scatter plot comparing any two longitudinal models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from ..results import LongitxResult
    from ..tl.de import DualContrastResult

_DUAL_COLORS = {
    "persistent": "#7c3aed",
    "covariate_explained": "#d97706",
    "only_in_a": "#d97706",
    "masked": "#0284c7",
    "only_in_b": "#0284c7",
    "null": "#9ca3af",
}


def dual_contrast(
    data: DualContrastResult | LongitxResult,
    *,
    contrast_a: str = "total",
    contrast_b: str = "adjusted",
    metric: str = "stat",
    qval_thresh: float = 0.05,
    top_n_labels: int = 10,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Scatter of gene-level statistics or ``-log10(qval)`` between two contrasts."""
    from ..results import LongitxResult

    if metric not in ("stat", "neg_log10_qval"):
        raise ValueError(f"metric must be 'stat' or 'neg_log10_qval', got '{metric}'")

    if isinstance(data, LongitxResult):
        comp = data.compare(contrast_a, contrast_b, qval_thresh=qval_thresh)
        stat_a = comp["a_stat"].to_numpy(dtype=np.float64)
        stat_b = comp["b_stat"].to_numpy(dtype=np.float64)
        q_a = comp["a_qval"].to_numpy(dtype=np.float64)
        q_b = comp["b_qval"].to_numpy(dtype=np.float64)
        label_a, label_b = contrast_a, contrast_b
        ann_df = (
            data.var_annotations
            if data.var_annotations is not None and not data.var_annotations.empty
            else (data.adata.var if data.adata is not None else None)
        )
    else:
        comp = data.comparison
        stat_a = comp["total_stat"].to_numpy(dtype=np.float64)
        stat_b = comp["adj_stat"].to_numpy(dtype=np.float64)
        q_a = comp["total_qval"].to_numpy(dtype=np.float64)
        q_b = comp["adj_qval"].to_numpy(dtype=np.float64)
        label_a, label_b = "total", "adjusted"
        ann_df = data.total.var

    disp_names = [str(g) for g in comp.index]
    if ann_df is not None:
        sym_col = next((c for c in ("symbol", "gene_name", "gene_symbol") if c in ann_df.columns), None)
        if sym_col is not None:
            aligned = ann_df[sym_col].reindex(comp.index)
            disp_names = [
                str(sv) if (sv is not None and str(sv) not in ("", "nan", "None")) else gid
                for gid, sv in zip(disp_names, aligned.to_numpy())
            ]

    if metric == "stat":
        x = stat_a
        y = stat_b
        axis_label = "Moderated F-statistic"
    else:
        x = -np.log10(np.clip(q_a, 1e-300, 1.0))
        y = -np.log10(np.clip(q_b, 1e-300, 1.0))
        axis_label = "-log10(q-value)"

    regimes = comp["dual_regime"].astype(str).to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)

    fig, ax = plt.subplots(figsize=figsize or (6.8, 5.6))
    for reg in ("null", "covariate_explained", "only_in_a", "masked", "only_in_b", "persistent"):
        mask = valid & (regimes == reg)
        if np.any(mask):
            ax.scatter(
                x[mask],
                y[mask],
                s=20 if reg == "null" else 34,
                alpha=0.4 if reg == "null" else 0.85,
                color=_DUAL_COLORS.get(reg, "#4b5563"),
                label=f"{reg} ({int(np.sum(mask))})",
                edgecolors="none",
            )

    if np.any(valid):
        lo = float(min(np.min(x[valid]), np.min(y[valid])))
        hi = float(max(np.max(x[valid]), np.max(y[valid])))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#4b5563", linewidth=1.1, label="y = x")
        if metric == "neg_log10_qval":
            thr = -np.log10(qval_thresh)
            ax.axvline(thr, color="#6b7280", linestyle=":", linewidth=0.9)
            ax.axhline(thr, color="#6b7280", linestyle=":", linewidth=0.9)

        if top_n_labels > 0:
            mag = np.where(valid, np.maximum(x, y) + np.abs(x - y), -1.0)
            pool = np.where(valid & (regimes != "null"))[0]
            if len(pool) == 0:
                pool = np.where(valid)[0]
            top_idx = pool[np.argsort(mag[pool])[::-1][:top_n_labels]]
            for idx in top_idx:
                ax.annotate(
                    disp_names[idx],
                    (x[idx], y[idx]),
                    fontsize=7.2,
                    xytext=(4, 3),
                    textcoords="offset points",
                    alpha=0.85,
                )

    ax.set_xlabel(f"{label_a} ({axis_label})")
    ax.set_ylabel(f"{label_b} ({axis_label})")
    ax.set_title(f"Dual-Contrast Comparison: {label_a} vs {label_b}")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
