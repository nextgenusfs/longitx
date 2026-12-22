"""Dynamics map (phase lag vs amplitude shift) visualization."""

from __future__ import annotations

from typing import Mapping, Sequence

import anndata as ad
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ..schema import validate_adata

_REGIME_COLORS = {
    "amplitude": "#d62728",
    "timing": "#1f77b4",
    "both": "#9467bd",
    "omnibus": "#d97706",
    "null": "#9e9e9e",
}


def dynamics_map(
    adata: ad.AnnData | object,
    *,
    contrast: str | None = None,
    color_by: str = "regime",
    kind: str = "scatter",
    pathways: Mapping[str, Sequence[str]] | None = None,
    top_n_labels: int = 8,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot phase lag vs amplitude shift across genes as a scatter plot or 2D heatmap."""
    from ..results import LongitxResult

    if isinstance(adata, LongitxResult):
        cname = adata._default_contrast_name(contrast)
        cr = adata.contrasts[cname]
        stats_df = cr.stats
        required_cols = {"ltx_phase_lag", "ltx_amplitude_shift", "ltx_qval", "ltx_regime"}
        missing_cols = required_cols - set(stats_df.columns)
        if missing_cols:
            raise ValueError(
                f"Contrast '{cname}' is missing shape columns {sorted(missing_cols)}; "
                "run decompose_contrast() first."
            )
        var_names = list(stats_df.index.astype(str))
        phase = stats_df["ltx_phase_lag"].to_numpy(dtype=np.float64)
        amp = stats_df["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
        qvals = stats_df["ltx_qval"].to_numpy(dtype=np.float64)
        fstats = stats_df["ltx_de_stat"].to_numpy(dtype=np.float64) if "ltx_de_stat" in stats_df.columns else np.full(len(var_names), np.nan)
        regimes = stats_df["ltx_regime"].astype(str).to_numpy()
        diff_ga, diff_gb = str(cr.trajectories.diff_groups[0]), str(cr.trajectories.diff_groups[1])
        ann_df = adata.var_annotations if adata.var_annotations is not None else (adata.adata.var if adata.adata is not None else None)
    else:
        meta0 = adata.uns.get("longitx", {})
        validate_adata(
            adata,
            time_col=str(meta0.get("time_col", "time")),
            group_col=str(meta0.get("group_col", "group")),
            subject_col=str(meta0.get("subject_col", "subject_id")),
            require_shape=True,
            strict_contiguous=False,
        )
        var_names = list(adata.var_names.astype(str))
        phase = adata.var["ltx_phase_lag"].to_numpy(dtype=np.float64)
        amp = adata.var["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
        qvals = adata.var["ltx_qval"].to_numpy(dtype=np.float64)
        fstats = adata.var["ltx_de_stat"].to_numpy(dtype=np.float64) if "ltx_de_stat" in adata.var.columns else np.full(len(var_names), np.nan)
        regimes = adata.var["ltx_regime"].astype(str).to_numpy()
        groups_meta = list(meta0.get("groups", []))
        diff_ga = str(meta0.get("dtw_group_a", meta0.get("diff_group_a", groups_meta[0] if groups_meta else "")))
        diff_gb = str(meta0.get("dtw_group_b", meta0.get("diff_group_b", groups_meta[1] if len(groups_meta) > 1 else diff_ga)))
        ann_df = adata.var

    display_names = list(var_names)
    if ann_df is not None:
        sym_col = next((c for c in ("symbol", "gene_name", "gene_symbol") if c in ann_df.columns), None)
        if sym_col is not None:
            aligned = ann_df[sym_col].reindex(var_names)
            display_names = [
                str(sv) if (sv is not None and str(sv) not in ("", "nan", "None")) else gid
                for gid, sv in zip(var_names, aligned.to_numpy())
            ]
    if kind not in ("scatter", "heatmap"):
        raise ValueError(f"kind must be 'scatter' or 'heatmap', got '{kind}'")

    valid = np.isfinite(phase) & np.isfinite(amp)

    fig, ax = plt.subplots(figsize=figsize or (7.2, 5.2))

    if kind == "heatmap":
        h = ax.hist2d(phase[valid], amp[valid], bins=30, cmap="viridis")
        fig.colorbar(h[3], ax=ax, label="Gene count")
        ax.set_title("Dynamics Map Density: Phase Lag vs Amplitude Shift")
    else:
        if color_by == "regime":
            for reg in ("null", "omnibus", "amplitude", "timing", "both"):
                mask = valid & (regimes == reg)
                if np.any(mask):
                    ax.scatter(
                        phase[mask],
                        amp[mask],
                        s=22 if reg == "null" else 34,
                        alpha=0.45 if reg == "null" else 0.85,
                        color=_REGIME_COLORS[reg],
                        label=f"{reg} ({int(np.sum(mask))})",
                        edgecolors="none",
                    )
            ax.legend(title="Regime", loc="best", fontsize=8.5, frameon=True)
        elif color_by == "qval":
            neg_log_q = -np.log10(np.clip(qvals[valid], 1e-300, 1.0))
            sc = ax.scatter(
                phase[valid],
                amp[valid],
                c=neg_log_q,
                cmap="magma",
                s=28,
                alpha=0.85,
                edgecolors="none",
            )
            fig.colorbar(sc, ax=ax, label="-log10(q-value)")
        elif color_by == "fstat":
            sc = ax.scatter(
                phase[valid],
                amp[valid],
                c=fstats[valid],
                cmap="viridis",
                s=28,
                alpha=0.85,
                edgecolors="none",
            )
            fig.colorbar(sc, ax=ax, label="Moderated F-statistic")
        elif color_by == "pathway" and pathways is not None:
            pw_labels = np.full(len(var_names), "other", dtype=object)
            name_to_idx = {g: i for i, g in enumerate(var_names)}
            for pw_name, genes in pathways.items():
                for g in genes:
                    if g in name_to_idx:
                        pw_labels[name_to_idx[g]] = pw_name
            bg_mask = valid & (pw_labels == "other")
            if np.any(bg_mask):
                ax.scatter(
                    phase[bg_mask], amp[bg_mask], s=18, alpha=0.25, color="#aaaaaa", label="other"
                )
            palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4", "#d62728"])
            for pi, pw_name in enumerate(pathways.keys()):
                mask = valid & (pw_labels == pw_name)
                if np.any(mask):
                    ax.scatter(
                        phase[mask],
                        amp[mask],
                        s=36,
                        alpha=0.85,
                        color=palette[pi % len(palette)],
                        label=f"{pw_name} ({int(np.sum(mask))})",
                    )
            ax.legend(title="Pathway", loc="best", fontsize=8, frameon=True)
        else:
            raise ValueError(
                f"color_by must be 'regime', 'qval', 'fstat', or 'pathway' (with pathways mapping), got '{color_by}'"
            )

        # Annotate top genes by combined magnitude among significant hits
        if top_n_labels > 0:
            p_span = max(float(np.nanstd(phase[valid])), 1e-6)
            a_span = max(float(np.nanstd(amp[valid])), 1e-6)
            score = np.where(valid, (np.abs(phase) / p_span) + (amp / a_span), -1.0)
            sig_idx = np.where(valid & (regimes != "null"))[0]
            pool = sig_idx if len(sig_idx) > 0 else np.where(valid)[0]
            top_idx = pool[np.argsort(score[pool])[::-1][:top_n_labels]]
            for idx in top_idx:
                ax.annotate(
                    str(display_names[idx]),
                    (phase[idx], amp[idx]),
                    fontsize=7.2,
                    xytext=(4, 3),
                    textcoords="offset points",
                    alpha=0.85,
                )

        ax.set_title("Dynamics Map: Phase Lag vs Amplitude Shift")

    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    if diff_ga and diff_gb and diff_ga != diff_gb:
        ax.set_xlabel(f"Phase Lag (DTW time shift; + = later in {diff_gb} vs {diff_ga})")
    else:
        ax.set_xlabel("Phase Lag (DTW time shift)")
    ax.set_ylabel("Amplitude Shift (warped |Δ expression|)")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
