"""Small-multiples gene trajectory grid across genes and optional multiple contrasts."""

from __future__ import annotations

import math
from typing import Sequence

import anndata as ad
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ..schema import linear_unit_label, to_linear_values


def gene_grid(
    data: ad.AnnData | object,
    genes: Sequence[str],
    *,
    contrasts: Sequence[str] | None = None,
    scale: str = "log2",
    baseline_center: bool = False,
    covariate: str | None = None,
    ncols: int = 3,
    show_ci: bool = True,
    ci_mult: float = 1.96,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot a grid of gene trajectories (single-contrast or side-by-side multi-contrast)."""
    from ..results import LongitxResult

    if scale not in ("log2", "linear"):
        raise ValueError(f"scale must be 'log2' or 'linear', got '{scale}'")

    res = data if isinstance(data, LongitxResult) else LongitxResult.from_anndata(data)
    gene_list = [str(g) for g in genes]
    if not gene_list:
        raise ValueError("genes must be non-empty")
    if covariate is not None and covariate not in res.obs.columns:
        raise ValueError(f"covariate '{covariate}' not found in .obs")

    c_list = list(contrasts) if contrasts is not None else [res._default_contrast_name()]
    multi_contrast = len(c_list) > 1

    if multi_contrast:
        nrows = len(gene_list)
        n_cols = len(c_list)
        fig, axes = plt.subplots(
            nrows,
            n_cols,
            figsize=figsize or (4.4 * n_cols, 3.0 * nrows),
            squeeze=False,
        )
        panel_specs = [
            (r, c, gene_list[r], c_list[c]) for r in range(nrows) for c in range(n_cols)
        ]
    else:
        n_cols = max(1, min(int(ncols), len(gene_list)))
        nrows = int(math.ceil(len(gene_list) / n_cols))
        fig, axes = plt.subplots(
            nrows,
            n_cols,
            figsize=figsize or (4.4 * n_cols, 3.0 * nrows),
            squeeze=False,
        )
        panel_specs = [
            (i // n_cols, i % n_cols, g, c_list[0]) for i, g in enumerate(gene_list)
        ]
        # Hide unused axes
        for i in range(len(gene_list), nrows * n_cols):
            axes[i // n_cols, i % n_cols].set_visible(False)

    palette = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    )
    obs_df, _ = res.tidy_gene(gene_list, contrasts=c_list, baseline_center=False)
    has_obs = not obs_df.empty
    ann_df = (
        res.var_annotations
        if res.var_annotations is not None and not res.var_annotations.empty
        else (res.adata.var if res.adata is not None else None)
    )
    sym_map: dict[str, str] = {}
    if ann_df is not None:
        sym_col = next((col for col in ("symbol", "gene_name", "gene_symbol") if col in ann_df.columns), None)
        if sym_col is not None:
            for gid, sv in zip(ann_df.index.astype(str), ann_df[sym_col].to_numpy()):
                if sv is not None and str(sv) not in ("", "nan", "None"):
                    sym_map[gid] = str(sv)
    # Track bottom-most visible row in each column for outer x-axis labels
    bottom_row_for_col: dict[int, int] = {}
    for r, c, _, _ in panel_specs:
        if r > bottom_row_for_col.get(c, -1):
            bottom_row_for_col[c] = r

    for r, c, gname, cname in panel_specs:
        ax = axes[r, c]
        cr = res.contrasts[cname]
        traj = cr.trajectories
        t_col = str(cr.meta.get("time_col", "time"))
        g_col = str(cr.meta.get("group_col", "group"))
        s_col = str(cr.meta.get("subject_col", "subject_id"))
        transform_mode = str(cr.meta.get("transform", "log2"))
        prior = float(cr.meta.get("prior", 1.0))
        gene_tpm_scale = None
        if res.adata is not None and "ltx_tpm_scale" in res.adata.var.columns and gname in res.adata.var.index:
            sv = float(res.adata.var.loc[gname, "ltx_tpm_scale"])
            if np.isfinite(sv) and sv > 0.0:
                gene_tpm_scale = sv
        lin_label = linear_unit_label(cr.meta, has_tpm_scale=gene_tpm_scale is not None)
        lin_short = "TPM" if "TPM" in lin_label else "abundance"

        def _convert(arr: np.ndarray) -> np.ndarray:
            if scale == "linear":
                return to_linear_values(
                    arr,
                    transform=transform_mode,
                    prior=prior,
                    tpm_scale=np.array(gene_tpm_scale) if gene_tpm_scale is not None else None,
                )
            return arr

        color_map = {g: palette[i % len(palette)] for i, g in enumerate(traj.groups)}

        # Shade asynchronous extrapolation zones outside pairwise overlap
        t_grid = traj.time_grid
        gtr = cr.meta.get("group_time_ranges")
        ga_d, gb_d = str(traj.diff_groups[0]), str(traj.diff_groups[1])
        if isinstance(gtr, dict) and ga_d in gtr and gb_d in gtr and len(t_grid) > 1:
            t_lo, t_hi = float(t_grid[0]), float(t_grid[-1])
            ov_lo = max(float(gtr[ga_d][0]), float(gtr[gb_d][0]))
            ov_hi = min(float(gtr[ga_d][1]), float(gtr[gb_d][1]))
            if ov_lo > t_lo + 1e-9:
                ax.axvspan(t_lo, min(ov_lo, t_hi), color="#9ca3af", alpha=0.14, zorder=0)
            if ov_hi < t_hi - 1e-9:
                ax.axvspan(max(ov_hi, t_lo), t_hi, color="#9ca3af", alpha=0.14, zorder=0)

        if has_obs:
            g_obs = obs_df[obs_df["gene"] == gname]
            for sid in g_obs[s_col].astype(str).unique():
                sub = g_obs[g_obs[s_col].astype(str) == sid].sort_values(t_col)
                grp = str(sub[g_col].iloc[0])
                y_sub = _convert(sub["expr"].to_numpy(dtype=np.float64)).copy()
                if baseline_center and len(y_sub) > 0:
                    y_sub = y_sub - float(y_sub[0])
                ax.plot(
                    sub[t_col].to_numpy(dtype=np.float64),
                    y_sub,
                    color=color_map.get(grp, "#555555"),
                    alpha=0.30,
                    linewidth=0.9,
                    marker="o",
                    markersize=2.5,
                )

        if gname not in traj._gene_idx:
            raise KeyError(f"Gene '{gname}' not found in contrast '{cname}'")
        gi = traj._gene_idx[gname]
        for grp_i, grp in enumerate(traj.groups):
            col = color_map[grp]
            raw_mu = traj.means[gi, grp_i]
            mu_plot = _convert(raw_mu).copy()
            base_shift = float(mu_plot[0]) if (baseline_center and len(mu_plot) > 0) else 0.0
            if baseline_center and len(mu_plot) > 0:
                mu_plot = mu_plot - base_shift
            ax.plot(
                t_grid,
                mu_plot,
                color=col,
                linewidth=2.0,
                label=grp,
            )
            if show_ci and traj.se is not None:
                se_arr = traj.se[gi, grp_i]
                if np.all(np.isfinite(se_arr)):
                    ci_lo = _convert(raw_mu - ci_mult * se_arr) - base_shift
                    ci_hi = _convert(raw_mu + ci_mult * se_arr) - base_shift
                    ax.fill_between(
                        t_grid,
                        ci_lo,
                        ci_hi,
                        color=col,
                        alpha=0.14,
                        linewidth=0,
                    )

        if (
            covariate is not None
            and not res.obs.empty
            and covariate in res.obs.columns
            and t_col in res.obs.columns
            and g_col in res.obs.columns
        ):
            ax2 = ax.twinx()
            cov_obs = res.obs
            for grp in traj.groups:
                sub = cov_obs[cov_obs[g_col].astype(str) == grp]
                if sub.empty:
                    continue
                t_vals = sub[t_col].to_numpy(dtype=np.float64)
                p_vals = sub[covariate].to_numpy(dtype=np.float64)
                uniq_t = np.unique(t_vals)
                mean_p = [float(np.nanmean(p_vals[t_vals == ut])) for ut in uniq_t]
                ax2.plot(
                    uniq_t,
                    mean_p,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.65,
                    color=color_map[grp],
                )
            ax2.tick_params(axis="y", labelsize=7)

        qval = float(cr.stats.loc[gname, "ltx_qval"]) if "ltx_qval" in cr.stats.columns else np.nan
        reg = str(cr.stats.loc[gname, "ltx_regime"]) if "ltx_regime" in cr.stats.columns else ""
        sym = sym_map.get(gname, "")
        disp = f"{sym} ({gname})" if (sym and sym != gname) else gname
        head = f"{disp} [{cname}]" if multi_contrast else disp
        sub_txt = f"q={qval:.2g}" + (f" | {reg}" if reg else "")
        ax.set_title(f"{head}\n{sub_txt}", fontsize=9.0)
        if r == bottom_row_for_col.get(c):
            ax.set_xlabel(t_col.replace("_", " ").title(), fontsize=8.5)
        if c == 0:
            if scale == "linear":
                y_lbl = f"Δ {lin_short}" if baseline_center else lin_label
            else:
                y_lbl = "Δ Expression" if baseline_center else "Expression (log2)"
            ax.set_ylabel(y_lbl, fontsize=8.5)
        ax.grid(True, alpha=0.22)
        if r == 0 and c == 0:
            ax.legend(loc="best", fontsize=7.5, frameon=True)

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
