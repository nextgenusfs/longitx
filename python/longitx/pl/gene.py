"""Diagnostic gene trajectory plotting with confidence ribbons and optional covariate overlay."""

from __future__ import annotations

import anndata as ad
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ..schema import linear_unit_label, to_linear_values, validate_adata


def gene(
    adata: ad.AnnData | object,
    gene: str,
    *,
    contrast: str | None = None,
    scale: str = "log2",
    baseline_center: bool = False,
    covariate: str | None = None,
    diff_groups: tuple[str, str] | None = None,
    show_diff: bool = True,
    show_ci: bool = True,
    ci_mult: float = 1.96,
    figsize: tuple[float, float] | None = None,
    save: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot subject/run spaghetti lines, fitted group means with SE ribbons, and optional covariate.

    Set ``scale="linear"`` to invert ``log2(norm_TPM + prior)`` back to normalized TPM
    (including asymmetric back-transformed confidence ribbons and ``Δ TPM`` difference curves).
    """
    from ..results import LongitxResult

    if scale not in ("log2", "linear"):
        raise ValueError(f"scale must be 'log2' or 'linear', got '{scale}'")

    if isinstance(adata, LongitxResult):
        cname = adata._default_contrast_name(contrast)
        cr = adata.contrasts[cname]
        traj = cr.trajectories
        meta = cr.meta
        time_col = str(meta.get("time_col", "time"))
        group_col = str(meta.get("group_col", "group"))
        subject_col = str(meta.get("subject_col", "subject_id"))
        if gene not in traj._gene_idx:
            raise KeyError(f"Gene '{gene}' not found in contrast '{cname}'")
        g_idx = traj._gene_idx[gene]
        groups: list[str] = list(traj.groups)
        t_grid = np.asarray(traj.time_grid, dtype=np.float64)
        gm_gene = traj.means[g_idx]  # (n_groups, T)
        gse_gene = traj.se[g_idx] if traj.se is not None else None
        stats_df = cr.stats
        obs_df = adata.obs
        sym_val = ""
        alias_val = ""
        ann_df = adata.var_annotations if adata.var_annotations is not None else (adata.adata.var if adata.adata is not None else None)
        if ann_df is not None and gene in ann_df.index:
            for sc in ("symbol", "gene_name", "gene_symbol"):
                if sc in ann_df.columns:
                    v = ann_df.loc[gene, sc]
                    if v is not None and str(v) not in ("", "nan", "None"):
                        sym_val = str(v)
                        break
            for ac in ("alias", "aliases", "Alias"):
                if ac in ann_df.columns:
                    v = ann_df.loc[gene, ac]
                    if v is not None and str(v) not in ("", "nan", "None"):
                        alias_val = str(v)
                        break
        if adata.adata is not None:
            x_col = adata.adata.X[:, int(adata.adata.var_names.get_loc(gene))]
            if hasattr(x_col, "toarray"):
                y_all = np.asarray(x_col.toarray(), dtype=np.float64).ravel()
            else:
                y_all = np.asarray(x_col, dtype=np.float64).ravel()
            obs_df = adata.adata.obs
            gene_tpm_scale = (
                float(adata.adata.var.loc[gene, "ltx_tpm_scale"])
                if "ltx_tpm_scale" in adata.adata.var.columns
                else None
            )
        else:
            y_all = None
            gene_tpm_scale = None
    else:
        meta0 = adata.uns.get("longitx", {})
        time_col = str(meta0.get("time_col", "time"))
        group_col = str(meta0.get("group_col", "group"))
        subject_col = str(meta0.get("subject_col", "subject_id"))
        validate_adata(
            adata,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            require_results=True,
            strict_contiguous=False,
        )
        if gene not in adata.var_names:
            raise KeyError(f"Gene '{gene}' not found in adata.var_names")
        g_idx = int(adata.var_names.get_loc(gene))
        meta = adata.uns["longitx"]
        groups = list(meta["groups"])
        t_grid = np.asarray(meta["eval_time_grid"], dtype=np.float64)
        t_len = len(t_grid)
        gm_gene = np.asarray(adata.varm["ltx_group_means"], dtype=np.float64)[g_idx].reshape(
            len(groups), t_len
        )
        gse_gene = (
            np.asarray(adata.varm["ltx_group_se"], dtype=np.float64)[g_idx].reshape(
                len(groups), t_len
            )
            if "ltx_group_se" in adata.varm
            else None
        )
        stats_df = adata.var
        obs_df = adata.obs
        sym_val = ""
        alias_val = ""
        for sc in ("symbol", "gene_name", "gene_symbol"):
            if sc in adata.var.columns:
                v = adata.var[sc].iloc[g_idx]
                if v is not None and str(v) not in ("", "nan", "None"):
                    sym_val = str(v)
                    break
        for ac in ("alias", "aliases", "Alias"):
            if ac in adata.var.columns:
                v = adata.var[ac].iloc[g_idx]
                if v is not None and str(v) not in ("", "nan", "None"):
                    alias_val = str(v)
                    break
        x_col = adata.X[:, g_idx]
        if hasattr(x_col, "toarray"):
            y_all = np.asarray(x_col.toarray(), dtype=np.float64).ravel()
        else:
            y_all = np.asarray(x_col, dtype=np.float64).ravel()
        gene_tpm_scale = (
            float(adata.var["ltx_tpm_scale"].iloc[g_idx])
            if "ltx_tpm_scale" in adata.var.columns
            else None
        )

    has_obs_cols = (
        not obs_df.empty
        and time_col in obs_df.columns
        and group_col in obs_df.columns
        and subject_col in obs_df.columns
    )
    if has_obs_cols:
        obs_t = obs_df[time_col].to_numpy(dtype=np.float64)
        obs_g = obs_df[group_col].astype(str).to_numpy()
        obs_s = obs_df[subject_col].astype(str).to_numpy()
    else:
        obs_t = np.empty(0, dtype=np.float64)
        obs_g = np.empty(0, dtype=object)
        obs_s = np.empty(0, dtype=object)

    has_tpm_scale = gene_tpm_scale is not None and np.isfinite(gene_tpm_scale) and gene_tpm_scale > 0.0
    lin_label = linear_unit_label(meta, has_tpm_scale=has_tpm_scale)
    lin_short = "TPM" if "TPM" in lin_label else "abundance"
    transform_mode = str(meta.get("transform", "log2"))
    prior = float(meta.get("prior", 1.0))

    def _convert(arr: np.ndarray) -> np.ndarray:
        if scale == "linear":
            return to_linear_values(
                arr,
                transform=transform_mode,
                prior=prior,
                tpm_scale=np.array(gene_tpm_scale) if has_tpm_scale else None,
            )
        return arr

    if y_all is not None and has_obs_cols:
        y_conv = _convert(y_all)
        if baseline_center:
            y_plot = y_conv.copy()
            for sid in np.unique(obs_s):
                mask = obs_s == sid
                t_min_idx = np.argmin(obs_t[mask])
                bval = float(y_conv[mask][t_min_idx])
                y_plot[mask] -= bval
        else:
            y_plot = y_conv
    else:
        y_plot = None

    if diff_groups is not None:
        ga, gb = str(diff_groups[0]), str(diff_groups[1])
    else:
        ga = str(meta.get("dtw_group_a", meta.get("diff_group_a", groups[0])))
        gb_def = groups[1] if len(groups) > 1 else groups[0]
        gb = str(meta.get("dtw_group_b", meta.get("diff_group_b", gb_def)))
    if ga not in groups or gb not in groups:
        ga, gb = groups[0], (groups[1] if len(groups) > 1 else groups[0])
    idx_a = groups.index(ga)
    idx_b = groups.index(gb)
    if idx_a == idx_b:
        base_lin = _convert(gm_gene[idx_a])
        diff_curve = (base_lin - (base_lin[0] if len(base_lin) > 0 else 0.0)).copy()
    else:
        diff_curve = (_convert(gm_gene[idx_b]) - _convert(gm_gene[idx_a])).copy()
    if baseline_center and len(diff_curve) > 0:
        diff_curve = diff_curve - diff_curve[0]

    if show_diff:
        fig, (ax, ax_diff) = plt.subplots(
            2,
            1,
            figsize=figsize or (7.5, 5.8),
            gridspec_kw={"height_ratios": [2.2, 1.0]},
            sharex=True,
        )
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize or (7.5, 4.2))
        ax_diff = None

    palette = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    )
    color_map = {g: palette[i % len(palette)] for i, g in enumerate(groups)}

    # Shade time ranges outside pairwise group overlap (spline extrapolation zone)
    gtr = meta.get("group_time_ranges")
    extrap_bands: list[tuple[float, float]] = []
    if isinstance(gtr, dict) and ga in gtr and gb in gtr and len(t_grid) > 1:
        t_lo = float(t_grid[0])
        t_hi = float(t_grid[-1])
        ov_lo = max(float(gtr[ga][0]), float(gtr[gb][0]))
        ov_hi = min(float(gtr[ga][1]), float(gtr[gb][1]))
        if ov_lo > t_lo + 1e-9:
            extrap_bands.append((t_lo, min(ov_lo, t_hi)))
        if ov_hi < t_hi - 1e-9:
            extrap_bands.append((max(ov_hi, t_lo), t_hi))
    for bi, (x0, x1) in enumerate(extrap_bands):
        ax.axvspan(
            x0,
            x1,
            color="#9ca3af",
            alpha=0.14,
            zorder=0,
            label="extrapolated" if bi == 0 else None,
        )
        if ax_diff is not None:
            ax_diff.axvspan(x0, x1, color="#9ca3af", alpha=0.14, zorder=0)

    if y_plot is not None:
        for sid in np.unique(obs_s):
            mask = obs_s == sid
            order = np.argsort(obs_t[mask])
            gname = str(obs_g[mask][0])
            col = color_map.get(gname, "#555555")
            ax.plot(
                obs_t[mask][order],
                y_plot[mask][order],
                color=col,
                alpha=0.35,
                linewidth=1.1,
                marker="o",
                markersize=3.2,
            )

    for gi, gname in enumerate(groups):
        raw_curve = gm_gene[gi]
        curve = _convert(raw_curve).copy()
        base_shift = float(curve[0]) if (baseline_center and len(curve) > 0) else 0.0
        if baseline_center and len(curve) > 0:
            curve = curve - base_shift
        ax.plot(
            t_grid,
            curve,
            color=color_map[gname],
            linewidth=2.4,
            label=f"{gname} (fit)",
        )
        if show_ci and gse_gene is not None:
            se = gse_gene[gi]
            if np.all(np.isfinite(se)):
                ci_lo = _convert(raw_curve - ci_mult * se) - base_shift
                ci_hi = _convert(raw_curve + ci_mult * se) - base_shift
                ax.fill_between(
                    t_grid,
                    ci_lo,
                    ci_hi,
                    color=color_map[gname],
                    alpha=0.14,
                    linewidth=0,
                )

    if scale == "linear":
        ylabel = f"Δ {lin_short} (baseline-centered)" if baseline_center else lin_label
    else:
        ylabel = "Δ Expression (baseline-centered)" if baseline_center else "Expression (log2)"
    ax.set_ylabel(ylabel)

    status = str(stats_df["ltx_status"].iloc[g_idx])
    qval = float(stats_df["ltx_qval"].iloc[g_idx])
    alias_clean = ""
    if alias_val:
        toks = [t.strip() for t in alias_val.replace(";", ",").split(",") if t.strip() and t.strip() not in (gene, sym_val)]
        if toks:
            joined = ", ".join(toks)
            alias_clean = joined if len(joined) <= 36 else joined[:33] + "..."
    if sym_val and sym_val != gene:
        disp_label = f"{sym_val} ({gene} | {alias_clean})" if alias_clean else f"{sym_val} ({gene})"
    else:
        disp_label = f"{gene} ({alias_clean})" if alias_clean else str(gene)
    title_parts = [f"{disp_label}  |  q={qval:.3g}  |  status={status}"]
    if "ltx_regime" in stats_df.columns:
        regime = str(stats_df["ltx_regime"].iloc[g_idx])
        lag = float(stats_df["ltx_phase_lag"].iloc[g_idx])
        amp = float(stats_df["ltx_amplitude_shift"].iloc[g_idx])
        title_parts.append(f"regime={regime} (amp={amp:.2f}, lag={lag:+.2f})")
    if "ltx_max_signed_log2fc" in stats_df.columns and "ltx_t_max_diff" in stats_df.columns:
        max_lfc = float(stats_df["ltx_max_signed_log2fc"].iloc[g_idx])
        t_md = float(stats_df["ltx_t_max_diff"].iloc[g_idx])
        if np.isfinite(max_lfc) and np.isfinite(t_md):
            title_parts.append(f"max Δ={max_lfc:+.2f} @ {t_md:.2g}")
    ax.set_title("  |  ".join(title_parts), fontsize=10.5)
    ax.grid(True, alpha=0.25)

    if covariate is not None:
        if covariate not in obs_df.columns:
            raise ValueError(f"covariate '{covariate}' not found in .obs")
        if has_obs_cols:
            pv = obs_df[covariate].to_numpy(dtype=np.float64)
            ax2 = ax.twinx()
            for gname in groups:
                mask = obs_g == gname
                if not np.any(mask):
                    continue
                order = np.argsort(obs_t[mask])
                t_g = obs_t[mask][order]
                p_g = pv[mask][order]
                uniq_t = np.unique(t_g)
                mean_p = [float(np.nanmean(p_g[t_g == ut])) for ut in uniq_t]
                ax2.plot(
                    uniq_t,
                    mean_p,
                    linestyle="--",
                    linewidth=1.6,
                    alpha=0.75,
                    color=color_map[gname],
                    label=f"{gname} {covariate}",
                )
            ax2.set_ylabel(covariate.replace("_", " ").title(), color="#444444")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8, frameon=True)
        else:
            ax.legend(loc="best", fontsize=8.5, frameon=True)
    else:
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    if ax_diff is not None:
        ax_diff.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
        ax_diff.plot(t_grid, diff_curve, color="#222222", linewidth=2.0)
        ax_diff.fill_between(
            t_grid,
            0.0,
            diff_curve,
            where=diff_curve >= 0,
            color="#d62728",
            alpha=0.18,
        )
        ax_diff.fill_between(
            t_grid,
            0.0,
            diff_curve,
            where=diff_curve < 0,
            color="#1f77b4",
            alpha=0.18,
        )
        prefix = "Δ " if baseline_center else ""
        unit = f"({lin_short})" if scale == "linear" else "(log2FC)"
        if idx_a == idx_b:
            ax_diff.set_ylabel(f"Δ from t0 {unit}")
        else:
            ax_diff.set_ylabel(f"{prefix}{gb} - {ga} {unit}")
        ax_diff.set_xlabel(time_col.replace("_", " ").title())
        ax_diff.grid(True, alpha=0.25)
    else:
        ax.set_xlabel(time_col.replace("_", " ").title())

    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
