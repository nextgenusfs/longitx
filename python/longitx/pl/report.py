"""Self-contained static and interactive HTML explorer with zero external assets."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..schema import linear_unit_label, to_linear_values
from ._payload import (
    LOADER_JS,
    encode_payload_script,
    nan_to_none_3,
    resolve_gene_budget,
    subsample_indices,
)
from .dual import dual_contrast as plot_dual_contrast
from .dynamics import dynamics_map
from .gene import gene as plot_gene
from .qc import qc_variance as plot_qc_variance

if TYPE_CHECKING:
    from ..results import LongitxResult
    from ..tl.de import DualContrastResult


def _fig_to_data_uri(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df.empty:
        return "<p><em>No rows.</em></p>"
    return df.head(max_rows).to_html(
        classes="ltx-table",
        border=0,
        float_format=lambda v: f"{v:.4g}" if np.isfinite(v) else "NaN",
    )


def _r4(val: float) -> float | None:
    return round(float(val), 4) if np.isfinite(val) else None


def _safe_pval(val: float) -> float | None:
    v = float(val)
    if not np.isfinite(v):
        return None
    return round(v, 4) if v >= 1e-4 else v


def _safe_scale(val: float) -> float | None:
    v = float(val)
    if not np.isfinite(v) or v <= 0.0:
        return None
    return round(v, 6) if v >= 1e-3 else float(f"{v:.6g}")


def _r4_list(arr: np.ndarray) -> list[float | None]:
    return [_r4(float(v)) for v in arr]


def _select_interactive_genes(res: LongitxResult, max_genes: int) -> list[str]:
    """Select top DE genes (ranked by p-val) + top amplitude & timing hits across all contrasts."""
    selected: list[str] = []
    seen: set[str] = set()
    budget = max(1, int(max_genes))

    def _add(names: list[str]) -> None:
        for g in names:
            if g not in seen and len(selected) < budget:
                seen.add(g)
                selected.append(g)

    def _rank_order(df: pd.DataFrame) -> np.ndarray:
        col = "ltx_pval" if "ltx_pval" in df.columns else "ltx_qval"
        vals = df[col].to_numpy(dtype=np.float64)
        return np.argsort(np.where(np.isfinite(vals), vals, np.inf))

    per_c = max(10, budget // max(1, len(res.contrasts)))
    for cr in res.contrasts.values():
        df = cr.stats
        p_order = _rank_order(df)
        _add([str(df.index[i]) for i in p_order[: per_c // 2]])
        non_low = (
            (df["ltx_status"].astype(str).to_numpy() != "low_expr")
            if "ltx_status" in df.columns
            else np.ones(len(df), dtype=bool)
        )
        if "ltx_regime" in df.columns:
            priority_mask = non_low & (df["ltx_regime"].astype(str).to_numpy() != "null")
        elif "ltx_qval" in df.columns:
            qv = df["ltx_qval"].to_numpy(dtype=np.float64)
            priority_mask = non_low & np.isfinite(qv) & (qv <= 0.05)
        elif "ltx_pval" in df.columns:
            pv = df["ltx_pval"].to_numpy(dtype=np.float64)
            priority_mask = non_low & np.isfinite(pv) & (pv <= 0.05)
        else:
            priority_mask = non_low
        q_res = per_c // 4
        if "ltx_phase_lag" in df.columns:
            lags = np.abs(df["ltx_phase_lag"].to_numpy(dtype=np.float64))
            l_prio = np.argsort(np.where(priority_mask & np.isfinite(lags), -lags, np.inf))
            l_prio_n = int(np.sum(priority_mask & np.isfinite(lags)))
            _add([str(df.index[i]) for i in l_prio[: min(q_res, l_prio_n)]])
            if l_prio_n < q_res:
                l_all = np.argsort(np.where(non_low & np.isfinite(lags), -lags, np.inf))
                _add([str(df.index[i]) for i in l_all[:q_res]])
        if "ltx_amplitude_shift" in df.columns:
            amps = df["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
            a_prio = np.argsort(np.where(priority_mask & np.isfinite(amps), -amps, np.inf))
            a_prio_n = int(np.sum(priority_mask & np.isfinite(amps)))
            _add([str(df.index[i]) for i in a_prio[: min(q_res, a_prio_n)]])
            if a_prio_n < q_res:
                a_all = np.argsort(np.where(non_low & np.isfinite(amps), -amps, np.inf))
                _add([str(df.index[i]) for i in a_all[:q_res]])

    first = next(iter(res.contrasts.values())).stats
    _add([str(first.index[i]) for i in _rank_order(first)])
    return selected


def _resolve_annotation_df(
    res: LongitxResult,
    var_annotations: Sequence[str] | None,
) -> tuple[pd.DataFrame | None, str | None, str | None, list[str]]:
    """Locate optional gene symbol, biotype, and extra annotation columns on ``res``."""
    source: pd.DataFrame | None = None
    if res.var_annotations is not None and not res.var_annotations.empty:
        source = res.var_annotations
    elif res.adata is not None:
        non_ltx = [c for c in res.adata.var.columns if not str(c).startswith("ltx_")]
        if non_ltx:
            source = res.adata.var[non_ltx]
    if source is None or source.empty:
        return None, None, None, []

    cols = list(source.columns)
    if var_annotations is not None:
        requested = [c for c in var_annotations if c in cols]
        if not requested:
            return None, None, None, []
        sub = source[requested]
    else:
        sub = source

    sym_col = next((c for c in ("symbol", "gene_name", "gene_symbol") if c in sub.columns), None)
    bio_col = next((c for c in ("biotype", "gene_biotype") if c in sub.columns), None)
    reserved = {c for c in (sym_col, bio_col) if c is not None}
    priority = [
        "alias", "aliases", "Alias", "product", "description", "ec_number",
        "cazy", "pfam", "interpro", "merops", "busco", "cog", "eggnog",
        "go_terms", "old_locus_tag", "dbxref", "note", "Note",
    ]
    extra_cols: list[str] = []
    seen: set[str] = set()
    for c in priority + [str(x) for x in sub.columns]:
        if c in sub.columns and c not in reserved and c not in seen and not str(c).startswith("ltx_"):
            seen.add(c)
            extra_cols.append(c)

    if sym_col is None and bio_col is None and not extra_cols:
        return None, None, None, []
    return sub, sym_col, bio_col, extra_cols


def _build_interactive_payload(
    res: LongitxResult,
    *,
    max_genes: int | str | None = "auto",
    default_covariate: str | None = None,
    default_scale: str = "log2",
    pathway_df: pd.DataFrame | None = None,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    var_annotations: Sequence[str] | None = None,
) -> dict[str, Any]:
    first_stats = next(iter(res.contrasts.values())).stats
    budget = resolve_gene_budget(max_genes, len(first_stats))
    genes = _select_interactive_genes(res, budget)
    gene_set_lookup = set(genes)
    first_cr = next(iter(res.contrasts.values()))
    time_col = str(first_cr.meta.get("time_col", "time"))
    group_col = str(first_cr.meta.get("group_col", "group"))
    subject_col = str(first_cr.meta.get("subject_col", "subject_id"))

    ann_df, sym_col, bio_col, extra_ann_cols = _resolve_annotation_df(res, var_annotations)
    table_ann_cols = extra_ann_cols[:2]
    sym_list: list[str] = [""] * len(genes)
    bio_list: list[str] = [""] * len(genes)
    ann_lists: dict[str, list[str]] = {ac: [""] * len(genes) for ac in extra_ann_cols}
    if ann_df is not None:
        ann_aligned = ann_df.copy()
        ann_aligned.index = ann_aligned.index.astype(str)
        ann_aligned = ann_aligned[~ann_aligned.index.duplicated(keep="first")]
        ann_sub = ann_aligned.reindex(pd.Index(genes, dtype=str))

        def _as_strs(col: str) -> list[str]:
            return ["" if pd.isna(v) else str(v) for v in ann_sub[col].tolist()]

        if sym_col is not None:
            sym_list = _as_strs(sym_col)
        if bio_col is not None:
            bio_list = _as_strs(bio_col)
        for ac in extra_ann_cols:
            ann_lists[ac] = _as_strs(ac)
    gene_pos = {g: i for i, g in enumerate(genes)}

    # Merge pathway gene sets from explicit argument and stored contrast metadata
    pathways_map: dict[str, list[str]] = {}
    if gene_sets:
        for pw_name, members in gene_sets.items():
            kept = [str(g) for g in members if str(g) in gene_set_lookup]
            if kept:
                pathways_map[str(pw_name)] = list(dict.fromkeys(kept))
    for cr in res.contrasts.values():
        for pw_name, members in cr.pathway_gene_sets.items():
            if pw_name in pathways_map:
                continue
            kept = [str(g) for g in members if str(g) in gene_set_lookup]
            if kept:
                pathways_map[str(pw_name)] = list(dict.fromkeys(kept))

    # Collect numeric covariate series averaged per (group, unique time)
    cov_series: dict[str, dict[str, list[list[float | None]]]] = {}
    cov_names: list[str] = []
    if not res.obs.empty and time_col in res.obs.columns and group_col in res.obs.columns:
        obs_t = res.obs[time_col].to_numpy(dtype=np.float64)
        obs_g = res.obs[group_col].astype(str).to_numpy()
        for col in res.obs.columns:
            if col in (time_col, group_col, subject_col):
                continue
            if pd.api.types.is_numeric_dtype(res.obs[col].dtype) and not pd.api.types.is_bool_dtype(res.obs[col].dtype):
                vals = res.obs[col].to_numpy(dtype=np.float64)
                if not np.any(np.isfinite(vals)):
                    continue
                cov_names.append(str(col))
                per_grp: dict[str, list[list[float | None]]] = {}
                for grp in first_cr.trajectories.groups:
                    mask = obs_g == grp
                    if not np.any(mask):
                        continue
                    tg = obs_t[mask]
                    vg = vals[mask]
                    pts: list[list[float | None]] = []
                    for ut in np.unique(tg):
                        sub_v = vg[tg == ut]
                        mv = float(np.nanmean(sub_v)) if np.any(np.isfinite(sub_v)) else np.nan
                        pts.append([_r4(float(ut)), _r4(mv)])
                    per_grp[grp] = pts
                cov_series[str(col)] = per_grp

    # Columnar replicate points: shared per-sample metadata + one value vector per gene
    obs_values: dict[str, list[float | None]] = {}
    samples_meta: list[list[Any]] = []
    subjects_list: list[str] = []
    sample_groups: list[str] = list(first_cr.trajectories.groups)
    if res.adata is not None:
        obs_t = res.adata.obs[time_col].to_numpy(dtype=np.float64)
        obs_g = res.adata.obs[group_col].astype(str).to_numpy()
        obs_s = res.adata.obs[subject_col].astype(str).to_numpy()
        subjects_list = sorted(np.unique(obs_s).tolist())
        s_map = {s: i for i, s in enumerate(subjects_list)}
        seen_sg = set(sample_groups)
        for cr_any in res.contrasts.values():
            for grp in cr_any.trajectories.groups:
                if grp not in seen_sg:
                    seen_sg.add(grp)
                    sample_groups.append(grp)
        for grp in np.unique(obs_g).tolist():
            if grp not in seen_sg:
                seen_sg.add(grp)
                sample_groups.append(grp)
        g_map = {g: i for i, g in enumerate(sample_groups)}
        samples_meta = [
            [s_map[obs_s[r]], g_map[obs_g[r]], _r4(obs_t[r])] for r in range(len(obs_t))
        ]
        var_pos = {str(g): i for i, g in enumerate(res.adata.var_names)}
        in_adata = [g for g in genes if g in var_pos]
        if in_adata:
            sub_x = res.adata.X[:, [var_pos[g] for g in in_adata]]
            if hasattr(sub_x, "toarray"):
                sub_x = sub_x.toarray()
            blk = nan_to_none_3(np.asarray(sub_x, dtype=np.float64).T)
            for ci, gname in enumerate(in_adata):
                obs_values[gname] = blk[ci]

    # Optional primary cross-contrast comparison for interactive dual_regime filtering
    comp_df_primary: pd.DataFrame | None = None
    has_dual_regime = False
    dual_regime_counts: dict[str, int] = {}
    dual_covered_contrasts: set[str] = set()
    if len(res.contrasts) >= 2:
        c_keys_all = list(res.contrasts.keys())
        c0_name, c1_name = c_keys_all[0], c_keys_all[1]
        pair_key = f"{c0_name}_vs_{c1_name}"
        if pair_key in res.comparisons:
            comp_df_primary = res.comparisons[pair_key]
        elif res.comparisons:
            comp_df_primary = next(iter(res.comparisons.values()))
        else:
            comp_df_primary = res.compare(c0_name, c1_name)
        if comp_df_primary is not None and not comp_df_primary.empty and "dual_regime" in comp_df_primary.columns:
            has_dual_regime = True
            dual_covered_contrasts = {c0_name, c1_name}
            dual_regime_counts = {
                str(k): int(v)
                for k, v in comp_df_primary["dual_regime"].astype(str).value_counts().to_dict().items()
            }

    contrasts_payload: dict[str, Any] = {}
    first_cname = next(iter(res.contrasts.keys()))
    for cname, cr in res.contrasts.items():
        traj = cr.trajectories
        df = cr.stats
        status_counts = df["ltx_status"].astype(str).value_counts().to_dict() if "ltx_status" in df.columns else {}
        regime_counts = df["ltx_regime"].astype(str).value_counts().to_dict() if "ltx_regime" in df.columns else {}
        q_all = df["ltx_qval"].to_numpy(dtype=np.float64)
        p_all = df["ltx_pval"].to_numpy(dtype=np.float64)
        n_sig_q05 = int(np.sum(np.isfinite(q_all) & (q_all <= 0.05)))
        n_sig_p01 = int(np.sum(np.isfinite(p_all) & (p_all <= 0.01)))
        transform_mode = str(cr.meta.get("transform", "log2"))
        prior_val = float(cr.meta.get("prior", 1.0))
        tpm_scale_series = (
            res.adata.var["ltx_tpm_scale"]
            if res.adata is not None and "ltx_tpm_scale" in res.adata.var.columns
            else None
        )
        has_tpm_scale = tpm_scale_series is not None
        linear_unit = linear_unit_label(cr.meta, has_tpm_scale=has_tpm_scale)

        # Pairwise overlap range for asynchronous time-window shading
        gtr = cr.meta.get("group_time_ranges")
        ov_range_out: list[float] | None = None
        ga_d, gb_d = str(traj.diff_groups[0]), str(traj.diff_groups[1])
        if isinstance(gtr, dict) and ga_d in gtr and gb_d in gtr:
            ov_lo = max(float(gtr[ga_d][0]), float(gtr[gb_d][0]))
            ov_hi = min(float(gtr[ga_d][1]), float(gtr[gb_d][1]))
            ov_range_out = [round(ov_lo, 4), round(ov_hi, 4)]
        elif cr.meta.get("dtw_overlap_range") is not None:
            raw_ov = cr.meta["dtw_overlap_range"]
            ov_range_out = [round(float(raw_ov[0]), 4), round(float(raw_ov[1]), 4)]

        def _serialize_pw_df(pw_src: pd.DataFrame) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            if pw_src.empty:
                return out_rows
            for _, pr in pw_src.iterrows():
                pw_name = str(pr.get("pathway", ""))
                out_rows.append(
                    {
                        "pathway": pw_name,
                        "n_genes": int(pr["n_genes"]) if "n_genes" in pw_src.columns and pd.notna(pr["n_genes"]) else 0,
                        "vif": _r4(float(pr["vif"])) if "vif" in pw_src.columns and pd.notna(pr["vif"]) else None,
                        "omnibus_qval": _safe_pval(float(pr["omnibus_qval"])) if "omnibus_qval" in pw_src.columns and pd.notna(pr["omnibus_qval"]) else None,
                        "amplitude_qval": _safe_pval(float(pr["amplitude_qval"])) if "amplitude_qval" in pw_src.columns and pd.notna(pr["amplitude_qval"]) else None,
                        "mean_signed_amplitude": _r4(float(pr["mean_signed_amplitude"])) if "mean_signed_amplitude" in pw_src.columns and pd.notna(pr["mean_signed_amplitude"]) else None,
                        "amp_dir_qval": _safe_pval(float(pr["amp_dir_qval"])) if "amp_dir_qval" in pw_src.columns and pd.notna(pr["amp_dir_qval"]) else None,
                        "amplitude_direction": ("mixed" if pd.isna(pr.get("amplitude_direction")) else str(pr.get("amplitude_direction", "mixed"))) if "amplitude_direction" in pw_src.columns else "mixed",
                        "phase_qval": _safe_pval(float(pr["phase_qval"])) if "phase_qval" in pw_src.columns and pd.notna(pr["phase_qval"]) else None,
                        "mean_phase_lag": _r4(float(pr["mean_phase_lag"])) if "mean_phase_lag" in pw_src.columns and pd.notna(pr["mean_phase_lag"]) else None,
                        "phase_dir_qval": _safe_pval(float(pr["phase_dir_qval"])) if "phase_dir_qval" in pw_src.columns and pd.notna(pr["phase_dir_qval"]) else None,
                        "phase_direction": ("mixed" if pd.isna(pr.get("phase_direction")) else str(pr.get("phase_direction", "mixed"))) if "phase_direction" in pw_src.columns else "mixed",
                        "n_amp_genes": int(pr["n_amp_genes"]) if "n_amp_genes" in pw_src.columns and pd.notna(pr["n_amp_genes"]) else None,
                        "n_timing_genes": int(pr["n_timing_genes"]) if "n_timing_genes" in pw_src.columns and pd.notna(pr["n_timing_genes"]) else None,
                        "ora_amp_qval": _safe_pval(float(pr["ora_amp_qval"])) if "ora_amp_qval" in pw_src.columns and pd.notna(pr["ora_amp_qval"]) else None,
                        "ora_timing_qval": _safe_pval(float(pr["ora_timing_qval"])) if "ora_timing_qval" in pw_src.columns and pd.notna(pr["ora_timing_qval"]) else None,
                        "pathway_regime": ("null" if pd.isna(pr.get("pathway_regime")) else str(pr.get("pathway_regime", "null"))) if "pathway_regime" in pw_src.columns else "null",
                        "has_members": pw_name in pathways_map,
                    }
                )
            return out_rows

        # Serialize ALL pathway database keys for interactive DB selector
        pw_tables: dict[str, list[dict[str, Any]]] = {}
        for pk, p_df in cr.pathways.items():
            ser_rows = _serialize_pw_df(p_df)
            if ser_rows:
                pw_tables[str(pk)] = ser_rows
        if not pw_tables and cname == first_cname and pathway_df is not None and not pathway_df.empty:
            ser_rows = _serialize_pw_df(pathway_df)
            if ser_rows:
                pw_tables["default"] = ser_rows
        pw_keys_order = list(pw_tables.keys())
        pw_rows = pw_tables[pw_keys_order[0]] if pw_keys_order else []

        present = [g for g in genes if g in df.index]
        n_p = len(present)
        if n_p:
            sub = df.reindex(present)
            gis = np.array([traj._gene_idx[g] for g in present], dtype=int)
            t_full = np.asarray(traj.time_grid, dtype=np.float64)
            t_sub_idx = subsample_indices(len(t_full))
            means_g_full = np.asarray(traj.means[gis], dtype=np.float64)  # (n, groups, T)
            se_g_full = np.asarray(traj.se[gis], dtype=np.float64)
            in_ov = np.ones(len(t_full), dtype=bool)
            if ov_range_out is not None and len(ov_range_out) == 2:
                cand_ov = (t_full >= ov_range_out[0] - 1e-9) & (t_full <= ov_range_out[1] + 1e-9)
                if int(np.sum(cand_ov)) >= 2:
                    in_ov = cand_ov
            means_ov = means_g_full[:, :, in_ov]
            mf = np.where(np.isfinite(means_ov), means_ov, -np.inf).reshape(n_p, -1)
            peak_raw = mf.max(axis=1)
            peak_raw[~np.isfinite(peak_raw)] = np.nan
            means_json = nan_to_none_3(means_g_full[:, :, t_sub_idx])
            se_json = nan_to_none_3(se_g_full[:, :, t_sub_idx])

            def _col(name: str) -> np.ndarray | None:
                return sub[name].to_numpy(dtype=np.float64) if name in sub.columns else None

            sc_arr = (
                tpm_scale_series.reindex(present).to_numpy(dtype=np.float64)
                if tpm_scale_series is not None
                else None
            )
            a_de, a_p, a_q = _col("ltx_de_stat"), _col("ltx_pval"), _col("ltx_qval")
            a_gm, a_amp, a_lag = _col("ltx_gene_mean"), _col("ltx_amplitude_shift"), _col("ltx_phase_lag")
            a_wr, a_dtw = _col("ltx_warp_reduction"), _col("ltx_dtw_dist")
            a_samp = _col("ltx_signed_amplitude")
            a_mlfc, a_tmd = _col("ltx_max_signed_log2fc"), _col("ltx_t_max_diff")
            a_ton = _col("ltx_t_onset")
            a_tpka, a_tpkb = _col("ltx_t_peak_a"), _col("ltx_t_peak_b")
            a_dpk = _col("ltx_delta_peak_time")
            gmean_raw = a_gm if a_gm is not None else np.full(n_p, np.nan)
            mean_tpm = to_linear_values(gmean_raw, transform=transform_mode, prior=prior_val, tpm_scale=sc_arr)
            peak_tpm = to_linear_values(peak_raw, transform=transform_mode, prior=prior_val, tpm_scale=sc_arr)
            status_l = (
                ["ok" if pd.isna(v) else str(v) for v in sub["ltx_status"].tolist()]
                if "ltx_status" in sub.columns
                else ["ok"] * n_p
            )
            regime_l = (
                ["null" if pd.isna(v) else str(v) for v in sub["ltx_regime"].tolist()]
                if "ltx_regime" in sub.columns
                else ["null"] * n_p
            )
            dir_l = (
                ["none" if pd.isna(v) else str(v) for v in sub["ltx_direction"].tolist()]
                if "ltx_direction" in sub.columns
                else ["none"] * n_p
            )
            dual_reg_l = [""] * n_p
            dual_att_arr: np.ndarray | None = None
            if has_dual_regime and comp_df_primary is not None and (cname in dual_covered_contrasts or not dual_covered_contrasts):
                comp_al = comp_df_primary.copy()
                comp_al.index = comp_al.index.astype(str)
                comp_al = comp_al[~comp_al.index.duplicated(keep="first")].reindex(present)
                dual_reg_l = ["" if pd.isna(v) else str(v) for v in comp_al["dual_regime"].tolist()]
                if "effect_attenuation" in comp_al.columns:
                    dual_att_arr = comp_al["effect_attenuation"].to_numpy(dtype=np.float64)

            def _opt(arr: np.ndarray | None, k: int) -> float | None:
                return None if arr is None else _r4(float(arr[k]))

            rows = []
            for k, gname in enumerate(present):
                pos = gene_pos[gname]
                row_obj: dict[str, Any] = {
                    "gene": gname,
                    "symbol": sym_list[pos],
                    "biotype": bio_list[pos],
                    "ann": {ac: ann_lists[ac][pos] for ac in extra_ann_cols if ann_lists[ac][pos]},
                    "de_stat": _opt(a_de, k) if a_de is not None else None,
                    "pval": _safe_pval(float(a_p[k])) if a_p is not None else None,
                    "qval": _safe_pval(float(a_q[k])) if a_q is not None else None,
                    "gene_mean": _opt(a_gm, k),
                    "mean_tpm": _r4(float(mean_tpm[k])),
                    "peak_tpm": _r4(float(peak_tpm[k])),
                    "status": status_l[k],
                    "amp": _opt(a_amp, k),
                    "signed_amp": _opt(a_samp, k),
                    "lag": _opt(a_lag, k),
                    "warp_red": _opt(a_wr, k),
                    "dtw": _opt(a_dtw, k),
                    "max_lfc": _opt(a_mlfc, k),
                    "t_max_diff": _opt(a_tmd, k),
                    "t_onset": _opt(a_ton, k),
                    "t_peak_a": _opt(a_tpka, k),
                    "t_peak_b": _opt(a_tpkb, k),
                    "delta_peak": _opt(a_dpk, k),
                    "direction": dir_l[k],
                    "regime": regime_l[k],
                    "dual_regime": dual_reg_l[k],
                    "effect_attenuation": _opt(dual_att_arr, k) if dual_att_arr is not None else None,
                    "means": means_json[k],
                    "se": se_json[k],
                }
                if sc_arr is not None:
                    sc_clean = _safe_scale(float(sc_arr[k]))
                    if sc_clean is not None:
                        row_obj["tpm_scale"] = sc_clean
                rows.append(row_obj)
        else:
            rows = []
        contrasts_payload[cname] = {
            "meta": {
                "formula": str(cr.meta.get("formula", "")),
                "contrast_type": str(cr.meta.get("contrast_type", "")),
                "inference_mode": str(cr.meta.get("inference_mode", "")),
                "weights_mode": str(cr.meta.get("weights_mode", "none")),
                "transform": transform_mode,
                "prior": prior_val,
                "linear_unit": linear_unit,
                "schema_version": str(cr.meta.get("schema_version", "")),
                "rng_seed": cr.meta.get("rng_seed"),
                "dtw_window": cr.meta.get("dtw_window"),
                "phase_thresh": _r4(float(cr.meta["phase_thresh"])) if cr.meta.get("phase_thresh") is not None else None,
                "amplitude_thresh": _r4(float(cr.meta["amplitude_thresh"])) if cr.meta.get("amplitude_thresh") is not None else None,
                "n_permutations": cr.meta.get("n_permutations"),
                "small_n_warnings": [str(w) for w in cr.meta.get("small_n_warnings", [])],
                "groups": list(traj.groups),
                "diff_groups": list(traj.diff_groups),
                "overlap_range": ov_range_out,
                "time_col": time_col,
                "status_counts": {str(k): int(v) for k, v in status_counts.items()},
                "regime_counts": {str(k): int(v) for k, v in regime_counts.items()},
                "total_genes": int(len(df)),
                "embedded_genes": int(len(rows)),
                "n_sig_q05": n_sig_q05,
                "n_sig_p01": n_sig_p01,
            },
            "time_grid": _r4_list(traj.time_grid[subsample_indices(len(traj.time_grid))]),
            "genes": rows,
            "pathway_table": pw_rows,
            "pathway_tables": pw_tables,
            "pathway_keys": pw_keys_order,
        }

    # Unified metadata for interactive Show/Hide annotation columns picker
    first_genes_rows = contrasts_payload[first_cname]["genes"] if first_cname in contrasts_payload else []
    ann_cols_meta: list[dict[str, Any]] = []
    if sym_col is not None:
        sym_cnt = sum(1 for g in first_genes_rows if g["symbol"])
        ann_cols_meta.append(
            {
                "key": "symbol",
                "label": "Symbol",
                "source": "top",
                "count": int(sym_cnt),
                "default_visible": True,
            }
        )
    if bio_col is not None:
        bio_cnt = sum(1 for g in first_genes_rows if g["biotype"])
        ann_cols_meta.append(
            {
                "key": "biotype",
                "label": "Biotype",
                "source": "top",
                "count": int(bio_cnt),
                "default_visible": False,
            }
        )
    default_extra_used = 0
    for ac in extra_ann_cols:
        cnt = sum(1 for g in first_genes_rows if g["ann"].get(ac))
        is_def = False
        if cnt > 0 and default_extra_used < 2:
            is_def = True
            default_extra_used += 1
        ann_cols_meta.append(
            {
                "key": ac,
                "label": ac,
                "source": "ann",
                "count": int(cnt),
                "default_visible": is_def,
            }
        )

    return {
        "contrast_order": list(res.contrasts.keys()),
        "contrasts": contrasts_payload,
        "subjects": subjects_list,
        "sample_groups": sample_groups,
        "samples": samples_meta,
        "obs_values": obs_values,
        "covariates": cov_names,
        "default_covariate": default_covariate if default_covariate in cov_names else "",
        "default_scale": default_scale,
        "cov_series": cov_series,
        "pathways": pathways_map,
        "has_dual_regime": has_dual_regime,
        "dual_regime_counts": dual_regime_counts,
        "has_symbol": sym_col is not None,
        "has_biotype": bio_col is not None,
        "extra_ann_cols": extra_ann_cols,
        "table_ann_cols": table_ann_cols,
        "ann_cols": ann_cols_meta,
    }


_INTERACTIVE_JS = r"""
(async function() {
  let DATA;
  try { DATA = await ltxLoadData("ltx-data"); } catch (err) { ltxShowLoadError(err); return; }
  const PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"];
  const REG_COLOR = { amplitude: "#dc2626", timing: "#2563eb", both: "#7c3aed", omnibus: "#d97706", null: "#9ca3af" };
  const SAMPLES = DATA.samples || [];
  const SAMPLE_GROUPS = DATA.sample_groups || null;
  const TABLE_STEP = 150;
  let tableLimit = TABLE_STEP;
  let dynPts = [];
  let dynScale = null;
  let lastRows = [];
  let lastDynColorBy = "regime";
  function obsPts(gene) {
    const arr = (DATA.obs_values || {})[gene];
    if (!arr) return [];
    const out = [];
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] !== null && SAMPLES[i]) out.push([SAMPLES[i][0], SAMPLES[i][1], SAMPLES[i][2], arr[i]]);
    }
    return out;
  }

  let activeContrast = DATA.contrast_order[0];
  let activeGene = null;
  let activePreset = "all";
  let sortKey = "pval";
  let sortAsc = true;
  let pinnedGenes = [];
  let activePwDb = "";
  let pwSortKey = "omnibus_qval";
  let pwSortAsc = true;

  const selContrast = document.getElementById("ltx-contrast");
  const inpSearch = document.getElementById("ltx-search");
  const selRegime = document.getElementById("ltx-regime");
  const selDirection = document.getElementById("ltx-direction");
  const selDualRegime = document.getElementById("ltx-dual-regime");
  const selStatus = document.getElementById("ltx-status");
  const selPathway = document.getElementById("ltx-pathway");
  const selColorBy = document.getElementById("ltx-colorby");
  const inpMaxQ = document.getElementById("ltx-maxq");
  const inpMinTpm = document.getElementById("ltx-mintpm");
  const colPickerWrap = document.getElementById("ltx-col-picker");
  const btnCols = document.getElementById("ltx-cols-btn");
  const menuCols = document.getElementById("ltx-cols-menu");
  const btnDownload = document.getElementById("ltx-download");
  const selScale = document.getElementById("ltx-scale");
  const chkCenter = document.getElementById("ltx-center");
  const chkCI = document.getElementById("ltx-ci");
  const chkObs = document.getElementById("ltx-obs");
  const chkPeaks = document.getElementById("ltx-peaks");
  const selCov = document.getElementById("ltx-cov");
  const thead = document.getElementById("ltx-thead");
  const tbody = document.getElementById("ltx-tbody");
  const pwSection = document.getElementById("ltx-pw-section");
  const pwDbSel = document.getElementById("ltx-pw-db");
  const pwSearchInp = document.getElementById("ltx-pw-search");
  const pwThead = document.getElementById("ltx-pw-thead");
  const pwTbody = document.getElementById("ltx-pw-tbody");
  const pwClearBtn = document.getElementById("ltx-pw-clear");
  const shortlistBar = document.getElementById("ltx-shortlist-bar");
  const shortlistChips = document.getElementById("ltx-shortlist-chips");
  const chkOverlay = document.getElementById("ltx-overlay-toggle");
  const btnShortCsv = document.getElementById("ltx-shortlist-csv");
  const btnShortClear = document.getElementById("ltx-shortlist-clear");
  const overlayCard = document.getElementById("ltx-overlay-card");
  const svgOverlay = document.getElementById("ltx-overlay-svg");
  const overlayLegend = document.getElementById("ltx-overlay-legend");
  const btnDynSvg = document.getElementById("ltx-dyn-svg-btn");
  const btnDynPng = document.getElementById("ltx-dyn-png-btn");
  const btnTrajSvg = document.getElementById("ltx-save-svg");
  const btnTrajPng = document.getElementById("ltx-save-png");
  const svgDyn = document.getElementById("ltx-dyn-svg");
  const dynLegend = document.getElementById("ltx-dyn-legend");
  const svgTraj = document.getElementById("ltx-traj-svg");
  const trajLegend = document.getElementById("ltx-traj-legend");
  const diffLabel = document.getElementById("ltx-diff-label");
  const svgDiff = document.getElementById("ltx-diff-svg");
  const geneBanner = document.getElementById("ltx-gene-banner");
  const patternCards = document.getElementById("ltx-pattern-cards");
  const patternCallout = document.getElementById("ltx-pattern-callout");
  const filterCount = document.getElementById("ltx-filter-count");
  const tooltip = document.getElementById("ltx-tooltip");
  const metaFormula = document.getElementById("ltx-meta-formula");
  const metaMode = document.getElementById("ltx-meta-mode");
  const metaSeed = document.getElementById("ltx-meta-seed");
  const metaDtw = document.getElementById("ltx-meta-dtw");
  const metaStatus = document.getElementById("ltx-meta-status");
  const metaRegime = document.getElementById("ltx-meta-regime");
  const warningsBox = document.getElementById("ltx-warnings");
  const presetBtns = Array.from(document.querySelectorAll(".ltx-chip[data-preset]"));

  const annColsMeta = DATA.ann_cols || [];
  const defaultAnnKeys = annColsMeta.filter(c => c.default_visible).map(c => c.key);
  const visibleAnnCols = new Set(defaultAnnKeys);

  const pathwayLookup = {};
  Object.entries(DATA.pathways || {}).forEach(([pw, list]) => {
    pathwayLookup[pw] = new Set(list);
  });

  DATA.contrast_order.forEach(c => {
    const cm = DATA.contrasts[c].meta;
    const o = document.createElement("option");
    o.value = c;
    o.textContent = `${c} (${cm.n_sig_q05} q≤0.05)`;
    selContrast.appendChild(o);
  });
  if (DATA.contrast_order.length <= 1) selContrast.parentElement.style.display = "none";

  const pwKeys = Object.keys(DATA.pathways || {});
  if (pwKeys.length === 0) {
    selPathway.parentElement.style.display = "none";
  } else {
    pwKeys.sort().forEach(pw => {
      const o = document.createElement("option");
      o.value = pw;
      o.textContent = `${pw} (${DATA.pathways[pw].length})`;
      selPathway.appendChild(o);
    });
  }

  const noneOpt = document.createElement("option"); noneOpt.value = ""; noneOpt.textContent = "(none)"; selCov.appendChild(noneOpt);
  DATA.covariates.forEach(c => {
    const o = document.createElement("option"); o.value = c; o.textContent = c; selCov.appendChild(o);
  });
  if (DATA.default_covariate) selCov.value = DATA.default_covariate;
  if (selScale && DATA.default_scale) selScale.value = DATA.default_scale;

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }
  function fmt(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "NaN";
    if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
    return Number(v).toPrecision(4);
  }
  function fmtAxis(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "";
    const av = Math.abs(v);
    if (av >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (av >= 1e3) return (v / 1e3).toFixed(1) + "k";
    if (av >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }
  function heatColor(t) {
    const u = Math.max(0, Math.min(1, t));
    // Cool gray-blue -> purple -> amber-red (high color contrast, colorblind-friendly)
    if (u < 0.5) {
      const k = u / 0.5;
      const r = Math.round(148 + (99 - 148) * k);
      const g = Math.round(163 + (102 - 163) * k);
      const b = Math.round(184 + (241 - 184) * k);
      return `rgb(${r},${g},${b})`;
    }
    const k = (u - 0.5) / 0.5;
    const r = Math.round(99 + (220 - 99) * k);
    const g = Math.round(102 + (38 - 102) * k);
    const b = Math.round(241 + (38 - 241) * k);
    return `rgb(${r},${g},${b})`;
  }
  function renderColPicker() {
    if (!colPickerWrap || !btnCols || !menuCols) return;
    if (!annColsMeta.length) {
      colPickerWrap.style.display = "none";
      return;
    }
    colPickerWrap.style.display = "inline-block";
    btnCols.textContent = `Annotations (${visibleAnnCols.size}/${annColsMeta.length}) ▾`;
    const itemsHtml = annColsMeta.map(c => {
      const checked = visibleAnnCols.has(c.key) ? " checked" : "";
      return `<label class="ltx-col-opt"><input type="checkbox" data-ann-key="${esc(c.key)}"${checked} /> <span>${esc(c.label)}</span> <span class="ltx-col-cnt">(${c.count})</span></label>`;
    }).join("");
    menuCols.innerHTML = `<div class="ltx-col-actions">` +
      `<button type="button" class="ltx-btn-xs" data-col-act="all">All</button>` +
      `<button type="button" class="ltx-btn-xs" data-col-act="none">None</button>` +
      `<button type="button" class="ltx-btn-xs" data-col-act="default">Default</button></div>` +
      `<div class="ltx-col-list">${itemsHtml}</div>`;
    Array.from(menuCols.querySelectorAll("input[data-ann-key]")).forEach(chk => {
      chk.addEventListener("change", () => {
        const k = chk.getAttribute("data-ann-key");
        if (chk.checked) visibleAnnCols.add(k);
        else visibleAnnCols.delete(k);
        btnCols.textContent = `Annotations (${visibleAnnCols.size}/${annColsMeta.length}) ▾`;
        renderTable(lastRows);
      });
    });
    Array.from(menuCols.querySelectorAll("button[data-col-act]")).forEach(btn => {
      btn.addEventListener("click", () => {
        const act = btn.getAttribute("data-col-act");
        visibleAnnCols.clear();
        if (act === "all") annColsMeta.forEach(c => visibleAnnCols.add(c.key));
        else if (act === "default") defaultAnnKeys.forEach(k => visibleAnnCols.add(k));
        renderColPicker();
        renderTable(lastRows);
      });
    });
  }

  function svgEl(tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    return el;
  }

  if (selDualRegime) {
    if (!DATA.has_dual_regime) {
      selDualRegime.parentElement.style.display = "none";
    } else {
      Object.keys(DATA.dual_regime_counts || {}).sort().forEach(dr => {
        const o = document.createElement("option");
        o.value = dr;
        o.textContent = `${dr} (${DATA.dual_regime_counts[dr]})`;
        selDualRegime.appendChild(o);
      });
    }
  }

  function formatWarning(raw) {
    const s = String(raw || "");
    if (s === "n_per_group_lt_3_using_eb_only") {
      return "Small cohort (< 3 subjects/group): empirical Bayes moderation is used without subject-block permutations; treat p-values as exploratory.";
    }
    if (s === "n_per_group_lt_6_limited_permutations") {
      return "Modest replicate count (< 6 subjects/group): exact subject-block permutation p-values have a discrete lower floor.";
    }
    if (s === "exploratory_unreplicated_1v1_no_random_effect") {
      return "Unreplicated 1 vs 1 design: no biological replicates are available, so subject random effects cannot be estimated.";
    }
    if (s === "hypothesis_generating_only_no_biological_replicates") {
      return "Results are hypothesis-generating only because biological variance is unmeasured.";
    }
    if (s === "unreplicated_group_present_n_eq_1") {
      return "At least one group has only a single subject; variance estimates come primarily from replicated groups.";
    }
    if (s.startsWith("boundary_var_genes:")) {
      return `${s.split(":")[1]} gene(s) hit zero between-subject variance (boundary_var) and were moderated conservatively.`;
    }
    if (s.startsWith("asynchronous_time_range_extrapolation:")) {
      return `Groups were sampled over different time windows (${s.split(":").slice(1).join(":")}); DTW and peak comparisons default to the overlap window.`;
    }
    if (s.startsWith("within_subject_autocorrelation_detected:")) {
      return `Residuals show serial autocorrelation across timepoints (${s.split(":").slice(1).join(":")}); effective within-subject degrees of freedom may be slightly smaller.`;
    }
    if (s.startsWith("spline_df_underfit_detected:")) {
      return `Spline df may be too low for some sharply changing genes (${s.split(":").slice(1).join(":")}); consider increasing --df.`;
    }
    if (s.startsWith("min_achievable_perm_p:")) {
      return `Permutation p-value resolution is bounded below (${s.split(":").slice(1).join(":")}) by cohort size.`;
    }
    return s;
  }

  function exportSvgAsSvg(svgElNode, filename) {
    if (!svgElNode) return;
    const clone = svgElNode.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const xml = new XMLSerializer().serializeToString(clone);
    const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function exportSvgAsPng(svgElNode, filename) {
    if (!svgElNode) return;
    const vb = (svgElNode.getAttribute("viewBox") || "0 0 560 320").split(/\s+/).map(Number);
    const w = vb[2] || 560, h = vb[3] || 320;
    const scale = 2;
    const clone = svgElNode.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(w * scale));
    clone.setAttribute("height", String(h * scale));
    const xml = new XMLSerializer().serializeToString(clone);
    const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = function() {
      const canvas = document.createElement("canvas");
      canvas.width = w * scale; canvas.height = h * scale;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob(blob => {
        if (!blob) return;
        const pngUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = pngUrl; a.download = filename;
        document.body.appendChild(a); a.click(); document.body.removeChild(a);
        URL.revokeObjectURL(pngUrl);
      }, "image/png");
    };
    img.src = url;
  }

  function renderHeader() {
    const meta = DATA.contrasts[activeContrast].meta;
    if (metaFormula) metaFormula.textContent = meta.formula || "";
    if (metaMode) {
      const wTag = meta.weights_mode && meta.weights_mode !== "none" ? ` [${meta.weights_mode}]` : "";
      metaMode.textContent = `${meta.contrast_type || ""} / ${meta.inference_mode || ""}${wTag}`;
    }
    if (metaSeed) metaSeed.textContent = `v${meta.schema_version || ""} / seed=${meta.rng_seed ?? ""}`;
    if (metaDtw) metaDtw.textContent = `${meta.dtw_window ?? "None"} / ${meta.n_permutations ?? "None"}`;
    if (metaStatus) metaStatus.textContent = JSON.stringify(meta.status_counts || {});
    if (metaRegime) metaRegime.textContent = JSON.stringify(meta.regime_counts || {});
    if (warningsBox) {
      const ws = meta.small_n_warnings || [];
      if (ws.length) {
        warningsBox.style.display = "block";
        warningsBox.innerHTML = "<strong>Small-N / Diagnostic Warnings:</strong><ul>" +
          ws.map(w => `<li>${esc(formatWarning(w))} <code>${esc(w)}</code></li>`).join("") + "</ul>";
      } else {
        warningsBox.style.display = "none";
        warningsBox.innerHTML = "";
      }
    }
  }

  function updatePresetChips() {
    const genes = DATA.contrasts[activeContrast].genes;
    const counts = {
      all: genes.length,
      q05: genes.filter(g => g.qval !== null && g.qval <= 0.05).length,
      p01: genes.filter(g => g.pval !== null && g.pval <= 0.01).length,
      amplitude: genes.filter(g => g.regime === "amplitude").length,
      timing: genes.filter(g => g.regime === "timing").length,
      both: genes.filter(g => g.regime === "both").length,
      omnibus: genes.filter(g => g.regime === "omnibus").length,
    };
    const labels = {
      all: "All",
      q05: "q ≤ 0.05",
      p01: "p ≤ 0.01",
      amplitude: "Amplitude",
      timing: "Timing",
      both: "Both",
      omnibus: "Omnibus",
    };
    presetBtns.forEach(btn => {
      const p = btn.getAttribute("data-preset");
      btn.textContent = `${labels[p]} (${counts[p]})`;
      btn.classList.toggle("active", p === activePreset);
    });
  }

  function sortRows(rows) {
    const out = rows.slice();
    out.sort((a, b) => {
      if (sortKey === "abs_lag") {
        const na = a.lag === null || a.lag === undefined || Number.isNaN(a.lag);
        const nb = b.lag === null || b.lag === undefined || Number.isNaN(b.lag);
        if (na && nb) return 0;
        if (na) return 1;
        if (nb) return -1;
        return sortAsc ? (Math.abs(a.lag) - Math.abs(b.lag)) : (Math.abs(b.lag) - Math.abs(a.lag));
      }
      if (sortKey && sortKey.startsWith("ann:")) {
        const ac = sortKey.slice(4);
        const cmp = String((a.ann && a.ann[ac]) || "").localeCompare(String((b.ann && b.ann[ac]) || ""));
        return sortAsc ? cmp : -cmp;
      }
      const va = a[sortKey];
      const vb = b[sortKey];
      if (sortKey === "gene" || sortKey === "symbol" || sortKey === "biotype" || sortKey === "direction" || sortKey === "dual_regime") {
        const cmp = String(va || "").localeCompare(String(vb || ""));
        return sortAsc ? cmp : -cmp;
      }
      const na = va === null || va === undefined || Number.isNaN(va);
      const nb = vb === null || vb === undefined || Number.isNaN(vb);
      if (na && nb) return 0;
      if (na) return 1;
      if (nb) return -1;
      return sortAsc ? (va - vb) : (vb - va);
    });
    return out;
  }

  function dispName(g) {
    return (g.symbol && g.symbol !== g.gene) ? g.symbol : g.gene;
  }

  function renderPatternCards() {
    if (!patternCards) return;
    const genes = DATA.contrasts[activeContrast].genes;
    const meta = DATA.contrasts[activeContrast].meta;
    const isSingleGrp = (meta.groups || []).length <= 1;
    const dynCard = svgDyn ? svgDyn.closest(".ltx-card") : null;
    if (dynCard) dynCard.style.display = isSingleGrp ? "none" : "";
    presetBtns.forEach(btn => {
      const p = btn.getAttribute("data-preset");
      if (p === "amplitude" || p === "timing" || p === "both") {
        btn.style.display = isSingleGrp ? "none" : "";
      }
    });
    if (isSingleGrp) {
      patternCards.style.display = "none";
      patternCards.innerHTML = "";
      return;
    }
    patternCards.style.display = "grid";
    const byReg = r => genes.filter(g => g.regime === r);
    const ampList = byReg("amplitude").slice().sort((a, b) => (b.amp ?? -1) - (a.amp ?? -1));
    const timList = byReg("timing").slice().sort((a, b) => Math.abs(b.lag ?? 0) - Math.abs(a.lag ?? 0));
    const bothList = byReg("both").slice().sort((a, b) => (a.pval ?? 1) - (b.pval ?? 1));
    const totalCounts = meta.regime_counts || {};
    const fmtTop = list => list.length
      ? "Top: " + list.slice(0, 3).map(g => `<code>${esc(dispName(g))}</code>`).join(" ")
      : "<em>None at current threshold</em>";

    const specs = [
      {
        preset: "amplitude", cls: "pc-amp", title: "Amplitude Shift",
        count: totalCounts.amplitude ?? ampList.length,
        desc: "Same kinetics, higher or lower peak/level",
        sub: fmtTop(ampList),
      },
      {
        preset: "timing", cls: "pc-tim", title: "Timing / Phase Lag",
        count: totalCounts.timing ?? timList.length,
        desc: "Shifted earlier or later in time (DTW)",
        sub: fmtTop(timList),
      },
      {
        preset: "both", cls: "pc-both", title: "Both (Amp + Timing)",
        count: totalCounts.both ?? bothList.length,
        desc: "Shifted in time AND scaled in magnitude",
        sub: fmtTop(bothList),
      },
      {
        preset: "all", cls: "pc-all", title: "All / Exploratory",
        count: meta.total_genes,
        desc: `${meta.n_sig_q05 ?? 0} genes q ≤ 0.05 · ${meta.n_sig_p01 ?? 0} genes p ≤ 0.01`,
        sub: "Click to reset filters & sort by p-val",
      },
    ];
    patternCards.innerHTML = specs.map(s =>
      `<button type="button" class="ltx-pcard ${s.cls}${activePreset === s.preset ? " active" : ""}" data-card-preset="${s.preset}">` +
      `<div class="pc-top"><span class="pc-title">${esc(s.title)}</span><span class="pc-count">${s.count}</span></div>` +
      `<div class="pc-desc">${esc(s.desc)}</div>` +
      `<div class="pc-sub">${s.sub}</div></button>`
    ).join("");
    Array.from(patternCards.querySelectorAll("[data-card-preset]")).forEach(el => {
      el.addEventListener("click", () => {
        const p = el.getAttribute("data-card-preset");
        activePreset = p;
        tableLimit = TABLE_STEP;
        if (p === "amplitude") {
          sortKey = "amp"; sortAsc = false;
          if (ampList.length) activeGene = ampList[0].gene;
        } else if (p === "timing") {
          sortKey = "abs_lag"; sortAsc = false;
          if (timList.length) activeGene = timList[0].gene;
        } else if (p === "both") {
          sortKey = "pval"; sortAsc = true;
          if (bothList.length) activeGene = bothList[0].gene;
        } else {
          sortKey = "pval"; sortAsc = true;
        }
        renderAll();
      });
    });
  }

  function filteredRows() {
    const cdata = DATA.contrasts[activeContrast];
    const q = inpSearch.value.trim().toLowerCase();
    const reg = selRegime.value;
    const dirF = selDirection ? selDirection.value : "";
    const dualF = selDualRegime ? selDualRegime.value : "";
    const st = selStatus.value;
    const pw = selPathway.value;
    const pwSet = pw ? pathwayLookup[pw] : null;
    const maxQ = parseFloat(inpMaxQ.value);
    const minTpm = inpMinTpm ? parseFloat(inpMinTpm.value) : NaN;
    const base = cdata.genes.filter(g => {
      if (activePreset === "q05" && (g.qval === null || g.qval > 0.05)) return false;
      if (activePreset === "p01" && (g.pval === null || g.pval > 0.01)) return false;
      if (activePreset === "amplitude" && g.regime !== "amplitude") return false;
      if (activePreset === "timing" && g.regime !== "timing") return false;
      if (activePreset === "both" && g.regime !== "both") return false;
      if (activePreset === "omnibus" && g.regime !== "omnibus") return false;
      if (q) {
        if (g._hay === undefined) {
          const extraHay = g.ann ? Object.values(g.ann).join(" ") : "";
          g._hay = `${g.gene} ${g.symbol || ""} ${g.biotype || ""} ${g.direction || ""} ${g.dual_regime || ""} ${extraHay}`.toLowerCase();
        }
        if (!g._hay.includes(q)) return false;
      }
      if (reg && g.regime !== reg) return false;
      if (dirF && (g.direction || "none") !== dirF) return false;
      if (dualF && (g.dual_regime || "") !== dualF) return false;
      if (st && g.status !== st) return false;
      if (pwSet && !pwSet.has(g.gene)) return false;
      if (!Number.isNaN(maxQ) && (g.qval === null || g.qval > maxQ)) return false;
      if (!Number.isNaN(minTpm) && (g.peak_tpm === null || g.peak_tpm < minTpm)) return false;
      return true;
    });
    return sortRows(base);
  }

  function dynGeneFromEvent(ev) {
    const t = ev.target;
    if (!t || !t.getAttribute) return null;
    const i = t.getAttribute("data-i");
    return i === null ? null : (dynPts[parseInt(i, 10)] || null);
  }
  svgDyn.addEventListener("mouseover", ev => {
    const g = dynGeneFromEvent(ev);
    if (!g) return;
    tooltip.style.display = "block";
    const symLine = g.symbol ? ` (${esc(g.symbol)})` : "";
    const bioLine = g.biotype ? ` | ${esc(g.biotype)}` : "";
    const extraLines = (DATA.extra_ann_cols || [])
      .filter(ac => g.ann && g.ann[ac])
      .slice(0, 3)
      .map(ac => `<br/>${esc(ac)}: ${esc(String(g.ann[ac]).slice(0, 80))}`)
      .join("");
    const dirLine = g.direction && g.direction !== "none" ? ` | dir: ${esc(g.direction)}` : "";
    const lfcLine = (g.max_lfc !== null && g.max_lfc !== undefined) ? ` | max Δ: ${g.max_lfc >= 0 ? "+" : ""}${fmt(g.max_lfc)}${g.t_max_diff !== null && g.t_max_diff !== undefined ? ` @ ${fmt(g.t_max_diff)}` : ""}` : "";
    const peakUnitShort = ((DATA.contrasts[activeContrast].meta.linear_unit || "").includes("TPM")) ? "TPM" : "abund";
    tooltip.innerHTML = `<strong>${esc(g.gene)}${symLine}</strong>${bioLine}${extraLines}<br/>` +
      `regime: ${esc(g.regime)} | status: ${esc(g.status)}${dirLine}<br/>` +
      `p: ${fmt(g.pval)} | q: ${fmt(g.qval)} | F: ${fmt(g.de_stat)}<br/>` +
      `amp: ${fmt(g.amp)} | lag: ${fmt(g.lag)}${lfcLine} | peak: ${g.peak_tpm !== null ? fmtAxis(g.peak_tpm) : "NaN"} ${peakUnitShort}`;
    tooltip.style.left = (ev.pageX + 12) + "px";
    tooltip.style.top = (ev.pageY - 12) + "px";
  });
  svgDyn.addEventListener("mousemove", ev => {
    if (tooltip.style.display === "block") {
      tooltip.style.left = (ev.pageX + 12) + "px";
      tooltip.style.top = (ev.pageY - 12) + "px";
    }
  });
  svgDyn.addEventListener("mouseout", () => { tooltip.style.display = "none"; });
  svgDyn.addEventListener("click", ev => {
    const g = dynGeneFromEvent(ev);
    if (g) selectGene(g.gene);
  });

  function updateDynSelection() {
    if (!dynScale) return;
    const oldRing = document.getElementById("ltx-dyn-sel");
    if (oldRing) oldRing.remove();
    const g = dynPts.find(p => p.gene === activeGene);
    if (!g) return;
    let fill = REG_COLOR[g.regime] || "#6b7280";
    if (lastDynColorBy !== "regime" && dynScale.cMax > dynScale.cMin) {
      const sc = lastDynColorBy === "neglogp"
        ? (g.pval !== null ? -Math.log10(Math.max(g.pval, 1e-300)) : null)
        : g.de_stat;
      const t = sc !== null ? (sc - dynScale.cMin) / (dynScale.cMax - dynScale.cMin) : 0;
      fill = heatColor(t);
    }
    const ring = svgEl("circle", {
      id: "ltx-dyn-sel",
      cx: dynScale.sx(g.lag).toFixed(1),
      cy: dynScale.sy(g.amp).toFixed(1),
      r: 7,
      fill,
      stroke: "#111827",
      "stroke-width": 2,
      "pointer-events": "none",
    });
    svgDyn.appendChild(ring);
  }

  function selectGene(geneName) {
    activeGene = geneName;
    updateDynSelection();
    if (tbody) {
      Array.from(tbody.querySelectorAll("tr")).forEach(tr => {
        tr.classList.toggle("active-row", tr.getAttribute("data-gene") === activeGene);
      });
    }
    renderGene(lastRows);
  }

  function renderDynamics(rows) {
    const cdata = DATA.contrasts[activeContrast];
    const meta = cdata.meta;
    const colorBy = selColorBy ? selColorBy.value : "regime";
    const W = 520, H = 370, P = { l: 56, r: 20, t: 24, b: 48 };
    svgDyn.innerHTML = "";
    svgDyn.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const pts = rows.filter(g => g.lag !== null && g.amp !== null);

    if (dynLegend) {
      if (colorBy === "regime") {
        dynLegend.innerHTML =
          `<span class="leg-item"><span class="dot" style="background:${REG_COLOR.amplitude}"></span>amplitude</span>` +
          `<span class="leg-item"><span class="dot" style="background:${REG_COLOR.timing}"></span>timing</span>` +
          `<span class="leg-item"><span class="dot" style="background:${REG_COLOR.both}"></span>both</span>` +
          `<span class="leg-item"><span class="dot" style="background:${REG_COLOR.omnibus}"></span>omnibus</span>` +
          `<span class="leg-item"><span class="dot" style="background:${REG_COLOR.null}"></span>null</span>`;
      } else if (colorBy === "neglogp") {
        dynLegend.innerHTML =
          `<span class="leg-item">low −log10(p)</span>` +
          `<span class="heat-bar"></span>` +
          `<span class="leg-item">high −log10(p)</span>`;
      } else {
        dynLegend.innerHTML =
          `<span class="leg-item">low F-stat</span>` +
          `<span class="heat-bar"></span>` +
          `<span class="leg-item">high F-stat</span>`;
      }
    }

    if (!pts.length) {
      const t = svgEl("text", { x: W/2, y: H/2, "text-anchor": "middle", fill: "#6b7280", "font-size": 12 });
      t.textContent = "No shape decomposition points match current filters.";
      svgDyn.appendChild(t);
      return;
    }

    const maxLag = Math.max(0.5, ...pts.map(g => Math.abs(g.lag))) * 1.12;
    const maxAmp = Math.max(0.5, ...pts.map(g => g.amp)) * 1.12;
    const sx = v => P.l + ((v + maxLag) / (2 * maxLag)) * (W - P.l - P.r);
    const sy = v => H - P.b - (v / maxAmp) * (H - P.t - P.b);

    svgDyn.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
    svgDyn.appendChild(svgEl("line", { x1: sx(0), y1: P.t, x2: sx(0), y2: H - P.b, stroke: "#6b7280", "stroke-dasharray": "4,3" }));
    if (meta.amplitude_thresh !== null && meta.amplitude_thresh > 0 && meta.amplitude_thresh < maxAmp) {
      svgDyn.appendChild(svgEl("line", { x1: P.l, y1: sy(meta.amplitude_thresh), x2: W - P.r, y2: sy(meta.amplitude_thresh), stroke: "#d1d5db", "stroke-dasharray": "3,3" }));
    }
    if (meta.phase_thresh !== null && meta.phase_thresh > 0 && meta.phase_thresh < maxLag) {
      svgDyn.appendChild(svgEl("line", { x1: sx(meta.phase_thresh), y1: P.t, x2: sx(meta.phase_thresh), y2: H - P.b, stroke: "#d1d5db", "stroke-dasharray": "3,3" }));
      svgDyn.appendChild(svgEl("line", { x1: sx(-meta.phase_thresh), y1: P.t, x2: sx(-meta.phase_thresh), y2: H - P.b, stroke: "#d1d5db", "stroke-dasharray": "3,3" }));
    }
    for (let i = 0; i <= 4; i++) {
      const yv = (maxAmp * i) / 4;
      const yp = sy(yv);
      svgDyn.appendChild(svgEl("line", { x1: P.l, y1: yp, x2: W - P.r, y2: yp, stroke: "#e5e7eb" }));
      const tl = svgEl("text", { x: P.l - 8, y: yp + 4, "text-anchor": "end", "font-size": 10, fill: "#4b5563" });
      tl.textContent = yv.toFixed(1); svgDyn.appendChild(tl);
      const xv = -maxLag + (2 * maxLag * i) / 4;
      const xp = sx(xv);
      const tx = svgEl("text", { x: xp, y: H - P.b + 15, "text-anchor": "middle", "font-size": 10, fill: "#4b5563" });
      tx.textContent = xv.toFixed(1); svgDyn.appendChild(tx);
    }
    const xl = svgEl("text", { x: (P.l + W - P.r) / 2, y: H - 10, "text-anchor": "middle", "font-size": 11, fill: "#1f2937" });
    xl.textContent = "← Earlier in " + meta.diff_groups[1] + "   |   Phase Lag (DTW)   |   Later →";
    svgDyn.appendChild(xl);
    const yl = svgEl("text", { x: 16, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 11, fill: "#1f2937", transform: `rotate(-90 16 ${(P.t + H - P.b) / 2})` });
    yl.textContent = "Amplitude Shift"; svgDyn.appendChild(yl);
    // Subtle corner quadrant labels for immediate pattern interpretation
    const qStyle = { "font-size": 8.5, fill: "#9ca3af", "font-weight": 600, "letter-spacing": "0.03em" };
    const qTL = svgEl("text", { x: P.l + 6, y: P.t + 12, "text-anchor": "start", ...qStyle });
    qTL.textContent = "BOTH (EARLIER + SCALED)"; svgDyn.appendChild(qTL);
    const qTR = svgEl("text", { x: W - P.r - 6, y: P.t + 12, "text-anchor": "end", ...qStyle });
    qTR.textContent = "BOTH (LATER + SCALED)"; svgDyn.appendChild(qTR);
    const qBL = svgEl("text", { x: P.l + 6, y: H - P.b - 6, "text-anchor": "start", ...qStyle });
    qBL.textContent = "← TIMING (EARLIER)"; svgDyn.appendChild(qBL);
    const qBR = svgEl("text", { x: W - P.r - 6, y: H - P.b - 6, "text-anchor": "end", ...qStyle });
    qBR.textContent = "TIMING (LATER) →"; svgDyn.appendChild(qBR);
    const qMid = svgEl("text", { x: sx(0), y: P.t + 26, "text-anchor": "middle", ...qStyle });
    qMid.textContent = "AMPLITUDE ONLY"; svgDyn.appendChild(qMid);

    // Precompute continuous color scales if requested
    let cMin = 0, cMax = 1;
    const scoreOf = g => {
      if (colorBy === "neglogp") return g.pval !== null ? -Math.log10(Math.max(g.pval, 1e-300)) : null;
      if (colorBy === "fstat") return g.de_stat;
      return null;
    };
    if (colorBy !== "regime") {
      const sv = pts.map(scoreOf).filter(v => v !== null && !Number.isNaN(v));
      if (sv.length) { cMin = Math.min(...sv); cMax = Math.max(...sv); }
    }

    dynPts = pts;
    lastDynColorBy = colorBy;
    dynScale = { sx, sy, cMin, cMax };
    const rad = pts.length > 3000 ? 2.4 : (pts.length > 1000 ? 3.2 : 4.2);
    const dedupNull = pts.length > 2500;
    const seenNull = dedupNull ? new Set() : null;
    const nullHtml = [];
    const sigHtml = [];
    pts.forEach((g, i) => {
      const px = sx(g.lag);
      const py = sy(g.amp);
      if (dedupNull && g.regime === "null") {
        const key = `${Math.round(px / 2)},${Math.round(py / 2)}`;
        if (seenNull.has(key)) return;
        seenNull.add(key);
      }
      let fill = REG_COLOR[g.regime] || "#6b7280";
      let opacity = g.regime === "null" ? 0.42 : 0.86;
      if (colorBy !== "regime") {
        const sc = scoreOf(g);
        const t = (sc !== null && cMax > cMin) ? (sc - cMin) / (cMax - cMin) : 0;
        fill = heatColor(t);
        opacity = 0.35 + 0.62 * t;
      }
      const circ = `<circle data-i="${i}" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${rad}" fill="${fill}" fill-opacity="${opacity.toFixed(2)}" style="cursor:pointer"/>`;
      if (g.regime === "null") nullHtml.push(circ);
      else sigHtml.push(circ);
    });
    svgDyn.insertAdjacentHTML("beforeend", nullHtml.join("") + sigHtml.join(""));
    updateDynSelection();
  }

  function renderGene(rows) {
    const cdata = DATA.contrasts[activeContrast];
    const g = rows.find(r => r.gene === activeGene) || rows[0] || cdata.genes[0];
    if (!g) {
      geneBanner.textContent = "No genes match current filters.";
      if (patternCallout) { patternCallout.style.display = "none"; patternCallout.innerHTML = ""; }
      if (trajLegend) trajLegend.innerHTML = "";
      if (diffLabel) diffLabel.textContent = "";
      svgTraj.innerHTML = "";
      svgDiff.innerHTML = "";
      return;
    }
    activeGene = g.gene;
    const meta = cdata.meta;
    const tGrid = cdata.time_grid;
    const groups = meta.groups;
    const center = chkCenter.checked;
    const showCI = chkCI.checked;
    const showObs = chkObs.checked;
    const showPeaks = chkPeaks ? chkPeaks.checked : true;
    const covName = selCov.value;

    const scaleMode = selScale ? selScale.value : "log2";
    const toLinear = (scaleMode === "linear") && (meta.transform === "log2");
    const priorVal = (meta.prior !== undefined && meta.prior !== null) ? meta.prior : 1.0;
    const linLabel = meta.linear_unit || "Normalized TPM";
    const linShort = linLabel.includes("TPM") ? "TPM" : "abund";
    const tpmScale = g.tpm_scale || 1.0;
    const conv = v => {
      if (v === null || v === undefined || Number.isNaN(v)) return null;
      return toLinear ? Math.max(0.0, Math.pow(2.0, Math.min(v, 50)) - priorVal) * tpmScale : v;
    };

    const symTag = g.symbol && g.symbol !== g.gene ? ` <span class="gene-sym">(${esc(g.symbol)})</span>` : "";
    const bioTag = g.biotype ? ` <span class="badge badge-bio">${esc(g.biotype)}</span>` : "";
    const extraAnnItems = (DATA.extra_ann_cols || [])
      .filter(ac => g.ann && g.ann[ac])
      .map(ac => [ac, String(g.ann[ac])]);
    const shortAnns = extraAnnItems.filter(([, v]) => v.length <= 42)
      .map(([k, v]) => ` <span class="badge badge-ann">${esc(k)}: ${esc(v)}</span>`).join("");
    const longList = extraAnnItems.filter(([, v]) => v.length > 42)
      .map(([k, v]) => `<div class="gene-ann-line"><strong>${esc(k)}:</strong> ${esc(v)}</div>`);
    let longAnns = longList.slice(0, 3).join("");
    if (longList.length > 3) {
      longAnns += `<details class="gene-ann-more"><summary>More annotations (${longList.length - 3})</summary>${longList.slice(3).join("")}</details>`;
    }
    const peakTag = (g.peak_tpm !== null && g.peak_tpm !== undefined) ? ` <code>peak=${fmtAxis(g.peak_tpm)} ${linShort}</code>` : "";
    const meanTag = (g.gene_mean !== null && g.gene_mean !== undefined) ? ` <code>mean=${fmt(g.gene_mean)}</code>` : "";
    const dirTag = (g.direction && g.direction !== "none") ? ` <span class="badge">${esc(g.direction)}</span>` : "";
    const lfcTag = (g.max_lfc !== null && g.max_lfc !== undefined) ? ` <code>max Δ=${g.max_lfc >= 0 ? "+" : ""}${fmt(g.max_lfc)}${g.t_max_diff !== null && g.t_max_diff !== undefined ? ` @ ${fmt(g.t_max_diff)}` : ""}</code>` : "";
    const onsetTag = (g.t_onset !== null && g.t_onset !== undefined) ? ` <code>onset=${fmt(g.t_onset)}</code>` : "";
    const isPinned = pinnedGenes.includes(g.gene);
    const pinBtn = `<button type="button" id="ltx-pin-active" class="ltx-pin-btn${isPinned ? " pinned" : ""}" title="Pin gene to shortlist">${isPinned ? "★ Pinned" : "☆ Pin"}</button>`;
    geneBanner.innerHTML = `${pinBtn} <strong>${esc(g.gene)}</strong>${symTag}${bioTag}${shortAnns} <span class="badge">${esc(g.regime)}</span>${dirTag} <span class="badge status-${esc(g.status)}">${esc(g.status)}</span> ` +
      `<code>F=${fmt(g.de_stat)}</code> <code>p=${fmt(g.pval)}</code> <code>q=${fmt(g.qval)}</code> <code>amp=${fmt(g.amp)}</code> <code>lag=${fmt(g.lag)}</code>${lfcTag}${onsetTag}${peakTag}${meanTag}${longAnns}`;
    const pinActiveEl = document.getElementById("ltx-pin-active");
    if (pinActiveEl) pinActiveEl.addEventListener("click", () => togglePin(g.gene));

    // Compute fitted peak times & peak TPMs for diff_groups (restricted to overlap domain when available)
    const ovRange = meta.overlap_range;
    let ovIdxMask = null;
    if (Array.isArray(ovRange) && ovRange.length === 2) {
      const m = tGrid.map(t => t >= ovRange[0] - 1e-6 && t <= ovRange[1] + 1e-6);
      if (m.filter(Boolean).length >= 2) ovIdxMask = m;
    }
    const ga = meta.diff_groups[0];
    const gb = meta.diff_groups[1];
    const idxA = groups.indexOf(ga);
    const idxB = groups.indexOf(gb);
    const toTpmSafe = v => (v === null || v === undefined || Number.isNaN(v)) ? null : (meta.transform === "log2" ? Math.max(0.0, Math.pow(2.0, Math.min(v, 50)) - priorVal) : Math.max(0.0, v)) * tpmScale;
    const peakInfo = grpIdx => {
      if (grpIdx < 0 || !g.means[grpIdx]) return null;
      let bestI = -1, bestV = -Infinity;
      for (let i = 0; i < tGrid.length; i++) {
        if (ovIdxMask && !ovIdxMask[i]) continue;
        const mv = g.means[grpIdx][i];
        if (mv !== null && mv > bestV) { bestV = mv; bestI = i; }
      }
      return bestI >= 0 ? { idx: bestI, t: tGrid[bestI], val: bestV, tpm: toTpmSafe(bestV) } : null;
    };
    const pkA = peakInfo(idxA);
    const pkB = peakInfo(idxB);

    if (patternCallout) {
      patternCallout.style.display = "block";
      const isSingleGrpCall = (meta.groups || []).length <= 1;
      patternCallout.className = isSingleGrpCall ? "ltx-pattern-callout" : `ltx-pattern-callout callout-${g.regime}`;
      const nm = esc(dispName(g));
      const warpTxt = (g.warp_red !== null && g.warp_red !== undefined) ? `, warp reduction ${(g.warp_red * 100).toFixed(0)}%` : "";
      const lagDir = (g.lag !== null && g.lag > 0) ? "later" : "earlier";
      const lagAbs = g.lag !== null ? Math.abs(g.lag).toFixed(2) : "NaN";
      const tUnit = meta.time_col || "time";
      const fcTxt = (pkA && pkB && pkA.tpm !== null && pkB.tpm !== null && pkA.tpm > 0.1)
        ? ` (peak ${fmtAxis(pkB.tpm)} vs ${fmtAxis(pkA.tpm)} ${linShort}, ${(pkB.tpm / pkA.tpm).toFixed(2)}×)`
        : (pkA && pkB && pkA.tpm !== null && pkB.tpm !== null ? ` (peak ${fmtAxis(pkB.tpm)} vs ${fmtAxis(pkA.tpm)} ${linShort})` : "");
      const pkTimeTxt = (pkA && pkB)
        ? `peak at ${pkB.t.toFixed(1)} vs ${pkA.t.toFixed(1)} ${esc(tUnit)}`
        : "";
      if (isSingleGrpCall) {
        const sigLabel = (g.qval !== null && g.qval <= 0.05) ? "significant change over time" : "not significant at q ≤ 0.05";
        const pkSingle = pkA ? ` at ${pkA.t.toFixed(1)} ${esc(tUnit)}` : "";
        patternCallout.innerHTML = `<strong>Time-course trajectory:</strong> ${nm} (${sigLabel}; q=${fmt(g.qval)}, peak=${g.peak_tpm !== null ? fmtAxis(g.peak_tpm) : "NaN"} ${linShort}${pkSingle}).`;
      } else if (g.regime === "timing") {
        patternCallout.innerHTML = `<strong>Timing shift:</strong> ${nm} shifts <strong>${lagAbs} ${esc(tUnit)} ${lagDir}</strong> in ${esc(gb)} vs ${esc(ga)} (${pkTimeTxt}; DTW lag ${g.lag >= 0 ? "+" : ""}${fmt(g.lag)}${warpTxt}).`;
      } else if (g.regime === "amplitude") {
        patternCallout.innerHTML = `<strong>Amplitude shift:</strong> ${nm} differs mainly in magnitude between ${esc(gb)} and ${esc(ga)}${fcTxt} (warped amp ${fmt(g.amp)}, lag ${g.lag >= 0 ? "+" : ""}${fmt(g.lag)}).`;
      } else if (g.regime === "both") {
        patternCallout.innerHTML = `<strong>Amplitude + Timing shift:</strong> ${nm} shifts <strong>${lagAbs} ${esc(tUnit)} ${lagDir}</strong> AND changes magnitude${fcTxt} (${pkTimeTxt}; amp ${fmt(g.amp)}, lag ${g.lag >= 0 ? "+" : ""}${fmt(g.lag)}${warpTxt}).`;
      } else if (g.regime === "omnibus") {
        patternCallout.innerHTML = `<strong>Omnibus significant trajectory difference:</strong> ${nm} passes FDR (q=${fmt(g.qval)}) but lies below the amplitude/timing effect-size cutoffs (amp=${fmt(g.amp)}, lag=${g.lag !== null && g.lag >= 0 ? "+" : ""}${fmt(g.lag)}${warpTxt}).`;
      } else {
        patternCallout.innerHTML = `<strong>Not gated as DE shift:</strong> exploratory metrics amp=${fmt(g.amp)}, lag=${g.lag !== null && g.lag >= 0 ? "+" : ""}${fmt(g.lag)}${warpTxt}${pkTimeTxt ? ` (${pkTimeTxt})` : ""}.`;
      }
    }

    // Compute extrapolated bands outside pairwise group overlap range
    const tMinAll = tGrid.length ? Math.min(...tGrid) : 0;
    const tMaxAll = tGrid.length ? Math.max(...tGrid) : 1;
    const extrapBands = [];
    if (Array.isArray(ovRange) && ovRange.length === 2) {
      if (ovRange[0] > tMinAll + 1e-6) extrapBands.push([tMinAll, Math.min(ovRange[0], tMaxAll)]);
      if (ovRange[1] < tMaxAll - 1e-6) extrapBands.push([Math.max(ovRange[1], tMinAll), tMaxAll]);
    }

    // Clean HTML legend strip ABOVE the plot so it never collides with data lines
    if (trajLegend) {
      const grpItems = groups.map((grp, gi) => {
        const col = PALETTE[gi % PALETTE.length];
        return `<span class="leg-item"><span class="line-solid" style="background:${col}"></span>${esc(grp)} (fit)</span>`;
      }).join("");
      const repItem = (showObs && obsPts(g.gene).length)
        ? `<span class="leg-item"><span class="line-thin"></span>replicates</span>` : "";
      const covItem = (covName && DATA.cov_series[covName])
        ? `<span class="leg-item"><span class="line-dash"></span>${esc(covName)} (right axis)</span>` : "";
      const exItem = extrapBands.length
        ? `<span class="leg-item"><span class="box-extrap"></span>extrapolated</span>` : "";
      trajLegend.innerHTML = grpItems + repItem + covItem + exItem;
    }

    const W = 560, H = 250, P = { l: 58, r: covName ? 70 : 18, t: 14, b: 28 };
    svgTraj.innerHTML = "";
    svgTraj.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const rawPts = obsPts(g.gene);
    const sBase = {};
    if (center && rawPts.length) {
      const sMin = {};
      rawPts.forEach(p => { if (!(p[0] in sMin) || p[2] < sMin[p[0]][0]) sMin[p[0]] = [p[2], conv(p[3])]; });
      Object.keys(sMin).forEach(k => sBase[k] = sMin[k][1] || 0);
    }
    const yVals = [];
    const baseShifts = g.means.map(arr => {
      const v0 = conv(arr[0]);
      return (center && v0 !== null) ? v0 : 0;
    });
    const meansPlot = g.means.map((arr, gi) => arr.map(v => {
      const cv = conv(v);
      return cv === null ? null : cv - baseShifts[gi];
    }));
    const ciLoPlot = g.means.map((arr, gi) => arr.map((v, ti) => {
      if (v === null || g.se[gi][ti] === null) return null;
      return conv(v - 1.96 * g.se[gi][ti]) - baseShifts[gi];
    }));
    const ciHiPlot = g.means.map((arr, gi) => arr.map((v, ti) => {
      if (v === null || g.se[gi][ti] === null) return null;
      return conv(v + 1.96 * g.se[gi][ti]) - baseShifts[gi];
    }));
    meansPlot.forEach((arr, gi) => arr.forEach((v, ti) => {
      if (v === null) return;
      yVals.push(v);
      if (showCI && ciLoPlot[gi][ti] !== null) { yVals.push(ciLoPlot[gi][ti]); yVals.push(ciHiPlot[gi][ti]); }
    }));
    if (showObs) rawPts.forEach(p => {
      const pv = conv(p[3]);
      if (pv !== null) yVals.push(pv - (center ? (sBase[p[0]] || 0) : 0));
    });

    if (!yVals.length || !tGrid.length) {
      const t = svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#6b7280", "font-size": 12 });
      t.textContent = "No fitted trajectory (low_expr / filtered)";
      svgTraj.appendChild(t);
      if (diffLabel) diffLabel.textContent = "";
      svgDiff.innerHTML = "";
      return;
    }

    const tMin = Math.min(...tGrid), tMax = Math.max(...tGrid);
    const yMinRaw = Math.min(...yVals), yMaxRaw = Math.max(...yVals);
    const yPad = Math.max(scaleMode === "linear" ? 0.5 : 0.15, (yMaxRaw - yMinRaw) * 0.1);
    const yMin = (scaleMode === "linear" && !center) ? Math.max(0, yMinRaw - yPad * 0.3) : (yMinRaw - yPad);
    const yMax = yMaxRaw + yPad;
    const sx = t => P.l + ((t - tMin) / Math.max(tMax - tMin, 1e-6)) * (W - P.l - P.r);
    const sy = y => H - P.b - ((y - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - P.t - P.b);

    svgTraj.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
    extrapBands.forEach(([x0, x1]) => {
      const px0 = sx(x0), px1 = sx(x1);
      if (px1 > px0 + 0.5) {
        svgTraj.appendChild(svgEl("rect", { x: px0, y: P.t, width: px1 - px0, height: H - P.t - P.b, fill: "#9ca3af", "fill-opacity": 0.14 }));
        if (px1 - px0 >= 44) {
          const exLbl = svgEl("text", { x: (px0 + px1) / 2, y: P.t + 12, "text-anchor": "middle", "font-size": 8.5, fill: "#6b7280", "font-style": "italic" });
          exLbl.textContent = "extrapolated";
          svgTraj.appendChild(exLbl);
        }
      }
    });
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + ((yMax - yMin) * i) / 4;
      const yp = sy(yv);
      svgTraj.appendChild(svgEl("line", { x1: P.l, y1: yp, x2: W - P.r, y2: yp, stroke: "#e5e7eb" }));
      const tl = svgEl("text", { x: P.l - 7, y: yp + 4, "text-anchor": "end", "font-size": 10, fill: "#4b5563" });
      tl.textContent = scaleMode === "linear" ? fmtAxis(yv) : yv.toFixed(1);
      svgTraj.appendChild(tl);
    }
    const yTitle = svgEl("text", { x: 15, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 10.5, fill: "#374151", transform: `rotate(-90 15 ${(P.t + H - P.b) / 2})` });
    yTitle.textContent = scaleMode === "linear" ? (center ? `Δ ${linShort}` : linLabel) : (center ? "Δ Expression" : "Expression (log2)");
    svgTraj.appendChild(yTitle);

    if (showObs && rawPts.length) {
      const bySubj = {};
      rawPts.forEach(p => { if (!bySubj[p[0]]) bySubj[p[0]] = []; bySubj[p[0]].push(p); });
      Object.values(bySubj).forEach(list => {
        list.sort((a, b) => a[2] - b[2]);
        const rawGi = list[0][1];
        const grpName = SAMPLE_GROUPS ? SAMPLE_GROUPS[rawGi] : null;
        const resolvedGi = grpName !== null ? groups.indexOf(grpName) : rawGi;
        if (resolvedGi < 0) return;
        const col = PALETTE[resolvedGi % PALETTE.length];
        const yP = p => conv(p[3]) - (center ? (sBase[p[0]] || 0) : 0);
        const d = list.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p[2]).toFixed(1)},${sy(yP(p)).toFixed(1)}`).join(" ");
        svgTraj.appendChild(svgEl("path", { d, fill: "none", stroke: col, "stroke-opacity": 0.30, "stroke-width": 1.15 }));
        list.forEach(p => svgTraj.appendChild(svgEl("circle", { cx: sx(p[2]), cy: sy(yP(p)), r: 2.3, fill: col, "fill-opacity": 0.45 })));
      });
    }

    groups.forEach((grp, gi) => {
      const col = PALETTE[gi % PALETTE.length];
      if (showCI) {
        const up = [], lo = [];
        for (let i = 0; i < tGrid.length; i++) {
          if (ciLoPlot[gi][i] !== null && ciHiPlot[gi][i] !== null) {
            up.push(`${sx(tGrid[i]).toFixed(1)},${sy(ciHiPlot[gi][i]).toFixed(1)}`);
            lo.unshift(`${sx(tGrid[i]).toFixed(1)},${sy(ciLoPlot[gi][i]).toFixed(1)}`);
          }
        }
        if (up.length) svgTraj.appendChild(svgEl("polygon", { points: up.concat(lo).join(" "), fill: col, "fill-opacity": 0.14 }));
      }
      const dSegs = [];
      let started = false;
      for (let i = 0; i < tGrid.length; i++) {
        if (meansPlot[gi][i] === null) { started = false; continue; }
        dSegs.push(`${started ? "L" : "M"}${sx(tGrid[i]).toFixed(1)},${sy(meansPlot[gi][i]).toFixed(1)}`);
        started = true;
      }
      if (dSegs.length) svgTraj.appendChild(svgEl("path", { d: dSegs.join(" "), fill: "none", stroke: col, "stroke-width": 2.4 }));
    });

    // Optional peak-time markers & Δpeak bracket comparing diff_groups
    if (showPeaks && pkA && pkB) {
      const colA = PALETTE[idxA % PALETTE.length];
      const colB = PALETTE[idxB % PALETTE.length];
      const xA = sx(pkA.t), xB = sx(pkB.t);
      svgTraj.appendChild(svgEl("line", { x1: xA, y1: P.t, x2: xA, y2: H - P.b, stroke: colA, "stroke-dasharray": "2,3", "stroke-opacity": 0.65 }));
      svgTraj.appendChild(svgEl("line", { x1: xB, y1: P.t, x2: xB, y2: H - P.b, stroke: colB, "stroke-dasharray": "2,3", "stroke-opacity": 0.65 }));
      svgTraj.appendChild(svgEl("circle", { cx: xA, cy: sy(meansPlot[idxA][pkA.idx]), r: 4.0, fill: colA, stroke: "#fff", "stroke-width": 1.2 }));
      svgTraj.appendChild(svgEl("circle", { cx: xB, cy: sy(meansPlot[idxB][pkB.idx]), r: 4.0, fill: colB, stroke: "#fff", "stroke-width": 1.2 }));
      if (Math.abs(xB - xA) >= 14) {
        const yBr = P.t + 10;
        svgTraj.appendChild(svgEl("line", { x1: xA, y1: yBr, x2: xB, y2: yBr, stroke: "#374151", "stroke-width": 1.4 }));
        const dt = pkB.t - pkA.t;
        const lbl = svgEl("text", { x: (xA + xB) / 2, y: yBr - 3, "text-anchor": "middle", "font-size": 9, fill: "#111827", "font-weight": 600 });
        lbl.textContent = `Δpeak ${dt >= 0 ? "+" : ""}${dt.toFixed(1)}`;
        svgTraj.appendChild(lbl);
      }
    }

    if (covName && DATA.cov_series[covName]) {
      const cs = DATA.cov_series[covName];
      const allCv = [];
      Object.values(cs).forEach(arr => arr.forEach(p => { if (p[1] !== null) allCv.push(p[1]); }));
      if (allCv.length) {
        const cMin = Math.min(...allCv), cMax = Math.max(...allCv);
        const syC = v => H - P.b - ((v - cMin) / Math.max(cMax - cMin, 1e-6)) * (H - P.t - P.b);
        groups.forEach((grp, gi) => {
          const pts = (cs[grp] || []).filter(p => p[1] !== null);
          if (!pts.length) return;
          const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${syC(p[1]).toFixed(1)}`).join(" ");
          svgTraj.appendChild(svgEl("path", { d, fill: "none", stroke: PALETTE[gi % PALETTE.length], "stroke-dasharray": "5,3", "stroke-width": 1.6, "stroke-opacity": 0.80 }));
        });
        [cMin, (cMin + cMax) / 2, cMax].forEach(cv => {
          const tc = svgEl("text", { x: W - P.r + 6, y: syC(cv) + 4, "font-size": 9.5, fill: "#4b5563" });
          tc.textContent = fmtAxis(cv); svgTraj.appendChild(tc);
        });
        const crTitle = svgEl("text", { x: W - 12, y: (P.t + H - P.b) / 2, "text-anchor": "middle", "font-size": 10, fill: "#4b5563", transform: `rotate(90 ${W - 12} ${(P.t + H - P.b) / 2})` });
        crTitle.textContent = covName;
        svgTraj.appendChild(crTitle);
      }
    }

    // Difference curve panel with clean header label, left y-axis ticks, and +/- fill
    const unitTag = scaleMode === "linear" ? `Δ ${linShort}` : "log2FC";
    const isSingleGrp = (meta.diff_groups[0] === meta.diff_groups[1]);
    if (diffLabel) {
      diffLabel.textContent = isSingleGrp
        ? `Change from baseline t0 (${unitTag})`
        : `Difference curve (${unitTag}): ${center ? "Δ " : ""}${meta.diff_groups[1]} − ${meta.diff_groups[0]}`;
    }
    const DH = 112, DP = { l: 58, r: covName ? 70 : 18, t: 8, b: 30 };
    svgDiff.innerHTML = "";
    svgDiff.setAttribute("viewBox", `0 0 ${W} ${DH}`);
    const dA = groups.indexOf(meta.diff_groups[0]);
    const dB = groups.indexOf(meta.diff_groups[1]);
    let rawDiff = tGrid.map(() => null);
    if (isSingleGrp && dA >= 0) {
      const m0 = g.means[dA][0];
      rawDiff = g.means[dA].map(v => (v === null || m0 === null) ? null : v - m0);
    } else if (dA >= 0 && dB >= 0) {
      rawDiff = g.means[dB].map((v, i) => (v === null || g.means[dA][i] === null) ? null : v - g.means[dA][i]);
    }
    if (toLinear) {
      const idxA = groups.indexOf(meta.diff_groups[0]);
      const idxB = groups.indexOf(meta.diff_groups[1]);
      if (isSingleGrp && idxA >= 0) {
        const v0 = conv(g.means[idxA][0]);
        rawDiff = tGrid.map((_, i) => {
          const v = conv(g.means[idxA][i]);
          return (v === null || v0 === null) ? null : (v - v0);
        });
      } else if (idxA >= 0 && idxB >= 0) {
        rawDiff = tGrid.map((_, i) => {
          const va = conv(g.means[idxA][i]);
          const vb = conv(g.means[idxB][i]);
          return (va === null || vb === null) ? null : (vb - va);
        });
      }
    }
    const dBase = (center && rawDiff[0] !== null) ? rawDiff[0] : 0;
    const dArr = rawDiff.map(v => v === null ? null : v - dBase);
    const dv = dArr.filter(v => v !== null);
    if (!dv.length) return;
    const dMin = Math.min(0, ...dv), dMax = Math.max(0, ...dv);
    const dPad = Math.max(scaleMode === "linear" ? 0.5 : 0.1, (dMax - dMin) * 0.14);
    const yLo = dMin - dPad, yHi = dMax + dPad;
    const syD = y => DH - DP.b - ((y - yLo) / Math.max(yHi - yLo, 1e-6)) * (DH - DP.t - DP.b);
    const y0p = syD(0);
    svgDiff.appendChild(svgEl("rect", { x: DP.l, y: DP.t, width: W - DP.l - DP.r, height: DH - DP.t - DP.b, fill: "#fafafa", stroke: "#e5e7eb" }));
    extrapBands.forEach(([x0, x1]) => {
      const px0 = sx(x0), px1 = sx(x1);
      if (px1 > px0 + 0.5) {
        svgDiff.appendChild(svgEl("rect", { x: px0, y: DP.t, width: px1 - px0, height: DH - DP.t - DP.b, fill: "#9ca3af", "fill-opacity": 0.14 }));
      }
    });
    svgDiff.appendChild(svgEl("line", { x1: DP.l, y1: y0p, x2: W - DP.r, y2: y0p, stroke: "#6b7280", "stroke-dasharray": "3,3" }));
    [dMin, 0, dMax].forEach(yv => {
      if (Math.abs(yv) > 1e-9 || (dMin < 0 && dMax > 0) || (yv === 0)) {
        const ty = svgEl("text", { x: DP.l - 7, y: syD(yv) + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#4b5563" });
        ty.textContent = scaleMode === "linear" ? fmtAxis(yv) : yv.toFixed(1);
        svgDiff.appendChild(ty);
      }
    });
    // Shaded positive (red) and negative (blue) polygons
    const posTop = [], posBot = [], negTop = [], negBot = [];
    for (let i = 0; i < tGrid.length; i++) {
      if (dArr[i] === null) continue;
      const xp = sx(tGrid[i]).toFixed(1);
      const vp = dArr[i];
      posTop.push(`${xp},${syD(Math.max(vp, 0)).toFixed(1)}`);
      posBot.unshift(`${xp},${y0p.toFixed(1)}`);
      negTop.push(`${xp},${syD(Math.min(vp, 0)).toFixed(1)}`);
      negBot.unshift(`${xp},${y0p.toFixed(1)}`);
    }
    if (posTop.length) svgDiff.appendChild(svgEl("polygon", { points: posTop.concat(posBot).join(" "), fill: "#d62728", "fill-opacity": 0.16 }));
    if (negTop.length) svgDiff.appendChild(svgEl("polygon", { points: negTop.concat(negBot).join(" "), fill: "#1f77b4", "fill-opacity": 0.16 }));
    const ddSegs = [];
    let dStarted = false;
    for (let i = 0; i < tGrid.length; i++) {
      if (dArr[i] === null) { dStarted = false; continue; }
      ddSegs.push(`${dStarted ? "L" : "M"}${sx(tGrid[i]).toFixed(1)},${syD(dArr[i]).toFixed(1)}`);
      dStarted = true;
    }
    if (ddSegs.length) svgDiff.appendChild(svgEl("path", { d: ddSegs.join(" "), fill: "none", stroke: "#111827", "stroke-width": 2 }));
    for (let i = 0; i <= 4; i++) {
      const tv = tMin + ((tMax - tMin) * i) / 4;
      const tx = svgEl("text", { x: sx(tv), y: DH - 12, "text-anchor": "middle", "font-size": 10, fill: "#4b5563" });
      tx.textContent = tv.toFixed(1); svgDiff.appendChild(tx);
    }
    const xt = svgEl("text", { x: (DP.l + W - DP.r) / 2, y: DH - 1, "text-anchor": "middle", "font-size": 10, fill: "#4b5563" });
    xt.textContent = meta.time_col || "time";
    svgDiff.appendChild(xt);
  }

  function togglePin(geneName) {
    const idx = pinnedGenes.indexOf(geneName);
    if (idx >= 0) pinnedGenes.splice(idx, 1);
    else if (pinnedGenes.length < 25) pinnedGenes.push(geneName);
    renderShortlist();
    renderTable(lastRows);
    renderGene(lastRows);
  }

  function renderShortlist() {
    if (!shortlistBar || !shortlistChips) return;
    if (!pinnedGenes.length) {
      shortlistBar.style.display = "none";
      if (overlayCard) overlayCard.style.display = "none";
      return;
    }
    shortlistBar.style.display = "flex";
    const cdata = DATA.contrasts[activeContrast];
    const gMap = {};
    cdata.genes.forEach(g => { gMap[g.gene] = g; });
    shortlistChips.innerHTML = pinnedGenes.map(gn => {
      const gg = gMap[gn];
      const lbl = gg ? dispName(gg) : gn;
      return `<button type="button" class="ltx-pin-chip" data-unpin="${esc(gn)}" title="Click to remove">${esc(lbl)} ×</button>`;
    }).join("");
    Array.from(shortlistChips.querySelectorAll("[data-unpin]")).forEach(b => {
      b.addEventListener("click", () => togglePin(b.getAttribute("data-unpin")));
    });
    renderMultiGeneOverlay();
  }

  function renderMultiGeneOverlay() {
    if (!overlayCard || !svgOverlay || !chkOverlay) return;
    if (!chkOverlay.checked || pinnedGenes.length < 2 || pinnedGenes.length > 5) {
      overlayCard.style.display = "none";
      return;
    }
    const cdata = DATA.contrasts[activeContrast];
    const meta = cdata.meta;
    const tGrid = cdata.time_grid;
    const groups = meta.groups || [];
    const scaleMode = selScale ? selScale.value : "log2";
    const toLinear = (scaleMode === "linear") && (meta.transform === "log2");
    const priorVal = (meta.prior !== undefined && meta.prior !== null) ? meta.prior : 1.0;
    const center = chkCenter ? chkCenter.checked : false;
    const isSingleGrp = groups.length <= 1;
    const idxA = groups.indexOf(meta.diff_groups[0]);
    const idxB = groups.indexOf(meta.diff_groups[1]);

    const gMap = {};
    cdata.genes.forEach(g => { gMap[g.gene] = g; });
    const series = [];
    pinnedGenes.forEach((gn, si) => {
      const g = gMap[gn];
      if (!g) return;
      const sc = g.tpm_scale || 1.0;
      const conv = v => (v === null || v === undefined || Number.isNaN(v)) ? null : (toLinear ? Math.max(0.0, Math.pow(2.0, Math.min(v, 50)) - priorVal) * sc : v);
      let vals;
      if (isSingleGrp && idxA >= 0 && g.means[idxA]) {
        vals = g.means[idxA].map(v => conv(v));
      } else if (idxA >= 0 && idxB >= 0 && g.means[idxA] && g.means[idxB]) {
        vals = tGrid.map((_, i) => {
          if (toLinear) {
            const va = conv(g.means[idxA][i]), vb = conv(g.means[idxB][i]);
            return (va === null || vb === null) ? null : (vb - va);
          }
          const va = g.means[idxA][i], vb = g.means[idxB][i];
          return (va === null || vb === null) ? null : (vb - va);
        });
      } else {
        return;
      }
      const b0 = (center && vals[0] !== null) ? vals[0] : 0;
      vals = vals.map(v => v === null ? null : v - b0);
      series.push({ name: dispName(g), color: PALETTE[si % PALETTE.length], vals });
    });
    if (series.length < 2) { overlayCard.style.display = "none"; return; }
    overlayCard.style.display = "block";
    if (overlayLegend) {
      overlayLegend.innerHTML = series.map(s => `<span class="leg-item"><span class="line-solid" style="background:${s.color}"></span>${esc(s.name)}</span>`).join("");
    }
    const W = 720, H = 220, P = { l: 58, r: 20, t: 14, b: 30 };
    svgOverlay.innerHTML = "";
    svgOverlay.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const yAll = [];
    series.forEach(s => s.vals.forEach(v => { if (v !== null && !Number.isNaN(v)) yAll.push(v); }));
    if (!yAll.length) return;
    const tMin = Math.min(...tGrid), tMax = Math.max(...tGrid);
    const yMinRaw = Math.min(isSingleGrp ? Math.min(...yAll) : 0, ...yAll);
    const yMaxRaw = Math.max(isSingleGrp ? Math.max(...yAll) : 0, ...yAll);
    const yPad = Math.max(scaleMode === "linear" ? 0.5 : 0.15, (yMaxRaw - yMinRaw) * 0.12);
    const yMin = yMinRaw - yPad, yMax = yMaxRaw + yPad;
    const sx = t => P.l + ((t - tMin) / Math.max(tMax - tMin, 1e-6)) * (W - P.l - P.r);
    const sy = y => H - P.b - ((y - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - P.t - P.b);
    svgOverlay.appendChild(svgEl("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "#fafafa", stroke: "#e5e7eb" }));
    if (yMin <= 0 && yMax >= 0) {
      svgOverlay.appendChild(svgEl("line", { x1: P.l, y1: sy(0), x2: W - P.r, y2: sy(0), stroke: "#9ca3af", "stroke-dasharray": "3,3" }));
    }
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + ((yMax - yMin) * i) / 4;
      svgOverlay.appendChild(svgEl("line", { x1: P.l, y1: sy(yv), x2: W - P.r, y2: sy(yv), stroke: "#e5e7eb" }));
      const tl = svgEl("text", { x: P.l - 7, y: sy(yv) + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#4b5563" });
      tl.textContent = scaleMode === "linear" ? fmtAxis(yv) : yv.toFixed(1);
      svgOverlay.appendChild(tl);
      const tv = tMin + ((tMax - tMin) * i) / 4;
      const tx = svgEl("text", { x: sx(tv), y: H - P.b + 14, "text-anchor": "middle", "font-size": 9.5, fill: "#4b5563" });
      tx.textContent = tv.toFixed(1); svgOverlay.appendChild(tx);
    }
    series.forEach(s => {
      let d = "", started = false;
      for (let i = 0; i < tGrid.length; i++) {
        if (s.vals[i] === null) { started = false; continue; }
        d += `${started ? "L" : "M"}${sx(tGrid[i]).toFixed(1)},${sy(s.vals[i]).toFixed(1)} `;
        started = true;
      }
      if (d) svgOverlay.appendChild(svgEl("path", { d: d.trim(), fill: "none", stroke: s.color, "stroke-width": 2.3 }));
    });
  }

  function renderTable(rows) {
    const meta = DATA.contrasts[activeContrast].meta;
    const totalEmbedded = DATA.contrasts[activeContrast].genes.length;
    if (filterCount) {
      filterCount.textContent = totalEmbedded >= meta.total_genes
        ? `Showing ${rows.length} of ${meta.total_genes} genes`
        : `Showing ${rows.length} of ${totalEmbedded} embedded genes (${meta.total_genes} total in contrast)`;
    }
    const activeAnn = annColsMeta.filter(c => visibleAnnCols.has(c.key));
    const headCols = [
      { key: "_pin", label: "★", sortable: false },
      { key: "gene", label: "Gene", sortable: true },
    ];
    activeAnn.forEach(c => {
      headCols.push({ key: c.source === "top" ? c.key : `ann:${c.key}`, label: c.label, sortable: true });
    });
    headCols.push(
      { key: "de_stat", label: "F-stat", sortable: true },
      { key: "pval", label: "p-val", sortable: true },
      { key: "qval", label: "q-val", sortable: true },
      { key: "peak_tpm", label: "Peak TPM", sortable: true },
      { key: "status", label: "Status", sortable: false },
      { key: "amp", label: "Amplitude", sortable: true },
      { key: "max_lfc", label: "Max Δlog2", sortable: true },
      { key: "t_max_diff", label: "t_max", sortable: true },
      { key: "lag", label: "Phase Lag", sortable: true },
      { key: "direction", label: "Dir", sortable: true },
      { key: "regime", label: "Regime", sortable: false }
    );
    if (thead) {
      const arrow = k => {
        const isActive = (k === sortKey) || (k === "lag" && sortKey === "abs_lag");
        return isActive ? (sortAsc ? " ▲" : " ▼") : "";
      };
      thead.innerHTML = "<tr>" + headCols.map(c =>
        c.sortable
          ? `<th data-sort="${esc(c.key)}" data-label="${esc(c.label)}">${esc(c.label)}${arrow(c.key)}</th>`
          : `<th>${esc(c.label)}</th>`
      ).join("") + "</tr>";
      Array.from(thead.querySelectorAll("th[data-sort]")).forEach(th => {
        th.style.cursor = "pointer";
        th.addEventListener("click", () => {
          const k = th.getAttribute("data-sort");
          if (k === "lag") {
            if (sortKey === "abs_lag") sortAsc = !sortAsc;
            else { sortKey = "abs_lag"; sortAsc = false; }
          } else if (sortKey === k) {
            sortAsc = !sortAsc;
          } else {
            sortKey = k;
            sortAsc = (k === "gene" || k === "symbol" || k === "biotype" || k === "direction" || k === "pval" || k === "qval" || k.startsWith("ann:"));
          }
          tableLimit = TABLE_STEP;
          renderAll();
        });
      });
    }
    tbody.innerHTML = "";
    rows.slice(0, tableLimit).forEach(g => {
      const tr = document.createElement("tr");
      tr.setAttribute("data-gene", g.gene);
      if (g.gene === activeGene) tr.className = "active-row";
      const annCells = activeAnn.map(c => {
        const val = c.source === "top" ? String(g[c.key] || "") : String((g.ann && g.ann[c.key]) || "");
        const shown = val.length > 36 ? val.slice(0, 33) + "…" : val;
        return `<td title="${esc(val)}">${esc(shown)}</td>`;
      }).join("");
      const peakStr = g.peak_tpm !== null && g.peak_tpm !== undefined ? fmtAxis(g.peak_tpm) : "NaN";
      const pinned = pinnedGenes.includes(g.gene);
      const pinCell = `<td class="ltx-pin-cell" data-pin="${esc(g.gene)}" title="Pin/unpin">${pinned ? "★" : "☆"}</td>`;
      tr.innerHTML = `${pinCell}<td><strong>${esc(g.gene)}</strong></td>${annCells}` +
        `<td>${fmt(g.de_stat)}</td><td>${fmt(g.pval)}</td><td>${fmt(g.qval)}</td>` +
        `<td>${peakStr}</td>` +
        `<td><span class="badge status-${esc(g.status)}">${esc(g.status)}</span></td><td>${fmt(g.amp)}</td>` +
        `<td>${fmt(g.max_lfc)}</td><td>${fmt(g.t_max_diff)}</td><td>${fmt(g.lag)}</td>` +
        `<td>${esc(g.direction || "none")}</td><td><span class="badge">${esc(g.regime)}</span></td>`;
      const pinTd = tr.querySelector("[data-pin]");
      if (pinTd) pinTd.addEventListener("click", ev => { ev.stopPropagation(); togglePin(g.gene); });
      tr.addEventListener("click", () => selectGene(g.gene));
      tbody.appendChild(tr);
    });
    const btnMore = document.getElementById("ltx-more");
    if (btnMore) {
      if (rows.length > tableLimit) {
        btnMore.style.display = "inline-block";
        btnMore.textContent = `Show ${Math.min(TABLE_STEP, rows.length - tableLimit)} more (${tableLimit} of ${rows.length} shown; use filters or Download CSV for all)`;
      } else {
        btnMore.style.display = "none";
      }
    }
  }

  function _exportRowsCsv(rows, filename) {
    const cols = ["gene"];
    if (DATA.has_symbol) cols.push("symbol");
    if (DATA.has_biotype) cols.push("biotype");
    const extraCols = DATA.extra_ann_cols || [];
    const baseCols = cols.concat(extraCols);
    const statCols = ["de_stat", "pval", "qval", "gene_mean", "mean_tpm", "peak_tpm", "status", "amp", "signed_amp", "lag", "warp_red", "dtw", "max_lfc", "t_max_diff", "t_onset", "t_peak_a", "t_peak_b", "delta_peak", "direction", "regime", "dual_regime", "effect_attenuation"];
    const allCols = baseCols.concat(statCols);
    const csvEsc = v => {
      const s = v === null || v === undefined ? "" : String(v);
      return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const lines = [allCols.join(",")];
    rows.forEach(g => {
      const vals = allCols.map(c => extraCols.includes(c) ? ((g.ann && g.ann[c]) || "") : g[c]);
      lines.push(vals.map(csvEsc).join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function downloadFilteredCsv() {
    _exportRowsCsv(filteredRows(), `longitx_${activeContrast.replace(/[^A-Za-z0-9._-]+/g, "_")}_filtered.csv`);
  }

  function downloadShortlistCsv() {
    const cdata = DATA.contrasts[activeContrast];
    const gMap = {};
    cdata.genes.forEach(g => { gMap[g.gene] = g; });
    const rows = pinnedGenes.map(gn => gMap[gn]).filter(Boolean);
    _exportRowsCsv(rows, `longitx_${activeContrast.replace(/[^A-Za-z0-9._-]+/g, "_")}_shortlist.csv`);
  }

  function renderPathwayTable() {
    if (!pwSection || !pwTbody) return;
    const cdata = DATA.contrasts[activeContrast];
    const pwTables = cdata.pathway_tables || {};
    const pwKeys = cdata.pathway_keys || Object.keys(pwTables);
    if (!pwKeys.length && !(cdata.pathway_table || []).length) {
      pwSection.style.display = "none";
      pwTbody.innerHTML = "";
      return;
    }
    pwSection.style.display = "block";
    if (!activePwDb || !pwTables[activePwDb]) activePwDb = pwKeys[0] || "";
    if (pwDbSel) {
      if (pwKeys.length <= 1) {
        pwDbSel.parentElement.style.display = "none";
      } else {
        pwDbSel.parentElement.style.display = "inline-flex";
        pwDbSel.innerHTML = pwKeys.map(k => `<option value="${esc(k)}"${k === activePwDb ? " selected" : ""}>${esc(k)} (${(pwTables[k] || []).length})</option>`).join("");
      }
    }
    const rawRows = (activePwDb && pwTables[activePwDb]) ? pwTables[activePwDb] : (cdata.pathway_table || []);
    const pwQ = pwSearchInp ? pwSearchInp.value.trim().toLowerCase() : "";
    let pwRows = pwQ ? rawRows.filter(pr => pr.pathway.toLowerCase().includes(pwQ) || (pr.pathway_regime || "").toLowerCase().includes(pwQ)) : rawRows.slice();
    pwRows.sort((a, b) => {
      if (pwSortKey === "pathway" || pwSortKey === "pathway_regime" || pwSortKey === "phase_direction" || pwSortKey === "amplitude_direction") {
        const cmp = String(a[pwSortKey] || "").localeCompare(String(b[pwSortKey] || ""));
        return pwSortAsc ? cmp : -cmp;
      }
      const va = a[pwSortKey], vb = b[pwSortKey];
      const na = va === null || va === undefined || Number.isNaN(va);
      const nb = vb === null || vb === undefined || Number.isNaN(vb);
      if (na && nb) return 0; if (na) return 1; if (nb) return -1;
      return pwSortAsc ? (va - vb) : (vb - va);
    });

    if (pwThead) {
      const pwCols = [
        ["pathway", "Pathway"], ["n_genes", "Genes"], ["vif", "VIF"], ["omnibus_qval", "Omni q"],
        ["amplitude_qval", "Amp q"], ["amplitude_direction", "Amp Dir"],
        ["phase_qval", "Phase q"], ["mean_phase_lag", "Mean Lag"], ["phase_direction", "Phase Dir"],
        ["ora_amp_qval", "Amp ORA (q)"], ["ora_timing_qval", "Timing ORA (q)"], ["pathway_regime", "Regime"],
      ];
      pwThead.innerHTML = "<tr>" + pwCols.map(([k, lbl]) => {
        const arr = (k === pwSortKey) ? (pwSortAsc ? " ▲" : " ▼") : "";
        return `<th data-pw-sort="${k}" style="cursor:pointer">${lbl}${arr}</th>`;
      }).join("") + "</tr>";
      Array.from(pwThead.querySelectorAll("th[data-pw-sort]")).forEach(th => {
        th.addEventListener("click", () => {
          const k = th.getAttribute("data-pw-sort");
          if (pwSortKey === k) pwSortAsc = !pwSortAsc;
          else { pwSortKey = k; pwSortAsc = (k === "pathway" || k.endsWith("qval")); }
          renderPathwayTable();
        });
      });
    }

    const activePw = selPathway ? selPathway.value : "";
    if (pwClearBtn) pwClearBtn.style.display = activePw ? "inline-block" : "none";
    pwTbody.innerHTML = "";
    pwRows.forEach(pr => {
      const tr = document.createElement("tr");
      const isActive = pr.pathway === activePw;
      if (isActive) tr.className = "active-row";
      if (!pr.has_members) {
        tr.style.opacity = "0.65";
        tr.title = "Pathway members not present in embedded gene subset";
      }
      const dirBadge = pr.phase_direction === "later"
        ? `<span class="badge dir-later">later</span>`
        : (pr.phase_direction === "earlier" ? `<span class="badge dir-earlier">earlier</span>` : `<span class="badge">mixed</span>`);
      const ampDirBadge = pr.amplitude_direction === "up"
        ? `<span class="badge dir-earlier">up</span>`
        : (pr.amplitude_direction === "down" ? `<span class="badge dir-later">down</span>` : `<span class="badge">mixed</span>`);
      const oraAmp = (pr.n_amp_genes !== null && pr.n_amp_genes !== undefined)
        ? `${pr.n_amp_genes} (${fmt(pr.ora_amp_qval)})` : "—";
      const oraTim = (pr.n_timing_genes !== null && pr.n_timing_genes !== undefined)
        ? `${pr.n_timing_genes} (${fmt(pr.ora_timing_qval)})` : "—";
      tr.innerHTML = `<td><strong>${esc(pr.pathway)}</strong></td>` +
        `<td>${pr.n_genes}</td>` +
        `<td>${fmt(pr.vif)}</td>` +
        `<td>${fmt(pr.omnibus_qval)}</td>` +
        `<td>${fmt(pr.amplitude_qval)}</td>` +
        `<td>${ampDirBadge}</td>` +
        `<td>${fmt(pr.phase_qval)}</td>` +
        `<td>${fmt(pr.mean_phase_lag)}</td>` +
        `<td>${dirBadge}</td>` +
        `<td>${oraAmp}</td>` +
        `<td>${oraTim}</td>` +
        `<td><span class="badge">${esc(pr.pathway_regime)}</span></td>`;
      if (pr.has_members) {
        tr.style.cursor = "pointer";
        tr.addEventListener("click", () => {
          if (selPathway) {
            selPathway.value = (selPathway.value === pr.pathway) ? "" : pr.pathway;
            renderAll();
          }
        });
      }
      pwTbody.appendChild(tr);
    });
  }

  function renderAll() {
    renderHeader();
    renderPatternCards();
    updatePresetChips();
    const rows = filteredRows();
    lastRows = rows;
    renderDynamics(rows);
    renderGene(rows);
    renderShortlist();
    renderTable(rows);
    renderPathwayTable();
  }

  presetBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      activePreset = btn.getAttribute("data-preset");
      tableLimit = TABLE_STEP;
      if (activePreset === "q05" || activePreset === "p01" || activePreset === "omnibus") {
        sortKey = "pval";
        sortAsc = true;
      } else if (activePreset === "amplitude") {
        sortKey = "amp";
        sortAsc = false;
      } else if (activePreset === "timing") {
        sortKey = "abs_lag";
        sortAsc = false;
      }
      renderAll();
    });
  });

  if (btnCols && menuCols && colPickerWrap) {
    btnCols.addEventListener("click", ev => {
      ev.stopPropagation();
      menuCols.style.display = (menuCols.style.display === "none" || !menuCols.style.display) ? "block" : "none";
    });
    document.addEventListener("click", ev => {
      if (!colPickerWrap.contains(ev.target)) menuCols.style.display = "none";
    });
    document.addEventListener("keydown", ev => {
      if (ev.key === "Escape") menuCols.style.display = "none";
    });
  }

  let debounceTimer = null;
  [inpSearch, inpMaxQ, inpMinTpm].forEach(el => {
    if (!el) return;
    el.addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => { tableLimit = TABLE_STEP; renderAll(); }, 160);
    });
  });
  if (pwSearchInp) pwSearchInp.addEventListener("input", () => renderPathwayTable());
  if (pwDbSel) pwDbSel.addEventListener("change", () => { activePwDb = pwDbSel.value; renderPathwayTable(); });
  const btnMoreEl = document.getElementById("ltx-more");
  if (btnMoreEl) btnMoreEl.addEventListener("click", () => { tableLimit += TABLE_STEP; renderTable(lastRows); });
  if (selContrast) selContrast.addEventListener("change", () => { activeContrast = selContrast.value; tableLimit = TABLE_STEP; renderAll(); });
  [selRegime, selDirection, selDualRegime, selStatus, selPathway].forEach(el => {
    if (!el) return;
    el.addEventListener("change", () => { tableLimit = TABLE_STEP; renderAll(); });
  });
  if (selColorBy) selColorBy.addEventListener("change", () => renderDynamics(lastRows));
  [selScale, chkCenter, chkCI, chkObs, chkPeaks, selCov].forEach(el => {
    if (!el) return;
    el.addEventListener("change", () => { renderGene(lastRows); renderMultiGeneOverlay(); });
  });
  if (chkOverlay) chkOverlay.addEventListener("change", () => renderMultiGeneOverlay());
  if (btnShortCsv) btnShortCsv.addEventListener("click", downloadShortlistCsv);
  if (btnShortClear) btnShortClear.addEventListener("click", () => { pinnedGenes = []; renderShortlist(); renderTable(lastRows); renderGene(lastRows); });
  if (btnDynSvg) btnDynSvg.addEventListener("click", () => exportSvgAsSvg(svgDyn, `longitx_dynamics_${activeContrast}.svg`));
  if (btnDynPng) btnDynPng.addEventListener("click", () => exportSvgAsPng(svgDyn, `longitx_dynamics_${activeContrast}.png`));
  if (btnTrajSvg) btnTrajSvg.addEventListener("click", () => exportSvgAsSvg(svgTraj, `longitx_gene_${activeGene || "plot"}.svg`));
  if (btnTrajPng) btnTrajPng.addEventListener("click", () => exportSvgAsPng(svgTraj, `longitx_gene_${activeGene || "plot"}.png`));
  if (btnDownload) btnDownload.addEventListener("click", downloadFilteredCsv);
  if (pwClearBtn) pwClearBtn.addEventListener("click", () => { if (selPathway) selPathway.value = ""; tableLimit = TABLE_STEP; renderAll(); });
  renderColPicker();
  renderAll();
})();
"""


def export_html_report(
    adata: ad.AnnData | LongitxResult,
    output_path: str | Path,
    *,
    dual_contrast: DualContrastResult | None = None,
    pathway_df: pd.DataFrame | None = None,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    var_annotations: Sequence[str] | None = None,
    top_genes: int = 6,
    covariate: str | None = None,
    scale: str = "log2",
    interactive: bool = True,
    max_interactive_genes: int | str | None = "auto",
    compress: bool = True,
    title: str = "longitx Longitudinal RNA-seq Report",
) -> Path:
    """Export a 100%-self-contained HTML report (interactive explorer or static PNG mode)."""
    from ..results import LongitxResult

    if scale not in ("log2", "linear"):
        raise ValueError(f"scale must be 'log2' or 'linear', got '{scale}'")

    if isinstance(adata, LongitxResult):
        res = adata
    elif dual_contrast is not None:
        res = LongitxResult.from_dual_contrast(dual_contrast)
    else:
        res = LongitxResult.from_anndata(adata)

    out_path = Path(output_path)
    primary_name = next(iter(res.contrasts.keys()))
    primary_cr = res.contrasts[primary_name]
    meta = primary_cr.meta

    warnings_list = list(meta.get("small_n_warnings", []))
    if warnings_list:
        items = "".join(f"<li><code>{html.escape(str(w))}</code></li>" for w in warnings_list)
        warning_html = (
            '<div id="ltx-warnings" class="ltx-warning">'
            "<strong>Small-N / Diagnostic Warnings:</strong>"
            f"<ul>{items}</ul></div>"
        )
    else:
        warning_html = '<div id="ltx-warnings" class="ltx-warning" style="display:none"></div>'

    status_counts = (
        primary_cr.stats["ltx_status"].astype(str).value_counts().to_dict()
        if "ltx_status" in primary_cr.stats.columns
        else {}
    )
    regime_counts = (
        primary_cr.stats["ltx_regime"].astype(str).value_counts().to_dict()
        if "ltx_regime" in primary_cr.stats.columns
        else {}
    )

    # QC variance summary image (works even without expression.h5ad via ltx_gene_mean / fallback)
    qc_fig = plot_qc_variance(res, contrast=primary_name)
    qc_uri = _fig_to_data_uri(qc_fig)
    qc_html = f'<section><h2>Variance Moderation &amp; QC</h2><div class="ltx-card"><img src="{qc_uri}" alt="QC Variance" /></div></section>'

    # Dual-contrast summary image & table
    dual_html = ""
    if dual_contrast is not None:
        dc_fig = plot_dual_contrast(dual_contrast)
        dc_uri = _fig_to_data_uri(dc_fig)
        counts = dual_contrast.comparison["dual_regime"].value_counts().to_dict()
        dual_html = (
            "<section><h2>Dual-Contrast Comparison (Total vs Covariate-Adjusted)</h2>"
            f"<p>Covariates: <code>{html.escape(', '.join(dual_contrast.covariates))}</code> | "
            f"Counts: <code>{html.escape(str(counts))}</code></p>"
            f'<div class="ltx-card"><img src="{dc_uri}" alt="Dual Contrast" /></div>'
            f"{_df_to_html_table(dual_contrast.comparison.sort_values('total_qval'), max_rows=20)}</section>"
        )
    elif len(res.contrasts) >= 2:
        c_keys = list(res.contrasts.keys())
        comp_df = res.compare(c_keys[0], c_keys[1])
        dc_fig = plot_dual_contrast(res, contrast_a=c_keys[0], contrast_b=c_keys[1])
        dc_uri = _fig_to_data_uri(dc_fig)
        counts = comp_df["dual_regime"].value_counts().to_dict()
        dual_html = (
            f"<section><h2>Cross-Contrast Comparison ({html.escape(c_keys[0])} vs {html.escape(c_keys[1])})</h2>"
            f"<p>Counts: <code>{html.escape(str(counts))}</code></p>"
            f'<div class="ltx-card"><img src="{dc_uri}" alt="Dual Contrast" /></div>'
            f"{_df_to_html_table(comp_df.sort_values('a_qval'), max_rows=20)}</section>"
        )

    # Pathway enrichment section
    pw_html = ""
    active_pw = pathway_df
    if active_pw is None and primary_cr.pathways:
        active_pw = next(iter(primary_cr.pathways.values()))
    if active_pw is not None:
        pw_html = (
            "<section><h2>Pathway-Level Trajectory Enrichment</h2>"
            f"{_df_to_html_table(active_pw, max_rows=25)}</section>"
        )

    if interactive:
        payload = _build_interactive_payload(
            res,
            max_genes=max_interactive_genes,
            default_covariate=covariate,
            default_scale=scale,
            pathway_df=pathway_df,
            gene_sets=gene_sets,
            var_annotations=var_annotations,
        )
        has_interactive_pw = any(
            bool(c.get("pathway_keys")) for c in payload["contrasts"].values()
        )
        if has_interactive_pw:
            pw_html = ""
        sym_th = '<th data-sort="symbol" data-label="Symbol">Symbol</th>' if payload["has_symbol"] else ""
        extra_ths = "".join(
            f'<th data-sort="ann:{html.escape(c)}" data-label="{html.escape(c)}">{html.escape(c)}</th>'
            for c in payload.get("table_ann_cols", [])
        )
        # Strict RFC 8259 JSON (no NaN/Infinity), gzip+base64 by default for shareable all-gene reports
        payload_script = encode_payload_script("ltx-data", payload, compress=compress)
        body_main = f"""
<section>
  <h2>Interactive Explorer</h2>
  <div id="ltx-pattern-cards" class="ltx-pcards"></div>
  <div class="ltx-presets">
    <button type="button" class="ltx-chip active" data-preset="all">All</button>
    <button type="button" class="ltx-chip" data-preset="q05">q ≤ 0.05</button>
    <button type="button" class="ltx-chip" data-preset="p01">p ≤ 0.01</button>
    <button type="button" class="ltx-chip" data-preset="amplitude">Amplitude</button>
    <button type="button" class="ltx-chip" data-preset="timing">Timing</button>
    <button type="button" class="ltx-chip" data-preset="both">Both</button>
    <button type="button" class="ltx-chip" data-preset="omnibus">Omnibus</button>
    <span id="ltx-filter-count" class="ltx-count"></span>
  </div>
  <div class="ltx-controls">
    <label>Contrast <select id="ltx-contrast"></select></label>
    <label>Search <input id="ltx-search" type="text" placeholder="Gene / symbol / alias / annotation..." /></label>
    <label>Pathway <select id="ltx-pathway"><option value="">All</option></select></label>
    <label>Regime <select id="ltx-regime">
      <option value="">All</option><option value="amplitude">amplitude</option>
      <option value="timing">timing</option><option value="both">both</option>
      <option value="omnibus">omnibus</option><option value="null">null</option>
    </select></label>
    <label>Direction <select id="ltx-direction">
      <option value="">All</option><option value="up">up</option>
      <option value="down">down</option><option value="biphasic">biphasic</option>
      <option value="none">none</option>
    </select></label>
    <label>Dual Regime <select id="ltx-dual-regime"><option value="">All</option></select></label>
    <label>Status <select id="ltx-status">
      <option value="">All</option><option value="ok">ok</option><option value="underpowered_n">underpowered_n</option>
      <option value="boundary_var">boundary_var</option><option value="low_expr">low_expr</option>
    </select></label>
    <label>Max q <input id="ltx-maxq" type="number" step="0.01" min="0" max="1" placeholder="1.0" style="width:70px" /></label>
    <label>Min Peak TPM <input id="ltx-mintpm" type="number" step="1" min="0" placeholder="0" style="width:70px" /></label>
    <div class="ltx-col-picker" id="ltx-col-picker">
      <button id="ltx-cols-btn" type="button" class="ltx-btn-secondary">Annotations ▾</button>
      <div id="ltx-cols-menu" class="ltx-cols-menu" style="display:none"></div>
    </div>
    <button id="ltx-download" type="button" class="ltx-btn">Download filtered CSV</button>
  </div>
  <div id="ltx-shortlist-bar" class="ltx-shortlist-bar" style="display:none">
    <strong>Shortlist:</strong>
    <div id="ltx-shortlist-chips" class="ltx-shortlist-chips"></div>
    <label class="ltx-inline-ctrl"><input id="ltx-overlay-toggle" type="checkbox" checked /> Overlay Pinned (2–5)</label>
    <button id="ltx-shortlist-csv" type="button" class="ltx-btn-xs">Download Shortlist CSV</button>
    <button id="ltx-shortlist-clear" type="button" class="ltx-btn-xs">Clear</button>
  </div>
  <div id="ltx-overlay-card" class="ltx-card" style="display:none; margin-bottom:0.85rem">
    <div class="ltx-card-head">
      <h3>Multi-Gene Trajectory Overlay</h3>
      <div id="ltx-overlay-legend" class="ltx-legend-strip"></div>
    </div>
    <svg id="ltx-overlay-svg"></svg>
  </div>
  <div class="ltx-explorer-grid">
    <div class="ltx-card">
      <div class="ltx-card-head">
        <h3>Dynamics Map (click a gene)</h3>
        <div style="display:flex; gap:0.4rem; align-items:center">
          <label class="ltx-inline-ctrl">Color by <select id="ltx-colorby">
            <option value="regime">Regime</option>
            <option value="neglogp">−log10(p-val)</option>
            <option value="fstat">F-stat</option>
          </select></label>
          <button id="ltx-dyn-svg-btn" type="button" class="ltx-btn-xs">Save SVG</button>
          <button id="ltx-dyn-png-btn" type="button" class="ltx-btn-xs">Save PNG</button>
        </div>
      </div>
      <div id="ltx-dyn-legend" class="ltx-legend-strip"></div>
      <svg id="ltx-dyn-svg"></svg>
    </div>
    <div class="ltx-card">
      <div class="ltx-card-head">
        <div id="ltx-gene-banner" class="ltx-gene-banner" style="flex:1"></div>
        <div style="display:flex; gap:0.35rem; align-items:flex-start">
          <button id="ltx-save-svg" type="button" class="ltx-btn-xs">Save SVG</button>
          <button id="ltx-save-png" type="button" class="ltx-btn-xs">Save PNG</button>
        </div>
      </div>
      <div id="ltx-pattern-callout" class="ltx-pattern-callout" style="display:none"></div>
      <div class="ltx-mini-controls">
        <label>Scale <select id="ltx-scale">
          <option value="log2">log2</option>
          <option value="linear">Linear TPM</option>
        </select></label>
        <label><input id="ltx-center" type="checkbox" /> Baseline-center</label>
        <label><input id="ltx-ci" type="checkbox" checked /> ±1.96 SE</label>
        <label><input id="ltx-obs" type="checkbox" checked /> Replicates</label>
        <label><input id="ltx-peaks" type="checkbox" checked /> Peak markers</label>
        <label>Covariate (right axis) <select id="ltx-cov"></select></label>
      </div>
      <div id="ltx-traj-legend" class="ltx-legend-strip"></div>
      <svg id="ltx-traj-svg"></svg>
      <div id="ltx-diff-label" class="ltx-diff-label"></div>
      <svg id="ltx-diff-svg"></svg>
    </div>
  </div>
  <div class="ltx-table-wrap">
    <table class="ltx-table">
      <thead id="ltx-thead"><tr>
        <th>★</th>
        <th data-sort="gene" data-label="Gene">Gene</th>
        {sym_th}
        {extra_ths}
        <th data-sort="de_stat" data-label="F-stat">F-stat</th>
        <th data-sort="pval" data-label="p-val">p-val ▲</th>
        <th data-sort="qval" data-label="q-val">q-val</th>
        <th data-sort="peak_tpm" data-label="Peak TPM">Peak TPM</th>
        <th>Status</th>
        <th data-sort="amp" data-label="Amplitude">Amplitude</th>
        <th data-sort="max_lfc" data-label="Max Δlog2">Max Δlog2</th>
        <th data-sort="t_max_diff" data-label="t_max">t_max</th>
        <th data-sort="lag" data-label="Phase Lag">Phase Lag</th>
        <th data-sort="direction" data-label="Dir">Dir</th>
        <th>Regime</th>
      </tr></thead>
      <tbody id="ltx-tbody"></tbody>
    </table>
  </div>
  <div style="margin:0.4rem 0"><button id="ltx-more" type="button" class="ltx-btn-secondary" style="display:none"></button></div>
  <div id="ltx-pw-section" class="ltx-pw-section" style="display:none">
    <div class="ltx-card-head" style="margin-top:1.1rem">
      <h3>Pathway-Level Trajectory Enrichment (click a row to filter)</h3>
      <div style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap">
        <label class="ltx-inline-ctrl">DB <select id="ltx-pw-db"></select></label>
        <input id="ltx-pw-search" type="text" placeholder="Filter pathways..." style="padding:0.2rem 0.45rem; font-size:0.82rem; border:1px solid #d1d5db; border-radius:4px" />
        <button id="ltx-pw-clear" type="button" class="ltx-btn-secondary" style="display:none">Clear pathway filter</button>
      </div>
    </div>
    <div class="ltx-table-wrap">
      <table class="ltx-table">
        <thead id="ltx-pw-thead"><tr>
          <th>Pathway</th>
          <th>Genes</th>
          <th>VIF</th>
          <th>Omni q</th>
          <th>Amp q</th>
          <th>Amp Dir</th>
          <th>Phase q</th>
          <th>Mean Lag</th>
          <th>Phase Dir</th>
          <th>Amp ORA (q)</th>
          <th>Timing ORA (q)</th>
          <th>Regime</th>
        </tr></thead>
        <tbody id="ltx-pw-tbody"></tbody>
      </table>
    </div>
  </div>
  <details id="ltx-glossary" class="ltx-glossary">
    <summary>Glossary &amp; Metric Guide</summary>
    <div class="ltx-glossary-grid">
      <div><strong>Amplitude shift:</strong> Significant change in expression magnitude between groups after aligning curve timing with DTW.</div>
      <div><strong>Timing / phase lag:</strong> Positive lag means the comparison group peaks/responds later than the reference group; requires warp reduction &ge; 20%.</div>
      <div><strong>Both:</strong> Simultaneous magnitude change and temporal shift.</div>
      <div><strong>Omnibus:</strong> Significant overall trajectory difference (FDR &le; threshold) below the amplitude or timing effect-size cutoffs.</div>
      <div><strong>Direction / Max Δlog2 / t_max / t_onset:</strong> Computed inside the group overlap window; <em>biphasic</em> marks genes crossing &ge; threshold both up and down.</div>
      <div><strong>Warp reduction:</strong> Fractional reduction in shape distance after constrained Sakoe–Chiba DTW alignment (0–1).</div>
      <div><strong>VIF:</strong> Variance inflation factor from whitened model residuals correcting pathway tests for gene-gene correlation (unsigned for magnitude tests).</div>
      <div><strong>Dual regime:</strong> In covariate-adjusted models, <em>persistent</em> stays significant after adjustment, <em>covariate_explained</em> loses significance, and <em>masked</em> emerges only after adjustment.</div>
    </div>
  </details>
</section>
<div id="ltx-tooltip" class="ltx-tooltip"></div>
{payload_script}
<script>{LOADER_JS}
{_INTERACTIVE_JS}</script>
"""
    else:
        has_shape = {"ltx_phase_lag", "ltx_amplitude_shift", "ltx_regime"}.issubset(
            primary_cr.stats.columns
        )
        dyn_section = ""
        if has_shape:
            dyn_fig = dynamics_map(res, contrast=primary_name, color_by="regime", kind="scatter")
            dyn_uri = _fig_to_data_uri(dyn_fig)
            dyn_section = (
                '<section><h2>Dynamics Map (Phase Lag vs Amplitude Shift)</h2>'
                f'<div class="ltx-card"><img src="{dyn_uri}" alt="Dynamics Map" /></div></section>'
            )
        qvals = primary_cr.stats["ltx_qval"].to_numpy(dtype=np.float64)
        order = np.argsort(np.where(np.isfinite(qvals), qvals, np.inf))
        top_idx = order[: max(0, int(top_genes))]
        top_cols = [
            c for c in ("ltx_de_stat", "ltx_pval", "ltx_qval", "ltx_status", "ltx_amplitude_shift", "ltx_phase_lag", "ltx_dtw_dist", "ltx_regime")
            if c in primary_cr.stats.columns
        ]
        top_table_html = _df_to_html_table(primary_cr.stats.iloc[top_idx][top_cols], max_rows=max(top_genes, 15))
        gene_cards = []
        for idx in top_idx:
            gname = str(primary_cr.stats.index[idx])
            gfig = plot_gene(res, gname, contrast=primary_name, scale=scale, covariate=covariate, show_diff=True)
            guri = _fig_to_data_uri(gfig)
            gene_cards.append(
                f'<div class="ltx-card"><h3>{html.escape(gname)}</h3>'
                f'<img src="{guri}" alt="{html.escape(gname)}" /></div>'
            )
        body_main = (
            f"{dyn_section}"
            f'<section><h2>Top Divergent Genes</h2>{top_table_html}</section>'
            f'<section><h2>Top Gene Trajectories</h2><div class="ltx-grid">{"".join(gene_cards)}</div></section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 1.5rem auto; max-width: 1200px; padding: 0 1.25rem; color: #1f2937; line-height: 1.45; }}
  h1, h2, h3 {{ color: #111827; margin-top: 0.4rem; }}
  section {{ margin: 1.75rem 0; }}
  .ltx-meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
               gap: 0.65rem; background: #f3f4f6; padding: 0.9rem; border-radius: 8px; font-size: 0.9rem; }}
  .ltx-warning {{ background: #fef3c7; border-left: 4px solid #d97706;
                  padding: 0.8rem 1rem; border-radius: 6px; margin: 1rem 0; }}
  .ltx-controls, .ltx-mini-controls {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center;
                                       background: #f9fafb; border: 1px solid #e5e7eb; padding: 0.55rem 0.75rem;
                                       border-radius: 6px; margin-bottom: 0.75rem; font-size: 0.86rem; }}
  .ltx-explorer-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; }}
  .ltx-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; }}
  .ltx-card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.75rem; background: #fff; }}
  img, svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .ltx-table-wrap {{ max-height: 360px; overflow: auto; border: 1px solid #e5e7eb; border-radius: 6px; margin-top: 0.85rem; }}
  .ltx-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  .ltx-table th, .ltx-table td {{ padding: 0.38rem 0.55rem; border-bottom: 1px solid #e5e7eb; text-align: left; }}
  .ltx-table th {{ background: #f9fafb; font-weight: 600; position: sticky; top: 0; white-space: nowrap; }}
  .ltx-table tbody tr {{ cursor: pointer; }}
  .ltx-table tbody tr:hover {{ background: #eff6ff; }}
  .ltx-table tbody tr.active-row {{ background: #dbeafe; }}
  .ltx-gene-banner {{ margin-bottom: 0.45rem; font-size: 0.9rem; }}
  .badge {{ display: inline-block; padding: 0.1rem 0.4rem; border-radius: 999px; font-size: 0.76rem; background: #e5e7eb; color: #1f2937; }}
  .status-underpowered_n {{ background: #fef3c7; color: #92400e; }}
  .status-boundary_var {{ background: #fee2e2; color: #991b1b; }}
  .status-ok {{ background: #dcfce7; color: #166534; }}
  .ltx-tooltip {{ position: absolute; display: none; background: #111827; color: #fff; padding: 0.4rem 0.6rem;
                  border-radius: 5px; font-size: 0.78rem; pointer-events: none; z-index: 999; }}
  .ltx-btn {{ background: #2563eb; color: #fff; border: none; border-radius: 5px; padding: 0.35rem 0.65rem; font-size: 0.82rem; cursor: pointer; }}
  .ltx-btn:hover {{ background: #1d4ed8; }}
  .ltx-btn-secondary {{ background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; border-radius: 5px; padding: 0.25rem 0.6rem; font-size: 0.8rem; cursor: pointer; }}
  .ltx-btn-secondary:hover {{ background: #e5e7eb; }}
  .box-extrap {{ display: inline-block; width: 12px; height: 9px; background: rgba(156,163,175,0.28); border: 1px solid #9ca3af; border-radius: 2px; }}
  .dir-later {{ background: #dbeafe; color: #1e40af; }}
  .dir-earlier {{ background: #fee2e2; color: #991b1b; }}
  .ltx-pcards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.65rem; margin-bottom: 0.7rem; }}
  .ltx-pcard {{ text-align: left; background: #fff; border: 1px solid #e5e7eb; border-top: 4px solid #6b7280;
                border-radius: 8px; padding: 0.55rem 0.75rem; cursor: pointer; transition: box-shadow 0.15s; }}
  .ltx-pcard:hover {{ box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .ltx-pcard.active {{ box-shadow: 0 0 0 2px #1d4ed8; background: #eff6ff; }}
  .pc-amp {{ border-top-color: #dc2626; }}
  .pc-tim {{ border-top-color: #2563eb; }}
  .pc-both {{ border-top-color: #7c3aed; }}
  .pc-all {{ border-top-color: #4b5563; }}
  .pc-top {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.15rem; }}
  .pc-title {{ font-weight: 700; font-size: 0.9rem; color: #111827; }}
  .pc-count {{ font-size: 1.15rem; font-weight: 700; color: #111827; }}
  .pc-desc {{ font-size: 0.76rem; color: #4b5563; margin-bottom: 0.25rem; }}
  .pc-sub {{ font-size: 0.74rem; color: #374151; min-height: 1.05rem; }}
  .ltx-pattern-callout {{ font-size: 0.82rem; padding: 0.4rem 0.6rem; border-radius: 6px; margin-bottom: 0.45rem;
                          background: #f3f4f6; border-left: 3px solid #6b7280; color: #1f2937; }}
  .callout-amplitude {{ background: #fef2f2; border-left-color: #dc2626; }}
  .callout-timing {{ background: #eff6ff; border-left-color: #2563eb; }}
  .callout-both {{ background: #f5f3ff; border-left-color: #7c3aed; }}
  .callout-omnibus {{ background: #fffbeb; border-left-color: #d97706; }}
  .ltx-presets {{ display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center; margin-bottom: 0.55rem; }}
  .ltx-chip {{ background: #f3f4f6; color: #374151; border: 1px solid #d1d5db; border-radius: 999px;
               padding: 0.22rem 0.7rem; font-size: 0.8rem; cursor: pointer; }}
  .ltx-chip:hover {{ background: #e5e7eb; }}
  .ltx-chip.active {{ background: #1d4ed8; color: #fff; border-color: #1d4ed8; }}
  .ltx-count {{ margin-left: auto; font-size: 0.82rem; color: #4b5563; }}
  .ltx-card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem; }}
  .ltx-card-head h3 {{ margin: 0; font-size: 1rem; }}
  .ltx-inline-ctrl {{ font-size: 0.82rem; color: #374151; }}
  .ltx-legend-strip {{ display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; font-size: 0.78rem;
                       color: #374151; padding: 0.25rem 0.35rem 0.35rem 0.35rem; min-height: 1.2rem; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 0.3rem; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; }}
  .line-solid {{ display: inline-block; width: 18px; height: 3px; border-radius: 2px; }}
  .line-thin {{ display: inline-block; width: 18px; height: 1px; background: #6b7280; opacity: 0.65; }}
  .line-dash {{ display: inline-block; width: 18px; border-top: 2px dashed #4b5563; }}
  .heat-bar {{ display: inline-block; width: 84px; height: 8px; border-radius: 4px;
               background: linear-gradient(90deg, rgb(148,163,184), rgb(99,102,241), rgb(220,38,38)); }}
  .ltx-diff-label {{ font-size: 0.8rem; font-weight: 600; color: #374151; margin: 0.35rem 0 0.1rem 0.2rem; }}
  .gene-sym {{ color: #4b5563; font-weight: 500; }}
  .badge-bio {{ background: #e0f2fe; color: #075985; }}
  .badge-ann {{ background: #f3e8ff; color: #6b21a8; }}
  .gene-ann-line {{ font-size: 0.78rem; color: #4b5563; margin-top: 0.2rem; }}
  .gene-ann-more {{ font-size: 0.78rem; color: #4b5563; margin-top: 0.25rem; }}
  .gene-ann-more summary {{ cursor: pointer; color: #2563eb; font-weight: 500; }}
  .ltx-col-picker {{ position: relative; display: inline-block; }}
  .ltx-cols-menu {{ position: absolute; right: 0; top: calc(100% + 4px); z-index: 50; background: #fff;
                    border: 1px solid #d1d5db; border-radius: 8px; box-shadow: 0 8px 20px rgba(0,0,0,0.12);
                    min-width: 220px; max-width: 300px; padding: 0.45rem 0.55rem; }}
  .ltx-col-actions {{ display: flex; gap: 0.35rem; margin-bottom: 0.35rem; padding-bottom: 0.3rem; border-bottom: 1px solid #e5e7eb; }}
  .ltx-btn-xs {{ background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; border-radius: 4px; padding: 0.15rem 0.45rem; font-size: 0.74rem; cursor: pointer; }}
  .ltx-btn-xs:hover {{ background: #e5e7eb; }}
  .ltx-col-list {{ max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 0.22rem; }}
  .ltx-col-opt {{ display: flex; align-items: center; gap: 0.35rem; font-size: 0.8rem; color: #1f2937; cursor: pointer; }}
  .ltx-col-cnt {{ color: #6b7280; font-size: 0.74rem; margin-left: auto; }}
  .ltx-table th[data-sort]:hover {{ background: #e5e7eb; }}
  .ltx-shortlist-bar {{ display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center;
                        background: #eff6ff; border: 1px solid #bfdbfe; padding: 0.45rem 0.7rem;
                        border-radius: 6px; margin-bottom: 0.75rem; font-size: 0.82rem; }}
  .ltx-shortlist-chips {{ display: flex; flex-wrap: wrap; gap: 0.3rem; flex: 1; }}
  .ltx-pin-chip {{ background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; border-radius: 999px;
                   padding: 0.1rem 0.5rem; font-size: 0.76rem; cursor: pointer; }}
  .ltx-pin-btn {{ background: #f9fafb; color: #374151; border: 1px solid #d1d5db; border-radius: 5px;
                  padding: 0.1rem 0.45rem; font-size: 0.76rem; cursor: pointer; margin-right: 0.35rem; }}
  .ltx-pin-btn.pinned {{ background: #fef3c7; border-color: #d97706; color: #92400e; }}
  .ltx-pin-cell {{ cursor: pointer; text-align: center; color: #d97706; user-select: none; }}
  .ltx-glossary {{ margin-top: 1.1rem; border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.55rem 0.85rem; background: #f9fafb; font-size: 0.82rem; }}
  .ltx-glossary summary {{ cursor: pointer; font-weight: 600; color: #1f2937; }}
  .ltx-glossary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.45rem 1rem; margin-top: 0.55rem; color: #374151; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.88em; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="ltx-meta">
  <div><strong>Formula:</strong><br/><code id="ltx-meta-formula">{html.escape(str(meta.get("formula", "")))}</code></div>
  <div><strong>Contrast / Mode:</strong><br/><code id="ltx-meta-mode">{html.escape(str(meta.get("contrast_type", "")))} / {html.escape(str(meta.get("inference_mode", "")))}</code></div>
  <div><strong>Schema / Seed:</strong><br/><code id="ltx-meta-seed">v{html.escape(str(meta.get("schema_version", "")))} / seed={html.escape(str(meta.get("rng_seed", "")))}</code></div>
  <div><strong>DTW Window / Perms:</strong><br/><code id="ltx-meta-dtw">{html.escape(str(meta.get("dtw_window")))} / {html.escape(str(meta.get("n_permutations")))}</code></div>
  <div><strong>Status Counts:</strong><br/><code id="ltx-meta-status">{html.escape(str(status_counts))}</code></div>
  <div><strong>Regime Counts:</strong><br/><code id="ltx-meta-regime">{html.escape(str(regime_counts))}</code></div>
</div>
{warning_html}
{body_main}
{qc_html}
{dual_html}
{pw_html}
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
