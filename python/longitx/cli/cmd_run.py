"""CLI subcommands: ``run`` and ``pathways``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..io import map_gene_sets, read_gmt
from ..results import LongitxResult
from .common import (
    find_control_group_hint,
    load_input_adata,
    load_result,
    load_toml_config,
    parse_gmt_specs,
    resolve_bundle_format,
    split_csv,
)

_RUN_DEFAULTS: dict[str, Any] = {
    "quant_format": "auto",
    "quant_col": "quant_file",
    "subject_col": "subject_id",
    "group_col": "group",
    "time_col": "time",
    "single_group": False,
    "samples_in_rows": False,
    "normalize": "none",
    "prior": 1.0,
    "transform": "log2",
    "seed": 42,
    "df": "auto",
    "weights": "voom",
    "covariates": None,
    "spline_covariates": None,
    "dual_contrast": None,
    "reference_group": None,
    "contrast_groups": None,
    "all_pairwise": False,
    "test": "omnibus",
    "eb_trend": False,
    "n_permutations": None,
    "use_perm_pvals": False,
    "min_expr_mean": None,
    "threads": None,
    "eval_domain": "overlap",
    "dtw_window": None,
    "qval_thresh": 0.05,
    "phase_thresh": None,
    "amplitude_thresh": 0.25,
    "gmt": None,
    "gmt_id_col": None,
    "pathway_key": "default",
    "pathway_method": "competitive",
    "min_pathway_size": 3,
    "use_vif": True,
    "max_vif": 15.0,
    "output": None,
    "format": "auto",
    "no_expression": False,
    "no_report": False,
    "float32": False,
    "scale": "log2",
    "report_covariate": None,
    "max_report_genes": "auto",
}


_KNOWN_CONFIG_KEYS = frozenset(_RUN_DEFAULTS.keys()) | frozenset(
    {
        "adata",
        "samples",
        "matrix",
        "tx2gene",
        "merge_covariates",
        "gene_info",
        "sample_col",
        "gene_id_col",
        "annotation_cols",
    }
)


def _merge_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = dict(_RUN_DEFAULTS)
    cli_vals = vars(args)
    if cli_vals.get("config"):
        file_cfg = load_toml_config(cli_vals["config"])
        unknown = sorted(set(file_cfg.keys()) - _KNOWN_CONFIG_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown key(s) in TOML config '{cli_vals['config']}': {unknown}"
            )
        for k, v in file_cfg.items():
            cfg[k] = v
    for k, v in cli_vals.items():
        if k in ("func", "subcommand", "traceback", "config"):
            continue
        cfg[k] = v
    return cfg


def _parse_df(raw: Any) -> int | str:
    if isinstance(raw, int):
        return raw
    s = str(raw).strip().lower()
    if s in ("auto", "saturated"):
        return s
    return int(s)


def _apply_gmt_to_result(
    res: LongitxResult,
    gmt_path: str | Path,
    *,
    contrasts: list[str],
    key: str = "default",
    gmt_id_col: str | None = None,
    method: str = "competitive",
    min_size: int = 3,
    qval_thresh: float = 0.05,
    use_vif: bool = True,
    max_vif: float | None = 15.0,
) -> dict[str, int]:
    gp = Path(gmt_path)
    if not gp.exists():
        raise FileNotFoundError(f"GMT file not found: {gp}")
    raw_sets = read_gmt(gp)
    if not raw_sets:
        raise ValueError(f"No gene sets parsed from GMT file: {gp}")

    first_cr = res.contrasts[contrasts[0]]
    var_df = res.var_annotations
    if var_df is None and res.adata is not None:
        var_df = res.adata.var
    mapped_sets, matched_via = map_gene_sets(
        raw_sets, first_cr.trajectories.genes, var_df=var_df, id_col=gmt_id_col
    )
    if not mapped_sets:
        raise ValueError(
            f"Zero genes from GMT '{gp}' matched dataset IDs (checked {matched_via}). "
            "Pass --gmt-id-col to specify the annotation column."
        )
    print(
        f"longitx: mapped {len(mapped_sets)}/{len(raw_sets)} pathway(s) via {matched_via}",
        file=sys.stderr,
    )
    counts: dict[str, int] = {}
    for cname in contrasts:
        pw_df = res.add_pathways(
            cname,
            mapped_sets,
            key=key,
            method=method,
            min_size=int(min_size),
            qval_thresh=float(qval_thresh),
            use_vif=bool(use_vif),
            max_vif=max_vif,
        )
        counts[cname] = int(len(pw_df))
    return counts


def run_pipeline(args: argparse.Namespace) -> int:
    cfg = _merge_config(args)
    if not cfg.get("output"):
        raise ValueError("Missing required -o/--output directory (pass on CLI or in TOML config)")

    from ..tl.de import fit_trajectories, run_dual_contrast
    from ..tl.shape import decompose_dynamics

    out_dir = Path(cfg["output"])
    bundle_fmt = resolve_bundle_format(str(cfg["format"]))
    adata = load_input_adata(cfg)

    if str(cfg.get("normalize", "none")) == "none":
        import numpy as np

        expr_unit = str(adata.uns.get("longitx", {}).get("expression_unit", "tpm"))
        lib_ratio = 1.0
        if "length_scaled_tpm" in adata.layers:
            raw_l = np.asarray(adata.layers["length_scaled_tpm"], dtype=np.float64)
            s_sums = np.nansum(np.maximum(raw_l, 0.0), axis=1)
            pos_s = s_sums[np.isfinite(s_sums) & (s_sums > 0.0)]
            if pos_s.size >= 2:
                lib_ratio = float(np.max(pos_s) / np.min(pos_s))
        if expr_unit == "length_scaled_counts" or lib_ratio > 1.5:
            reason = (
                "count-scale input (length_scaled_counts)"
                if expr_unit == "length_scaled_counts"
                else f"sample library sums vary by {lib_ratio:.2f}x"
            )
            print(
                f"longitx run: WARNING: normalize='none' on {reason}; "
                "recommend --normalize median_of_ratios or --normalize tmm.",
                file=sys.stderr,
            )

    df_val = _parse_df(cfg["df"])
    weights_arg = None if cfg["weights"] == "none" else str(cfg["weights"])
    covs = split_csv(cfg.get("covariates"))
    sp_covs = split_csv(cfg.get("spline_covariates"))
    cg_list = split_csv(cfg.get("contrast_groups"))
    contrast_groups = None
    if cg_list:
        if len(cg_list) != 2:
            raise ValueError(f"--contrast-groups must specify exactly 2 groups, got {cg_list}")
        contrast_groups = (cg_list[0], cg_list[1])

    time_col = str(cfg["time_col"])
    group_col = str(cfg["group_col"])
    subject_col = str(cfg["subject_col"])
    min_expr = float(cfg["min_expr_mean"]) if cfg.get("min_expr_mean") is not None else float("-inf")
    n_perm = int(cfg["n_permutations"]) if cfg.get("n_permutations") is not None else None
    threads = int(cfg["threads"]) if cfg.get("threads") is not None else None
    dtw_win = int(cfg["dtw_window"]) if cfg.get("dtw_window") is not None else None
    p_thresh = float(cfg["phase_thresh"]) if cfg.get("phase_thresh") is not None else None
    q_thresh = float(cfg["qval_thresh"])
    a_thresh = float(cfg["amplitude_thresh"])
    eval_domain = str(cfg["eval_domain"])

    n_groups = int(adata.obs[group_col].astype(str).nunique())
    is_single_group = n_groups == 1
    use_dual = (bool(covs) and not is_single_group) if cfg.get("dual_contrast") is None else bool(cfg["dual_contrast"])
    if use_dual and not covs:
        raise ValueError("--dual-contrast requires --covariates")
    if use_dual and is_single_group:
        use_dual = False

    common_fit = dict(
        df=df_val,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        contrast_groups=contrast_groups,
        test="time" if is_single_group else str(cfg["test"]),
        eb_trend=bool(cfg["eb_trend"]),
        weights=weights_arg,
        n_permutations=n_perm,
        seed=int(cfg["seed"]),
        reference_group=cfg.get("reference_group"),
        min_expr_mean=min_expr,
        num_threads=threads,
    )

    if use_dual:
        dual = run_dual_contrast(
            adata,
            covariates=covs,
            spline_covariates=sp_covs or None,
            qval_thresh=q_thresh,
            use_perm_pvals=bool(cfg["use_perm_pvals"]),
            **common_fit,
        )
        for sub_ad in (dual.total, dual.adjusted):
            decompose_dynamics(
                sub_ad,
                dtw_window=dtw_win,
                qval_thresh=q_thresh,
                phase_thresh=p_thresh,
                amplitude_thresh=a_thresh,
                eval_domain=eval_domain,
            )
        res = LongitxResult.from_dual_contrast(dual, qval_thresh=q_thresh)
    else:
        fit_trajectories(
            adata,
            covariates=covs or None,
            spline_covariates=sp_covs or None,
            use_perm_pvals=bool(cfg["use_perm_pvals"]),
            **common_fit,
        )
        if not is_single_group:
            decompose_dynamics(
                adata,
                dtw_window=dtw_win,
                qval_thresh=q_thresh,
                phase_thresh=p_thresh,
                amplitude_thresh=a_thresh,
                eval_domain=eval_domain,
            )
        primary_name = "time" if is_single_group else ("adjusted" if covs else "total")
        res = LongitxResult.from_anndata(adata, name=primary_name)

    # Optional --all-pairwise for >= 3 groups
    if bool(cfg.get("all_pairwise")) and n_groups >= 3 and contrast_groups is None:
        from itertools import combinations

        fitted_groups = list(next(iter(res.contrasts.values())).trajectories.groups)
        pw_fit = {k: v for k, v in common_fit.items() if k != "contrast_groups"}
        for ga, gb in combinations(fitted_groups, 2):
            if use_dual:
                tot_name = f"{gb}_vs_{ga}_total"
                adj_name = f"{gb}_vs_{ga}_adjusted"
                res.add_contrast(
                    tot_name,
                    decompose=True,
                    dtw_window=dtw_win,
                    qval_thresh=q_thresh,
                    phase_thresh=p_thresh,
                    amplitude_thresh=a_thresh,
                    eval_domain=eval_domain,
                    contrast_groups=(ga, gb),
                    covariates=None,
                    use_perm_pvals=bool(cfg["use_perm_pvals"]),
                    **pw_fit,
                )
                res.add_contrast(
                    adj_name,
                    decompose=True,
                    dtw_window=dtw_win,
                    qval_thresh=q_thresh,
                    phase_thresh=p_thresh,
                    amplitude_thresh=a_thresh,
                    eval_domain=eval_domain,
                    contrast_groups=(ga, gb),
                    covariates=covs or None,
                    spline_covariates=sp_covs or None,
                    use_perm_pvals=bool(cfg["use_perm_pvals"]),
                    **pw_fit,
                )
                res.compare(tot_name, adj_name, qval_thresh=q_thresh)
            else:
                c_name = f"{gb}_vs_{ga}"
                res.add_contrast(
                    c_name,
                    decompose=True,
                    dtw_window=dtw_win,
                    qval_thresh=q_thresh,
                    phase_thresh=p_thresh,
                    amplitude_thresh=a_thresh,
                    eval_domain=eval_domain,
                    contrast_groups=(ga, gb),
                    covariates=covs or None,
                    spline_covariates=sp_covs or None,
                    use_perm_pvals=bool(cfg["use_perm_pvals"]),
                    **pw_fit,
                )

    gmt_specs = parse_gmt_specs(cfg.get("gmt"), default_key=str(cfg["pathway_key"]))
    for pw_key, gmt_path in gmt_specs:
        _apply_gmt_to_result(
            res,
            gmt_path,
            contrasts=list(res.contrasts.keys()),
            key=pw_key,
            gmt_id_col=cfg.get("gmt_id_col"),
            method=str(cfg["pathway_method"]),
            min_size=int(cfg["min_pathway_size"]),
            qval_thresh=q_thresh,
            use_vif=bool(cfg["use_vif"]),
            max_vif=float(cfg["max_vif"]) if cfg.get("max_vif") is not None else None,
        )

    rep_cov = cfg.get("report_covariate")
    if rep_cov is None and covs:
        rep_cov = covs[0]

    from ..pl._payload import parse_gene_limit

    res.save_bundle(
        out_dir,
        format=bundle_fmt,
        include_expression=not bool(cfg["no_expression"]),
        include_report=not bool(cfg["no_report"]),
        float32_trajectories=bool(cfg["float32"]),
        report_covariate=rep_cov,
        report_scale=str(cfg["scale"]),
        report_max_genes=parse_gene_limit(cfg["max_report_genes"]),
    )

    print(f"longitx run: saved {bundle_fmt} bundle to {out_dir}", file=sys.stderr)
    first_cr = next(iter(res.contrasts.values()))
    if len(first_cr.trajectories.groups) >= 2:
        ga, gb = first_cr.trajectories.diff_groups
        print(
            f"  sign convention: reference={ga}, comparison={gb} "
            f"(positive Δ/lag = higher/later in {gb} vs {ga})",
            file=sys.stderr,
        )
        if cfg.get("reference_group") is None:
            ctrl_hint = find_control_group_hint(first_cr.trajectories.groups, ga)
            if ctrl_hint is not None:
                print(
                    f"  hint: '{ctrl_hint}' looks like a control group; "
                    f"re-run with --reference-group {ctrl_hint} to flip signs if desired.",
                    file=sys.stderr,
                )
    for cname, cr in res.contrasts.items():
        if "ltx_regime" in cr.stats.columns:
            reg_counts = cr.stats["ltx_regime"].astype(str).value_counts().to_dict()
            print(f"  [{cname}] mode={cr.meta.get('inference_mode')} regimes={reg_counts}", file=sys.stderr)
        else:
            qv = cr.stats["ltx_qval"].to_numpy()
            n_sig = int((qv <= q_thresh).sum())
            print(f"  [{cname}] mode={cr.meta.get('inference_mode')} q<={q_thresh}: {n_sig}", file=sys.stderr)
        warns = cr.meta.get("small_n_warnings", [])
        if warns:
            print(f"  [{cname}] warnings={warns}", file=sys.stderr)
    if not cfg["no_report"]:
        print(f"  report: {out_dir / 'report.html'}", file=sys.stderr)
    return 0


def run_demo(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    import numpy as np

    from .. import datasets, pl
    from ..tl.cluster import cluster_trajectories
    from ..tl.de import fit_trajectories, run_dual_contrast
    from ..tl.shape import decompose_dynamics

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_fmt = resolve_bundle_format(str(args.format))
    mode = str(args.mode)

    if mode == "dual_contrast":
        adata = datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=120, seed=42)
        dual = run_dual_contrast(adata, covariates=["covariate_a"], df=3)
        decompose_dynamics(dual.total)
        decompose_dynamics(dual.adjusted)
        res = LongitxResult.from_dual_contrast(dual)
        rep_cov = "covariate_a"
        gene_sets = {
            "PERSISTENT_AMP": list(adata.var_names[adata.var["true_class"] == "persistent_amplitude"]),
            "PERSISTENT_TIM": list(adata.var_names[adata.var["true_class"] == "persistent_timing"]),
            "COV_EXPLAINED": list(adata.var_names[adata.var["true_class"] == "covariate_explained"]),
        }
        res.add_pathways("total", gene_sets, key="demo", use_vif=True)
    elif mode == "amplitude_vs_timing":
        adata = datasets.make_suite_c_amplitude_vs_timing(
            n_subjects=20, n_timepoints=7, n_per_regime=30, n_null=60, seed=42
        )
        fit_trajectories(adata, df=4)
        decompose_dynamics(adata)
        res = LongitxResult.from_anndata(adata, name="total")
        rep_cov = None
        gene_sets = {
            "AMPLITUDE_SET": list(adata.var_names[adata.var["true_regime"] == "amplitude"]),
            "TIMING_SET": list(adata.var_names[adata.var["true_regime"] == "timing"]),
        }
        res.add_pathways("total", gene_sets, key="demo", use_vif=True)
    else:
        import anndata as ad
        import pandas as pd

        rng = np.random.default_rng(42)
        t_pts = np.linspace(0.0, 12.0, 7)
        rows = [
            {"subject_id": f"s{s}", "group": "cohort", "time": float(t)}
            for s in range(4)
            for t in t_pts
        ]
        obs = pd.DataFrame(rows, index=pd.Index([f"smp_{i}" for i in range(len(rows))], dtype=str))
        n_genes = 80
        x = rng.normal(5.0, 0.25, size=(len(obs), n_genes))
        t_all = obs["time"].to_numpy(dtype=np.float64)
        x[:, :20] += 2.5 * (t_all[:, None] / 12.0)  # rising
        x[:, 20:40] += 2.5 * np.exp(-0.5 * ((t_all[:, None] - 6.0) / 2.0) ** 2)  # mid peak
        x[:, 40:60] += 2.5 * (1.0 - t_all[:, None] / 12.0)  # falling
        adata = ad.AnnData(
            X=np.asfortranarray(x, dtype=np.float64),
            obs=obs,
            var=pd.DataFrame(index=pd.Index([f"G{i:03d}" for i in range(n_genes)], dtype=str)),
        )
        fit_trajectories(adata, df=3)
        res = LongitxResult.from_anndata(adata, name="time")
        rep_cov = None

    res.save_bundle(
        out_dir,
        format=bundle_fmt,
        include_expression=True,
        include_report=True,
        report_covariate=rep_cov,
    )
    cl = cluster_trajectories(res, mode="group", n_clusters=3 if mode == "single_group" else "auto")
    fig = pl.clusters(cl, scale="zscore")
    fig.savefig(out_dir / "cluster_profiles.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    cl.summary.to_csv(out_dir / "clusters_summary.tsv", sep="\t", index=False)
    cl.assignments.to_csv(out_dir / "clusters_ranked.tsv", sep="\t", index=False)
    pl.export_cluster_html(cl, out_dir / "cluster_report.html")

    print(f"longitx demo ({mode}): ready in {out_dir}", file=sys.stderr)
    print(f"  Interactive report:  {out_dir / 'report.html'}", file=sys.stderr)
    print(f"  Cluster explorer:    {out_dir / 'cluster_report.html'}", file=sys.stderr)
    print(f"  Cluster profiles:    {out_dir / 'cluster_profiles.png'}", file=sys.stderr)
    print(f"  Try next: longitx table {out_dir} --top 10", file=sys.stderr)
    return 0


def run_pathways(args: argparse.Namespace) -> int:
    in_path = Path(args.input_path)
    load_expr = bool(args.use_vif) or bool(args.update_bundle) or bool(args.update_report)
    res = load_result(in_path, load_expression=load_expr)
    cname = res._default_contrast_name(args.contrast)
    gmt_specs = parse_gmt_specs(args.gmt, default_key=str(args.key))
    if not gmt_specs:
        raise ValueError("No GMT file(s) provided via --gmt")

    out_arg = Path(args.output) if args.output else None
    multi_gmt = len(gmt_specs) > 1
    out_is_dir = bool(out_arg is not None and multi_gmt and (out_arg.is_dir() or out_arg.suffix == ""))

    for pw_key, gmt_path in gmt_specs:
        _apply_gmt_to_result(
            res,
            gmt_path,
            contrasts=[cname],
            key=pw_key,
            gmt_id_col=args.gmt_id_col,
            method=str(args.method),
            min_size=int(args.min_size),
            qval_thresh=float(args.qval_thresh),
            use_vif=bool(args.use_vif),
            max_vif=float(args.max_vif) if args.max_vif is not None else None,
        )
        pw_df = res.contrasts[cname].pathways[pw_key]
        if out_arg is not None:
            dest = (out_arg / f"{pw_key}.tsv") if out_is_dir else out_arg
            dest.parent.mkdir(parents=True, exist_ok=True)
            pw_df.to_csv(dest, sep="," if dest.suffix.lower() == ".csv" else "\t", index=False)
            print(f"longitx pathways [{pw_key}]: wrote {len(pw_df)} rows to {dest}", file=sys.stderr)
        else:
            if multi_gmt:
                print(f"=== {pw_key} ===")
            print(pw_df.to_string(index=False))

    if (args.update_bundle or args.update_report) and in_path.is_dir():
        import json

        manifest_path = in_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fmt = str(manifest["format"])
        res.save_bundle(
            in_path,
            format=fmt,
            include_expression=bool(manifest.get("has_expression", False)) and res.adata is not None,
            overwrite_expression=False,
            include_report=bool(args.update_report),
            report_scale=str(manifest.get("report_scale", "log2")),
            report_covariate=manifest.get("report_covariate"),
            report_max_genes=manifest.get("report_max_genes", "auto"),
        )
        print(
            f"longitx pathways: updated bundle {in_path}"
            + (" + report.html" if args.update_report else ""),
            file=sys.stderr,
        )
    return 0
