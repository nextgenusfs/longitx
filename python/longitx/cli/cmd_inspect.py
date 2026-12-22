"""CLI subcommands: ``report``, ``plot``, and ``table``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ..io import map_gene_sets, read_gmt
from .common import load_result, parse_gmt_specs, resolve_gene_ids, split_csv


def _ensure_agg() -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)


def run_report(args: argparse.Namespace) -> int:
    _ensure_agg()
    from ..pl.report import export_html_report

    in_path = Path(args.input_path)
    res = load_result(in_path, load_expression=True)
    if args.output:
        out_path = Path(args.output)
    elif in_path.is_dir():
        out_path = in_path / "report.html"
    else:
        out_path = Path("report.html")

    gene_sets = None
    if args.gmt:
        first_cr = next(iter(res.contrasts.values()))
        var_df = res.var_annotations if res.var_annotations is not None else (res.adata.var if res.adata is not None else None)
        merged_sets: dict[str, list[str]] = {}
        for _, gmt_path in parse_gmt_specs(args.gmt):
            raw_sets = read_gmt(gmt_path)
            mapped_g, _ = map_gene_sets(
                raw_sets, first_cr.trajectories.genes, var_df=var_df, id_col=args.gmt_id_col
            )
            merged_sets.update(mapped_g)
        gene_sets = merged_sets or None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    from ..pl._payload import parse_gene_limit

    export_html_report(
        res,
        out_path,
        gene_sets=gene_sets,
        covariate=args.covariate,
        scale=str(args.scale),
        interactive=not bool(args.static),
        max_interactive_genes=parse_gene_limit(args.max_genes),
        top_genes=int(args.top_genes),
        title=str(args.title),
    )
    print(f"longitx report: wrote {out_path}", file=sys.stderr)
    return 0


def run_plot(args: argparse.Namespace) -> int:
    _ensure_agg()
    import matplotlib.pyplot as plt

    from .. import pl

    res = load_result(args.input_path, load_expression=True)
    cname = res._default_contrast_name(args.contrast)
    out = Path(args.output)
    ext = str(args.ext)
    kind = str(args.kind)

    def _save_fig(fig: plt.Figure, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"longitx plot: saved {dest}", file=sys.stderr)

    if kind == "gene":
        raw_genes = split_csv(args.genes)
        if not raw_genes:
            raise ValueError("--kind gene requires --genes GENE1[,GENE2,...]")
        cr_p = res.contrasts[cname]
        var_df = res.var_annotations if res.var_annotations is not None else (res.adata.var if res.adata is not None else None)
        genes = resolve_gene_ids(raw_genes, cr_p.trajectories.genes, var_df=var_df)
        if len(genes) == 1 and out.suffix.lower() in (".png", ".pdf", ".svg"):
            fig = pl.gene(
                res,
                genes[0],
                contrast=cname,
                scale=str(args.scale),
                baseline_center=bool(args.baseline_center),
                covariate=args.covariate,
            )
            _save_fig(fig, out)
        else:
            out.mkdir(parents=True, exist_ok=True)
            for g in genes:
                safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in g)
                fig = pl.gene(
                    res,
                    g,
                    contrast=cname,
                    scale=str(args.scale),
                    baseline_center=bool(args.baseline_center),
                    covariate=args.covariate,
                )
                _save_fig(fig, out / f"gene_{safe}.{ext}")
    elif kind == "grid":
        raw_genes = split_csv(args.genes)
        if not raw_genes:
            raise ValueError("--kind grid requires --genes GENE1,GENE2,...")
        cr_p = res.contrasts[cname]
        var_df = res.var_annotations if res.var_annotations is not None else (res.adata.var if res.adata is not None else None)
        genes = resolve_gene_ids(raw_genes, cr_p.trajectories.genes, var_df=var_df)
        dest = out if out.suffix.lower() in (".png", ".pdf", ".svg") else out / f"gene_grid.{ext}"
        fig = pl.gene_grid(
            res,
            genes,
            contrasts=[cname] if args.contrast else None,
            scale=str(args.scale),
            baseline_center=bool(args.baseline_center),
            covariate=args.covariate,
        )
        _save_fig(fig, dest)
    elif kind == "dynamics":
        dest = out if out.suffix.lower() in (".png", ".pdf", ".svg") else out / f"dynamics_map.{ext}"
        fig = pl.dynamics_map(res, contrast=cname, color_by=str(args.color_by))
        _save_fig(fig, dest)
    elif kind == "qc":
        dest = out if out.suffix.lower() in (".png", ".pdf", ".svg") else out / f"qc_variance.{ext}"
        fig = pl.qc_variance(res, contrast=cname)
        _save_fig(fig, dest)
    elif kind == "pathway":
        if not args.pathway:
            raise ValueError("--kind pathway requires --pathway NAME")
        cr = res.contrasts[cname]
        gene_sets = dict(cr.pathway_gene_sets)
        if args.gmt:
            raw_sets = read_gmt(args.gmt)
            var_df = res.var_annotations if res.var_annotations is not None else (res.adata.var if res.adata is not None else None)
            mapped, _ = map_gene_sets(
                raw_sets, cr.trajectories.genes, var_df=var_df, id_col=args.gmt_id_col
            )
            gene_sets.update(mapped)
        if args.pathway not in gene_sets:
            raise ValueError(f"Pathway '{args.pathway}' not found in stored sets or --gmt")
        dest = out if out.suffix.lower() in (".png", ".pdf", ".svg") else out / f"pathway_{args.pathway}.{ext}"
        fig = pl.pathway_trajectories(
            res,
            pathway=args.pathway,
            gene_sets=gene_sets,
            contrast=cname,
            scale=str(args.scale),
            baseline_center=bool(args.baseline_center),
        )
        _save_fig(fig, dest)
    elif kind == "dual":
        c_keys = list(res.contrasts.keys())
        if len(c_keys) < 2:
            raise ValueError("--kind dual requires a result with at least 2 contrasts")
        ca = args.contrast or c_keys[0]
        cb = args.contrast_b or (c_keys[1] if c_keys[0] == ca else c_keys[0])
        dest = out if out.suffix.lower() in (".png", ".pdf", ".svg") else out / f"dual_contrast.{ext}"
        fig = pl.dual_contrast(res, contrast_a=ca, contrast_b=cb)
        _save_fig(fig, dest)
    return 0


def run_table(args: argparse.Namespace) -> int:
    res = load_result(args.input_path, load_expression=False)
    cname = res._default_contrast_name(args.contrast)
    cr = res.contrasts[cname]

    if args.pathways is not None:
        key = str(args.pathways)
        if key not in cr.pathways:
            if key == "default" and cr.pathways:
                fallback = next(iter(cr.pathways.keys()))
                print(
                    f"longitx table: pathway key 'default' not found; showing '{fallback}' "
                    f"(available: {list(cr.pathways.keys())})",
                    file=sys.stderr,
                )
                key = fallback
            else:
                avail = list(cr.pathways.keys())
                raise KeyError(
                    f"Pathway table '{key}' not found in contrast '{cname}'; available: {avail}"
                )
        df = cr.pathways[key].copy()
        if args.sort and args.sort in df.columns:
            df = df.sort_values(args.sort, ascending=not bool(args.desc), na_position="last")
        include_index = False
    else:
        df = cr.stats.copy()
        if res.var_annotations is not None and not res.var_annotations.empty:
            priority = ["symbol", "gene_name", "gene_symbol", "alias", "aliases", "Alias", "biotype", "gene_biotype", "product", "description"]
            ann_cols: list[str] = []
            seen_ac: set[str] = set()
            for col in priority + [str(c) for c in res.var_annotations.columns]:
                if col in res.var_annotations.columns and col not in seen_ac and col not in df.columns and not str(col).startswith("ltx_"):
                    seen_ac.add(col)
                    ann_cols.append(col)
            for pos, col in enumerate(ann_cols):
                df.insert(pos, col, res.var_annotations[col].reindex(df.index).to_numpy())
        if getattr(args, "genes", None):
            req_g = split_csv(args.genes)
            var_df = res.var_annotations if res.var_annotations is not None else (res.adata.var if res.adata is not None else None)
            picked = resolve_gene_ids(req_g, list(df.index.astype(str)), var_df=var_df)
            df = df.reindex(picked)
        if getattr(args, "direction", None) and "ltx_direction" in df.columns:
            dirs = {d.lower() for d in split_csv(args.direction)}
            df = df[df["ltx_direction"].astype(str).str.lower().isin(dirs)]
        if args.regime and "ltx_regime" in df.columns:
            regs = set(split_csv(args.regime))
            df = df[df["ltx_regime"].astype(str).isin(regs)]
        if args.status and "ltx_status" in df.columns:
            sts = set(split_csv(args.status))
            df = df[df["ltx_status"].astype(str).isin(sts)]
        if args.max_q is not None and "ltx_qval" in df.columns:
            qv = df["ltx_qval"].to_numpy(dtype=np.float64)
            df = df[np.isfinite(qv) & (qv <= float(args.max_q))]
        sort_col = args.sort or ("ltx_qval" if "ltx_qval" in df.columns else None)
        if sort_col and sort_col in df.columns:
            df = df.sort_values(sort_col, ascending=not bool(args.desc), na_position="last")
        cols_spec = str(getattr(args, "cols", "all")).strip()
        if cols_spec.lower() == "compact":
            compact_order = [
                "symbol",
                "ltx_qval",
                "ltx_direction",
                "ltx_max_signed_log2fc",
                "ltx_t_max_diff",
                "ltx_t_onset",
                "ltx_amplitude_shift",
                "ltx_phase_lag",
                "ltx_regime",
                "ltx_status",
            ]
            keep_cols = [c for c in compact_order if c in df.columns]
            if keep_cols:
                df = df[keep_cols]
        elif cols_spec.lower() != "all":
            req_cols = split_csv(cols_spec)
            keep_cols = [c for c in req_cols if c in df.columns]
            if not keep_cols:
                raise KeyError(
                    f"None of requested --cols {req_cols} found in table columns {list(df.columns)}"
                )
            df = df[keep_cols]
        include_index = True

    if args.top and int(args.top) > 0:
        df = df.head(int(args.top))

    fmt = str(args.format)
    if fmt == "pretty":
        text = df.to_string(index=include_index) + "\n"
    elif fmt == "tsv":
        text = df.to_csv(sep="\t", index=include_index)
    elif fmt == "csv":
        text = df.to_csv(sep=",", index=include_index)
    else:
        text = df.reset_index().to_json(orient="records", indent=2) + "\n" if include_index else df.to_json(orient="records", indent=2) + "\n"

    if args.output:
        op = Path(args.output)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(text, encoding="utf-8")
        print(f"longitx table: wrote {len(df)} rows to {op}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def run_cluster(args: argparse.Namespace) -> int:
    _ensure_agg()
    import re

    import matplotlib.pyplot as plt

    from .. import pl
    from ..tl.cluster import cluster_trajectories

    res = load_result(args.input_path, load_expression=False)
    n_cl = str(args.n_clusters).strip().lower()
    n_clusters_arg: int | str = "auto" if n_cl == "auto" else int(n_cl)

    cl = cluster_trajectories(
        res,
        contrast=args.contrast,
        mode=str(args.mode),
        group=args.group,
        n_clusters=n_clusters_arg,
        min_dynamic_range=float(args.min_dynamic_range),
        include_constitutive=not bool(args.no_constitutive),
        max_qval=args.max_q,
        min_peak_tpm=args.min_peak_tpm,
        min_corr=args.min_corr,
        rank_by=str(args.rank_by),
        eval_domain=str(args.eval_domain),
    )

    out_dir = Path(args.output)
    per_dir = out_dir / "per_cluster"
    per_dir.mkdir(parents=True, exist_ok=True)

    cl.summary.to_csv(out_dir / "clusters_summary.tsv", sep="\t", index=False)
    assign_out = cl.assignments
    if args.top_per_cluster and int(args.top_per_cluster) > 0:
        assign_out = assign_out[assign_out["rank_in_cluster"] <= int(args.top_per_cluster)].copy()
    assign_out.to_csv(out_dir / "clusters_ranked.tsv", sep="\t", index=False)

    for clbl, sub in assign_out.groupby("cluster_label", sort=False):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(clbl))
        sub.to_csv(per_dir / f"{safe}.tsv", sep="\t", index=False)

    fig = pl.clusters(cl, scale=str(args.plot_scale))
    fig_path = out_dir / "cluster_profiles.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    html_path = None
    if not bool(getattr(args, "no_html", False)) and not cl.summary.empty:
        from ..pl._payload import parse_gene_limit

        html_path = pl.export_cluster_html(
            cl,
            out_dir / "cluster_report.html",
            max_genes_per_cluster=parse_gene_limit(getattr(args, "max_html_genes_per_cluster", "auto")),
        )

    if cl.summary.empty:
        print("longitx cluster: no genes matched filters.", file=sys.stderr)
    else:
        print(cl.summary.to_string(index=False))
        print(
            f"\nlongitx cluster: wrote {len(cl.summary)} cluster(s), "
            f"{len(assign_out)} gene row(s) -> {out_dir}",
            file=sys.stderr,
        )
        print(f"  per-cluster ranked TSVs: {per_dir}/", file=sys.stderr)
        print(f"  cluster profiles figure: {fig_path}", file=sys.stderr)
        if html_path is not None:
            print(f"  interactive explorer:    {html_path}", file=sys.stderr)
    return 0
