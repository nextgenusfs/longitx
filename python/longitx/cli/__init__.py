"""Fast, zero-extra-dependency ``longitx <subcmd>`` CLI dispatcher."""

from __future__ import annotations

import argparse
import sys
import traceback
from typing import Callable, Sequence

from .. import __version__ as _VERSION

# Duplicated from longitx.io.COMMON_ANNOTATION_COLS to keep `longitx --help` free of heavy imports.
COMMON_ANNOTATION_COLS: tuple[str, ...] = (
    "gene_name",
    "gene_symbol",
    "symbol",
    "alias",
    "aliases",
    "biotype",
    "gene_biotype",
    "product",
    "description",
)

__all__ = ["COMMON_ANNOTATION_COLS", "build_parser", "main"]


def _lazy_handler(module_name: str, func_name: str) -> Callable[[argparse.Namespace], int]:
    def _runner(args: argparse.Namespace) -> int:
        import importlib

        mod = importlib.import_module(f".{module_name}", __package__)
        fn = getattr(mod, func_name)
        return int(fn(args))

    return _runner


def _add_shared_input_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("input & metadata")
    grp.add_argument("--adata", help="Pre-built .h5ad file (skips matrix/quant ingestion)")
    grp.add_argument("--samples", help="Sample metadata sheet (CSV/TSV, optional .gz)")
    grp.add_argument("--matrix", help="Expression matrix (CSV/TSV, optional .gz; genes x samples by default)")
    grp.add_argument(
        "--quant-format",
        choices=("auto", "salmon", "kallisto"),
        default="auto",
        help="Quantification format when sample sheet points to quant files (default: auto)",
    )
    grp.add_argument(
        "--quant-col",
        default="quant_file",
        help="Sample sheet column containing paths to quant.sf / abundance.tsv (default: quant_file)",
    )
    grp.add_argument("--tx2gene", help="Optional transcript-to-gene mapping TSV/CSV (extra cols attached to .var)")
    grp.add_argument(
        "--merge-covariates",
        help="External covariate CSV/TSV joined by sample_id or (subject_col, time_col)",
    )
    grp.add_argument("--gene-info", help="Optional gene annotation TSV/CSV (e.g. symbol, biotype) attached to .var")
    grp.add_argument("--sample-col", help="Sample ID column name in --samples (default: sample_id or first col)")
    grp.add_argument("--subject-col", default="subject_id", help="Subject/replicate column (default: subject_id)")
    grp.add_argument("--group-col", default="group", help="Experimental group/condition column (default: group)")
    grp.add_argument("--time-col", default="time", help="Numeric time column (default: time)")
    grp.add_argument(
        "--single-group",
        action="store_true",
        help="Allow single-group time course without a group column in --samples",
    )
    grp.add_argument("--gene-id-col", help="Gene ID column name in --matrix / --gene-info (default: first col)")
    grp.add_argument(
        "--annotation-cols",
        help="Comma-separated non-expression annotation columns in --matrix to move into .var",
    )
    grp.add_argument(
        "--samples-in-rows",
        action="store_true",
        help="Set if --matrix has samples in rows and genes in columns",
    )
    grp.add_argument(
        "--normalize",
        choices=("none", "median_of_ratios", "tmm"),
        default="none",
        help="Cross-sample composition normalization (default: none)",
    )
    grp.add_argument("--prior", type=float, default=1.0, help="Prior count for log2(x + prior) (default: 1.0)")
    grp.add_argument(
        "--transform",
        choices=("log2", "none"),
        default="log2",
        help="Expression transform after normalization (default: log2)",
    )
    grp.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")


def _add_run_input_args_suppress(parser: argparse.ArgumentParser) -> None:
    """Register input args using SUPPRESS defaults so TOML config values are not clobbered."""
    grp = parser.add_argument_group("input & metadata")
    grp.add_argument("--adata", default=argparse.SUPPRESS, help="Pre-built .h5ad file")
    grp.add_argument("--samples", default=argparse.SUPPRESS, help="Sample metadata sheet (CSV/TSV, optional .gz)")
    grp.add_argument("--matrix", default=argparse.SUPPRESS, help="Expression matrix (CSV/TSV, optional .gz)")
    grp.add_argument(
        "--quant-format",
        choices=("auto", "salmon", "kallisto"),
        default=argparse.SUPPRESS,
        help="Quantification format (default: auto)",
    )
    grp.add_argument(
        "--quant-col",
        default=argparse.SUPPRESS,
        help="Sample sheet column with quant file paths (default: quant_file)",
    )
    grp.add_argument("--tx2gene", default=argparse.SUPPRESS, help="Transcript-to-gene mapping TSV/CSV")
    grp.add_argument("--merge-covariates", default=argparse.SUPPRESS, help="External covariate CSV/TSV to merge")
    grp.add_argument("--gene-info", default=argparse.SUPPRESS, help="Gene annotation TSV/CSV to attach to .var")
    grp.add_argument("--sample-col", default=argparse.SUPPRESS, help="Sample ID column in --samples")
    grp.add_argument("--subject-col", default=argparse.SUPPRESS, help="Subject/replicate column (default: subject_id)")
    grp.add_argument("--group-col", default=argparse.SUPPRESS, help="Group/condition column (default: group)")
    grp.add_argument("--time-col", default=argparse.SUPPRESS, help="Numeric time column (default: time)")
    grp.add_argument(
        "--single-group",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Allow single-group time course without a group column",
    )
    grp.add_argument("--gene-id-col", default=argparse.SUPPRESS, help="Gene ID column in --matrix / --gene-info")
    grp.add_argument("--annotation-cols", default=argparse.SUPPRESS, help="Comma-separated annotation cols in --matrix")
    grp.add_argument(
        "--samples-in-rows",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Matrix has samples in rows and genes in columns",
    )
    grp.add_argument(
        "--normalize",
        choices=("none", "median_of_ratios", "tmm"),
        default=argparse.SUPPRESS,
        help="Composition normalization (default: none)",
    )
    grp.add_argument("--prior", type=float, default=argparse.SUPPRESS, help="log2 prior count (default: 1.0)")
    grp.add_argument(
        "--transform",
        choices=("log2", "none"),
        default=argparse.SUPPRESS,
        help="Expression transform (default: log2)",
    )
    grp.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="Random seed (default: 42)")


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``longitx`` argument parser with zero heavy imports."""
    parser = argparse.ArgumentParser(
        prog="longitx",
        description="Longitudinal bulk RNA-seq trajectory DE, DTW shape decomposition, and pathway enrichment.",
    )
    parser.add_argument("--version", action="version", version=f"longitx {_VERSION}")
    parser.add_argument("--traceback", action="store_true", help="Print full Python traceback on error")
    sub = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")

    # 1. init
    p_init = sub.add_parser(
        "init",
        help="Scaffold a ready-to-fill samples.csv (and optional longitx.toml)",
    )
    p_init.add_argument("--from-matrix", help="Populate sample IDs from an expression matrix header")
    p_init.add_argument("--from-dir", help="Discover Salmon quant.sf or kallisto abundance.tsv files under directory")
    p_init.add_argument("--quant-format", choices=("auto", "salmon", "kallisto"), default="auto")
    p_init.add_argument("--gene-id-col", help="Gene ID column in --from-matrix (default: first col)")
    p_init.add_argument("--annotation-cols", help="Extra annotation columns to skip when reading matrix header")
    p_init.add_argument("--samples-in-rows", action="store_true", help="Read sample IDs from first column of matrix")
    p_init.add_argument("-o", "--output", default="samples.csv", help="Output sample sheet path (default: samples.csv)")
    p_init.add_argument(
        "--with-config",
        nargs="?",
        const="longitx.toml",
        default=None,
        metavar="PATH",
        help="Also write a commented starter TOML config (default: longitx.toml)",
    )
    p_init.add_argument("--force", action="store_true", help="Overwrite existing output file(s)")
    p_init.set_defaults(func=_lazy_handler("cmd_init", "run_init"))

    # 2. check
    p_chk = sub.add_parser(
        "check",
        help="Preflight validate inputs, replicate design, time overlap, and covariates",
    )
    _add_shared_input_args(p_chk)
    p_chk.add_argument("--covariates", help="Comma-separated covariate columns to verify")
    p_chk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report to stdout")
    p_chk.set_defaults(func=_lazy_handler("cmd_init", "run_check"))

    # 3. prepare
    p_prep = sub.add_parser(
        "prepare",
        help="Format and validate inputs into a reusable AnnData .h5ad file",
    )
    _add_shared_input_args(p_prep)
    p_prep.add_argument("-o", "--output", required=True, help="Output .h5ad file path")
    p_prep.set_defaults(func=_lazy_handler("cmd_init", "run_prepare"))

    # 4. run
    p_run = sub.add_parser(
        "run",
        help="End-to-end pipeline: ingest -> fit REML/EB -> DTW -> pathways -> bundle + HTML report",
    )
    p_run.add_argument("--config", help="Optional TOML config file (CLI flags override config values)")
    _add_run_input_args_suppress(p_run)

    m_grp = p_run.add_argument_group("model")
    m_grp.add_argument("--df", default=argparse.SUPPRESS, help="Spline df: int, 'auto', or 'saturated' (default: auto)")
    m_grp.add_argument("--weights", choices=("none", "voom"), default=argparse.SUPPRESS, help="Precision weights (default: voom)")
    m_grp.add_argument("--covariates", default=argparse.SUPPRESS, help="Comma-separated covariate columns in .obs")
    m_grp.add_argument(
        "--spline-covariates",
        default=argparse.SUPPRESS,
        help="Subset of covariates modeled with natural splines",
    )
    dc = m_grp.add_mutually_exclusive_group()
    dc.add_argument("--dual-contrast", action="store_true", default=argparse.SUPPRESS, help="Run total vs adjusted contrasts")
    dc.add_argument("--no-dual-contrast", action="store_false", dest="dual_contrast", default=argparse.SUPPRESS, help="Fit only single model")
    m_grp.add_argument("--reference-group", default=argparse.SUPPRESS, help="Reference group level")
    m_grp.add_argument("--contrast-groups", default=argparse.SUPPRESS, help="Pairwise contrast as GROUP_A,GROUP_B")
    m_grp.add_argument(
        "--all-pairwise",
        action="store_true",
        default=argparse.SUPPRESS,
        help="For >=3 groups, also fit every pairwise contrast (B_vs_A, C_vs_A, ...)",
    )
    m_grp.add_argument("--test", choices=("omnibus", "interaction", "time"), default=argparse.SUPPRESS, help="Contrast type (default: omnibus)")
    m_grp.add_argument("--eb-trend", action="store_true", default=argparse.SUPPRESS, help="Mean-variance trended EB prior")
    m_grp.add_argument("--n-permutations", type=int, default=argparse.SUPPRESS, help="Subject-block permutations (n>=3/group)")
    m_grp.add_argument("--use-perm-pvals", action="store_true", default=argparse.SUPPRESS, help="Use permutation p/q-values as primary")
    m_grp.add_argument("--min-expr-mean", type=float, default=argparse.SUPPRESS, help="Filter low-expression genes below mean")
    m_grp.add_argument("--threads", type=int, default=argparse.SUPPRESS, help="Rust rayon thread count override")

    s_grp = p_run.add_argument_group("shape decomposition (DTW)")
    s_grp.add_argument("--eval-domain", choices=("overlap", "full"), default=argparse.SUPPRESS, help="DTW domain (default: overlap)")
    s_grp.add_argument("--dtw-window", type=int, default=argparse.SUPPRESS, help="Sakoe-Chiba band width")
    s_grp.add_argument("--qval-thresh", type=float, default=argparse.SUPPRESS, help="FDR gate for regime calls (default: 0.05)")
    s_grp.add_argument("--phase-thresh", type=float, default=argparse.SUPPRESS, help="Minimum |phase lag| for timing call")
    s_grp.add_argument("--amplitude-thresh", type=float, default=argparse.SUPPRESS, help="Minimum amplitude shift (default: 0.25)")

    pw_grp = p_run.add_argument_group("pathway enrichment")
    pw_grp.add_argument(
        "--gmt",
        action="append",
        default=argparse.SUPPRESS,
        help="Optional GMT pathway gene-set file (repeatable or comma-separated)",
    )
    pw_grp.add_argument("--gmt-id-col", default=argparse.SUPPRESS, help=".var column used to map GMT gene IDs")
    pw_grp.add_argument("--pathway-key", default=argparse.SUPPRESS, help="Key for stored pathway table (default: default)")
    pw_grp.add_argument(
        "--pathway-method",
        choices=("competitive", "self_contained"),
        default=argparse.SUPPRESS,
        help="Pathway test method (default: competitive)",
    )
    pw_grp.add_argument("--min-pathway-size", type=int, default=argparse.SUPPRESS, help="Min matched genes per pathway (default: 3)")
    vg = pw_grp.add_mutually_exclusive_group()
    vg.add_argument("--use-vif", action="store_true", default=argparse.SUPPRESS, help="Enable regularized residual VIF (default)")
    vg.add_argument("--no-vif", action="store_false", dest="use_vif", default=argparse.SUPPRESS, help="Disable VIF adjustment")
    pw_grp.add_argument("--max-vif", type=float, default=argparse.SUPPRESS, help="Upper cap for residual VIF (default: 15.0)")

    o_grp = p_run.add_argument_group("output")
    o_grp.add_argument("-o", "--output", default=argparse.SUPPRESS, help="Output bundle directory (required)")
    o_grp.add_argument("--format", choices=("auto", "parquet", "tsv"), default=argparse.SUPPRESS, help="Bundle table format (default: auto)")
    o_grp.add_argument("--no-expression", action="store_true", default=argparse.SUPPRESS, help="Skip writing expression.h5ad")
    o_grp.add_argument("--no-report", action="store_true", default=argparse.SUPPRESS, help="Skip writing interactive report.html")
    o_grp.add_argument("--float32", action="store_true", default=argparse.SUPPRESS, help="Store trajectory tables as float32")
    o_grp.add_argument("--scale", choices=("log2", "linear"), default=argparse.SUPPRESS, help="Default HTML report y-axis scale (default: log2)")
    o_grp.add_argument("--report-covariate", default=argparse.SUPPRESS, help="Default covariate overlay in report.html")
    o_grp.add_argument("--max-report-genes", type=str, default=argparse.SUPPRESS, help="Max genes embedded in report.html: 'auto' (all when <= 10,000), 'all'/0, or int (default: auto)")
    p_run.set_defaults(func=_lazy_handler("cmd_run", "run_pipeline"))

    # 5. pathways
    p_pw = sub.add_parser(
        "pathways",
        help="Run or re-run GMT pathway enrichment on an existing bundle or .h5ad without refitting",
    )
    p_pw.add_argument("input_path", help="Bundle directory or fitted .h5ad file")
    p_pw.add_argument(
        "--gmt",
        action="append",
        required=True,
        help="GMT pathway file (repeatable or comma-separated)",
    )
    p_pw.add_argument("--contrast", help="Contrast name (default: first contrast in bundle)")
    p_pw.add_argument("--key", default="default", help="Pathway table key (default: default)")
    p_pw.add_argument("--gmt-id-col", help=".var column used to map GMT gene IDs")
    p_pw.add_argument("--method", choices=("competitive", "self_contained"), default="competitive")
    p_pw.add_argument("--min-size", type=int, default=3, help="Min matched genes per pathway (default: 3)")
    p_pw.add_argument("--qval-thresh", type=float, default=0.05)
    vg2 = p_pw.add_mutually_exclusive_group()
    vg2.add_argument("--use-vif", action="store_true", default=True, help="Use regularized residual VIF (default)")
    vg2.add_argument("--no-vif", action="store_false", dest="use_vif", help="Disable VIF adjustment")
    p_pw.add_argument("--max-vif", type=float, default=15.0)
    p_pw.add_argument("-o", "--output", help="Optional output TSV/CSV file for pathway table")
    p_pw.add_argument("--update-bundle", action="store_true", help="Write pathway table back into the bundle directory")
    p_pw.add_argument("--update-report", action="store_true", help="Also rebuild report.html inside the bundle")
    p_pw.set_defaults(func=_lazy_handler("cmd_run", "run_pathways"))

    # 6. report
    p_rep = sub.add_parser(
        "report",
        help="Rebuild or customize report.html from a bundle or fitted .h5ad",
    )
    p_rep.add_argument("input_path", help="Bundle directory or fitted .h5ad file")
    p_rep.add_argument("-o", "--output", help="Output HTML path (default: <bundle>/report.html or report.html)")
    p_rep.add_argument("--scale", choices=("log2", "linear"), default="log2")
    p_rep.add_argument("--covariate", help="Default covariate overlay")
    p_rep.add_argument("--max-genes", type=str, default="auto", help="Max interactive genes embedded: 'auto' (all when <= 10,000), 'all'/0, or int (default: auto)")
    p_rep.add_argument("--top-genes", type=int, default=6, help="Top genes shown in static mode (default: 6)")
    p_rep.add_argument("--static", action="store_true", help="Export static PNG-only HTML report")
    p_rep.add_argument("--title", default="longitx Longitudinal RNA-seq Report")
    p_rep.add_argument("--gmt", help="Optional GMT file for pathway dropdown filtering")
    p_rep.add_argument("--gmt-id-col", help=".var column used to map GMT gene IDs")
    p_rep.set_defaults(func=_lazy_handler("cmd_inspect", "run_report"))

    # 7. plot
    p_plt = sub.add_parser(
        "plot",
        help="Export static publication figures (PNG/PDF/SVG)",
    )
    p_plt.add_argument("input_path", help="Bundle directory or fitted .h5ad file")
    p_plt.add_argument(
        "--kind",
        choices=("gene", "grid", "dynamics", "qc", "pathway", "dual"),
        required=True,
        help="Plot type",
    )
    p_plt.add_argument("--genes", help="Comma-separated gene IDs (for gene / grid)")
    p_plt.add_argument("--pathway", help="Pathway name (for pathway plot)")
    p_plt.add_argument("--gmt", help="GMT file (for pathway plot)")
    p_plt.add_argument("--gmt-id-col", help=".var column used to map GMT gene IDs")
    p_plt.add_argument("--contrast", help="Contrast name")
    p_plt.add_argument("--contrast-b", help="Second contrast name (for dual plot)")
    p_plt.add_argument("--scale", choices=("log2", "linear"), default="log2")
    p_plt.add_argument("--covariate", help="Optional numeric covariate overlay")
    p_plt.add_argument("--baseline-center", action="store_true")
    p_plt.add_argument("--color-by", choices=("regime", "qval", "fstat"), default="regime")
    p_plt.add_argument("--ext", choices=("png", "pdf", "svg"), default="png")
    p_plt.add_argument("-o", "--output", required=True, help="Output file path or directory")
    p_plt.set_defaults(func=_lazy_handler("cmd_inspect", "run_plot"))

    # 8. table
    p_tbl = sub.add_parser(
        "table",
        help="Inspect or export filtered DE, regime, or pathway tables",
    )
    p_tbl.add_argument("input_path", help="Bundle directory or fitted .h5ad file")
    p_tbl.add_argument("--contrast", help="Contrast name")
    p_tbl.add_argument(
        "--pathways",
        nargs="?",
        const="default",
        default=None,
        metavar="KEY",
        help="Show pathway enrichment table (optional key, default: 'default')",
    )
    p_tbl.add_argument("--genes", help="Comma-separated gene IDs or symbols to select")
    p_tbl.add_argument("--direction", help="Comma-separated direction filter (e.g. up,down,biphasic)")
    p_tbl.add_argument("--regime", help="Comma-separated regime filter (e.g. timing,both,omnibus)")
    p_tbl.add_argument("--status", help="Comma-separated status filter (e.g. ok,underpowered_n)")
    p_tbl.add_argument("--max-q", type=float, default=None, help="Maximum q-value filter")
    p_tbl.add_argument(
        "--cols",
        default="all",
        help="Columns to display: 'all', 'compact', or comma-separated names (default: all)",
    )
    p_tbl.add_argument("--sort", help="Column name to sort by")
    p_tbl.add_argument("--desc", action="store_true", help="Sort descending")
    p_tbl.add_argument("--top", type=int, default=25, help="Rows to show (0 = all, default: 25)")
    p_tbl.add_argument("--format", choices=("pretty", "tsv", "csv", "json"), default="pretty")
    p_tbl.add_argument("-o", "--output", help="Optional output file (defaults to stdout)")
    p_tbl.set_defaults(func=_lazy_handler("cmd_inspect", "run_table"))

    # 9. tx2gene
    p_tx = sub.add_parser(
        "tx2gene",
        help="Generate tx2gene.tsv and gene_info.tsv from Ensembl/GENCODE FASTA or GTF",
    )
    tx_src = p_tx.add_mutually_exclusive_group(required=True)
    tx_src.add_argument("--fasta", help="cDNA FASTA (.fa or .fa.gz, Ensembl or GENCODE)")
    tx_src.add_argument("--gtf", help="Annotation GTF (.gtf or .gtf.gz, Ensembl/GENCODE/NCBI)")
    tx_src.add_argument("--gff3", help="Annotation GFF3 (.gff/.gff3 or .gz; extracts Name=, Alias=, product=)")
    p_tx.add_argument("-o", "--output", default="tx2gene.tsv", help="Output tx2gene TSV path (default: tx2gene.tsv)")
    p_tx.add_argument("--gene-info", help="Optional output gene_info.tsv (gene_id, symbol, alias, biotype, ...)")
    p_tx.add_argument(
        "--preset",
        choices=("auto", "funannotate2", "ncbi", "ensembl"),
        default="auto",
        help="GFF3 naming convention preset (default: auto)",
    )
    p_tx.add_argument(
        "--no-expand-notes",
        action="store_true",
        help="Do not split nested Note=key:value annotations into columns",
    )
    p_tx.add_argument(
        "--no-expand-dbxref",
        action="store_true",
        help="Do not promote Dbxref=DB:ID prefixes (PFAM, InterPro, etc.) into columns",
    )
    p_tx.add_argument(
        "--extra-attrs",
        help="Comma-separated extra GFF3 attribute keys to preserve in gene_info.tsv (e.g. old_locus_tag,Dbxref)",
    )
    p_tx.add_argument(
        "--gmt-out",
        help="Optional directory to write .gmt pathway files built from annotation columns (e.g. go_terms,pfam,cazy)",
    )
    p_tx.add_argument(
        "--gmt-cols",
        default="go_terms,pfam,interpro,cazy,merops,cog",
        help="Comma-separated annotation columns to export as .gmt files when --gmt-out is set",
    )
    p_tx.add_argument(
        "--gmt-min-size",
        type=int,
        default=1,
        help="Minimum number of genes required to emit a pathway in --gmt-out (default: 1)",
    )
    p_tx.add_argument("--strip-version", action="store_true", help="Strip transcript/gene version suffix (e.g. .1)")
    p_tx.set_defaults(func=_lazy_handler("cmd_init", "run_tx2gene"))

    # 10. cluster
    p_cl = sub.add_parser(
        "cluster",
        help="Cluster temporal expression patterns and rank candidates by amplitude within each cluster",
    )
    p_cl.add_argument("input_path", help="Bundle directory or fitted .h5ad file")
    p_cl.add_argument("--contrast", help="Contrast name (default: first contrast)")
    p_cl.add_argument("--mode", choices=("group", "diff", "joint"), default="group", help="Trajectory profile to cluster (default: group)")
    p_cl.add_argument("--group", help="Group name when --mode group (default: mean across groups, or sole group)")
    p_cl.add_argument("--n-clusters", default="auto", help="Number of dynamic clusters or 'auto' (default: auto)")
    p_cl.add_argument("--min-dynamic-range", type=float, default=0.5, help="Min log2 range for dynamic clusters (default: 0.5)")
    p_cl.add_argument("--no-constitutive", action="store_true", help="Do not create a dedicated constitutive cluster")
    p_cl.add_argument("--max-q", type=float, default=None, help="Optional max ltx_qval filter")
    p_cl.add_argument("--min-peak-tpm", type=float, default=None, help="Optional min linear peak TPM filter")
    p_cl.add_argument("--min-corr", type=float, default=None, help="Optional min Pearson r to cluster centroid")
    p_cl.add_argument(
        "--rank-by",
        choices=("tpm_amplitude", "peak_tpm", "mean_tpm", "dynamic_range", "fold_change", "corr_to_centroid", "stability", "temporal_cv"),
        default="tpm_amplitude",
        help="Within-cluster ranking metric (default: tpm_amplitude)",
    )
    p_cl.add_argument(
        "--eval-domain",
        choices=("observed", "full"),
        default="observed",
        help="Clip group curves to observed time window or evaluate full grid (default: observed)",
    )
    p_cl.add_argument("--plot-scale", choices=("zscore", "log2", "linear"), default="zscore")
    p_cl.add_argument("--top-per-cluster", type=int, default=0, help="Limit rows per cluster in TSV (0 = all)")
    p_cl.add_argument("--no-html", action="store_true", help="Skip generating interactive cluster_report.html")
    p_cl.add_argument(
        "--max-html-genes-per-cluster",
        type=str,
        default="auto",
        help="Max genes embedded in cluster_report.html: 'auto' (all when <= 10,000), 'all'/0, or per-cluster int (default: auto)",
    )
    p_cl.add_argument("-o", "--output", required=True, help="Output directory for cluster tables and plots")
    p_cl.set_defaults(func=_lazy_handler("cmd_inspect", "run_cluster"))

    # 11. demo
    p_demo = sub.add_parser(
        "demo",
        help="Run a built-in synthetic demo end-to-end (~1 s) to preview reports and outputs",
    )
    p_demo.add_argument("-o", "--output", default="longitx_demo", help="Output directory (default: longitx_demo)")
    p_demo.add_argument(
        "--mode",
        choices=("dual_contrast", "amplitude_vs_timing", "single_group"),
        default="dual_contrast",
        help="Demo dataset type (default: dual_contrast)",
    )
    p_demo.add_argument("--format", choices=("auto", "parquet", "tsv"), default="auto")
    p_demo.set_defaults(func=_lazy_handler("cmd_run", "run_demo"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand is None:
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        if getattr(args, "traceback", False):
            traceback.print_exc()
        print(f"longitx: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if getattr(args, "traceback", False):
            traceback.print_exc()
        else:
            print(f"longitx: error: {exc}", file=sys.stderr)
        return 1
