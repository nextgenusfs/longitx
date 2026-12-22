"""CLI subcommands: ``init``, ``check``, and ``prepare``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..io import _detect_sep
from . import COMMON_ANNOTATION_COLS
from .common import (
    find_control_group_hint,
    load_input_adata,
    load_obs_and_optional_covariates,
    split_csv,
    split_matrix_annotations,
)

_STARTER_TOML = """# Starter configuration for `longitx run --config longitx.toml`
# Any explicit CLI flag overrides the matching value here.

[input]
samples = "samples.csv"
# matrix = "tpm.tsv"             # or leave unset if samples.csv has quant_file column
# tx2gene = "tx2gene.tsv"        # optional transcript-to-gene table
# gene_info = "genes.tsv"        # optional symbol/biotype annotations
# merge_covariates = "covs.csv"  # optional external time-varying covariates
subject_col = "subject_id"
group_col = "group"
time_col = "time"
normalize = "median_of_ratios"   # none | median_of_ratios | tmm
prior = 1.0
transform = "log2"

[model]
df = "auto"                      # int | "auto" | "saturated"
weights = "voom"                 # none | voom
# covariates = ["covariate_1"]   # numeric or categorical .obs columns
# dual_contrast = true           # auto-enabled when covariates are provided
eval_domain = "overlap"          # overlap | full
amplitude_thresh = 0.25
qval_thresh = 0.05

[pathways]
# gmt = "pathways.gmt"
pathway_method = "competitive"   # competitive | self_contained
use_vif = true
max_vif = 15.0

[output]
output = "longitx_out"
format = "auto"                  # auto | parquet | tsv
scale = "log2"                   # log2 | linear
max_report_genes = "auto"
"""


def _guard_overwrite(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise ValueError(f"Refusing to overwrite existing file '{path}' (pass --force to overwrite)")


def run_init(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    _guard_overwrite(out_path, bool(args.force))

    if args.from_matrix and args.from_dir:
        raise ValueError("Specify either --from-matrix or --from-dir, not both")

    if args.from_matrix:
        mp = Path(args.from_matrix)
        if not mp.exists():
            raise FileNotFoundError(f"Matrix file not found: {mp}")
        sep = _detect_sep(mp)
        if args.samples_in_rows:
            df = pd.read_csv(mp, sep=sep, usecols=[0])
            sample_ids = df.iloc[:, 0].astype(str).tolist()
        else:
            hdr = pd.read_csv(mp, sep=sep, nrows=0)
            cols = [str(c) for c in hdr.columns]
            id_col = args.gene_id_col if args.gene_id_col else cols[0]
            skip = set(COMMON_ANNOTATION_COLS) | set(split_csv(args.annotation_cols)) | {id_col}
            sample_ids = [c for c in cols if c not in skip]
        if not sample_ids:
            raise ValueError(f"No sample columns detected in '{mp}'")
        sheet = pd.DataFrame(
            {
                "sample_id": sample_ids,
                "subject_id": [f"subj_{i + 1}" for i in range(len(sample_ids))],
                "group": ["FILL_GROUP"] * len(sample_ids),
                "time": [0.0] * len(sample_ids),
            }
        )
        print(f"longitx init: discovered {len(sample_ids)} sample(s) from {mp}", file=sys.stderr)
    elif args.from_dir:
        dpath = Path(args.from_dir)
        if not dpath.is_dir():
            raise FileNotFoundError(f"Directory not found: {dpath}")
        if args.quant_format == "salmon":
            found = sorted(dpath.rglob("quant.sf"))
        elif args.quant_format == "kallisto":
            found = sorted(dpath.rglob("abundance.tsv"))
        else:
            found = sorted(list(dpath.rglob("quant.sf")) + list(dpath.rglob("abundance.tsv")))
        if not found:
            raise ValueError(f"No quant.sf or abundance.tsv files found under '{dpath}'")
        # Use parent directory name unless multiple files share the same parent dir
        parents = [p.parent for p in found]
        unique_parents = len(set(parents)) == len(found)
        sids = []
        seen: set[str] = set()
        for p in found:
            base = p.parent.name if unique_parents else p.stem
            sid = base
            k = 2
            while sid in seen:
                sid = f"{base}_{k}"
                k += 1
            seen.add(sid)
            sids.append(sid)
        try:
            rel_paths = [str(p.resolve().relative_to(out_path.resolve().parent)) for p in found]
        except ValueError:
            rel_paths = [str(p.resolve()) for p in found]
        sheet = pd.DataFrame(
            {
                "sample_id": sids,
                "quant_file": rel_paths,
                "subject_id": sids,
                "group": ["FILL_GROUP"] * len(found),
                "time": [0.0] * len(found),
            }
        )
        print(f"longitx init: discovered {len(found)} quantification file(s) under {dpath}", file=sys.stderr)
    else:
        sheet = pd.DataFrame(
            {
                "sample_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
                "subject_id": ["subj_1", "subj_1", "subj_1", "subj_2", "subj_2", "subj_2"],
                "group": ["ctrl", "ctrl", "ctrl", "treated", "treated", "treated"],
                "time": [0.0, 6.0, 12.0, 0.0, 6.0, 12.0],
                "covariate_1": [0.0, 0.5, 1.0, 0.1, 0.6, 1.1],
            }
        )
        print("longitx init: wrote blank template sample sheet", file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_path, sep="\t" if out_path.suffix.lower() in (".tsv", ".txt") else ",", index=False)
    print(f"longitx init: saved {out_path}", file=sys.stderr)

    if args.with_config is not None:
        cfg_path = Path(args.with_config)
        _guard_overwrite(cfg_path, bool(args.force))
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_text = _STARTER_TOML.replace('samples = "samples.csv"', f'samples = "{out_path}"')
        if args.from_matrix:
            cfg_text = cfg_text.replace('# matrix = "tpm.tsv"', f'matrix = "{args.from_matrix}"')
        cfg_path.write_text(cfg_text, encoding="utf-8")
        print(f"longitx init: saved {cfg_path}", file=sys.stderr)
    return 0


def run_check(args: argparse.Namespace) -> int:
    cfg = vars(args)
    errors: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {}

    time_col = str(args.time_col)
    group_col = str(args.group_col)
    subject_col = str(args.subject_col)

    # Validate metadata first so we can give crisp diagnostic output
    obs: pd.DataFrame | None = None
    n_genes: int | None = None
    if args.adata:
        import anndata as ad

        adata = ad.read_h5ad(args.adata)
        obs = adata.obs.copy()
        n_genes = int(adata.n_vars)
        if args.merge_covariates:
            from ..io import merge_covariates

            obs = merge_covariates(
                obs,
                args.merge_covariates,
                sample_col=args.sample_col,
                subject_col=subject_col,
                time_col=time_col,
            )
    else:
        obs = load_obs_and_optional_covariates(cfg)
        if args.matrix:
            mp = Path(args.matrix)
            if not mp.exists():
                errors.append(f"Matrix file not found: {mp}")
            else:
                mat_df = pd.read_csv(mp, sep=_detect_sep(mp))
                expr_df, _ = split_matrix_annotations(
                    mat_df,
                    gene_id_col=args.gene_id_col,
                    extra_ann_cols=split_csv(args.annotation_cols),
                    samples_in_rows=bool(args.samples_in_rows),
                )
                if args.samples_in_rows:
                    tpm_ids = [str(x) for x in expr_df.index]
                    n_genes = int(expr_df.shape[1])
                else:
                    tpm_ids = [str(x) for x in expr_df.columns]
                    n_genes = int(expr_df.shape[0])
                obs_ids = [str(x) for x in obs.index]
                missing = sorted(set(obs_ids) - set(tpm_ids))
                extra = sorted(set(tpm_ids) - set(obs_ids))
                report["sample_alignment"] = {
                    "obs_samples": len(obs_ids),
                    "matrix_samples": len(tpm_ids),
                    "missing_from_matrix": missing[:10],
                    "extra_in_matrix": extra[:10],
                }
                if missing or extra:
                    errors.append(
                        f"Sample ID mismatch: missing_from_matrix={missing[:5]}, extra_in_matrix={extra[:5]}"
                    )
                expr_num = expr_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                finite_vals = expr_num[np.isfinite(expr_num)]
                if finite_vals.size > 0:
                    if bool(np.any(finite_vals < 0.0)):
                        warnings.append(
                            "Matrix contains negative values; verify input is non-negative expression (not logFC/z-scores)."
                        )
                    max_val = float(np.max(finite_vals))
                    if max_val < 30.0 and str(getattr(args, "transform", "log2")) == "log2":
                        warnings.append(
                            f"Matrix max value is {max_val:.2f} (< 30) with transform='log2'; "
                            "if data are already log2-transformed, pass --transform none."
                        )
                    if str(getattr(args, "normalize", "none")) == "none" and not bool(np.any(finite_vals < 0.0)):
                        sum_axis = 1 if args.samples_in_rows else 0
                        s_sums = np.nansum(np.maximum(expr_num, 0.0), axis=sum_axis)
                        pos_sums = s_sums[np.isfinite(s_sums) & (s_sums > 0.0)]
                        if pos_sums.size >= 2 and float(np.max(pos_sums) / np.min(pos_sums)) > 1.5:
                            ratio = float(np.max(pos_sums) / np.min(pos_sums))
                            warnings.append(
                                f"Sample library sums vary by {ratio:.2f}x (>1.5x) with normalize='none'; "
                                "consider --normalize median_of_ratios or --normalize tmm."
                            )
        elif args.quant_col in obs.columns:
            sheet_dir = Path(args.samples).resolve().parent
            missing_files = []
            for sid, raw_p in obs[args.quant_col].items():
                p = Path(str(raw_p).strip())
                rp = p if p.is_absolute() else (sheet_dir / p if (sheet_dir / p).exists() else Path.cwd() / p)
                if not rp.exists():
                    missing_files.append(f"{sid}:{rp}")
            if missing_files:
                errors.append(f"Missing quant file(s): {missing_files[:5]}")

    assert obs is not None
    report["n_samples"] = int(len(obs))
    if n_genes is not None:
        report["n_genes"] = int(n_genes)

    missing_cols = [c for c in (subject_col, group_col, time_col) if c not in obs.columns]
    if missing_cols:
        errors.append(f"Missing required metadata column(s): {missing_cols}")
    else:
        t_vals = pd.to_numeric(obs[time_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(t_vals)):
            errors.append(f"Non-numeric or missing values in '{time_col}'")
        g_vals = obs[group_col].astype(str)
        s_vals = obs[subject_col].astype(str)
        groups = sorted(g_vals.unique().tolist())
        if len(groups) < 1:
            errors.append(f"Need >= 1 group in '{group_col}', found {groups}")
        is_single = len(groups) == 1

        # Check multi-group subjects
        subj_groups = obs.groupby(s_vals)[group_col].apply(lambda s: sorted(s.astype(str).unique().tolist()))
        multi = {k: v for k, v in subj_groups.items() if len(v) > 1}
        if multi:
            errors.append(f"Subject(s) belong to multiple groups: {dict(list(multi.items())[:5])}")

        spg = {g: int(s_vals[g_vals == g].nunique()) for g in groups}
        min_n = min(spg.values()) if spg else 0
        max_n = max(spg.values()) if spg else 0
        if int(s_vals.nunique()) == len(obs) and len(obs) > 0:
            warnings.append(
                "Each subject has only 1 observation (no repeated measures per subject); "
                "verify subject_id column."
            )
        if is_single:
            mode = "single_group_time_course"
            if max_n == 1:
                warnings.append("Single-group unreplicated time course: exploratory fixed-effects only.")
        elif max_n == 1:
            mode = "exploratory_fixed_effects_eb"
            warnings.append("Unreplicated 1v1 design: exploratory / hypothesis-generating only.")
        elif min_n == 1:
            mode = "small_n_eb_unbalanced"
            warnings.append("Unbalanced design with an n=1 group.")
        elif min_n < 3:
            mode = "small_n_eb"
            warnings.append("Small-N (n<3/group): EB moderation only, permutations skipped.")
        else:
            mode = "full_reml_eb"

        gtr = {}
        t_per_grp = {}
        for g in groups:
            tg = np.sort(np.unique(t_vals[(g_vals == g).to_numpy() & np.isfinite(t_vals)]))
            t_per_grp[g] = [float(x) for x in tg]
            if len(tg):
                gtr[g] = [float(tg[0]), float(tg[-1])]
        ov_lo = max(r[0] for r in gtr.values()) if gtr else 0.0
        ov_hi = min(r[1] for r in gtr.values()) if gtr else 0.0
        full_lo = min(r[0] for r in gtr.values()) if gtr else 0.0
        full_hi = max(r[1] for r in gtr.values()) if gtr else 0.0
        if ov_lo > full_lo + 1e-9 or ov_hi < full_hi - 1e-9:
            warnings.append(
                f"Asynchronous time ranges: overlap=[{ov_lo:g},{ov_hi:g}] vs full=[{full_lo:g},{full_hi:g}] "
                "(DTW defaults to overlap window)."
            )

        n_uniq_t = int(len(np.unique(t_vals[np.isfinite(t_vals)])))
        rec_df = min(3, max(1, n_uniq_t - 2)) if n_uniq_t >= 2 else 1

        req_covs_chk = [c for c in split_csv(args.covariates) if c in obs.columns]
        est_cov_p = 0
        for c in req_covs_chk:
            if pd.api.types.is_numeric_dtype(obs[c].dtype) and not pd.api.types.is_bool_dtype(obs[c].dtype):
                est_cov_p += 1
            else:
                est_cov_p += max(0, int(obs[c].astype(str).nunique()) - 1)
        est_p = max(1, len(groups)) * (1 + rec_df) + est_cov_p
        if len(obs) <= est_p:
            warnings.append(
                f"Rank deficiency risk: n_obs={len(obs)} <= estimated parameters p={est_p} "
                f"(at recommended df={rec_df}). Reduce df or covariates."
            )

        if len(groups) >= 2:
            ctrl_hint = find_control_group_hint(groups, groups[0])
            if ctrl_hint is not None:
                warnings.append(
                    f"Alphabetical default reference group is '{groups[0]}', but '{ctrl_hint}' looks like a control; "
                    f"consider --reference-group {ctrl_hint}."
                )

        # Duplicate (subject_id, time) observations
        if np.all(np.isfinite(t_vals)):
            st_df = pd.DataFrame({"s": s_vals.to_numpy(), "t": np.round(t_vals, 9)})
            dup_mask = st_df.duplicated(keep=False)
            n_dups = int(dup_mask.sum())
            if n_dups > 0:
                warnings.append(
                    f"Detected {n_dups} row(s) with duplicate ({subject_col}, {time_col}) pairs "
                    "(verify technical replicates or subject_id labeling)."
                )

        report["groups"] = groups
        report["subjects_per_group"] = spg
        report["inference_mode"] = mode
        report["time_points_per_group"] = t_per_grp
        report["group_time_ranges"] = gtr
        report["overlap_time_range"] = [float(ov_lo), float(ov_hi)]
        report["full_time_range"] = [float(full_lo), float(full_hi)]
        report["n_unique_timepoints"] = n_uniq_t
        report["recommended_df"] = rec_df

    # Candidate covariates
    skip_cov = {time_col, group_col, subject_col, args.quant_col}
    num_covs = []
    cat_covs = []
    for col in obs.columns:
        if col in skip_cov:
            continue
        if pd.api.types.is_numeric_dtype(obs[col].dtype) and not pd.api.types.is_bool_dtype(obs[col].dtype):
            num_covs.append(str(col))
        else:
            cat_covs.append(str(col))
    report["candidate_numeric_covariates"] = num_covs
    report["candidate_categorical_covariates"] = cat_covs

    req_covs = split_csv(args.covariates)
    missing_covs = [c for c in req_covs if c not in obs.columns]
    if missing_covs:
        errors.append(f"Requested covariate(s) not found in metadata: {missing_covs}")
    for c in req_covs:
        if c in obs.columns and obs[c].isna().any():
            n_na = int(obs[c].isna().sum())
            warnings.append(f"Covariate '{c}' contains {n_na} missing (NaN) value(s).")
    for c in dict.fromkeys(req_covs + num_covs + cat_covs):
        if c not in obs.columns:
            continue
        col_s = obs[c]
        if c in num_covs:
            vals = pd.to_numeric(col_s, errors="coerce").to_numpy(dtype=np.float64)
            fv = vals[np.isfinite(vals)]
            is_const = fv.size <= 1 or float(np.std(fv)) <= 1e-12
        else:
            is_const = int(col_s.dropna().astype(str).nunique()) <= 1
        if is_const and c in req_covs:
            warnings.append(f"Requested covariate '{c}' is constant (zero variance) and will be collinear/redundant.")
        elif is_const:
            warnings.append(f"Candidate covariate '{c}' is constant (zero variance).")

    report["errors"] = errors
    report["warnings"] = warnings
    report["valid"] = len(errors) == 0

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if report["valid"] else "FAILED"
        print(f"longitx check: {status}")
        print(f"  Samples: {report['n_samples']}" + (f" | Genes: {report['n_genes']}" if n_genes is not None else ""))
        if "subjects_per_group" in report:
            print(f"  Subjects/group: {report['subjects_per_group']}  ->  mode={report['inference_mode']}")
            print(f"  Timepoints: {report['n_unique_timepoints']} unique | recommended df={report['recommended_df']}")
            print(f"  Overlap window: {report['overlap_time_range']} (full: {report['full_time_range']})")
        if num_covs or cat_covs:
            print(f"  Candidate covariates: numeric={num_covs} categorical={cat_covs}")
        for w in warnings:
            print(f"  WARNING: {w}")
        for e in errors:
            print(f"  ERROR: {e}")

    return 0 if report["valid"] else 1


def run_prepare(args: argparse.Namespace) -> int:
    adata = load_input_adata(vars(args))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    norm = adata.uns.get("longitx", {}).get("normalization", "none")
    print(
        f"longitx prepare: wrote {out_path} ({adata.n_obs} samples x {adata.n_vars} genes, "
        f"normalize={norm}, obs_cols={list(adata.obs.columns)})",
        file=sys.stderr,
    )
    return 0


def run_tx2gene(args: argparse.Namespace) -> int:
    from ..io import (
        extract_tx2gene_from_fasta,
        extract_tx2gene_from_gff3,
        extract_tx2gene_from_gtf,
        write_gmt_from_gene_info,
    )

    if args.fasta:
        tx_df, gi_df = extract_tx2gene_from_fasta(args.fasta, strip_version=bool(args.strip_version))
        src = args.fasta
    elif args.gff3:
        tx_df, gi_df = extract_tx2gene_from_gff3(
            args.gff3,
            preset=str(args.preset),
            expand_notes=not bool(args.no_expand_notes),
            expand_dbxref=not bool(args.no_expand_dbxref),
            extra_attrs=split_csv(args.extra_attrs) or None,
            strip_version=bool(args.strip_version),
        )
        src = args.gff3
    else:
        tx_df, gi_df = extract_tx2gene_from_gtf(args.gtf, strip_version=bool(args.strip_version))
        src = args.gtf

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tx_df.to_csv(out_path, sep="\t", index=False)
    msg = f"longitx tx2gene: parsed {len(tx_df)} transcript(s) / {len(gi_df)} gene(s) from {src} -> {out_path}"
    if args.gene_info:
        gi_path = Path(args.gene_info)
        gi_path.parent.mkdir(parents=True, exist_ok=True)
        gi_df.to_csv(gi_path, sep="\t", index=False)
        msg += f" + {gi_path} (cols={list(gi_df.columns)})"
    print(msg, file=sys.stderr)

    if args.gmt_out:
        gmt_dir = Path(args.gmt_out)
        gmt_dir.mkdir(parents=True, exist_ok=True)
        wrote_any = []
        for col in split_csv(args.gmt_cols):
            if col not in gi_df.columns:
                continue
            dest = gmt_dir / f"{col}.gmt"
            n_sets = write_gmt_from_gene_info(gi_df, col, dest, min_size=int(args.gmt_min_size))
            if n_sets > 0:
                wrote_any.append(f"{dest.name}({n_sets})")
        if wrote_any:
            print(f"longitx tx2gene: wrote GMT files in {gmt_dir}: {', '.join(wrote_any)}", file=sys.stderr)
    return 0
