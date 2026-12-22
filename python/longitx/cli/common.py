"""Shared CLI helpers for config parsing, input ingestion, and result loading."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

import anndata as ad
import pandas as pd

from ..io import (
    _detect_sep,
    attach_gene_info,
    from_length_scaled_tpm,
    merge_covariates,
    read_kallisto_quant,
    read_sample_sheet,
    read_salmon_quant,
)
from ..results import LongitxResult
from . import COMMON_ANNOTATION_COLS


def split_csv(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [part.strip() for part in str(value).split(",") if part.strip()]


def load_toml_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "rb") as fh:
        data = tomllib.load(fh)
    # Flatten optional top-level sections while preserving explicit keys
    flat: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                flat[sk.replace("-", "_")] = sv
        else:
            flat[k.replace("-", "_")] = v
    return flat


def resolve_bundle_format(fmt: str) -> str:
    if fmt == "auto":
        if importlib.util.find_spec("pyarrow") is not None:
            return "parquet"
        print("longitx: pyarrow not installed; falling back to TSV bundle format", file=sys.stderr)
        return "tsv"
    if fmt == "parquet" and importlib.util.find_spec("pyarrow") is None:
        raise ValueError(
            "Requested --format parquet but 'pyarrow' is not installed. "
            "Install longitx[parquet] or use --format tsv."
        )
    return fmt


def _infer_quant_format(paths: list[Path], requested: str) -> str:
    if requested != "auto":
        return requested
    for p in paths:
        name = p.name.lower()
        if name.endswith("quant.sf"):
            return "salmon"
        if name.endswith("abundance.tsv"):
            return "kallisto"
    if paths:
        hdr = pd.read_csv(paths[0], sep="\t", nrows=0).columns
        if "Name" in hdr and "TPM" in hdr:
            return "salmon"
        if "target_id" in hdr and "tpm" in hdr:
            return "kallisto"
    raise ValueError(
        "Could not auto-detect quantification format (expected Salmon quant.sf or "
        "kallisto abundance.tsv). Pass --quant-format salmon|kallisto explicitly."
    )


def _resolve_quant_path(raw: str, sheet_dir: Path) -> Path:
    p = Path(str(raw).strip())
    if p.is_absolute():
        return p
    cand = sheet_dir / p
    if cand.exists():
        return cand
    return Path.cwd() / p


def _load_tx2gene(
    path: str | Path,
) -> tuple[dict[str, str], pd.DataFrame | None]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"tx2gene file not found: {p}")
    df = pd.read_csv(p, sep=_detect_sep(p))
    if df.shape[1] < 2:
        raise ValueError(f"tx2gene file '{p}' must have at least 2 columns (transcript, gene)")
    tx_col = str(df.columns[0])
    gene_col = str(df.columns[1])
    tx_map = dict(zip(df[tx_col].astype(str), df[gene_col].astype(str)))
    extra_cols = [str(c) for c in df.columns[2:] if not str(c).startswith("ltx_")]
    var_extra = None
    if extra_cols:
        var_extra = (
            df[[gene_col] + extra_cols]
            .copy()
            .assign(**{gene_col: lambda d: d[gene_col].astype(str)})
            .drop_duplicates(subset=[gene_col], keep="first")
            .set_index(gene_col)
        )
    return tx_map, var_extra


def load_obs_and_optional_covariates(cfg: dict[str, Any]) -> pd.DataFrame:
    samples_path = cfg.get("samples")
    if not samples_path:
        raise ValueError("Missing --samples (or provide --adata)")
    obs = read_sample_sheet(
        samples_path,
        sample_col=cfg.get("sample_col"),
        time_col=str(cfg.get("time_col", "time")),
        group_col=str(cfg.get("group_col", "group")),
        subject_col=str(cfg.get("subject_col", "subject_id")),
        allow_missing_group=bool(cfg.get("single_group", False)),
    )
    merge_cov = cfg.get("merge_covariates")
    if merge_cov:
        obs = merge_covariates(
            obs,
            merge_cov,
            sample_col=cfg.get("sample_col"),
            subject_col=str(cfg.get("subject_col", "subject_id")),
            time_col=str(cfg.get("time_col", "time")),
        )
    return obs


def split_matrix_annotations(
    mat_df: pd.DataFrame,
    *,
    gene_id_col: str | None = None,
    extra_ann_cols: list[str] | None = None,
    samples_in_rows: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Separate non-expression annotation columns from a merged matrix DataFrame."""
    df = mat_df.copy()
    if samples_in_rows:
        id_col = str(df.columns[0])
        df = df.set_index(id_col)
        df.index = df.index.astype(str)
        return df, None

    if gene_id_col is not None:
        if gene_id_col not in df.columns:
            raise ValueError(
                f"gene_id_col '{gene_id_col}' not found in matrix columns: {list(df.columns[:12])}"
            )
        id_col = gene_id_col
    else:
        id_col = str(df.columns[0])
    df = df.set_index(id_col)
    df.index = df.index.astype(str)

    ann_set = set(COMMON_ANNOTATION_COLS) | set(extra_ann_cols or [])
    ann_cols = [c for c in df.columns if str(c) in ann_set]
    var_df = df[ann_cols].copy() if ann_cols else None
    expr_df = df.drop(columns=ann_cols, errors="ignore")
    return expr_df, var_df


def load_input_adata(cfg: dict[str, Any]) -> ad.AnnData:
    """Load an AnnData from ``--adata``, ``--matrix + --samples``, or quant files in ``--samples``."""
    time_col = str(cfg.get("time_col", "time"))
    group_col = str(cfg.get("group_col", "group"))
    subject_col = str(cfg.get("subject_col", "subject_id"))
    prior = float(cfg.get("prior", 1.0))
    transform = str(cfg.get("transform", "log2"))
    normalize = str(cfg.get("normalize", "none"))
    seed = int(cfg.get("seed", 42))

    adata_path = cfg.get("adata")
    if adata_path:
        p = Path(adata_path)
        if not p.exists():
            raise FileNotFoundError(f"AnnData file not found: {p}")
        adata = ad.read_h5ad(p)
        if cfg.get("merge_covariates"):
            adata.obs = merge_covariates(
                adata.obs,
                cfg["merge_covariates"],
                sample_col=cfg.get("sample_col"),
                subject_col=subject_col,
                time_col=time_col,
            )
        if cfg.get("gene_info"):
            attach_gene_info(adata, cfg["gene_info"], gene_id_col=cfg.get("gene_id_col"))
        return adata

    obs = load_obs_and_optional_covariates(cfg)
    matrix_path = cfg.get("matrix")
    if matrix_path:
        mp = Path(matrix_path)
        if not mp.exists():
            raise FileNotFoundError(f"Expression matrix not found: {mp}")
        mat_df = pd.read_csv(mp, sep=_detect_sep(mp))
        expr_df, var_df = split_matrix_annotations(
            mat_df,
            gene_id_col=cfg.get("gene_id_col"),
            extra_ann_cols=split_csv(cfg.get("annotation_cols")),
            samples_in_rows=bool(cfg.get("samples_in_rows", False)),
        )
        adata = from_length_scaled_tpm(
            expr_df,
            obs,
            var=var_df,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            prior=prior,
            transform=transform,
            normalize=normalize,
            samples_in_rows=bool(cfg.get("samples_in_rows", False)),
            rng_seed=seed,
        )
        if cfg.get("gene_info"):
            attach_gene_info(adata, cfg["gene_info"], gene_id_col=cfg.get("gene_id_col"))
        return adata

    quant_col = str(cfg.get("quant_col", "quant_file"))
    if quant_col not in obs.columns:
        raise ValueError(
            f"Provide --adata, --matrix, or include a '{quant_col}' column in --samples "
            f"(available columns: {list(obs.columns)})"
        )
    sheet_dir = Path(cfg["samples"]).resolve().parent
    q_paths: dict[str, Path] = {}
    for sid, raw_p in obs[quant_col].items():
        if pd.isna(raw_p) or not str(raw_p).strip():
            raise ValueError(f"Empty '{quant_col}' path for sample '{sid}'")
        rp = _resolve_quant_path(str(raw_p), sheet_dir)
        if not rp.exists():
            raise FileNotFoundError(f"Quantification file not found for sample '{sid}': {rp}")
        q_paths[str(sid)] = rp

    q_fmt = _infer_quant_format(list(q_paths.values()), str(cfg.get("quant_format", "auto")))
    obs_clean = obs.drop(columns=[quant_col])
    tx_map = None
    var_extra = None
    if cfg.get("tx2gene"):
        tx_map, var_extra = _load_tx2gene(cfg["tx2gene"])

    if q_fmt == "salmon":
        adata = read_salmon_quant(
            q_paths,
            obs_clean,
            tx2gene=tx_map,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            prior=prior,
            transform=transform,
            normalize=normalize,
            rng_seed=seed,
        )
    else:
        adata = read_kallisto_quant(
            q_paths,
            obs_clean,
            tx2gene=tx_map,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            prior=prior,
            transform=transform,
            normalize=normalize,
            rng_seed=seed,
        )

    if var_extra is not None:
        aligned = var_extra.reindex(pd.Index([str(g) for g in adata.var_names], dtype=str))
        for col in aligned.columns:
            adata.var[col] = aligned[col].to_numpy()
    if cfg.get("gene_info"):
        attach_gene_info(adata, cfg["gene_info"], gene_id_col=cfg.get("gene_id_col"))
    return adata


_CONTROL_KEYWORDS = frozenset(
    {
        "wt",
        "wildtype",
        "wild_type",
        "ctrl",
        "control",
        "vehicle",
        "untreated",
        "ref",
        "reference",
        "mock",
        "baseline",
    }
)


def _is_control_label(label: str) -> bool:
    low = str(label).strip().lower()
    return low in _CONTROL_KEYWORDS or low.startswith(("wt", "ctrl", "control"))


def find_control_group_hint(groups: Sequence[str], current_ref: str) -> str | None:
    """Return a likely control group if ``current_ref`` does not look like one."""
    if _is_control_label(current_ref):
        return None
    for g in groups:
        gs = str(g)
        if gs != str(current_ref) and _is_control_label(gs):
            return gs
    return None


def parse_gmt_specs(
    raw: str | Sequence[str] | None,
    default_key: str = "default",
) -> list[tuple[str, Path]]:
    """Parse single, comma-separated, or repeated ``--gmt`` values into ``[(key, Path), ...]``."""
    if raw is None:
        return []
    items: list[str] = []
    if isinstance(raw, str):
        items.extend(split_csv(raw))
    else:
        for entry in raw:
            items.extend(split_csv(str(entry)))
    if not items:
        return []
    if len(items) == 1:
        return [(str(default_key), Path(items[0]))]
    out: list[tuple[str, Path]] = []
    used: set[str] = set()
    for item in items:
        p = Path(item)
        base = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem.strip()) or "gmt"
        key = base
        idx = 2
        while key in used:
            key = f"{base}_{idx}"
            idx += 1
        used.add(key)
        out.append((key, p))
    return out


def resolve_gene_ids(
    requested: Sequence[str],
    var_names: Sequence[str],
    var_df: pd.DataFrame | None = None,
) -> list[str]:
    """Resolve gene IDs or symbols/aliases onto canonical ``var_names``."""
    var_list = [str(g) for g in var_names]
    var_set = set(var_list)
    var_ci = {g.lower(): g for g in var_list}

    sym_exact: dict[str, str] = {}
    sym_ci: dict[str, str] = {}
    if var_df is not None and not var_df.empty:
        ann = var_df.copy()
        ann.index = ann.index.astype(str)
        ann = ann[~ann.index.duplicated(keep="first")].reindex(pd.Index(var_list, dtype=str))
        cand_cols = [
            c
            for c in ("symbol", "gene_name", "gene_symbol", "alias", "aliases", "Alias")
            if c in ann.columns
        ]
        for col in cand_cols:
            is_alias = col.lower() in ("alias", "aliases")
            for gid, val in zip(var_list, ann[col].to_numpy()):
                if pd.isna(val):
                    continue
                raw = str(val).strip()
                if not raw:
                    continue
                sym_exact.setdefault(raw, gid)
                sym_ci.setdefault(raw.lower(), gid)
                if is_alias or "," in raw or ";" in raw:
                    for part in raw.replace(";", ",").split(","):
                        tok = part.strip()
                        if tok:
                            sym_exact.setdefault(tok, gid)
                            sym_ci.setdefault(tok.lower(), gid)

    resolved: list[str] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for raw_tok in requested:
        tok = str(raw_tok).strip()
        if not tok:
            continue
        hit: str | None = None
        if tok in var_set:
            hit = tok
        elif tok.lower() in var_ci:
            hit = var_ci[tok.lower()]
        elif tok in sym_exact:
            hit = sym_exact[tok]
        elif tok.lower() in sym_ci:
            hit = sym_ci[tok.lower()]
        if hit is None:
            unresolved.append(tok)
        elif hit not in seen:
            seen.add(hit)
            resolved.append(hit)
    if unresolved:
        raise KeyError(
            f"Unresolved gene ID(s)/symbol(s): {unresolved[:10]}"
            + ("..." if len(unresolved) > 10 else "")
        )
    return resolved


def load_result(path: str | Path, *, load_expression: bool = True) -> LongitxResult:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Result path not found: {p}")
    if p.is_dir():
        if not (p / "manifest.json").exists():
            raise ValueError(f"Directory '{p}' does not look like a longitx bundle (missing manifest.json)")
        return LongitxResult.load_bundle(p, load_expression=load_expression)
    import anndata as ad

    adata = ad.read_h5ad(p)
    return LongitxResult.from_anndata(adata)
