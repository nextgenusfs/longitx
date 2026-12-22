"""Typed multi-contrast result layer and open-standard Parquet/TSV output bundle."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .schema import SCHEMA_VERSION, validate_adata

if TYPE_CHECKING:
    from .tl.de import DualContrastResult


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return cleaned or "contrast"


def _unique_safe_name(raw: str, used: set[str]) -> str:
    base = _sanitize_name(raw)
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _index_from_labels(
    series: pd.Series, target_labels: Sequence[str], kind: str
) -> NDArray[np.intp]:
    """Map a string or categorical Series to integer indices in ``target_labels``."""
    target_idx = pd.Index([str(x) for x in target_labels])
    if isinstance(series.dtype, pd.CategoricalDtype):
        cat_codes = series.cat.codes.to_numpy(dtype=np.intp)
        cat_map = target_idx.get_indexer(series.cat.categories.astype(str))
        if np.any(cat_codes < 0):
            raise ValueError(f"Missing (NaN) {kind} label found in bundle table")
        mapped = cat_map[cat_codes]
    else:
        mapped = target_idx.get_indexer(series.astype(str))
    if np.any(mapped < 0):
        raise ValueError(f"Unknown {kind} label encountered while loading bundle")
    return mapped.astype(np.intp, copy=False)


def _match_time_grid(
    t_vals: NDArray[np.float64], t_grid: NDArray[np.float64], *, tol: float = 1e-6
) -> NDArray[np.intp]:
    """Nearest-neighbor float matching onto sorted ``t_grid`` using ``np.searchsorted``."""
    if len(t_vals) == 0:
        return np.empty(0, dtype=np.intp)
    if len(t_grid) == 0:
        raise ValueError("Cannot match times against an empty time grid")
    pos = np.searchsorted(t_grid, t_vals, side="left")
    pos_right = np.clip(pos, 0, len(t_grid) - 1)
    pos_left = np.clip(pos - 1, 0, len(t_grid) - 1)
    dist_left = np.abs(t_vals - t_grid[pos_left])
    dist_right = np.abs(t_grid[pos_right] - t_vals)
    matched = np.where(dist_left <= dist_right, pos_left, pos_right)
    max_err = float(np.max(np.abs(t_vals - t_grid[matched])))
    if not np.isfinite(max_err) or max_err > tol:
        raise ValueError(
            f"Bundle time values do not align with eval_time_grid (max diff={max_err:.3e})"
        )
    return matched.astype(np.intp, copy=False)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.ndarray,)):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _require_parquet() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Parquet output requires pyarrow. Install with `pip install 'longitx[parquet]'` "
            "or pass `format='tsv'`."
        ) from exc


def _write_table(df: pd.DataFrame, path: Path, fmt: str, *, index: bool = True) -> None:
    if fmt == "parquet":
        _require_parquet()
        df.to_parquet(path, index=index, compression="zstd")
    elif fmt == "tsv":
        df.to_csv(path, sep="\t", index=index)
    else:
        raise ValueError(f"Unsupported bundle format '{fmt}'; expected 'parquet' or 'tsv'")


def _read_table(path: Path, fmt: str, *, index_col: int | str | None = None) -> pd.DataFrame:
    if fmt == "parquet":
        _require_parquet()
        return pd.read_parquet(path)
    if fmt == "tsv":
        # Preserve literal "null" regime and "none" direction labels across TSV round-trips.
        return pd.read_csv(
            path,
            sep="\t",
            index_col=index_col,
            keep_default_na=False,
            na_values=["", "NaN", "nan", "NA", "N/A", "#N/A", "#N/A N/A", "None"],
        )
    raise ValueError(f"Unsupported bundle format '{fmt}'; expected 'parquet' or 'tsv'")


@dataclass
class TrajectoryTensor:
    """Labeled 3D fitted trajectory container ``(n_genes, n_groups, n_time)``."""

    genes: tuple[str, ...]
    groups: tuple[str, ...]
    time_grid: NDArray[np.float64]
    means: NDArray[np.float64]
    se: NDArray[np.float64]
    diff_curve: NDArray[np.float64]
    diff_groups: tuple[str, str]
    dtw_path: NDArray[np.float64] | None = None
    _gene_idx: dict[str, int] = field(init=False, repr=False)
    _group_idx: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._gene_idx = {g: i for i, g in enumerate(self.genes)}
        self._group_idx = {g: i for i, g in enumerate(self.groups)}

    def sel(
        self,
        gene: str,
        group: str | None = None,
        *,
        baseline_center: bool = False,
        ci_mult: float = 1.96,
    ) -> pd.DataFrame:
        """Select fitted trajectory for a single gene (and optionally one group)."""
        if gene not in self._gene_idx:
            raise KeyError(f"Gene '{gene}' not found in TrajectoryTensor")
        gi = self._gene_idx[gene]
        if group is not None:
            if group not in self._group_idx:
                raise KeyError(f"Group '{group}' not found in {self.groups}")
            grp_indices = [self._group_idx[group]]
        else:
            grp_indices = list(range(len(self.groups)))

        rows = []
        for idx in grp_indices:
            gname = self.groups[idx]
            mu = self.means[gi, idx].copy()
            se = self.se[gi, idx]
            if baseline_center:
                mu = mu - mu[0]
            rows.append(
                pd.DataFrame(
                    {
                        "gene": gene,
                        "group": gname,
                        "time": self.time_grid,
                        "mean": mu,
                        "se": se,
                        "ci_lo": mu - ci_mult * se,
                        "ci_hi": mu + ci_mult * se,
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    def to_tidy(
        self,
        genes: Sequence[str] | None = None,
        *,
        contrast: str | None = None,
        baseline_center: bool = False,
        ci_mult: float = 1.96,
        include_ci: bool = True,
    ) -> pd.DataFrame:
        """Return vectorized tidy table ``(gene, group, time, mean, se[, ci_lo, ci_hi])``."""
        if genes is None:
            g_indices = np.arange(len(self.genes), dtype=int)
            g_cats = list(self.genes)
        else:
            req = [str(g) for g in genes]
            missing = [g for g in req if g not in self._gene_idx]
            if missing:
                raise KeyError(f"Genes not found in TrajectoryTensor: {missing[:10]}")
            g_indices = np.array([self._gene_idx[g] for g in req], dtype=int)
            g_cats = req

        n_g = len(g_indices)
        n_grp = len(self.groups)
        n_t = len(self.time_grid)
        if n_g == 0:
            cols = ["gene", "group", "time", "mean", "se"]
            if include_ci:
                cols.extend(["ci_lo", "ci_hi"])
            if contrast is not None:
                cols = ["contrast"] + cols
            return pd.DataFrame(columns=cols)

        mu = self.means[g_indices].copy()  # (n_g, n_grp, n_t)
        se = self.se[g_indices]
        if baseline_center:
            mu = mu - mu[:, :, :1]

        mean_flat = mu.ravel()
        se_flat = se.ravel()
        gene_codes = np.repeat(np.arange(n_g, dtype=np.int32), n_grp * n_t)
        group_codes = np.tile(np.repeat(np.arange(n_grp, dtype=np.int32), n_t), n_g)
        data: dict[str, Any] = {
            "gene": pd.Categorical.from_codes(gene_codes, categories=g_cats),
            "group": pd.Categorical.from_codes(group_codes, categories=list(self.groups)),
            "time": np.tile(self.time_grid, n_g * n_grp),
            "mean": mean_flat,
            "se": se_flat,
        }
        if include_ci:
            data["ci_lo"] = mean_flat - ci_mult * se_flat
            data["ci_hi"] = mean_flat + ci_mult * se_flat
        df = pd.DataFrame(data)
        if contrast is not None:
            c_str = str(contrast)
            c_cat = pd.Categorical.from_codes(
                np.zeros(len(df), dtype=np.int8), categories=[c_str]
            )
            df.insert(0, "contrast", c_cat)
        return df

    def to_diff_tidy(
        self,
        genes: Sequence[str] | None = None,
        *,
        contrast: str | None = None,
    ) -> pd.DataFrame:
        """Return tidy difference-curve table ``(gene, time, diff)``."""
        if genes is None:
            g_indices = np.arange(len(self.genes), dtype=int)
            g_cats = list(self.genes)
        else:
            req = [str(g) for g in genes]
            missing = [g for g in req if g not in self._gene_idx]
            if missing:
                raise KeyError(f"Genes not found in TrajectoryTensor: {missing[:10]}")
            g_indices = np.array([self._gene_idx[g] for g in req], dtype=int)
            g_cats = req

        n_g = len(g_indices)
        n_t = len(self.time_grid)
        gene_codes = np.repeat(np.arange(n_g, dtype=np.int32), n_t)
        df = pd.DataFrame(
            {
                "gene": pd.Categorical.from_codes(gene_codes, categories=g_cats),
                "time": np.tile(self.time_grid, n_g),
                "diff": self.diff_curve[g_indices].ravel(),
            }
        )
        if contrast is not None:
            c_str = str(contrast)
            c_cat = pd.Categorical.from_codes(
                np.zeros(len(df), dtype=np.int8), categories=[c_str]
            )
            df.insert(0, "contrast", c_cat)
        return df

    def to_dtw_tidy(
        self,
        genes: Sequence[str] | None = None,
        *,
        contrast: str | None = None,
    ) -> pd.DataFrame:
        """Return tidy DTW lag-profile table ``(gene, time, lag)``."""
        cols = ["gene", "time", "lag"]
        if contrast is not None:
            cols = ["contrast"] + cols
        if self.dtw_path is None:
            return pd.DataFrame(columns=cols)
        if genes is None:
            g_indices = np.arange(len(self.genes), dtype=int)
            g_cats = list(self.genes)
        else:
            req = [str(g) for g in genes]
            missing = [g for g in req if g not in self._gene_idx]
            if missing:
                raise KeyError(f"Genes not found in TrajectoryTensor: {missing[:10]}")
            g_indices = np.array([self._gene_idx[g] for g in req], dtype=int)
            g_cats = req

        n_g = len(g_indices)
        n_t = len(self.time_grid)
        gene_codes = np.repeat(np.arange(n_g, dtype=np.int32), n_t)
        df = pd.DataFrame(
            {
                "gene": pd.Categorical.from_codes(gene_codes, categories=g_cats),
                "time": np.tile(self.time_grid, n_g),
                "lag": self.dtw_path[g_indices].ravel(),
            }
        )
        if contrast is not None:
            c_str = str(contrast)
            c_cat = pd.Categorical.from_codes(
                np.zeros(len(df), dtype=np.int8), categories=[c_str]
            )
            df.insert(0, "contrast", c_cat)
        return df

    def to_xarray(self) -> Any:
        """Convert fitted trajectories to an ``xarray.Dataset`` (optional dependency)."""
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "xarray is not installed. Install with `pip install xarray`."
            ) from exc

        data_vars: dict[str, Any] = {
            "mean": (("gene", "group", "time"), self.means),
            "se": (("gene", "group", "time"), self.se),
            "diff": (("gene", "time"), self.diff_curve),
        }
        if self.dtw_path is not None:
            data_vars["dtw_lag"] = (("gene", "time"), self.dtw_path)
        return xr.Dataset(
            data_vars,
            coords={
                "gene": list(self.genes),
                "group": list(self.groups),
                "time": self.time_grid,
            },
            attrs={"diff_group_a": self.diff_groups[0], "diff_group_b": self.diff_groups[1]},
        )


@dataclass
class ContrastResult:
    """Single fitted longitudinal contrast (DE stats + 3D trajectories + pathways + meta)."""

    name: str
    stats: pd.DataFrame
    trajectories: TrajectoryTensor
    spline_coefs: NDArray[np.float64] | None = None
    pathways: dict[str, pd.DataFrame] = field(default_factory=dict)
    pathway_gene_sets: dict[str, list[str]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_anndata(cls, adata: ad.AnnData, name: str = "total") -> ContrastResult:
        """Extract a ``ContrastResult`` from a fitted ``AnnData``."""
        meta0 = adata.uns.get("longitx", {})
        validate_adata(
            adata,
            time_col=str(meta0.get("time_col", "time")),
            group_col=str(meta0.get("group_col", "group")),
            subject_col=str(meta0.get("subject_col", "subject_id")),
            require_results=True,
            strict_contiguous=False,
        )
        meta = dict(adata.uns["longitx"])
        genes = tuple(str(g) for g in adata.var_names)
        groups = tuple(str(g) for g in meta["groups"])
        t_grid = np.asarray(meta["eval_time_grid"], dtype=np.float64).copy()
        n_genes = len(genes)
        n_grp = len(groups)
        n_t = len(t_grid)

        gm = np.asarray(adata.varm["ltx_group_means"], dtype=np.float64)
        means = gm.reshape(n_genes, n_grp, n_t).copy()
        if "ltx_group_se" in adata.varm:
            gse = np.asarray(adata.varm["ltx_group_se"], dtype=np.float64)
            se = gse.reshape(n_genes, n_grp, n_t).copy()
        else:
            se = np.full_like(means, np.nan)

        diff_curve = np.asarray(adata.varm["ltx_diff_curve"], dtype=np.float64).copy()
        ga = str(meta.get("dtw_group_a", meta.get("diff_group_a", groups[0])))
        gb_default = groups[1] if len(groups) > 1 else groups[0]
        gb = str(meta.get("dtw_group_b", meta.get("diff_group_b", gb_default)))
        dtw_path = (
            np.asarray(adata.varm["ltx_dtw_path"], dtype=np.float64).copy()
            if "ltx_dtw_path" in adata.varm
            else None
        )
        spline_coefs = (
            np.asarray(adata.varm["ltx_spline_coefs"], dtype=np.float64).copy()
            if "ltx_spline_coefs" in adata.varm
            else None
        )

        ltx_cols = [c for c in adata.var.columns if c.startswith("ltx_")]
        stats_df = adata.var[ltx_cols].copy()
        stats_df.index = pd.Index(genes, name="gene")

        traj = TrajectoryTensor(
            genes=genes,
            groups=groups,
            time_grid=t_grid,
            means=means,
            se=se,
            diff_curve=diff_curve,
            diff_groups=(ga, gb),
            dtw_path=dtw_path,
        )
        clean_meta = {k: v for k, v in meta.items() if k != "pathway_enrichment"}
        return cls(
            name=str(name),
            stats=stats_df,
            trajectories=traj,
            spline_coefs=spline_coefs,
            pathways={},
            meta=clean_meta,
        )


def _shallow_anndata_view(adata: ad.AnnData) -> ad.AnnData:
    """Create a shallow ``AnnData`` sharing ``.X`` and ``.layers`` with zero matrix copy."""
    keep_var_cols = [c for c in ("ltx_tpm_scale", "ltx_gene_length") if c in adata.var.columns]
    shallow = ad.AnnData(
        X=adata.X,
        obs=adata.obs.copy(),
        var=adata.var[keep_var_cols].copy(),
        uns={"longitx": dict(adata.uns.get("longitx", {}))},
    )
    # Share layers dictionary references without cloning dense arrays.
    for key in adata.layers.keys():
        shallow.layers[key] = adata.layers[key]
    return shallow


class LongitxResult:
    """Lightweight multi-contrast result facade wrapping one shared ``AnnData``."""

    def __init__(
        self,
        *,
        adata: ad.AnnData | None,
        obs: pd.DataFrame,
        contrasts: Mapping[str, ContrastResult],
        comparisons: Mapping[str, pd.DataFrame] | None = None,
        var_annotations: pd.DataFrame | None = None,
    ) -> None:
        self.adata = adata
        self.obs = obs
        self.contrasts: dict[str, ContrastResult] = dict(contrasts)
        self.comparisons: dict[str, pd.DataFrame] = dict(comparisons or {})
        self.var_annotations: pd.DataFrame | None = (
            var_annotations.copy() if var_annotations is not None and not var_annotations.empty else None
        )

    def __repr__(self) -> str:
        c_names = list(self.contrasts.keys())
        n_genes = len(next(iter(self.contrasts.values())).stats) if self.contrasts else 0
        has_expr = self.adata is not None
        return (
            f"LongitxResult(n_genes={n_genes}, n_obs={len(self.obs)}, "
            f"contrasts={c_names}, has_expression={has_expr})"
        )

    def _default_contrast_name(self, contrast: str | None = None) -> str:
        if contrast is not None:
            if contrast not in self.contrasts:
                raise KeyError(
                    f"Contrast '{contrast}' not found; available: {list(self.contrasts.keys())}"
                )
            return contrast
        if not self.contrasts:
            raise ValueError("LongitxResult contains no contrasts")
        return next(iter(self.contrasts.keys()))

    @staticmethod
    def _extract_var_annotations(adata: ad.AnnData) -> pd.DataFrame | None:
        ann_cols = [c for c in adata.var.columns if not str(c).startswith("ltx_")]
        if not ann_cols:
            return None
        df = adata.var[ann_cols].copy()
        df.index = pd.Index([str(g) for g in adata.var_names], name="gene")
        return df

    @classmethod
    def from_anndata(cls, adata: ad.AnnData, name: str = "total") -> LongitxResult:
        """Wrap an already-fitted ``AnnData`` without copying ``.X`` or ``.layers``."""
        cr = ContrastResult.from_anndata(adata, name=name)
        return cls(
            adata=adata,
            obs=adata.obs.copy(),
            contrasts={name: cr},
            var_annotations=cls._extract_var_annotations(adata),
        )

    @classmethod
    def from_dual_contrast(
        cls,
        dual: DualContrastResult,
        *,
        total_name: str = "total",
        adjusted_name: str = "adjusted",
        qval_thresh: float = 0.05,
    ) -> LongitxResult:
        """Build a ``LongitxResult`` from a ``DualContrastResult`` sharing one ``AnnData``."""
        c_tot = ContrastResult.from_anndata(dual.total, name=total_name)
        c_adj = ContrastResult.from_anndata(dual.adjusted, name=adjusted_name)
        res = cls(
            adata=dual.total,
            obs=dual.total.obs.copy(),
            contrasts={total_name: c_tot, adjusted_name: c_adj},
            var_annotations=cls._extract_var_annotations(dual.total),
        )
        res.compare(total_name, adjusted_name, qval_thresh=qval_thresh)
        return res

    def add_contrast(
        self,
        name: str,
        *,
        decompose: bool = True,
        dtw_window: int | None = None,
        qval_thresh: float = 0.05,
        phase_thresh: float | None = None,
        amplitude_thresh: float = 0.25,
        eval_domain: str = "overlap",
        **fit_kwargs: Any,
    ) -> ContrastResult:
        """Fit and register a new contrast sharing ``self.adata.X`` (zero matrix duplication)."""
        if self.adata is None:
            raise ValueError("Cannot fit a new contrast without underlying expression adata")
        from .tl.de import fit_trajectories
        from .tl.shape import decompose_dynamics

        shallow = _shallow_anndata_view(self.adata)
        fit_kwargs.pop("copy", None)
        fit_trajectories(shallow, **fit_kwargs)
        if decompose and len(shallow.uns["longitx"].get("groups", [])) >= 2:
            cg = fit_kwargs.get("contrast_groups")
            ga = cg[0] if cg is not None else None
            gb = cg[1] if cg is not None else None
            decompose_dynamics(
                shallow,
                group_a=ga,
                group_b=gb,
                dtw_window=dtw_window,
                qval_thresh=qval_thresh,
                phase_thresh=phase_thresh,
                amplitude_thresh=amplitude_thresh,
                eval_domain=eval_domain,
            )
        cr = ContrastResult.from_anndata(shallow, name=name)
        self.contrasts[name] = cr
        return cr

    def decompose_contrast(
        self,
        contrast: str | None = None,
        *,
        group_a: str | None = None,
        group_b: str | None = None,
        dtw_window: int | None = None,
        qval_thresh: float = 0.05,
        phase_thresh: float | None = None,
        amplitude_thresh: float = 0.25,
        use_qval_gate: bool = True,
        eval_domain: str = "overlap",
    ) -> ContrastResult:
        """Re-run DTW shape decomposition directly on a contrast's ``TrajectoryTensor``.

        Works even on lightweight bundles where ``self.adata is None`` without refitting REML.
        """
        from .tl.shape import _decompose_from_means

        cname = self._default_contrast_name(contrast)
        cr = self.contrasts[cname]
        traj = cr.trajectories
        qvals = cr.stats["ltx_qval"].to_numpy(dtype=np.float64)
        ga = group_a if group_a is not None else traj.diff_groups[0]
        gb = group_b if group_b is not None else traj.diff_groups[1]

        dec = _decompose_from_means(
            traj.means,
            traj.time_grid,
            traj.groups,
            qvals,
            group_a=ga,
            group_b=gb,
            dtw_window=dtw_window,
            qval_thresh=qval_thresh,
            phase_thresh=phase_thresh,
            amplitude_thresh=amplitude_thresh,
            use_qval_gate=use_qval_gate,
            eval_domain=eval_domain,
            group_time_ranges=cr.meta.get("group_time_ranges"),
        )

        cr.stats["ltx_amplitude_shift"] = dec["amplitude_shift"]
        cr.stats["ltx_phase_lag"] = dec["phase_lag"]
        cr.stats["ltx_dtw_dist"] = dec["dtw_dist"]
        cr.stats["ltx_raw_abc"] = dec["raw_abc"]
        cr.stats["ltx_warp_reduction"] = dec["warp_reduction"]
        cr.stats["ltx_signed_amplitude"] = dec["signed_amplitude"]
        cr.stats["ltx_max_signed_log2fc"] = dec["max_signed_log2fc"]
        cr.stats["ltx_t_max_diff"] = dec["t_max_diff"]
        cr.stats["ltx_t_onset"] = dec["t_onset"]
        cr.stats["ltx_t_peak_a"] = dec["t_peak_a"]
        cr.stats["ltx_t_peak_b"] = dec["t_peak_b"]
        cr.stats["ltx_delta_peak_time"] = dec["delta_peak_time"]
        cr.stats["ltx_direction"] = pd.Series(dec["direction"], index=cr.stats.index, dtype="object")
        cr.stats["ltx_regime"] = pd.Series(dec["regimes"], index=cr.stats.index, dtype="object")

        traj.dtw_path = dec["lag_profile"]
        traj.diff_curve = dec["diff_curve"]
        traj.diff_groups = (dec["group_a"], dec["group_b"])

        cr.meta["dtw_window"] = dec["dtw_window"]
        cr.meta["dtw_group_a"] = dec["group_a"]
        cr.meta["dtw_group_b"] = dec["group_b"]
        cr.meta["phase_thresh"] = dec["phase_thresh"]
        cr.meta["amplitude_thresh"] = dec["amplitude_thresh"]
        cr.meta["dtw_eval_domain"] = dec["dtw_eval_domain"]
        if dec["dtw_overlap_range"] is not None:
            cr.meta["dtw_overlap_range"] = dec["dtw_overlap_range"]
        return cr

    def add_pathways(
        self,
        contrast: str,
        gene_sets: Mapping[str, Sequence[str]],
        *,
        key: str = "default",
        **pathway_kwargs: Any,
    ) -> pd.DataFrame:
        """Run pathway enrichment for ``contrast`` and store the table under ``pathways[key]``."""
        from .tl.pathway import pathway_enrichment

        cname = self._default_contrast_name(contrast)
        if self.adata is not None:
            tmp = self.to_anndata(cname, copy=False)
        else:
            if pathway_kwargs.get("use_vif") is True:
                raise ValueError(
                    "use_vif=True requires expression.h5ad; pass use_vif=False or load bundle with expression"
                )
            pathway_kwargs.setdefault("use_vif", False)
            cr = self.contrasts[cname]
            n_genes = len(cr.trajectories.genes)
            n_grp = len(cr.trajectories.groups)
            n_t = len(cr.trajectories.time_grid)
            obs_df = (
                self.obs.copy()
                if not self.obs.empty
                else pd.DataFrame(
                    {
                        str(cr.meta.get("time_col", "time")): [0.0, 1.0],
                        str(cr.meta.get("group_col", "group")): [
                            cr.trajectories.groups[0],
                            cr.trajectories.groups[-1],
                        ],
                        str(cr.meta.get("subject_col", "subject_id")): ["s0", "s1"],
                    },
                    index=pd.Index(["obs0", "obs1"], dtype=str),
                )
            )
            tmp = ad.AnnData(
                X=np.zeros((len(obs_df), n_genes), dtype=np.float64),
                obs=obs_df,
                var=cr.stats.copy(),
                uns={"longitx": dict(cr.meta)},
            )
            tmp.varm["ltx_group_means"] = np.ascontiguousarray(
                cr.trajectories.means.reshape(n_genes, n_grp * n_t), dtype=np.float64
            )
            tmp.varm["ltx_group_se"] = np.ascontiguousarray(
                cr.trajectories.se.reshape(n_genes, n_grp * n_t), dtype=np.float64
            )
            tmp.varm["ltx_diff_curve"] = np.ascontiguousarray(
                cr.trajectories.diff_curve, dtype=np.float64
            )
            tmp.varm["ltx_spline_coefs"] = (
                np.ascontiguousarray(cr.spline_coefs, dtype=np.float64)
                if cr.spline_coefs is not None
                else np.zeros((n_genes, 1), dtype=np.float64)
            )
            if cr.trajectories.dtw_path is not None:
                tmp.varm["ltx_dtw_path"] = np.ascontiguousarray(
                    cr.trajectories.dtw_path, dtype=np.float64
                )
        pw_df = pathway_enrichment(tmp, gene_sets, **pathway_kwargs)
        self.contrasts[cname].pathways[key] = pw_df.copy()
        gene_set_idx = self.contrasts[cname].trajectories._gene_idx
        for pw_name in pw_df["pathway"].astype(str).tolist():
            if pw_name in gene_sets:
                members = [str(g) for g in gene_sets[pw_name] if str(g) in gene_set_idx]
                if members:
                    self.contrasts[cname].pathway_gene_sets[pw_name] = list(dict.fromkeys(members))
        return pw_df

    def table(
        self,
        contrast: str | None = None,
        *,
        regime: str | Sequence[str] | None = None,
        status: str | Sequence[str] | None = None,
        max_qval: float | None = None,
        sort_by: str = "ltx_qval",
        ascending: bool = True,
        top_n: int | None = None,
        include_annotations: bool = True,
    ) -> pd.DataFrame:
        """Filter and sort per-gene statistics for a contrast in one line."""
        cname = self._default_contrast_name(contrast)
        df = self.contrasts[cname].stats.copy()
        if include_annotations and self.var_annotations is not None and not self.var_annotations.empty:
            priority = [
                "symbol", "gene_name", "gene_symbol", "alias", "aliases", "Alias",
                "biotype", "gene_biotype", "product", "description",
            ]
            ann_cols: list[str] = []
            seen_ac: set[str] = set()
            for col in priority + [str(c) for c in self.var_annotations.columns]:
                if (
                    col in self.var_annotations.columns
                    and col not in seen_ac
                    and col not in df.columns
                    and not str(col).startswith("ltx_")
                ):
                    seen_ac.add(col)
                    ann_cols.append(col)
            ann_aligned = self.var_annotations.copy()
            ann_aligned.index = ann_aligned.index.astype(str)
            ann_aligned = ann_aligned[~ann_aligned.index.duplicated(keep="first")]
            re_idx = pd.Index(df.index.astype(str), dtype=str)
            for pos, col in enumerate(ann_cols):
                df.insert(pos, col, ann_aligned[col].reindex(re_idx).to_numpy())

        if regime is not None and "ltx_regime" in df.columns:
            regs = [regime] if isinstance(regime, str) else list(regime)
            df = df[df["ltx_regime"].astype(str).isin(regs)]
        if status is not None and "ltx_status" in df.columns:
            sts = [status] if isinstance(status, str) else list(status)
            df = df[df["ltx_status"].astype(str).isin(sts)]
        if max_qval is not None and "ltx_qval" in df.columns:
            qv = df["ltx_qval"].to_numpy(dtype=np.float64)
            df = df[np.isfinite(qv) & (qv <= float(max_qval))]
        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=ascending, na_position="last")
        if top_n is not None:
            df = df.head(int(top_n))
        return df

    def compare(
        self,
        contrast_a: str,
        contrast_b: str,
        *,
        qval_thresh: float = 0.05,
    ) -> pd.DataFrame:
        """Compare any two registered contrasts gene-by-gene."""
        if contrast_a not in self.contrasts or contrast_b not in self.contrasts:
            raise KeyError(
                f"Contrasts ({contrast_a}, {contrast_b}) must be in {list(self.contrasts.keys())}"
            )
        ca = self.contrasts[contrast_a]
        cb = self.contrasts[contrast_b]
        sa = ca.stats
        sb = cb.stats.reindex(sa.index)

        stat_a = sa["ltx_de_stat"].to_numpy(dtype=np.float64)
        stat_b = sb["ltx_de_stat"].to_numpy(dtype=np.float64)
        q_a = sa["ltx_qval"].to_numpy(dtype=np.float64)
        q_b = sb["ltx_qval"].to_numpy(dtype=np.float64)

        sig_a = np.isfinite(q_a) & (q_a <= qval_thresh)
        sig_b = np.isfinite(q_b) & (q_b <= qval_thresh)

        is_cov_adj = (
            ca.meta.get("contrast_type") == "total"
            and cb.meta.get("contrast_type") == "covariate_adjusted"
        )
        lbl_a_only = "covariate_explained" if is_cov_adj else "only_in_a"
        lbl_b_only = "masked" if is_cov_adj else "only_in_b"

        dual_regime = np.full(len(sa), "null", dtype=object)
        dual_regime[sig_a & sig_b] = "persistent"
        dual_regime[sig_a & ~sig_b] = lbl_a_only
        dual_regime[~sig_a & sig_b] = lbl_b_only

        with np.errstate(divide="ignore", invalid="ignore"):
            attenuation = np.where(stat_a > 1e-12, 1.0 - stat_b / stat_a, np.nan)
        diff_a = np.asarray(ca.trajectories.diff_curve, dtype=np.float64)
        diff_b = np.asarray(cb.trajectories.diff_curve, dtype=np.float64)
        norm_a = np.linalg.norm(diff_a, axis=1)
        norm_b = np.linalg.norm(diff_b, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            effect_attenuation = np.where(norm_a > 1e-12, 1.0 - norm_b / norm_a, np.nan)

        cols: dict[str, Any] = {
            "a_stat": stat_a,
            "a_pval": sa["ltx_pval"].to_numpy(dtype=np.float64),
            "a_qval": q_a,
            "a_status": sa["ltx_status"].astype(str).to_numpy(),
            "b_stat": stat_b,
            "b_pval": sb["ltx_pval"].to_numpy(dtype=np.float64),
            "b_qval": q_b,
            "b_status": sb["ltx_status"].astype(str).to_numpy(),
            "stat_attenuation": attenuation,
            "effect_attenuation": effect_attenuation,
            "dual_regime": dual_regime,
        }
        if "ltx_amplitude_shift" in sa.columns and "ltx_amplitude_shift" in sb.columns:
            cols["delta_amplitude"] = (
                sb["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
                - sa["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
            )
        if "ltx_phase_lag" in sa.columns and "ltx_phase_lag" in sb.columns:
            cols["delta_phase_lag"] = (
                sb["ltx_phase_lag"].to_numpy(dtype=np.float64)
                - sa["ltx_phase_lag"].to_numpy(dtype=np.float64)
            )

        comp = pd.DataFrame(cols, index=sa.index)
        self.comparisons[f"{contrast_a}__vs__{contrast_b}"] = comp
        return comp

    def tidy_gene(
        self,
        genes: str | Sequence[str],
        *,
        contrasts: Sequence[str] | None = None,
        baseline_center: bool = False,
        ci_mult: float = 1.96,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return tidy ``(obs_long_df, fit_long_df)`` ready for seaborn/plotly/altair."""
        gene_list = [genes] if isinstance(genes, str) else [str(g) for g in genes]
        c_list = list(contrasts) if contrasts is not None else list(self.contrasts.keys())

        fit_parts = []
        for cn in c_list:
            fit_parts.append(
                self.contrasts[cn].trajectories.to_tidy(
                    gene_list,
                    contrast=cn,
                    baseline_center=baseline_center,
                    ci_mult=ci_mult,
                )
            )
        fit_df = pd.concat(fit_parts, ignore_index=True) if fit_parts else pd.DataFrame()

        if self.adata is None:
            return pd.DataFrame(), fit_df

        first_meta = self.contrasts[c_list[0]].meta if c_list else {}
        time_col = str(first_meta.get("time_col", "time"))
        group_col = str(first_meta.get("group_col", "group"))
        subject_col = str(first_meta.get("subject_col", "subject_id"))

        obs_base = self.adata.obs.copy()
        obs_base.index.name = "sample_id"
        obs_base = obs_base.reset_index()

        missing = [g for g in gene_list if g not in self.adata.var_names]
        if missing:
            raise KeyError(f"Genes not found in adata.var_names: {missing[:10]}")

        if not gene_list:
            return pd.DataFrame(), fit_df

        g_indices = [int(self.adata.var_names.get_loc(g)) for g in gene_list]
        sub = self.adata.X[:, g_indices]
        if hasattr(sub, "toarray"):
            sub = sub.toarray()
        expr_mat = np.asarray(sub, dtype=np.float64)

        if baseline_center:
            s_vals = obs_base[subject_col].astype(str).to_numpy()
            t_vals = obs_base[time_col].to_numpy(dtype=np.float64)
            base_row_idx = np.empty(len(obs_base), dtype=np.intp)
            for sid in pd.unique(s_vals):
                idxs = np.flatnonzero(s_vals == sid)
                base_row_idx[idxs] = idxs[int(np.argmin(t_vals[idxs]))]
            expr_mat = expr_mat - expr_mat[base_row_idx, :]

        n_obs = len(obs_base)
        n_g = len(gene_list)
        obs_df = obs_base.iloc[np.tile(np.arange(n_obs), n_g)].reset_index(drop=True)
        obs_df["gene"] = pd.Categorical.from_codes(
            np.repeat(np.arange(n_g, dtype=np.int32), n_obs),
            categories=gene_list,
        )
        obs_df["expr"] = expr_mat.T.ravel()
        # Standardize helper aliases if custom column names are used
        if "time" not in obs_df.columns and time_col in obs_df.columns:
            obs_df["time"] = obs_df[time_col]
        if "group" not in obs_df.columns and group_col in obs_df.columns:
            obs_df["group"] = obs_df[group_col]
        if "subject_id" not in obs_df.columns and subject_col in obs_df.columns:
            obs_df["subject_id"] = obs_df[subject_col]
        return obs_df, fit_df

    def to_anndata(self, contrast: str | None = None, *, copy: bool = False) -> ad.AnnData:
        """Project a named contrast back into a validated canonical ``AnnData``."""
        if self.adata is None:
            raise ValueError("Cannot convert to AnnData without underlying expression adata")
        cname = self._default_contrast_name(contrast)
        cr = self.contrasts[cname]
        out = self.adata.copy() if copy else _shallow_anndata_view(self.adata)

        # Attach stats columns aligned to out.var_names
        for col in cr.stats.columns:
            out.var[col] = cr.stats[col].reindex(out.var_names).to_numpy()

        n_genes = len(cr.trajectories.genes)
        n_grp = len(cr.trajectories.groups)
        n_t = len(cr.trajectories.time_grid)
        out.varm["ltx_group_means"] = np.ascontiguousarray(
            cr.trajectories.means.reshape(n_genes, n_grp * n_t), dtype=np.float64
        )
        out.varm["ltx_group_se"] = np.ascontiguousarray(
            cr.trajectories.se.reshape(n_genes, n_grp * n_t), dtype=np.float64
        )
        out.varm["ltx_diff_curve"] = np.ascontiguousarray(
            cr.trajectories.diff_curve, dtype=np.float64
        )
        if cr.trajectories.dtw_path is not None:
            out.varm["ltx_dtw_path"] = np.ascontiguousarray(
                cr.trajectories.dtw_path, dtype=np.float64
            )
        if cr.spline_coefs is not None:
            out.varm["ltx_spline_coefs"] = np.ascontiguousarray(cr.spline_coefs, dtype=np.float64)

        out.uns["longitx"] = dict(cr.meta)
        validate_adata(
            out,
            time_col=str(cr.meta.get("time_col", "time")),
            group_col=str(cr.meta.get("group_col", "group")),
            subject_col=str(cr.meta.get("subject_col", "subject_id")),
            require_results=True,
            require_shape=("ltx_regime" in cr.stats.columns and cr.trajectories.dtw_path is not None),
            strict_contiguous=False,
        )
        return out

    def save_bundle(
        self,
        output_dir: str | Path,
        *,
        format: str = "parquet",
        include_expression: bool = True,
        overwrite_expression: bool = True,
        include_report: bool = True,
        float32_trajectories: bool = False,
        report_covariate: str | None = None,
        report_scale: str = "log2",
        report_max_genes: int | str | None = "auto",
    ) -> Path:
        """Write an open-standard directory bundle (Parquet or TSV + JSON manifest + optional h5ad/HTML)."""
        if format not in ("parquet", "tsv"):
            raise ValueError(f"Unsupported format '{format}'; expected 'parquet' or 'tsv'")
        if format == "parquet":
            _require_parquet()

        out_dir = Path(output_dir)
        tables_dir = out_dir / "tables"
        traj_dir = out_dir / "trajectories"
        tables_dir.mkdir(parents=True, exist_ok=True)
        traj_dir.mkdir(parents=True, exist_ok=True)

        ext = "parquet" if format == "parquet" else "tsv"
        _write_table(self.obs, out_dir / f"obs.{ext}", format, index=True)

        manifest_contrasts: dict[str, Any] = {}
        curve_parts: list[pd.DataFrame] = []
        diff_parts: list[pd.DataFrame] = []
        dtw_parts: list[pd.DataFrame] = []
        used_contrast_names: set[str] = set()

        for cname, cr in self.contrasts.items():
            safe = _unique_safe_name(cname, used_contrast_names)
            table_file = f"tables/contrast_{safe}.{ext}"
            _write_table(cr.stats, out_dir / table_file, format, index=True)

            pw_files: dict[str, str] = {}
            used_pw_names: set[str] = set()
            for pk, pw_df in cr.pathways.items():
                safe_pk = _unique_safe_name(pk, used_pw_names)
                pw_file = f"tables/pathways_{safe}_{safe_pk}.{ext}"
                _write_table(pw_df, out_dir / pw_file, format, index=False)
                pw_files[pk] = pw_file

            coef_file: str | None = None
            if cr.spline_coefs is not None:
                coef_file = f"trajectories/spline_coefs_{safe}.npy"
                np.save(out_dir / coef_file, cr.spline_coefs)

            manifest_contrasts[cname] = {
                "stats_file": table_file,
                "pathways_files": pw_files,
                "pathway_gene_sets": _json_safe(cr.pathway_gene_sets),
                "spline_coefs_file": coef_file,
                "groups": list(cr.trajectories.groups),
                "diff_groups": list(cr.trajectories.diff_groups),
                "has_dtw": cr.trajectories.dtw_path is not None,
                "meta": _json_safe(cr.meta),
            }
            curve_parts.append(cr.trajectories.to_tidy(contrast=cname, include_ci=False))
            diff_parts.append(cr.trajectories.to_diff_tidy(contrast=cname))
            if cr.trajectories.dtw_path is not None:
                dtw_parts.append(cr.trajectories.to_dtw_tidy(contrast=cname))

        def _recat(df: pd.DataFrame) -> pd.DataFrame:
            for col in ("contrast", "gene", "group"):
                if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
                    df[col] = df[col].astype("category")
            if float32_trajectories:
                for col in ("mean", "se", "diff", "lag"):
                    if col in df.columns:
                        df[col] = df[col].astype(np.float32)
            return df

        if curve_parts:
            _write_table(
                _recat(pd.concat(curve_parts, ignore_index=True)),
                traj_dir / f"fitted_curves.{ext}",
                format,
                index=False,
            )
        if diff_parts:
            _write_table(
                _recat(pd.concat(diff_parts, ignore_index=True)),
                traj_dir / f"diff_curves.{ext}",
                format,
                index=False,
            )
        if dtw_parts:
            _write_table(
                _recat(pd.concat(dtw_parts, ignore_index=True)),
                traj_dir / f"dtw_lag_profiles.{ext}",
                format,
                index=False,
            )

        comp_files: dict[str, str] = {}
        used_comp_names: set[str] = set()
        for ck, comp_df in self.comparisons.items():
            safe_ck = _unique_safe_name(ck, used_comp_names)
            cf = f"tables/comparison_{safe_ck}.{ext}"
            _write_table(comp_df, out_dir / cf, format, index=True)
            comp_files[ck] = cf

        var_ann_file: str | None = None
        if self.var_annotations is not None and not self.var_annotations.empty:
            var_ann_file = f"var_annotations.{ext}"
            _write_table(self.var_annotations, out_dir / var_ann_file, format, index=True)

        has_expr = False
        if include_expression and self.adata is not None:
            expr_dest = out_dir / "expression.h5ad"
            if overwrite_expression or not expr_dest.exists():
                self.adata.write_h5ad(expr_dest)
            has_expr = True

        report_file: str | None = None
        if include_report and self.contrasts:
            from .pl.report import export_html_report

            rep_path = out_dir / "report.html"
            export_html_report(
                self,
                rep_path,
                covariate=report_covariate,
                scale=report_scale,
                interactive=True,
                max_interactive_genes=report_max_genes,
            )
            report_file = "report.html"

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "format": format,
            "has_expression": has_expr,
            "obs_file": f"obs.{ext}",
            "var_annotations_file": var_ann_file,
            "report_file": report_file,
            "report_scale": str(report_scale),
            "report_covariate": report_covariate,
            "report_max_genes": _json_safe(report_max_genes),
            "contrasts": manifest_contrasts,
            "comparisons": comp_files,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        load_expression: bool = True,
    ) -> LongitxResult:
        """Load a ``LongitxResult`` from an open-standard directory bundle."""
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        fmt = str(manifest["format"])
        ext = "parquet" if fmt == "parquet" else "tsv"

        obs_df = _read_table(bdir / manifest["obs_file"], fmt, index_col=0)
        obs_df.index = obs_df.index.astype(str)
        curves_all = _read_table(bdir / f"trajectories/fitted_curves.{ext}", fmt, index_col=None)
        diff_all = _read_table(bdir / f"trajectories/diff_curves.{ext}", fmt, index_col=None)
        dtw_path_file = bdir / f"trajectories/dtw_lag_profiles.{ext}"
        dtw_all = _read_table(dtw_path_file, fmt, index_col=None) if dtw_path_file.exists() else None

        contrasts: dict[str, ContrastResult] = {}
        for cname, cinfo in manifest["contrasts"].items():
            stats_df = _read_table(bdir / cinfo["stats_file"], fmt, index_col=0)
            stats_df.index = stats_df.index.astype(str)
            genes = tuple(str(g) for g in stats_df.index)
            groups = tuple(str(g) for g in cinfo["groups"])
            meta = dict(cinfo["meta"])

            c_sub = curves_all[curves_all["contrast"].astype(str) == cname]
            meta_t = meta.get("eval_time_grid")
            if meta_t is not None and len(meta_t) > 0:
                t_grid = np.sort(np.asarray(meta_t, dtype=np.float64))
            else:
                t_grid = np.sort(c_sub["time"].unique().astype(np.float64))
            n_g, n_grp, n_t = len(genes), len(groups), len(t_grid)

            # Reconstruct dense 3D (n_genes, n_groups, n_time) using vectorized alignment
            means = np.full((n_g, n_grp, n_t), np.nan, dtype=np.float64)
            se = np.full((n_g, n_grp, n_t), np.nan, dtype=np.float64)
            gi_arr = _index_from_labels(c_sub["gene"], genes, "gene")
            gr_arr = _index_from_labels(c_sub["group"], groups, "group")
            ti_arr = _match_time_grid(c_sub["time"].to_numpy(dtype=np.float64), t_grid)
            means[gi_arr, gr_arr, ti_arr] = c_sub["mean"].to_numpy(dtype=np.float64)
            se[gi_arr, gr_arr, ti_arr] = c_sub["se"].to_numpy(dtype=np.float64)

            d_sub = diff_all[diff_all["contrast"].astype(str) == cname]
            diff_curve = np.full((n_g, n_t), np.nan, dtype=np.float64)
            d_gi = _index_from_labels(d_sub["gene"], genes, "gene")
            d_ti = _match_time_grid(d_sub["time"].to_numpy(dtype=np.float64), t_grid)
            diff_curve[d_gi, d_ti] = d_sub["diff"].to_numpy(dtype=np.float64)

            dtw_mat: NDArray[np.float64] | None = None
            if cinfo.get("has_dtw") and dtw_all is not None:
                l_sub = dtw_all[dtw_all["contrast"].astype(str) == cname]
                if not l_sub.empty:
                    dtw_mat = np.full((n_g, n_t), np.nan, dtype=np.float64)
                    l_gi = _index_from_labels(l_sub["gene"], genes, "gene")
                    l_ti = _match_time_grid(l_sub["time"].to_numpy(dtype=np.float64), t_grid)
                    dtw_mat[l_gi, l_ti] = l_sub["lag"].to_numpy(dtype=np.float64)

            coef_file = cinfo.get("spline_coefs_file")
            spline_coefs = np.load(bdir / coef_file) if (coef_file and (bdir / coef_file).exists()) else None

            pathways: dict[str, pd.DataFrame] = {}
            for pk, pfile in cinfo.get("pathways_files", {}).items():
                pathways[pk] = _read_table(bdir / pfile, fmt, index_col=None)
            raw_pgs = cinfo.get("pathway_gene_sets", {}) or {}
            pathway_gene_sets = {str(k): [str(g) for g in v] for k, v in raw_pgs.items()}

            # Restore eval_time_grid as float64 ndarray in meta
            meta["eval_time_grid"] = t_grid
            dg_default = [groups[0], groups[1] if len(groups) > 1 else groups[0]]
            dg = tuple(str(x) for x in cinfo.get("diff_groups", dg_default))
            traj = TrajectoryTensor(
                genes=genes,
                groups=groups,
                time_grid=t_grid,
                means=means,
                se=se,
                diff_curve=diff_curve,
                diff_groups=(dg[0], dg[1]),
                dtw_path=dtw_mat,
            )
            contrasts[cname] = ContrastResult(
                name=cname,
                stats=stats_df,
                trajectories=traj,
                spline_coefs=spline_coefs,
                pathways=pathways,
                pathway_gene_sets=pathway_gene_sets,
                meta=meta,
            )

        comparisons: dict[str, pd.DataFrame] = {}
        for ck, cfile in manifest.get("comparisons", {}).items():
            comp_df = _read_table(bdir / cfile, fmt, index_col=0)
            comp_df.index = comp_df.index.astype(str)
            comparisons[ck] = comp_df

        var_annotations: pd.DataFrame | None = None
        va_file = manifest.get("var_annotations_file")
        if va_file and (bdir / va_file).exists():
            var_annotations = _read_table(bdir / va_file, fmt, index_col=0)
            var_annotations.index = var_annotations.index.astype(str)

        adata: ad.AnnData | None = None
        expr_path = bdir / "expression.h5ad"
        if load_expression and manifest.get("has_expression") and expr_path.exists():
            adata = ad.read_h5ad(expr_path)

        return cls(
            adata=adata,
            obs=obs_df,
            contrasts=contrasts,
            comparisons=comparisons,
            var_annotations=var_annotations,
        )
