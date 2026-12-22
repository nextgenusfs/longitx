"""Tidy long-format extractors for seaborn, plotly, altair, and R interop."""

from __future__ import annotations

from typing import Sequence

import anndata as ad
import pandas as pd

from ..results import LongitxResult


def _as_result(data: ad.AnnData | LongitxResult) -> LongitxResult:
    if isinstance(data, LongitxResult):
        return data
    return LongitxResult.from_anndata(data)


def tidy_trajectories(
    data: ad.AnnData | LongitxResult,
    genes: str | Sequence[str] | None = None,
    *,
    contrast: str | None = None,
    baseline_center: bool = False,
    ci_mult: float = 1.96,
) -> pd.DataFrame:
    """Extract tidy fitted trajectory table ``(contrast, gene, group, time, mean, se, ci_lo, ci_hi)``."""
    res = _as_result(data)
    cname = res._default_contrast_name(contrast)
    gene_list = [genes] if isinstance(genes, str) else genes
    return res.contrasts[cname].trajectories.to_tidy(
        gene_list,
        contrast=cname,
        baseline_center=baseline_center,
        ci_mult=ci_mult,
    )


def tidy_observations(
    data: ad.AnnData | LongitxResult,
    genes: str | Sequence[str] | None = None,
    *,
    baseline_center: bool = False,
) -> pd.DataFrame:
    """Extract tidy observed expression + ``.obs`` covariates for one or more genes."""
    res = _as_result(data)
    if genes is None:
        first = res._default_contrast_name()
        gene_list: list[str] = list(res.contrasts[first].stats.index)
    elif isinstance(genes, str):
        gene_list = [genes]
    else:
        gene_list = [str(g) for g in genes]
    obs_df, _ = res.tidy_gene(gene_list, baseline_center=baseline_center)
    return obs_df
