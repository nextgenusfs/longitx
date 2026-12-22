"""AnnData schema contract validation and memory layout helpers."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from numpy.typing import NDArray

SCHEMA_VERSION = "0.1.0"

REQUIRED_OBS_COLS = ("subject_id", "group", "time")
VALID_STATUSES = frozenset({"ok", "boundary_var", "low_expr", "underpowered_n"})
VALID_REGIMES = frozenset({"amplitude", "timing", "both", "omnibus", "null"})
REQUIRED_VAR_DE_COLS = (
    "ltx_de_stat",
    "ltx_pval",
    "ltx_qval",
    "ltx_eb_var",
    "ltx_status",
)
REQUIRED_VAR_SHAPE_COLS = (
    "ltx_amplitude_shift",
    "ltx_phase_lag",
    "ltx_dtw_dist",
    "ltx_regime",
)
REQUIRED_UNS_KEYS = (
    "schema_version",
    "formula",
    "contrast_type",
    "rng_seed",
    "dtw_window",
    "n_permutations",
    "small_n_warnings",
)


def ensure_contiguous_f64(
    arr: Any,
    *,
    strict: bool = False,
    prefer: str = "F",
    name: str = "array",
) -> NDArray[np.float64]:
    """Validate or convert a 2D array to contiguous ``float64`` (C or F order).

    Parameters
    ----------
    arr:
        Input array-like.
    strict:
        If True, raise ``TypeError`` on non-``float64`` dtype or ``ValueError``
        on non-contiguous layout instead of copying/casting.
    prefer:
        Preferred contiguous memory order when copying (``"F"`` or ``"C"``).
    name:
        Label used in error messages.
    """
    if hasattr(arr, "toarray"):
        if strict:
            raise TypeError(f"{name} must be a dense contiguous float64 ndarray, got sparse matrix")
        arr = arr.toarray()
    a = np.asarray(arr)
    if strict:
        if a.dtype != np.float64:
            raise TypeError(f"{name} must have dtype float64, got {a.dtype}")
        if not (a.flags.c_contiguous or a.flags.f_contiguous):
            raise ValueError(f"{name} must be C- or F-contiguous")
        return a

    order = "F" if prefer.upper() == "F" else "C"
    if a.dtype == np.float64 and (a.flags.c_contiguous or a.flags.f_contiguous):
        return a
    return (
        np.ascontiguousarray(a, dtype=np.float64)
        if order == "C"
        else np.asfortranarray(a, dtype=np.float64)
    )


def ensure_contiguous_1d_f64(arr: Any, *, name: str = "vector") -> NDArray[np.float64]:
    """Convert a 1D array to contiguous ``float64``."""
    return np.ascontiguousarray(arr, dtype=np.float64).ravel()


def linear_unit_label(meta: dict[str, Any] | None, *, has_tpm_scale: bool = False) -> str:
    """Return an honest linear-scale axis label based on stored expression unit metadata."""
    if has_tpm_scale:
        return "Normalized TPM"
    if meta and str(meta.get("expression_unit", "tpm")) == "tpm":
        return "Normalized TPM"
    return "Normalized abundance"


def to_linear_values(
    arr: Any,
    *,
    transform: str = "log2",
    prior: float = 1.0,
    tpm_scale: np.ndarray | None = None,
) -> NDArray[np.float64]:
    """Invert expression transform to linear scale and optionally apply per-gene ``ltx_tpm_scale``."""
    a = np.asarray(arr, dtype=np.float64)
    if transform == "log2":
        with np.errstate(over="ignore", invalid="ignore"):
            lin = np.maximum(0.0, np.power(2.0, np.clip(a, -50.0, 50.0)) - float(prior))
    else:
        lin = np.maximum(0.0, a.copy())
    if tpm_scale is not None:
        sc = np.asarray(tpm_scale, dtype=np.float64)
        sc_safe = np.where(np.isfinite(sc) & (sc > 0.0), sc, 1.0)
        if sc_safe.ndim == 0:
            lin = lin * float(sc_safe)
        elif sc_safe.ndim == 1:
            if lin.shape == sc_safe.shape:
                lin = lin * sc_safe
            elif lin.ndim >= 2 and lin.shape[0] == sc_safe.shape[0]:
                lin = lin * sc_safe.reshape((sc_safe.shape[0],) + (1,) * (lin.ndim - 1))
            elif lin.ndim == 2 and lin.shape[1] == sc_safe.shape[0]:
                lin = lin * sc_safe[None, :]
            else:
                raise ValueError(
                    f"Cannot broadcast tpm_scale shape {sc_safe.shape} to array shape {lin.shape}"
                )
        else:
            lin = lin * sc_safe
    return lin


def validate_adata(
    adata: ad.AnnData,
    *,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    require_results: bool = False,
    require_shape: bool = False,
    strict_contiguous: bool = False,
) -> None:
    """Validate an ``AnnData`` object against the ``docs/data_schema.md`` contract."""
    if not isinstance(adata, ad.AnnData):
        raise TypeError(f"Expected AnnData, got {type(adata).__name__}")

    # .X check
    if adata.X is None:
        raise ValueError("adata.X cannot be None")
    x = adata.X
    if hasattr(x, "toarray"):
        if strict_contiguous:
            raise TypeError("adata.X must be a dense contiguous float64 ndarray")
    else:
        x_arr = np.asarray(x)
        if x_arr.ndim != 2:
            raise ValueError(f"adata.X must be 2D, got shape {x_arr.shape}")
        if strict_contiguous:
            ensure_contiguous_f64(x_arr, strict=True, name="adata.X")
        elif x_arr.dtype != np.float64:
            raise TypeError(f"adata.X must have dtype float64, got {x_arr.dtype}")

    # Required .obs columns (names may be customized by the user)
    required_obs = (subject_col, group_col, time_col)
    missing_obs = [c for c in required_obs if c not in adata.obs.columns]
    if missing_obs:
        raise ValueError(f"Missing required .obs columns: {missing_obs}")

    time_vals = adata.obs[time_col]
    if not pd.api.types.is_numeric_dtype(time_vals.dtype):
        raise TypeError(f".obs['{time_col}'] must be numeric, got {time_vals.dtype}")
    if np.any(~np.isfinite(np.asarray(time_vals, dtype=np.float64))):
        raise ValueError(f".obs['{time_col}'] must contain only finite values")

    if adata.obs[subject_col].isna().any():
        raise ValueError(f".obs['{subject_col}'] contains missing values")
    if adata.obs[group_col].isna().any():
        raise ValueError(f".obs['{group_col}'] contains missing values")

    # .var uniqueness
    if not adata.var_names.is_unique:
        raise ValueError(".var_names must be unique")

    # Optional .layers["length_scaled_tpm"] check
    if "length_scaled_tpm" in adata.layers:
        lstpm = np.asarray(adata.layers["length_scaled_tpm"])
        if lstpm.shape != adata.shape:
            raise ValueError(
                f".layers['length_scaled_tpm'] shape {lstpm.shape} != adata.shape {adata.shape}"
            )
        if lstpm.dtype != np.float64:
            raise TypeError(
                f".layers['length_scaled_tpm'] must be float64, got {lstpm.dtype}"
            )

    # Optional .layers["tpm"] check
    if "tpm" in adata.layers:
        tpm_layer = np.asarray(adata.layers["tpm"])
        if tpm_layer.shape != adata.shape:
            raise ValueError(
                f".layers['tpm'] shape {tpm_layer.shape} != adata.shape {adata.shape}"
            )
        if tpm_layer.dtype != np.float64:
            raise TypeError(
                f".layers['tpm'] must be float64, got {tpm_layer.dtype}"
            )

    if require_results or require_shape:
        missing_var = [c for c in REQUIRED_VAR_DE_COLS if c not in adata.var.columns]
        if missing_var:
            raise ValueError(f"Missing required DE columns in .var: {missing_var}")
        statuses = set(adata.var["ltx_status"].astype(str).unique())
        bad_statuses = statuses - VALID_STATUSES
        if bad_statuses:
            raise ValueError(
                f"Invalid values in .var['ltx_status']: {sorted(bad_statuses)}; "
                f"allowed: {sorted(VALID_STATUSES)}"
            )
        if "longitx" not in adata.uns:
            raise ValueError("Missing .uns['longitx'] metadata dictionary")
        meta = adata.uns["longitx"]
        missing_uns = [k for k in REQUIRED_UNS_KEYS if k not in meta]
        if missing_uns:
            raise ValueError(f"Missing required keys in .uns['longitx']: {missing_uns}")

        for key in ("ltx_group_means", "ltx_spline_coefs", "ltx_diff_curve"):
            if key not in adata.varm:
                raise ValueError(f"Missing required array in .varm: '{key}'")

    if require_shape:
        missing_shape = [c for c in REQUIRED_VAR_SHAPE_COLS if c not in adata.var.columns]
        if missing_shape:
            raise ValueError(f"Missing required shape columns in .var: {missing_shape}")
        regimes = set(adata.var["ltx_regime"].astype(str).unique())
        bad_regimes = regimes - VALID_REGIMES
        if bad_regimes:
            raise ValueError(
                f"Invalid values in .var['ltx_regime']: {sorted(bad_regimes)}; "
                f"allowed: {sorted(VALID_REGIMES)}"
            )
        if "ltx_dtw_path" not in adata.varm:
            raise ValueError("Missing required array in .varm: 'ltx_dtw_path'")
