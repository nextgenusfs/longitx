"""Pathway-level longitudinal aggregation separating amplitude vs timing shifts."""

from __future__ import annotations

from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

from ..design import build_design_matrix
from ..schema import ensure_contiguous_f64, validate_adata


def _safe_nanmean(arr: np.ndarray) -> float:
    """Return ``nanmean`` when at least one finite value exists, else ``NaN`` (no warning)."""
    return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(pvals)
    m = int(np.sum(valid))
    if m == 0:
        return out
    idx = np.where(valid)[0]
    order = np.argsort(pvals[idx])
    sorted_p = np.clip(pvals[idx[order]], 0.0, 1.0)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = min(running_min, sorted_p[i] * m / (i + 1))
        running_min = val
        adj[i] = min(max(val, 0.0), 1.0)
    out[idx[order]] = adj
    return out


def _compute_model_residuals(adata: ad.AnnData) -> tuple[np.ndarray, float]:
    """Compute whitened model residuals ``V^{-1/2}(Y - X @ beta.T)`` and sample ``df_resid``."""
    meta = adata.uns["longitx"]
    y = ensure_contiguous_f64(adata.X, strict=False, prefer="F", name="adata.X")
    if "ltx_spline_coefs" not in adata.varm or "df" not in meta:
        return y, float(max(adata.n_obs - 2, 2))
    design = build_design_matrix(
        adata.obs,
        time_col=str(meta.get("time_col", "time")),
        group_col=str(meta.get("group_col", "group")),
        subject_col=str(meta.get("subject_col", "subject_id")),
        df=int(meta["df"]),
        covariates=meta.get("covariates") or None,
        spline_covariates=meta.get("spline_covariates") or None,
        reference_group=meta.get("reference_group"),
        test=str(meta.get("test", "omnibus")),
    )
    coefs = np.asarray(adata.varm["ltx_spline_coefs"], dtype=np.float64)
    df_resid = float(max(adata.n_obs - design.x.shape[1], 2))
    if design.x.shape[1] != coefs.shape[1]:
        raise ValueError(
            f"Design matrix has {design.x.shape[1]} columns, but ltx_spline_coefs has {coefs.shape[1]}"
        )
    resid = np.full_like(y, np.nan)
    ok_g = np.all(np.isfinite(coefs), axis=1)
    if np.any(ok_g):
        resid[:, ok_g] = y[:, ok_g] - design.x @ coefs[ok_g].T

    # Apply precision weights if present
    if "ltx_weights" in adata.layers:
        w = np.asarray(adata.layers["ltx_weights"], dtype=np.float64)
        if w.shape == resid.shape:
            resid = resid * np.sqrt(np.maximum(np.where(np.isfinite(w), w, 0.0), 0.0))

    # Whiten subject random intercepts u_i: V_i^{-1/2} r_i = r_i - (1 - 1/sqrt(1 + n_i * lambda_g)) * r_bar_i
    if "ltx_reml_sigma2_e" in adata.var.columns and "ltx_reml_sigma2_u" in adata.var.columns:
        sig_e = adata.var["ltx_reml_sigma2_e"].to_numpy(dtype=np.float64)
        sig_u = adata.var["ltx_reml_sigma2_u"].to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where((sig_e > 1e-30) & (sig_u > 0.0) & np.isfinite(sig_u), sig_u / sig_e, 0.0)
        if np.any(lam > 0.0):
            sids = design.subject_ids
            for s in np.unique(sids):
                idxs = np.flatnonzero(sids == s)
                n_s = len(idxs)
                if n_s < 2:
                    continue
                theta = 1.0 - 1.0 / np.sqrt(1.0 + n_s * lam)
                r_s = resid[idxs]
                has_fin = np.any(np.isfinite(r_s), axis=0)
                if np.any(has_fin):
                    r_bar = np.zeros(r_s.shape[1], dtype=np.float64)
                    r_bar[has_fin] = np.nanmean(r_s[:, has_fin], axis=0)
                    resid[idxs] = r_s - theta[None, :] * r_bar[None, :]

    return resid, df_resid


def _estimate_vif(
    resid_sub: np.ndarray,
    *,
    max_vif: float | None = None,
    unsigned: bool = False,
) -> float:
    """Estimate regularized CAMERA-style VIF on whitened model residuals.

    When ``unsigned=True`` (used for F-statistics, unsigned amplitude, |phase_lag|, and Stouffer),
    estimates inflation from mean squared correlation ``mean(r^2) - 1/n_eff`` so mixed-sign
    co-regulated genes (activators + repressors) do not cancel to VIF=1.
    """
    m = resid_sub.shape[1]
    if m < 2:
        return 1.0
    n_fin = np.sum(np.isfinite(resid_sub), axis=0)
    has_obs = n_fin >= 2
    if int(np.sum(has_obs)) < 2:
        return 1.0
    cand = resid_sub[:, has_obs]
    std = np.nanstd(cand, axis=0)
    valid_cols = np.isfinite(std) & (std > 1e-12)
    if int(np.sum(valid_cols)) < 2:
        return 1.0
    xs = cand[:, valid_cols]
    if np.any(~np.isfinite(xs)):
        col_means = np.nanmean(xs, axis=0)
        xs = np.where(np.isfinite(xs), xs, col_means[None, :])
    corr = np.corrcoef(xs, rowvar=False)
    iu = np.triu_indices(corr.shape[0], k=1)
    vals = corr[iu]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 1.0
    n_eff = max(resid_sub.shape[0] - 2, 1)
    shrink = n_eff / (n_eff + 10.0)
    if unsigned:
        mean_corr_eff = max(0.0, float(np.mean(vals * vals)) - 1.0 / n_eff) * shrink
    else:
        mean_corr_eff = max(0.0, float(np.mean(vals))) * shrink
    vif = 1.0 + (m - 1) * mean_corr_eff
    if max_vif is not None:
        vif = min(vif, float(max_vif))
    return max(1.0, float(vif))


def _signed_direction_test(
    vals_in: np.ndarray,
    vals_bg: np.ndarray,
    *,
    method: str,
    vif: float = 1.0,
    use_vif: bool = True,
    df_resid: float | None = None,
) -> float:
    """Two-sided test on signed pathway shifts (e.g. phase lag or signed amplitude)."""
    m = len(vals_in)
    if m < 2:
        return np.nan
    if float(np.max(np.abs(vals_in))) <= 1e-12:
        return 1.0
    if method == "competitive" and len(vals_bg) >= 2:
        k = len(vals_bg)
        if use_vif:
            mean_in = float(np.mean(vals_in))
            mean_bg = float(np.mean(vals_bg))
            s2_in = float(np.var(vals_in, ddof=1))
            s2_bg = float(np.var(vals_bg, ddof=1))
            pooled = ((m - 1) * s2_in + (k - 1) * s2_bg) / max(m + k - 2, 1)
            if pooled <= 1e-24:
                return 1.0
            se = np.sqrt(pooled * (max(vif, 1.0) / m + 1.0 / k))
            t_stat = (mean_in - mean_bg) / max(se, 1e-24)
            df = max(float(df_resid) - 1.0, 1.0) if df_resid is not None else float(max(m + k - 2, 1))
            return float(2.0 * stats.t.sf(abs(t_stat), df=df))
        res = stats.mannwhitneyu(vals_in, vals_bg, alternative="two-sided")
        return float(res.pvalue)
    # Self-contained one-sample two-sided t-test against 0
    s_in = float(np.std(vals_in, ddof=1))
    if s_in <= 1e-12:
        return 0.0 if abs(float(np.mean(vals_in))) > 1e-12 else 1.0
    se = s_in * np.sqrt(max(vif, 1.0) / m)
    t_stat = float(np.mean(vals_in)) / max(se, 1e-24)
    return float(2.0 * stats.t.sf(abs(t_stat), df=max(m - 1, 1)))


def _regime_ora_test(
    in_flag: np.ndarray,
    bg_flag: np.ndarray,
) -> tuple[int, float]:
    """One-sided Fisher exact test for over-representation of a DTW regime."""
    n_in_hit = int(np.sum(in_flag))
    n_in_miss = int(len(in_flag) - n_in_hit)
    n_bg_hit = int(np.sum(bg_flag))
    n_bg_miss = int(len(bg_flag) - n_bg_hit)
    if (n_in_hit + n_bg_hit) == 0:
        return n_in_hit, 1.0
    _, pval = stats.fisher_exact(
        [[n_in_hit, n_in_miss], [n_bg_hit, n_bg_miss]],
        alternative="greater",
    )
    return n_in_hit, float(pval)


def _competitive_test(
    vals_in: np.ndarray,
    vals_bg: np.ndarray,
    *,
    vif: float = 1.0,
    use_vif: bool = True,
    df_resid: float | None = None,
) -> tuple[float, float]:
    """One-sided competitive enrichment test (higher in pathway than background)."""
    m = len(vals_in)
    k = len(vals_bg)
    if m < 2 or k < 2:
        return np.nan, np.nan
    if use_vif:
        # CAMERA-style VIF-adjusted two-sample t-test on rank-normalized scores using
        # sample-based df = df_resid - 1 (Wu & Smyth 2012, NAR, Theorem 1).
        combined = np.concatenate([vals_in, vals_bg])
        ranks = stats.rankdata(combined)
        n_tot = len(combined)
        z_all = stats.norm.ppf(np.clip((ranks - 0.5) / n_tot, 1e-6, 1.0 - 1e-6))
        z_in = z_all[:m]
        z_bg = z_all[m:]
        mean_in_z = float(np.mean(z_in))
        mean_bg_z = float(np.mean(z_bg))
        s2_in = float(np.var(z_in, ddof=1))
        s2_bg = float(np.var(z_bg, ddof=1))
        pooled = ((m - 1) * s2_in + (k - 1) * s2_bg) / max(m + k - 2, 1)
        se = np.sqrt(max(pooled, 1e-24) * (max(vif, 1.0) / m + 1.0 / k))
        t_stat = (mean_in_z - mean_bg_z) / max(se, 1e-24)
        df = max(float(df_resid) - 1.0, 1.0) if df_resid is not None else float(max(m + k - 2, 1))
        return float(t_stat), float(stats.t.sf(t_stat, df=df))
    res = stats.mannwhitneyu(vals_in, vals_bg, alternative="greater")
    return float(res.statistic), float(res.pvalue)


def _self_contained_stouffer(pvals_in: np.ndarray, *, vif: float = 1.0) -> tuple[float, float]:
    """True self-contained Stouffer z-test against the theoretical Uniform(0, 1) null."""
    m = len(pvals_in)
    if m < 2:
        return np.nan, np.nan
    clipped = np.clip(pvals_in, 1e-300, 1.0 - 1e-16)
    z_scores = stats.norm.isf(clipped)
    z_comb = float(np.sum(z_scores) / np.sqrt(m * max(vif, 1.0)))
    return z_comb, float(stats.norm.sf(z_comb))


def _self_contained_shift_test(
    vals_in: np.ndarray,
    null_ref: np.ndarray,
    *,
    vif: float = 1.0,
) -> tuple[float, float]:
    """Self-contained z-test against null-gene reference distribution (non-DE genes)."""
    m = len(vals_in)
    if m < 2 or len(null_ref) < 2:
        return np.nan, np.nan
    mu0 = float(np.nanmedian(null_ref))
    mad = float(np.nanmedian(np.abs(null_ref - mu0))) * 1.4826
    if mad > 1e-8:
        scale = mad
    else:
        # Handle zero-inflated null metrics (e.g. thresholded phase_lag) without spurious z=1e6.
        mu0 = float(np.nanmean(null_ref))
        scale = float(np.nanstd(null_ref, ddof=1))
    if scale <= 1e-12:
        return 0.0, 1.0
    se = scale * np.sqrt(max(vif, 1.0) / m)
    z = (float(np.mean(vals_in)) - mu0) / se
    return float(z), float(stats.norm.sf(z))


def pathway_enrichment(
    adata: ad.AnnData,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    method: str = "competitive",
    min_size: int = 3,
    qval_thresh: float = 0.05,
    use_vif: bool = True,
    max_vif: float | None = None,
) -> pd.DataFrame:
    """Aggregate gene-level omnibus, amplitude, and phase-lag statistics by pathway.

    Distinguishes ``amplitude``-shifted, ``timing``-shifted, ``both``, ``omnibus``, and ``null``
    pathways, adds signed phase-lag directionality (``earlier`` / ``later`` / ``mixed``), and
    computes one-sided Fisher exact regime over-representation (ORA) for amplitude and timing genes.
    When ``use_vif=True``, VIF is estimated from fitted **model residuals** with small-sample
    correlation shrinkage and an optional cap (``max_vif``).
    """
    if method not in ("competitive", "self_contained"):
        raise ValueError(f"method must be 'competitive' or 'self_contained', got '{method}'")

    meta0 = adata.uns.get("longitx", {})
    validate_adata(
        adata,
        time_col=str(meta0.get("time_col", "time")),
        group_col=str(meta0.get("group_col", "group")),
        subject_col=str(meta0.get("subject_col", "subject_id")),
        require_results=True,
        require_shape=False,
        strict_contiguous=False,
    )

    var_names = list(adata.var_names)
    gene_to_idx = {g: i for i, g in enumerate(var_names)}

    omni = adata.var["ltx_de_stat"].to_numpy(dtype=np.float64)
    pvals = adata.var["ltx_pval"].to_numpy(dtype=np.float64)
    qvals = adata.var["ltx_qval"].to_numpy(dtype=np.float64)
    has_shape = {"ltx_amplitude_shift", "ltx_phase_lag"}.issubset(adata.var.columns)
    if has_shape:
        amp = adata.var["ltx_amplitude_shift"].to_numpy(dtype=np.float64)
        amp_signed = (
            adata.var["ltx_signed_amplitude"].to_numpy(dtype=np.float64)
            if "ltx_signed_amplitude" in adata.var.columns
            else None
        )
        phase_signed = adata.var["ltx_phase_lag"].to_numpy(dtype=np.float64)
        phase_abs = np.abs(phase_signed)
    else:
        amp = None
        amp_signed = None
        phase_signed = None
        phase_abs = None
    if has_shape and "ltx_regime" in adata.var.columns:
        reg_str = adata.var["ltx_regime"].astype(str).to_numpy()
        is_amp_gene = (reg_str == "amplitude") | (reg_str == "both")
        is_tim_gene = (reg_str == "timing") | (reg_str == "both")
    else:
        is_amp_gene = np.zeros(adata.n_vars, dtype=bool)
        is_tim_gene = np.zeros(adata.n_vars, dtype=bool)

    null_mask = np.isfinite(qvals) & (qvals > 0.2)
    use_null_ref = int(np.sum(null_mask)) >= 10
    if use_vif:
        resid_all, df_resid_sample = _compute_model_residuals(adata)
    else:
        resid_all, df_resid_sample = None, float(max(adata.n_obs - 2, 2))

    rows: list[dict] = []
    all_idx = np.arange(adata.n_vars)

    for pw_name, genes in gene_sets.items():
        idxs = sorted({gene_to_idx[g] for g in genes if g in gene_to_idx})
        if len(idxs) < min_size:
            continue
        in_arr = np.array(idxs, dtype=int)
        if int(np.sum(np.isfinite(omni[in_arr]))) < min_size:
            continue
        bg_mask = np.ones(adata.n_vars, dtype=bool)
        bg_mask[in_arr] = False
        bg_arr = all_idx[bg_mask]

        if use_vif and resid_all is not None:
            vif_unsigned = _estimate_vif(resid_all[:, in_arr], max_vif=max_vif, unsigned=True)
            vif_signed = _estimate_vif(resid_all[:, in_arr], max_vif=max_vif, unsigned=False)
        else:
            vif_unsigned = 1.0
            vif_signed = 1.0

        if has_shape and amp is not None and phase_signed is not None and phase_abs is not None:
            phase_dir_p = _signed_direction_test(
                phase_signed[in_arr][np.isfinite(phase_signed[in_arr])],
                phase_signed[bg_arr][np.isfinite(phase_signed[bg_arr])],
                method=method,
                vif=vif_signed,
                use_vif=use_vif,
                df_resid=df_resid_sample,
            )
            if amp_signed is not None:
                amp_dir_p = _signed_direction_test(
                    amp_signed[in_arr][np.isfinite(amp_signed[in_arr])],
                    amp_signed[bg_arr][np.isfinite(amp_signed[bg_arr])],
                    method=method,
                    vif=vif_signed,
                    use_vif=use_vif,
                    df_resid=df_resid_sample,
                )
            else:
                amp_dir_p = np.nan
            n_amp_hits, ora_amp_p = _regime_ora_test(is_amp_gene[in_arr], is_amp_gene[bg_arr])
            n_tim_hits, ora_tim_p = _regime_ora_test(is_tim_gene[in_arr], is_tim_gene[bg_arr])
        else:
            phase_dir_p = np.nan
            amp_dir_p = np.nan
            n_amp_hits, ora_amp_p = 0, np.nan
            n_tim_hits, ora_tim_p = 0, np.nan

        if method == "competitive":
            omni_stat, omni_p = _competitive_test(
                omni[in_arr][np.isfinite(omni[in_arr])],
                omni[bg_arr][np.isfinite(omni[bg_arr])],
                vif=vif_unsigned,
                use_vif=use_vif,
                df_resid=df_resid_sample,
            )
            if has_shape and amp is not None and phase_abs is not None:
                amp_stat, amp_p = _competitive_test(
                    amp[in_arr][np.isfinite(amp[in_arr])],
                    amp[bg_arr][np.isfinite(amp[bg_arr])],
                    vif=vif_unsigned,
                    use_vif=use_vif,
                    df_resid=df_resid_sample,
                )
                ph_stat, ph_p = _competitive_test(
                    phase_abs[in_arr][np.isfinite(phase_abs[in_arr])],
                    phase_abs[bg_arr][np.isfinite(phase_abs[bg_arr])],
                    vif=vif_unsigned,
                    use_vif=use_vif,
                    df_resid=df_resid_sample,
                )
            else:
                amp_stat, amp_p = np.nan, np.nan
                ph_stat, ph_p = np.nan, np.nan
        else:
            omni_stat, omni_p = _self_contained_stouffer(
                pvals[in_arr][np.isfinite(pvals[in_arr])],
                vif=vif_unsigned,
            )
            if has_shape and amp is not None and phase_abs is not None:
                amp_ref = amp[null_mask] if use_null_ref else amp
                ph_ref = phase_abs[null_mask] if use_null_ref else phase_abs
                amp_stat, amp_p = _self_contained_shift_test(
                    amp[in_arr][np.isfinite(amp[in_arr])],
                    amp_ref[np.isfinite(amp_ref)],
                    vif=vif_unsigned,
                )
                ph_stat, ph_p = _self_contained_shift_test(
                    phase_abs[in_arr][np.isfinite(phase_abs[in_arr])],
                    ph_ref[np.isfinite(ph_ref)],
                    vif=vif_unsigned,
                )
            else:
                amp_stat, amp_p = np.nan, np.nan
                ph_stat, ph_p = np.nan, np.nan

        rows.append(
            {
                "pathway": str(pw_name),
                "n_genes": int(len(idxs)),
                "vif": float(vif_unsigned),
                "vif_signed": float(vif_signed),
                "mean_omnibus_stat": _safe_nanmean(omni[in_arr]),
                "omnibus_stat": omni_stat,
                "omnibus_pval": omni_p,
                "mean_amplitude_shift": _safe_nanmean(amp[in_arr]) if amp is not None else np.nan,
                "mean_signed_amplitude": _safe_nanmean(amp_signed[in_arr]) if amp_signed is not None else np.nan,
                "amplitude_stat": amp_stat,
                "amplitude_pval": amp_p,
                "amp_dir_pval": amp_dir_p,
                "mean_phase_lag": _safe_nanmean(phase_signed[in_arr]) if phase_signed is not None else np.nan,
                "mean_abs_phase_lag": _safe_nanmean(phase_abs[in_arr]) if phase_abs is not None else np.nan,
                "phase_stat": ph_stat,
                "phase_pval": ph_p,
                "phase_dir_pval": phase_dir_p,
                "n_amp_genes": int(n_amp_hits),
                "n_timing_genes": int(n_tim_hits),
                "ora_amp_pval": ora_amp_p,
                "ora_timing_pval": ora_tim_p,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "pathway",
                "n_genes",
                "vif",
                "vif_signed",
                "mean_omnibus_stat",
                "omnibus_stat",
                "omnibus_pval",
                "omnibus_qval",
                "mean_amplitude_shift",
                "mean_signed_amplitude",
                "amplitude_stat",
                "amplitude_pval",
                "amplitude_qval",
                "amp_dir_pval",
                "amp_dir_qval",
                "amplitude_direction",
                "mean_phase_lag",
                "mean_abs_phase_lag",
                "phase_stat",
                "phase_pval",
                "phase_qval",
                "phase_dir_pval",
                "phase_dir_qval",
                "phase_direction",
                "n_amp_genes",
                "n_timing_genes",
                "ora_amp_pval",
                "ora_amp_qval",
                "ora_timing_pval",
                "ora_timing_qval",
                "pathway_regime",
            ]
        )

    df = pd.DataFrame(rows)
    df["omnibus_qval"] = _bh_fdr(df["omnibus_pval"].to_numpy(dtype=np.float64))
    df["amplitude_qval"] = _bh_fdr(df["amplitude_pval"].to_numpy(dtype=np.float64))
    df["amp_dir_qval"] = _bh_fdr(df["amp_dir_pval"].to_numpy(dtype=np.float64))
    df["phase_qval"] = _bh_fdr(df["phase_pval"].to_numpy(dtype=np.float64))
    df["phase_dir_qval"] = _bh_fdr(df["phase_dir_pval"].to_numpy(dtype=np.float64))
    df["ora_amp_qval"] = _bh_fdr(df["ora_amp_pval"].to_numpy(dtype=np.float64))
    df["ora_timing_qval"] = _bh_fdr(df["ora_timing_pval"].to_numpy(dtype=np.float64))

    ad_q = df["amp_dir_qval"].to_numpy(dtype=np.float64)
    mean_sa = df["mean_signed_amplitude"].to_numpy(dtype=np.float64)
    a_dir = np.full(len(df), "mixed", dtype=object)
    sig_ad = np.isfinite(ad_q) & (ad_q <= qval_thresh) & np.isfinite(mean_sa)
    a_dir[sig_ad & (mean_sa > 0)] = "up"
    a_dir[sig_ad & (mean_sa < 0)] = "down"
    df["amplitude_direction"] = a_dir

    pd_q = df["phase_dir_qval"].to_numpy(dtype=np.float64)
    mean_lag = df["mean_phase_lag"].to_numpy(dtype=np.float64)
    p_dir = np.full(len(df), "mixed", dtype=object)
    sig_dir = np.isfinite(pd_q) & (pd_q <= qval_thresh) & np.isfinite(mean_lag)
    p_dir[sig_dir & (mean_lag > 0)] = "later"
    p_dir[sig_dir & (mean_lag < 0)] = "earlier"
    df["phase_direction"] = p_dir

    sig_amp = df["amplitude_qval"].to_numpy(dtype=np.float64) <= qval_thresh
    sig_ph = df["phase_qval"].to_numpy(dtype=np.float64) <= qval_thresh
    sig_om = df["omnibus_qval"].to_numpy(dtype=np.float64) <= qval_thresh

    regimes = np.full(len(df), "null", dtype=object)
    if has_shape:
        regimes[sig_amp & ~sig_ph] = "amplitude"
        regimes[sig_ph & ~sig_amp] = "timing"
        regimes[sig_amp & sig_ph] = "both"
        tie_idx = sig_om & ~sig_amp & ~sig_ph
        ora_amp_q = df["ora_amp_qval"].to_numpy(dtype=np.float64)
        ora_tim_q = df["ora_timing_qval"].to_numpy(dtype=np.float64)
        for i in np.where(tie_idx)[0]:
            has_oa = np.isfinite(ora_amp_q[i]) and ora_amp_q[i] <= qval_thresh
            has_ot = np.isfinite(ora_tim_q[i]) and ora_tim_q[i] <= qval_thresh
            if has_oa and has_ot:
                regimes[i] = "both"
            elif has_oa:
                regimes[i] = "amplitude"
            elif has_ot:
                regimes[i] = "timing"
            else:
                regimes[i] = "omnibus"
    else:
        regimes[np.isfinite(df["omnibus_qval"].to_numpy(dtype=np.float64)) & sig_om] = "time"
    df["pathway_regime"] = regimes
    df = df.sort_values(
        ["omnibus_qval", "amplitude_qval", "phase_qval", "ora_amp_qval", "ora_timing_qval"]
    ).reset_index(drop=True)

    adata.uns["longitx"]["pathway_enrichment"] = {
        "pathway": df["pathway"].astype(str).tolist(),
        "n_genes": df["n_genes"].astype(int).tolist(),
        "omnibus_qval": df["omnibus_qval"].astype(float).tolist(),
        "amplitude_qval": df["amplitude_qval"].astype(float).tolist(),
        "mean_signed_amplitude": df["mean_signed_amplitude"].astype(float).tolist(),
        "amp_dir_qval": df["amp_dir_qval"].astype(float).tolist(),
        "amplitude_direction": df["amplitude_direction"].astype(str).tolist(),
        "phase_qval": df["phase_qval"].astype(float).tolist(),
        "phase_dir_qval": df["phase_dir_qval"].astype(float).tolist(),
        "phase_direction": df["phase_direction"].astype(str).tolist(),
        "n_amp_genes": df["n_amp_genes"].astype(int).tolist(),
        "n_timing_genes": df["n_timing_genes"].astype(int).tolist(),
        "ora_amp_qval": df["ora_amp_qval"].astype(float).tolist(),
        "ora_timing_qval": df["ora_timing_qval"].astype(float).tolist(),
        "pathway_regime": df["pathway_regime"].astype(str).tolist(),
    }
    return df
