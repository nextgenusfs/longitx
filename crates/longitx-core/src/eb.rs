use crate::math::{bh_fdr, digamma, f_sf, inv_trigamma, trigamma};
use crate::reml::{
    contrast_from_eval, satterthwaite_df, GeneRemlFit, GeneStatsView, OwnedGeneStats,
    SharedDesignStats,
};
use crate::{LtxError, MatrixView};
use rayon::prelude::*;

/// Exact variance of a symmetrically 5%-Winsorized standard normal `N(0, 1)`.
const WINSOR_5PCT_VAR_FACTOR: f64 = 0.831268;

/// Configuration for Empirical Bayes moderation.
#[derive(Debug, Clone)]
pub struct EbConfig {
    pub enabled: bool,
    pub shrink_random_effect: bool,
    pub eb_trend: bool,
    pub robust: bool,
    pub random_effect_prior_df: f64,
    pub n_groups: usize,
}

impl Default for EbConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            shrink_random_effect: true,
            eb_trend: false,
            robust: true,
            random_effect_prior_df: 4.0,
            n_groups: 2,
        }
    }
}

/// Summary and moderated inference arrays from Empirical Bayes moderation.
#[derive(Debug, Clone)]
pub struct EbSummary {
    pub prior_df: f64,
    pub prior_var: f64,
    pub consensus_icc: f64,
    pub mod_f_stat: Vec<f64>,
    pub mod_pval: Vec<f64>,
    pub mod_qval: Vec<f64>,
    pub mod_var: Vec<f64>,
    /// Moderated coefficient covariance matrices, flattened `(n_genes, p, p)` row-major.
    pub mod_coef_cov: Vec<f64>,
    /// Fixed-effect coefficients matching the moderated covariance (`shrunk_lambda`), flattened `(n_genes, p)`.
    pub mod_coefs: Vec<f64>,
}

/// Compute (optionally symmetrically Winsorized) mean and variance, rescaled for Gaussian consistency.
fn winsorized_mean_var(vals: &[f64], p_tail: f64, robust: bool) -> (f64, f64) {
    let m = vals.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    if m == 1 {
        return (vals[0], 0.0);
    }
    if !robust || m < 20 || p_tail <= 0.0 {
        let mean = vals.iter().sum::<f64>() / m as f64;
        let var = vals.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (m - 1) as f64;
        return (mean, var);
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((m as f64) * p_tail).floor() as usize;
    let lo = sorted[k.min(m - 1)];
    let hi = sorted[(m - 1).saturating_sub(k)];
    let mut sum = 0.0;
    for &x in &sorted {
        sum += x.clamp(lo, hi);
    }
    let mean = sum / m as f64;
    let mut ss = 0.0;
    for &x in &sorted {
        let xc = x.clamp(lo, hi) - mean;
        ss += xc * xc;
    }
    let raw_var = ss / (m - 1) as f64;
    let scale = if (p_tail - 0.05).abs() < 1e-6 {
        WINSOR_5PCT_VAR_FACTOR
    } else {
        1.0
    };
    (mean, raw_var / scale)
}

/// Smyth (2004) `squeezeVar` estimator for `(d0, s0^2)` from per-gene variances and residual df.
pub fn estimate_smyth_prior(vars: &[f64], dfs: &[f64]) -> (f64, f64) {
    estimate_smyth_prior_opts(vars, dfs, false)
}

/// Robust (Winsorized) or classical Smyth (2004) `squeezeVar` estimator.
pub fn estimate_smyth_prior_opts(vars: &[f64], dfs: &[f64], robust: bool) -> (f64, f64) {
    let mut e_vals = Vec::with_capacity(vars.len());
    let mut trig_vals = Vec::with_capacity(vars.len());
    for (&s2, &d) in vars.iter().zip(dfs.iter()) {
        if s2.is_finite() && s2 > 1e-30 && d.is_finite() && d > 0.0 {
            let z = s2.ln();
            let e = z - digamma(0.5 * d) + (0.5 * d).ln();
            let t = trigamma(0.5 * d);
            e_vals.push(e);
            trig_vals.push(t);
        }
    }
    let m = e_vals.len();
    if m < 3 {
        let finite: Vec<f64> = vars
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let mean_var = if finite.is_empty() {
            1.0
        } else {
            finite.iter().sum::<f64>() / finite.len() as f64
        };
        return (0.0, mean_var);
    }

    let (e_bar, var_e) = winsorized_mean_var(&e_vals, 0.05, robust);
    let mean_trig = trig_vals.iter().sum::<f64>() / m as f64;
    let v_excess = var_e - mean_trig;

    let d0 = if !v_excess.is_finite() || v_excess <= 0.0 {
        1e6
    } else {
        (2.0 * inv_trigamma(v_excess)).clamp(0.0, 1e6)
    };
    let s0_sq = if d0 >= 1e6 {
        e_bar.exp()
    } else {
        (e_bar + digamma(0.5 * d0) - (0.5 * d0).ln()).exp()
    };
    let s0_sq = if s0_sq.is_finite() && s0_sq > 0.0 {
        s0_sq
    } else {
        e_bar.exp()
    };
    (d0, s0_sq)
}

/// Expression-trended Smyth (`limma-trend`) estimator returning `(d0, s0_sq_vec, s0_sq_global)`.
pub fn estimate_trended_smyth_prior(
    vars: &[f64],
    dfs: &[f64],
    means: &[f64],
) -> (f64, Vec<f64>, f64) {
    estimate_trended_smyth_prior_opts(vars, dfs, means, false)
}

/// Expression-trended Smyth estimator using quantile-based local-linear smoothing and optional
/// Winsorized residual variance estimation.
pub fn estimate_trended_smyth_prior_opts(
    vars: &[f64],
    dfs: &[f64],
    means: &[f64],
    robust: bool,
) -> (f64, Vec<f64>, f64) {
    let n = vars.len();
    let mut valid_idx = Vec::with_capacity(n);
    let mut e_vals = Vec::with_capacity(n);
    let mut trig_vals = Vec::with_capacity(n);
    let mut m_vals = Vec::with_capacity(n);

    for i in 0..n {
        let s2 = vars[i];
        let d = dfs[i];
        let mu = means[i];
        if s2.is_finite() && s2 > 1e-30 && d.is_finite() && d > 0.0 && mu.is_finite() {
            valid_idx.push(i);
            e_vals.push(s2.ln() - digamma(0.5 * d) + (0.5 * d).ln());
            trig_vals.push(trigamma(0.5 * d));
            m_vals.push(mu);
        }
    }

    let k = valid_idx.len();
    if k < 50 {
        let (d0, s02) = estimate_smyth_prior_opts(vars, dfs, robust);
        return (d0, vec![s02; n], s02);
    }

    let mut m_sorted = m_vals.clone();
    m_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let quantile = |p: f64| -> f64 {
        let pos = (p * (k - 1) as f64).clamp(0.0, (k - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(k - 1);
        let frac = pos - lo as f64;
        m_sorted[lo] * (1.0 - frac) + m_sorted[hi] * frac
    };
    let mu_min = m_sorted[0];
    let mu_max = m_sorted[k - 1];
    let q05 = quantile(0.05);
    let q25 = quantile(0.25);
    let q75 = quantile(0.75);
    let q95 = quantile(0.95);
    let iqr = (q75 - q25).max(0.0);
    let span = mu_max - mu_min;
    let e_bar_global = e_vals.iter().sum::<f64>() / k as f64;
    let trend_valid: Vec<f64> = if span <= 1e-12 {
        vec![e_bar_global; k]
    } else {
        // Local-linear Gaussian kernel smoother on a 200-point grid with quantile-based bandwidth
        // to eliminate boundary bias and outlier bandwidth inflation.
        let bw = (0.5 * iqr).max(0.15 * (q95 - q05)).max(1e-6);
        let inv_2bw2 = 0.5 / (bw * bw);
        let n_grid = 200usize;
        let step = span / (n_grid - 1) as f64;
        let grid_e: Vec<f64> = (0..n_grid)
            .map(|gi| {
                let x0 = mu_min + gi as f64 * step;
                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                let mut t0 = 0.0;
                let mut t1 = 0.0;
                for (&mu, &ev) in m_vals.iter().zip(e_vals.iter()) {
                    let dx = mu - x0;
                    let w = (-(dx * dx) * inv_2bw2).exp();
                    let wdx = w * dx;
                    s0 += w;
                    s1 += wdx;
                    s2 += wdx * dx;
                    t0 += w * ev;
                    t1 += wdx * ev;
                }
                let det = s0 * s2 - s1 * s1;
                if det > 1e-12 * s0.max(1.0) * s2.max(1.0) {
                    (s2 * t0 - s1 * t1) / det
                } else if s0 > 0.0 {
                    t0 / s0
                } else {
                    e_bar_global
                }
            })
            .collect();
        m_vals
            .iter()
            .map(|&mu| {
                let pos = ((mu - mu_min) / step).clamp(0.0, (n_grid - 1) as f64);
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(n_grid - 1);
                let frac = pos - lo as f64;
                grid_e[lo] * (1.0 - frac) + grid_e[hi] * frac
            })
            .collect()
    };
    let res_vals: Vec<f64> = e_vals
        .iter()
        .zip(trend_valid.iter())
        .map(|(&e, &t)| e - t)
        .collect();
    let (_, mean_res_sq) = winsorized_mean_var(&res_vals, 0.05, robust);
    let mean_trig = trig_vals.iter().sum::<f64>() / k as f64;
    let v_excess = mean_res_sq - mean_trig;

    let d0 = if !v_excess.is_finite() || v_excess <= 0.0 {
        1e6
    } else {
        (2.0 * inv_trigamma(v_excess)).clamp(0.0, 1e6)
    };
    let shift = if d0 >= 1e6 {
        0.0
    } else {
        digamma(0.5 * d0) - (0.5 * d0).ln()
    };
    let s02_global = (e_bar_global + shift).exp();

    let mut s02_vec = vec![s02_global; n];
    for (pos, &orig_idx) in valid_idx.iter().enumerate() {
        let val = (trend_valid[pos] + shift).exp();
        if val.is_finite() && val > 0.0 {
            s02_vec[orig_idx] = val;
        }
    }
    (d0, s02_vec, s02_global)
}

/// Apply Empirical Bayes variance moderation (optionally observation-weighted, reusing cached
/// per-gene weighted sufficient statistics when available) while keeping raw REML estimates in
/// `fits` untouched for parity verification.
#[allow(clippy::too_many_arguments)]
pub fn apply_eb_moderation_weighted_cached(
    fits: &[GeneRemlFit],
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    weights: Option<MatrixView<'_>>,
    shared: &SharedDesignStats,
    cached_owned: Option<&[Option<OwnedGeneStats>]>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &EbConfig,
) -> Result<EbSummary, LtxError> {
    let n_genes = fits.len();
    let n = y.nrows();
    let p = x.ncols();
    let mut mod_coef_cov = vec![f64::NAN; n_genes * p * p];
    let mut mod_coefs = vec![f64::NAN; n_genes * p];

    if !cfg.enabled {
        let mod_f_stat: Vec<f64> = fits.iter().map(|f| f.raw_f_stat).collect();
        let mod_pval: Vec<f64> = fits.iter().map(|f| f.raw_pval).collect();
        let mod_qval = bh_fdr(&mod_pval);
        let mod_var: Vec<f64> = fits.iter().map(|f| f.sigma2_e).collect();
        for (g, f) in fits.iter().enumerate() {
            mod_coefs[g * p..(g + 1) * p].copy_from_slice(&f.coefs);
            if !f.low_expr && f.sigma2_e.is_finite() {
                let dst = &mut mod_coef_cov[g * p * p..(g + 1) * p * p];
                for (d, &c) in dst.iter_mut().zip(f.cov_unscaled.iter()) {
                    *d = c * f.sigma2_e;
                }
            }
        }
        return Ok(EbSummary {
            prior_df: 0.0,
            prior_var: f64::NAN,
            consensus_icc: f64::NAN,
            mod_f_stat,
            mod_pval,
            mod_qval,
            mod_var,
            mod_coef_cov,
            mod_coefs,
        });
    }

    let raw_vars: Vec<f64> = fits
        .iter()
        .map(|f| if f.low_expr { f64::NAN } else { f.sigma2_e })
        .collect();
    // Use exact within-subject residual df (df_W) for Smyth squeezeVar rather than N - p.
    let raw_dfs: Vec<f64> = fits
        .iter()
        .map(|f| if f.low_expr { f64::NAN } else { f.df_within })
        .collect();
    let gene_means: Vec<f64> = fits
        .iter()
        .map(|f| if f.low_expr { f64::NAN } else { f.gene_mean })
        .collect();

    let (prior_df, prior_var_per_gene, prior_var_summary) = if cfg.eb_trend {
        estimate_trended_smyth_prior_opts(&raw_vars, &raw_dfs, &gene_means, cfg.robust)
    } else {
        let (d0, s02) = estimate_smyth_prior_opts(&raw_vars, &raw_dfs, cfg.robust);
        (d0, vec![s02; n_genes], s02)
    };

    // Estimate consensus ICC on the Fisher-z (atanh) scale with 10% symmetric trimming
    // so small-n cohorts where >50% of genes hit the boundary don't abruptly collapse to 0.
    let mut z_iccs = Vec::with_capacity(n_genes);
    for f in fits {
        if !f.low_expr && f.lambda.is_finite() && f.lambda >= 0.0 {
            let icc = (f.lambda / (1.0 + f.lambda)).clamp(0.0, 0.99);
            z_iccs.push(icc.atanh());
        }
    }
    let consensus_icc = if z_iccs.is_empty() {
        0.0
    } else {
        z_iccs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = z_iccs.len();
        let trim = if m >= 10 { (m as f64 * 0.10).floor() as usize } else { 0 };
        let slice = &z_iccs[trim..m.saturating_sub(trim)];
        let z_bar = slice.iter().sum::<f64>() / slice.len().max(1) as f64;
        z_bar.tanh().clamp(0.0, 0.99)
    };
    let consensus_icc_clamped = consensus_icc.clamp(0.0, 0.99);
    let prior_lambda = consensus_icc_clamped / (1.0 - consensus_icc_clamped);

    let max_sid = subject_ids.iter().copied().max().unwrap_or(0);
    let n_total_subjects = if n == 0 { 0 } else { max_sid + 1 };

    type GeneEbRow = (f64, f64, f64, Vec<f64>, Vec<f64>);
    let per_gene: Vec<GeneEbRow> = (0..n_genes)
        .into_par_iter()
        .map(|g| {
            let f = &fits[g];
            if f.low_expr || !f.sigma2_e.is_finite() || !f.df_within.is_finite() {
                return (f64::NAN, f64::NAN, f64::NAN, vec![f64::NAN; p * p], vec![f64::NAN; p]);
            }
            let d_g = f.df_within;
            let s0_g = prior_var_per_gene[g];

            let (quad, cov_unscaled_slice, coefs_eff, df_den_eff) =
                if cfg.shrink_random_effect && prior_lambda > 0.0 {
                    let d_subj = (f.n_subjects as isize - cfg.n_groups as isize).max(1) as f64;
                    let d0_u = cfg.random_effect_prior_df.max(0.0);
                    let shrunk_lambda =
                        (d_subj * f.lambda + d0_u * prior_lambda) / (d_subj + d0_u);

                    let build_owned_opt = || -> Option<OwnedGeneStats> {
                        if let Some(w_mat) = weights {
                            let mut y_col = vec![0.0; n];
                            y.copy_col_into(g, &mut y_col);
                            let mut w_col = vec![0.0; n];
                            w_mat.copy_col_into(g, &mut w_col);
                            Some(OwnedGeneStats::build_weighted(
                                x,
                                &y_col,
                                &w_col,
                                subject_ids,
                                n_total_subjects,
                            ))
                        } else if !shared.x_finite || f.has_missing {
                            let mut y_col = vec![0.0; n];
                            y.copy_col_into(g, &mut y_col);
                            Some(OwnedGeneStats::build(x, &y_col, subject_ids, n_total_subjects))
                        } else {
                            None
                        }
                    };

                    let owned_tmp: Option<OwnedGeneStats>;
                    let y_tmp: Vec<f64>;
                    let stats_view: GeneStatsView<'_> = if let Some(cached_g) =
                        cached_owned.and_then(|arr| arr.get(g)).and_then(|opt| opt.as_ref())
                    {
                        cached_g.as_view()
                    } else if let Some(own) = build_owned_opt() {
                        owned_tmp = Some(own);
                        owned_tmp.as_ref().unwrap().as_view()
                    } else {
                        let mut y_col = vec![0.0; n];
                        y.copy_col_into(g, &mut y_col);
                        y_tmp = y_col;
                        GeneStatsView::from_shared(shared, &y_tmp)
                    };

                    if let Some(ev) = stats_view.eval_at_lambda(shrunk_lambda) {
                        let mut cov_flat = vec![0.0; p * p];
                        for i in 0..p {
                            for j in 0..p {
                                cov_flat[i * p + j] = ev.cov_unscaled[(i, j)];
                            }
                        }
                        if let Some((qf, ck_unscaled, _)) =
                            contrast_from_eval(&ev, p, contrast, q)
                        {
                            // Recompute Satterthwaite df at shrunk_lambda so boundary_var genes
                            // retain the proper between-subject denominator df constraint.
                            let df_den_s = if shrunk_lambda > 0.0 {
                                satterthwaite_df(
                                    &stats_view,
                                    f.sigma2_e,
                                    shrunk_lambda * f.sigma2_e,
                                    contrast,
                                    q,
                                    &ck_unscaled,
                                    &ev.cov_unscaled,
                                    cfg.n_groups,
                                )
                            } else {
                                f.df_den
                            };
                            (qf, cov_flat, ev.beta, df_den_s)
                        } else {
                            (f.quad_form, cov_flat, ev.beta, f.df_den)
                        }
                    } else {
                        (f.quad_form, f.cov_unscaled.clone(), f.coefs.clone(), f.df_den)
                    }
                } else {
                    (f.quad_form, f.cov_unscaled.clone(), f.coefs.clone(), f.df_den)
                };

            // Keep f.sigma2_e from the gene's own REML fit rather than rss(shrunk_lambda)/(N-p),
            // which would systematically bias boundary_var genes downward.
            let mod_var = if prior_df >= 1e6 {
                s0_g
            } else {
                (prior_df * s0_g + d_g * f.sigma2_e) / (prior_df + d_g)
            };

            let mod_f = (quad / q as f64) / mod_var.max(1e-30);

            // Harmonic decomposition preserving Satterthwaite's between-subject df penalty
            // even when prior_df is very large (homogeneous residual variances).
            let inv_between =
                (1.0 / df_den_eff.max(1.0) - 1.0 / f.df_resid.max(1.0)).max(0.0);
            let total_df_den = if inv_between <= 1e-12 {
                if prior_df >= 1e6 {
                    f64::INFINITY
                } else {
                    f.df_within.max(1.0) + prior_df
                }
            } else {
                let df_between = 1.0 / inv_between;
                let d0_u_eff = if cfg.shrink_random_effect && prior_lambda > 0.0 {
                    cfg.random_effect_prior_df.max(0.0).min(df_between)
                } else {
                    0.0
                };
                let eff_between = df_between + d0_u_eff;
                let inv_within = if prior_df >= 1e6 {
                    0.0
                } else {
                    1.0 / (f.df_within.max(1.0) + prior_df)
                };
                1.0 / (1.0 / eff_between + inv_within)
            };

            let mod_p = f_sf(mod_f, q as f64, total_df_den);
            let scaled_cov: Vec<f64> = cov_unscaled_slice.iter().map(|&c| c * mod_var).collect();
            (mod_f, mod_p, mod_var, scaled_cov, coefs_eff)
        })
        .collect();

    let mut mod_f_stat = Vec::with_capacity(n_genes);
    let mut mod_pval = Vec::with_capacity(n_genes);
    let mut mod_var = Vec::with_capacity(n_genes);
    for (g, (fstat, pval, mv, scov, coefs_g)) in per_gene.into_iter().enumerate() {
        mod_f_stat.push(fstat);
        mod_pval.push(pval);
        mod_var.push(mv);
        mod_coef_cov[g * p * p..(g + 1) * p * p].copy_from_slice(&scov);
        mod_coefs[g * p..(g + 1) * p].copy_from_slice(&coefs_g);
    }
    let mod_qval = bh_fdr(&mod_pval);

    Ok(EbSummary {
        prior_df,
        prior_var: prior_var_summary,
        consensus_icc,
        mod_f_stat,
        mod_pval,
        mod_qval,
        mod_var,
        mod_coef_cov,
        mod_coefs,
    })
}

/// Apply Empirical Bayes variance moderation (optionally observation-weighted)
/// while keeping raw REML estimates in `fits` untouched for parity verification.
#[allow(clippy::too_many_arguments)]
pub fn apply_eb_moderation_weighted_with_shared(
    fits: &[GeneRemlFit],
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    weights: Option<MatrixView<'_>>,
    shared: &SharedDesignStats,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &EbConfig,
) -> Result<EbSummary, LtxError> {
    apply_eb_moderation_weighted_cached(
        fits,
        y,
        x,
        weights,
        shared,
        None,
        subject_ids,
        contrast,
        q,
        cfg,
    )
}

/// Unweighted EB moderation wrapper delegating to `apply_eb_moderation_weighted_with_shared`.
#[allow(clippy::too_many_arguments)]
pub fn apply_eb_moderation_with_shared(
    fits: &[GeneRemlFit],
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    shared: &SharedDesignStats,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &EbConfig,
) -> Result<EbSummary, LtxError> {
    apply_eb_moderation_weighted_with_shared(fits, y, x, None, shared, subject_ids, contrast, q, cfg)
}

/// Public Empirical Bayes moderation API.
pub fn apply_eb_moderation(
    fits: &[GeneRemlFit],
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &EbConfig,
) -> Result<EbSummary, LtxError> {
    let max_sid = subject_ids.iter().copied().max().unwrap_or(0);
    let n_total_subjects = if y.nrows() == 0 { 0 } else { max_sid + 1 };
    let shared = SharedDesignStats::build(x, subject_ids, n_total_subjects);
    apply_eb_moderation_with_shared(fits, y, x, &shared, subject_ids, contrast, q, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{ChiSquared, Distribution, Uniform};

    #[test]
    fn test_smyth_prior_recovery() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let true_d0 = 6.0;
        let true_s02 = 0.25;
        let d_g = 12.0;
        let chi_d0 = ChiSquared::new(true_d0).unwrap();
        let chi_dg = ChiSquared::new(d_g).unwrap();

        let mut vars = Vec::with_capacity(500);
        let mut dfs = Vec::with_capacity(500);
        for _ in 0..500 {
            let sig2 = true_d0 * true_s02 / chi_d0.sample(&mut rng);
            let s2 = sig2 * chi_dg.sample(&mut rng) / d_g;
            vars.push(s2);
            dfs.push(d_g);
        }
        let (d0_hat, s02_hat) = estimate_smyth_prior(&vars, &dfs);
        assert!((d0_hat - true_d0).abs() < 2.0, "d0_hat={d0_hat}");
        assert!((s02_hat - true_s02).abs() < 0.08, "s02_hat={s02_hat}");
    }

    #[test]
    fn test_trended_smyth_prior_tracks_heteroscedasticity() {
        let mut rng = ChaCha8Rng::seed_from_u64(88);
        let uni = Uniform::new(1.0, 11.0);
        let chi_dg = ChiSquared::new(16.0).unwrap();
        let n = 400;
        let mut means = Vec::with_capacity(n);
        let mut vars = Vec::with_capacity(n);
        let mut dfs = vec![16.0; n];
        for _ in 0..n {
            let mu: f64 = uni.sample(&mut rng);
            // Decreasing variance with expression (RNA-seq log2 TPM trend).
            let true_s2 = (-0.25 * mu).exp() * 0.8;
            let s2 = true_s2 * chi_dg.sample(&mut rng) / 16.0;
            means.push(mu);
            vars.push(s2);
        }
        dfs[0] = 16.0;
        let (d0, s02_vec, _) = estimate_trended_smyth_prior(&vars, &dfs, &means);
        assert!(d0 > 2.0, "expected strong prior_df after removing trend, got {d0}");
        let low_avg: f64 = s02_vec
            .iter()
            .zip(means.iter())
            .filter(|(_, &m)| m < 3.0)
            .map(|(&s, _)| s)
            .sum::<f64>();
        let low_cnt = means.iter().filter(|&&m| m < 3.0).count() as f64;
        let high_avg: f64 = s02_vec
            .iter()
            .zip(means.iter())
            .filter(|(_, &m)| m > 9.0)
            .map(|(&s, _)| s)
            .sum::<f64>();
        let high_cnt = means.iter().filter(|&&m| m > 9.0).count() as f64;
        assert!(low_avg / low_cnt > 3.0 * (high_avg / high_cnt));
    }

    #[test]
    fn test_smyth_prior_robust_resists_outliers() {
        let mut rng = ChaCha8Rng::seed_from_u64(101);
        let true_d0 = 6.0;
        let true_s02 = 0.25;
        let d_g = 12.0;
        let chi_d0 = ChiSquared::new(true_d0).unwrap();
        let chi_dg = ChiSquared::new(d_g).unwrap();

        let mut vars = Vec::with_capacity(515);
        let mut dfs = vec![d_g; 515];
        for _ in 0..500 {
            let sig2 = true_d0 * true_s02 / chi_d0.sample(&mut rng);
            vars.push(sig2 * chi_dg.sample(&mut rng) / d_g);
        }
        // Inject 15 extreme hypervariable outlier genes (100x variance)
        for d_item in dfs.iter_mut().take(515).skip(500) {
            vars.push(25.0);
            *d_item = d_g;
        }
        let (d0_classic, _) = estimate_smyth_prior_opts(&vars, &dfs, false);
        let (d0_robust, _) = estimate_smyth_prior_opts(&vars, &dfs, true);
        assert!(d0_robust > 3.0, "expected robust d0 > 3.0, got {d0_robust} (classic={d0_classic})");
        assert!(d0_robust > d0_classic * 1.5, "robust={d0_robust} should resist outliers vs classic={d0_classic}");
    }

    #[test]
    fn test_eb_boundary_var_gets_between_subject_df() {
        use crate::reml::fit_reml_batch_with_shared;
        use crate::MatrixLayout;
        use rand_distr::Normal;

        let mut rng = ChaCha8Rng::seed_from_u64(202);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 12;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0];
        let n_obs = n_subj * t_pts.len();
        let n_genes = 20;
        let mut x_data = Vec::with_capacity(n_obs * 4);
        let mut sids = Vec::with_capacity(n_obs);
        for s in 0..n_subj {
            let g = if s < n_subj / 2 { 0.0 } else { 1.0 };
            for &t in &t_pts {
                x_data.extend_from_slice(&[1.0, g, t, g * t]);
                sids.push(s);
            }
        }
        let mut y_data = Vec::with_capacity(n_obs * n_genes);
        for gene in 0..n_genes {
            for s in 0..n_subj {
                let g = if s < n_subj / 2 { 0.0 } else { 1.0 };
                // Genes 0..17 have strong random intercept (high ICC); genes 18..19 are pure alternating (boundary_var)
                let u = if gene < 18 { 2.0 * normal.sample(&mut rng) } else { 0.0 };
                let g_eff = if gene == 18 { 3.0 * g } else { 0.0 };
                for (k, &t) in t_pts.iter().enumerate() {
                    let alt = if gene >= 18 {
                        if k % 2 == 0 { 0.8 } else { -0.8 }
                    } else {
                        0.0
                    };
                    y_data.push(1.0 + g_eff + 0.1 * t + u + alt + 0.4 * normal.sample(&mut rng));
                }
            }
        }
        let x = MatrixView::new(&x_data, n_obs, 4, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, n_genes, MatrixLayout::ColMajor).unwrap();
        let contrast = [0.0, 1.0, 0.0, 0.0]; // between-subject group effect
        let rcfg = crate::reml::RemlConfig {
            min_subjects_per_group: 6,
            n_groups: 2,
            ..Default::default()
        };
        let (fits, shared) = fit_reml_batch_with_shared(y, x, &sids, &contrast, 1, &rcfg).unwrap();
        assert!(fits[18].boundary_var, "expected gene 18 to be boundary_var");

        let ecfg = EbConfig {
            enabled: true,
            shrink_random_effect: true,
            eb_trend: false,
            robust: true,
            random_effect_prior_df: 4.0,
            n_groups: 2,
        };
        let eb_res = apply_eb_moderation_weighted_cached(
            &fits, y, x, None, &shared, None, &sids, &contrast, 1, &ecfg,
        )
        .unwrap();
        // Compare boundary_var gene p-value with and without shrinkage: shrunk_lambda > 0 must lower effective df_den
        // (so under identical F, p-val is larger than infinite/df_resid df).
        let p_eb = eb_res.mod_pval[18];
        let f_eb = eb_res.mod_f_stat[18];
        let p_if_unconstrained = f_sf(f_eb, 1.0, fits[18].df_resid);
        assert!(
            p_eb > p_if_unconstrained || f_eb < 1e-6,
            "boundary_var gene must retain between-subject df constraint: p_eb={p_eb}, p_unconstrained={p_if_unconstrained}, f_eb={f_eb}"
        );
    }
}
