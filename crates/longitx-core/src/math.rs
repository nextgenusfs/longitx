use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor};

/// Digamma function $\psi(x)$ accurate to < 1e-12 for all x > 0.
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut result = 0.0;
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result += x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0))))));
    result
}

/// Trigamma function $\psi_1(x)$ accurate to < 1e-12 for all x > 0.
pub fn trigamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut result = 0.0;
    while x < 8.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    result += inv
        + 0.5 * inv2
        + inv3
            * (1.0 / 6.0
                - inv2
                    * (1.0 / 30.0
                        - inv2
                            * (1.0 / 42.0
                                - inv2
                                    * (1.0 / 30.0
                                        - inv2 * (5.0 / 66.0 - inv2 * (691.0 / 2730.0))))));
    result
}

/// Tetragamma function $\psi_2(x)$ (derivative of trigamma) for Newton updates.
fn tetragamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut result = 0.0;
    while x < 8.0 {
        result -= 2.0 / (x * x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result -= inv2
        + inv2 * inv
        + inv2 * inv2
            * (0.5
                - inv2
                    * (1.0 / 6.0
                        - inv2
                            * (1.0 / 6.0
                                - inv2 * (3.0 / 10.0 - inv2 * (5.0 / 6.0)))));
    result
}

/// Inverse trigamma function $\psi_1^{-1}(y)$ matching `limma::trigammaInverse`.
pub fn inv_trigamma(y: f64) -> f64 {
    if !y.is_finite() || y <= 0.0 {
        return f64::INFINITY;
    }
    if y > 1e7 {
        return 1.0 / y.sqrt();
    }
    if y < 1e-6 {
        return 1.0 / y;
    }
    // Asymptotic initial guess following Smyth (2004) / limma.
    let mut x = 0.5 + 1.0 / y;
    if y > 1.0 {
        x = (1.0 / y).sqrt().max(1e-6);
    }
    for _ in 0..50 {
        let fx = trigamma(x) - y;
        let dfx = tetragamma(x);
        // Since trigamma is convex and strictly decreasing, use the damped/positive Newton step.
        let step = fx / dfx;
        let mut x_new = x - step;
        if x_new <= 0.0 || !x_new.is_finite() {
            x_new = 0.5 * x;
        }
        let rel = (x_new - x).abs() / x.max(1.0);
        x = x_new;
        if rel < 1e-12 || (fx.abs() / y) < 1e-12 {
            break;
        }
    }
    x
}

/// Upper-tail survival function $P(F_{df1, df2} \ge stat)$.
pub fn f_sf(stat: f64, df1: f64, df2: f64) -> f64 {
    if stat.is_nan() || df1.is_nan() || df2.is_nan() || df1 <= 0.0 || df2 <= 0.0 {
        return f64::NAN;
    }
    if stat <= 0.0 {
        return 1.0;
    }
    if stat.is_infinite() {
        return 0.0;
    }
    if !df2.is_finite() || df2 > 1e7 {
        if let Ok(chi2) = ChiSquared::new(df1) {
            return (1.0 - chi2.cdf(stat * df1)).clamp(0.0, 1.0);
        }
        return f64::NAN;
    }
    match FisherSnedecor::new(df1, df2) {
        Ok(dist) => dist.sf(stat).clamp(0.0, 1.0),
        Err(_) => f64::NAN,
    }
}

/// Benjamini-Hochberg FDR adjustment preserving NaN entries in place.
pub fn bh_fdr(pvals: &[f64]) -> Vec<f64> {
    let n = pvals.len();
    let mut out = vec![f64::NAN; n];
    let mut valid: Vec<(usize, f64)> = pvals
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            if p.is_finite() {
                Some((i, p.clamp(0.0, 1.0)))
            } else {
                None
            }
        })
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut running_min = 1.0f64;
    for rank_rev in (0..m).rev() {
        let (idx, p) = valid[rank_rev];
        let rank = (rank_rev + 1) as f64;
        let adj = (p * m as f64 / rank).min(running_min).clamp(0.0, 1.0);
        running_min = adj;
        out[idx] = adj;
    }
    out
}

/// Deterministic SplitMix64 mixing function for per-task RNG seeding.
#[inline]
pub fn mix_seed(master_seed: u64, index: u64) -> u64 {
    let mut z = master_seed.wrapping_add(index.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_digamma_trigamma_known_values() {
        let euler_gamma = 0.5772156649015329;
        assert!((digamma(1.0) + euler_gamma).abs() < 1e-12);
        assert!((digamma(2.0) - (1.0 - euler_gamma)).abs() < 1e-12);
        let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        assert!((trigamma(1.0) - pi2_6).abs() < 1e-12);
        assert!((trigamma(2.0) - (pi2_6 - 1.0)).abs() < 1e-12);
    }

    #[test]
    fn test_inv_trigamma_roundtrip() {
        for &x in &[0.05, 0.2, 0.5, 1.0, 2.5, 10.0, 100.0, 1000.0] {
            let y = trigamma(x);
            let x_hat = inv_trigamma(y);
            assert!(
                (x_hat - x).abs() / x < 1e-10,
                "failed for x={x}: y={y}, x_hat={x_hat}"
            );
        }
    }

    #[test]
    fn test_f_sf_and_bh_fdr() {
        assert!((f_sf(0.0, 3.0, 20.0) - 1.0).abs() < 1e-12);
        assert!(f_sf(100.0, 3.0, 20.0) < 1e-10);
        assert!(f_sf(f64::NAN, 3.0, 20.0).is_nan());
        let p_large_df = f_sf(2.5, 3.0, 1e9);
        assert!(p_large_df > 0.05 && p_large_df < 0.06);

        let pvals = vec![0.01, f64::NAN, 0.04, 0.03, 0.20];
        let q = bh_fdr(&pvals);
        assert!(q[1].is_nan());
        assert!((q[0] - 0.04).abs() < 1e-12);
        assert!((q[3] - 0.05333333333333334).abs() < 1e-12);
        assert!((q[2] - 0.05333333333333334).abs() < 1e-12);
        assert!((q[4] - 0.20).abs() < 1e-12);
    }
}
