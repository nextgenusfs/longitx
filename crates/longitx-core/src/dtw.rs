use crate::{LtxError, MatrixView};
use rayon::prelude::*;

/// Output of DTW-based shape decomposition for a single gene.
#[derive(Debug, Clone)]
pub struct ShapeDecomposition {
    pub dtw_dist: f64,
    pub raw_abc: f64,
    pub amplitude_shift: f64,
    pub signed_amplitude: f64,
    pub phase_lag: f64,
    pub warp_reduction: f64,
    pub lag_profile: Vec<f64>,
}

/// Canonical Sakoe-Chiba band-constrained DTW with squared local cost using O(T * w) banded storage.
///
/// Returns `(sqrt(total_cost), optimal_path)` where `optimal_path` is ordered from
/// `(0, 0)` to `(a.len() - 1, b.len() - 1)`.
pub fn sakoe_chiba_dtw(a: &[f64], b: &[f64], window: usize) -> (f64, Vec<(usize, usize)>) {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return (f64::NAN, Vec::new());
    }
    let w = window.max(n.abs_diff(m)).min(n.max(m));
    let band = 2 * w + 1;
    let idx = |i: usize, j: usize| -> Option<usize> {
        let off = (j as isize) - (i as isize) + (w as isize);
        if off >= 0 && (off as usize) < band {
            Some(i * band + off as usize)
        } else {
            None
        }
    };

    let mut dp = vec![f64::INFINITY; n * band];
    let mut parent = vec![0u8; n * band]; // 1 = diag, 2 = up (i-1, j), 3 = left (i, j-1)

    let d0 = a[0] - b[0];
    dp[idx(0, 0).unwrap()] = d0 * d0;
    for (i, &ai) in a.iter().enumerate() {
        let j_start = i.saturating_sub(w);
        let j_end = (i + w).min(m - 1);
        for (j, &bj) in b.iter().enumerate().take(j_end + 1).skip(j_start) {
            if i == 0 && j == 0 {
                continue;
            }
            let diff = ai - bj;
            let cost = diff * diff;
            let mut best = f64::INFINITY;
            let mut dir = 0u8;
            if i > 0 && j > 0 {
                if let Some(pos) = idx(i - 1, j - 1) {
                    let c = dp[pos];
                    if c < best {
                        best = c;
                        dir = 1;
                    }
                }
            }
            if i > 0 {
                if let Some(pos) = idx(i - 1, j) {
                    let c = dp[pos];
                    if c < best {
                        best = c;
                        dir = 2;
                    }
                }
            }
            if j > 0 {
                if let Some(pos) = idx(i, j - 1) {
                    let c = dp[pos];
                    if c < best {
                        best = c;
                        dir = 3;
                    }
                }
            }
            let cur = idx(i, j).unwrap();
            dp[cur] = cost + best;
            parent[cur] = dir;
        }
    }

    let Some(end_pos) = idx(n - 1, m - 1) else {
        return (f64::INFINITY, Vec::new());
    };
    let total = dp[end_pos];
    if !total.is_finite() {
        return (f64::INFINITY, Vec::new());
    }

    let mut path = Vec::with_capacity(n + m);
    let mut i = n - 1;
    let mut j = m - 1;
    loop {
        path.push((i, j));
        if i == 0 && j == 0 {
            break;
        }
        let Some(cur) = idx(i, j) else {
            break;
        };
        match parent[cur] {
            1 => {
                i -= 1;
                j -= 1;
            }
            2 => i -= 1,
            3 => j -= 1,
            _ => break,
        }
    }
    path.reverse();
    (total.sqrt(), path)
}

fn finite_diff_mag(y: &[f64], t: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut s = vec![0.0; n];
    if n < 2 {
        return s;
    }
    for i in 0..n {
        let deriv = if i == 0 {
            let dt = (t[1] - t[0]).abs().max(1e-12);
            (y[1] - y[0]) / dt
        } else if i == n - 1 {
            let dt = (t[n - 1] - t[n - 2]).abs().max(1e-12);
            (y[n - 1] - y[n - 2]) / dt
        } else {
            let dt = (t[i + 1] - t[i - 1]).abs().max(1e-12);
            (y[i + 1] - y[i - 1]) / dt
        };
        s[i] = deriv.abs();
    }
    s
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 {
        return 0.0;
    }
    let ma = a.iter().sum::<f64>() / n as f64;
    let mb = b.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let da = va - ma;
        let db = vb - mb;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Decompose pairs of group mean trajectories `(curves_a[:, g], curves_b[:, g])`
/// into DTW distance, amplitude shift, slope-weighted signed phase lag, and lag profile.
pub fn decompose_trajectories_batch(
    curves_a: MatrixView<'_>,
    curves_b: MatrixView<'_>,
    time_grid: &[f64],
    window: usize,
) -> Result<Vec<ShapeDecomposition>, LtxError> {
    let t_len = curves_a.nrows();
    let n_genes = curves_a.ncols();
    if curves_b.nrows() != t_len || curves_b.ncols() != n_genes {
        return Err(LtxError::DimensionMismatch(
            "curves_a and curves_b must have identical shapes".into(),
        ));
    }
    if time_grid.len() != t_len {
        return Err(LtxError::DimensionMismatch(format!(
            "time_grid length {} must match curve length {}",
            time_grid.len(),
            t_len
        )));
    }
    if t_len == 0 {
        return Err(LtxError::InvalidInput("empty time_grid".into()));
    }

    let results: Vec<ShapeDecomposition> = (0..n_genes)
        .into_par_iter()
        .map(|g| {
            let mut a = vec![0.0; t_len];
            let mut b = vec![0.0; t_len];
            curves_a.copy_col_into(g, &mut a);
            curves_b.copy_col_into(g, &mut b);

            let valid = a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite());
            if !valid {
                return ShapeDecomposition {
                    dtw_dist: f64::NAN,
                    raw_abc: f64::NAN,
                    amplitude_shift: f64::NAN,
                    signed_amplitude: f64::NAN,
                    phase_lag: f64::NAN,
                    warp_reduction: f64::NAN,
                    lag_profile: vec![f64::NAN; t_len],
                };
            }

            let (raw_dtw, _) = sakoe_chiba_dtw(&a, &b, window);
            let raw_abc = a
                .iter()
                .zip(b.iter())
                .map(|(&va, &vb)| (vb - va).abs())
                .sum::<f64>()
                / t_len as f64;
            let raw_diff_mean = a
                .iter()
                .zip(b.iter())
                .map(|(&va, &vb)| vb - va)
                .sum::<f64>()
                / t_len as f64;

            let min_a = a.iter().copied().fold(f64::INFINITY, f64::min);
            let max_a = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_b = b.iter().copied().fold(f64::INFINITY, f64::min);
            let max_b = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let range_a = max_a - min_a;
            let range_b = max_b - min_b;
            let min_range = range_a.min(range_b);
            let max_range = range_a.max(range_b);

            let is_flat_mismatch =
                min_range < 1e-4 || (max_range > 1e-6 && min_range < 0.15 * max_range);
            // Anti-correlated (inverted) curves represent opposite-direction amplitude shifts,
            // not phase lags; guard against min-max DTW hugging the Sakoe-Chiba boundary.
            let is_inverted = !is_flat_mismatch && pearson_corr(&a, &b) < -0.25;
            let skip_warp = is_flat_mismatch || is_inverted;

            let a_mm_opt: Option<Vec<f64>>;
            let b_mm_opt: Option<Vec<f64>>;
            let path: Vec<(usize, usize)> = if skip_warp {
                a_mm_opt = None;
                b_mm_opt = None;
                (0..t_len).map(|i| (i, i)).collect()
            } else {
                let a_mm: Vec<f64> = a.iter().map(|&v| (v - min_a) / range_a).collect();
                let b_mm: Vec<f64> = b.iter().map(|&v| (v - min_b) / range_b).collect();
                let (_, p) = sakoe_chiba_dtw(&a_mm, &b_mm, window);
                a_mm_opt = Some(a_mm);
                b_mm_opt = Some(b_mm);
                p
            };

            let slope_a = finite_diff_mag(&a, time_grid);
            let slope_b = finite_diff_mag(&b, time_grid);
            let mean_slope = (slope_a.iter().sum::<f64>() + slope_b.iter().sum::<f64>())
                / (2.0 * t_len as f64);
            let eps = (1e-3 * mean_slope).max(1e-12);

            let mut lag_num = 0.0;
            let mut lag_den = 0.0;
            let mut amp_abs = 0.0;
            let mut amp_signed = 0.0;
            let mut warp_mm_sq = 0.0;
            let mut lag_sum_i = vec![0.0; t_len];
            let mut lag_cnt_i = vec![0usize; t_len];

            let raw_mm_rms = match (a_mm_opt.as_deref(), b_mm_opt.as_deref()) {
                (Some(a_mm), Some(b_mm)) => (a_mm
                    .iter()
                    .zip(b_mm.iter())
                    .map(|(&va, &vb)| {
                        let d = vb - va;
                        d * d
                    })
                    .sum::<f64>()
                    / t_len as f64)
                    .sqrt(),
                _ => 0.0,
            };

            for &(i, j) in &path {
                let dt = time_grid[j] - time_grid[i];
                let w = if skip_warp {
                    1.0
                } else {
                    slope_a[i] + slope_b[j] + eps
                };
                lag_num += w * dt;
                lag_den += w;
                let diff = b[j] - a[i];
                amp_abs += diff.abs();
                amp_signed += diff;
                if let (Some(a_mm), Some(b_mm)) = (a_mm_opt.as_deref(), b_mm_opt.as_deref()) {
                    let dm = b_mm[j] - a_mm[i];
                    warp_mm_sq += dm * dm;
                }
                lag_sum_i[i] += dt;
                lag_cnt_i[i] += 1;
            }

            let plen = path.len().max(1) as f64;
            let raw_phase_lag = if skip_warp || lag_den <= 0.0 {
                0.0
            } else {
                lag_num / lag_den
            };
            let raw_signed_amp = raw_diff_mean;
            // Compute warp reduction in min-max normalized shape space (invariant to both
            // additive offsets and multiplicative dynamic-range scaling, matching the space
            // aligned by Sakoe-Chiba DTW).
            let warp_reduction = if !skip_warp && raw_mm_rms > 1e-12 {
                let warp_mm_rms = (warp_mm_sq / plen).max(0.0).sqrt();
                let red = (1.0 - warp_mm_rms / raw_mm_rms).clamp(0.0, 1.0);
                if raw_mm_rms - warp_mm_rms < 0.08 {
                    0.0
                } else {
                    red
                }
            } else {
                0.0
            };

            // Reconciled threshold (0.20) matching Python `shape.py`: when DTW warping barely
            // reduces shape residual error (< 20%), zero out spurious phase lag.
            let low_warp = !skip_warp && warp_reduction < 0.20;
            let phase_lag = if low_warp { 0.0 } else { raw_phase_lag };
            let amplitude_shift = if low_warp { raw_abc } else { amp_abs / plen };
            let signed_amplitude = if low_warp {
                raw_signed_amp
            } else {
                amp_signed / plen
            };
            let lag_profile: Vec<f64> = if low_warp {
                vec![0.0; t_len]
            } else {
                (0..t_len)
                    .map(|i| {
                        if lag_cnt_i[i] > 0 {
                            lag_sum_i[i] / lag_cnt_i[i] as f64
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };

            ShapeDecomposition {
                // RMS DTW distance normalized by sqrt(T) so it is invariant to eval_grid_size.
                dtw_dist: raw_dtw / (t_len as f64).sqrt(),
                raw_abc,
                amplitude_shift,
                signed_amplitude,
                phase_lag,
                warp_reduction,
                lag_profile,
            }
        })
        .collect();

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatrixLayout;

    #[test]
    fn test_dtw_identical_is_zero() {
        let a = vec![0.0, 1.0, 2.0, 1.0, 0.0];
        let (dist, path) = sakoe_chiba_dtw(&a, &a, 2);
        assert!(dist < 1e-12);
        assert_eq!(path, vec![(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]);
    }

    #[test]
    fn test_decompose_pure_shift_vs_amplitude() {
        let t: Vec<f64> = (0..50).map(|i| i as f64 * 10.0 / 49.0).collect();
        let sigmoid = |x: f64| 2.0 / (1.0 + (-1.5 * (x - 5.0)).exp());
        let a0: Vec<f64> = t.iter().map(|&x| sigmoid(x)).collect();
        let b0: Vec<f64> = t.iter().map(|&x| sigmoid(x - 1.5)).collect();
        let a1: Vec<f64> = t.iter().map(|&x| sigmoid(x)).collect();
        let b1: Vec<f64> = t.iter().map(|&x| 2.0 * sigmoid(x)).collect();

        let mut ca = a0.clone();
        ca.extend_from_slice(&a1);
        let mut cb = b0.clone();
        cb.extend_from_slice(&b1);

        let va = MatrixView::new(&ca, 50, 2, MatrixLayout::ColMajor).unwrap();
        let vb = MatrixView::new(&cb, 50, 2, MatrixLayout::ColMajor).unwrap();
        let res = decompose_trajectories_batch(va, vb, &t, 12).unwrap();

        assert!(res[0].phase_lag > 1.0, "got phase_lag={}", res[0].phase_lag);
        assert!(res[0].amplitude_shift < 0.25, "got amp={}", res[0].amplitude_shift);
        assert!(res[0].warp_reduction > 0.7, "got warp_red={}", res[0].warp_reduction);
        assert!(res[1].phase_lag.abs() < 0.2, "got phase_lag={}", res[1].phase_lag);
        assert!(res[1].amplitude_shift > 0.8, "got amp={}", res[1].amplitude_shift);
    }

    #[test]
    fn test_decompose_inverted_curves_not_misclassified_as_lag() {
        let t: Vec<f64> = (0..40).map(|i| i as f64 * 10.0 / 39.0).collect();
        let sigmoid = |x: f64| 2.0 / (1.0 + (-1.2 * (x - 5.0)).exp());
        let a: Vec<f64> = t.iter().map(|&x| sigmoid(x)).collect();
        let b: Vec<f64> = t.iter().map(|&x| 2.0 - sigmoid(x)).collect();

        let va = MatrixView::new(&a, 40, 1, MatrixLayout::ColMajor).unwrap();
        let vb = MatrixView::new(&b, 40, 1, MatrixLayout::ColMajor).unwrap();
        let res = decompose_trajectories_batch(va, vb, &t, 10).unwrap();
        assert_eq!(res[0].phase_lag, 0.0);
        assert_eq!(res[0].warp_reduction, 0.0);
        assert!(res[0].amplitude_shift > 1.0);
    }

    #[test]
    fn test_decompose_low_warp_amplitude_zeros_spurious_lag() {
        // Two monotonic curves with very similar normalized shapes (shifted slightly only
        // due to vertical offset/curvature distortion) where warping fails to explain the gap.
        let t: Vec<f64> = (0..40).map(|i| i as f64 * 10.0 / 39.0).collect();
        let a: Vec<f64> = t.iter().map(|&x| 1.0 + 0.1 * x + 0.02 * (x - 5.0).powi(2)).collect();
        // Large constant vertical offset + slight shape tilt so raw_rms >> any warp benefit.
        let b: Vec<f64> = t
            .iter()
            .zip(a.iter())
            .map(|(&x, &va)| va + 3.0 - 0.04 * x)
            .collect();

        let va = MatrixView::new(&a, 40, 1, MatrixLayout::ColMajor).unwrap();
        let vb = MatrixView::new(&b, 40, 1, MatrixLayout::ColMajor).unwrap();
        let res = decompose_trajectories_batch(va, vb, &t, 10).unwrap();

        assert!(res[0].warp_reduction < 0.15, "got warp_reduction={}", res[0].warp_reduction);
        assert_eq!(res[0].phase_lag, 0.0);
        assert!(res[0].lag_profile.iter().all(|&v| v == 0.0));
        assert!((res[0].amplitude_shift - res[0].raw_abc).abs() < 1e-12);
        assert!(res[0].signed_amplitude > 2.5);
    }

    #[test]
    fn test_decompose_both_amplitude_and_phase_shift() {
        let t: Vec<f64> = (0..50).map(|i| i as f64 * 10.0 / 49.0).collect();
        let sigmoid = |x: f64| 2.0 / (1.0 + (-1.5 * (x - 5.0)).exp());
        let a: Vec<f64> = t.iter().map(|&x| sigmoid(x)).collect();
        let b: Vec<f64> = t.iter().map(|&x| sigmoid(x - 1.5) + 3.0).collect();

        let va = MatrixView::new(&a, 50, 1, MatrixLayout::ColMajor).unwrap();
        let vb = MatrixView::new(&b, 50, 1, MatrixLayout::ColMajor).unwrap();
        let res = decompose_trajectories_batch(va, vb, &t, 12).unwrap();

        assert!(res[0].phase_lag > 1.0, "got phase_lag={}", res[0].phase_lag);
        assert!(res[0].amplitude_shift > 2.5, "got amplitude_shift={}", res[0].amplitude_shift);
        assert!(res[0].warp_reduction > 0.5, "got warp_reduction={}", res[0].warp_reduction);
    }

    #[test]
    fn test_decompose_multiplicative_scaling_plus_phase_shift() {
        let t: Vec<f64> = (0..50).map(|i| i as f64 * 10.0 / 49.0).collect();
        let sigmoid = |x: f64| 1.0 / (1.0 + (-1.5 * (x - 5.0)).exp());
        let a: Vec<f64> = t.iter().map(|&x| sigmoid(x)).collect();
        let b: Vec<f64> = t.iter().map(|&x| 2.5 * sigmoid(x - 1.5) + 1.0).collect();

        let va = MatrixView::new(&a, 50, 1, MatrixLayout::ColMajor).unwrap();
        let vb = MatrixView::new(&b, 50, 1, MatrixLayout::ColMajor).unwrap();
        let res = decompose_trajectories_batch(va, vb, &t, 12).unwrap();

        assert!(res[0].phase_lag > 1.0, "got phase_lag={}", res[0].phase_lag);
        assert!(res[0].amplitude_shift > 1.0, "got amplitude_shift={}", res[0].amplitude_shift);
        assert!(res[0].warp_reduction > 0.5, "got warp_reduction={}", res[0].warp_reduction);
    }
}
