use crate::math::{bh_fdr, mix_seed};
use crate::reml::{
    contrast_quad_from_solve, optimize_lambda, GeneStatsView, OwnedGeneStats, SharedDesignStats,
};
use crate::{LtxError, MatrixLayout, MatrixView};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Output of deterministic subject-block permutation resampling.
#[derive(Debug, Clone)]
pub struct PermutationResult {
    pub obs_stat: Vec<f64>,
    pub perm_pval: Vec<f64>,
    pub perm_qval: Vec<f64>,
}

/// Build the full design matrix `[x_base, I(group == g) * time_basis for g in 1..n_groups]`.
fn build_permuted_design(
    x_base: MatrixView<'_>,
    time_basis: MatrixView<'_>,
    subject_ids: &[usize],
    subject_groups: &[usize],
    n_groups: usize,
) -> Vec<f64> {
    let n = x_base.nrows();
    let p_base = x_base.ncols();
    let p_tb = time_basis.ncols();
    let p_total = p_base + (n_groups - 1) * p_tb;
    let mut out = vec![0.0; n * p_total];
    for r in 0..n {
        let row_out = &mut out[r * p_total..(r + 1) * p_total];
        for (c, out_c) in row_out.iter_mut().enumerate().take(p_base) {
            *out_c = x_base.get(r, c);
        }
        let g = subject_groups[subject_ids[r]];
        if g > 0 && g < n_groups {
            let offset = p_base + (g - 1) * p_tb;
            for c in 0..p_tb {
                row_out[offset + c] = time_basis.get(r, c);
            }
        }
    }
    out
}

/// Build the null design matrix for `interaction_only=true`:
/// `[x_base, I(obs_group == g) * 1.0 for g in 1..n_groups]`.
fn build_null_with_group_intercepts(
    x_base: MatrixView<'_>,
    subject_ids: &[usize],
    obs_groups: &[usize],
    n_groups: usize,
) -> Vec<f64> {
    let n = x_base.nrows();
    let p_base = x_base.ncols();
    let p_null = p_base + (n_groups - 1);
    let mut out = vec![0.0; n * p_null];
    for r in 0..n {
        let row_out = &mut out[r * p_null..(r + 1) * p_null];
        for (c, out_c) in row_out.iter_mut().enumerate().take(p_base) {
            *out_c = x_base.get(r, c);
        }
        let g = obs_groups[subject_ids[r]];
        if g > 0 && g < n_groups {
            row_out[p_base + (g - 1)] = 1.0;
        }
    }
    out
}

/// Build the permuted design for `interaction_only=true`, keeping observed group
/// main-effect intercepts fixed in column 0 of each `p_tb`-wide group block while
/// permuting only the group:time interaction columns `1..p_tb`.
fn build_interaction_permuted_design(
    x_base: MatrixView<'_>,
    time_basis: MatrixView<'_>,
    subject_ids: &[usize],
    obs_groups: &[usize],
    perm_groups: &[usize],
    n_groups: usize,
) -> Vec<f64> {
    let n = x_base.nrows();
    let p_base = x_base.ncols();
    let p_tb = time_basis.ncols();
    let p_total = p_base + (n_groups - 1) * p_tb;
    let mut out = vec![0.0; n * p_total];
    for r in 0..n {
        let row_out = &mut out[r * p_total..(r + 1) * p_total];
        for (c, out_c) in row_out.iter_mut().enumerate().take(p_base) {
            *out_c = x_base.get(r, c);
        }
        let sid = subject_ids[r];
        let g_obs = obs_groups[sid];
        if g_obs > 0 && g_obs < n_groups {
            row_out[p_base + (g_obs - 1) * p_tb] = 1.0;
        }
        let g_perm = perm_groups[sid];
        if g_perm > 0 && g_perm < n_groups {
            let offset = p_base + (g_perm - 1) * p_tb;
            for c in 1..p_tb {
                row_out[offset + c] = time_basis.get(r, c);
            }
        }
    }
    out
}

/// Build contrast selecting either all group + group:time columns (omnibus)
/// or only group:time interaction columns (skipping the first column of each `p_tb`-wide block).
fn build_contrast(p_base: usize, p_tb: usize, n_groups: usize, interaction_only: bool) -> (Vec<f64>, usize) {
    let p_total = p_base + (n_groups - 1) * p_tb;
    let mut cols = Vec::new();
    for g in 1..n_groups {
        let offset = p_base + (g - 1) * p_tb;
        let start = if interaction_only { 1 } else { 0 };
        for k in start..p_tb {
            cols.push(offset + k);
        }
    }
    let q = cols.len();
    let mut k = vec![0.0; q * p_total];
    for (row_i, &col_i) in cols.iter().enumerate() {
        k[row_i * p_total + col_i] = 1.0;
    }
    (k, q)
}

struct PermDesignCtx<'a> {
    shared: &'a SharedDesignStats,
    x_view: MatrixView<'a>,
    subject_ids: &'a [usize],
    n_total_subjects: usize,
    contrast: &'a [f64],
    q: usize,
}

/// Compute GLS F-statistic at pre-estimated null `lambda_0` via a `p x q` solve (no `p x p` inversion).
fn gls_f_from_shared(
    ctx: &PermDesignCtx<'_>,
    y_col: &[f64],
    w_col: Option<&[f64]>,
    y_finite: bool,
    lambda0: f64,
) -> f64 {
    let p_total = ctx.shared.p;
    if w_col.is_none() && ctx.shared.x_finite && y_finite {
        if y_col.len() <= p_total {
            return f64::NAN;
        }
        let stats = GeneStatsView::from_shared(ctx.shared, y_col);
        let Some(sc) = stats.solve_core(lambda0) else {
            return f64::NAN;
        };
        let Some(quad) = contrast_quad_from_solve(&sc.beta, &sc.llt, p_total, ctx.contrast, ctx.q)
        else {
            return f64::NAN;
        };
        let df_resid = (stats.n_obs() - p_total) as f64;
        let sigma2_e = sc.rss / df_resid.max(1.0);
        (quad / ctx.q as f64) / sigma2_e.max(1e-30)
    } else {
        let owned = match w_col {
            Some(wc) => OwnedGeneStats::build_weighted(
                ctx.x_view,
                y_col,
                wc,
                ctx.subject_ids,
                ctx.n_total_subjects,
            ),
            None => OwnedGeneStats::build(ctx.x_view, y_col, ctx.subject_ids, ctx.n_total_subjects),
        };
        if owned.y_valid.len() <= p_total {
            return f64::NAN;
        }
        let stats = owned.as_view();
        let Some(sc) = stats.solve_core(lambda0) else {
            return f64::NAN;
        };
        let Some(quad) = contrast_quad_from_solve(&sc.beta, &sc.llt, p_total, ctx.contrast, ctx.q)
        else {
            return f64::NAN;
        };
        let df_resid = (stats.n_obs() - p_total) as f64;
        let sigma2_e = sc.rss / df_resid.max(1.0);
        (quad / ctx.q as f64) / sigma2_e.max(1e-30)
    }
}

/// Deterministic `rayon`-parallelized subject-block permutation test with optional precision weights.
///
/// Bit-for-bit invariant to `num_threads`. Shares `SharedDesignStats` across all genes
/// within each permutation and solves against `K'` (`p x q`) without inverting `A`.
#[allow(clippy::too_many_arguments)]
pub fn run_subject_block_permutations_weighted(
    y: MatrixView<'_>,
    x_base: MatrixView<'_>,
    time_basis: MatrixView<'_>,
    subject_ids: &[usize],
    subject_groups: &[usize],
    n_groups: usize,
    n_permutations: usize,
    seed: u64,
    interaction_only: bool,
    num_threads: Option<usize>,
    weights: Option<MatrixView<'_>>,
) -> Result<PermutationResult, LtxError> {
    let n = y.nrows();
    let n_genes = y.ncols();
    let p_base = x_base.ncols();
    let p_tb = time_basis.ncols();
    if x_base.nrows() != n || time_basis.nrows() != n {
        return Err(LtxError::DimensionMismatch(
            "x_base and time_basis must have the same number of rows as y".into(),
        ));
    }
    if let Some(w_mat) = weights {
        if w_mat.nrows() != n || w_mat.ncols() != n_genes {
            return Err(LtxError::DimensionMismatch(format!(
                "weights shape ({}, {}) must match y shape ({}, {})",
                w_mat.nrows(),
                w_mat.ncols(),
                n,
                n_genes
            )));
        }
    }
    if subject_ids.len() != n {
        return Err(LtxError::DimensionMismatch(
            "subject_ids length must match y.nrows()".into(),
        ));
    }
    if n_groups < 2 {
        return Err(LtxError::InvalidInput("n_groups must be >= 2".into()));
    }
    if interaction_only && p_tb < 2 {
        return Err(LtxError::InvalidInput(
            "time_basis must have at least 2 columns for interaction_only=true".into(),
        ));
    }
    if n_permutations == 0 {
        return Err(LtxError::InvalidInput(
            "n_permutations must be >= 1".into(),
        ));
    }
    let n_subj = subject_groups.len();
    if subject_ids.iter().any(|&s| s >= n_subj) {
        return Err(LtxError::InvalidInput(
            "subject_ids contains index >= subject_groups.len()".into(),
        ));
    }

    let p_total = p_base + (n_groups - 1) * p_tb;
    let (contrast, q) = build_contrast(p_base, p_tb, n_groups, interaction_only);

    let compute = || -> PermutationResult {
        enum ColMatrix<'a> {
            Borrowed(MatrixView<'a>),
            Owned(Vec<Vec<f64>>),
        }
        impl<'a> ColMatrix<'a> {
            fn from_view(v: MatrixView<'a>) -> Self {
                if v.layout() == MatrixLayout::ColMajor {
                    ColMatrix::Borrowed(v)
                } else {
                    let nrows = v.nrows();
                    let cols = (0..v.ncols())
                        .map(|g| {
                            let mut col = vec![0.0; nrows];
                            v.copy_col_into(g, &mut col);
                            col
                        })
                        .collect();
                    ColMatrix::Owned(cols)
                }
            }
            #[inline]
            fn col(&self, g: usize) -> &[f64] {
                match self {
                    ColMatrix::Borrowed(v) => {
                        let nrows = v.nrows();
                        let start = g * nrows;
                        &v.data()[start..start + nrows]
                    }
                    ColMatrix::Owned(cols) => &cols[g],
                }
            }
        }

        let y_cols = ColMatrix::from_view(y);
        let w_cols = weights.map(ColMatrix::from_view);
        let y_finite: Vec<bool> = (0..n_genes)
            .map(|g| y_cols.col(g).iter().all(|v| v.is_finite()))
            .collect();

        // Step 1: Shared null design stats + REML lambda_0 per gene.
        // For interaction_only=true, include observed group main-effect intercepts in the
        // null model so a constant group offset does not inflate lambda_0.
        let x_null_data: Option<Vec<f64>> = if interaction_only {
            Some(build_null_with_group_intercepts(
                x_base,
                subject_ids,
                subject_groups,
                n_groups,
            ))
        } else {
            None
        };
        let x_null_view: MatrixView<'_> = match x_null_data.as_deref() {
            Some(buf) => MatrixView::new(buf, n, p_base + (n_groups - 1), MatrixLayout::RowMajor).unwrap(),
            None => x_base,
        };
        let shared_base = SharedDesignStats::build(x_null_view, subject_ids, n_subj);
        let lambda0: Vec<f64> = (0..n_genes)
            .into_par_iter()
            .map(|g| {
                let y_col = y_cols.col(g);
                let wc = w_cols.as_ref().map(|cols| cols.col(g));
                if wc.is_none() && shared_base.x_finite && y_finite[g] {
                    if y_col.len() < p_total + 2 {
                        return f64::NAN;
                    }
                    let mean: f64 = y_col.iter().sum::<f64>() / y_col.len() as f64;
                    let ss: f64 = y_col.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    if ss <= 1e-12 || !ss.is_finite() {
                        return f64::NAN;
                    }
                    let stats = GeneStatsView::from_shared(&shared_base, y_col);
                    optimize_lambda(&stats).0
                } else {
                    let owned = match wc {
                        Some(w) => OwnedGeneStats::build_weighted(
                            x_null_view,
                            y_col,
                            w,
                            subject_ids,
                            n_subj,
                        ),
                        None => OwnedGeneStats::build(x_null_view, y_col, subject_ids, n_subj),
                    };
                    if owned.y_valid.len() < p_total + 2 {
                        return f64::NAN;
                    }
                    let mean: f64 =
                        owned.y_valid.iter().sum::<f64>() / owned.y_valid.len() as f64;
                    let ss: f64 = owned
                        .y_valid
                        .iter()
                        .map(|&v| (v - mean) * (v - mean))
                        .sum();
                    if ss <= 1e-12 || !ss.is_finite() {
                        return f64::NAN;
                    }
                    let stats = owned.as_view();
                    optimize_lambda(&stats).0
                }
            })
            .collect();

        // Step 2: Shared observed design stats + GLS F-statistics.
        let x_obs_data =
            build_permuted_design(x_base, time_basis, subject_ids, subject_groups, n_groups);
        let x_obs_view = MatrixView::new(&x_obs_data, n, p_total, MatrixLayout::RowMajor).unwrap();
        let shared_obs = SharedDesignStats::build(x_obs_view, subject_ids, n_subj);
        let ctx_obs = PermDesignCtx {
            shared: &shared_obs,
            x_view: x_obs_view,
            subject_ids,
            n_total_subjects: n_subj,
            contrast: &contrast,
            q,
        };
        let obs_stat: Vec<f64> = (0..n_genes)
            .into_par_iter()
            .map(|g| {
                let lam = lambda0[g];
                if !lam.is_finite() {
                    return f64::NAN;
                }
                let wc = w_cols.as_ref().map(|cols| cols.col(g));
                gls_f_from_shared(&ctx_obs, y_cols.col(g), wc, y_finite[g], lam)
            })
            .collect();

        // Step 3: Parallel subject-block permutations sharing `shared_perm` across all genes.
        let exceed_counts: Vec<u32> = (0..n_permutations)
            .into_par_iter()
            .map(|b| {
                let mut rng = ChaCha8Rng::seed_from_u64(mix_seed(seed, b as u64));
                let mut perm_groups = subject_groups.to_vec();
                for i in (1..perm_groups.len()).rev() {
                    let j = rng.gen_range(0..=i);
                    perm_groups.swap(i, j);
                }
                let x_perm_data = if interaction_only {
                    build_interaction_permuted_design(
                        x_base,
                        time_basis,
                        subject_ids,
                        subject_groups,
                        &perm_groups,
                        n_groups,
                    )
                } else {
                    build_permuted_design(x_base, time_basis, subject_ids, &perm_groups, n_groups)
                };
                let x_perm_view =
                    MatrixView::new(&x_perm_data, n, p_total, MatrixLayout::RowMajor).unwrap();
                let shared_perm = SharedDesignStats::build(x_perm_view, subject_ids, n_subj);
                let ctx_perm = PermDesignCtx {
                    shared: &shared_perm,
                    x_view: x_perm_view,
                    subject_ids,
                    n_total_subjects: n_subj,
                    contrast: &contrast,
                    q,
                };

                let mut counts = vec![0u32; n_genes];
                for g in 0..n_genes {
                    let obs = obs_stat[g];
                    let lam = lambda0[g];
                    if !obs.is_finite() || !lam.is_finite() {
                        continue;
                    }
                    let wc = w_cols.as_ref().map(|cols| cols.col(g));
                    let f_perm = gls_f_from_shared(&ctx_perm, y_cols.col(g), wc, y_finite[g], lam);
                    if f_perm.is_finite() && f_perm >= obs - 1e-12 {
                        counts[g] = 1;
                    }
                }
                counts
            })
            .reduce(
                || vec![0u32; n_genes],
                |mut acc, local| {
                    for (a, l) in acc.iter_mut().zip(local.iter()) {
                        *a += *l;
                    }
                    acc
                },
            );

        let denom = n_permutations as f64 + 1.0;
        let perm_pval: Vec<f64> = (0..n_genes)
            .map(|g| {
                if obs_stat[g].is_finite() {
                    (1.0 + exceed_counts[g] as f64) / denom
                } else {
                    f64::NAN
                }
            })
            .collect();
        let perm_qval = bh_fdr(&perm_pval);

        PermutationResult {
            obs_stat,
            perm_pval,
            perm_qval,
        }
    };

    if let Some(threads) = num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map_err(|e| LtxError::InvalidInput(format!("failed to build rayon pool: {e}")))?;
        Ok(pool.install(compute))
    } else {
        Ok(compute())
    }
}

/// Unweighted deterministic subject-block permutation wrapper.
#[allow(clippy::too_many_arguments)]
pub fn run_subject_block_permutations(
    y: MatrixView<'_>,
    x_base: MatrixView<'_>,
    time_basis: MatrixView<'_>,
    subject_ids: &[usize],
    subject_groups: &[usize],
    n_groups: usize,
    n_permutations: usize,
    seed: u64,
    interaction_only: bool,
    num_threads: Option<usize>,
) -> Result<PermutationResult, LtxError> {
    run_subject_block_permutations_weighted(
        y,
        x_base,
        time_basis,
        subject_ids,
        subject_groups,
        n_groups,
        n_permutations,
        seed,
        interaction_only,
        num_threads,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn test_permutation_thread_count_invariance() {
        let mut rng = ChaCha8Rng::seed_from_u64(314);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 12;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0];
        let n_obs = n_subj * t_pts.len();
        let n_genes = 15;

        let mut x_base = Vec::with_capacity(n_obs * 2);
        let mut time_basis = Vec::with_capacity(n_obs * 2);
        let mut sids = Vec::with_capacity(n_obs);
        let mut sgroups = Vec::with_capacity(n_subj);
        for s in 0..n_subj {
            sgroups.push(if s < n_subj / 2 { 0 } else { 1 });
            for &t in &t_pts {
                x_base.push(1.0);
                x_base.push(t);
                time_basis.push(1.0);
                time_basis.push(t);
                sids.push(s);
            }
        }
        let mut y_data = Vec::with_capacity(n_obs * n_genes);
        for _g in 0..n_genes {
            for _s in 0..n_subj {
                let u = 0.8 * normal.sample(&mut rng);
                for &t in &t_pts {
                    y_data.push(u + 0.1 * t + 0.5 * normal.sample(&mut rng));
                }
            }
        }

        let y = MatrixView::new(&y_data, n_obs, n_genes, MatrixLayout::ColMajor).unwrap();
        let xb = MatrixView::new(&x_base, n_obs, 2, MatrixLayout::RowMajor).unwrap();
        let tb = MatrixView::new(&time_basis, n_obs, 2, MatrixLayout::RowMajor).unwrap();

        let r1 = run_subject_block_permutations(y, xb, tb, &sids, &sgroups, 2, 100, 42, false, Some(1))
            .unwrap();
        let r4 = run_subject_block_permutations(y, xb, tb, &sids, &sgroups, 2, 100, 42, false, Some(4))
            .unwrap();

        assert_eq!(r1.perm_pval, r4.perm_pval);
        assert_eq!(r1.perm_qval, r4.perm_qval);
        assert_eq!(r1.obs_stat, r4.obs_stat);

        let ri1 = run_subject_block_permutations(y, xb, tb, &sids, &sgroups, 2, 60, 42, true, Some(1))
            .unwrap();
        let ri4 = run_subject_block_permutations(y, xb, tb, &sids, &sgroups, 2, 60, 42, true, Some(4))
            .unwrap();
        assert_eq!(ri1.perm_pval, ri4.perm_pval);
    }

    #[test]
    fn test_weighted_permutations_deterministic() {
        let mut rng = ChaCha8Rng::seed_from_u64(999);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 10;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0];
        let n_obs = n_subj * t_pts.len();
        let n_genes = 8;

        let mut x_base = Vec::with_capacity(n_obs * 2);
        let mut time_basis = Vec::with_capacity(n_obs * 2);
        let mut sids = Vec::with_capacity(n_obs);
        let mut sgroups = Vec::with_capacity(n_subj);
        for s in 0..n_subj {
            sgroups.push(if s < n_subj / 2 { 0 } else { 1 });
            for &t in &t_pts {
                x_base.push(1.0);
                x_base.push(t);
                time_basis.push(1.0);
                time_basis.push(t);
                sids.push(s);
            }
        }
        let mut y_data = Vec::with_capacity(n_obs * n_genes);
        let mut w_data = Vec::with_capacity(n_obs * n_genes);
        for g in 0..n_genes {
            for s in 0..n_subj {
                let u = 0.5 * normal.sample(&mut rng);
                for &t in &t_pts {
                    let sig = if g < 2 && s >= n_subj / 2 { 1.2 * t / 4.0 } else { 0.0 };
                    y_data.push(u + sig + 0.3 * normal.sample(&mut rng));
                    w_data.push(0.5 + 0.5 * t);
                }
            }
        }

        let y = MatrixView::new(&y_data, n_obs, n_genes, MatrixLayout::ColMajor).unwrap();
        let w = MatrixView::new(&w_data, n_obs, n_genes, MatrixLayout::ColMajor).unwrap();
        let xb = MatrixView::new(&x_base, n_obs, 2, MatrixLayout::RowMajor).unwrap();
        let tb = MatrixView::new(&time_basis, n_obs, 2, MatrixLayout::RowMajor).unwrap();

        let r1 = run_subject_block_permutations_weighted(
            y, xb, tb, &sids, &sgroups, 2, 40, 123, false, Some(1), Some(w),
        )
        .unwrap();
        let r4 = run_subject_block_permutations_weighted(
            y, xb, tb, &sids, &sgroups, 2, 40, 123, false, Some(4), Some(w),
        )
        .unwrap();
        assert_eq!(r1.obs_stat, r4.obs_stat);
        assert_eq!(r1.perm_pval, r4.perm_pval);
        assert_eq!(r1.perm_qval, r4.perm_qval);
        assert!(r1.perm_pval.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_permutation_interaction_with_unbalanced_offset() {
        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 16;
        let mut x_base = Vec::new();
        let mut time_basis = Vec::new();
        let mut sids = Vec::new();
        let mut sgroups = Vec::new();
        let mut y_data = Vec::new();

        for s in 0..n_subj {
            let g = if s < n_subj / 2 { 0 } else { 1 };
            sgroups.push(g);
            // Unbalanced timepoints: group 0 sampled early/mid, group 1 mid/late
            let t_pts: &[f64] = if g == 0 {
                &[0.0, 1.0, 2.0, 3.0]
            } else {
                &[1.0, 2.0, 3.0, 4.0]
            };
            let u = 0.6 * normal.sample(&mut rng);
            for &t in t_pts {
                x_base.push(1.0);
                x_base.push(t);
                time_basis.push(1.0);
                time_basis.push(t);
                sids.push(s);
                // Huge constant baseline group offset (+10.0), zero interaction
                y_data.push(10.0 * g as f64 + 0.5 * t + u + 0.3 * normal.sample(&mut rng));
            }
        }
        let n_obs = sids.len();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let xb = MatrixView::new(&x_base, n_obs, 2, MatrixLayout::RowMajor).unwrap();
        let tb = MatrixView::new(&time_basis, n_obs, 2, MatrixLayout::RowMajor).unwrap();

        let res = run_subject_block_permutations(
            y, xb, tb, &sids, &sgroups, 2, 200, 123, true, Some(2),
        )
        .unwrap();
        assert!(
            res.perm_pval[0] > 0.10,
            "pure baseline offset on unbalanced times must not trigger interaction: p={}",
            res.perm_pval[0]
        );
    }
}
