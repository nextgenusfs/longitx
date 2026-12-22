use crate::math::f_sf;
use crate::{GeneStatus, LtxError, MatrixView};
use faer::linalg::solvers::Cholesky;
use faer::prelude::SpSolver;
use faer::Mat;
use rayon::prelude::*;

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
const LOG_LAMBDA_MIN: f64 = -18.420680743952367; // ln(1e-8)
const LOG_LAMBDA_MAX: f64 = 9.210340371976184; // ln(1e4)
const BOUNDARY_LAMBDA_TOL: f64 = 1e-7;
const BOUNDARY_LL_TOL: f64 = 1e-12;

/// Configuration for batch REML fitting.
#[derive(Debug, Clone)]
pub struct RemlConfig {
    pub min_subjects_per_group: usize,
    pub n_groups: usize,
    pub min_expr_mean: f64,
    pub min_var: f64,
    pub compute_satterthwaite: bool,
    pub fixed_effects_only: bool,
}

impl Default for RemlConfig {
    fn default() -> Self {
        Self {
            min_subjects_per_group: 2,
            n_groups: 2,
            min_expr_mean: f64::NEG_INFINITY,
            min_var: 1e-10,
            compute_satterthwaite: true,
            fixed_effects_only: false,
        }
    }
}

/// Per-gene REML fit result.
#[derive(Debug, Clone)]
pub struct GeneRemlFit {
    pub coefs: Vec<f64>,
    pub cov_unscaled: Vec<f64>, // row-major (p x p)
    pub sigma2_e: f64,
    pub sigma2_u: f64,
    pub lambda: f64,
    pub loglik: f64,
    pub raw_f_stat: f64,
    pub raw_pval: f64,
    pub df_num: f64,
    pub df_den: f64,
    pub df_resid: f64,
    pub df_within: f64,
    pub quad_form: f64,
    pub n_obs: usize,
    pub n_subjects: usize,
    pub gene_mean: f64,
    pub boundary_var: bool,
    pub low_expr: bool,
    pub has_missing: bool,
    pub status: GeneStatus,
}

/// Precomputed design-level sufficient statistics shared across all complete genes.
pub struct SharedDesignStats {
    pub n: usize,
    pub p: usize,
    pub x_finite: bool,
    pub subject_groups: Vec<Vec<usize>>, // local subject index -> observation rows
    pub x_row_major: Vec<f64>,           // (n x p) row-major
    pub xtx: Vec<f64>,                   // (p x p) row-major
    pub sx: Vec<f64>,                    // (m x p) row-major
    pub w_sum: Vec<f64>,                 // length m (unweighted: n_i as f64)
}

impl SharedDesignStats {
    pub fn build(x: MatrixView<'_>, subject_ids: &[usize], n_total_subjects: usize) -> Self {
        let n = x.nrows();
        let p = x.ncols();
        let mut x_row_major = Vec::with_capacity(n * p);
        let mut x_finite = true;
        for r in 0..n {
            for c in 0..p {
                let v = x.get(r, c);
                if !v.is_finite() {
                    x_finite = false;
                }
                x_row_major.push(v);
            }
        }

        let mut subj_map = vec![usize::MAX; n_total_subjects];
        let mut subject_groups: Vec<Vec<usize>> = Vec::new();
        for (r, &sid) in subject_ids.iter().enumerate() {
            let g_idx = if subj_map[sid] == usize::MAX {
                let id = subject_groups.len();
                subj_map[sid] = id;
                subject_groups.push(Vec::new());
                id
            } else {
                subj_map[sid]
            };
            subject_groups[g_idx].push(r);
        }

        let m = subject_groups.len();
        let mut xtx = vec![0.0; p * p];
        if x_finite {
            for r in 0..n {
                let xr = &x_row_major[r * p..(r + 1) * p];
                for i in 0..p {
                    let xi = xr[i];
                    for j in i..p {
                        xtx[i * p + j] += xi * xr[j];
                    }
                }
            }
            for i in 0..p {
                for j in 0..i {
                    xtx[i * p + j] = xtx[j * p + i];
                }
            }
        }

        let mut sx = vec![0.0; m * p];
        let mut w_sum = vec![0.0; m];
        for (g, members) in subject_groups.iter().enumerate() {
            w_sum[g] = members.len() as f64;
            if x_finite {
                let sxg = &mut sx[g * p..(g + 1) * p];
                for &r in members {
                    let xr = &x_row_major[r * p..(r + 1) * p];
                    for j in 0..p {
                        sxg[j] += xr[j];
                    }
                }
            }
        }

        Self {
            n,
            p,
            x_finite,
            subject_groups,
            x_row_major,
            xtx,
            sx,
            w_sum,
        }
    }

    #[inline]
    pub fn n_subjects(&self) -> usize {
        self.subject_groups.len()
    }
}

/// Lightweight per-gene sufficient statistics borrowing `SharedDesignStats` (zero design copy).
pub(crate) struct GeneStatsView<'a> {
    pub x_valid: &'a [f64],
    pub y_valid: &'a [f64],
    pub weights: Option<&'a [f64]>,
    pub log_det_d_inv: f64,
    pub subject_groups: &'a [Vec<usize>],
    pub p: usize,
    pub xtx: &'a [f64],
    pub sx: &'a [f64],
    pub w_sum: &'a [f64],
    pub xty: Vec<f64>,
    pub sy: Vec<f64>,
    pub yty: f64,
}

impl<'a> GeneStatsView<'a> {
    pub fn from_shared(shared: &'a SharedDesignStats, y_col: &'a [f64]) -> Self {
        let n = shared.n;
        let p = shared.p;
        let m = shared.n_subjects();
        let mut xty = vec![0.0; p];
        let mut yty = 0.0;
        for (r, &yv) in y_col.iter().enumerate().take(n) {
            yty += yv * yv;
            let xr = &shared.x_row_major[r * p..(r + 1) * p];
            for i in 0..p {
                xty[i] += xr[i] * yv;
            }
        }
        let mut sy = vec![0.0; m];
        for (g, members) in shared.subject_groups.iter().enumerate() {
            let mut s = 0.0;
            for &r in members {
                s += y_col[r];
            }
            sy[g] = s;
        }
        Self {
            x_valid: &shared.x_row_major,
            y_valid: y_col,
            weights: None,
            log_det_d_inv: 0.0,
            subject_groups: &shared.subject_groups,
            p,
            xtx: &shared.xtx,
            sx: &shared.sx,
            w_sum: &shared.w_sum,
            xty,
            sy,
            yty,
        }
    }
}

/// Owned sufficient statistics fallback for genes with missing (`NaN`/`Inf`) observations or precision weights.
pub struct OwnedGeneStats {
    pub x_valid: Vec<f64>,
    pub y_valid: Vec<f64>,
    pub weights: Option<Vec<f64>>,
    pub log_det_d_inv: f64,
    pub subject_groups: Vec<Vec<usize>>,
    pub p: usize,
    pub xtx: Vec<f64>,
    pub sx: Vec<f64>,
    pub w_sum: Vec<f64>,
    pub xty: Vec<f64>,
    pub sy: Vec<f64>,
    pub yty: f64,
}

impl OwnedGeneStats {
    pub fn build(
        x: MatrixView<'_>,
        y_col: &[f64],
        subject_ids: &[usize],
        n_total_subjects: usize,
    ) -> Self {
        Self::build_inner(x, y_col, None, subject_ids, n_total_subjects)
    }

    pub fn build_weighted(
        x: MatrixView<'_>,
        y_col: &[f64],
        w_col: &[f64],
        subject_ids: &[usize],
        n_total_subjects: usize,
    ) -> Self {
        Self::build_inner(x, y_col, Some(w_col), subject_ids, n_total_subjects)
    }

    fn build_inner(
        x: MatrixView<'_>,
        y_col: &[f64],
        w_col: Option<&[f64]>,
        subject_ids: &[usize],
        n_total_subjects: usize,
    ) -> Self {
        let n_all = y_col.len();
        let p = x.ncols();
        let mut y_valid = Vec::with_capacity(n_all);
        let mut x_valid = Vec::with_capacity(n_all * p);
        let mut w_valid = w_col.map(|_| Vec::with_capacity(n_all));
        let mut subj_map = vec![usize::MAX; n_total_subjects];
        let mut subject_groups: Vec<Vec<usize>> = Vec::new();
        let mut log_det_d_inv = 0.0;

        for row in 0..n_all {
            let yv = y_col[row];
            if !yv.is_finite() {
                continue;
            }
            let wr = match w_col {
                Some(wc) => {
                    let wv = wc[row];
                    if !wv.is_finite() || wv <= 0.0 {
                        continue;
                    }
                    wv
                }
                None => 1.0,
            };
            let mut row_ok = true;
            for c in 0..p {
                if !x.get(row, c).is_finite() {
                    row_ok = false;
                    break;
                }
            }
            if !row_ok {
                continue;
            }
            let local_row = y_valid.len();
            y_valid.push(yv);
            if let Some(ref mut wv_vec) = w_valid {
                wv_vec.push(wr);
                log_det_d_inv -= wr.ln();
            }
            for c in 0..p {
                x_valid.push(x.get(row, c));
            }
            let sid = subject_ids[row];
            let g_idx = if subj_map[sid] == usize::MAX {
                let id = subject_groups.len();
                subj_map[sid] = id;
                subject_groups.push(Vec::new());
                id
            } else {
                subj_map[sid]
            };
            subject_groups[g_idx].push(local_row);
        }

        let n = y_valid.len();
        let m = subject_groups.len();
        let mut xtx = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        let mut yty = 0.0;
        for r in 0..n {
            let xr = &x_valid[r * p..(r + 1) * p];
            let yv = y_valid[r];
            let wr = w_valid.as_deref().map_or(1.0, |w| w[r]);
            let wy = wr * yv;
            yty += wy * yv;
            for i in 0..p {
                let xi = xr[i];
                let wxi = wr * xi;
                xty[i] += wxi * yv;
                for j in i..p {
                    xtx[i * p + j] += wxi * xr[j];
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                xtx[i * p + j] = xtx[j * p + i];
            }
        }

        let mut sx = vec![0.0; m * p];
        let mut sy = vec![0.0; m];
        let mut w_sum = vec![0.0; m];
        for (g, members) in subject_groups.iter().enumerate() {
            let sxg = &mut sx[g * p..(g + 1) * p];
            let mut syg = 0.0;
            let mut wsg = 0.0;
            for &r in members {
                let wr = w_valid.as_deref().map_or(1.0, |w| w[r]);
                let xr = &x_valid[r * p..(r + 1) * p];
                for j in 0..p {
                    sxg[j] += wr * xr[j];
                }
                syg += wr * y_valid[r];
                wsg += wr;
            }
            sy[g] = syg;
            w_sum[g] = wsg;
        }

        Self {
            x_valid,
            y_valid,
            weights: w_valid,
            log_det_d_inv,
            subject_groups,
            p,
            xtx,
            sx,
            w_sum,
            xty,
            sy,
            yty,
        }
    }

    pub(crate) fn as_view(&self) -> GeneStatsView<'_> {
        GeneStatsView {
            x_valid: &self.x_valid,
            y_valid: &self.y_valid,
            weights: self.weights.as_deref(),
            log_det_d_inv: self.log_det_d_inv,
            subject_groups: &self.subject_groups,
            p: self.p,
            xtx: &self.xtx,
            sx: &self.sx,
            w_sum: &self.w_sum,
            xty: self.xty.clone(),
            sy: self.sy.clone(),
            yty: self.yty,
        }
    }
}

pub(crate) struct SolveCore {
    pub beta: Vec<f64>,
    pub rss: f64,
    pub log_det_v: f64,
    pub log_det_a: f64,
    pub llt: Cholesky<f64>,
}

pub(crate) struct LambdaEval {
    pub beta: Vec<f64>,
    pub sigma2_e: f64,
    pub loglik: f64,
    pub cov_unscaled: Mat<f64>,
}

impl<'a> GeneStatsView<'a> {
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.y_valid.len()
    }

    #[inline]
    pub fn n_subjects(&self) -> usize {
        self.subject_groups.len()
    }

    /// Build `A(lambda) = X' V^{-1} X`, `b(lambda) = X' V^{-1} y`, `q_lam = y' V^{-1} y`, and `log|V|`.
    fn normal_equations(&self, lambda: f64) -> (Mat<f64>, Vec<f64>, f64, f64) {
        let p = self.p;
        let m = self.n_subjects();
        let mut a = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                a[(i, j)] = self.xtx[i * p + j];
            }
        }
        let mut b = self.xty.clone();
        let mut q_lam = self.yty;
        let mut log_det_v = self.log_det_d_inv;
        if lambda > 0.0 {
            for g in 0..m {
                let ws = self.w_sum[g];
                let denom = 1.0 + ws * lambda;
                let c = lambda / denom;
                log_det_v += denom.ln();
                let sxg = &self.sx[g * p..(g + 1) * p];
                let syg = self.sy[g];
                q_lam -= c * syg * syg;
                for i in 0..p {
                    let sxi = sxg[i];
                    b[i] -= c * sxi * syg;
                    for j in i..p {
                        a[(i, j)] -= c * sxi * sxg[j];
                    }
                }
            }
            for i in 0..p {
                for j in 0..i {
                    a[(i, j)] = a[(j, i)];
                }
            }
        }
        (a, b, q_lam, log_det_v)
    }

    /// Explicit O(N * p) residual quadratic form used only as a cancellation fallback.
    fn explicit_rss(&self, beta: &[f64], lambda: f64) -> f64 {
        let p = self.p;
        let n = self.n_obs();
        let mut rss = 0.0;
        let mut r_vec = vec![0.0; n];
        for r in 0..n {
            let xr = &self.x_valid[r * p..(r + 1) * p];
            let mut pred = 0.0;
            for j in 0..p {
                pred += xr[j] * beta[j];
            }
            let res = self.y_valid[r] - pred;
            r_vec[r] = res;
            let wr = self.weights.map_or(1.0, |w| w[r]);
            rss += wr * res * res;
        }
        if lambda > 0.0 {
            for (g, members) in self.subject_groups.iter().enumerate() {
                let mut sg = 0.0;
                for &r in members {
                    let wr = self.weights.map_or(1.0, |w| w[r]);
                    sg += wr * r_vec[r];
                }
                let ws = self.w_sum[g];
                let c = lambda / (1.0 + ws * lambda);
                rss -= c * sg * sg;
            }
        }
        rss
    }

    /// Fast O(M + p) `RSS(lambda)` via normal equations, with explicit residual fallback if near cancellation.
    #[inline]
    fn fast_rss(&self, beta: &[f64], b: &[f64], q_lam: f64, lambda: f64) -> f64 {
        let mut bt_b = 0.0;
        for i in 0..self.p {
            bt_b += b[i] * beta[i];
        }
        let rss = q_lam - bt_b;
        let scale = self.yty.max(1.0);
        if !rss.is_finite() || rss <= 1e-10 * scale {
            self.explicit_rss(beta, lambda).max(1e-30)
        } else {
            rss
        }
    }

    /// Lightweight solve returning `(beta, rss, log_det_v, log_det_a, llt)` without inverting `A`.
    pub(crate) fn solve_core(&self, lambda: f64) -> Option<SolveCore> {
        let p = self.p;
        let n = self.n_obs();
        if n <= p {
            return None;
        }
        let (a, b, q_lam, log_det_v) = self.normal_equations(lambda);
        let llt = factorize_spd_with_fallback(&a)?;
        let rhs = Mat::from_fn(p, 1, |i, _| b[i]);
        let beta_mat = llt.solve(&rhs);
        let beta: Vec<f64> = (0..p).map(|i| beta_mat[(i, 0)]).collect();
        let l_mat = llt.compute_l();
        let mut log_det_a = 0.0;
        for i in 0..p {
            let d = l_mat[(i, i)];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            log_det_a += d.ln();
        }
        log_det_a *= 2.0;
        let rss = self.fast_rss(&beta, &b, q_lam, lambda);
        Some(SolveCore {
            beta,
            rss,
            log_det_v,
            log_det_a,
            llt,
        })
    }

    /// Compute GLS solution, residual variance, REML log-likelihood, and unscaled `Cov(beta) = A^{-1}`.
    pub(crate) fn eval_at_lambda(&self, lambda: f64) -> Option<LambdaEval> {
        let p = self.p;
        let n = self.n_obs();
        let sc = self.solve_core(lambda)?;
        let df_resid = (n - p) as f64;
        let sigma2_e = sc.rss / df_resid;
        let loglik = -0.5
            * (df_resid * TWO_PI.ln()
                + df_resid
                + df_resid * sigma2_e.ln()
                + sc.log_det_v
                + sc.log_det_a);

        let eye = Mat::from_fn(p, p, |i, j| if i == j { 1.0 } else { 0.0 });
        let cov_unscaled = sc.llt.solve(&eye);
        Some(LambdaEval {
            beta: sc.beta,
            sigma2_e,
            loglik,
            cov_unscaled,
        })
    }

    /// Fast profiled REML log-likelihood at `lambda` (no `A^{-1}`, no per-iteration `r_vec`).
    #[inline]
    fn profile_loglik(&self, lambda: f64) -> f64 {
        let n = self.n_obs();
        let p = self.p;
        if n <= p {
            return f64::NEG_INFINITY;
        }
        let Some(sc) = self.solve_core(lambda) else {
            return f64::NEG_INFINITY;
        };
        if !sc.rss.is_finite() || sc.rss <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let df_resid = (n - p) as f64;
        let sigma2_e = sc.rss / df_resid;
        -0.5 * (df_resid * TWO_PI.ln()
            + df_resid
            + df_resid * sigma2_e.ln()
            + sc.log_det_v
            + sc.log_det_a)
    }
}

fn factorize_spd_with_fallback(a: &Mat<f64>) -> Option<Cholesky<f64>> {
    if let Ok(llt) = a.cholesky(faer::Side::Lower) {
        return Some(llt);
    }
    let p = a.nrows();
    let mut diag_scale = 0.0f64;
    for i in 0..p {
        diag_scale = diag_scale.max(a[(i, i)].abs());
    }
    let base = diag_scale.max(1.0);
    for &eps in &[1e-12, 1e-10, 1e-8] {
        let mut a_reg = a.clone();
        let ridge = eps * base;
        for i in 0..p {
            a_reg[(i, i)] += ridge;
        }
        if let Ok(llt) = a_reg.cholesky(faer::Side::Lower) {
            return Some(llt);
        }
    }
    None
}

/// Compute contrast quadratic form `(K beta)' (K A^{-1} K')^{-1} (K beta)` via
/// a `p x q` solve instead of inverting the full `p x p` normal-equation matrix.
pub(crate) fn contrast_quad_from_solve(
    beta: &[f64],
    llt: &Cholesky<f64>,
    p: usize,
    contrast: &[f64],
    q: usize,
) -> Option<f64> {
    let mut delta = vec![0.0; q];
    for (r, d_out) in delta.iter_mut().enumerate() {
        let kr = &contrast[r * p..(r + 1) * p];
        let mut s = 0.0;
        for (&kv, &bv) in kr.iter().zip(beta.iter()) {
            s += kv * bv;
        }
        *d_out = s;
    }

    let k_t = Mat::from_fn(p, q, |j, r| contrast[r * p + j]);
    let a_inv_kt = llt.solve(&k_t);

    let mut ck = Mat::<f64>::zeros(q, q);
    for r in 0..q {
        let kr = &contrast[r * p..(r + 1) * p];
        for c in r..q {
            let mut s = 0.0;
            for (j, &kv) in kr.iter().enumerate() {
                s += kv * a_inv_kt[(j, c)];
            }
            ck[(r, c)] = s;
            ck[(c, r)] = s;
        }
    }

    let llt_ck = factorize_spd_with_fallback(&ck)?;
    let d_mat = Mat::from_fn(q, 1, |i, _| delta[i]);
    let sol = llt_ck.solve(&d_mat);
    let mut quad = 0.0;
    for (i, &dv) in delta.iter().enumerate() {
        quad += dv * sol[(i, 0)];
    }
    if !quad.is_finite() || quad < 0.0 {
        quad = 0.0;
    }
    Some(quad)
}

pub(crate) fn contrast_from_eval(
    ev: &LambdaEval,
    p: usize,
    contrast: &[f64],
    q: usize,
) -> Option<(f64, Mat<f64>, Vec<f64>)> {
    let mut delta = vec![0.0; q];
    for (r, d_out) in delta.iter_mut().enumerate() {
        let kr = &contrast[r * p..(r + 1) * p];
        let mut s = 0.0;
        for (j, &kv) in kr.iter().enumerate() {
            s += kv * ev.beta[j];
        }
        *d_out = s;
    }

    let mut temp = vec![0.0; q * p];
    for r in 0..q {
        let kr = &contrast[r * p..(r + 1) * p];
        for c in 0..p {
            let mut s = 0.0;
            for (j, &kv) in kr.iter().enumerate() {
                s += kv * ev.cov_unscaled[(j, c)];
            }
            temp[r * p + c] = s;
        }
    }
    let mut ck = Mat::<f64>::zeros(q, q);
    for r in 0..q {
        for c in r..q {
            let kc = &contrast[c * p..(c + 1) * p];
            let mut s = 0.0;
            for (j, &kv) in kc.iter().enumerate() {
                s += temp[r * p + j] * kv;
            }
            ck[(r, c)] = s;
            ck[(c, r)] = s;
        }
    }

    let llt_ck = factorize_spd_with_fallback(&ck)?;
    let d_mat = Mat::from_fn(q, 1, |i, _| delta[i]);
    let sol = llt_ck.solve(&d_mat);
    let mut quad = 0.0;
    for i in 0..q {
        quad += delta[i] * sol[(i, 0)];
    }
    if !quad.is_finite() || quad < 0.0 {
        quad = 0.0;
    }
    Some((quad, ck, delta))
}

fn brent_maximize<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, tol: f64, f: F) -> (f64, f64) {
    let golden = 0.3819660112501051;
    let mut x = a + golden * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d: f64 = 0.0;
    let mut e: f64 = 0.0;

    for _ in 0..100 {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return (x, fx);
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u_cand = x + d;
                if (u_cand - a) < tol2 || (b - u_cand) < tol2 {
                    d = if x < xm { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = golden * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu >= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu >= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu >= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

pub(crate) fn optimize_lambda(stats: &GeneStatsView<'_>) -> (f64, bool) {
    let ll0 = stats.profile_loglik(0.0);
    let n_grid = 33usize;
    let step = (LOG_LAMBDA_MAX - LOG_LAMBDA_MIN) / (n_grid - 1) as f64;
    let mut best_idx = 0usize;
    let mut best_ll = f64::NEG_INFINITY;
    let mut grid_x = Vec::with_capacity(n_grid);
    for i in 0..n_grid {
        let log_l = LOG_LAMBDA_MIN + i as f64 * step;
        grid_x.push(log_l);
        let ll = stats.profile_loglik(log_l.exp());
        if ll > best_ll {
            best_ll = ll;
            best_idx = i;
        }
    }

    let lo = if best_idx == 0 {
        LOG_LAMBDA_MIN
    } else {
        grid_x[best_idx - 1]
    };
    let hi = if best_idx == n_grid - 1 {
        LOG_LAMBDA_MAX
    } else {
        grid_x[best_idx + 1]
    };
    let (opt_log_l, opt_ll) = brent_maximize(lo, hi, 1e-11, |log_l| {
        stats.profile_loglik(log_l.exp())
    });
    let mut best_lambda = opt_log_l.exp();
    let mut final_ll = opt_ll;

    if best_idx == 0 || best_lambda < 1e-5 {
        let (lin_l, lin_ll) = brent_maximize(0.0, 1e-6, 1e-11, |l| stats.profile_loglik(l));
        if lin_ll > final_ll {
            best_lambda = lin_l;
            final_ll = lin_ll;
        }
    }

    if !final_ll.is_finite() || ll0 >= final_ll - BOUNDARY_LL_TOL || best_lambda < BOUNDARY_LAMBDA_TOL {
        (0.0, true)
    } else {
        (best_lambda, false)
    }
}

/// Fai-Cornelius Satterthwaite effective denominator df using the exact analytical expected
/// REML Fisher Information Matrix and exact contrast-covariance derivatives.
/// Strictly positive definite for all `sigma2_e > 0, sigma2_u >= 0` (works accurately off-MLE
/// for `boundary_var` genes and requires zero extra Cholesky solves).
#[allow(clippy::too_many_arguments)]
pub(crate) fn satterthwaite_df(
    stats: &GeneStatsView<'_>,
    sigma2_e: f64,
    sigma2_u: f64,
    contrast: &[f64],
    q: usize,
    ck_unscaled: &Mat<f64>,
    cov_unscaled: &Mat<f64>,
    n_groups: usize,
) -> f64 {
    let df_resid = ((stats.n_obs() as isize) - (stats.p as isize)).max(1) as f64;
    if sigma2_u <= 0.0
        || sigma2_e <= 0.0
        || !sigma2_e.is_finite()
        || !sigma2_u.is_finite()
        || stats.n_subjects() <= n_groups.max(1)
        || df_resid <= 2.0
    {
        return df_resid;
    }

    let p = stats.p;
    let m = stats.n_subjects();
    let lambda = sigma2_u / sigma2_e;

    // Single O(M * p^2) pass accumulating exact expected-information terms:
    //   Q = diag(w_g / (1 + w_g * lambda))
    //   m_u  = X_u' X_u   = sum_g (1 / denom^2) sx_g sx_g'
    //   m_qu = X_u' Q X_u = sum_g (w_g / denom^3) sx_g sx_g'
    let mut tr_q = 0.0;
    let mut tr_q2 = 0.0;
    let mut m_u = Mat::<f64>::zeros(p, p);
    let mut m_qu = Mat::<f64>::zeros(p, p);
    for g in 0..m {
        let ws = stats.w_sum[g];
        let denom = 1.0 + ws * lambda;
        let a_g = ws / denom;
        tr_q += a_g;
        tr_q2 += a_g * a_g;
        let inv_d2 = 1.0 / (denom * denom);
        let c_qu = ws * inv_d2 / denom;
        let sxg = &stats.sx[g * p..(g + 1) * p];
        for i in 0..p {
            let si = sxg[i];
            let wi_u = inv_d2 * si;
            let wi_qu = c_qu * si;
            for j in i..p {
                let sj = sxg[j];
                m_u[(i, j)] += wi_u * sj;
                m_qu[(i, j)] += wi_qu * sj;
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            m_u[(i, j)] = m_u[(j, i)];
            m_qu[(i, j)] = m_qu[(j, i)];
        }
    }

    // mc = m_u * C  (where C = cov_unscaled = (X' H X)^{-1})
    let mut mc = Mat::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for k in 0..p {
                s += m_u[(i, k)] * cov_unscaled[(k, j)];
            }
            mc[(i, j)] = s;
        }
    }

    let mut tr_mc = 0.0;
    let mut tr_mc2 = 0.0;
    let mut tr_mqu_c = 0.0;
    for i in 0..p {
        tr_mc += mc[(i, i)];
        for j in 0..p {
            tr_mc2 += mc[(i, j)] * mc[(j, i)];
            tr_mqu_c += m_qu[(i, j)] * cov_unscaled[(j, i)];
        }
    }

    let t_uu = (tr_q2 - 2.0 * tr_mqu_c + tr_mc2).max(0.0);
    let t_eu = (tr_q - tr_mc) - lambda * t_uu;
    let t_ee = (df_resid - 2.0 * lambda * t_eu - lambda * lambda * t_uu).max(0.0);

    let scale = 0.5 / (sigma2_e * sigma2_e);
    let h_ee = scale * t_ee;
    let h_eu = scale * t_eu;
    let h_uu = scale * t_uu;

    let det = h_ee * h_uu - h_eu * h_eu;
    if !det.is_finite() || det <= 1e-30 || h_ee <= 0.0 || h_uu <= 0.0 {
        return df_resid;
    }
    let v_ee = h_uu / det;
    let v_uu = h_ee / det;
    let v_eu = -h_eu / det;

    // Exact analytical derivatives of Sigma_beta = sigma2_e * C:
    //   d_cov_u = d(Sigma_beta)/d(sigma2_u) = C * m_u * C = C * mc
    //   d_cov_e = d(Sigma_beta)/d(sigma2_e) = C - lambda * d_cov_u
    let mut d_cov_u = Mat::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for k in 0..p {
                s += cov_unscaled[(i, k)] * mc[(k, j)];
            }
            d_cov_u[(i, j)] = s;
        }
    }

    // Project onto contrast K (q x p): d_ck_u = K * d_cov_u * K', d_ck_e = ck_unscaled - lambda * d_ck_u
    let mut temp = vec![0.0; q * p];
    for r in 0..q {
        let kr = &contrast[r * p..(r + 1) * p];
        for c in 0..p {
            let mut s = 0.0;
            for (j, &kv) in kr.iter().enumerate() {
                s += kv * d_cov_u[(j, c)];
            }
            temp[r * p + c] = s;
        }
    }
    let mut d_ck_u = Mat::<f64>::zeros(q, q);
    let mut d_ck_e = Mat::<f64>::zeros(q, q);
    for r in 0..q {
        for c in r..q {
            let kc = &contrast[c * p..(c + 1) * p];
            let mut s = 0.0;
            for (j, &kv) in kc.iter().enumerate() {
                s += temp[r * p + j] * kv;
            }
            let e_val = ck_unscaled[(r, c)] - lambda * s;
            d_ck_u[(r, c)] = s;
            d_ck_u[(c, r)] = s;
            d_ck_e[(r, c)] = e_val;
            d_ck_e[(c, r)] = e_val;
        }
    }

    let ck_scaled = Mat::from_fn(q, q, |i, j| sigma2_e * ck_unscaled[(i, j)]);
    let eig = ck_scaled.selfadjoint_eigendecomposition(faer::Side::Lower);
    let evecs = eig.u();
    let evals = eig.s().column_vector();

    let mut nu_list = Vec::with_capacity(q);
    for mode_i in 0..q {
        let vm = evals[mode_i];
        if !vm.is_finite() || vm <= 0.0 {
            nu_list.push(df_resid);
            continue;
        }
        let quad_form = |a: &Mat<f64>| -> f64 {
            let mut s = 0.0;
            for i in 0..q {
                let pi = evecs[(i, mode_i)];
                for j in 0..q {
                    s += pi * a[(i, j)] * evecs[(j, mode_i)];
                }
            }
            s
        };
        let ge = quad_form(&d_ck_e);
        let gu = quad_form(&d_ck_u);
        let var_vm = ge * ge * v_ee + 2.0 * ge * gu * v_eu + gu * gu * v_uu;
        let min_nu = if q == 1 { 1.01 } else { 2.01 };
        let nu_m = if var_vm.is_finite() && var_vm > 1e-24 {
            (2.0 * vm * vm / var_vm).clamp(min_nu, df_resid)
        } else {
            df_resid
        };
        nu_list.push(nu_m);
    }

    if q == 1 {
        return nu_list[0].clamp(1.0, df_resid);
    }
    let e_sum: f64 = nu_list.iter().map(|&nu| nu / (nu - 2.0)).sum();
    let denom = e_sum - q as f64;
    if denom <= 1e-12 || !denom.is_finite() {
        df_resid
    } else {
        (2.0 * e_sum / denom).clamp(1.0, df_resid)
    }
}

fn fit_single_gene(
    stats: &GeneStatsView<'_>,
    mean: f64,
    var: f64,
    has_missing: bool,
    contrast: &[f64],
    q: usize,
    cfg: &RemlConfig,
) -> GeneRemlFit {
    let p = stats.p;
    let n_obs = stats.n_obs();
    let n_subj = stats.n_subjects();

    let make_low_expr = || GeneRemlFit {
        coefs: vec![f64::NAN; p],
        cov_unscaled: vec![f64::NAN; p * p],
        sigma2_e: f64::NAN,
        sigma2_u: f64::NAN,
        lambda: f64::NAN,
        loglik: f64::NAN,
        raw_f_stat: f64::NAN,
        raw_pval: f64::NAN,
        df_num: q as f64,
        df_den: f64::NAN,
        df_resid: f64::NAN,
        df_within: f64::NAN,
        quad_form: f64::NAN,
        n_obs,
        n_subjects: n_subj,
        gene_mean: mean,
        boundary_var: false,
        low_expr: true,
        has_missing,
        status: GeneStatus::LowExpr,
    };

    if n_obs < p + 2 || !mean.is_finite() || mean < cfg.min_expr_mean || !var.is_finite() || var < cfg.min_var {
        return make_low_expr();
    }

    let (lambda, boundary_var) = if cfg.fixed_effects_only {
        (0.0, false)
    } else {
        optimize_lambda(stats)
    };
    let Some(ev) = stats.eval_at_lambda(lambda) else {
        return make_low_expr();
    };
    let sigma2_e = ev.sigma2_e;
    let sigma2_u = lambda * sigma2_e;
    let df_resid = (n_obs - p) as f64;
    let df_within = if boundary_var || cfg.fixed_effects_only {
        df_resid.max(1.0)
    } else {
        let between = ((n_subj as isize) - (cfg.n_groups as isize)).max(0);
        ((n_obs as isize) - (p as isize) - between).max(1) as f64
    };

    let Some((quad_form, ck_unscaled, _delta)) = contrast_from_eval(&ev, p, contrast, q) else {
        return make_low_expr();
    };
    let df_den = if cfg.compute_satterthwaite && !boundary_var && !cfg.fixed_effects_only {
        satterthwaite_df(
            stats,
            sigma2_e,
            sigma2_u,
            contrast,
            q,
            &ck_unscaled,
            &ev.cov_unscaled,
            cfg.n_groups,
        )
    } else {
        df_resid.max(1.0)
    };
    let raw_f_stat = (quad_form / q as f64) / sigma2_e.max(1e-30);
    let raw_pval = f_sf(raw_f_stat, q as f64, df_den);

    let mut cov_flat = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            cov_flat[i * p + j] = ev.cov_unscaled[(i, j)];
        }
    }

    let status = if boundary_var {
        GeneStatus::BoundaryVar
    } else if cfg.fixed_effects_only || cfg.min_subjects_per_group < 3 {
        GeneStatus::UnderpoweredN
    } else {
        GeneStatus::Ok
    };

    GeneRemlFit {
        coefs: ev.beta,
        cov_unscaled: cov_flat,
        sigma2_e,
        sigma2_u,
        lambda,
        loglik: ev.loglik,
        raw_f_stat,
        raw_pval,
        df_num: q as f64,
        df_den,
        df_resid,
        df_within,
        quad_form,
        n_obs,
        n_subjects: n_subj,
        gene_mean: mean,
        boundary_var,
        low_expr: false,
        has_missing,
        status,
    }
}

pub type CachedBatchFit = (Vec<GeneRemlFit>, SharedDesignStats, Vec<Option<OwnedGeneStats>>);

/// Fit random-intercept REML LMM (optionally observation-weighted) for every gene column in `y`.
/// Also returns `SharedDesignStats` and cached per-gene `OwnedGeneStats` (when weighted) so EB
/// moderation can reuse them without rebuilding `X'WX` / `X'Wy`.
pub fn fit_reml_batch_weighted_cached(
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    weights: Option<MatrixView<'_>>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &RemlConfig,
) -> Result<CachedBatchFit, LtxError> {
    let n = y.nrows();
    let n_genes = y.ncols();
    let p = x.ncols();
    if x.nrows() != n {
        return Err(LtxError::DimensionMismatch(format!(
            "y has {} rows, x has {} rows",
            n,
            x.nrows()
        )));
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
        return Err(LtxError::DimensionMismatch(format!(
            "subject_ids has length {}, expected {}",
            subject_ids.len(),
            n
        )));
    }
    if q == 0 || contrast.len() != q * p {
        return Err(LtxError::DimensionMismatch(format!(
            "contrast must have shape ({}, {}), got {} elements",
            q,
            p,
            contrast.len()
        )));
    }
    let max_sid = subject_ids.iter().copied().max().unwrap_or(0);
    let n_total_subjects = if n == 0 { 0 } else { max_sid + 1 };
    let shared = SharedDesignStats::build(x, subject_ids, n_total_subjects);

    let pairs: Vec<(GeneRemlFit, Option<OwnedGeneStats>)> = (0..n_genes)
        .into_par_iter()
        .map(|g| {
            let mut y_col = vec![0.0; n];
            y.copy_col_into(g, &mut y_col);
            let y_finite = y_col.iter().all(|v| v.is_finite());

            if let Some(w_mat) = weights {
                let mut w_col = vec![0.0; n];
                w_mat.copy_col_into(g, &mut w_col);
                let has_missing = !y_finite
                    || !shared.x_finite
                    || w_col.iter().any(|&w| !w.is_finite() || w <= 0.0);
                let owned =
                    OwnedGeneStats::build_weighted(x, &y_col, &w_col, subject_ids, n_total_subjects);
                let n_obs = owned.y_valid.len();
                let mean = if n_obs > 0 {
                    owned.y_valid.iter().sum::<f64>() / n_obs as f64
                } else {
                    f64::NAN
                };
                let var = if n_obs > 1 {
                    owned
                        .y_valid
                        .iter()
                        .map(|&v| (v - mean) * (v - mean))
                        .sum::<f64>()
                        / (n_obs - 1) as f64
                } else {
                    f64::NAN
                };
                let stats = owned.as_view();
                let fit = fit_single_gene(&stats, mean, var, has_missing, contrast, q, cfg);
                let is_low = fit.low_expr;
                (fit, if is_low { None } else { Some(owned) })
            } else if shared.x_finite && y_finite {
                let n_obs = y_col.len();
                let mean = if n_obs > 0 {
                    y_col.iter().sum::<f64>() / n_obs as f64
                } else {
                    f64::NAN
                };
                let var = if n_obs > 1 {
                    y_col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
                        / (n_obs - 1) as f64
                } else {
                    f64::NAN
                };
                let stats = GeneStatsView::from_shared(&shared, &y_col);
                let fit = fit_single_gene(&stats, mean, var, false, contrast, q, cfg);
                (fit, None)
            } else {
                let owned = OwnedGeneStats::build(x, &y_col, subject_ids, n_total_subjects);
                let n_obs = owned.y_valid.len();
                let mean = if n_obs > 0 {
                    owned.y_valid.iter().sum::<f64>() / n_obs as f64
                } else {
                    f64::NAN
                };
                let var = if n_obs > 1 {
                    owned
                        .y_valid
                        .iter()
                        .map(|&v| (v - mean) * (v - mean))
                        .sum::<f64>()
                        / (n_obs - 1) as f64
                } else {
                    f64::NAN
                };
                let stats = owned.as_view();
                let fit = fit_single_gene(&stats, mean, var, true, contrast, q, cfg);
                (fit, None)
            }
        })
        .collect();

    let mut results = Vec::with_capacity(n_genes);
    let mut cached = Vec::with_capacity(n_genes);
    for (fit, own) in pairs {
        results.push(fit);
        cached.push(own);
    }

    Ok((results, shared, cached))
}

/// Fit random-intercept REML LMM (optionally observation-weighted) for every gene column in `y`.
/// Also returns the precomputed `SharedDesignStats` so EB moderation can reuse it without rebuilding.
pub fn fit_reml_batch_weighted_with_shared(
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    weights: Option<MatrixView<'_>>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &RemlConfig,
) -> Result<(Vec<GeneRemlFit>, SharedDesignStats), LtxError> {
    let (fits, shared, _cached) =
        fit_reml_batch_weighted_cached(y, x, weights, subject_ids, contrast, q, cfg)?;
    Ok((fits, shared))
}

/// Fit random-intercept REML LMM for every gene column in `y` in parallel via `rayon`.
/// Also returns the precomputed `SharedDesignStats` so EB moderation can reuse it without rebuilding.
pub fn fit_reml_batch_with_shared(
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &RemlConfig,
) -> Result<(Vec<GeneRemlFit>, SharedDesignStats), LtxError> {
    fit_reml_batch_weighted_with_shared(y, x, None, subject_ids, contrast, q, cfg)
}

/// Public batch REML API.
pub fn fit_reml_batch(
    y: MatrixView<'_>,
    x: MatrixView<'_>,
    subject_ids: &[usize],
    contrast: &[f64],
    q: usize,
    cfg: &RemlConfig,
) -> Result<Vec<GeneRemlFit>, LtxError> {
    let (fits, _shared) = fit_reml_batch_with_shared(y, x, subject_ids, contrast, q, cfg)?;
    Ok(fits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatrixLayout;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn test_reml_recovers_coefficients_and_variance() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let normal = Normal::new(0.0, 1.0).unwrap();

        let n_subj = 40;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0];
        let n_obs = n_subj * t_pts.len();
        let p = 3;
        let mut x_data = Vec::with_capacity(n_obs * p);
        let mut y_data = Vec::with_capacity(n_obs);
        let mut sids = Vec::with_capacity(n_obs);

        let true_beta = [2.0, 1.5, -0.7];
        let sigma_u = 1.2;
        let sigma_e = 0.5;
        for s in 0..n_subj {
            let g = if s < n_subj / 2 { 0.0 } else { 1.0 };
            let u = sigma_u * normal.sample(&mut rng);
            for &t in &t_pts {
                x_data.push(1.0);
                x_data.push(g);
                x_data.push(t);
                sids.push(s);
                let y = true_beta[0]
                    + true_beta[1] * g
                    + true_beta[2] * t
                    + u
                    + sigma_e * normal.sample(&mut rng);
                y_data.push(y);
            }
        }

        let x = MatrixView::new(&x_data, n_obs, p, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 1.0, 0.0];
        let cfg = RemlConfig {
            min_subjects_per_group: 20,
            ..Default::default()
        };
        let fits = fit_reml_batch(y, x, &sids, &contrast, 1, &cfg).unwrap();
        let f = &fits[0];
        assert!(!f.boundary_var);
        assert_eq!(f.status, GeneStatus::Ok);
        assert!((f.coefs[0] - true_beta[0]).abs() < 0.6);
        assert!((f.coefs[1] - true_beta[1]).abs() < 0.8);
        assert!((f.coefs[2] - true_beta[2]).abs() < 0.1);
        assert!((f.sigma2_e - sigma_e * sigma_e).abs() < 0.15);
        assert!(f.sigma2_u > 0.3);
        assert!(f.raw_pval < 0.05);
        // Satterthwaite df for group main effect should be close to n_subj - 2 = 38, NOT N - p = 197.
        assert!(f.df_den < 60.0 && f.df_den > 25.0, "df_den={}", f.df_den);
    }

    #[test]
    fn test_reml_satterthwaite_small_cohort_when_m_le_p() {
        // 4 subjects (2 per group), 6 timepoints, p = 4 -> M == p (previously bailed out to N-p=20).
        let mut rng = ChaCha8Rng::seed_from_u64(55);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut x_data = Vec::new();
        let mut y_data = Vec::new();
        let mut sids = Vec::new();
        for s in 0..4 {
            let g = if s < 2 { 0.0 } else { 1.0 };
            let u = 1.5 * normal.sample(&mut rng);
            for &t in &t_pts {
                x_data.extend_from_slice(&[1.0, t, g, g * t]);
                sids.push(s);
                y_data.push(2.0 + 0.2 * t + 0.5 * g + u + 0.3 * normal.sample(&mut rng));
            }
        }
        let n_obs = 24;
        let x = MatrixView::new(&x_data, n_obs, 4, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 0.0, 1.0, 0.0]; // between-subject group effect
        let cfg = RemlConfig {
            min_subjects_per_group: 2,
            n_groups: 2,
            ..Default::default()
        };
        let fits = fit_reml_batch(y, x, &sids, &contrast, 1, &cfg).unwrap();
        assert!(fits[0].df_den < 15.0, "expected Satterthwaite df < 15, got {}", fits[0].df_den);
    }

    #[test]
    fn test_reml_detects_boundary_variance() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 10;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let n_obs = n_subj * t_pts.len();
        let mut x_data = Vec::with_capacity(n_obs * 2);
        let mut y_data = Vec::with_capacity(n_obs);
        let mut sids = Vec::with_capacity(n_obs);
        for s in 0..n_subj {
            for (k, &t) in t_pts.iter().enumerate() {
                x_data.push(1.0);
                x_data.push(t);
                sids.push(s);
                let alt = if k % 2 == 0 { 1.0 } else { -1.0 };
                y_data.push(3.0 + alt + 0.05 * normal.sample(&mut rng));
            }
        }
        let x = MatrixView::new(&x_data, n_obs, 2, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 1.0];
        let fits = fit_reml_batch(y, x, &sids, &contrast, 1, &RemlConfig::default()).unwrap();
        assert!(fits[0].boundary_var);
        assert_eq!(fits[0].sigma2_u, 0.0);
        assert_eq!(fits[0].status, GeneStatus::BoundaryVar);
    }

    #[test]
    fn test_reml_fixed_effects_only_1v1() {
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut x_data = Vec::new();
        let mut y_data = Vec::new();
        let mut sids = Vec::new();
        for s in 0..2 {
            let g = s as f64;
            for &t in &t_pts {
                x_data.extend_from_slice(&[1.0, t, g, g * t]);
                sids.push(s);
                y_data.push(1.0 + 0.2 * t + 0.5 * g + 0.8 * g * t + 0.02 * (t - 2.5).powi(2));
            }
        }
        let n_obs = t_pts.len() * 2;
        let x = MatrixView::new(&x_data, n_obs, 4, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cfg = RemlConfig {
            min_subjects_per_group: 1,
            fixed_effects_only: true,
            ..Default::default()
        };
        let fits = fit_reml_batch(y, x, &sids, &contrast, 2, &cfg).unwrap();
        let f = &fits[0];
        assert!(!f.boundary_var);
        assert_eq!(f.sigma2_u, 0.0);
        assert_eq!(f.lambda, 0.0);
        assert_eq!(f.status, GeneStatus::UnderpoweredN);
        assert!((f.coefs[3] - 0.8).abs() < 0.05);
        assert!(f.raw_pval < 1e-4);
    }

    #[test]
    fn test_weighted_reml_recovers_heteroscedastic_signal() {
        let mut rng = ChaCha8Rng::seed_from_u64(314);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 12;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let n_obs = n_subj * t_pts.len();
        let mut x_data = Vec::with_capacity(n_obs * 4);
        let mut y_data = Vec::with_capacity(n_obs);
        let mut w_data = Vec::with_capacity(n_obs);
        let mut sids = Vec::with_capacity(n_obs);

        for s in 0..n_subj {
            let g = if s < n_subj / 2 { 0.0 } else { 1.0 };
            let u = 0.25 * normal.sample(&mut rng);
            for &t in &t_pts {
                x_data.extend_from_slice(&[1.0, g, t, g * t]);
                sids.push(s);
                // Heteroscedastic: low timepoints noisy (sigma=1.0), high timepoints precise (sigma=0.1)
                let sigma = if t < 2.5 { 1.0 } else { 0.1 };
                let y = 1.0 + 0.0 * g + 0.2 * t + 0.12 * g * t + u + sigma * normal.sample(&mut rng);
                y_data.push(y);
                w_data.push(1.0 / (sigma * sigma));
            }
        }
        let x = MatrixView::new(&x_data, n_obs, 4, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let w_ones = vec![1.0; n_obs];
        let w_ones_view = MatrixView::new(&w_ones, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let w_true_view = MatrixView::new(&w_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 0.0, 0.0, 1.0];
        let cfg = RemlConfig {
            min_subjects_per_group: 6,
            ..Default::default()
        };

        let (fits_unw, _) =
            fit_reml_batch_weighted_with_shared(y, x, None, &sids, &contrast, 1, &cfg).unwrap();
        let (fits_one, _) =
            fit_reml_batch_weighted_with_shared(y, x, Some(w_ones_view), &sids, &contrast, 1, &cfg)
                .unwrap();
        let (fits_w, _) =
            fit_reml_batch_weighted_with_shared(y, x, Some(w_true_view), &sids, &contrast, 1, &cfg)
                .unwrap();

        // Uniform weights=1.0 must match unweighted REML exactly
        assert!((fits_unw[0].coefs[3] - fits_one[0].coefs[3]).abs() < 1e-11);
        assert!((fits_unw[0].sigma2_e - fits_one[0].sigma2_e).abs() < 1e-11);
        assert!((fits_unw[0].loglik - fits_one[0].loglik).abs() < 1e-10);
        assert!((fits_unw[0].raw_f_stat - fits_one[0].raw_f_stat).abs() < 1e-10);

        // True inverse-variance weights should recover sigma2_e ~ 1.0 and sharply boost F-stat
        assert!(
            fits_w[0].raw_f_stat > fits_unw[0].raw_f_stat * 2.0,
            "weighted F={} vs unweighted F={}",
            fits_w[0].raw_f_stat,
            fits_unw[0].raw_f_stat
        );
        assert!((fits_w[0].sigma2_e - 1.0).abs() < 0.6, "sigma2_e={}", fits_w[0].sigma2_e);
    }

    #[test]
    fn test_reml_satterthwaite_tiny_sigma2_e() {
        let mut rng = ChaCha8Rng::seed_from_u64(1234);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let n_subj = 12;
        let t_pts = [0.0, 1.0, 2.0, 3.0, 4.0];
        let n_obs = n_subj * t_pts.len();
        let mut x_data = Vec::with_capacity(n_obs * 4);
        let mut y_data = Vec::with_capacity(n_obs);
        let mut sids = Vec::with_capacity(n_obs);
        let sigma_e = 1e-5;
        let sigma_u = 3e-5;
        for s in 0..n_subj {
            let g = if s < n_subj / 2 { 0.0 } else { 1.0 };
            let u = sigma_u * normal.sample(&mut rng);
            for &t in &t_pts {
                x_data.extend_from_slice(&[1.0, g, t, g * t]);
                sids.push(s);
                y_data.push(1.0 + 2e-5 * g + u + sigma_e * normal.sample(&mut rng));
            }
        }
        let x = MatrixView::new(&x_data, n_obs, 4, MatrixLayout::RowMajor).unwrap();
        let y = MatrixView::new(&y_data, n_obs, 1, MatrixLayout::ColMajor).unwrap();
        let contrast = vec![0.0, 1.0, 0.0, 0.0];
        let cfg = RemlConfig {
            min_subjects_per_group: 6,
            n_groups: 2,
            min_var: 0.0,
            ..Default::default()
        };
        let fits = fit_reml_batch(y, x, &sids, &contrast, 1, &cfg).unwrap();
        let df_resid = (n_obs - 4) as f64;
        assert!(
            fits[0].sigma2_e < 1e-8 && fits[0].sigma2_e > 0.0,
            "expected tiny sigma2_e < 1e-8, got {}",
            fits[0].sigma2_e
        );
        assert!(
            fits[0].df_den < df_resid - 1.0,
            "expected Satterthwaite df_den < {}, got {}",
            df_resid - 1.0,
            fits[0].df_den
        );
    }
}
