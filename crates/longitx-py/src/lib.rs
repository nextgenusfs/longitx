use longitx_core::dtw::{decompose_trajectories_batch, sakoe_chiba_dtw};
use longitx_core::eb::{apply_eb_moderation_weighted_cached, EbConfig};
use longitx_core::permutation::run_subject_block_permutations_weighted;
use longitx_core::reml::{fit_reml_batch_weighted_cached, RemlConfig};
use longitx_core::{smoke_check_matrix as core_smoke_check, LtxError, MatrixLayout, MatrixView};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_py_err(e: LtxError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Extract a zero-copy `MatrixView` from a contiguous `float64` NumPy array (`C` or `F` order).
/// Rejects non-contiguous arrays with `ValueError`; `PyReadonlyArray2<f64>` rejects wrong dtypes with `TypeError`.
fn extract_contiguous_f64<'py>(
    arr: &'py PyReadonlyArray2<'py, f64>,
) -> PyResult<MatrixView<'py>> {
    let shape = arr.shape();
    let nrows = shape[0];
    let ncols = shape[1];
    let total = nrows
        .checked_mul(ncols)
        .ok_or_else(|| PyValueError::new_err("array size overflow"))?;

    if arr.is_c_contiguous() {
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("Input array must be C- or F-contiguous float64"))?;
        MatrixView::new(slice, nrows, ncols, MatrixLayout::RowMajor).map_err(to_py_err)
    } else if arr.is_fortran_contiguous() {
        // SAFETY: `arr` is validated F-contiguous and holds `total` initialized `f64` elements
        // borrowed for lifetime `'py`.
        let ptr = arr.as_array().as_ptr();
        let slice = unsafe { std::slice::from_raw_parts(ptr, total) };
        MatrixView::new(slice, nrows, ncols, MatrixLayout::ColMajor).map_err(to_py_err)
    } else {
        Err(PyValueError::new_err(
            "Input array must be C- or F-contiguous float64; copy or reorder before calling _core",
        ))
    }
}

/// Phase 0 contract smoke check: validates contiguous float64 layout and returns per-gene status.
#[pyfunction]
#[pyo3(signature = (x, min_var = 1e-10))]
fn smoke_check_matrix<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    min_var: f64,
) -> PyResult<(Vec<String>, String)> {
    let view = extract_contiguous_f64(&x)?;
    let layout = view.layout().as_str().to_string();
    let statuses = py.allow_threads(|| {
        core_smoke_check(view, min_var)
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect()
    });
    Ok((statuses, layout))
}

/// Fit random-intercept REML LMM (or fixed-effects OLS for unreplicated 1v1) + optional EB moderation.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    subject_ids,
    contrast,
    min_subjects_per_group,
    eb = true,
    shrink_random_effect = true,
    eb_trend = false,
    eb_robust = true,
    n_groups = 2,
    min_expr_mean = -1e30,
    min_var = 1e-10,
    compute_satterthwaite = true,
    fixed_effects_only = false,
    weights = None,
))]
#[allow(clippy::too_many_arguments)]
fn fit_reml_eb<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    subject_ids: PyReadonlyArray1<'py, i64>,
    contrast: PyReadonlyArray2<'py, f64>,
    min_subjects_per_group: usize,
    eb: bool,
    shrink_random_effect: bool,
    eb_trend: bool,
    eb_robust: bool,
    n_groups: usize,
    min_expr_mean: f64,
    min_var: f64,
    compute_satterthwaite: bool,
    fixed_effects_only: bool,
    weights: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let y_view = extract_contiguous_f64(&y)?;
    let x_view = extract_contiguous_f64(&x)?;
    let c_view = extract_contiguous_f64(&contrast)?;
    let w_view = match weights.as_ref() {
        Some(w_arr) => Some(extract_contiguous_f64(w_arr)?),
        None => None,
    };

    let sids_raw = subject_ids
        .as_slice()
        .map_err(|_| PyValueError::new_err("subject_ids must be a contiguous 1D int64 array"))?;
    let mut sids = Vec::with_capacity(sids_raw.len());
    for &s in sids_raw {
        if s < 0 {
            return Err(PyValueError::new_err("subject_ids must be non-negative"));
        }
        sids.push(s as usize);
    }

    let q = c_view.nrows();
    let p = x_view.ncols();
    if c_view.ncols() != p {
        return Err(PyValueError::new_err(format!(
            "contrast columns ({}) must match x columns ({})",
            c_view.ncols(),
            p
        )));
    }
    let mut c_row_major = Vec::with_capacity(q * p);
    for r in 0..q {
        for c in 0..p {
            c_row_major.push(c_view.get(r, c));
        }
    }

    let reml_cfg = RemlConfig {
        min_subjects_per_group,
        n_groups: n_groups.max(1),
        min_expr_mean,
        min_var,
        compute_satterthwaite,
        fixed_effects_only,
    };
    let eb_cfg = EbConfig {
        enabled: eb,
        shrink_random_effect: shrink_random_effect && !fixed_effects_only,
        eb_trend,
        robust: eb_robust,
        random_effect_prior_df: 4.0,
        n_groups: n_groups.max(1),
    };

    let (fits, eb_res) = py
        .allow_threads(|| -> Result<_, LtxError> {
            let (fits, shared, cached_owned) = fit_reml_batch_weighted_cached(
                y_view, x_view, w_view, &sids, &c_row_major, q, &reml_cfg,
            )?;
            let eb_res = apply_eb_moderation_weighted_cached(
                &fits,
                y_view,
                x_view,
                w_view,
                &shared,
                Some(&cached_owned),
                &sids,
                &c_row_major,
                q,
                &eb_cfg,
            )?;
            Ok((fits, eb_res))
        })
        .map_err(to_py_err)?;

    let n_genes = fits.len();
    let mut sigma2_e = Vec::with_capacity(n_genes);
    let mut sigma2_u = Vec::with_capacity(n_genes);
    let mut loglik = Vec::with_capacity(n_genes);
    let mut raw_f_stat = Vec::with_capacity(n_genes);
    let mut raw_pval = Vec::with_capacity(n_genes);
    let mut df_num = Vec::with_capacity(n_genes);
    let mut df_den = Vec::with_capacity(n_genes);
    let mut gene_mean = Vec::with_capacity(n_genes);
    let mut status = Vec::with_capacity(n_genes);

    for f in &fits {
        sigma2_e.push(f.sigma2_e);
        sigma2_u.push(f.sigma2_u);
        loglik.push(f.loglik);
        raw_f_stat.push(f.raw_f_stat);
        raw_pval.push(f.raw_pval);
        df_num.push(f.df_num);
        df_den.push(f.df_den);
        gene_mean.push(f.gene_mean);
        status.push(f.status.as_str().to_string());
    }

    let coefs_arr: Bound<'py, PyArray2<f64>> = PyArray1::from_vec_bound(py, eb_res.mod_coefs)
        .reshape((n_genes, p))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cov_arr: Bound<'py, PyArray3<f64>> = PyArray1::from_vec_bound(py, eb_res.mod_coef_cov)
        .reshape((n_genes, p, p))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let dict = PyDict::new_bound(py);
    dict.set_item("coefs", coefs_arr)?;
    dict.set_item("coef_cov", cov_arr)?;
    dict.set_item("sigma2_e", sigma2_e.into_pyarray_bound(py))?;
    dict.set_item("sigma2_u", sigma2_u.into_pyarray_bound(py))?;
    dict.set_item("loglik", loglik.into_pyarray_bound(py))?;
    dict.set_item("raw_f_stat", raw_f_stat.into_pyarray_bound(py))?;
    dict.set_item("raw_pval", raw_pval.into_pyarray_bound(py))?;
    dict.set_item("df_num", df_num.into_pyarray_bound(py))?;
    dict.set_item("df_den", df_den.into_pyarray_bound(py))?;
    dict.set_item("gene_mean", gene_mean.into_pyarray_bound(py))?;
    dict.set_item("eb_f_stat", eb_res.mod_f_stat.into_pyarray_bound(py))?;
    dict.set_item("eb_pval", eb_res.mod_pval.into_pyarray_bound(py))?;
    dict.set_item("eb_qval", eb_res.mod_qval.into_pyarray_bound(py))?;
    dict.set_item("eb_var", eb_res.mod_var.into_pyarray_bound(py))?;
    dict.set_item("prior_df", eb_res.prior_df)?;
    dict.set_item("prior_var", eb_res.prior_var)?;
    dict.set_item("consensus_icc", eb_res.consensus_icc)?;
    dict.set_item("status", status)?;
    Ok(dict)
}

/// Deterministic rayon-parallelized subject-block permutation test.
#[pyfunction]
#[pyo3(signature = (
    y,
    x_base,
    time_basis,
    subject_ids,
    subject_groups,
    n_groups,
    n_permutations,
    seed,
    interaction_only = false,
    num_threads = None,
    weights = None,
))]
#[allow(clippy::too_many_arguments)]
fn subject_block_permutations<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, f64>,
    x_base: PyReadonlyArray2<'py, f64>,
    time_basis: PyReadonlyArray2<'py, f64>,
    subject_ids: PyReadonlyArray1<'py, i64>,
    subject_groups: PyReadonlyArray1<'py, i64>,
    n_groups: usize,
    n_permutations: usize,
    seed: u64,
    interaction_only: bool,
    num_threads: Option<usize>,
    weights: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let y_view = extract_contiguous_f64(&y)?;
    let xb_view = extract_contiguous_f64(&x_base)?;
    let tb_view = extract_contiguous_f64(&time_basis)?;
    let w_view = match weights.as_ref() {
        Some(w_arr) => Some(extract_contiguous_f64(w_arr)?),
        None => None,
    };

    let sids_raw = subject_ids
        .as_slice()
        .map_err(|_| PyValueError::new_err("subject_ids must be a contiguous 1D int64 array"))?;
    let sg_raw = subject_groups
        .as_slice()
        .map_err(|_| PyValueError::new_err("subject_groups must be a contiguous 1D int64 array"))?;
    let sids: Vec<usize> = sids_raw
        .iter()
        .map(|&v| {
            if v < 0 {
                Err(PyValueError::new_err("subject_ids must be non-negative"))
            } else {
                Ok(v as usize)
            }
        })
        .collect::<PyResult<_>>()?;
    let sgroups: Vec<usize> = sg_raw
        .iter()
        .map(|&v| {
            if v < 0 {
                Err(PyValueError::new_err("subject_groups must be non-negative"))
            } else {
                Ok(v as usize)
            }
        })
        .collect::<PyResult<_>>()?;

    let res = py
        .allow_threads(|| {
            run_subject_block_permutations_weighted(
                y_view,
                xb_view,
                tb_view,
                &sids,
                &sgroups,
                n_groups,
                n_permutations,
                seed,
                interaction_only,
                num_threads,
                w_view,
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new_bound(py);
    dict.set_item("obs_stat", res.obs_stat.into_pyarray_bound(py))?;
    dict.set_item("perm_pval", res.perm_pval.into_pyarray_bound(py))?;
    dict.set_item("perm_qval", res.perm_qval.into_pyarray_bound(py))?;
    Ok(dict)
}

/// Pairwise Sakoe-Chiba constrained DTW for direct parity testing.
#[pyfunction]
fn sakoe_chiba_dtw_pair<'py>(
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    window: usize,
) -> PyResult<(f64, Vec<(usize, usize)>)> {
    let a_slice = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("a must be a contiguous 1D float64 array"))?;
    let b_slice = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("b must be a contiguous 1D float64 array"))?;
    Ok(sakoe_chiba_dtw(a_slice, b_slice, window))
}

/// Batch DTW shape decomposition across all gene columns `(T, n_genes)`.
#[pyfunction]
fn decompose_trajectories<'py>(
    py: Python<'py>,
    curves_a: PyReadonlyArray2<'py, f64>,
    curves_b: PyReadonlyArray2<'py, f64>,
    time_grid: PyReadonlyArray1<'py, f64>,
    window: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let va = extract_contiguous_f64(&curves_a)?;
    let vb = extract_contiguous_f64(&curves_b)?;
    let t_slice = time_grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("time_grid must be a contiguous 1D float64 array"))?;

    let results = py
        .allow_threads(|| decompose_trajectories_batch(va, vb, t_slice, window))
        .map_err(to_py_err)?;
    let n_genes = results.len();
    let t_len = t_slice.len();

    let mut dtw_dist = Vec::with_capacity(n_genes);
    let mut raw_abc = Vec::with_capacity(n_genes);
    let mut amplitude_shift = Vec::with_capacity(n_genes);
    let mut signed_amplitude = Vec::with_capacity(n_genes);
    let mut phase_lag = Vec::with_capacity(n_genes);
    let mut warp_reduction = Vec::with_capacity(n_genes);
    let mut lag_profile = Vec::with_capacity(n_genes * t_len);

    for r in &results {
        dtw_dist.push(r.dtw_dist);
        raw_abc.push(r.raw_abc);
        amplitude_shift.push(r.amplitude_shift);
        signed_amplitude.push(r.signed_amplitude);
        phase_lag.push(r.phase_lag);
        warp_reduction.push(r.warp_reduction);
        lag_profile.extend_from_slice(&r.lag_profile);
    }

    let lag_arr: Bound<'py, PyArray2<f64>> = PyArray1::from_vec_bound(py, lag_profile)
        .reshape((n_genes, t_len))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let dict = PyDict::new_bound(py);
    dict.set_item("dtw_dist", dtw_dist.into_pyarray_bound(py))?;
    dict.set_item("raw_abc", raw_abc.into_pyarray_bound(py))?;
    dict.set_item("amplitude_shift", amplitude_shift.into_pyarray_bound(py))?;
    dict.set_item("signed_amplitude", signed_amplitude.into_pyarray_bound(py))?;
    dict.set_item("phase_lag", phase_lag.into_pyarray_bound(py))?;
    dict.set_item("warp_reduction", warp_reduction.into_pyarray_bound(py))?;
    dict.set_item("lag_profile", lag_arr)?;
    Ok(dict)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(smoke_check_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(fit_reml_eb, m)?)?;
    m.add_function(wrap_pyfunction!(subject_block_permutations, m)?)?;
    m.add_function(wrap_pyfunction!(sakoe_chiba_dtw_pair, m)?)?;
    m.add_function(wrap_pyfunction!(decompose_trajectories, m)?)?;
    Ok(())
}
