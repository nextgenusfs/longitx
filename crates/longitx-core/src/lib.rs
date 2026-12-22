pub mod dtw;
pub mod eb;
pub mod math;
pub mod permutation;
pub mod reml;

use faer::MatRef;
use rayon::prelude::*;
use thiserror::Error;

/// Errors returned by `longitx-core`.
#[derive(Debug, Error)]
pub enum LtxError {
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),
    #[error("Design or contrast matrix is rank-deficient: {0}")]
    RankDeficient(String),
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    #[error("Non-contiguous memory layout: {0}")]
    NonContiguous(String),
    #[error("Solver failed to converge: {0}")]
    ConvergenceFailure(String),
}

/// Per-gene modeling and power status flag matching `.var["ltx_status"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneStatus {
    Ok,
    BoundaryVar,
    LowExpr,
    UnderpoweredN,
}

impl GeneStatus {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            GeneStatus::Ok => "ok",
            GeneStatus::BoundaryVar => "boundary_var",
            GeneStatus::LowExpr => "low_expr",
            GeneStatus::UnderpoweredN => "underpowered_n",
        }
    }
}

/// Contiguous 2D memory layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixLayout {
    RowMajor,
    ColMajor,
}

impl MatrixLayout {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            MatrixLayout::RowMajor => "C",
            MatrixLayout::ColMajor => "F",
        }
    }
}

/// Zero-copy borrowed view over a contiguous `f64` matrix.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a> {
    data: &'a [f64],
    nrows: usize,
    ncols: usize,
    layout: MatrixLayout,
}

impl<'a> MatrixView<'a> {
    pub fn new(
        data: &'a [f64],
        nrows: usize,
        ncols: usize,
        layout: MatrixLayout,
    ) -> Result<Self, LtxError> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| LtxError::DimensionMismatch("matrix size overflow".into()))?;
        if data.len() != expected {
            return Err(LtxError::DimensionMismatch(format!(
                "expected {} elements ({} x {}), got {}",
                expected,
                nrows,
                ncols,
                data.len()
            )));
        }
        Ok(Self {
            data,
            nrows,
            ncols,
            layout,
        })
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn layout(&self) -> MatrixLayout {
        self.layout
    }

    #[inline]
    pub fn data(&self) -> &'a [f64] {
        self.data
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        match self.layout {
            MatrixLayout::RowMajor => self.data[row * self.ncols + col],
            MatrixLayout::ColMajor => self.data[col * self.nrows + row],
        }
    }

    /// Zero-copy conversion into a `faer::MatRef`.
    #[inline]
    pub fn as_faer(&self) -> MatRef<'a, f64> {
        match self.layout {
            MatrixLayout::RowMajor => {
                // SAFETY: length was checked in `new`.
                unsafe {
                    faer::mat::from_raw_parts(
                        self.data.as_ptr(),
                        self.nrows,
                        self.ncols,
                        self.ncols as isize,
                        1,
                    )
                }
            }
            MatrixLayout::ColMajor => {
                // SAFETY: length was checked in `new`.
                unsafe {
                    faer::mat::from_raw_parts(
                        self.data.as_ptr(),
                        self.nrows,
                        self.ncols,
                        1,
                        self.nrows as isize,
                    )
                }
            }
        }
    }

    /// Copy column `col` into a caller-provided scratch buffer of length `nrows`.
    #[inline]
    pub fn copy_col_into(&self, col: usize, dst: &mut [f64]) {
        debug_assert_eq!(dst.len(), self.nrows);
        match self.layout {
            MatrixLayout::ColMajor => {
                let start = col * self.nrows;
                dst.copy_from_slice(&self.data[start..start + self.nrows]);
            }
            MatrixLayout::RowMajor => {
                let stride = self.ncols;
                for (r, out) in dst.iter_mut().enumerate() {
                    *out = self.data[r * stride + col];
                }
            }
        }
    }
}

/// Phase 0 smoke check: validates finite values and variance per gene column in parallel.
pub fn smoke_check_matrix(view: MatrixView<'_>, min_var: f64) -> Vec<GeneStatus> {
    let nrows = view.nrows();
    let ncols = view.ncols();
    (0..ncols)
        .into_par_iter()
        .map(|col| {
            if nrows < 2 {
                return GeneStatus::LowExpr;
            }
            let mut sum = 0.0;
            let mut count = 0usize;
            for r in 0..nrows {
                let v = view.get(r, col);
                if v.is_finite() {
                    sum += v;
                    count += 1;
                }
            }
            if count < 2 {
                return GeneStatus::LowExpr;
            }
            let mean = sum / count as f64;
            let mut ss = 0.0;
            for r in 0..nrows {
                let v = view.get(r, col);
                if v.is_finite() {
                    let d = v - mean;
                    ss += d * d;
                }
            }
            let var = ss / (count - 1) as f64;
            if !var.is_finite() || var < min_var {
                GeneStatus::LowExpr
            } else {
                GeneStatus::Ok
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_view_layouts() {
        // 3 x 2 matrix: [[1, 10], [2, 20], [3, 30]]
        let c_data = vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
        let f_data = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let vc = MatrixView::new(&c_data, 3, 2, MatrixLayout::RowMajor).unwrap();
        let vf = MatrixView::new(&f_data, 3, 2, MatrixLayout::ColMajor).unwrap();
        let fc = vc.as_faer();
        let ff = vf.as_faer();
        for r in 0..3 {
            for c in 0..2 {
                assert_eq!(vc.get(r, c), vf.get(r, c));
                assert_eq!(fc[(r, c)], ff[(r, c)]);
            }
        }
    }

    #[test]
    fn test_smoke_check_matrix() {
        // col 0: varying, col 1: constant, col 2: NaN
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, f64::NAN, 1.0, f64::NAN, f64::NAN];
        let v = MatrixView::new(&data, 4, 3, MatrixLayout::ColMajor).unwrap();
        let status = smoke_check_matrix(v, 1e-8);
        assert_eq!(status, vec![GeneStatus::Ok, GeneStatus::LowExpr, GeneStatus::LowExpr]);
    }
}
