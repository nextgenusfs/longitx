from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray

def smoke_check_matrix(
    x: NDArray[np.float64],
    min_var: float = 1e-10,
) -> tuple[list[str], str]: ...

def fit_reml_eb(
    y: NDArray[np.float64],
    x: NDArray[np.float64],
    subject_ids: NDArray[np.int64],
    contrast: NDArray[np.float64],
    min_subjects_per_group: int,
    eb: bool = True,
    shrink_random_effect: bool = True,
    eb_trend: bool = False,
    eb_robust: bool = True,
    n_groups: int = 2,
    min_expr_mean: float = -1e30,
    min_var: float = 1e-10,
    compute_satterthwaite: bool = True,
    fixed_effects_only: bool = False,
    weights: NDArray[np.float64] | None = None,
) -> dict[str, Any]: ...

def subject_block_permutations(
    y: NDArray[np.float64],
    x_base: NDArray[np.float64],
    time_basis: NDArray[np.float64],
    subject_ids: NDArray[np.int64],
    subject_groups: NDArray[np.int64],
    n_groups: int,
    n_permutations: int,
    seed: int,
    interaction_only: bool = False,
    num_threads: int | None = None,
    weights: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]: ...

def sakoe_chiba_dtw_pair(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    window: int,
) -> tuple[float, list[tuple[int, int]]]: ...

def decompose_trajectories(
    curves_a: NDArray[np.float64],
    curves_b: NDArray[np.float64],
    time_grid: NDArray[np.float64],
    window: int,
) -> dict[str, NDArray[np.float64]]: ...
