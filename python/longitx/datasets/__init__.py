"""Deterministic synthetic AnnData fixtures for testing and benchmarking."""

from .synthetic import (
    make_small_n_covariate_fixture,
    make_suite_a_balanced_null,
    make_suite_b_irregular_dropout,
    make_suite_c_amplitude_vs_timing,
    make_suite_d_subject_block,
    make_suite_e_plasmode,
)

__all__ = [
    "make_suite_a_balanced_null",
    "make_suite_b_irregular_dropout",
    "make_suite_c_amplitude_vs_timing",
    "make_small_n_covariate_fixture",
    "make_suite_d_subject_block",
    "make_suite_e_plasmode",
]
