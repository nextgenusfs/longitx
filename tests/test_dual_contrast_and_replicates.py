"""Tests for dual-contrast modeling and flexible replicate designs (2v2, 1v2, 1v1)."""

from __future__ import annotations

import numpy as np
import pytest

import longitx as ltx


def test_dual_contrast_requires_explicit_covariates():
    adata = ltx.datasets.make_small_n_covariate_fixture()
    with pytest.raises(ValueError, match="covariates"):
        ltx.tl.run_dual_contrast(adata, covariates=[])


def test_dual_contrast_small_n_2x2():
    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=200, seed=45)
    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)

    meta = dual.total.uns["longitx"]
    assert meta["inference_mode"] == "small_n_eb"
    assert meta["n_permutations"] is None
    assert "n_per_group_lt_3_using_eb_only" in meta["small_n_warnings"]

    # Small-N honesty: NEVER silently emit "ok" for n=2/group.
    statuses = set(dual.total.var["ltx_status"].astype(str).unique())
    assert "ok" not in statuses
    assert "underpowered_n" in statuses
    assert "boundary_var" in statuses
    assert "low_expr" in statuses

    # Check covariate_driven genes are strongly attenuated after adjustment, while
    # persistent_amplitude and persistent_timing stay strongly significant.
    comp = dual.comparison
    tc = adata.var["true_class"].to_numpy()
    cov_atten = np.nanmedian(comp.loc[tc == "covariate_driven", "stat_attenuation"])
    amp_persist = float(np.mean(comp.loc[tc == "persistent_amplitude", "dual_regime"] == "persistent"))
    tim_persist = float(np.mean(comp.loc[tc == "persistent_timing", "dual_regime"] == "persistent"))
    assert cov_atten > 0.75, f"expected strong attenuation for covariate_driven, got {cov_atten:.3f}"
    assert amp_persist >= 0.85, f"expected persistent_amplitude >= 0.85, got {amp_persist:.2f}"
    assert tim_persist >= 0.85, f"expected persistent_timing >= 0.85, got {tim_persist:.2f}"


def test_exploratory_unreplicated_1v1_hypothesis_generation(tmp_path):
    full = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=120, seed=45)
    # Keep only 1 replicate per group -> true 1 v 1 unreplicated time-series.
    mask_1v1 = full.obs["subject_id"].isin(["groupA_rep1", "groupB_rep1"]).to_numpy()
    ad_1v1 = full[mask_1v1].copy()

    ltx.tl.fit_trajectories(ad_1v1, df=3, n_permutations=100)
    meta = ad_1v1.uns["longitx"]
    assert meta["inference_mode"] == "exploratory_fixed_effects_eb"
    assert meta["n_permutations"] is None
    assert "(1 | subject_id)" not in meta["formula"]
    assert "exploratory_unreplicated_1v1_no_random_effect" in meta["small_n_warnings"]
    assert "hypothesis_generating_only_no_biological_replicates" in meta["small_n_warnings"]

    statuses = set(ad_1v1.var["ltx_status"].astype(str).unique())
    assert "ok" not in statuses
    assert "underpowered_n" in statuses

    # Shape decomposition still separates planted amplitude vs timing shifts for hypothesis generation.
    ltx.tl.decompose_dynamics(ad_1v1)
    tc = ad_1v1.var["true_class"].to_numpy()
    amp_med_lag = float(np.median(np.abs(ad_1v1.var.loc[tc == "persistent_amplitude", "ltx_phase_lag"])))
    tim_med_lag = float(np.median(np.abs(ad_1v1.var.loc[tc == "persistent_timing", "ltx_phase_lag"])))
    assert tim_med_lag > amp_med_lag + 3.0

    # HTML report renders exploratory warnings cleanly.
    out_html = tmp_path / "report_1v1.html"
    ltx.pl.export_html_report(ad_1v1, out_html, top_genes=2, covariate="covariate_a")
    content = out_html.read_text(encoding="utf-8")
    assert "hypothesis_generating_only_no_biological_replicates" in content


def test_unbalanced_1v2_replicates():
    full = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=80, seed=45)
    mask_1v2 = full.obs["subject_id"].isin(
        ["groupA_rep1", "groupB_rep1", "groupB_rep2"]
    ).to_numpy()
    ad_1v2 = full[mask_1v2].copy()

    ltx.tl.fit_trajectories(ad_1v2, df=3)
    meta = ad_1v2.uns["longitx"]
    assert meta["inference_mode"] == "small_n_eb_unbalanced"
    assert "unreplicated_group_present_n_eq_1" in meta["small_n_warnings"]
    assert "ok" not in set(ad_1v2.var["ltx_status"].astype(str).unique())

    ltx.tl.decompose_dynamics(ad_1v2)
    ltx.schema.validate_adata(ad_1v2, require_shape=True)
