"""Tests for LongitxResult, TrajectoryTensor, Parquet/TSV bundles, new plots, and interactive HTML."""

from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pytest

import longitx as ltx


def _build_multicontrast_result():
    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=80, seed=45)
    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)
    res = dual.to_result()
    return adata, dual, res


def test_longitx_result_zero_copy_add_contrast_and_tables():
    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=60, seed=45)
    ltx.tl.fit_trajectories(adata, df=3)
    ltx.tl.decompose_dynamics(adata)

    res = ltx.LongitxResult.from_anndata(adata, name="total")
    assert res.adata is adata

    res.add_contrast("adjusted", covariates=["covariate_a"], df=3)
    # Underlying .X matrix must remain shared (no cloning across contrasts).
    assert res.adata.X is adata.X
    assert set(res.contrasts.keys()) == {"total", "adjusted"}

    # One-liner filtering & comparison
    df_all = res.table("total")
    assert len(df_all) == 60
    df_sig = res.table("total", max_qval=0.05, sort_by="ltx_de_stat", ascending=False, top_n=10)
    assert len(df_sig) <= 10

    comp = res.compare("total", "adjusted")
    assert "stat_attenuation" in comp.columns
    assert "dual_regime" in comp.columns
    assert "covariate_explained" in set(comp["dual_regime"].unique()) or "persistent" in set(
        comp["dual_regime"].unique()
    )

    # TrajectoryTensor selection & tidy extractors
    g0 = str(adata.var_names[0])
    sel_df = res.contrasts["total"].trajectories.sel(g0, baseline_center=True)
    assert {"gene", "group", "time", "mean", "se", "ci_lo", "ci_hi"}.issubset(sel_df.columns)
    assert abs(float(sel_df.iloc[0]["mean"])) < 1e-12

    obs_tidy, fit_tidy = res.tidy_gene([g0, str(adata.var_names[1])], contrasts=["total", "adjusted"])
    assert {"gene", "expr", "covariate_a"}.issubset(obs_tidy.columns)
    assert set(fit_tidy["contrast"].unique()) == {"total", "adjusted"}

    # Functional tidy helpers accept both AnnData and LongitxResult
    tt = ltx.tl.tidy_trajectories(res, genes=[g0], contrast="total")
    to = ltx.tl.tidy_observations(adata, genes=[g0])
    assert len(tt) > 0 and len(to) == adata.n_obs

    # Add pathways & project back to AnnData
    amp_genes = list(adata.var_names[adata.var["true_class"] == "persistent_amplitude"])
    tim_genes = list(adata.var_names[adata.var["true_class"] == "persistent_timing"])
    pw_df = res.add_pathways("total", {"PW_AMP": amp_genes, "PW_TIM": tim_genes}, key="demo")
    assert not pw_df.empty
    assert "demo" in res.contrasts["total"].pathways

    proj = res.to_anndata("adjusted", copy=False)
    ltx.schema.validate_adata(proj, require_shape=True)


@pytest.mark.parametrize("fmt", ["parquet", "tsv"])
def test_bundle_save_and_load_roundtrip(tmp_path, fmt):
    _, _, res = _build_multicontrast_result()
    amp_genes = list(res.adata.var_names[res.adata.var["true_class"] == "persistent_amplitude"])
    res.add_pathways("total", {"PW_AMP": amp_genes}, key="demo")
    res.compare("total", "adjusted")

    bundle_dir = tmp_path / f"bundle_{fmt}"
    res.save_bundle(
        bundle_dir,
        format=fmt,
        include_expression=True,
        include_report=True,
        report_covariate="covariate_a",
    )
    assert (bundle_dir / "manifest.json").exists()
    assert (bundle_dir / "report.html").exists()
    assert (bundle_dir / "expression.h5ad").exists()

    loaded = ltx.LongitxResult.load_bundle(bundle_dir, load_expression=True)
    assert set(loaded.contrasts.keys()) == {"total", "adjusted"}
    assert "demo" in loaded.contrasts["total"].pathways
    assert loaded.adata is not None
    np.testing.assert_allclose(
        loaded.contrasts["total"].trajectories.means,
        res.contrasts["total"].trajectories.means,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        loaded.contrasts["total"].trajectories.se,
        res.contrasts["total"].trajectories.se,
        equal_nan=True,
    )

    # Lightweight bundle with float32 trajectories & var_annotations round-trip
    lite_dir = tmp_path / f"bundle_lite_{fmt}"
    res.save_bundle(
        lite_dir,
        format=fmt,
        include_expression=False,
        include_report=False,
        float32_trajectories=True,
    )
    assert not (lite_dir / "expression.h5ad").exists()
    loaded_lite = ltx.LongitxResult.load_bundle(lite_dir, load_expression=True)
    assert loaded_lite.adata is None
    assert "total" in loaded_lite.contrasts
    assert "ltx_gene_mean" in loaded_lite.contrasts["total"].stats.columns
    assert loaded_lite.var_annotations is not None
    assert "true_class" in loaded_lite.var_annotations.columns

    # Re-run DTW decomposition without expression matrix
    cr_dec = loaded_lite.decompose_contrast("total", dtw_window=6, amplitude_thresh=0.2)
    assert cr_dec.meta["dtw_window"] == 6
    assert cr_dec.trajectories.dtw_path is not None

    # All plots & reports work on lightweight bundles (adata is None)
    g0 = str(loaded_lite.contrasts["total"].stats.index[0])
    plt.close(ltx.pl.gene(loaded_lite, g0, contrast="total", scale="linear", covariate="covariate_a"))
    plt.close(ltx.pl.dynamics_map(loaded_lite, contrast="total"))
    plt.close(ltx.pl.qc_variance(loaded_lite, contrast="total"))
    plt.close(
        ltx.pl.pathway_trajectories(
            loaded_lite,
            pathway="PW_AMP",
            gene_sets={"PW_AMP": amp_genes},
        )
    )
    plt.close(ltx.pl.gene_grid(loaded_lite, [g0], scale="linear", covariate="covariate_a"))

    lite_inter = tmp_path / f"lite_inter_{fmt}.html"
    ltx.pl.export_html_report(loaded_lite, lite_inter, covariate="covariate_a", interactive=True)
    assert lite_inter.exists()
    assert 'id="ltx-data"' in lite_inter.read_text(encoding="utf-8")

    lite_static = tmp_path / f"lite_static_{fmt}.html"
    ltx.pl.export_html_report(loaded_lite, lite_static, covariate="covariate_a", interactive=False)
    assert lite_static.exists()
    assert "Top Gene Trajectories" in lite_static.read_text(encoding="utf-8")


def test_gene_mean_compare_schema_and_collision_safe_bundle(tmp_path):
    adata, dual, res = _build_multicontrast_result()
    expected_mean = np.nanmean(np.asarray(adata.X, dtype=np.float64), axis=0)
    np.testing.assert_allclose(
        res.contrasts["total"].stats["ltx_gene_mean"].to_numpy(dtype=np.float64),
        expected_mean,
        rtol=1e-10,
        atol=1e-10,
    )

    # from_dual_contrast must share the exact canonical schema produced by compare()
    comp_from_dual = res.comparisons["total__vs__adjusted"]
    comp_from_method = res.compare("total", "adjusted")
    assert list(comp_from_dual.columns) == list(comp_from_method.columns)
    assert {"a_stat", "b_stat", "a_qval", "b_qval", "stat_attenuation", "dual_regime"}.issubset(
        comp_from_dual.columns
    )

    # Colliding sanitized contrast names ("A/B" and "A_B") must not overwrite each other
    res_col = ltx.LongitxResult(
        adata=adata,
        obs=adata.obs.copy(),
        contrasts={},
    )
    res_col.add_contrast("A/B", df=3)
    res_col.add_contrast("A_B", covariates=["covariate_a"], df=3)
    c_dir = tmp_path / "collide_bundle"
    res_col.save_bundle(c_dir, format="parquet", include_expression=False, include_report=False)
    loaded = ltx.LongitxResult.load_bundle(c_dir, load_expression=False)
    assert set(loaded.contrasts.keys()) == {"A/B", "A_B"}
    assert not np.allclose(
        loaded.contrasts["A/B"].stats["ltx_de_stat"].to_numpy(dtype=np.float64),
        loaded.contrasts["A_B"].stats["ltx_de_stat"].to_numpy(dtype=np.float64),
        equal_nan=True,
    )


def test_gene_grid_rejects_unknown_covariate():
    _, _, res = _build_multicontrast_result()
    g0 = str(res.contrasts["total"].stats.index[0])
    with pytest.raises(ValueError, match="covariate"):
        ltx.pl.gene_grid(res, [g0], covariate="nonexistent_cov")


def test_new_visualizations_and_result_compatibility():
    adata, dual, res = _build_multicontrast_result()
    genes = list(adata.var_names[:4])

    fig_d1 = ltx.pl.dual_contrast(dual, metric="stat")
    plt.close(fig_d1)
    fig_d2 = ltx.pl.dual_contrast(res, contrast_a="total", contrast_b="adjusted", metric="neg_log10_qval")
    plt.close(fig_d2)

    amp_genes = list(adata.var_names[adata.var["true_class"] == "persistent_amplitude"])
    fig_pw = ltx.pl.pathway_trajectories(res, pathway="PW_AMP", gene_sets={"PW_AMP": amp_genes}, zscore=True)
    plt.close(fig_pw)

    fig_g1 = ltx.pl.gene_grid(res, genes, ncols=2, covariate="covariate_a")
    plt.close(fig_g1)
    fig_g2 = ltx.pl.gene_grid(res, genes[:2], contrasts=["total", "adjusted"], baseline_center=True)
    plt.close(fig_g2)

    # Existing plots accept LongitxResult directly
    plt.close(ltx.pl.gene(res, genes[0], contrast="adjusted", covariate="covariate_a"))
    plt.close(ltx.pl.dynamics_map(res, contrast="total"))
    plt.close(ltx.pl.qc_variance(res, contrast="total"))


def test_interactive_and_static_html_reports(tmp_path):
    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=80, seed=45)
    # Force a constant zero-variance gene (low_expr / NaN stats) and HTML metacharacters in a name
    x_mod = np.asarray(adata.X, dtype=np.float64).copy()
    x_mod[:, 0] = 0.0
    adata.X = x_mod
    var_names = [str(v) for v in adata.var_names]
    var_names[1] = "gene<A>&1"
    adata.var_names = var_names
    adata.var["symbol"] = [f"SYM_{i}" for i in range(adata.n_vars)]
    adata.var["biotype"] = ["protein_coding" if i % 2 == 0 else "ncRNA" for i in range(adata.n_vars)]
    adata.var["alias"] = [f"OLD_{i},ALT_{i}" for i in range(adata.n_vars)]
    adata.var["product"] = [f"Example gene product {i}" for i in range(adata.n_vars)]

    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)
    res = dual.to_result()
    amp_genes = list(adata.var_names[adata.var["true_class"] == "persistent_amplitude"])
    res.add_pathways("total", {"PW_AMP": amp_genes}, key="demo")

    # Interactive mode (default)
    inter_path = tmp_path / "interactive.html"
    ltx.pl.export_html_report(
        res,
        inter_path,
        covariate="covariate_a",
        interactive=True,
        max_interactive_genes=80,
    )
    inter_html = inter_path.read_text(encoding="utf-8")
    assert 'id="ltx-data"' in inter_html
    assert 'id="ltx-dyn-svg"' in inter_html
    assert 'id="ltx-traj-svg"' in inter_html
    assert 'id="ltx-traj-legend"' in inter_html
    assert 'id="ltx-dyn-legend"' in inter_html
    assert 'id="ltx-pattern-cards"' in inter_html
    assert 'id="ltx-pattern-callout"' in inter_html
    assert 'id="ltx-peaks"' in inter_html
    assert 'id="ltx-colorby"' in inter_html
    assert 'id="ltx-scale"' in inter_html
    assert 'id="ltx-mintpm"' in inter_html
    assert 'data-sort="peak_tpm"' in inter_html
    assert 'data-preset="q05"' in inter_html
    assert 'id="ltx-pathway"' in inter_html
    assert 'id="ltx-pw-section"' in inter_html
    assert 'id="ltx-pw-tbody"' in inter_html
    assert 'id="ltx-pw-clear"' in inter_html
    assert 'id="ltx-download"' in inter_html
    assert 'data-sort="pval"' in inter_html
    assert 'data-sort="symbol"' in inter_html
    assert "function esc(" in inter_html
    assert "n_per_group_lt_3_using_eb_only" in inter_html
    assert "data:image/png;base64," in inter_html
    assert 'src="http' not in inter_html
    assert 'href="http' not in inter_html
    assert "https://" not in inter_html

    # Validate strict RFC 8259 JSON (reject NaN / Infinity)
    def _reject_const(val):
        raise AssertionError(f"Non-standard JSON constant found: {val}")

    from longitx.pl._payload import decode_report_payload

    payload = decode_report_payload(inter_html, "ltx-data", parse_constant=_reject_const)
    assert payload["contrast_order"] == ["total", "adjusted"]
    assert payload["has_symbol"] is True
    assert payload["has_biotype"] is True
    assert "alias" in payload["extra_ann_cols"]
    assert "product" in payload["extra_ann_cols"]
    assert "alias" in payload["table_ann_cols"]
    assert 'data-sort="ann:alias"' in inter_html
    sample_g = payload["contrasts"]["total"]["genes"][0]
    assert "ann" in sample_g and "alias" in sample_g["ann"] and "product" in sample_g["ann"]
    assert "covariate_a" in payload["covariates"]
    assert "PW_AMP" in payload["pathways"]
    pw_tbl = payload["contrasts"]["total"]["pathway_table"]
    assert len(pw_tbl) == 1
    assert pw_tbl[0]["pathway"] == "PW_AMP"
    assert pw_tbl[0]["has_members"] is True
    assert "ora_amp_qval" in pw_tbl[0] and "phase_direction" in pw_tbl[0]
    assert "overlap_range" in payload["contrasts"]["total"]["meta"]
    assert len(payload["contrasts"]["total"]["meta"]["overlap_range"]) == 2
    assert len(payload["contrasts"]["total"]["genes"]) == 80
    gene_names_in_payload = {g["gene"] for g in payload["contrasts"]["total"]["genes"]}
    assert "gene<A>&1" in gene_names_in_payload
    assert any(g["peak_tpm"] is not None and g["peak_tpm"] >= 0.0 for g in payload["contrasts"]["total"]["genes"])

    # Static fallback mode
    static_path = tmp_path / "static.html"
    ltx.pl.export_html_report(
        dual.total, static_path, dual_contrast=dual, covariate="covariate_a", interactive=False
    )
    static_html = static_path.read_text(encoding="utf-8")
    assert 'id="ltx-data"' not in static_html
    assert "data:image/png;base64," in static_html
    assert "http://" not in static_html
    assert "https://" not in static_html


def test_tsv_bundle_numeric_ids_table_annotations_and_single_group_add_contrast(tmp_path):
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(77)
    t_pts = [0.0, 2.0, 4.0, 6.0]
    rows = [
        {"subject_id": f"s{s}", "group": "cohort", "time": float(t), "batch": "B1" if s < 2 else "B2"}
        for s in range(4)
        for t in t_pts
    ]
    obs = pd.DataFrame(rows, index=pd.Index([str(100 + i) for i in range(len(rows))], dtype=str))
    var = pd.DataFrame(
        {"symbol": [f"SYM_{i}" for i in range(12)], "alias": [f"ALT_{i}" for i in range(12)]},
        index=pd.Index([str(1000 + i) for i in range(12)], dtype=str),
    )
    x = rng.normal(5.0, 0.2, size=(len(obs), 12))
    x[:, :4] += 2.0 * (obs["time"].to_numpy()[:, None] / 6.0)
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=var)
    ltx.tl.fit_trajectories(adata, df=2)

    res = ltx.LongitxResult.from_anndata(adata, name="time")
    # add_contrast on single-group skips DTW cleanly
    res.add_contrast("time_adj", covariates=["batch"], df=2, decompose=True)
    assert "time_adj" in res.contrasts

    tbl = res.table("time", include_annotations=True)
    assert "symbol" in tbl.columns and "alias" in tbl.columns
    tbl_plain = res.table("time", include_annotations=False)
    assert "symbol" not in tbl_plain.columns

    bdir = tmp_path / "num_tsv"
    res.save_bundle(bdir, format="tsv", include_report=False, report_scale="linear")
    loaded = ltx.LongitxResult.load_bundle(bdir, load_expression=True)
    assert loaded.obs.index.tolist()[0] == "100"
    assert loaded.contrasts["time"].stats.index.tolist()[0] == "1000"
    proj = loaded.to_anndata("time")
    assert np.all(np.isfinite(proj.var["ltx_qval"].to_numpy(dtype=np.float64)))

    # Lightweight bundle add_pathways(use_vif=False) works without expression.h5ad
    lite_dir = tmp_path / "lite_pw"
    res.save_bundle(lite_dir, format="tsv", include_expression=False, include_report=False)
    lite = ltx.LongitxResult.load_bundle(lite_dir, load_expression=False)
    pw_lite = lite.add_pathways("time", {"DYN": ["1000", "1001", "1002", "1003"]}, use_vif=False)
    assert len(pw_lite) == 1
    assert pw_lite.iloc[0]["pathway"] == "DYN"


def test_bundle_persists_report_max_genes_on_pathways_update(tmp_path):
    import json
    import subprocess
    import sys

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=6, n_genes=40, seed=19)
    ltx.tl.fit_trajectories(adata, df=2)
    ltx.tl.decompose_dynamics(adata)
    res = ltx.LongitxResult.from_anndata(adata, name="total")

    bdir = tmp_path / "bundle_cap"
    res.save_bundle(bdir, format="tsv", include_report=True, report_max_genes=17)
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["report_max_genes"] == 17

    gmt = tmp_path / "pw.gmt"
    members = list(adata.var_names[:10])
    gmt.write_text("PW_A\tdesc\t" + "\t".join(members) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "longitx",
            "pathways",
            str(bdir),
            "--gmt",
            str(gmt),
            "--update-bundle",
            "--update-report",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    manifest2 = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["report_max_genes"] == 17
    from longitx.pl._payload import decode_report_payload

    payload = decode_report_payload((bdir / "report.html").read_text(encoding="utf-8"), "ltx-data")
    assert payload["contrasts"]["total"]["meta"]["embedded_genes"] == 17
