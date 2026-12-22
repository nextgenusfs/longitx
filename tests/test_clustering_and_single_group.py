"""Tests for single-group time courses, trajectory clustering, and promoter ranking."""

from __future__ import annotations

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import longitx as ltx


def _make_single_group_adata(seed: int = 21) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    t_pts = np.linspace(0.0, 12.0, 7)
    rows = [
        {"subject_id": f"s{s}", "group": "cohort", "time": float(t), "batch": "B1" if s < 2 else "B2"}
        for s in range(4)
        for t in t_pts
    ]
    obs = pd.DataFrame(rows, index=pd.Index([f"smp_{i}" for i in range(len(rows))], dtype=str))
    t_all = obs["time"].to_numpy(dtype=np.float64)
    n_genes = 60
    x = rng.normal(6.0, 0.2, size=(len(obs), n_genes))

    # 0..14: strong rising (varying amplitudes to test ranking)
    for g in range(15):
        amp = 1.5 + 0.25 * g
        x[:, g] += amp * (t_all / 12.0)
    # 15..29: mid peak around t=6
    for g in range(15, 30):
        amp = 2.0 + 0.2 * (g - 15)
        x[:, g] += amp * np.exp(-0.5 * ((t_all - 6.0) / 1.8) ** 2)
    # 30..44: falling
    for g in range(30, 45):
        amp = 1.5 + 0.2 * (g - 30)
        x[:, g] += amp * (1.0 - t_all / 12.0)
    # 45..59: constitutive flat (varying baselines to test constitutive ranking)
    for g in range(45, 60):
        x[:, g] += 0.2 * (g - 45)

    var = pd.DataFrame(
        {
            "symbol": [f"SYM_{i:02d}" for i in range(n_genes)],
            "alias": [f"OLD_{i:02d},ALT_{i:02d}" for i in range(n_genes)],
            "biotype": ["protein_coding"] * n_genes,
            "product": [f"Product {i}" for i in range(n_genes)],
        },
        index=pd.Index([f"G{i:03d}" for i in range(n_genes)], dtype=str),
    )
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=var)
    adata.uns["longitx"] = {"transform": "log2", "prior": 1.0}
    return adata


def test_single_group_time_course_reml_and_bundle(tmp_path):
    adata = _make_single_group_adata()
    ltx.tl.fit_trajectories(adata, df=3, covariates=["batch"])
    assert adata.uns["longitx"]["test"] == "time"
    assert adata.uns["longitx"]["groups"] == ["cohort"]
    assert adata.uns["longitx"]["diff_group_a"] == "cohort"
    assert adata.uns["longitx"]["diff_group_b"] == "cohort"
    assert "ns(time, df=3)" in adata.uns["longitx"]["formula"]

    # Dynamic genes (0..44) should have much smaller q-values than flat genes (45..59)
    q = adata.var["ltx_qval"].to_numpy(dtype=np.float64)
    assert np.sum(q[:45] < 0.01) >= 40
    assert np.sum(q[45:] < 0.05) <= 2

    # Diff curve equals baseline change from t0
    gm = adata.varm["ltx_group_means"]
    diff = adata.varm["ltx_diff_curve"]
    np.testing.assert_allclose(diff, gm - gm[:, :1], atol=1e-12)

    # DTW raises a helpful error on single-group data
    with pytest.raises(ValueError, match="cluster_trajectories"):
        ltx.tl.decompose_dynamics(adata)

    # Bundle + HTML report + static gene plot work cleanly
    res = ltx.LongitxResult.from_anndata(adata, name="time")
    bdir = tmp_path / "single_bundle"
    res.save_bundle(bdir, format="tsv", include_report=True)
    assert (bdir / "report.html").exists()

    loaded = ltx.LongitxResult.load_bundle(bdir, load_expression=False)
    fig_g = ltx.pl.gene(loaded, "G014", scale="linear")
    title = fig_g.axes[0].get_title()
    assert "SYM_14 (G014" in title and "OLD_14" in title
    plt.close(fig_g)


def test_cluster_trajectories_shapes_constitutive_and_ranking(tmp_path):
    adata = _make_single_group_adata()
    ltx.tl.fit_trajectories(adata, df=3)

    cl = ltx.tl.cluster_trajectories(
        adata,
        mode="group",
        n_clusters=3,
        min_dynamic_range=0.5,
        include_constitutive=True,
        rank_by="tpm_amplitude",
        seed=42,
    )
    assert not cl.summary.empty
    assert "constitutive" in cl.summary["cluster_label"].tolist()
    assert "ltx_cluster" in adata.var.columns
    assert "alias" in cl.assignments.columns and "product" in cl.assignments.columns

    # Constitutive cluster should contain mostly flat genes G045..G059, ranked by mean_tpm desc
    constit = cl.assignments[cl.assignments["cluster_label"] == "constitutive"]
    assert len(constit) >= 12
    assert np.all(np.diff(constit["mean_tpm"].to_numpy()) <= 1e-9)
    assert constit.iloc[0]["gene"] == "G059"

    # Dynamic clusters should rank strictly descending by tpm_amplitude
    dyn = cl.assignments[cl.assignments["cluster_id"] != "C0"]
    for cid, sub in dyn.groupby("cluster_id"):
        amps = sub["tpm_amplitude"].to_numpy(dtype=np.float64)
        assert np.all(np.diff(amps) <= 1e-9), f"Cluster {cid} not ranked descending by tpm_amplitude"
        assert sub["rank_in_cluster"].tolist() == list(range(1, len(sub) + 1))

    # G014 (strongest rising) should outrank G000 inside its cluster
    c_g14 = dyn.loc[dyn["gene"] == "G014", "cluster_id"].iloc[0]
    c_g0 = dyn.loc[dyn["gene"] == "G000", "cluster_id"].iloc[0]
    assert c_g14 == c_g0
    r_g14 = dyn.loc[dyn["gene"] == "G014", "rank_in_cluster"].iloc[0]
    r_g0 = dyn.loc[dyn["gene"] == "G000", "rank_in_cluster"].iloc[0]
    assert r_g14 < r_g0

    # min_corr filter recomputes rank_in_cluster cleanly
    cl_f = ltx.tl.cluster_trajectories(
        adata,
        mode="group",
        n_clusters=3,
        min_corr=0.85,
        rank_by="peak_tpm",
    )
    for _, sub in cl_f.assignments[cl_f.assignments["cluster_id"] != "C0"].groupby("cluster_id"):
        assert np.all(sub["corr_to_centroid"].to_numpy() >= 0.85)
        assert sub["rank_in_cluster"].tolist() == list(range(1, len(sub) + 1))

    # Plot works on zscore, log2, and linear TPM scales; linear anchors y-axis at 0
    for sc in ("zscore", "log2", "linear"):
        fig = ltx.pl.clusters(cl, scale=sc)
        if sc == "linear":
            assert fig.axes[0].get_ylim()[0] == pytest.approx(0.0)
        if sc == "zscore":
            # Constitutive C0 panel should remain bounded around ±2.5 rather than autoscaling flat noise
            y0, y1 = fig.axes[0].get_ylim()
            if "constitutive" in fig.axes[0].get_title():
                assert y0 <= -2.5 and y1 >= 2.5
        plt.close(fig)

    # Constitutive C0 curves_z should stay bounded as mean-centered log2 deviations (not blown up to ±2)
    c0_mask = (cl.assignments["cluster_id"] == "C0").to_numpy()
    assert np.any(c0_mask)
    assert float(np.max(np.abs(cl.curves_z[c0_mask]))) < 0.5

    # Interactive HTML cluster explorer (strict RFC 8259 JSON + nested annotations + zero external assets)
    import json
    import re

    adata.var["cazy"] = ["GH5" if i % 2 == 0 else "AA9" for i in range(adata.n_vars)]
    adata.var["pfam"] = [f"PF{i:05d}" for i in range(adata.n_vars)]
    adata.var["interpro"] = [f"IPR{i:05d}" for i in range(adata.n_vars)]
    adata.var["cog"] = ["G" if i % 3 == 0 else "J" for i in range(adata.n_vars)]
    adata.var["go_terms"] = [f"GO:{i:07d}" for i in range(adata.n_vars)]
    cl_ann = ltx.tl.cluster_trajectories(adata, mode="group", n_clusters=3, rank_by="tpm_amplitude")
    html_out = tmp_path / "cluster_report.html"
    ltx.pl.export_cluster_html(cl_ann, html_out)
    raw_html = html_out.read_text(encoding="utf-8")
    assert 'id="ltx-cl-cards"' in raw_html
    assert 'id="ltx-cl-autozoom"' in raw_html
    assert 'id="ltx-cl-cols-btn"' in raw_html
    assert "https://" not in raw_html

    def _reject_const(val):
        raise AssertionError(f"Non-standard JSON constant: {val}")

    from longitx.pl._payload import decode_report_payload

    payload = decode_report_payload(raw_html, "ltx-cl-data", parse_constant=_reject_const)
    assert "cazy" in payload["meta"]["extra_ann_cols"]
    assert "pfam" in payload["meta"]["extra_ann_cols"]
    assert "alias" in payload["genes"][0]["ann"]
    assert "cazy" in payload["genes"][0]["ann"]
    assert "zscore" in payload["genes"][0]
    assert "linear" not in payload["genes"][0]
    ann_cols = payload["meta"]["ann_cols"]
    ann_keys = [c["key"] for c in ann_cols]
    for expected in ("symbol", "biotype", "alias", "product", "cazy", "pfam", "interpro", "cog", "go_terms"):
        assert expected in ann_keys
    assert sum(1 for c in ann_cols if c["default_visible"]) <= 3


def test_phase2_promoter_metrics_observed_domain_and_diff_mode(tmp_path):
    import subprocess
    from longitx.pl._payload import decode_report_payload

    # Build 2-group asynchronous adata (A: 0..10, B: 2..8)
    rng = np.random.default_rng(77)
    rows = []
    for grp, t_pts in (("A", [0.0, 2.5, 5.0, 7.5, 10.0]), ("B", [2.0, 4.0, 6.0, 8.0])):
        for rep in range(2):
            for t in t_pts:
                rows.append({"subject_id": f"{grp}_{rep}", "group": grp, "time": float(t)})
    obs = pd.DataFrame(rows, index=pd.Index([f"s{i}" for i in range(len(rows))], dtype=str))
    t_all = obs["time"].to_numpy(dtype=np.float64)
    n_genes = 36
    x = rng.normal(6.0, 0.12, size=(len(obs), n_genes))
    # 0..11 rising, 12..23 falling, 24..35 constitutive (varying baselines)
    for g in range(12):
        x[:, g] += (1.5 + 0.2 * g) * (t_all / 10.0)
    for g in range(12, 24):
        x[:, g] += (1.5 + 0.2 * (g - 12)) * (1.0 - t_all / 10.0)
    for g in range(24, 36):
        x[:, g] += 0.35 * (g - 24)
    adata = ad.AnnData(
        X=np.asfortranarray(x, dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i:02d}" for i in range(n_genes)], dtype=str)),
    )
    ltx.tl.fit_trajectories(adata, df=2, weights=None)

    # 1. eval_domain="observed" clips group B to [2, 8]; eval_domain="full" keeps [0, 10]
    cl_obs = ltx.tl.cluster_trajectories(adata, mode="group", group="B", n_clusters=2, eval_domain="observed")
    cl_full = ltx.tl.cluster_trajectories(adata, mode="group", group="B", n_clusters=2, eval_domain="full")
    assert float(cl_obs.time_grid[0]) >= 2.0 - 1e-9
    assert float(cl_obs.time_grid[-1]) <= 8.0 + 1e-9
    assert len(cl_obs.time_grid) < len(cl_full.time_grid)
    assert cl_obs.curves_se is not None and cl_obs.curves_se.shape == cl_obs.curves_raw.shape

    # 2. C0 constitutive: corr_to_centroid is NaN, constitutive_tier populated, stability/temporal_cv rank cleanly
    c0 = cl_obs.assignments[cl_obs.assignments["cluster_id"] == "C0"]
    assert len(c0) >= 6
    assert c0["corr_to_centroid"].isna().all()
    assert set(c0["constitutive_tier"].unique()).issubset({"low", "medium", "high"})
    assert {"t_half_max", "mean_se", "temporal_cv", "cross_group_range_log2", "replicate_cv", "stability_score"}.issubset(
        set(cl_obs.assignments.columns)
    )
    assert np.isfinite(cl_obs.assignments.loc[cl_obs.assignments["cluster_id"] != "C0", "t_half_max"]).any()

    cl_stab = ltx.tl.cluster_trajectories(adata, mode="group", group="B", n_clusters=2, rank_by="stability")
    c0_stab = cl_stab.assignments[cl_stab.assignments["cluster_id"] == "C0"]["stability_score"].to_numpy(dtype=np.float64)
    assert np.all(np.diff(c0_stab) <= 1e-9)

    cl_cv = ltx.tl.cluster_trajectories(adata, mode="group", group="B", n_clusters=2, rank_by="temporal_cv")
    c0_cv = cl_cv.assignments[cl_cv.assignments["cluster_id"] == "C0"]["temporal_cv"].to_numpy(dtype=np.float64)
    assert np.all(np.diff(c0_cv) >= -1e-9)

    # 3. mode="diff" sets *_tpm and fold_change to NaN and ranks cleanly even with rank_by="tpm_amplitude"
    cl_diff = ltx.tl.cluster_trajectories(adata, mode="diff", n_clusters=2, rank_by="tpm_amplitude")
    if not cl_diff.assignments.empty:
        assert cl_diff.assignments["peak_tpm"].isna().all()
        assert cl_diff.assignments["min_tpm"].isna().all()
        assert cl_diff.assignments["fold_change"].isna().all()
        for _, sub in cl_diff.assignments.groupby("cluster_id"):
            dr = sub["dynamic_range_log2"].to_numpy(dtype=np.float64)
            assert np.all(np.diff(dr) <= 1e-9)

    # 4. cluster_report.html embeds SE curves, Max Basal filter, SE checkbox, t_half_max, and valid JS
    out_html = tmp_path / "phase2_cluster.html"
    ltx.pl.export_cluster_html(cl_obs, out_html)
    text = out_html.read_text(encoding="utf-8")
    assert 'id="ltx-cl-maxbasal"' in text
    assert 'id="ltx-cl-se"' in text
    payload = decode_report_payload(text, "ltx-cl-data")
    assert "se" in payload["genes"][0]
    assert "t_half_max" in payload["genes"][0]
    assert "constitutive_tier" in payload["genes"][0]
    import re
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", text, flags=re.S)
    for si, body in enumerate(scripts):
        if not body.strip() or "ltxLoadData" not in body:
            continue
        jsf = tmp_path / f"cl_{si}.js"
        jsf.write_text(body, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(jsf)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

