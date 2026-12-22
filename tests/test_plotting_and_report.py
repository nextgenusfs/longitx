"""Smoke tests for ltx.pl.gene, ltx.pl.dynamics_map, and self-contained HTML reports."""

from __future__ import annotations

import matplotlib.pyplot as plt

import longitx as ltx


def test_plotting_and_self_contained_html_report(tmp_path):
    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=60, seed=45)
    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    target = dual.total
    ltx.tl.decompose_dynamics(target)

    g_name = str(target.var_names[0])
    fig1 = ltx.pl.gene(target, g_name, baseline_center=True, covariate="covariate_a", show_diff=True)
    assert len(fig1.axes) == 3  # main + diff + secondary covariate axis
    plt.close(fig1)

    fig2 = ltx.pl.dynamics_map(target, color_by="regime", kind="scatter")
    assert len(fig2.axes) == 1
    plt.close(fig2)

    fig3 = ltx.pl.dynamics_map(target, color_by="qval", kind="scatter")
    plt.close(fig3)

    fig4 = ltx.pl.dynamics_map(target, kind="heatmap")
    plt.close(fig4)

    amp_genes = list(target.var_names[target.var["true_class"] == "persistent_amplitude"])
    tim_genes = list(target.var_names[target.var["true_class"] == "persistent_timing"])
    gs = {"PW_AMP": amp_genes, "PW_TIM": tim_genes}
    fig5 = ltx.pl.dynamics_map(target, color_by="pathway", pathways=gs)
    plt.close(fig5)

    pw_df = ltx.tl.pathway_enrichment(target, gs)
    report_path = tmp_path / "longitx_report.html"
    ltx.pl.export_html_report(
        target,
        report_path,
        dual_contrast=dual,
        pathway_df=pw_df,
        top_genes=3,
        covariate="covariate_a",
    )
    assert report_path.exists()
    html_text = report_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "n_per_group_lt_3_using_eb_only" in html_text
    assert 'src="http' not in html_text
    assert 'href="http' not in html_text
    assert "https://" not in html_text

    fig_qc = ltx.pl.qc_variance(target)
    assert len(fig_qc.axes) == 3
    plt.close(fig_qc)


def test_html_report_embeds_all_annotations_with_column_picker(tmp_path):
    import json
    import re

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=40, seed=46)
    n = adata.n_vars
    adata.var["symbol"] = [f"SYM{i}" for i in range(n)]
    adata.var["biotype"] = ["protein_coding"] * n
    adata.var["alias"] = [f"ALT{i}" for i in range(n)]
    adata.var["product"] = [f"Enzyme {i}" for i in range(n)]
    adata.var["pfam"] = [f"PF{i:05d}" for i in range(n)]
    adata.var["cazy"] = ["GH5" if i % 2 == 0 else "AA9" for i in range(n)]
    adata.var["interpro"] = [f"IPR{i:05d}" for i in range(n)]
    adata.var["cog"] = ["G" if i % 2 == 0 else "K" for i in range(n)]
    adata.var["go_terms"] = [f"GO:{i:07d}" for i in range(n)]

    ltx.tl.fit_trajectories(adata, df=3)
    ltx.tl.decompose_dynamics(adata)

    out = tmp_path / "report_anns.html"
    ltx.pl.export_html_report(adata, out)
    raw = out.read_text(encoding="utf-8")
    assert 'id="ltx-cols-btn"' in raw
    assert 'id="ltx-cols-menu"' in raw
    assert "https://" not in raw

    from longitx.pl._payload import decode_report_payload

    payload = decode_report_payload(raw, "ltx-data")
    ann_cols = payload["ann_cols"]
    ann_keys = [c["key"] for c in ann_cols]
    for col in ("symbol", "biotype", "alias", "product", "pfam", "cazy", "interpro", "cog", "go_terms"):
        assert col in ann_keys, f"Missing annotation column {col} in report payload"
    assert sum(1 for c in ann_cols if c["default_visible"]) <= 3
    assert payload["contrasts"]["total"]["genes"][0]["ann"]["go_terms"].startswith("GO:")


def test_audit_batch_c_plot_parity_and_single_group_static_report(tmp_path):
    import anndata as ad
    import numpy as np
    import pandas as pd

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=40, seed=51)
    adata.var["symbol"] = [f"SYM{i}" for i in range(adata.n_vars)]
    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)

    # dynamics_map color_by="fstat"
    fig_f = ltx.pl.dynamics_map(dual.total, color_by="fstat")
    assert len(fig_f.axes) >= 1
    plt.close(fig_f)

    # gene_grid symbol titles & dual_contrast symbols
    fig_grid = ltx.pl.gene_grid(dual.total, [str(adata.var_names[0]), str(adata.var_names[1])])
    assert "SYM0" in fig_grid.axes[0].get_title()
    plt.close(fig_grid)

    fig_dual = ltx.pl.dual_contrast(dual, top_n_labels=5)
    ann_texts = [t.get_text() for t in fig_dual.axes[0].texts]
    assert any(t.startswith("SYM") for t in ann_texts)
    plt.close(fig_dual)

    # pathway_trajectories scale="linear"
    fig_pw = ltx.pl.pathway_trajectories(
        dual.total,
        genes=list(adata.var_names[:10]),
        pathway="PW_LIN",
        scale="linear",
    )
    assert "TPM" in fig_pw.axes[0].get_ylabel()
    plt.close(fig_pw)

    # Static report on single-group dataset should not crash on missing DTW columns
    rng = np.random.default_rng(12)
    t_pts = [0.0, 2.0, 4.0, 6.0]
    rows = [{"subject_id": f"s{s}", "group": "solo", "time": float(t)} for s in range(3) for t in t_pts]
    obs = pd.DataFrame(rows, index=pd.Index([f"o{i}" for i in range(len(rows))], dtype=str))
    ad1 = ad.AnnData(
        X=np.asfortranarray(rng.normal(4.0, 0.2, size=(len(obs), 20)), dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i}" for i in range(20)], dtype=str)),
    )
    ltx.tl.fit_trajectories(ad1, df=2)
    s_html = tmp_path / "solo_static.html"
    ltx.pl.export_html_report(ad1, s_html, interactive=False, top_genes=2)
    assert s_html.exists()
    assert "data:image/png;base64," in s_html.read_text(encoding="utf-8")


def test_html_payload_auto_budget_compression_and_js(tmp_path):
    import re
    import subprocess
    from longitx.pl._payload import (
        AUTO_GENE_LIMIT,
        decode_report_payload,
        resolve_gene_budget,
        subsample_indices,
    )

    assert AUTO_GENE_LIMIT == 10_000
    assert resolve_gene_budget("auto", 4_708) == 4_708
    assert resolve_gene_budget("auto", 10_000) == 10_000
    assert resolve_gene_budget("auto", 15_000) == 10_000
    assert resolve_gene_budget("all", 15_000) == 15_000
    assert resolve_gene_budget(0, 15_000) == 15_000
    assert resolve_gene_budget(250, 5_000) == 250

    idx = subsample_indices(50, 25)
    assert len(idx) == 25 and idx[0] == 0 and idx[-1] == 49
    assert len(subsample_indices(12, 25)) == 12

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=40, seed=77)
    ltx.tl.fit_trajectories(adata, df=3)
    ltx.tl.decompose_dynamics(adata)

    gz_html = tmp_path / "report_gz.html"
    plain_html = tmp_path / "report_plain.html"
    ltx.pl.export_html_report(adata, gz_html, compress=True)
    ltx.pl.export_html_report(adata, plain_html, compress=False)

    def _reject_const(val):
        raise AssertionError(f"Non-standard JSON constant: {val}")

    p_gz = decode_report_payload(gz_html.read_text(encoding="utf-8"), "ltx-data", parse_constant=_reject_const)
    p_pl = decode_report_payload(plain_html.read_text(encoding="utf-8"), "ltx-data", parse_constant=_reject_const)
    assert p_gz["contrasts"]["total"]["meta"]["embedded_genes"] == 40
    assert p_gz["contrasts"]["total"]["time_grid"] == p_pl["contrasts"]["total"]["time_grid"]
    assert "obs_values" in p_gz and "samples" in p_gz
    assert "obs_points" not in p_gz
    assert "diff" not in p_gz["contrasts"]["total"]["genes"][0]
    assert len(p_gz["contrasts"]["total"]["time_grid"]) <= 25
    assert "data-encoding=\"gzip+base64\"" in gz_html.read_text(encoding="utf-8")

    # Verify JS syntax with node if available
    raw = gz_html.read_text(encoding="utf-8")
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", raw, re.S | re.I):
        if "octet-stream" in attrs or "application/json" in attrs or not body.strip():
            continue
        js_file = tmp_path / "check.js"
        js_file.write_text(body, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_multicontrast_sample_groups_and_selection_priority(tmp_path):
    from longitx.pl._payload import decode_report_payload
    from longitx.pl.report import _select_interactive_genes

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=60, seed=91)
    groups = sorted(adata.obs["group"].astype(str).unique().tolist())
    assert len(groups) == 2

    res = ltx.LongitxResult(
        adata=adata,
        obs=adata.obs.copy(),
        contrasts={},
        var_annotations=ltx.LongitxResult._extract_var_annotations(adata),
    )
    res.add_contrast("ref_first", reference_group=groups[0], df=3, decompose=True)
    res.add_contrast("ref_second", reference_group=groups[1], df=3, decompose=True)

    rep = tmp_path / "flip_ref.html"
    ltx.pl.export_html_report(res, rep, compress=True)
    payload = decode_report_payload(rep.read_text(encoding="utf-8"), "ltx-data")
    assert payload["sample_groups"] == groups
    assert payload["contrasts"]["ref_first"]["meta"]["groups"] == groups
    assert payload["contrasts"]["ref_second"]["meta"]["groups"] == list(reversed(groups))
    # Verify JS maps sample group indices via SAMPLE_GROUPS
    assert "const SAMPLE_GROUPS = DATA.sample_groups || null;" in rep.read_text(encoding="utf-8")
    assert "groups.indexOf(grpName)" in rep.read_text(encoding="utf-8")

    # _select_interactive_genes prioritizes non-null/DE genes over large-shift null noise
    cr = res.contrasts["ref_first"]
    st = cr.stats.copy()
    st["ltx_pval"] = 0.8
    st["ltx_qval"] = 0.9
    st["ltx_status"] = "ok"
    st["ltx_regime"] = "null"
    st["ltx_phase_lag"] = 0.1
    st["ltx_amplitude_shift"] = 0.1
    # Make genes 0..3 noisy null genes with huge raw shifts
    for i in range(4):
        st.iloc[i, st.columns.get_loc("ltx_phase_lag")] = 50.0
        st.iloc[i, st.columns.get_loc("ltx_amplitude_shift")] = 50.0
    # Make genes 10..17 genuine timing/amplitude hits
    for i in range(10, 14):
        st.iloc[i, st.columns.get_loc("ltx_regime")] = "timing"
        st.iloc[i, st.columns.get_loc("ltx_phase_lag")] = 5.0
        st.iloc[i, st.columns.get_loc("ltx_pval")] = 0.4
        st.iloc[i, st.columns.get_loc("ltx_qval")] = 0.04
    for i in range(14, 18):
        st.iloc[i, st.columns.get_loc("ltx_regime")] = "amplitude"
        st.iloc[i, st.columns.get_loc("ltx_amplitude_shift")] = 5.0
        st.iloc[i, st.columns.get_loc("ltx_pval")] = 0.4
        st.iloc[i, st.columns.get_loc("ltx_qval")] = 0.04
    cr_copy = ltx.ContrastResult(
        name="ref_first",
        stats=st,
        trajectories=cr.trajectories,
        meta=cr.meta,
    )
    res_prio = ltx.LongitxResult(adata=None, obs=adata.obs, contrasts={"ref_first": cr_copy})
    picked = set(_select_interactive_genes(res_prio, 16))
    expected_hits = {str(st.index[i]) for i in range(10, 18)}
    assert expected_hits.issubset(picked), f"missing {expected_hits - picked}"


def test_cluster_html_vectorized_payload_and_js(tmp_path):
    from longitx.pl._payload import decode_report_payload
    from longitx.pl.cluster_report import export_cluster_html

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=40, seed=55)
    adata.var["symbol"] = [f"SYM_{i}" for i in range(adata.n_vars)]
    adata.var["product"] = [f"prod {i}" for i in range(adata.n_vars)]
    ltx.tl.fit_trajectories(adata, df=3)
    cl = ltx.tl.cluster_trajectories(adata, mode="group", n_clusters=3)
    out = tmp_path / "cluster.html"
    export_cluster_html(cl, out, compress=True)
    text = out.read_text(encoding="utf-8")
    payload = decode_report_payload(text, "ltx-cl-data")
    assert payload["meta"]["embedded_genes"] == len(cl.assignments)
    assert len(payload["genes"]) == len(cl.assignments)
    g0 = payload["genes"][0]
    row0 = cl.assignments[cl.assignments["gene"] == g0["gene"]].iloc[0]
    assert g0["symbol"] == str(row0["symbol"])
    assert g0["ann"]["product"] == str(row0["product"])
    assert g0["rank"] == int(row0["rank_in_cluster"])
    assert len(g0["zscore"]) == len(payload["time_grid"])
    assert "renderPanels(lastRows)" in text
    assert "renderTable(lastRows)" in text


def test_phase2_report_embeds_directionality_and_omnibus(tmp_path):
    import re
    import subprocess
    from longitx.pl._payload import decode_report_payload

    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=20, n_timepoints=6, n_per_regime=12, n_null=20, seed=61
    )
    ltx.tl.fit_trajectories(adata, df=3)
    ltx.tl.decompose_dynamics(adata)
    # Mark one gene as omnibus to verify rendering/dropdown support end-to-end
    adata.var.iloc[0, adata.var.columns.get_loc("ltx_regime")] = "omnibus"

    out = tmp_path / "phase2_report.html"
    ltx.pl.export_html_report(adata, out, compress=True)
    text = out.read_text(encoding="utf-8")
    assert '<option value="omnibus">omnibus</option>' in text
    assert ".callout-omnibus" in text
    payload = decode_report_payload(text, "ltx-data")
    c_meta = next(iter(payload["contrasts"].values()))["meta"]
    assert "linear_unit" in c_meta
    g0 = next(iter(payload["contrasts"].values()))["genes"][0]
    for key in ("signed_amp", "max_lfc", "t_max_diff", "t_onset", "t_peak_a", "t_peak_b", "delta_peak", "direction"):
        assert key in g0
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", text, flags=re.S)
    for si, body in enumerate(scripts):
        if not body.strip() or "ltxLoadData" not in body:
            continue
        jsf = tmp_path / f"rep_{si}.js"
        jsf.write_text(body, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(jsf)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_phase3_report_and_cluster_html_multi_pw_dual_shortlist_and_svg_export(tmp_path):
    import re
    import subprocess
    from longitx.pl._payload import decode_report_payload
    from longitx.pl.cluster_report import export_cluster_html

    adata = ltx.datasets.make_small_n_covariate_fixture(n_timepoints=8, n_genes=60, seed=71)
    dual = ltx.tl.run_dual_contrast(adata, covariates=["covariate_a"], df=3)
    ltx.tl.decompose_dynamics(dual.total)
    ltx.tl.decompose_dynamics(dual.adjusted)
    res = ltx.LongitxResult.from_dual_contrast(dual)
    res.add_pathways("total", {"GO_A": list(adata.var_names[:10]), "GO_B": list(adata.var_names[10:20])}, key="go", use_vif=True)
    res.add_pathways("total", {"PF_A": list(adata.var_names[5:15]), "PF_B": list(adata.var_names[20:30])}, key="pfam", use_vif=True)

    rep = tmp_path / "phase3_report.html"
    ltx.pl.export_html_report(res, rep, compress=True)
    r_text = rep.read_text(encoding="utf-8")
    r_payload = decode_report_payload(r_text, "ltx-data")
    assert r_payload["has_dual_regime"] is True
    c_tot = r_payload["contrasts"]["total"]
    assert set(c_tot["pathway_keys"]) == {"go", "pfam"}
    assert "go" in c_tot["pathway_tables"] and "pfam" in c_tot["pathway_tables"]
    assert "dual_regime" in c_tot["genes"][0]
    assert "effect_attenuation" in c_tot["genes"][0]
    for el_id in (
        "ltx-direction",
        "ltx-pw-db",
        "ltx-pw-search",
        "ltx-dual-regime",
        "ltx-shortlist-bar",
        "ltx-overlay-toggle",
        "ltx-save-svg",
        "ltx-save-png",
        "ltx-dyn-svg-btn",
        "ltx-dyn-png-btn",
        "ltx-glossary",
    ):
        assert f'id="{el_id}"' in r_text, f"Missing {el_id} in report.html"

    cl = ltx.tl.cluster_trajectories(res, contrast="total", mode="group", n_clusters=3)
    cl_html = tmp_path / "phase3_cluster.html"
    export_cluster_html(cl, cl_html, compress=True)
    c_text = cl_html.read_text(encoding="utf-8")
    for el_id in (
        "ltx-cl-shortlist-bar",
        "ltx-cl-overlay-pinned",
        "ltx-cl-save-svg",
        "ltx-cl-save-png",
        "ltx-cl-ov-svg",
        "ltx-cl-ov-png",
        "ltx-glossary",
    ):
        assert f'id="{el_id}"' in c_text, f"Missing {el_id} in cluster_report.html"

    for tag, doc in (("rep", r_text), ("cl", c_text)):
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", doc, flags=re.S)
        for si, body in enumerate(scripts):
            if not body.strip() or "ltxLoadData" not in body:
                continue
            jsf = tmp_path / f"{tag}_{si}.js"
            jsf.write_text(body, encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(jsf)], capture_output=True, text=True)
            assert proc.returncode == 0, f"{tag} script {si}: {proc.stderr}"


