"""Tests for I/O ingestion helpers and pathway-level trajectory aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

import longitx as ltx


def test_io_from_length_scaled_tpm_and_nfcore(tmp_path):
    obs = pd.DataFrame(
        {
            "subject_id": ["s1", "s1", "s2", "s2"],
            "group": ["A", "A", "B", "B"],
            "time": [0.0, 1.0, 0.0, 1.0],
        },
        index=["smp1", "smp2", "smp3", "smp4"],
    )
    tpm = pd.DataFrame(
        {
            "smp1": [10.0, 0.0, 50.0],
            "smp2": [15.0, 2.0, 48.0],
            "smp3": [20.0, 1.0, 55.0],
            "smp4": [30.0, 4.0, 60.0],
        },
        index=["G1", "G2", "G3"],
    )
    ad1 = ltx.io.from_length_scaled_tpm(tpm, obs)
    assert ad1.shape == (4, 3)
    assert "length_scaled_tpm" in ad1.layers
    np.testing.assert_allclose(ad1.X, np.log2(np.asarray(ad1.layers["length_scaled_tpm"]) + 1.0))

    # nf-core TSV round-trip
    tpm_path = tmp_path / "salmon.merged.gene_tpm.tsv"
    tpm_out = tpm.copy()
    tpm_out.insert(0, "gene_id", tpm_out.index)
    tpm_out.insert(1, "gene_name", ["GeneOne", "GeneTwo", "GeneThree"])
    tpm_out.to_csv(tpm_path, sep="\t", index=False)

    obs_path = tmp_path / "samples.csv"
    obs_out = obs.copy()
    obs_out.insert(0, "sample_id", obs_out.index)
    obs_out.to_csv(obs_path, index=False)

    ad2 = ltx.io.read_nfcore_rnaseq(tpm_path, obs_path)
    assert ad2.shape == (4, 3)
    assert "gene_name" in ad2.var.columns


def test_io_salmon_kallisto_and_gmt(tmp_path):
    obs = pd.DataFrame(
        {
            "subject_id": ["s1", "s2"],
            "group": ["A", "B"],
            "time": [0.0, 1.0],
        },
        index=["smp1", "smp2"],
    )
    tx2gene = {"tx1": "G1", "tx2": "G1", "tx3": "G2"}

    s_paths = {}
    k_paths = {}
    for sid in ("smp1", "smp2"):
        sp = tmp_path / f"{sid}_quant.sf"
        pd.DataFrame(
            {
                "Name": ["tx1", "tx2", "tx3"],
                "Length": [1000, 1500, 2000],
                "EffectiveLength": [900, 1400, 1900],
                "TPM": [10.0, 5.0, 25.0],
            }
        ).to_csv(sp, sep="\t", index=False)
        s_paths[sid] = sp

        kp = tmp_path / f"{sid}_abundance.tsv"
        pd.DataFrame(
            {
                "target_id": ["tx1", "tx2", "tx3"],
                "length": [1000, 1500, 2000],
                "eff_length": [900, 1400, 1900],
                "tpm": [10.0, 5.0, 25.0],
            }
        ).to_csv(kp, sep="\t", index=False)
        k_paths[sid] = kp

    ad_s = ltx.io.read_salmon_quant(s_paths, obs, tx2gene=tx2gene)
    ad_k = ltx.io.read_kallisto_quant(k_paths, obs, tx2gene=tx2gene)
    assert ad_s.shape == (2, 2)
    assert set(ad_s.var_names) == {"G1", "G2"}
    np.testing.assert_allclose(ad_s.X, ad_k.X)

    gmt_path = tmp_path / "pathways.gmt"
    gmt_path.write_text("PW_AMP\tdesc\tG1\tG2\nPW_NULL\tdesc\tG3\tG4\n", encoding="utf-8")
    gs = ltx.io.read_gmt(gmt_path)
    assert gs == {"PW_AMP": ["G1", "G2"], "PW_NULL": ["G3", "G4"]}


def test_pathway_enrichment_separates_amplitude_vs_timing():
    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=24, n_timepoints=7, n_per_regime=25, n_null=50, seed=44
    )
    ltx.tl.fit_trajectories(adata, df=4)
    ltx.tl.decompose_dynamics(adata)

    amp_genes = list(adata.var_names[adata.var["true_regime"] == "amplitude"])
    tim_genes = list(adata.var_names[adata.var["true_regime"] == "timing"])
    null_genes = list(adata.var_names[adata.var["true_regime"] == "null"][:25])

    gene_sets = {
        "PW_AMPLITUDE": amp_genes,
        "PW_TIMING": tim_genes,
        "PW_NULL": null_genes,
    }
    res_comp = ltx.tl.pathway_enrichment(adata, gene_sets, method="competitive")
    reg_map = dict(zip(res_comp["pathway"], res_comp["pathway_regime"]))
    assert reg_map["PW_AMPLITUDE"] == "amplitude"
    assert reg_map["PW_TIMING"] == "timing"
    assert reg_map["PW_NULL"] == "null"

    res_self = ltx.tl.pathway_enrichment(adata, gene_sets, method="self_contained")
    reg_self = dict(zip(res_self["pathway"], res_self["pathway_regime"]))
    assert reg_self["PW_AMPLITUDE"] in ("amplitude", "both")
    assert reg_self["PW_TIMING"] in ("timing", "both")
    assert "pathway_enrichment" in adata.uns["longitx"]


def test_io_sample_mismatch_raises_value_error():
    import pytest

    obs = pd.DataFrame(
        {
            "subject_id": ["s1", "s2"],
            "group": ["A", "B"],
            "time": [0.0, 1.0],
        },
        index=["smp1", "smp2"],
    )
    tpm_bad = pd.DataFrame(
        {"smp1": [10.0, 20.0], "smp_WRONG": [5.0, 15.0]},
        index=["G1", "G2"],
    )
    with pytest.raises(ValueError, match="Sample ID mismatch"):
        ltx.io.from_length_scaled_tpm(tpm_bad, obs)


def test_io_tximport_exact_length_scaled_tpm_and_custom_cols(tmp_path):
    obs = pd.DataFrame(
        {
            "donor": ["s1", "s2"],
            "arm": ["A", "B"],
            "day": [0.0, 1.0],
        },
        index=["smp1", "smp2"],
    )
    tx2gene = {"tx1": "G1", "tx2": "G1", "tx3": "G2"}
    s_paths = {}
    for sid, mult in (("smp1", 1.0), ("smp2", 2.0)):
        sp = tmp_path / f"{sid}_quant.sf"
        pd.DataFrame(
            {
                "Name": ["tx1", "tx2", "tx3"],
                "Length": [1000, 1500, 2000],
                "EffectiveLength": [900.0, 1400.0, 1900.0],
                "TPM": [10.0 * mult, 5.0 * mult, 25.0 * mult],
                "NumReads": [100.0 * mult, 80.0 * mult, 400.0 * mult],
            }
        ).to_csv(sp, sep="\t", index=False)
        s_paths[sid] = sp

    ad_s = ltx.io.read_salmon_quant(
        s_paths, obs, tx2gene=tx2gene, time_col="day", group_col="arm", subject_col="donor"
    )
    raw = np.asarray(ad_s.layers["length_scaled_tpm"])
    # Each sample's column sum matches its total library mapped read count (NumReads).
    np.testing.assert_allclose(raw[0].sum(), 580.0, rtol=1e-10)
    np.testing.assert_allclose(raw[1].sum(), 1160.0, rtol=1e-10)


def test_pathway_vif_uses_residuals():
    from longitx.tl.pathway import _compute_model_residuals, _estimate_vif

    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=24, n_timepoints=7, n_per_regime=20, n_null=40, seed=44
    )
    ltx.tl.fit_trajectories(adata, df=4)
    ltx.tl.decompose_dynamics(adata)
    amp_genes = list(adata.var_names[adata.var["true_regime"] == "amplitude"])
    tim_genes = list(adata.var_names[adata.var["true_regime"] == "timing"])

    # Residual VIF should be dramatically lower than raw-expression VIF (no signal inflation).
    idx_tim = np.array([adata.var_names.get_loc(g) for g in tim_genes], dtype=int)
    raw_vif = _estimate_vif(np.asarray(adata.X)[:, idx_tim])
    resid_mat, _ = _compute_model_residuals(adata)
    resid_vif = _estimate_vif(resid_mat[:, idx_tim])
    assert resid_vif < raw_vif

    res_vif = ltx.tl.pathway_enrichment(
        adata,
        {"PW_AMP": amp_genes, "PW_TIM": tim_genes},
        method="competitive",
        use_vif=True,
    )
    reg_map = dict(zip(res_vif["pathway"], res_vif["pathway_regime"]))
    assert reg_map["PW_AMP"] == "amplitude"
    assert reg_map["PW_TIM"] == "timing"
    assert np.all(res_vif["vif"].to_numpy() >= 1.0)

    # True self-contained test still detects both pathways even when 60% of all genes are DE.
    res_sc = ltx.tl.pathway_enrichment(
        adata,
        {"PW_AMP": amp_genes, "PW_TIM": tim_genes},
        method="self_contained",
        use_vif=True,
    )
    assert np.all(res_sc["omnibus_qval"].to_numpy() < 0.05)


def test_io_normalization_and_pathway_vif_no_warning():
    import warnings
    import pandas as pd

    rng = np.random.default_rng(101)
    n_obs, n_genes = 12, 80
    base = rng.lognormal(mean=2.5, sigma=0.6, size=(n_obs, n_genes))
    # Inject 3x library scaling differences across samples
    true_sf = np.array([0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 0.6, 0.9, 1.1, 1.3, 1.8, 2.5])
    raw_scaled = base * true_sf[:, None]
    obs = pd.DataFrame(
        {
            "subject_id": [f"s{i // 3}" for i in range(n_obs)],
            "group": ["A" if i < 6 else "B" for i in range(n_obs)],
            "time": [float(i % 3) for i in range(n_obs)],
        },
        index=pd.Index([f"smp_{i}" for i in range(n_obs)], dtype=str),
    )
    tpm_df = pd.DataFrame(
        raw_scaled.T,
        index=pd.Index([f"g{j}" for j in range(n_genes)], dtype=str),
        columns=obs.index,
    )

    for method in ("median_of_ratios", "tmm"):
        ad = ltx.io.from_length_scaled_tpm(tpm_df, obs, normalize=method)
        assert "ltx_size_factor" in ad.obs.columns
        assert ad.uns["longitx"]["normalization"] == method
        sf_hat = ad.obs["ltx_size_factor"].to_numpy(dtype=np.float64)
        # Correlation with true scaling factors should be very high
        corr = float(np.corrcoef(np.log(sf_hat), np.log(true_sf))[0, 1])
        assert corr > 0.96, f"{method} corr={corr:.3f}"

    # Verify pathway_enrichment(..., use_vif=True) emits zero RuntimeWarning with low_expr genes
    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=16, n_timepoints=6, n_per_regime=15, n_null=30, seed=7
    )
    x_mod = np.asarray(adata.X, dtype=np.float64).copy()
    x_mod[:, 0] = 0.0  # low_expr / zero-var gene
    adata.X = x_mod
    ltx.tl.fit_trajectories(adata, df=3)
    ltx.tl.decompose_dynamics(adata)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        ltx.tl.pathway_enrichment(
            adata,
            {"PW_TEST": list(adata.var_names[:20])},
            method="competitive",
            use_vif=True,
        )
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}"


def test_pathway_signed_phase_direction_and_regime_ora():
    adata = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=24, n_timepoints=7, n_per_regime=25, n_null=50, seed=44
    )
    ltx.tl.fit_trajectories(adata, df=4)
    ltx.tl.decompose_dynamics(adata)

    amp_genes = list(adata.var_names[adata.var["true_regime"] == "amplitude"])
    tim_genes = list(adata.var_names[adata.var["true_regime"] == "timing"])
    null_genes = list(adata.var_names[adata.var["true_regime"] == "null"][:25])

    res = ltx.tl.pathway_enrichment(
        adata,
        {"PW_AMP": amp_genes, "PW_TIM": tim_genes, "PW_NULL": null_genes},
        method="competitive",
        use_vif=True,
        max_vif=15.0,
    )
    expected_cols = {
        "phase_dir_pval",
        "phase_dir_qval",
        "phase_direction",
        "n_amp_genes",
        "n_timing_genes",
        "ora_amp_pval",
        "ora_amp_qval",
        "ora_timing_pval",
        "ora_timing_qval",
    }
    assert expected_cols.issubset(set(res.columns))
    assert np.all(res["vif"].to_numpy() <= 15.0 + 1e-12)
    by_pw = res.set_index("pathway")
    assert by_pw.loc["PW_AMP", "ora_amp_qval"] < 0.05
    assert by_pw.loc["PW_TIM", "ora_timing_qval"] < 0.05
    assert by_pw.loc["PW_TIM", "phase_direction"] in ("earlier", "later", "mixed")
    assert by_pw.loc["PW_AMP", "n_amp_genes"] > by_pw.loc["PW_NULL", "n_amp_genes"]
    assert by_pw.loc["PW_TIM", "n_timing_genes"] > by_pw.loc["PW_NULL", "n_timing_genes"]
    assert set(res["phase_direction"].astype(str)).issubset({"earlier", "later", "mixed"})


def test_single_group_pathway_enrichment_and_gff3_edge_cases(tmp_path):
    import anndata as ad

    # 1. Single-group omnibus pathway enrichment
    rng = np.random.default_rng(123)
    t_pts = np.linspace(0.0, 10.0, 6)
    rows = [{"subject_id": f"s{s}", "group": "only", "time": float(t)} for s in range(4) for t in t_pts]
    obs = pd.DataFrame(rows, index=pd.Index([f"o{i}" for i in range(len(rows))], dtype=str))
    x = rng.normal(4.0, 0.2, size=(len(obs), 40))
    x[:, :12] += 2.5 * (obs["time"].to_numpy()[:, None] / 10.0)
    adata = ad.AnnData(X=np.asfortranarray(x, dtype=np.float64), obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(40)]))
    ltx.tl.fit_trajectories(adata, df=2)
    pw_df = ltx.tl.pathway_enrichment(
        adata,
        {"DYNAMIC": [f"G{i}" for i in range(12)], "FLAT": [f"G{i}" for i in range(20, 32)]},
        method="competitive",
        use_vif=True,
    )
    by_pw = pw_df.set_index("pathway")
    assert by_pw.loc["DYNAMIC", "pathway_regime"] == "time"
    assert by_pw.loc["FLAT", "pathway_regime"] == "null"

    # 2. GFF3 %2C comma preservation, repeated Note= keys, URL exclusion, and prokaryotic CDS IDs
    gff = tmp_path / "edge.gff3"
    gff.write_text(
        "##gff-version 3\n"
        "chr1\ttest\tgene\t1\t500\t.\t+\t.\tID=G_PROK;Name=amyE;product=1%2C4-alpha-glucan%20branching%20enzyme\n"
        "chr1\ttest\tCDS\t1\t500\t.\t+\t0\tID=WP_001234.1;Parent=G_PROK;Note=CAZy:GH13;Note=COG:G,1%2C4-alpha-glucan%20branch,see https://example.org/info\n",
        encoding="utf-8",
    )
    tx_df, gi_df = ltx.io.extract_tx2gene_from_gff3(gff)
    assert tx_df.iloc[0]["transcript_id"] == "WP_001234.1"
    assert tx_df.iloc[0]["gene_id"] == "G_PROK"
    rec = gi_df.set_index("gene_id").loc["G_PROK"]
    assert rec["product"] == "1,4-alpha-glucan branching enzyme"
    assert rec["cazy"] == "GH13"
    assert rec["cog"] == "G"
    assert "http" not in gi_df.columns and "https" not in gi_df.columns
    assert "1,4-alpha-glucan branch" in rec["note"]
    assert "https://example.org/info" in rec["note"]


def test_gff3_bsgatlas_prokaryotic_quoted_attrs(tmp_path):
    gff = tmp_path / "bsgatlas.gff"
    gff.write_text(
        "##gff-version 3\n"
        "basu168\tBSGatlas\toperon\t410\t1750\t.\t+\t.\tID=BSGatlas-operon-1;color=#B32496\n"
        "basu168\tBSGatlas\tgene\t410\t1750\t.\t+\t.\tID=BSGatlas-gene-4;Name=dnaA;locus_tag=BSU_00010,BSU00010;Parent=BSGatlas-operon-1\n"
        "basu168\tBSGatlas\ttranscript\t410\t1750\t.\t+\t.\tID=BSGatlas-transcript-4;Parent=BSGatlas-operon-1,BSGatlas-gene-4;comment=\"Based on: BSGatlas\"\n"
        "basu168\tBSGatlas\tCDS\t410\t1750\t.\t+\t0\tID=BSGatlas-gene-4_transcribed;Name=dnaA;Parent=BSGatlas-transcript-4;comment=\"chromosomal replication initiator\";go=\"GO:0000166 nucleotide binding,GO:0003677 DNA binding\";kegg_pathways=\"DNA replication (ko03030),Mismatch repair (ko03430)\";subtiwiki_category=\"SW 1.3.2 Trace metal homeostasis (Cu, Mn, Mo, Ni, Zn),SW 6 Groups of genes\";synonyms=\"dnaA,dnaH\";derives_from=BSGatlas-gene-4\n"
        "basu168\tBSGatlas\tgene\t2000\t2600\t.\t+\t.\tID=BSGatlas-gene-5;Name=xtmA;Parent=BSGatlas-operon-1\n"
        "basu168\tBSGatlas\tCDS\t2000\t2600\t.\t+\t0\tID=BSGatlas-gene-5_transcribed;Name=xtmA;comment=\"phage PBSX; terminase small subunit\";subtiwiki_category=\"SW 1.3.2 Trace metal homeostasis (Cu, Mn, Mo, Ni, Zn),SW 6 Groups of genes\";derives_from=BSGatlas-gene-5\n"
        "basu168\tBSGatlas\tgene\t5000\t5100\t.\t+\t.\tID=BSGatlas-gene-11;Name=Bacillaceae-1;Parent=BSGatlas-operon-1\n"
        "basu168\tBSGatlas\tsRNA\t5000\t5100\t.\t+\t.\tID=BSGatlas-gene-11_transcribed;Name=Bacillaceae-1;derives_from=BSGatlas-gene-11\n",
        encoding="utf-8",
    )
    tx_df, gi_df = ltx.io.extract_tx2gene_from_gff3(
        gff,
        extra_attrs=["kegg_pathways", "subtiwiki_category", "locus_tag"],
    )
    assert "BSGatlas-gene-4" in set(gi_df["gene_id"])
    assert "BSGatlas-gene-5" in set(gi_df["gene_id"])
    assert "BSGatlas-gene-11" in set(gi_df["gene_id"])
    assert "BSGatlas-operon-1" not in set(gi_df["gene_id"])

    by_gid = gi_df.set_index("gene_id")
    rec = by_gid.loc["BSGatlas-gene-4"]
    assert rec["symbol"] == "dnaA"
    assert "BSU_00010" in rec["alias"]
    assert "BSU00010" in rec["alias"]
    assert "dnaH" in rec["alias"]
    assert rec["product"] == "chromosomal replication initiator"
    assert "GO:0000166 nucleotide binding" in rec["go_terms"]
    assert rec["kegg_pathways"] == "DNA replication (ko03030), Mismatch repair (ko03430)"
    assert rec["subtiwiki_category"] == "SW 1.3.2 Trace metal homeostasis (Cu, Mn, Mo, Ni, Zn), SW 6 Groups of genes"
    assert rec["locus_tag"] == "BSU_00010, BSU00010"
    assert '"' not in rec["kegg_pathways"]

    # Quoted semicolon inside comment= must stay intact without truncation
    rec5 = by_gid.loc["BSGatlas-gene-5"]
    assert rec5["product"] == "phage PBSX; terminase small subunit"
    assert '"' not in rec5["product"]

    # GMT writer must preserve parenthetical comma lists
    gmt_path = tmp_path / "sw.gmt"
    n_sets = ltx.io.write_gmt_from_gene_info(gi_df, "subtiwiki_category", gmt_path, min_size=2)
    assert n_sets == 2
    parsed_gmt = ltx.io.read_gmt(gmt_path)
    assert set(parsed_gmt.keys()) == {
        "SW 1.3.2 Trace metal homeostasis (Cu, Mn, Mo, Ni, Zn)",
        "SW 6 Groups of genes",
    }

    tx_map = dict(zip(tx_df["transcript_id"], tx_df["gene_id"]))
    assert tx_map["BSGatlas-transcript-4"] == "BSGatlas-gene-4"
    assert tx_map["BSGatlas-gene-4_transcribed"] == "BSGatlas-gene-4"
    assert tx_map["BSGatlas-gene-11_transcribed"] == "BSGatlas-gene-11"


def test_pathway_regime_omnibus_fallback():
    import anndata as ad

    obs = pd.DataFrame(
        {
            "subject_id": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "time": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        },
        index=pd.Index([f"o{i}" for i in range(8)], dtype=str),
    )
    n_genes = 60
    var = pd.DataFrame(index=pd.Index([f"G{i}" for i in range(n_genes)], dtype=str))
    de_stat = np.full(n_genes, 1.0, dtype=np.float64)
    de_stat[:10] = 20.0
    pval = np.full(n_genes, 0.5, dtype=np.float64)
    pval[:10] = 1e-4
    qval = np.full(n_genes, 0.6, dtype=np.float64)
    qval[:10] = 1e-3
    amp = np.full(n_genes, 0.2, dtype=np.float64)
    lag = np.full(n_genes, 0.5, dtype=np.float64)
    var["ltx_de_stat"] = de_stat
    var["ltx_pval"] = pval
    var["ltx_qval"] = qval
    var["ltx_eb_var"] = 0.1
    var["ltx_status"] = "ok"
    var["ltx_amplitude_shift"] = amp
    var["ltx_phase_lag"] = lag
    var["ltx_regime"] = "null"

    adata = ad.AnnData(
        X=np.asfortranarray(np.zeros((8, n_genes), dtype=np.float64)),
        obs=obs,
        var=var,
        varm={
            "ltx_group_means": np.zeros((n_genes, 2, 10), dtype=np.float64),
            "ltx_spline_coefs": np.zeros((n_genes, 4), dtype=np.float64),
            "ltx_diff_curve": np.zeros((n_genes, 10), dtype=np.float64),
        },
    )
    adata.uns["longitx"] = {
        "schema_version": "0.1.0",
        "formula": "~ group * ns(time, df=1) + (1 | subject_id)",
        "contrast_type": "total",
        "rng_seed": 42,
        "dtw_window": 4,
        "n_permutations": None,
        "small_n_warnings": [],
        "time_col": "time",
        "group_col": "group",
        "subject_col": "subject_id",
        "groups": ["A", "B"],
        "diff_groups": ["A", "B"],
    }
    pw_df = ltx.tl.pathway_enrichment(
        adata,
        {
            "PW_OMNI_ONLY": [f"G{i}" for i in range(10)],
            "PW_NULL": [f"G{i}" for i in range(20, 30)],
        },
        method="competitive",
        use_vif=False,
    )
    by_pw = pw_df.set_index("pathway")
    assert by_pw.loc["PW_OMNI_ONLY", "omnibus_qval"] <= 0.05
    assert by_pw.loc["PW_OMNI_ONLY", "amplitude_qval"] > 0.05
    assert by_pw.loc["PW_OMNI_ONLY", "phase_qval"] > 0.05
    assert by_pw.loc["PW_OMNI_ONLY", "ora_amp_qval"] > 0.05
    assert by_pw.loc["PW_OMNI_ONLY", "ora_timing_qval"] > 0.05
    assert by_pw.loc["PW_OMNI_ONLY", "pathway_regime"] == "omnibus"
    assert by_pw.loc["PW_NULL", "pathway_regime"] == "null"


def test_all_low_expr_pathway_skipped_without_warnings():
    import warnings

    import anndata as ad

    obs = pd.DataFrame(
        {
            "subject_id": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "time": [0.0, 1.0] * 4,
        },
        index=pd.Index([f"o{i}" for i in range(8)], dtype=str),
    )
    n_genes = 20
    var = pd.DataFrame(index=pd.Index([f"G{i}" for i in range(n_genes)], dtype=str))
    de_stat = np.full(n_genes, 1.5, dtype=np.float64)
    pval = np.full(n_genes, 0.4, dtype=np.float64)
    qval = np.full(n_genes, 0.5, dtype=np.float64)
    amp = np.full(n_genes, 0.3, dtype=np.float64)
    lag = np.full(n_genes, 0.2, dtype=np.float64)
    status = np.full(n_genes, "ok", dtype=object)
    # Mark G0..G4 as low_expr with all-NaN stats
    de_stat[:5] = np.nan
    pval[:5] = np.nan
    qval[:5] = np.nan
    amp[:5] = np.nan
    lag[:5] = np.nan
    status[:5] = "low_expr"
    var["ltx_de_stat"] = de_stat
    var["ltx_pval"] = pval
    var["ltx_qval"] = qval
    var["ltx_eb_var"] = 0.1
    var["ltx_status"] = status
    var["ltx_amplitude_shift"] = amp
    var["ltx_phase_lag"] = lag
    var["ltx_regime"] = "null"

    adata = ad.AnnData(
        X=np.asfortranarray(np.zeros((8, n_genes), dtype=np.float64)),
        obs=obs,
        var=var,
        varm={
            "ltx_group_means": np.zeros((n_genes, 2, 10), dtype=np.float64),
            "ltx_spline_coefs": np.zeros((n_genes, 4), dtype=np.float64),
            "ltx_diff_curve": np.zeros((n_genes, 10), dtype=np.float64),
        },
    )
    adata.uns["longitx"] = {
        "schema_version": "0.1.0",
        "formula": "~ group * ns(time, df=1) + (1 | subject_id)",
        "contrast_type": "total",
        "rng_seed": 42,
        "dtw_window": 4,
        "n_permutations": None,
        "small_n_warnings": [],
        "time_col": "time",
        "group_col": "group",
        "subject_col": "subject_id",
        "groups": ["A", "B"],
        "diff_groups": ["A", "B"],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        pw_df = ltx.tl.pathway_enrichment(
            adata,
            {
                "PW_ALL_LOW": [f"G{i}" for i in range(5)],
                "PW_OK": [f"G{i}" for i in range(5, 10)],
            },
            min_size=3,
            use_vif=False,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert list(pw_df["pathway"]) == ["PW_OK"]


def test_gff3_two_pass_and_operon_skip(tmp_path):
    from longitx.io import COMMON_ANNOTATION_COLS, extract_tx2gene_from_gff3
    from longitx.cli.common import split_matrix_annotations

    # Unsorted GFF3 (mRNA before gene) + prokaryotic operon transcript without declared gene parent
    gff = tmp_path / "mixed.gff3"
    gff.write_text(
        "##gff-version 3\n"
        "chr1\tref\tmRNA\t1\t500\t.\t+\t.\tID=tx_1;Parent=gene_1\n"
        "chr1\tref\tgene\t1\t500\t.\t+\t.\tID=gene_1;Name=dnaA;product=initiator\n"
        "chr1\tBSGatlas\ttranscript\t1\t1000\t.\t+\t.\tID=tx_op;Parent=BSGatlas-operon-1;comment=op_note\n"
        "chr1\tref\tCDS\t1\t500\t.\t+\t0\tID=cds_1;Parent=tx_1;product=initiator\n",
        encoding="utf-8",
    )
    tx_df, gi_df = extract_tx2gene_from_gff3(gff)
    gids = set(gi_df["gene_id"])
    assert "gene_1" in gids
    assert "BSGatlas-operon-1" not in gids
    assert "tx_op" not in set(tx_df["transcript_id"])
    assert dict(zip(tx_df["transcript_id"], tx_df["gene_id"]))["tx_1"] == "gene_1"

    # COMMON_ANNOTATION_COLS stays synced between io and cli and strips alias/aliases/product
    from longitx.cli import COMMON_ANNOTATION_COLS as CLI_ANN_COLS

    assert CLI_ANN_COLS == COMMON_ANNOTATION_COLS
    assert {"alias", "aliases", "product"}.issubset(set(COMMON_ANNOTATION_COLS))
    mat = pd.DataFrame(
        {
            "gene_id": ["G1", "G2"],
            "alias": ["a1", "a2"],
            "product": ["p1", "p2"],
            "S1": [1.0, 2.0],
            "S2": [3.0, 4.0],
        }
    )
    expr_df, var_df = split_matrix_annotations(mat)
    assert list(expr_df.columns) == ["S1", "S2"]
    assert var_df is not None and {"alias", "product"}.issubset(set(var_df.columns))


def test_phase1_whitened_vif_unsigned_and_amplitude_direction():
    import anndata as ad
    from longitx.tl.pathway import _compute_model_residuals, _estimate_vif

    rng = np.random.default_rng(303)
    # 1. Whitened residuals remove strong subject random intercept correlation
    rows = []
    t_pts = [0.0, 2.0, 4.0, 6.0, 8.0]
    for grp in ("A", "B"):
        for r in range(6):
            for t in t_pts:
                rows.append({"subject_id": f"{grp}_{r}", "group": grp, "time": t})
    obs = pd.DataFrame(rows, index=pd.Index([f"s{i}" for i in range(len(rows))], dtype=str))
    n_obs, n_genes = len(obs), 30
    x = rng.normal(5.0, 0.2, size=(n_obs, n_genes))
    # Shared subject random intercept across genes 0..9 -> high raw marginal correlation
    for s_i in range(12):
        shared_u = rng.normal(0.0, 2.0)
        x[s_i * 5 : (s_i + 1) * 5, :10] += shared_u
    adata = ad.AnnData(
        X=np.asfortranarray(x, dtype=np.float64),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([f"G{i}" for i in range(n_genes)], dtype=str)),
    )
    ltx.tl.fit_trajectories(adata, df=2)
    resid_w, df_r = _compute_model_residuals(adata)
    assert df_r == float(n_obs - 6)
    raw_vif = _estimate_vif(x[:, :10], unsigned=False)
    wh_vif = _estimate_vif(resid_w[:, :10], unsigned=False)
    assert wh_vif < raw_vif * 0.5, f"expected whitening to drop VIF: wh={wh_vif:.2f} vs raw={raw_vif:.2f}"

    # 2. Mixed-sign correlated module keeps signed VIF ~1 but inflates unsigned VIF
    factor = rng.normal(0.0, 1.0, size=(60, 1))
    signs = np.array([1, -1] * 5)[None, :]
    mixed = factor * signs + rng.normal(0.0, 0.2, size=(60, 10))
    vif_s = _estimate_vif(mixed, unsigned=False)
    vif_u = _estimate_vif(mixed, unsigned=True)
    assert vif_s < 1.5
    assert vif_u > 5.0

    # 3. Signed amplitude_direction recovers up vs down pathways
    ad2 = ltx.datasets.make_suite_c_amplitude_vs_timing(
        n_subjects=24, n_timepoints=7, n_per_regime=20, n_null=40, seed=44
    )
    ltx.tl.fit_trajectories(ad2, df=4)
    ltx.tl.decompose_dynamics(ad2)
    sa = ad2.var["ltx_signed_amplitude"].to_numpy(dtype=np.float64)
    up_genes = list(ad2.var_names[(ad2.var["true_regime"] == "amplitude") & (sa > 0.3)])
    down_genes = list(ad2.var_names[(ad2.var["true_regime"] == "amplitude") & (sa < -0.3)])
    gsets = {}
    if len(up_genes) >= 3:
        gsets["PW_UP"] = up_genes
    if len(down_genes) >= 3:
        gsets["PW_DOWN"] = down_genes
    if not gsets:
        # Force explicit up/down signed_amplitude vectors if fixture is one-sided
        ad2.var.loc[ad2.var_names[:8], "ltx_signed_amplitude"] = 2.0
        ad2.var.loc[ad2.var_names[8:16], "ltx_signed_amplitude"] = -2.0
        gsets = {"PW_UP": list(ad2.var_names[:8]), "PW_DOWN": list(ad2.var_names[8:16])}
    pw = ltx.tl.pathway_enrichment(ad2, gsets, method="competitive")
    by_pw = pw.set_index("pathway")
    assert {"amplitude_direction", "amp_dir_qval", "mean_signed_amplitude", "vif_signed"}.issubset(set(pw.columns))
    if "PW_UP" in by_pw.index:
        assert by_pw.loc["PW_UP", "amplitude_direction"] == "up"
    if "PW_DOWN" in by_pw.index:
        assert by_pw.loc["PW_DOWN", "amplitude_direction"] == "down"


def test_phase2_true_tpm_layer_and_length_debiasing(tmp_path):
    from longitx.schema import validate_adata

    # 10 kb vs 1 kb genes with identical true TPM trajectory -> 10x different lengthScaledTPM counts
    # but identical de-biased peak_tpm after ltx_tpm_scale correction.
    t_pts = [0.0, 2.0, 4.0, 6.0]
    gene_ids = ["G_LONG", "G_SHORT", "G_BG1", "G_BG2", "G_BG3", "G_BG4"]
    lengths = [10000.0, 1000.0, 2000.0, 2000.0, 2000.0, 2000.0]

    rows = []
    qpaths = {}
    for grp in ("A", "B"):
        for rep in range(2):
            for ti, t in enumerate(t_pts):
                sid = f"{grp}_{rep}_{ti}"
                rows.append({"subject_id": f"{grp}_{rep}", "group": grp, "time": t})
                # Identical true TPM trajectory for G_LONG and G_SHORT (100 -> 400)
                val_sig = 100.0 + 300.0 * (t / 6.0)
                tpms = np.array([val_sig, val_sig, 50.0, 60.0, 70.0, 80.0], dtype=np.float64)
                eff_lens = np.array(lengths, dtype=np.float64)
                raw_cnt = tpms * eff_lens
                # Scale total reads to ~1e6 per sample
                counts = raw_cnt * (1e6 / np.sum(raw_cnt))
                df = pd.DataFrame(
                    {
                        "target_id": gene_ids,
                        "length": eff_lens,
                        "eff_length": eff_lens,
                        "est_counts": counts,
                        "tpm": tpms * (1e6 / np.sum(tpms)),
                    }
                )
                p = tmp_path / f"{sid}.tsv"
                df.to_csv(p, sep="\t", index=False)
                qpaths[sid] = p

    obs = pd.DataFrame(rows, index=pd.Index(list(qpaths.keys()), dtype=str))
    adata = ltx.io.read_kallisto_quant(qpaths, obs, normalize="none")
    validate_adata(adata)
    assert "tpm" in adata.layers
    assert adata.layers["tpm"].dtype == np.float64
    assert adata.layers["tpm"].shape == adata.shape
    assert "ltx_gene_length" in adata.var.columns
    assert "ltx_tpm_scale" in adata.var.columns
    assert adata.uns["longitx"]["expression_unit"] == "length_scaled_counts"
    assert adata.uns["longitx"]["has_true_tpm"] is True

    # lengthScaledTPM counts differ by 10x, whereas true TPM layer matches exactly
    i_long = int(adata.var_names.get_loc("G_LONG"))
    i_short = int(adata.var_names.get_loc("G_SHORT"))
    np.testing.assert_allclose(
        adata.layers["length_scaled_tpm"][:, i_long],
        10.0 * adata.layers["length_scaled_tpm"][:, i_short],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        adata.layers["tpm"][:, i_long],
        adata.layers["tpm"][:, i_short],
        rtol=1e-6,
    )

    ltx.tl.fit_trajectories(adata, df=2, weights=None)
    cl = ltx.tl.cluster_trajectories(adata, mode="group", group="A", n_clusters=2, include_constitutive=False)
    by_g = cl.assignments.set_index("gene")
    pk_long = float(by_g.loc["G_LONG", "peak_tpm"])
    pk_short = float(by_g.loc["G_SHORT", "peak_tpm"])
    assert abs(pk_long - pk_short) / max(pk_long, pk_short) < 0.05


def test_phase3_gmt_case_insensitive_and_version_stripped_mapping():
    from longitx.io import map_gene_sets

    var_names = ["ENSG00001.5", "ENSG00002.3", "ENSG00003.1"]
    var_df = pd.DataFrame(
        {"symbol": ["ACT1", "PGK1", "HSP30"], "alias": ["END7,YFL039C", "YCR012W", ""]},
        index=pd.Index(var_names, dtype=str),
    )

    # Version-stripped IDs against versioned var_names
    mapped_ver, via_ver = map_gene_sets(
        {"PW_VER": ["ENSG00001", "ENSG00002"]}, var_names, var_df=var_df
    )
    assert mapped_ver["PW_VER"] == ["ENSG00001.5", "ENSG00002.3"]
    assert via_ver == "var_names(ci)"

    # Case-insensitive symbol fallback
    mapped_sym, via_sym = map_gene_sets(
        {"PW_SYM": ["act1", "pgk1"]}, var_names, var_df=var_df
    )
    assert mapped_sym["PW_SYM"] == ["ENSG00001.5", "ENSG00002.3"]
    assert via_sym == "var[symbol](ci)"

    # Explicit id_col with mixed-case alias
    mapped_al, via_al = map_gene_sets(
        {"PW_AL": ["end7", "ycr012w"]}, var_names, var_df=var_df, id_col="alias"
    )
    assert mapped_al["PW_AL"] == ["ENSG00001.5", "ENSG00002.3"]
    assert via_al == "var[alias](ci)"



