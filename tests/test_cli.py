"""End-to-end tests for the ``longitx <subcmd>`` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from longitx.cli import main as cli_main


def _make_synthetic_files(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_genes = 40
    t_a = [0.0, 2.0, 4.0, 6.0, 8.0]
    t_b = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]  # async range -> overlap [1, 8]
    rows = []
    idx = 0
    for grp, times in (("ctrl", t_a), ("treated", t_b)):
        for rep in range(2):
            for t in times:
                rows.append(
                    {
                        "sample_id": f"S{idx:02d}",
                        "subject_id": f"{grp}_{rep}",
                        "group": grp,
                        "time": float(t),
                    }
                )
                idx += 1
    obs = pd.DataFrame(rows)
    covs = pd.DataFrame(
        {
            "subject_id": obs["subject_id"],
            "time": obs["time"],
            "env_metric": obs["time"] * 0.5 + rng.normal(0, 0.1, size=len(obs)),
        }
    )

    gene_ids = [f"ENSG{i:04d}" for i in range(n_genes)]
    symbols = [f"SYM{i:02d}" for i in range(n_genes)]
    biotypes = ["protein_coding" if i < 30 else "ncRNA" for i in range(n_genes)]
    base = rng.lognormal(mean=3.0, sigma=0.4, size=(n_genes, len(obs)))
    # Inject amplitude shift in first 10 genes and timing-like shift in next 10
    t_arr = obs["time"].to_numpy(dtype=np.float64)
    g_arr = obs["group"].to_numpy()
    for gi in range(10):
        base[gi] *= np.where(g_arr == "treated", 3.0, 1.0)
    for gi in range(10, 20):
        wave_a = np.exp(-0.5 * ((t_arr - 3.0) / 1.5) ** 2)
        wave_b = np.exp(-0.5 * ((t_arr - 5.5) / 1.5) ** 2)
        base[gi] *= 1.0 + 3.0 * np.where(g_arr == "treated", wave_b, wave_a)

    mat_df = pd.DataFrame(base, columns=obs["sample_id"].tolist())
    mat_df.insert(0, "gene_id", gene_ids)
    mat_df.insert(1, "gene_name", symbols)

    samples_csv = tmp_path / "samples.csv"
    covs_csv = tmp_path / "covs.csv"
    matrix_tsv = tmp_path / "tpm.tsv"
    gene_info_tsv = tmp_path / "genes.tsv"
    gmt_path = tmp_path / "sets.gmt"

    obs.to_csv(samples_csv, index=False)
    covs.to_csv(covs_csv, index=False)
    mat_df.to_csv(matrix_tsv, sep="\t", index=False)
    pd.DataFrame({"gene_id": gene_ids, "symbol": symbols, "biotype": biotypes}).to_csv(
        gene_info_tsv, sep="\t", index=False
    )
    # GMT uses gene SYMBOLS (not ENSG IDs) to test auto-mapping
    gmt_lines = [
        "SET_AMP\tdesc\t" + "\t".join(symbols[:10]),
        "SET_TIM\tdesc\t" + "\t".join(symbols[10:20]),
        "SET_NULL\tdesc\t" + "\t".join(symbols[20:30]),
    ]
    gmt_path.write_text("\n".join(gmt_lines) + "\n", encoding="utf-8")

    return {
        "samples": samples_csv,
        "covs": covs_csv,
        "matrix": matrix_tsv,
        "gene_info": gene_info_tsv,
        "gmt": gmt_path,
        "obs": obs,
        "gene_ids": gene_ids,
        "symbols": symbols,
    }


def test_cli_lazy_import_and_fast_help():
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "longitx", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    assert "init" in proc.stdout and "run" in proc.stdout and "table" in proc.stdout
    assert elapsed < 1.5, f"CLI --help took {elapsed:.3f}s"

    # Verify importing longitx.cli does not pull in heavy plotting/stats modules
    check_code = (
        "import sys, longitx.cli; "
        "assert 'matplotlib' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "assert 'anndata' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", check_code], check=True)


def test_cli_init_templates_and_overwrite_guard(tmp_path):
    fx = _make_synthetic_files(tmp_path)

    # Blank + starter config
    blank_csv = tmp_path / "blank.csv"
    cfg_toml = tmp_path / "longitx.toml"
    rc = cli_main(["init", "-o", str(blank_csv), "--with-config", str(cfg_toml)])
    assert rc == 0 and blank_csv.exists() and cfg_toml.exists()
    assert "covariate_1" in blank_csv.read_text(encoding="utf-8")

    # Overwrite refused without --force
    assert cli_main(["init", "-o", str(blank_csv)]) == 2
    assert cli_main(["init", "-o", str(blank_csv), "--force"]) == 0

    # From matrix (skips gene_name annotation col)
    from_mat = tmp_path / "from_mat.csv"
    assert cli_main(["init", "--from-matrix", str(fx["matrix"]), "-o", str(from_mat)]) == 0
    df_mat = pd.read_csv(from_mat)
    assert "S00" in df_mat["sample_id"].tolist()
    assert "gene_name" not in df_mat["sample_id"].tolist()

    # From kallisto directory
    qdir = tmp_path / "quant"
    for sid in ("A1", "A2"):
        sd = qdir / sid
        sd.mkdir(parents=True)
        pd.DataFrame(
            {"target_id": ["tx1", "tx2"], "length": [1000, 1000], "eff_length": [900, 900], "est_counts": [10, 20], "tpm": [10.0, 20.0]}
        ).to_csv(sd / "abundance.tsv", sep="\t", index=False)
    from_dir = tmp_path / "from_dir.csv"
    assert cli_main(["init", "--from-dir", str(qdir), "-o", str(from_dir)]) == 0
    df_dir = pd.read_csv(from_dir)
    assert df_dir["sample_id"].tolist() == ["A1", "A2"]
    assert all("abundance.tsv" in p for p in df_dir["quant_file"].tolist())


def test_cli_check_and_prepare(tmp_path, capsys):
    fx = _make_synthetic_files(tmp_path)

    # Valid check with --merge-covariates and --json
    rc = cli_main(
        [
            "check",
            "--samples", str(fx["samples"]),
            "--matrix", str(fx["matrix"]),
            "--merge-covariates", str(fx["covs"]),
            "--covariates", "env_metric",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["inference_mode"] == "small_n_eb"
    assert out["overlap_time_range"] == [1.0, 8.0]
    assert any("Asynchronous" in w for w in out["warnings"])
    assert "env_metric" in out["candidate_numeric_covariates"]

    # Invalid sample mismatch returns exit code 1
    bad_obs = fx["obs"].copy()
    bad_obs.loc[0, "sample_id"] = "MISSING_ID"
    bad_csv = tmp_path / "bad_samples.csv"
    bad_obs.to_csv(bad_csv, index=False)
    rc_bad = cli_main(["check", "--samples", str(bad_csv), "--matrix", str(fx["matrix"]), "--json"])
    assert rc_bad == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["valid"] is False

    # Prepare into reusable .h5ad
    h5ad_path = tmp_path / "prepared.h5ad"
    rc_prep = cli_main(
        [
            "prepare",
            "--samples", str(fx["samples"]),
            "--matrix", str(fx["matrix"]),
            "--merge-covariates", str(fx["covs"]),
            "--gene-info", str(fx["gene_info"]),
            "--normalize", "median_of_ratios",
            "-o", str(h5ad_path),
        ]
    )
    assert rc_prep == 0 and h5ad_path.exists()
    import anndata as ad

    loaded = ad.read_h5ad(h5ad_path)
    assert loaded.shape == (len(fx["obs"]), 40)
    assert "env_metric" in loaded.obs.columns
    assert "ltx_size_factor" in loaded.obs.columns
    assert "symbol" in loaded.var.columns and "biotype" in loaded.var.columns


def test_cli_run_pathways_report_plot_table(tmp_path, capsys):
    fx = _make_synthetic_files(tmp_path)
    out_dir = tmp_path / "bundle"

    # End-to-end run via TOML config with CLI override (--scale linear)
    cfg_path = tmp_path / "run.toml"
    cfg_path.write_text(
        f"""
[input]
samples = "{fx['samples']}"
matrix = "{fx['matrix']}"
merge_covariates = "{fx['covs']}"
gene_info = "{fx['gene_info']}"
normalize = "median_of_ratios"

[model]
df = 2
weights = "voom"
covariates = ["env_metric"]
eval_domain = "overlap"

[pathways]
gmt = "{fx['gmt']}"
pathway_method = "competitive"
use_vif = true

[output]
output = "{out_dir}"
format = "tsv"
scale = "log2"
""",
        encoding="utf-8",
    )
    rc = cli_main(["run", "--config", str(cfg_path), "--scale", "linear"])
    assert rc == 0
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "report.html").exists()
    rep_txt = (out_dir / "report.html").read_text(encoding="utf-8")
    assert 'id="ltx-pw-tbody"' in rep_txt
    from longitx.pl._payload import decode_report_payload

    assert decode_report_payload(rep_txt, "ltx-data")["default_scale"] == "linear"

    # Re-run pathways into the same bundle under a new key + update report
    rc_pw = cli_main(
        [
            "pathways",
            str(out_dir),
            "--gmt", str(fx["gmt"]),
            "--key", "extra",
            "--no-vif",
            "--update-report",
        ]
    )
    assert rc_pw == 0

    # Rebuild report standalone
    rep2 = tmp_path / "custom_report.html"
    assert cli_main(["report", str(out_dir), "-o", str(rep2), "--scale", "linear"]) == 0
    assert rep2.exists()

    # Export plots (gene, dynamics, qc)
    fig_gene = tmp_path / "g0.png"
    assert cli_main(["plot", str(out_dir), "--kind", "gene", "--genes", "ENSG0000", "--scale", "linear", "-o", str(fig_gene)]) == 0
    assert fig_gene.exists() and fig_gene.stat().st_size > 1000
    fig_dyn = tmp_path / "dyn.png"
    assert cli_main(["plot", str(out_dir), "--kind", "dynamics", "-o", str(fig_dyn)]) == 0
    assert fig_dyn.exists()
    fig_qc = tmp_path / "qc.png"
    assert cli_main(["plot", str(out_dir), "--kind", "qc", "-o", str(fig_qc)]) == 0
    assert fig_qc.exists()

    # Inspect tables (gene JSON + pathway TSV)
    capsys.readouterr()
    assert cli_main(["table", str(out_dir), "--top", "5", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 5
    assert "symbol" in rows[0]

    assert cli_main(["table", str(out_dir), "--pathways", "extra", "--format", "tsv"]) == 0
    pw_out = capsys.readouterr().out
    assert "SET_AMP" in pw_out and "phase_direction" in pw_out


def test_cli_run_from_kallisto_quant_files_and_tx2gene(tmp_path):
    rng = np.random.default_rng(13)
    qdir = tmp_path / "kal"
    rows = []
    for grp in ("A", "B"):
        for rep in range(2):
            for t in (0.0, 2.0, 4.0, 6.0):
                sid = f"{grp}_{rep}_t{int(t)}"
                sd = qdir / sid
                sd.mkdir(parents=True)
                n_tx = 12
                tpms = rng.uniform(5.0, 50.0, size=n_tx)
                if grp == "B":
                    tpms[:4] *= 2.5
                pd.DataFrame(
                    {
                        "target_id": [f"tx{i}" for i in range(n_tx)],
                        "length": [1000] * n_tx,
                        "eff_length": [900.0] * n_tx,
                        "est_counts": tpms * 10.0,
                        "tpm": tpms,
                    }
                ).to_csv(sd / "abundance.tsv", sep="\t", index=False)
                rows.append(
                    {
                        "sample_id": sid,
                        "quant_file": str((sd / "abundance.tsv").relative_to(tmp_path)),
                        "subject_id": f"{grp}_{rep}",
                        "group": grp,
                        "time": t,
                    }
                )
    samples = tmp_path / "samples.csv"
    pd.DataFrame(rows).to_csv(samples, index=False)
    tx2gene = tmp_path / "tx2gene.tsv"
    pd.DataFrame(
        {
            "tx_id": [f"tx{i}" for i in range(12)],
            "gene_id": [f"G{i}" for i in range(12)],
            "symbol": [f"GSYM{i}" for i in range(12)],
        }
    ).to_csv(tx2gene, sep="\t", index=False)

    out_dir = tmp_path / "kal_out"
    rc = cli_main(
        [
            "run",
            "--samples", str(samples),
            "--tx2gene", str(tx2gene),
            "--df", "2",
            "--format", "tsv",
            "-o", str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "var_annotations.tsv").exists()


def test_cli_subprocess_end_to_end(tmp_path):
    """Exercise the full CLI chain via real subprocess calls (python -m longitx)."""
    fx = _make_synthetic_files(tmp_path)
    out_dir = tmp_path / "subproc_bundle"
    prep_h5ad = tmp_path / "prep.h5ad"

    def _run(*cmd: str, expect: int = 0) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [sys.executable, "-m", "longitx", *cmd],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == expect, f"cmd={cmd} rc={proc.returncode}\nstderr={proc.stderr}"
        return proc

    _run("check", "--samples", str(fx["samples"]), "--matrix", str(fx["matrix"]), "--merge-covariates", str(fx["covs"]))
    _run(
        "prepare",
        "--samples", str(fx["samples"]),
        "--matrix", str(fx["matrix"]),
        "--merge-covariates", str(fx["covs"]),
        "--gene-info", str(fx["gene_info"]),
        "--normalize", "median_of_ratios",
        "-o", str(prep_h5ad),
    )
    _run(
        "run",
        "--adata", str(prep_h5ad),
        "--df", "2",
        "--gmt", str(fx["gmt"]),
        "--format", "tsv",
        "-o", str(out_dir),
    )
    _run("pathways", str(out_dir), "--gmt", str(fx["gmt"]), "--key", "sc", "--method", "self_contained", "--no-vif", "--update-report")
    tbl = _run("table", str(out_dir), "--pathways", "sc", "--format", "json")
    assert len(json.loads(tbl.stdout)) == 3
    fig_path = tmp_path / "dyn.png"
    _run("plot", str(out_dir), "--kind", "dynamics", "-o", str(fig_path))
    assert fig_path.exists() and fig_path.stat().st_size > 1000
    rep_path = tmp_path / "rep_lin.html"
    _run("report", str(out_dir), "--scale", "linear", "-o", str(rep_path))
    assert rep_path.exists()


def test_cli_tx2gene_demo_cluster_and_all_pairwise(tmp_path):
    # 1. tx2gene from Ensembl FASTA + GTF
    fa = tmp_path / "cdna.fa"
    fa.write_text(
        ">ENST00001.2 cdna chromosome:GRCh38 gene:ENSG00001.5 gene_biotype:protein_coding gene_symbol:ALPHA\nACGT\n"
        ">ENST00002.1 cdna chromosome:GRCh38 gene:ENSG00002.3 gene_biotype:lncRNA gene_symbol:BETA\nACGT\n",
        encoding="utf-8",
    )
    tx_fa = tmp_path / "tx_fa.tsv"
    gi_fa = tmp_path / "gi_fa.tsv"
    assert cli_main(["tx2gene", "--fasta", str(fa), "--strip-version", "-o", str(tx_fa), "--gene-info", str(gi_fa)]) == 0
    tx_df = pd.read_csv(tx_fa, sep="\t")
    assert tx_df["transcript_id"].tolist() == ["ENST00001", "ENST00002"]
    gi_df = pd.read_csv(gi_fa, sep="\t")
    assert gi_df["symbol"].tolist() == ["ALPHA", "BETA"]

    gtf = tmp_path / "ann.gtf"
    gtf.write_text(
        'chr1\tHAVANA\ttranscript\t1\t100\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "SYM1"; gene_type "protein_coding";\n',
        encoding="utf-8",
    )
    tx_gtf = tmp_path / "tx_gtf.tsv"
    gi_gtf = tmp_path / "gi_gtf.tsv"
    assert cli_main(["tx2gene", "--gtf", str(gtf), "-o", str(tx_gtf), "--gene-info", str(gi_gtf)]) == 0
    assert pd.read_csv(gi_gtf, sep="\t")["symbol"].tolist() == ["SYM1"]

    # 1b. tx2gene from GFF3 (eukaryotic + prokaryotic Name=, Alias=, product=, extra-attrs, ##FASTA stop)
    gff3 = tmp_path / "custom.gff3"
    gff3.write_text(
        "##gff-version 3\n"
        "chr1\tcustom\tgene\t1\t500\t.\t+\t.\tID=LOC_001;Name=alphaA;Alias=OLD_001,ALT_A;gene_biotype=protein_coding;old_locus_tag=YL001\n"
        "chr1\tcustom\tmRNA\t1\t500\t.\t+\t.\tID=TX_001;Parent=LOC_001;product=alpha%20synthase\n"
        "chr1\tcustom\tgene\t600\t1200\t.\t-\t.\tID=LOC_002;Name=betaB;Alias=OLD_002\n"
        "chr1\tcustom\tCDS\t600\t1200\t.\t-\t0\tID=CDS_002;Parent=LOC_002;product=beta%20kinase;old_locus_tag=YL002\n"
        "##FASTA\n"
        ">chr1\nACGTACGTACGT\n",
        encoding="utf-8",
    )
    tx_g3 = tmp_path / "tx_g3.tsv"
    gi_g3 = tmp_path / "gi_g3.tsv"
    assert (
        cli_main(
            [
                "tx2gene",
                "--gff3", str(gff3),
                "--extra-attrs", "old_locus_tag",
                "-o", str(tx_g3),
                "--gene-info", str(gi_g3),
            ]
        )
        == 0
    )
    gi_g3_df = pd.read_csv(gi_g3, sep="\t").set_index("gene_id")
    assert gi_g3_df.loc["LOC_001", "symbol"] == "alphaA"
    assert gi_g3_df.loc["LOC_001", "alias"] == "OLD_001,ALT_A"
    assert gi_g3_df.loc["LOC_001", "product"] == "alpha synthase"
    assert gi_g3_df.loc["LOC_001", "old_locus_tag"] == "YL001"
    assert gi_g3_df.loc["LOC_002", "alias"] == "OLD_002"
    assert gi_g3_df.loc["LOC_002", "product"] == "beta kinase"

    # Alias-aware GMT auto-mapping
    from longitx.io import map_gene_sets

    mapped, src = map_gene_sets({"PW_ALIAS": ["OLD_001", "ALT_A", "OLD_002"]}, ["LOC_001", "LOC_002"], var_df=gi_g3_df)
    assert src == "var[alias]"
    assert mapped["PW_ALIAS"] == ["LOC_001", "LOC_002"]

    # 1c. funannotate2 GFF3 (nested Note=key:value, Dbxref=DB:ID, Ontology_term=, EC_number=, --gmt-out)
    f2_gff = tmp_path / "funannotate2.gff3"
    f2_gff.write_text(
        "##gff-version 3\n"
        "contig_1\tfunannotate2\tgene\t1\t900\t.\t+\t.\tID=FUN2_000001;Name=ACT1;Alias=ACT_OLD,YOR001;\n"
        "contig_1\tfunannotate2\tmRNA\t1\t900\t.\t+\t.\tID=FUN2_000001-T1;Parent=FUN2_000001;Alias=ACT_OLD,YOR001;"
        "product=actin-like%20protein;EC_number=3.6.4.1;Ontology_term=GO:0005524,GO:0005737;"
        "Dbxref=PFAM:PF00022,InterPro:IPR004000,UniProtKB/Swiss-Prot:P60010;"
        "Note=CAZy:GH5,MEROPS:MER0001 S08,BUSCO:16968at33183 [fungi_odb10] actin,COG:Z,85.2% identical to YEAST actin;\n",
        encoding="utf-8",
    )
    f2_tx = tmp_path / "f2_tx2gene.tsv"
    f2_gi = tmp_path / "f2_gene_info.tsv"
    f2_gmt = tmp_path / "f2_gmts"
    assert (
        cli_main(
            [
                "tx2gene",
                "--gff3", str(f2_gff),
                "--preset", "funannotate2",
                "--gmt-out", str(f2_gmt),
                "-o", str(f2_tx),
                "--gene-info", str(f2_gi),
            ]
        )
        == 0
    )
    f2_df = pd.read_csv(f2_gi, sep="\t").set_index("gene_id")
    assert f2_df.loc["FUN2_000001", "symbol"] == "ACT1"
    assert f2_df.loc["FUN2_000001", "alias"] == "ACT_OLD,YOR001"
    assert f2_df.loc["FUN2_000001", "ec_number"] == "3.6.4.1"
    assert "GO:0005524" in f2_df.loc["FUN2_000001", "go_terms"]
    assert f2_df.loc["FUN2_000001", "pfam"] == "PF00022"
    assert f2_df.loc["FUN2_000001", "interpro"] == "IPR004000"
    assert f2_df.loc["FUN2_000001", "uniprot"] == "P60010"
    assert f2_df.loc["FUN2_000001", "cazy"] == "GH5"
    assert "MER0001 S08" in f2_df.loc["FUN2_000001", "merops"]
    assert "16968at33183" in f2_df.loc["FUN2_000001", "busco"]
    assert f2_df.loc["FUN2_000001", "cog"] == "Z"
    assert "85.2% identical" in f2_df.loc["FUN2_000001", "note"]
    assert (f2_gmt / "go_terms.gmt").exists()
    assert (f2_gmt / "pfam.gmt").exists()
    assert (f2_gmt / "cazy.gmt").exists()

    # 1d. NCBI RefSeq GFF3 (gene-/rna- prefix stripping, locus_tag=, gene_synonym=)
    ncbi_gff = tmp_path / "ncbi.gff3"
    ncbi_gff.write_text(
        "##gff-version 3\n"
        "NC_001133.9\tRefSeq\tgene\t1\t500\t.\t+\t.\tID=gene-ACT1;locus_tag=YFL039C;Name=ACT1;gene_synonym=END7,YFL039C_OLD;Dbxref=GeneID:850504\n"
        "NC_001133.9\tRefSeq\tmRNA\t1\t500\t.\t+\t.\tID=rna-NM_001179927.1;Parent=gene-ACT1;locus_tag=YFL039C;product=actin\n",
        encoding="utf-8",
    )
    ncbi_tx = tmp_path / "ncbi_tx.tsv"
    ncbi_gi = tmp_path / "ncbi_gi.tsv"
    assert cli_main(["tx2gene", "--gff3", str(ncbi_gff), "-o", str(ncbi_tx), "--gene-info", str(ncbi_gi)]) == 0
    ndf = pd.read_csv(ncbi_gi, sep="\t").set_index("gene_id")
    assert "YFL039C" in ndf.index
    assert "END7" in ndf.loc["YFL039C", "alias"]
    assert str(ndf.loc["YFL039C", "geneid"]) == "850504"
    assert ndf.loc["YFL039C", "product"] == "actin"

    # 1e. Ensembl GFF3 (gene:/transcript: prefix stripping, gene_id=, transcript_id=, description=)
    ens_gff = tmp_path / "ensembl.gff3"
    ens_gff.write_text(
        "##gff-version 3\n"
        "17\tensembl_havana\tgene\t7661779\t7687550\t.\t-\t.\tID=gene:ENSG00000141510;gene_id=ENSG00000141510;Name=TP53;biotype=protein_coding;description=tumor%20protein%20p53\n"
        "17\tensembl_havana\tmRNA\t7661779\t7687550\t.\t-\t.\tID=transcript:ENST00000269305;Parent=gene:ENSG00000141510;transcript_id=ENST00000269305\n",
        encoding="utf-8",
    )
    ens_tx = tmp_path / "ens_tx.tsv"
    ens_gi = tmp_path / "ens_gi.tsv"
    assert cli_main(["tx2gene", "--gff3", str(ens_gff), "-o", str(ens_tx), "--gene-info", str(ens_gi)]) == 0
    edf = pd.read_csv(ens_gi, sep="\t").set_index("gene_id")
    assert "ENSG00000141510" in edf.index
    assert edf.loc["ENSG00000141510", "symbol"] == "TP53"
    assert edf.loc["ENSG00000141510", "product"] == "tumor protein p53"
    assert pd.read_csv(ens_tx, sep="\t")["transcript_id"].tolist() == ["ENST00000269305"]

    # 2. demo (dual_contrast + single_group)
    demo_dir = tmp_path / "demo_dc"
    assert cli_main(["demo", "-o", str(demo_dir), "--mode", "dual_contrast", "--format", "tsv"]) == 0
    assert (demo_dir / "report.html").exists()
    assert (demo_dir / "cluster_profiles.png").exists()

    demo_1g = tmp_path / "demo_1g"
    assert cli_main(["demo", "-o", str(demo_1g), "--mode", "single_group", "--format", "tsv"]) == 0
    assert (demo_1g / "report.html").exists()
    assert (demo_1g / "clusters_ranked.tsv").exists()

    # 3. cluster subcommand on demo bundle
    cl_dir = tmp_path / "cl_out"
    assert cli_main(["cluster", str(demo_dir), "--n-clusters", "3", "--rank-by", "tpm_amplitude", "-o", str(cl_dir)]) == 0
    assert (cl_dir / "clusters_summary.tsv").exists()
    assert (cl_dir / "clusters_ranked.tsv").exists()
    assert (cl_dir / "cluster_profiles.png").exists()
    assert (cl_dir / "cluster_report.html").exists()
    assert list((cl_dir / "per_cluster").glob("*.tsv"))
    cl_html = (cl_dir / "cluster_report.html").read_text(encoding="utf-8")
    assert 'id="ltx-cl-cards"' in cl_html
    assert 'id="ltx-cl-tbody"' in cl_html
    assert "https://" not in cl_html
    assert 'src="http' not in cl_html

    # 4. --all-pairwise on 3-group synthetic dataset
    rng = np.random.default_rng(31)
    rows = []
    idx = 0
    for grp in ("A", "B", "C"):
        for rep in range(2):
            for t in (0.0, 2.0, 4.0, 6.0):
                rows.append({"sample_id": f"P{idx}", "subject_id": f"{grp}_{rep}", "group": grp, "time": t})
                idx += 1
    obs3 = pd.DataFrame(rows)
    x3 = rng.lognormal(2.5, 0.25, size=(20, len(obs3)))
    mat3 = pd.DataFrame(x3, columns=obs3["sample_id"].tolist())
    mat3.insert(0, "gene_id", [f"G{i}" for i in range(20)])
    s3 = tmp_path / "s3.csv"
    m3 = tmp_path / "m3.tsv"
    obs3.to_csv(s3, index=False)
    mat3.to_csv(m3, sep="\t", index=False)
    pw_out = tmp_path / "pw3"
    assert cli_main(["run", "--samples", str(s3), "--matrix", str(m3), "--df", "2", "--all-pairwise", "--format", "tsv", "-o", str(pw_out)]) == 0
    manifest = json.loads((pw_out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["contrasts"]) == 4  # total (omnibus) + B_vs_A + C_vs_A + C_vs_B

    # 5. Audit regression checks: unknown TOML key, --color-by fstat, --gmt-min-size, report_scale preservation
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text('[model]\nqval_threshold = 0.05\n', encoding="utf-8")
    assert cli_main(["run", "--config", str(bad_toml), "-o", str(tmp_path / "bad_out")]) == 2

    dyn_fstat = tmp_path / "dyn_fstat.png"
    assert cli_main(["plot", str(demo_dir), "--kind", "dynamics", "--color-by", "fstat", "-o", str(dyn_fstat)]) == 0
    assert dyn_fstat.exists()

    demo_genes = pd.read_csv(demo_dir / "tables" / "contrast_total.tsv", sep="\t", usecols=[0]).iloc[:2, 0].astype(str).tolist()
    grid_c = tmp_path / "grid_adj.png"
    assert (
        cli_main(
            [
                "plot",
                str(demo_dir),
                "--kind", "grid",
                "--contrast", "adjusted",
                "--genes", ",".join(demo_genes),
                "-o", str(grid_c),
            ]
        )
        == 0
    )
    assert grid_c.exists()

    # --gmt-min-size filters out singleton pathways
    f2_gmt_min2 = tmp_path / "f2_gmts_min2"
    assert (
        cli_main(
            [
                "tx2gene",
                "--gff3", str(f2_gff),
                "--gmt-out", str(f2_gmt_min2),
                "--gmt-min-size", "2",
                "-o", str(tmp_path / "f2_tx2.tsv"),
                "--gene-info", str(tmp_path / "f2_gi2.tsv"),
            ]
        )
        == 0
    )
    assert not list(f2_gmt_min2.glob("*.gmt"))

    # pathways --update-bundle --update-report preserves report_scale='linear'
    pw_keep_dir = tmp_path / "pw_keep"
    pw_keep_dir.mkdir()
    fx = _make_synthetic_files(pw_keep_dir)
    b_lin = tmp_path / "b_lin"
    assert (
        cli_main(
            [
                "run",
                "--samples", str(fx["samples"]),
                "--matrix", str(fx["matrix"]),
                "--df", "2",
                "--scale", "linear",
                "--format", "tsv",
                "-o", str(b_lin),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "pathways",
                str(b_lin),
                "--gmt", str(fx["gmt"]),
                "--key", "upd",
                "--update-bundle",
                "--update-report",
            ]
        )
        == 0
    )
    rep_after = (b_lin / "report.html").read_text(encoding="utf-8")
    from longitx.pl._payload import decode_report_payload

    assert decode_report_payload(rep_after, "ltx-data")["default_scale"] == "linear"


def test_phase3_cli_ergonomics_symbols_multi_gmt_check_and_table(tmp_path, capsys):
    # 1. `longitx check --json` warns on duplicate (subject_id, time), constant covariate,
    #    negative/log-like matrix values, library-size disparity, and KO vs WT control hint.
    obs_bad = pd.DataFrame(
        {
            "sample_id": ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"],
            "subject_id": ["KO_1", "KO_1", "KO_1", "KO_2", "WT_1", "WT_1", "WT_2", "WT_2"],
            "group": ["KO", "KO", "KO", "KO", "WT", "WT", "WT", "WT"],
            "time": [0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0],
            "const_cov": [1.0] * 8,
        }
    )
    mat_bad = pd.DataFrame(
        {
            "gene_id": [f"G{i}" for i in range(10)],
            "S0": [-0.5] + [2.0] * 9,
            "S1": [2.0] * 10,
            "S2": [3.0] * 10,
            "S3": [4.0] * 10,
            "S4": [2.0] * 10,
            "S5": [2.0] * 10,
            "S6": [2.0] * 10,
            "S7": [2.0] * 10,
        }
    )
    sb_p = tmp_path / "obs_bad.csv"
    mb_p = tmp_path / "mat_bad.tsv"
    obs_bad.to_csv(sb_p, index=False)
    mat_bad.to_csv(mb_p, sep="\t", index=False)
    capsys.readouterr()
    assert cli_main(["check", "--samples", str(sb_p), "--matrix", str(mb_p), "--covariates", "const_cov", "--json"]) == 0
    chk = json.loads(capsys.readouterr().out)
    warns_joined = " | ".join(chk["warnings"])
    assert "duplicate" in warns_joined.lower()
    assert "constant" in warns_joined.lower()
    assert "negative" in warns_joined.lower()
    assert "already log2" in warns_joined.lower()
    assert "WT" in warns_joined and "reference-group" in warns_joined

    # Library-sum disparity warning (> 1.5x)
    mat_disp = pd.DataFrame(
        {
            "gene_id": [f"G{i}" for i in range(10)],
            "S0": [50.0] * 10,
            "S1": [50.0] * 10,
            "S2": [50.0] * 10,
            "S3": [50.0] * 10,
            "S4": [150.0] * 10,
            "S5": [150.0] * 10,
            "S6": [150.0] * 10,
            "S7": [150.0] * 10,
        }
    )
    md_p = tmp_path / "mat_disp.tsv"
    mat_disp.to_csv(md_p, sep="\t", index=False)
    capsys.readouterr()
    assert cli_main(["check", "--samples", str(sb_p), "--matrix", str(md_p), "--json"]) == 0
    chk2 = json.loads(capsys.readouterr().out)
    assert any("1.5x" in w or "vary by" in w for w in chk2["warnings"])

    # 2. `longitx run` with multiple --gmt flags + control hint + sign convention
    fx_dir = tmp_path / "fx"
    fx_dir.mkdir()
    fx = _make_synthetic_files(fx_dir)
    # Rename groups to KO/WT so alphabetical default triggers control-group hint
    s_df = pd.read_csv(fx["samples"])
    s_df["group"] = s_df["group"].replace({"ctrl": "WT", "treated": "KO", "control": "WT", "A": "WT", "B": "KO"})
    g_uniq = sorted(s_df["group"].unique().tolist())
    if len(g_uniq) == 2 and "WT" not in g_uniq:
        s_df["group"] = s_df["group"].replace({g_uniq[0]: "KO", g_uniq[1]: "WT"})
    s_kw = tmp_path / "samples_kw.csv"
    s_df.to_csv(s_kw, index=False)

    # Ensure gene_info attached for symbol resolution in `plot`/`table`
    m_df = pd.read_csv(fx["matrix"], sep="\t")
    if "gene_name" not in m_df.columns:
        m_df.insert(1, "gene_name", [f"SYM{i}" for i in range(len(m_df))])
    m_kw = tmp_path / "matrix_kw.tsv"
    m_df.to_csv(m_kw, sep="\t", index=False)
    first_sym = str(m_df["gene_name"].iloc[0])

    gmt_a = tmp_path / "db_alpha.gmt"
    gmt_b = tmp_path / "db_beta.gmt"
    g0_list = m_df.iloc[:6, 0].astype(str).tolist()
    g1_list = m_df.iloc[6:12, 0].astype(str).tolist()
    gmt_a.write_text("ALPHA_1\tdesc\t" + "\t".join(g0_list) + "\n", encoding="utf-8")
    gmt_b.write_text("BETA_1\tdesc\t" + "\t".join(g1_list) + "\n", encoding="utf-8")

    b_out = tmp_path / "multi_gmt_bundle"
    capsys.readouterr()
    assert (
        cli_main(
            [
                "run",
                "--samples", str(s_kw),
                "--matrix", str(m_kw),
                "--df", "2",
                "--gmt", str(gmt_a),
                "--gmt", str(gmt_b),
                "--format", "tsv",
                "-o", str(b_out),
            ]
        )
        == 0
    )
    err_txt = capsys.readouterr().err
    assert "sign convention:" in err_txt
    assert "--reference-group WT" in err_txt

    from longitx.pl._payload import decode_report_payload

    rep_p = decode_report_payload((b_out / "report.html").read_text(encoding="utf-8"), "ltx-data")
    c_first = next(iter(rep_p["contrasts"].values()))
    assert set(c_first["pathway_keys"]) == {"db_alpha", "db_beta"}

    # 3. `longitx plot` resolves gene symbol cleanly
    sym_fig = tmp_path / "sym_plot.png"
    assert cli_main(["plot", str(b_out), "--kind", "gene", "--genes", first_sym, "-o", str(sym_fig)]) == 0
    assert sym_fig.exists() and sym_fig.stat().st_size > 1000

    # 4. `longitx table` supports --genes (by symbol), --direction, --cols compact, and --pathways fallback
    capsys.readouterr()
    assert cli_main(["table", str(b_out), "--genes", first_sym, "--cols", "compact", "--format", "json"]) == 0
    t_rows = json.loads(capsys.readouterr().out)
    assert len(t_rows) == 1
    assert "ltx_regime" in t_rows[0] and "ltx_direction" in t_rows[0]
    assert "ltx_eb_var" not in t_rows[0]

    capsys.readouterr()
    assert cli_main(["table", str(b_out), "--direction", "up,down,biphasic,none", "--cols", "ltx_qval,ltx_direction", "--top", "5", "--format", "json"]) == 0
    d_rows = json.loads(capsys.readouterr().out)
    assert len(d_rows) == 5

    capsys.readouterr()
    assert cli_main(["table", str(b_out), "--pathways", "--format", "json"]) == 0
    pw_fb_out = capsys.readouterr()
    assert "falling back" in pw_fb_out.err.lower() or "showing" in pw_fb_out.err.lower()
    pw_rows = json.loads(pw_fb_out.out)
    assert len(pw_rows) >= 1



