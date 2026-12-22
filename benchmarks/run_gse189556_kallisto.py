"""End-to-end kallisto quantification + longitx GEO vs kallisto comparison on GSE189556.

Subcommands:
  --mode fix-index : Ensure engineered cassettes (JE1, novozymes-specR,
                     novozymes-prsA) are on the coding (+) strand in
                     bsgatlas_transcriptome.fa and rebuild bsgatlas.idx (-k 21).
  --mode calibrate : Download 1 run (SRR17038049 / GSM5703665), test unstranded /
                     --rf-stranded / --fr-stranded, pick winner by correlation vs GEO.
  --mode quantify  : Stream-download -> kallisto quant -> delete FASTQ for all 41
                     PRJNA783567 runs (resumable, peak disk < 3.5 GB; pass --force
                     to re-quantify after rebuilding the index).
  --mode compare   : Offline (sandbox-safe): collapse 5 technical-rep pairs -> 36 samples,
                     run longitx + KEGG/SubtiWiki + cluster, compare vs GEO benchmark,
                     generate summary CSV, all-gene HTML reports, and comparison figure.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import longitx as ltx

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "gse189556"
REF_DIR = DATA_DIR / "ref"
FASTA_PATH = REF_DIR / "bsgatlas_transcriptome.fa"
IDX_PATH = REF_DIR / "bsgatlas.idx"
TX2GENE_PATH = REF_DIR / "tx2gene_kallisto.tsv"
CASSETTE_IDS = ("JE1", "novozymes-specR", "novozymes-prsA")
RUNS_TSV = DATA_DIR / "prjna783567_runs.tsv"
SERIES_MATRIX_GZ = DATA_DIR / "GSE189556_series_matrix.txt.gz"
RAW_COUNTS_GZ = DATA_DIR / "GSE189556_uniquely_mapping-raw_counts.tsv.gz"
GENE_INFO_CASS = DATA_DIR / "gene_info_with_cassettes.tsv"
KEGG_GMT = DATA_DIR / "gmt" / "kegg_pathways.gmt"
SUBTIWIKI_GMT = DATA_DIR / "gmt" / "subtiwiki_category.gmt"

KALLISTO_DIR = DATA_DIR / "kallisto"
TMP_FASTQ_DIR = DATA_DIR / "tmp_fastq"
STRAND_JSON = KALLISTO_DIR / "strand_mode.json"

OUT_DIR = ROOT / "out" / "gse189556"
KALLISTO_BIN = "/opt/homebrew/bin/kallisto"
FASTERQ_BIN = "/opt/homebrew/bin/fasterq-dump"

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def load_run_table() -> pd.DataFrame:
    """Join ENA PRJNA783567 run metadata with GEO series-matrix sample metadata."""
    ena = pd.read_csv(RUNS_TSV, sep="\t")
    rows: dict[str, list[str]] = {}
    chars: list[list[str]] = []
    with gzip.open(SERIES_MATRIX_GZ, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("!Sample_title\t"):
                rows["title"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession\t"):
                rows["gsm"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])

    geo_recs = []
    for i in range(len(rows["title"])):
        title = rows["title"][i]
        ch_map = {}
        for ch_row in chars:
            if ":" in ch_row[i]:
                k, v = ch_row[i].split(":", 1)
                ch_map[k.strip().lower()] = v.strip()
        geno_raw = ch_map["genotype"].lower()
        group = "prsA_OE" if "prsa" in geno_raw else "control"
        time_h = float(re.search(r"(\d+(?:\.\d+)?)\s*h", ch_map["timepoint"].lower()).group(1))
        tank = ch_map["fermentation tank"]
        b_match = re.match(r"^(batch\d+)-", title)
        seq_batch = b_match.group(1) if b_match else "unknown"
        geo_recs.append(
            {
                "gsm": rows["gsm"][i],
                "title": title,
                "subject_id": tank,
                "group": group,
                "time_h": time_h,
                "seq_batch": seq_batch,
                "sample_id": f"{tank}_T{int(time_h)}h",
            }
        )
    geo = pd.DataFrame(geo_recs)
    merged = ena.merge(geo, left_on="sample_alias", right_on="gsm", how="inner")
    assert len(merged) == 41, f"Expected 41 matched ENA<->GEO runs, got {len(merged)}"
    merged["sra_url"] = [
        f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{s}/{s}" for s in merged["run_accession"]
    ]
    return merged.sort_values(["group", "subject_id", "time_h", "title"]).reset_index(drop=True)


def _fetch_sra_to_fastq(srr: str, sra_url: str, run_tmp: Path, threads: int) -> tuple[Path, float]:
    """Download .sra from NCBI SRA Open Data S3 (with resume + retries), dump FASTQ, delete .sra."""
    run_tmp.mkdir(parents=True, exist_ok=True)
    sra_part = run_tmp / f"{srr}.sra.part"
    sra_file = run_tmp / f"{srr}.sra"
    t0 = time.perf_counter()
    last_err: Exception | None = None
    for attempt in range(1, 6):
        try:
            cmd = [
                "curl", "-fsSL",
                "--connect-timeout", "30",
                "--speed-limit", "10000", "--speed-time", "45",
                "-C", "-",
                sra_url, "-o", str(sra_part),
            ]
            subprocess.run(cmd, check=True)
            last_err = None
            break
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if exc.returncode == 33:  # HTTP range not satisfiable (already complete or server mismatch)
                sra_part.unlink(missing_ok=True)
            time.sleep(min(30, 3 * attempt))
    if last_err is not None:
        raise last_err
    sra_part.rename(sra_file)
    dl_s = time.perf_counter() - t0
    subprocess.run(
        [
            FASTERQ_BIN, str(sra_file),
            "-O", str(run_tmp),
            "-t", str(run_tmp),
            "-e", str(threads),
            "--force",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sra_file.unlink(missing_ok=True)
    fqs = sorted(run_tmp.glob("*.fastq"))
    if len(fqs) != 1:
        raise RuntimeError(f"Expected 1 FASTQ for {srr}, got {[p.name for p in fqs]}")
    return fqs[0], dl_s


def _run_kallisto(fq: Path, out_dir: Path, strand_flag: str | None, threads: int = 4) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        KALLISTO_BIN, "quant",
        "-i", str(IDX_PATH),
        "-o", str(out_dir),
        "--single", "-l", "200", "-s", "30",
        "-t", str(threads),
    ]
    if strand_flag:
        cmd.append(strand_flag)
    cmd.append(str(fq))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))


_RC_TABLE = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
_STOP_CODONS = frozenset(("TAA", "TAG", "TGA"))


def _revcomp(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def _longest_orf_nt(seq: str) -> int:
    """Return length (nt) of the longest in-frame ATG..stop ORF on the forward strand."""
    s = seq.upper()
    best = 0
    for frame in range(3):
        start: int | None = None
        for i in range(frame, len(s) - 2, 3):
            codon = s[i : i + 3]
            if start is None and codon == "ATG":
                start = i
            elif start is not None and codon in _STOP_CODONS:
                best = max(best, i - start)
                start = None
    return best


def cmd_fix_index(_args: argparse.Namespace) -> None:
    """Orient engineered cassettes on the coding (+) strand and rebuild bsgatlas.idx."""
    if not FASTA_PATH.exists():
        raise FileNotFoundError(f"Missing transcriptome FASTA: {FASTA_PATH}")

    raw = FASTA_PATH.read_text(encoding="utf-8")
    records: list[tuple[str, str]] = []
    flipped: list[str] = []
    for block in raw.split(">")[1:]:
        hdr, body = block.split("\n", 1)
        seq = "".join(body.split())
        tid = hdr.split()[0]
        if tid in CASSETTE_IDS:
            fwd = _longest_orf_nt(seq)
            rc = _longest_orf_nt(_revcomp(seq))
            if rc > fwd:
                seq = _revcomp(seq)
                flipped.append(tid)
                _log(f"  [FLIP] {tid:<18} fwd_orf={fwd:4d}nt < rc_orf={rc:4d}nt -> reverse-complemented to (+) strand")
            else:
                _log(f"  [OK]   {tid:<18} fwd_orf={fwd:4d}nt >= rc_orf={rc:4d}nt")
        records.append((hdr, seq))

    if flipped:
        out_lines = []
        for hdr, seq in records:
            out_lines.append(f">{hdr}")
            out_lines.extend(seq[i : i + 80] for i in range(0, len(seq), 80))
        FASTA_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        _log(f"Updated {FASTA_PATH} (flipped: {', '.join(flipped)})")
    else:
        _log(f"No cassette flips needed in {FASTA_PATH}")

    t0 = time.perf_counter()
    _log(f"Rebuilding {IDX_PATH} with k=21...")
    subprocess.run(
        [KALLISTO_BIN, "index", "-k", "21", "-i", str(IDX_PATH), str(FASTA_PATH)],
        check=True,
    )
    _log(f"Rebuilt {IDX_PATH.name} in {time.perf_counter() - t0:.1f}s")
    if flipped:
        _log("Next: re-run calibration/quantification with --force so cached runs use the updated index.")


def cmd_calibrate(args: argparse.Namespace) -> None:
    df = load_run_table()
    row = df[df["run_accession"] == args.srr].iloc[0]
    run_tmp = TMP_FASTQ_DIR / row.run_accession
    try:
        _log(f"Downloading calibration run {row.run_accession} ({row.gsm}, {row.title}) from NCBI SRA S3...")
        fq, dl_s = _fetch_sra_to_fastq(row.run_accession, row.sra_url, run_tmp, args.threads)
        _log(f"  Fetched & dumped {fq.name} ({fq.stat().st_size / 1e6:.1f} MB) in {dl_s:.1f}s")

        # Load GEO counts for exact matching sample
        geo = pd.read_csv(RAW_COUNTS_GZ, sep="\t", index_col=0)[row.title]
        geo.index = geo.index.astype(str)
        geo = geo[geo.index.str.startswith("BSGatlas-gene-")]

        best = None
        results = []
        for label, flag in (("unstranded", None), ("rf-stranded", "--rf-stranded"), ("fr-stranded", "--fr-stranded")):
            odir = KALLISTO_DIR / f"_calib_{label}"
            t1 = time.perf_counter()
            info = _run_kallisto(fq, odir, flag, threads=args.threads)
            ab = pd.read_csv(odir / "abundance.tsv", sep="\t", index_col=0)
            shared = geo.index.intersection(ab.index)
            gx = np.log2(geo.loc[shared].to_numpy(dtype=np.float64) + 1.0)
            kx = np.log2(ab.loc[shared, "est_counts"].to_numpy(dtype=np.float64) + 1.0)
            r = float(np.corrcoef(gx, kx)[0, 1])
            rho = float(stats.spearmanr(gx, kx).statistic)
            rec = {
                "mode": label,
                "flag": flag,
                "p_pseudoaligned": float(info.get("p_pseudoaligned", 0.0)),
                "n_pseudoaligned": int(info.get("n_pseudoaligned", 0)),
                "n_processed": int(info.get("n_processed", 0)),
                "pearson_r_log2": r,
                "spearman_rho_log2": rho,
                "runtime_s": round(time.perf_counter() - t1, 2),
            }
            results.append(rec)
            _log(
                f"  [{label:<11}] pseudoaligned={rec['p_pseudoaligned']:5.2f}% "
                f"({rec['n_pseudoaligned']:,}/{rec['n_processed']:,}) | "
                f"r={r:.4f} | rho={rho:.4f} | {rec['runtime_s']:.1f}s"
            )
            if best is None or rec["spearman_rho_log2"] > best["spearman_rho_log2"]:
                best = rec

        assert best is not None
        # Keep winning calibration run directly as cached SRR output
        win_dir = KALLISTO_DIR / f"_calib_{best['mode']}"
        final_dir = KALLISTO_DIR / row.run_accession
        if final_dir.exists():
            shutil.rmtree(final_dir)
        win_dir.rename(final_dir)
        for label in ("unstranded", "rf-stranded", "fr-stranded"):
            d = KALLISTO_DIR / f"_calib_{label}"
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

        payload = {"calibration_srr": row.run_accession, "calibration_gsm": row.gsm, "winner": best, "all": results}
        KALLISTO_DIR.mkdir(parents=True, exist_ok=True)
        STRAND_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _log(f"Selected strand mode: {best['mode']} (flag={best['flag']}, rho={best['spearman_rho_log2']:.4f}, pseudo={best['p_pseudoaligned']:.2f}%) [cached {final_dir.name}]")
    finally:
        if not args.keep_fastq:
            shutil.rmtree(run_tmp, ignore_errors=True)


def _quantify_one(row, strand_flag: str | None, threads: int, force: bool = False) -> dict:
    odir = KALLISTO_DIR / row.run_accession
    ab_path = odir / "abundance.tsv"
    ri_path = odir / "run_info.json"
    if not force and ab_path.exists() and ri_path.exists():
        info = json.loads(ri_path.read_text(encoding="utf-8"))
        return {"srr": row.run_accession, "gsm": row.gsm, "cached": True, "p_pseudoaligned": float(info["p_pseudoaligned"])}

    run_tmp = TMP_FASTQ_DIR / row.run_accession
    try:
        fq, dl_s = _fetch_sra_to_fastq(row.run_accession, row.sra_url, run_tmp, threads)
        t1 = time.perf_counter()
        info = _run_kallisto(fq, odir, strand_flag, threads=threads)
        q_s = time.perf_counter() - t1
        return {
            "srr": row.run_accession,
            "gsm": row.gsm,
            "cached": False,
            "dl_s": round(dl_s, 1),
            "q_s": round(q_s, 1),
            "p_pseudoaligned": float(info["p_pseudoaligned"]),
        }
    finally:
        shutil.rmtree(run_tmp, ignore_errors=True)


def cmd_quantify(args: argparse.Namespace) -> None:
    if not STRAND_JSON.exists():
        raise FileNotFoundError(f"Run --mode calibrate first (missing {STRAND_JSON})")
    calib = json.loads(STRAND_JSON.read_text(encoding="utf-8"))
    strand_flag = calib["winner"]["flag"]
    _log(f"Quantifying 41 PRJNA783567 runs with strand_flag={strand_flag!r}, workers={args.workers}, threads={args.threads}")

    df = load_run_table()
    rows = list(df.itertuples(index=False))
    if args.limit > 0:
        rows = rows[: args.limit]

    t_all = time.perf_counter()
    done = 0
    stats_out = []
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_quantify_one, r, strand_flag, args.threads, args.force): r for r in rows}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                failed.append((r.run_accession, str(exc)))
                _log(f"  [FAIL] {r.run_accession} ({r.gsm}): {exc}")
                continue
            done += 1
            stats_out.append(res)
            if res["cached"]:
                _log(f"  [{done:2d}/{len(rows)}] {r.run_accession} ({r.gsm}) CACHED pseudo={res['p_pseudoaligned']:.2f}%")
            else:
                _log(
                    f"  [{done:2d}/{len(rows)}] {r.run_accession} ({r.gsm} {r.sample_id}) "
                    f"pseudo={res['p_pseudoaligned']:.2f}% dl={res['dl_s']}s q={res['q_s']}s"
                )
    if failed:
        _log(f"FAILED {len(failed)} run(s): {failed}")
        raise SystemExit(1)
    ps = np.array([s["p_pseudoaligned"] for s in stats_out], dtype=np.float64)
    _log(
        f"Done {done}/{len(rows)} runs in {time.perf_counter() - t_all:.1f}s | "
        f"pseudoaligned min={ps.min():.2f}% med={np.median(ps):.2f}% max={ps.max():.2f}%"
    )
    shutil.rmtree(TMP_FASTQ_DIR, ignore_errors=True)


def _compute_tximport_lstpm_from_collapsed(est_counts: pd.DataFrame, eff_len: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact tximport lengthScaledTPM + TPM from collapsed gene counts and mean effective lengths."""
    counts = est_counts.to_numpy(dtype=np.float64)
    el = np.maximum(eff_len.to_numpy(dtype=np.float64), 1.0)
    rate = counts / el
    rate_sum = np.maximum(rate.sum(axis=0, keepdims=True), 1e-12)
    tpm = (rate / rate_sum) * 1e6
    # Scale TPM by total library counts so column sums match est_counts
    total_counts = counts.sum(axis=0, keepdims=True)
    mean_el = np.mean(el, axis=1, keepdims=True)
    scaled = (tpm / 1e6) * mean_el
    s_sum = np.maximum(scaled.sum(axis=0, keepdims=True), 1e-12)
    lstpm = scaled * (total_counts / s_sum)
    return (
        pd.DataFrame(tpm, index=est_counts.index, columns=est_counts.columns),
        pd.DataFrame(lstpm, index=est_counts.index, columns=est_counts.columns),
    )


def cmd_compare(_args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_run_table()
    missing = [r.run_accession for r in df.itertuples(index=False) if not (KALLISTO_DIR / r.run_accession / "abundance.tsv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} kallisto abundance.tsv file(s), e.g. {missing[:5]}")

    # Load all 41 kallisto runs + run_info pseudoalignment stats
    pseudo_rows = []
    est_cols: dict[str, pd.Series] = {}
    el_cols: dict[str, pd.Series] = {}
    for r in df.itertuples(index=False):
        odir = KALLISTO_DIR / r.run_accession
        info = json.loads((odir / "run_info.json").read_text(encoding="utf-8"))
        ab = pd.read_csv(odir / "abundance.tsv", sep="\t", index_col=0)
        ab.index = ab.index.astype(str)
        est_cols[r.title] = ab["est_counts"].astype(np.float64)
        el_cols[r.title] = ab["eff_length"].astype(np.float64)
        pseudo_rows.append(
            {
                "srr": r.run_accession,
                "gsm": r.gsm,
                "title": r.title,
                "sample_id": r.sample_id,
                "n_processed": int(info["n_processed"]),
                "n_pseudoaligned": int(info["n_pseudoaligned"]),
                "p_pseudoaligned": float(info["p_pseudoaligned"]),
            }
        )
    pseudo_df = pd.DataFrame(pseudo_rows)
    ps = pseudo_df["p_pseudoaligned"].to_numpy()
    print(f"Kallisto pseudoalignment (41 runs): min={ps.min():.2f}%, median={np.median(ps):.2f}%, max={ps.max():.2f}%")

    est41 = pd.DataFrame(est_cols)
    el41 = pd.DataFrame(el_cols)

    # Collapse 5 technical-rep pairs -> 36 biological samples (matching GEO 1-to-1)
    sample_order = (
        df[["sample_id", "subject_id", "group", "time_h"]]
        .drop_duplicates()
        .sort_values(["group", "subject_id", "time_h"])
        .reset_index(drop=True)
    )
    assert len(sample_order) == 36
    c36_cols, el36_cols, batch_rows = {}, {}, []
    for r in sample_order.itertuples(index=False):
        sub = df[df["sample_id"] == r.sample_id]
        titles = sub["title"].tolist()
        c36_cols[r.sample_id] = est41[titles].sum(axis=1)
        el36_cols[r.sample_id] = el41[titles].mean(axis=1)
        batch_rows.append(sorted(sub["seq_batch"].unique().tolist())[0])
    obs36 = sample_order.copy()
    obs36["seq_batch"] = batch_rows
    obs36 = obs36.set_index("sample_id")
    obs36.index = obs36.index.astype(str)

    est36 = pd.DataFrame(c36_cols)
    est36.index.name = "gene_id"
    el36 = pd.DataFrame(el36_cols)
    el36.index.name = "gene_id"
    tpm36, lstpm36 = _compute_tximport_lstpm_from_collapsed(est36, el36)

    # Save kallisto 36-sample matrices
    est36.to_csv(DATA_DIR / "kallisto_est_counts_36.tsv", sep="\t")
    tpm36.to_csv(DATA_DIR / "kallisto_tpm_36.tsv", sep="\t")
    lstpm36.to_csv(DATA_DIR / "kallisto_length_scaled_tpm_36.tsv", sep="\t")
    pseudo_df.to_csv(OUT_DIR / "kallisto_run_qc.csv", index=False)

    # Per-sample expression correlation: kallisto vs GEO raw counts
    geo36 = pd.read_csv(DATA_DIR / "counts_36.tsv", sep="\t", index_col=0)
    geo36.index = geo36.index.astype(str)
    shared_genes = geo36.index.intersection(est36.index)
    per_samp_r, per_samp_rho = [], []
    for sid in obs36.index:
        gx = np.log2(geo36.loc[shared_genes, sid].to_numpy(dtype=np.float64) + 1.0)
        kx = np.log2(est36.loc[shared_genes, sid].to_numpy(dtype=np.float64) + 1.0)
        per_samp_r.append(float(np.corrcoef(gx, kx)[0, 1]))
        per_samp_rho.append(float(stats.spearmanr(gx, kx).statistic))
    print(
        f"Per-sample log2(count+1) vs GEO ({len(shared_genes)} shared genes): "
        f"Pearson r min={min(per_samp_r):.4f} med={np.median(per_samp_r):.4f} max={max(per_samp_r):.4f} | "
        f"Spearman rho min={min(per_samp_rho):.4f} med={np.median(per_samp_rho):.4f} max={max(per_samp_rho):.4f}"
    )

    # Cassette sanity check
    print("\nEngineered cassette kallisto est_counts vs GEO raw counts (mean across tanks, control vs prsA_OE):")
    ctrl_ids = obs36.index[obs36["group"] == "control"]
    oe_ids = obs36.index[obs36["group"] == "prsA_OE"]
    for cid in CASSETTE_IDS:
        if cid in est36.index:
            geo_msg = ""
            if cid in geo36.index:
                geo_msg = (
                    f" | GEO control={geo36.loc[cid, ctrl_ids].mean():10.1f} "
                    f"prsA_OE={geo36.loc[cid, oe_ids].mean():10.1f}"
                )
            print(
                f"  {cid:<18} KAL control: mean={est36.loc[cid, ctrl_ids].mean():10.1f} (max={est36.loc[cid, ctrl_ids].max():10.1f}) | "
                f"prsA_OE: mean={est36.loc[cid, oe_ids].mean():10.1f} (max={est36.loc[cid, oe_ids].max():10.1f}){geo_msg}"
            )

    # Load gene annotations
    gi = pd.read_csv(GENE_INFO_CASS, sep="\t")
    gi["gene_id"] = gi["gene_id"].astype(str)
    gi = gi.drop_duplicates(subset=["gene_id"]).set_index("gene_id")
    var_df = gi.reindex(lstpm36.index).copy()
    var_df["symbol"] = var_df["symbol"].fillna(pd.Series(lstpm36.index, index=lstpm36.index)).astype(str)
    for col in var_df.columns:
        var_df[col] = var_df[col].fillna("").astype(str)

    # Run longitx on kallisto lengthScaledTPM (identical model settings to GEO benchmark)
    adata_k = ltx.io.from_length_scaled_tpm(
        lstpm36, obs36, var=var_df, prior=1.0, normalize="median_of_ratios",
        time_col="time_h", group_col="group", subject_col="subject_id",
    )
    t0 = time.perf_counter()
    ltx.tl.fit_trajectories(
        adata_k, time_col="time_h", group_col="group", subject_col="subject_id",
        reference_group="control", df=3, weights="voom", eb=True, eb_trend=True,
        test="omnibus", min_expr_mean=1.0,
    )
    ltx.tl.decompose_dynamics(adata_k, qval_thresh=0.05, amplitude_thresh=0.25)
    print(f"\nKallisto df3_voom fit + DTW runtime: {time.perf_counter() - t0:.2f}s")

    res_k = ltx.LongitxResult.from_anndata(adata_k, name="total")
    kegg_sets = ltx.io.read_gmt(KEGG_GMT)
    sw_sets = {k: v for k, v in ltx.io.read_gmt(SUBTIWIKI_GMT).items() if k.startswith("SW ")}
    pw_k_kegg = res_k.add_pathways("total", kegg_sets, key="kegg", method="competitive", min_size=5, use_vif=True)
    pw_k_sw = res_k.add_pathways("total", sw_sets, key="subtiwiki", method="competitive", min_size=5, use_vif=True)

    # Save kallisto all-gene interactive bundle + cluster explorer
    k_bundle = OUT_DIR / "kallisto_bundle"
    if k_bundle.exists():
        shutil.rmtree(k_bundle)
    res_k.save_bundle(
        k_bundle, format="parquet", include_expression=True, include_report=True,
        report_scale="linear", report_max_genes="auto",
    )
    cl_k = ltx.tl.cluster_trajectories(adata_k, mode="group", group="control", min_peak_tpm=10.0)
    k_cl_dir = OUT_DIR / "kallisto_cluster_control"
    k_cl_dir.mkdir(parents=True, exist_ok=True)
    ltx.pl.export_cluster_html(cl_k, k_cl_dir / "cluster_report.html", max_genes_per_cluster="auto")

    # Compare GEO vs Kallisto gene-level DE stats
    geo_stats = pd.read_csv(OUT_DIR / "gse189556_df3_voom_stats.csv", index_col=0, keep_default_na=False, na_values=["", "NaN", "nan", "NA"])
    geo_stats.index = geo_stats.index.astype(str)
    kal_stats = res_k.contrasts["total"].stats.copy()
    kal_stats.index = kal_stats.index.astype(str)
    common = geo_stats.index.intersection(kal_stats.index)

    g_sub = geo_stats.loc[common]
    k_sub = kal_stats.loc[common]
    comp = pd.DataFrame(
        {
            "symbol": var_df.reindex(common)["symbol"].astype(str),
            "product": var_df.reindex(common)["product"].astype(str),
            "geo_F": g_sub["ltx_de_stat"].to_numpy(dtype=np.float64),
            "kal_F": k_sub["ltx_de_stat"].to_numpy(dtype=np.float64),
            "geo_pval": g_sub["ltx_pval"].to_numpy(dtype=np.float64),
            "kal_pval": k_sub["ltx_pval"].to_numpy(dtype=np.float64),
            "geo_qval": g_sub["ltx_qval"].to_numpy(dtype=np.float64),
            "kal_qval": k_sub["ltx_qval"].to_numpy(dtype=np.float64),
            "geo_amp": g_sub["ltx_amplitude_shift"].to_numpy(dtype=np.float64),
            "kal_amp": k_sub["ltx_amplitude_shift"].to_numpy(dtype=np.float64),
            "geo_lag": g_sub["ltx_phase_lag"].to_numpy(dtype=np.float64),
            "kal_lag": k_sub["ltx_phase_lag"].to_numpy(dtype=np.float64),
            "geo_regime": g_sub["ltx_regime"].astype(str).to_numpy(),
            "kal_regime": k_sub["ltx_regime"].astype(str).to_numpy(),
            "geo_status": g_sub["ltx_status"].astype(str).to_numpy(),
            "kal_status": k_sub["ltx_status"].astype(str).to_numpy(),
        },
        index=common,
    )
    comp.to_csv(OUT_DIR / "geo_vs_kallisto_stats.csv")

    f_ok = np.isfinite(comp["geo_F"]) & np.isfinite(comp["kal_F"])
    r_f = float(np.corrcoef(np.log1p(np.maximum(comp.loc[f_ok, "geo_F"], 0)), np.log1p(np.maximum(comp.loc[f_ok, "kal_F"], 0)))[0, 1])
    rho_f = float(stats.spearmanr(comp.loc[f_ok, "geo_F"], comp.loc[f_ok, "kal_F"]).statistic)
    p_ok = np.isfinite(comp["geo_pval"]) & np.isfinite(comp["kal_pval"])
    nlp_g = -np.log10(np.clip(comp.loc[p_ok, "geo_pval"], 1e-300, 1.0))
    nlp_k = -np.log10(np.clip(comp.loc[p_ok, "kal_pval"], 1e-300, 1.0))
    rho_p = float(stats.spearmanr(nlp_g, nlp_k).statistic)

    g_de = set(comp.index[comp["geo_qval"] <= 0.05])
    k_de = set(comp.index[comp["kal_qval"] <= 0.05])
    union_de = g_de | k_de
    inter_de = g_de & k_de
    jaccard = len(inter_de) / max(len(union_de), 1)

    print("\n=== GEO (Segemehl + featureCounts) vs Kallisto (lengthScaledTPM) DE Concordance ===")
    print(f"  Shared genes:         {len(common)} (GEO={len(geo_stats)}, Kallisto={len(kal_stats)})")
    print(f"  GEO DE (q<=0.05):     {len(g_de)} | regimes={comp['geo_regime'].value_counts().to_dict()}")
    print(f"  Kallisto DE (q<=0.05):{len(k_de)} | regimes={comp['kal_regime'].value_counts().to_dict()}")
    print(f"  Overlap:              {len(inter_de)} / {len(union_de)} (Jaccard={jaccard:.3f})")
    print(f"  GEO-only DE:          {len(g_de - k_de)} | Kallisto-only DE: {len(k_de - g_de)}")
    print(f"  F-stat concordance:   log1p(F) r={r_f:.4f} | Spearman rho={rho_f:.4f} | -log10(p) rho={rho_p:.4f}")

    # Amp & Lag concordance across union of DE hits
    de_df = comp.loc[sorted(union_de)]
    a_ok = np.isfinite(de_df["geo_amp"]) & np.isfinite(de_df["kal_amp"])
    l_ok = np.isfinite(de_df["geo_lag"]) & np.isfinite(de_df["kal_lag"])
    rho_amp = float(stats.spearmanr(de_df.loc[a_ok, "geo_amp"], de_df.loc[a_ok, "kal_amp"]).statistic) if a_ok.sum() > 2 else np.nan
    rho_lag = float(stats.spearmanr(de_df.loc[l_ok, "geo_lag"], de_df.loc[l_ok, "kal_lag"]).statistic) if l_ok.sum() > 2 else np.nan
    print(f"  DE union amp rho={rho_amp:.4f} | lag rho={rho_lag:.4f}")
    print("\n  Regime confusion matrix (rows=GEO, cols=Kallisto):")
    print(pd.crosstab(comp["geo_regime"], comp["kal_regime"]).to_string())

    # Inspect largest disagreements (multi-mapping / paralog / cassette effects)
    comp["abs_nlp_diff"] = np.abs(
        -np.log10(np.clip(comp["geo_pval"].fillna(1.0), 1e-300, 1.0))
        + np.log10(np.clip(comp["kal_pval"].fillna(1.0), 1e-300, 1.0))
    )
    print("\n  Top 10 largest GEO vs Kallisto differences (by |Δ -log10(p)|):")
    print(comp.sort_values("abs_nlp_diff", ascending=False).head(10)[["symbol", "geo_F", "kal_F", "geo_qval", "kal_qval", "geo_regime", "kal_regime", "product"]].to_string())

    # Biological ground-truth panel comparison
    sym_to_gid = {s: g for g, s in zip(comp.index, comp["symbol"])}
    print("\n=== Biological Panel: GEO vs Kallisto ===")
    print(f"  {'symbol':<10} {'geo_F':>7} {'kal_F':>7} {'geo_q':>10} {'kal_q':>10} {'geo_reg':<10} {'kal_reg':<10} {'geo_lag':>7} {'kal_lag':>7}")
    for sym in ("prsA_OE", "JE1_amy", "specR", "prsA", "liaH", "liaI", "liaR", "liaS", "opuCA", "opuCB", "opuCC", "htrA", "cssS", "sigM", "atpB", "atpC", "atpD", "hag", "fliE", "dltB", "xkdF", "xkdH", "xkdJ"):
        gid = sym_to_gid.get(sym)
        if not gid:
            continue
        r = comp.loc[gid]
        print(
            f"  {sym:<10} {r['geo_F']:>7.2f} {r['kal_F']:>7.2f} {r['geo_qval']:>10.2e} {r['kal_qval']:>10.2e} "
            f"{r['geo_regime']:<10} {r['kal_regime']:<10} {r['geo_lag']:>+7.2f} {r['kal_lag']:>+7.2f}"
        )

    # Pathway concordance
    g_kegg = pd.read_csv(OUT_DIR / "gse189556_kegg_pathways.csv").set_index("pathway")
    k_kegg = pw_k_kegg.set_index("pathway")
    g_sw = pd.read_csv(OUT_DIR / "gse189556_subtiwiki_pathways.csv").set_index("pathway")
    k_sw = pw_k_sw.set_index("pathway")
    print("\n=== Pathway Enrichment: Kallisto Top KEGG & SubtiWiki ===")
    pcols = ["pathway", "n_genes", "omnibus_qval", "amplitude_qval", "phase_qval", "ora_amp_qval", "pathway_regime"]
    print("  KEGG (top 5):")
    print(pw_k_kegg.sort_values("omnibus_qval").head(5)[pcols].to_string(index=False))
    print("  SubtiWiki (top 8):")
    print(pw_k_sw.sort_values("omnibus_qval").head(8)[pcols].to_string(index=False))
    sh_sw = g_sw.index.intersection(k_sw.index)
    sw_ok = np.isfinite(g_sw.loc[sh_sw, "omnibus_pval"]) & np.isfinite(k_sw.loc[sh_sw, "omnibus_pval"])
    sw_rho = float(stats.spearmanr(g_sw.loc[sh_sw, "omnibus_pval"][sw_ok], k_sw.loc[sh_sw, "omnibus_pval"][sw_ok]).statistic)
    print(f"  SubtiWiki omnibus p-val Spearman rho ({int(sw_ok.sum())}/{len(sh_sw)} finite shared): {sw_rho:.4f}")
    sh_kg = g_kegg.index.intersection(k_kegg.index)
    kg_ok = np.isfinite(g_kegg.loc[sh_kg, "omnibus_pval"]) & np.isfinite(k_kegg.loc[sh_kg, "omnibus_pval"])
    kg_rho = float(stats.spearmanr(g_kegg.loc[sh_kg, "omnibus_pval"][kg_ok], k_kegg.loc[sh_kg, "omnibus_pval"][kg_ok]).statistic)
    print(f"  KEGG omnibus p-val Spearman rho ({int(kg_ok.sum())}/{len(sh_kg)} finite shared): {kg_rho:.4f}")

    # Promoter clustering ARI
    geo_cl = pd.read_csv(OUT_DIR / "cluster_control" / "clusters_ranked.tsv", sep="\t").set_index("gene")
    kal_cl = cl_k.assignments.set_index("gene")
    sh_cl = geo_cl.index.intersection(kal_cl.index)
    try:
        from sklearn.metrics import adjusted_rand_score
        ari = float(adjusted_rand_score(geo_cl.loc[sh_cl, "cluster_id"], kal_cl.loc[sh_cl, "cluster_id"]))
    except Exception:
        ari = float("nan")
    print(f"\n=== Promoter Clustering (control, min_peak_tpm=10) ===")
    print(f"  GEO clusters: {len(geo_cl['cluster_id'].unique())} ({len(geo_cl)} genes) | Kallisto clusters: {len(kal_cl['cluster_id'].unique())} ({len(kal_cl)} genes)")
    print(f"  Shared genes: {len(sh_cl)} | ARI={ari:.4f}")
    print(cl_k.summary[["cluster_id", "cluster_label", "n_genes", "median_fold_change", "top_genes"]].to_string(index=False))

    # 2x2 Comparison Figure
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=150)
    # 1. Sample expression correlation
    ax = axes[0, 0]
    ax.bar(np.arange(len(per_samp_rho)), per_samp_rho, color="#2563eb", alpha=0.8)
    ax.set_ylim(max(0.5, min(per_samp_rho) - 0.05), 1.0)
    ax.set_title(f"Per-Sample log2(Count+1) Spearman ρ\n(median={np.median(per_samp_rho):.4f})")
    ax.set_xlabel("Sample index (36 collapsed bioreactors)")
    ax.set_ylabel("Spearman ρ (GEO vs Kallisto)")
    ax.grid(axis="y", alpha=0.25)

    # 2. log1p(F-stat) scatter
    ax = axes[0, 1]
    x_f = np.log1p(np.maximum(comp.loc[f_ok, "geo_F"], 0))
    y_f = np.log1p(np.maximum(comp.loc[f_ok, "kal_F"], 0))
    both_sig = (comp.loc[f_ok, "geo_qval"] <= 0.05) & (comp.loc[f_ok, "kal_qval"] <= 0.05)
    ax.scatter(x_f[~both_sig], y_f[~both_sig], s=6, alpha=0.25, color="#9ca3af", label="non-shared/null")
    ax.scatter(x_f[both_sig], y_f[both_sig], s=10, alpha=0.75, color="#dc2626", label=f"shared DE ({int(both_sig.sum())})")
    lim = max(float(x_f.max()), float(y_f.max())) * 1.04
    ax.plot([0, lim], [0, lim], "--", color="#111827", lw=1)
    ax.set_title(f"Omnibus F-stat Concordance\n(log1p r={r_f:.4f}, ρ={rho_f:.4f})")
    ax.set_xlabel("GEO log1p(F-stat)")
    ax.set_ylabel("Kallisto log1p(F-stat)")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.25)

    # 3. Amplitude shift scatter (DE union)
    ax = axes[1, 0]
    xa = de_df.loc[a_ok, "geo_amp"]
    ya = de_df.loc[a_ok, "kal_amp"]
    ax.scatter(xa, ya, s=12, alpha=0.6, color="#7c3aed")
    alim = max(float(xa.max()), float(ya.max())) * 1.05
    # Clip visual outliers like prsA_OE=17 so bulk genes are readable
    ax.set_xlim(0, min(alim, 4.0))
    ax.set_ylim(0, min(alim, 4.0))
    ax.plot([0, 4.0], [0, 4.0], "--", color="#111827", lw=1)
    ax.set_title(f"Amplitude Shift (DE union, n={int(a_ok.sum())})\nSpearman ρ={rho_amp:.4f} (zoomed 0–4)")
    ax.set_xlabel("GEO amplitude shift")
    ax.set_ylabel("Kallisto amplitude shift")
    ax.grid(alpha=0.25)

    # 4. Pseudoalignment % across 41 runs
    ax = axes[1, 1]
    ax.hist(ps, bins=15, color="#059669", alpha=0.82, edgecolor="white")
    ax.axvline(float(np.median(ps)), color="#111827", ls="--", lw=1.2, label=f"median={np.median(ps):.1f}%")
    ax.set_title("Kallisto Pseudoalignment Rate (41 runs)")
    ax.set_xlabel("% Pseudoaligned reads")
    ax.set_ylabel("Run count")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("GSE189556: GEO (Segemehl + featureCounts) vs Kallisto (lengthScaledTPM) in longitx", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "geo_vs_kallisto_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison figure & bundle to {OUT_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fix-index", "calibrate", "quantify", "compare"), required=True)
    ap.add_argument("--srr", default="SRR17038049")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Re-quantify runs even if cached abundance.tsv exists")
    ap.add_argument("--keep-fastq", action="store_true")
    args = ap.parse_args()
    if args.mode == "fix-index":
        cmd_fix_index(args)
    elif args.mode == "calibrate":
        cmd_calibrate(args)
    elif args.mode == "quantify":
        cmd_quantify(args)
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
