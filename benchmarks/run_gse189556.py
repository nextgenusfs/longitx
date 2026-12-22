"""Real-world benchmark on NCBI GEO GSE189556 (Bacillus subtilis fed-batch fermentation).

Study:
    Geissler et al. (2022), "Transcriptomic impact of PrsA over-expression during
    fed-batch Bacillus subtilis alpha-amylase fermentation" (PMID 35992681).

Design:
    41 RNA-seq libraries across 3 sequencing batches (batch1, batch2, batch3),
    6 fed-batch bioreactor tanks (3 prsA_OE: MIX1500-1502; 3 control: MIX1503-1505),
    and 6 timepoints (21, 26, 45, 71, 94, 118 h). Five 21h libraries have technical
    replicates (a/b); summing technical replicates yields a balanced 36-sample
    repeated-measures longitudinal design (2 strains x 3 bioreactors x 6 timepoints).
"""

from __future__ import annotations

import gzip
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import longitx as ltx

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "gse189556"
OUT_DIR = ROOT / "out" / "gse189556"

SERIES_MATRIX_GZ = DATA_DIR / "GSE189556_series_matrix.txt.gz"
RAW_COUNTS_GZ = DATA_DIR / "GSE189556_uniquely_mapping-raw_counts.tsv.gz"
BSGATLAS_GFF_GZ = DATA_DIR / "GSE189556_BSGatlas-v1.1.gff.gz"
GENE_INFO_TSV = DATA_DIR / "gene_info.tsv"
KEGG_GMT = DATA_DIR / "gmt" / "kegg_pathways.gmt"
SUBTIWIKI_GMT = DATA_DIR / "gmt" / "subtiwiki_category.gmt"

CASSETTE_INFO = {
    "JE1": {
        "symbol": "JE1_amy",
        "alias": "JE1,alpha-amylase",
        "biotype": "engineered_cassette",
        "product": "Heterologous alpha-amylase expression cassette (JE1)",
        "length": 1500,
    },
    "novozymes-prsA": {
        "symbol": "prsA_OE",
        "alias": "novozymes-prsA",
        "biotype": "engineered_cassette",
        "product": "Engineered PrsA foldase/chaperone over-expression cassette",
        "length": 879,
    },
    "novozymes-specR": {
        "symbol": "specR",
        "alias": "novozymes-specR",
        "biotype": "engineered_cassette",
        "product": "Spectinomycin resistance selection marker cassette",
        "length": 780,
    },
}


def parse_series_matrix(path: Path) -> pd.DataFrame:
    rows: dict[str, list[str]] = {}
    chars: list[list[str]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("!Sample_title\t"):
                rows["title"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession\t"):
                rows["gsm"] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                chars.append([x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]])

    n = len(rows["title"])
    records = []
    for i in range(n):
        title = rows["title"][i]
        ch_map: dict[str, str] = {}
        for ch_row in chars:
            if ":" in ch_row[i]:
                k, v = ch_row[i].split(":", 1)
                ch_map[k.strip().lower()] = v.strip()

        geno_raw = ch_map["genotype"].lower()
        group = "prsA_OE" if "prsa" in geno_raw else "control"
        t_match = re.search(r"(\d+(?:\.\d+)?)\s*h", ch_map["timepoint"].lower())
        if not t_match:
            raise ValueError(f"Could not parse timepoint '{ch_map['timepoint']}' for {title}")
        time_h = float(t_match.group(1))
        tank = ch_map["fermentation tank"]
        b_match = re.match(r"^(batch\d+)-", title)
        seq_batch = b_match.group(1) if b_match else "unknown"
        records.append(
            {
                "title": title,
                "gsm": rows["gsm"][i],
                "subject_id": tank,
                "group": group,
                "time_h": time_h,
                "seq_batch": seq_batch,
            }
        )
    return pd.DataFrame(records)


def extract_gene_lengths(gff_gz: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    id_re = re.compile(r"ID=([^;]+)")
    with gzip.open(gff_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "gene":
                continue
            m = id_re.search(cols[8])
            if not m:
                continue
            gid = m.group(1).strip()
            lengths[gid] = max(1, int(cols[4]) - int(cols[3]) + 1)
    for cid, meta in CASSETTE_INFO.items():
        lengths.setdefault(cid, int(meta["length"]))
    return lengths


def compute_tpm_and_length_scaled_tpm(
    counts_df: pd.DataFrame, lengths: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute true TPM and tximport-style lengthScaledTPM matrices."""
    len_kb = lengths.reindex(counts_df.index).to_numpy(dtype=np.float64) / 1000.0
    if not np.all(np.isfinite(len_kb)) or np.any(len_kb <= 0):
        raise ValueError("Invalid gene lengths encountered during TPM computation")
    counts = counts_df.to_numpy(dtype=np.float64)
    rate = counts / len_kb[:, None]
    rate_sum = np.maximum(rate.sum(axis=0, keepdims=True), 1e-12)
    tpm = (rate / rate_sum) * 1e6

    # tximport lengthScaledTPM: scale TPM by library-weighted mean length, then match total counts
    total_counts = counts.sum(axis=0, keepdims=True)
    # Using gene lengths (in bases) across expressed genes (same convention as tximport)
    eff_len_b = len_kb * 1000.0
    mean_len = float(np.mean(eff_len_b))
    scaled = (tpm / 1e6) * mean_len * (total_counts / max(mean_len, 1e-12))
    # Rescale exactly so each sample sums to its raw library count
    scaled_sum = np.maximum(scaled.sum(axis=0, keepdims=True), 1e-12)
    lstpm = scaled * (total_counts / scaled_sum)

    tpm_df = pd.DataFrame(tpm, index=counts_df.index, columns=counts_df.columns)
    lstpm_df = pd.DataFrame(lstpm, index=counts_df.index, columns=counts_df.columns)
    return tpm_df, lstpm_df


def build_gene_info_with_cassettes(gene_info_path: Path, out_path: Path) -> pd.DataFrame:
    gi = pd.read_csv(gene_info_path, sep="\t")
    gi["gene_id"] = gi["gene_id"].astype(str)
    existing = set(gi["gene_id"])
    extra_rows = []
    for cid, meta in CASSETTE_INFO.items():
        if cid in existing:
            continue
        row = {col: "" for col in gi.columns}
        row["gene_id"] = cid
        row["symbol"] = meta["symbol"]
        row["alias"] = meta["alias"]
        row["biotype"] = meta["biotype"]
        row["product"] = meta["product"]
        extra_rows.append(row)
    if extra_rows:
        gi = pd.concat([gi, pd.DataFrame(extra_rows)], ignore_index=True)
    gi.to_csv(out_path, sep="\t", index=False)
    return gi.set_index("gene_id")


def prepare_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta41 = parse_series_matrix(SERIES_MATRIX_GZ)
    print(f"Series matrix: {len(meta41)} libraries | batches={meta41['seq_batch'].value_counts().sort_index().to_dict()}")

    raw = pd.read_csv(RAW_COUNTS_GZ, sep="\t", index_col=0)
    raw.index = raw.index.astype(str)
    assert set(meta41["title"]) == set(raw.columns), (
        f"Column mismatch: missing={set(meta41['title']) - set(raw.columns)}, "
        f"extra={set(raw.columns) - set(meta41['title'])}"
    )

    n_operon = int(raw.index.str.startswith("BSGatlas-operon-").sum())
    n_gap = int(raw.index.str.startswith("gap-").sum())
    n_s = int(raw.index.str.match(r"^S\d+$").sum())
    n_gene = int(raw.index.str.startswith("BSGatlas-gene-").sum())
    cassettes_present = [c for c in CASSETTE_INFO if c in raw.index]
    print(
        f"Raw count features: total={len(raw)} | BSGatlas-gene={n_gene}, cassettes={len(cassettes_present)} "
        f"({cassettes_present}) | excluded: operons={n_operon}, gaps={n_gap}, S*={n_s}"
    )

    keep_mask = raw.index.str.startswith("BSGatlas-gene-") | raw.index.isin(CASSETTE_INFO.keys())
    counts41 = raw.loc[keep_mask, meta41["title"].tolist()].astype(np.float64)
    print(f"Filtered feature matrix: {counts41.shape[0]} genes x {counts41.shape[1]} libraries")

    # Collapse technical replicates (a/b) by summing counts per (subject_id, time_h)
    meta41["sample_id"] = [
        f"{r.subject_id}_T{int(r.time_h)}h" for r in meta41.itertuples(index=False)
    ]
    sample_order = (
        meta41[["sample_id", "subject_id", "group", "time_h"]]
        .drop_duplicates()
        .sort_values(["group", "subject_id", "time_h"])
        .reset_index(drop=True)
    )
    assert len(sample_order) == 36, f"Expected 36 collapsed samples, got {len(sample_order)}"

    # Assign seq_batch per collapsed sample (check if any collapsed pair spans batches)
    batch_rows = []
    cols_36: dict[str, np.ndarray] = {}
    for r in sample_order.itertuples(index=False):
        sub = meta41[meta41["sample_id"] == r.sample_id]
        batches = sorted(sub["seq_batch"].unique().tolist())
        if len(batches) > 1:
            print(f"  NOTE: collapsed sample {r.sample_id} spans batches {batches}")
        batch_rows.append(batches[0])
        cols_36[r.sample_id] = counts41[sub["title"].tolist()].sum(axis=1).to_numpy(dtype=np.float64)

    obs36 = sample_order.copy()
    obs36["seq_batch"] = batch_rows
    obs36 = obs36.set_index("sample_id")
    obs36.index = obs36.index.astype(str)

    counts36 = pd.DataFrame(cols_36, index=counts41.index)
    counts36.index.name = "gene_id"

    # Check tech-rep collapse counts & library sizes
    lib_sizes = counts36.sum(axis=0)
    print(
        f"Collapsed 36 samples: lib size min={lib_sizes.min():,.0f}, median={lib_sizes.median():,.0f}, "
        f"max={lib_sizes.max():,.0f} | tech reps merged={len(meta41) - len(obs36)}"
    )
    print("  seq_batch x time_h crosstab:")
    print(pd.crosstab(obs36["seq_batch"], obs36["time_h"].astype(int)).to_string())

    # Cassette raw count sanity check
    print("\nEngineered cassette raw counts (mean across tanks, control vs prsA_OE):")
    ctrl_ids = obs36.index[obs36["group"] == "control"]
    oe_ids = obs36.index[obs36["group"] == "prsA_OE"]
    for cid in cassettes_present:
        c_mean = float(counts36.loc[cid, ctrl_ids].mean())
        c_max = float(counts36.loc[cid, ctrl_ids].max())
        o_mean = float(counts36.loc[cid, oe_ids].mean())
        o_max = float(counts36.loc[cid, oe_ids].max())
        print(f"  {cid:<18} control: mean={c_mean:10.1f} (max={c_max:10.1f}) | prsA_OE: mean={o_mean:10.1f} (max={o_max:10.1f})")

    lengths_map = extract_gene_lengths(BSGATLAS_GFF_GZ)
    lengths_s = pd.Series({g: lengths_map.get(g, 1000) for g in counts36.index})
    n_missing_len = int(sum(1 for g in counts36.index if g not in lengths_map))
    if n_missing_len:
        print(f"  WARNING: {n_missing_len} genes lacked GFF3 length; defaulted to 1000 bp")
    tpm36, lstpm36 = compute_tpm_and_length_scaled_tpm(counts36, lengths_s)

    # Save prepared inputs
    obs_out = obs36.reset_index()
    obs_out.to_csv(DATA_DIR / "samples.csv", index=False)
    counts36.to_csv(DATA_DIR / "counts_36.tsv", sep="\t")
    tpm36.to_csv(DATA_DIR / "tpm_36.tsv", sep="\t")
    lstpm36.to_csv(DATA_DIR / "length_scaled_tpm_36.tsv", sep="\t")

    gi_df = build_gene_info_with_cassettes(GENE_INFO_TSV, DATA_DIR / "gene_info_with_cassettes.tsv")
    var_df = gi_df.reindex(counts36.index).copy()
    var_df["symbol"] = var_df["symbol"].fillna(pd.Series(counts36.index, index=counts36.index)).astype(str)
    for col in var_df.columns:
        var_df[col] = var_df[col].fillna("").astype(str)
    return obs36, counts36, tpm36, lstpm36, var_df


def print_top_by_regime(res: ltx.LongitxResult, cname: str, var_df: pd.DataFrame, regime: str, n: int = 10) -> None:
    all_r = res.table(cname, regime=regime)
    print(f"\n=== Top {regime.upper()} genes in [{cname}] (total={len(all_r)}) ===")
    if all_r.empty:
        print("  (none)")
        return
    if regime == "timing":
        df = all_r.assign(_k=all_r["ltx_phase_lag"].abs()).sort_values("_k", ascending=False).head(n)
    elif regime == "amplitude":
        df = all_r.sort_values("ltx_amplitude_shift", ascending=False).head(n)
    else:
        df = all_r.sort_values("ltx_pval", ascending=True).head(n)
    print(f"  {'gene_id':<18} {'symbol':<10} {'F_stat':>7} {'qval':>10} {'amp':>7} {'lag(h)':>8} {'warp%':>6}  product")
    for gid, r in df.iterrows():
        sym = str(var_df.loc[gid, "symbol"]) if gid in var_df.index else str(gid)
        prod = str(var_df.loc[gid, "product"])[:44] if gid in var_df.index else ""
        wr = float(r.get("ltx_warp_reduction", np.nan))
        wr_s = f"{wr * 100:5.0f}%" if np.isfinite(wr) else "  NaN"
        print(
            f"  {str(gid):<18} {sym[:9]:<10} {float(r['ltx_de_stat']):>7.2f} "
            f"{float(r['ltx_qval']):>10.2e} {float(r['ltx_amplitude_shift']):>7.3f} "
            f"{float(r['ltx_phase_lag']):>+8.2f} {wr_s:>6}  {prod}"
        )


def filter_clean_subtiwiki(sets: dict[str, list[str]]) -> dict[str, list[str]]:
    return {k: v for k, v in sets.items() if k.startswith("SW ")}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    obs36, counts36, tpm36, lstpm36, var_df = prepare_inputs()
    print(f"\nPrepared GSE189556 inputs in {time.perf_counter() - t0:.2f}s")

    # Build primary AnnData from lengthScaledTPM
    adata = ltx.io.from_length_scaled_tpm(
        lstpm36,
        obs36,
        var=var_df,
        prior=1.0,
        normalize="median_of_ratios",
        time_col="time_h",
        group_col="group",
        subject_col="subject_id",
    )

    t1 = time.perf_counter()
    ltx.tl.fit_trajectories(
        adata,
        time_col="time_h",
        group_col="group",
        subject_col="subject_id",
        reference_group="control",
        df=3,
        weights="voom",
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=1.0,
    )
    ltx.tl.decompose_dynamics(adata, qval_thresh=0.05, amplitude_thresh=0.25)
    t_fit = time.perf_counter() - t1
    print(f"\nPrimary df3_voom fit + DTW runtime: {t_fit:.2f}s")

    res = ltx.LongitxResult.from_anndata(adata, name="df3_voom")
    for cname, kw in (
        ("df2_voom", dict(df=2, weights="voom", eb_trend=True)),
        ("df4_voom", dict(df=4, weights="voom", eb_trend=True)),
        ("df3_unweighted", dict(df=3, weights=None, eb_trend=True)),
    ):
        res.add_contrast(
            cname,
            time_col="time_h",
            group_col="group",
            subject_col="subject_id",
            reference_group="control",
            eb=True,
            test="omnibus",
            min_expr_mean=1.0,
            qval_thresh=0.05,
            amplitude_thresh=0.25,
            **kw,
        )

    # Raw counts sensitivity check
    ad_cnt = ltx.io.from_length_scaled_tpm(
        counts36,
        obs36,
        var=var_df,
        prior=1.0,
        normalize="median_of_ratios",
        time_col="time_h",
        group_col="group",
        subject_col="subject_id",
    )
    ltx.tl.fit_trajectories(
        ad_cnt,
        time_col="time_h",
        group_col="group",
        subject_col="subject_id",
        reference_group="control",
        df=3,
        weights="voom",
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=1.0,
    )
    ltx.tl.decompose_dynamics(ad_cnt, qval_thresh=0.05, amplitude_thresh=0.25)

    print("\n=== Model Sensitivity Summary ===")
    for cn in ("df2_voom", "df3_voom", "df4_voom", "df3_unweighted"):
        cr = res.contrasts[cn]
        df = cr.stats
        print(
            f"  {cn:<15} q<=0.05={int((df['ltx_qval'] <= 0.05).sum()):4d} | "
            f"status={df['ltx_status'].astype(str).value_counts().to_dict()} | "
            f"regimes={df['ltx_regime'].astype(str).value_counts().to_dict()}"
        )
    print(
        f"  {'counts_df3_voom':<15} q<=0.05={int((ad_cnt.var['ltx_qval'] <= 0.05).sum()):4d} | "
        f"status={ad_cnt.var['ltx_status'].astype(str).value_counts().to_dict()} | "
        f"regimes={ad_cnt.var['ltx_regime'].astype(str).value_counts().to_dict()}"
    )
    print(f"  Primary warnings: {res.contrasts['df3_voom'].meta['small_n_warnings']}")

    # Spearman / Pearson concordance: lengthScaledTPM vs raw counts
    s_lstpm = res.contrasts["df3_voom"].stats["ltx_de_stat"]
    s_cnt = ad_cnt.var["ltx_de_stat"].reindex(s_lstpm.index)
    valid = np.isfinite(s_lstpm) & np.isfinite(s_cnt)
    r_f = float(np.corrcoef(s_lstpm[valid], s_cnt[valid])[0, 1])
    rho_f = float(s_lstpm[valid].corr(s_cnt[valid], method="spearman"))
    set_l = set(s_lstpm.index[res.contrasts["df3_voom"].stats["ltx_qval"] <= 0.05])
    set_c = set(s_cnt.index[ad_cnt.var["ltx_qval"].reindex(s_lstpm.index) <= 0.05])
    print(f"  lstpm vs counts F-stat concordance: r={r_f:.4f}, rho={rho_f:.4f} | DE overlap={len(set_l & set_c)}/{len(set_l | set_c)}")

    # Subject-block permutation check (n_permutations=200 on 3v3 -> C(6,3)=20 exact swaps)
    ad_perm = adata.copy()
    t_p0 = time.perf_counter()
    ltx.tl.fit_trajectories(
        ad_perm,
        time_col="time_h",
        group_col="group",
        subject_col="subject_id",
        reference_group="control",
        df=3,
        weights="voom",
        eb=True,
        eb_trend=True,
        test="omnibus",
        min_expr_mean=1.0,
        n_permutations=200,
        seed=42,
    )
    t_perm = time.perf_counter() - t_p0
    perm_meta = ad_perm.uns.get("longitx", {})
    perm_col = "ltx_perm_pval" if "ltx_perm_pval" in ad_perm.var.columns else None
    print(f"\n=== Subject-block Permutation Check (3v3, requested=200, runtime={t_perm:.2f}s) ===")
    print(f"  warnings: {perm_meta.get('small_n_warnings')}")
    if perm_col:
        pv = ad_perm.var[perm_col]
        print(f"  {perm_col}: non-NaN={int(pv.notna().sum())}, min={pv.min():.4f}, median={pv.median():.4f}, <=0.05={int((pv <= 0.05).sum())}")
    else:
        print("  (ltx_perm_pval not populated; check small_n_warnings above)")

    # Dual-contrast sequencing batch diagnostic
    print("\n=== Dual-Contrast seq_batch Diagnostic ===")
    try:
        dual = ltx.tl.run_dual_contrast(
            adata.copy(),
            covariates=["seq_batch"],
            time_col="time_h",
            group_col="group",
            subject_col="subject_id",
            reference_group="control",
            df=3,
            weights="voom",
            eb=True,
            eb_trend=True,
            test="omnibus",
            min_expr_mean=1.0,
            qval_thresh=0.05,
        )
        t_de = dual.total.var["ltx_qval"] <= 0.05
        a_de = dual.adjusted.var["ltx_qval"] <= 0.05
        print(f"  total DE (q<=0.05):    {int(t_de.sum())}")
        print(f"  adjusted DE (q<=0.05): {int(a_de.sum())}")
        print(f"  overlap:               {int((t_de & a_de).sum())} | lost_after_adj={int((t_de & ~a_de).sum())} | gained={int((~t_de & a_de).sum())}")
        print(f"  adjusted formula:      {dual.adjusted.uns['longitx'].get('formula')}")
        print(f"  adjusted warnings:     {dual.adjusted.uns['longitx'].get('small_n_warnings')}")
        print(f"  dual_regime counts:    {dual.comparison['dual_regime'].astype(str).value_counts().to_dict()}")
        att = dual.comparison["stat_attenuation"].dropna()
        if not att.empty:
            print(f"  median stat attenuation: {float(att.median()):.3f}")
    except Exception as exc:
        print(f"  dual-contrast raised {type(exc).__name__}: {exc}")

    # Pathway enrichment: KEGG & SubtiWiki
    kegg_sets = ltx.io.read_gmt(KEGG_GMT)
    sw_sets = filter_clean_subtiwiki(ltx.io.read_gmt(SUBTIWIKI_GMT))
    print(f"\nLoaded GMTs: KEGG={len(kegg_sets)} sets, SubtiWiki (SW*)={len(sw_sets)} sets")

    pw_kegg = res.add_pathways("df3_voom", kegg_sets, key="kegg", method="competitive", min_size=5, use_vif=True)
    pw_sw = res.add_pathways("df3_voom", sw_sets, key="subtiwiki", method="competitive", min_size=5, use_vif=True)

    cols_show = ["pathway", "n_genes", "vif", "omnibus_qval", "amplitude_qval", "phase_qval", "phase_direction", "pathway_regime"]
    print("\n=== Top 12 KEGG Pathways (df3_voom, omnibus_qval) ===")
    print(pw_kegg.sort_values("omnibus_qval").head(12)[cols_show].to_string(index=False))
    print("\n=== Top 10 KEGG Pathways by Phase/Timing (phase_qval) ===")
    print(pw_kegg.sort_values("phase_qval").head(10)[cols_show].to_string(index=False))

    print("\n=== Top 15 SubtiWiki Categories (df3_voom, omnibus_qval) ===")
    print(pw_sw.sort_values("omnibus_qval").head(15)[cols_show].to_string(index=False))
    print("\n=== Top 10 SubtiWiki Categories by Phase/Timing (phase_qval) ===")
    print(pw_sw.sort_values("phase_qval").head(10)[cols_show].to_string(index=False))

    # Biological ground-truth check vs Geissler et al. (2022)
    sym_to_gid: dict[str, list[str]] = {}
    for gid, sym in zip(var_df.index, var_df["symbol"]):
        sym_to_gid.setdefault(str(sym), []).append(str(gid))

    panels = {
        "Positive controls (cassettes + prsA)": ["prsA_OE", "specR", "JE1_amy", "prsA"],
        "Secretion stress (CssRS / HtrAB)": ["cssR", "cssS", "htrA", "htrB"],
        "Envelope / cell wall stress": ["liaI", "liaH", "liaR", "liaS", "sigW", "sigM", "dltA", "dltB", "dltC", "dltD"],
        "ATP biosynthesis (atp operon)": ["atpA", "atpB", "atpC", "atpD", "atpE", "atpF", "atpG", "atpH", "atpI"],
        "Motility / chemotaxis": ["hag", "sigD", "fliD", "fliE", "flgB", "flgC", "cheA", "cheY", "motA", "motB"],
    }
    stats_df = res.contrasts["df3_voom"].stats
    print("\n=== Biological Ground-Truth Check (df3_voom: prsA_OE vs control) ===")
    for panel_name, syms in panels.items():
        print(f"\n  [{panel_name}]")
        print(f"    {'symbol':<10} {'gene_id':<18} {'F_stat':>7} {'qval':>10} {'amp':>7} {'lag(h)':>8} {'regime':<10} {'status'}")
        for sym in syms:
            for gid in sym_to_gid.get(sym, [])[:1]:
                if gid not in stats_df.index:
                    continue
                r = stats_df.loc[gid]
                print(
                    f"    {sym:<10} {gid:<18} {float(r['ltx_de_stat']):>7.2f} {float(r['ltx_qval']):>10.2e} "
                    f"{float(r['ltx_amplitude_shift']):>7.3f} {float(r['ltx_phase_lag']):>+8.2f} "
                    f"{str(r['ltx_regime']):<10} {str(r['ltx_status'])}"
                )

    for reg in ("amplitude", "timing", "both"):
        print_top_by_regime(res, "df3_voom", var_df, reg, n=10)

    # Save summary artifacts
    stats_df.join(var_df[["symbol", "product", "locus_tag"]]).to_csv(OUT_DIR / "gse189556_df3_voom_stats.csv")
    pw_kegg.to_csv(OUT_DIR / "gse189556_kegg_pathways.csv", index=False)
    pw_sw.to_csv(OUT_DIR / "gse189556_subtiwiki_pathways.csv", index=False)
    plt.close(ltx.pl.dynamics_map(res, contrast="df3_voom", color_by="regime", save=str(OUT_DIR / "gse189556_dynamics_map.png")))
    plt.close(ltx.pl.qc_variance(res, contrast="df3_voom", save=str(OUT_DIR / "gse189556_qc.png")))
    print(f"\nSaved scientific benchmark outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
