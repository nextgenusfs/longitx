"""Ingestion helpers normalizing lengthScaledTPM matrices into the longitx AnnData schema."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd

from .schema import SCHEMA_VERSION, validate_adata

#: Standard non-expression gene annotation column names stripped from merged matrices.
COMMON_ANNOTATION_COLS: tuple[str, ...] = (
    "gene_name",
    "gene_symbol",
    "symbol",
    "alias",
    "aliases",
    "biotype",
    "gene_biotype",
    "product",
    "description",
)


def _detect_sep(path: str | Path) -> str:
    """Infer CSV vs TSV delimiter while ignoring compression suffixes."""
    p = Path(path)
    name = p.name.lower()
    for suffix in (".gz", ".bz2", ".xz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if name.endswith((".tsv", ".txt", ".sf", ".tab")):
        return "\t"
    return ","


def read_sample_sheet(
    path: str | Path,
    *,
    sample_col: str | None = None,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    allow_missing_group: bool = False,
) -> pd.DataFrame:
    """Read and validate a flat sample metadata sheet (CSV/TSV, optional compression)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sample sheet not found: {p}")
    df = pd.read_csv(p, sep=_detect_sep(p))
    if df.empty:
        raise ValueError(f"Sample sheet is empty: {p}")

    if sample_col is not None:
        if sample_col not in df.columns:
            raise ValueError(
                f"sample_col '{sample_col}' not found in sample sheet columns: {list(df.columns)}"
            )
        id_col = sample_col
    elif "sample_id" in df.columns:
        id_col = "sample_id"
    else:
        id_col = str(df.columns[0])

    idx = df[id_col].astype(str).str.strip()
    if idx.isna().any() or (idx == "").any():
        raise ValueError(f"Sample ID column '{id_col}' contains empty values")
    if not idx.is_unique:
        dups = idx[idx.duplicated()].unique().tolist()[:10]
        raise ValueError(f"Duplicate sample IDs in '{id_col}': {dups}")

    out = df.drop(columns=[id_col]).copy()
    out.index = pd.Index(idx, name="sample_id", dtype=str)

    if allow_missing_group and group_col not in out.columns:
        out[group_col] = "all"

    missing_cols = [c for c in (subject_col, group_col, time_col) if c not in out.columns]
    if missing_cols:
        raise ValueError(
            f"Sample sheet missing required column(s) {missing_cols}. "
            f"Available columns: {list(out.columns)}"
        )

    try:
        t_vals = pd.to_numeric(out[time_col], errors="raise").to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"time_col '{time_col}' must be numeric in sample sheet '{p}': {exc}"
        ) from exc
    if not np.all(np.isfinite(t_vals)):
        raise ValueError(f"time_col '{time_col}' contains NaN or non-finite values")
    out[time_col] = t_vals
    return out


def merge_covariates(
    obs: pd.DataFrame,
    covariates_path: str | Path,
    *,
    sample_col: str | None = None,
    subject_col: str = "subject_id",
    time_col: str = "time",
) -> pd.DataFrame:
    """Merge an external covariate CSV/TSV into ``obs`` by sample ID or ``(subject_col, time_col)``."""
    p = Path(covariates_path)
    if not p.exists():
        raise FileNotFoundError(f"Covariates file not found: {p}")
    cov = pd.read_csv(p, sep=_detect_sep(p))
    if cov.empty:
        raise ValueError(f"Covariates file is empty: {p}")

    out = obs.copy()
    out.index = pd.Index([str(x) for x in out.index], name=obs.index.name or "sample_id", dtype=str)

    cand_id_cols = [c for c in (sample_col, "sample_id", obs.index.name) if c and c in cov.columns]
    if cand_id_cols:
        id_col = cand_id_cols[0]
        cov_idx = cov[id_col].astype(str).str.strip()
        if not cov_idx.is_unique:
            dups = cov_idx[cov_idx.duplicated()].unique().tolist()[:10]
            raise ValueError(f"Duplicate sample IDs in covariates file '{p}' column '{id_col}': {dups}")
        cov_indexed = cov.drop(columns=[id_col]).copy()
        cov_indexed.index = pd.Index(cov_idx, dtype=str)
        missing = sorted(set(out.index) - set(cov_indexed.index))
        if missing:
            raise ValueError(
                f"Covariates file '{p}' missing {len(missing)} sample ID(s), e.g. {missing[:10]}"
            )
        aligned = cov_indexed.reindex(out.index)
        for col in aligned.columns:
            out[col] = aligned[col].to_numpy()
        return out

    if subject_col not in cov.columns or time_col not in cov.columns:
        raise ValueError(
            f"Covariates file '{p}' must contain either a sample ID column ('sample_id') "
            f"or both '{subject_col}' and '{time_col}'. Found: {list(cov.columns)}"
        )

    cov_t = pd.to_numeric(cov[time_col], errors="raise").to_numpy(dtype=np.float64)
    cov_s = cov[subject_col].astype(str).str.strip().to_numpy()
    cov_keys = [(s, round(float(t), 9)) for s, t in zip(cov_s, cov_t)]
    if len(cov_keys) != len(set(cov_keys)):
        raise ValueError(
            f"Duplicate ({subject_col}, {time_col}) keys found in covariates file '{p}'"
        )
    cov_val_cols = [c for c in cov.columns if c not in (subject_col, time_col)]
    key_to_row = {k: i for i, k in enumerate(cov_keys)}

    obs_s = out[subject_col].astype(str).str.strip().to_numpy()
    obs_t = pd.to_numeric(out[time_col], errors="raise").to_numpy(dtype=np.float64)
    row_indices: list[int] = []
    missing_keys: list[tuple[str, float]] = []
    for s, t in zip(obs_s, obs_t):
        k = (s, round(float(t), 9))
        if k not in key_to_row:
            missing_keys.append(k)
        else:
            row_indices.append(key_to_row[k])
    if missing_keys:
        raise ValueError(
            f"Covariates file '{p}' missing {len(missing_keys)} ({subject_col}, {time_col}) "
            f"key(s), e.g. {missing_keys[:10]}"
        )
    matched = cov.iloc[row_indices].reset_index(drop=True)
    for col in cov_val_cols:
        out[col] = matched[col].to_numpy()
    return out


def attach_gene_info(
    adata: ad.AnnData,
    gene_info_path: str | Path,
    *,
    gene_id_col: str | None = None,
) -> ad.AnnData:
    """Attach gene annotation columns (e.g. ``symbol``, ``biotype``) from TSV/CSV to ``adata.var``."""
    p = Path(gene_info_path)
    if not p.exists():
        raise FileNotFoundError(f"Gene info file not found: {p}")
    info = pd.read_csv(p, sep=_detect_sep(p))
    if info.empty:
        return adata

    if gene_id_col is not None:
        if gene_id_col not in info.columns:
            raise ValueError(
                f"gene_id_col '{gene_id_col}' not found in gene info columns: {list(info.columns)}"
            )
        id_col = gene_id_col
    else:
        id_col = str(info.columns[0])

    info = info.copy()
    info[id_col] = info[id_col].astype(str).str.strip()
    info = info.drop_duplicates(subset=[id_col], keep="first").set_index(id_col)
    aligned = info.reindex(pd.Index([str(g) for g in adata.var_names], dtype=str))
    for col in aligned.columns:
        if not str(col).startswith("ltx_"):
            adata.var[str(col)] = aligned[col].to_numpy()
    return adata


def map_gene_sets(
    gene_sets: Mapping[str, Sequence[str]],
    var_names: Sequence[str],
    var_df: pd.DataFrame | None = None,
    *,
    id_col: str | None = None,
) -> tuple[dict[str, list[str]], str]:
    """Map GMT pathway gene IDs onto ``var_names`` (with version-stripped/CI and symbol fallback)."""
    var_list = [str(g) for g in var_names]
    var_set = set(var_list)

    # Tier 2 lookup maps on var_names: version-stripped and lowercased
    var_novers: dict[str, list[str]] = {}
    var_lower: dict[str, list[str]] = {}
    var_novers_lower: dict[str, list[str]] = {}
    for gid in var_list:
        nv = gid.split(".", 1)[0]
        var_novers.setdefault(nv, []).append(gid)
        var_lower.setdefault(gid.lower(), []).append(gid)
        var_novers_lower.setdefault(nv.lower(), []).append(gid)

    def _direct_overlap() -> int:
        seen = set()
        for members in gene_sets.values():
            for m in members:
                ms = str(m).strip()
                if ms in var_set:
                    seen.add(ms)
        return len(seen)

    def _map_var_names_ci() -> tuple[dict[str, list[str]], bool]:
        mapped: dict[str, list[str]] = {}
        used_ci = False
        for pw, members in gene_sets.items():
            hits: list[str] = []
            for m in members:
                ms = str(m).strip()
                if not ms:
                    continue
                if ms in var_set:
                    hits.append(ms)
                    continue
                nv = ms.split(".", 1)[0]
                if nv in var_novers:
                    hits.extend(var_novers[nv])
                    used_ci = True
                elif ms.lower() in var_lower:
                    hits.extend(var_lower[ms.lower()])
                    used_ci = True
                elif nv.lower() in var_novers_lower:
                    hits.extend(var_novers_lower[nv.lower()])
                    used_ci = True
            if hits:
                mapped[str(pw)] = list(dict.fromkeys(hits))
        return mapped, used_ci

    def _map_via_col(col: str) -> tuple[dict[str, list[str]], bool]:
        if var_df is None or col not in var_df.columns:
            raise ValueError(f"gmt id column '{col}' not found in gene annotations")
        aligned = var_df[col].reindex(pd.Index(var_list, dtype=str))
        is_alias_col = col.lower() in ("alias", "aliases", "synonyms")
        lookup: dict[str, list[str]] = {}
        lookup_ci: dict[str, list[str]] = {}
        lookup_nv_ci: dict[str, list[str]] = {}
        for gid, val in zip(var_list, aligned.to_numpy()):
            if pd.notna(val):
                raw = str(val).strip()
                if not raw:
                    continue
                lookup.setdefault(raw, []).append(gid)
                lookup_ci.setdefault(raw.lower(), []).append(gid)
                lookup_nv_ci.setdefault(raw.split(".", 1)[0].lower(), []).append(gid)
                if is_alias_col or "," in raw or ";" in raw:
                    for part in raw.replace(";", ",").split(","):
                        tok = part.strip()
                        if tok and tok != raw:
                            lookup.setdefault(tok, []).append(gid)
                            lookup_ci.setdefault(tok.lower(), []).append(gid)
                            lookup_nv_ci.setdefault(tok.split(".", 1)[0].lower(), []).append(gid)
        mapped: dict[str, list[str]] = {}
        used_ci = False
        for pw, members in gene_sets.items():
            hits: list[str] = []
            for m in members:
                ms = str(m).strip()
                if not ms:
                    continue
                if ms in var_set:
                    hits.append(ms)
                elif ms in lookup:
                    hits.extend(lookup[ms])
                elif ms.lower() in lookup_ci:
                    hits.extend(lookup_ci[ms.lower()])
                    used_ci = True
                elif ms.split(".", 1)[0].lower() in lookup_nv_ci:
                    hits.extend(lookup_nv_ci[ms.split(".", 1)[0].lower()])
                    used_ci = True
            if hits:
                mapped[str(pw)] = list(dict.fromkeys(hits))
        return mapped, used_ci

    if id_col is not None:
        mapped, used_ci = _map_via_col(id_col)
        return mapped, f"var[{id_col}](ci)" if used_ci else f"var[{id_col}]"

    if _direct_overlap() > 0:
        direct = {
            str(pw): list(dict.fromkeys(str(m).strip() for m in members if str(m).strip() in var_set))
            for pw, members in gene_sets.items()
        }
        return {k: v for k, v in direct.items() if v}, "var_names"

    mapped_ci, used_ci = _map_var_names_ci()
    if mapped_ci:
        return mapped_ci, "var_names(ci)" if used_ci else "var_names"

    if var_df is not None:
        for cand in ("symbol", "gene_name", "gene_symbol", "alias", "aliases"):
            if cand in var_df.columns:
                mapped, col_ci = _map_via_col(cand)
                if mapped:
                    return mapped, f"var[{cand}](ci)" if col_ci else f"var[{cand}]"

    return {}, "var_names"


def _open_maybe_gz(path: str | Path):
    import bz2
    import gzip
    import lzma

    p = Path(path)
    name = p.name.lower()
    if name.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8")
    if name.endswith(".bz2"):
        return bz2.open(p, "rt", encoding="utf-8")
    if name.endswith(".xz"):
        return lzma.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")


def _strip_ver(identifier: str) -> str:
    return identifier.split(".", 1)[0]


def extract_tx2gene_from_fasta(
    fasta_path: str | Path,
    *,
    strip_version: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse Ensembl or GENCODE cDNA FASTA headers into ``(tx2gene_df, gene_info_df)``."""
    import re

    p = Path(fasta_path)
    if not p.exists():
        raise FileNotFoundError(f"FASTA file not found: {p}")

    gene_re = re.compile(r"gene:(\S+)")
    sym_re = re.compile(r"gene_symbol:(\S+)")
    bio_re = re.compile(r"gene_biotype:(\S+)")

    tx_rows: list[tuple[str, str]] = []
    gene_info: dict[str, tuple[str, str]] = {}

    with _open_maybe_gz(p) as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            header = line[1:].strip()
            if not header:
                continue
            if "|" in header and header.count("|") >= 5 and "gene:" not in header:
                # GENCODE pipe-delimited header: ENST|ENSG|OTTHUMG|OTTHUMT|TXNAME|GENENAME|LEN|BIOTYPE|
                parts = header.split("|")
                tx_id = parts[0].strip()
                gid = parts[1].strip() or tx_id
                sym = parts[5].strip() or gid
                bio = parts[7].strip() if len(parts) > 7 and parts[7].strip() else "unknown"
            else:
                parts = header.split()
                tx_id = parts[0]
                rest = " ".join(parts[1:])
                gm = gene_re.search(rest)
                gid = gm.group(1) if gm else tx_id
                sm = sym_re.search(rest)
                sym = sm.group(1) if sm else gid
                bm = bio_re.search(rest)
                bio = bm.group(1) if bm else "unknown"

            if strip_version:
                tx_id = _strip_ver(tx_id)
                gid = _strip_ver(gid)
            tx_rows.append((tx_id, gid))
            gene_info.setdefault(gid, (sym, bio))

    if not tx_rows:
        raise ValueError(f"No FASTA headers found in '{p}'")

    tx2gene_df = pd.DataFrame(tx_rows, columns=["transcript_id", "gene_id"])
    gene_info_df = pd.DataFrame(
        [(g, s, b) for g, (s, b) in sorted(gene_info.items())],
        columns=["gene_id", "symbol", "biotype"],
    )
    return tx2gene_df, gene_info_df


def extract_tx2gene_from_gtf(
    gtf_path: str | Path,
    *,
    strip_version: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse GTF transcript records (Ensembl / GENCODE / NCBI) into ``(tx2gene_df, gene_info_df)``."""
    import re

    p = Path(gtf_path)
    if not p.exists():
        raise FileNotFoundError(f"GTF file not found: {p}")

    attr_re = re.compile(r'(\S+)\s+"([^"]+)"')
    seen_tx: dict[str, str] = {}
    gene_info: dict[str, tuple[str, str]] = {}

    with _open_maybe_gz(p) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            feat = cols[2]
            if feat not in ("transcript", "mRNA", "exon"):
                continue
            attrs = dict(attr_re.findall(cols[8]))
            tx_id = attrs.get("transcript_id")
            gid = attrs.get("gene_id")
            if not tx_id or not gid:
                continue
            if strip_version:
                tx_id = _strip_ver(tx_id)
                gid = _strip_ver(gid)
            if tx_id not in seen_tx:
                seen_tx[tx_id] = gid
            if gid not in gene_info:
                sym = attrs.get("gene_name") or attrs.get("gene_symbol") or gid
                bio = attrs.get("gene_biotype") or attrs.get("gene_type") or "unknown"
                gene_info[gid] = (sym, bio)

    if not seen_tx:
        raise ValueError(f"No transcript_id/gene_id records found in GTF '{p}'")

    tx2gene_df = pd.DataFrame(sorted(seen_tx.items()), columns=["transcript_id", "gene_id"])
    gene_info_df = pd.DataFrame(
        [(g, s, b) for g, (s, b) in sorted(gene_info.items())],
        columns=["gene_id", "symbol", "biotype"],
    )
    return tx2gene_df, gene_info_df


def _split_quote_aware(text: str, sep: str = ";") -> list[str]:
    """Split ``text`` on ``sep`` outside double quotes; fall back on unbalanced quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in text:
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == sep and not in_quotes:
            parts.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
    if in_quotes:
        return text.split(sep)
    parts.append("".join(buf))
    return parts


def _split_respecting_parens(text: str, seps: tuple[str, ...] = (",",)) -> list[str]:
    """Split ``text`` on ``seps`` only outside double quotes and parentheses."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    depth = 0
    for ch in text:
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif not in_quotes and ch == "(":
            depth += 1
            buf.append(ch)
        elif not in_quotes and ch == ")" and depth > 0:
            depth -= 1
            buf.append(ch)
        elif not in_quotes and ch == ")":
            # Unbalanced closing paren: fall back to plain splitting
            depth = -1
            break
        elif not in_quotes and depth == 0 and ch in seps:
            parts.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
    if in_quotes or depth != 0:
        out = [text]
        for s in seps:
            nxt: list[str] = []
            for item in out:
                nxt.extend(item.split(s))
            out = nxt
        return out
    parts.append("".join(buf))
    return parts


def _parse_gff3_attrs(attr_str: str) -> dict[str, list[str]]:
    """Parse raw GFF3 attribute pairs without premature percent-decoding (preserves %2C commas)."""
    attrs: dict[str, list[str]] = {}
    for item in _split_quote_aware(attr_str.strip(), ";"):
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k:
            attrs.setdefault(k, []).append(v)
    return attrs


def _strip_outer_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1]
    return val


def _gff3_scalar(attrs: Mapping[str, list[str]], key: str) -> str:
    from urllib.parse import unquote

    vals = attrs.get(key)
    if not vals:
        return ""
    return unquote(_strip_outer_quotes(vals[0]))


def _gff3_list(attrs: Mapping[str, list[str]], key: str) -> list[str]:
    from urllib.parse import unquote

    out: list[str] = []
    for raw in attrs.get(key, ()):
        unwrapped = _strip_outer_quotes(raw)
        for tok in _split_respecting_parens(unwrapped, (",",)):
            dec = unquote(_strip_outer_quotes(tok.strip())).strip()
            if dec:
                out.append(dec)
    return out


def extract_tx2gene_from_gff3(
    gff3_path: str | Path,
    *,
    preset: str = "auto",
    expand_notes: bool = True,
    expand_dbxref: bool = True,
    extra_attrs: Sequence[str] | None = None,
    strip_version: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse standardized GFF3 annotations into ``(tx2gene_df, gene_info_df)``.

    Automatically recognizes:
    - **funannotate2 / gfftk:** ``ID=``, ``Name=``, ``Alias=``, ``product=``, ``EC_number=``,
      ``Ontology_term=``, ``Dbxref=DB:ID``, and nested ``Note=key:value,...`` entries.
    - **NCBI RefSeq:** ``locus_tag=`` (stripping ``gene-``/``rna-``/``cds-`` prefixes on ``ID=``),
      ``gene_synonym=``, ``product=``, and ``Dbxref=``.
    - **Ensembl:** ``gene_id=``/``transcript_id=`` (stripping ``gene:``/``transcript:`` prefixes),
      ``Name=``, ``biotype=``, and ``description=``.

    Stops cleanly at ``##FASTA`` directives.
    """
    import re

    if preset not in ("auto", "funannotate2", "ncbi", "ensembl"):
        raise ValueError(f"preset must be 'auto', 'funannotate2', 'ncbi', or 'ensembl', got '{preset}'")

    p = Path(gff3_path)
    if not p.exists():
        raise FileNotFoundError(f"GFF3 file not found: {p}")

    extra_keys = [str(k).strip() for k in (extra_attrs or []) if str(k).strip()]
    note_kv_re = re.compile(r"^([A-Za-z][A-Za-z0-9_/-]{1,24}):(.+)$")
    note_split_re = re.compile(r",(?=[A-Za-z][A-Za-z0-9_/-]{1,24}:)")
    dbxref_map = {
        "PFAM": "pfam",
        "Pfam": "pfam",
        "InterPro": "interpro",
        "IPR": "interpro",
        "UniProtKB/Swiss-Prot": "uniprot",
        "UniProtKB": "uniprot",
        "Swiss-Prot": "uniprot",
        "GeneID": "geneid",
        "KEGG": "kegg",
    }

    def _clean_id(raw: str, is_tx: bool = False) -> str:
        val = raw.strip()
        if not val:
            return ""
        if preset in ("auto", "ensembl"):
            for pref in ("gene:", "transcript:", "mRNA:", "CDS:"):
                if val.startswith(pref):
                    val = val[len(pref) :]
                    break
        if preset in ("auto", "ncbi"):
            for pref in ("gene-", "rna-", "cds-", "mrna-"):
                if val.lower().startswith(pref):
                    val = val[len(pref) :]
                    break
        if strip_version:
            val = _strip_ver(val)
        return val

    def _append_unique(rec: dict[str, str], col: str, values: Sequence[str], sep: str = ", ") -> None:
        cleaned = [v.strip() for v in values if v and v.strip()]
        if not cleaned:
            return
        existing = [x.strip() for x in rec.get(col, "").split(sep) if x.strip()] if rec.get(col) else []
        merged = list(dict.fromkeys(existing + cleaned))
        rec[col] = sep.join(merged)

    def _norm_key(raw_key: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", raw_key.strip().lower()).strip("_")

    genes: dict[str, dict[str, str]] = {}
    declared_genes: set[str] = set()
    tx_to_parent: dict[str, str] = {}
    rna_records: list[tuple[str, str, list[str], list[str], dict[str, list[str]]]] = []
    cds_records: list[tuple[str, list[str], list[str], dict[str, list[str]]]] = []
    seen_dynamic_cols: list[str] = []
    seen_dynamic_set: set[str] = set()

    def _mark_col(col: str) -> None:
        if col not in seen_dynamic_set:
            seen_dynamic_set.add(col)
            seen_dynamic_cols.append(col)

    def _merge_gene_rec(
        gid: str,
        attrs: dict[str, list[str]],
        default_bio: str,
        *,
        allow_comment: bool = True,
    ) -> None:
        rec = genes.setdefault(
            gid,
            {
                "symbol": "",
                "alias": "",
                "biotype": "",
                "product": "",
            },
        )
        sym = _gff3_scalar(attrs, "Name") or _gff3_scalar(attrs, "gene") or _gff3_scalar(attrs, "gene_name")
        if sym and not rec["symbol"]:
            rec["symbol"] = sym

        alias_parts: list[str] = []
        for ak in ("Alias", "aliases", "gene_synonym", "synonyms"):
            alias_parts.extend(_gff3_list(attrs, ak))
        lt_vals = _gff3_list(attrs, "locus_tag")
        for lv in lt_vals:
            if lv != gid and lv not in alias_parts:
                alias_parts.append(lv)
        if alias_parts:
            _mark_col("alias")
            _append_unique(rec, "alias", alias_parts, sep=",")

        bio = _gff3_scalar(attrs, "gene_biotype") or _gff3_scalar(attrs, "biotype") or _gff3_scalar(attrs, "gbkey")
        if bio and not rec["biotype"]:
            rec["biotype"] = bio
        elif not rec["biotype"] and default_bio:
            rec["biotype"] = default_bio

        prod = _gff3_scalar(attrs, "product") or _gff3_scalar(attrs, "description")
        if not prod and allow_comment:
            prod = _gff3_scalar(attrs, "comment")
        if prod and not rec["product"]:
            _mark_col("product")
            rec["product"] = prod

        # EC numbers
        ec_items = _gff3_list(attrs, "EC_number") + _gff3_list(attrs, "ec_number")
        if ec_items:
            _mark_col("ec_number")
            _append_unique(rec, "ec_number", ec_items, sep=", ")

        # GO / Ontology terms
        go_items = (
            _gff3_list(attrs, "Ontology_term")
            + _gff3_list(attrs, "go_terms")
            + _gff3_list(attrs, "go_term")
            + _gff3_list(attrs, "go")
        )
        if go_items:
            _mark_col("go_terms")
            _append_unique(rec, "go_terms", go_items, sep=", ")

        # Dbxref + optional DB:ID promotion
        items = _gff3_list(attrs, "Dbxref") + _gff3_list(attrs, "db_xref") + _gff3_list(attrs, "dbxref")
        if items:
            _mark_col("dbxref")
            _append_unique(rec, "dbxref", items, sep=", ")
            if expand_dbxref:
                for item in items:
                    if ":" in item:
                        prefix, val = item.split(":", 1)
                        target_col = dbxref_map.get(prefix.strip())
                        if target_col and val.strip():
                            _mark_col(target_col)
                            _append_unique(rec, target_col, [val.strip()], sep=", ")

        # Note= / Notes= with funannotate2/gfftk nested key:value expansion (supports repeated keys)
        raw_notes = list(attrs.get("Note", ())) + list(attrs.get("Notes", ()))
        if raw_notes:
            from urllib.parse import unquote

            if expand_notes:
                free_texts: list[str] = []
                for note_enc in raw_notes:
                    chunks = [c.strip() for c in note_split_re.split(note_enc) if c.strip()]
                    tokens: list[str] = []
                    for ch in chunks:
                        if ":" in ch and note_kv_re.match(ch):
                            sub_parts = ch.split(",")
                            if len(sub_parts) > 1 and all(note_kv_re.match(sp.strip()) for sp in sub_parts):
                                tokens.extend([sp.strip() for sp in sub_parts if sp.strip()])
                            else:
                                tokens.append(sub_parts[0].strip())
                                for sp in sub_parts[1:]:
                                    if sp.strip():
                                        tokens.append(sp.strip())
                            continue
                        for sp in ch.split(","):
                            if sp.strip():
                                tokens.append(sp.strip())
                    for tok_enc in tokens:
                        tok = unquote(tok_enc).strip()
                        if not tok:
                            continue
                        m = note_kv_re.match(tok)
                        if (
                            m
                            and not m.group(2).strip().startswith("//")
                            and m.group(1).lower() not in ("http", "https", "ftp")
                        ):
                            col = _norm_key(m.group(1))
                            val = m.group(2).strip()
                            if col and val:
                                _mark_col(col)
                                _append_unique(rec, col, [val], sep=", ")
                                continue
                        free_texts.append(tok)
                if free_texts:
                    _mark_col("note")
                    _append_unique(rec, "note", free_texts, sep=", ")
            else:
                _mark_col("note")
                _append_unique(rec, "note", [unquote(rn) for rn in raw_notes], sep=", ")

        for ek in extra_keys:
            ev_list = _gff3_list(attrs, ek)
            if ev_list and not rec.get(ek):
                _mark_col(ek)
                rec[ek] = ", ".join(dict.fromkeys(ev_list))

    rna_features = (
        "mRNA",
        "transcript",
        "lnc_RNA",
        "rRNA",
        "tRNA",
        "snRNA",
        "snoRNA",
        "ncRNA",
        "sRNA",
        "asRNA",
        "riboswitch",
        "SRP",
        "tmRNA",
        "ribozyme",
    )

    def _pick_parent(parents: Sequence[str], derives: Sequence[str], fallback: str) -> str:
        for d in derives:
            dc = _clean_id(d)
            if dc in declared_genes or dc in genes:
                return dc
        for par_raw in parents:
            pc = _clean_id(par_raw)
            if pc in declared_genes or pc in genes:
                return pc
        for d in derives:
            dc = _clean_id(d)
            if dc:
                return dc
        for par_raw in parents:
            pc = _clean_id(par_raw)
            if pc:
                return pc
        return _clean_id(fallback)

    # Pass 1: collect gene declarations and defer RNA/CDS linking so unsorted GFF3s
    # and prokaryotic operon parents (e.g. BSGatlas-operon-*) are resolved accurately.
    with _open_maybe_gz(p) as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith("##FASTA"):
                break
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            feat = cols[2].strip()
            attrs = _parse_gff3_attrs(cols[8])
            raw_id = _gff3_scalar(attrs, "ID")
            parents = _gff3_list(attrs, "Parent")
            derives = _gff3_list(attrs, "derives_from")

            if feat in ("gene", "pseudogene", "ncRNA_gene"):
                g_attr = _gff3_scalar(attrs, "gene_id")
                lt_attr = _gff3_scalar(attrs, "locus_tag")
                lt_single = bool(lt_attr) and ("," not in lt_attr)
                if preset in ("auto", "ensembl") and g_attr:
                    gid = _clean_id(g_attr)
                elif preset in ("auto", "ncbi") and lt_single:
                    gid = _clean_id(lt_attr)
                else:
                    gid = _clean_id(raw_id or (lt_attr if lt_single else "") or _gff3_scalar(attrs, "Name"))
                if gid:
                    declared_genes.add(gid)
                    _merge_gene_rec(gid, attrs, feat)
            elif feat in rna_features:
                rna_records.append((feat, raw_id, parents, derives, attrs))
            elif feat == "CDS":
                cds_records.append((raw_id, parents, derives, attrs))

    # Pass 2: resolve RNA records against the complete set of declared genes.
    for feat, raw_id, parents, derives, attrs in rna_records:
        tx_attr = _gff3_scalar(attrs, "transcript_id")
        g_attr = _gff3_scalar(attrs, "gene_id")
        lt_attr = _gff3_scalar(attrs, "locus_tag")
        lt_single = bool(lt_attr) and ("," not in lt_attr)
        if preset in ("auto", "ensembl") and tx_attr:
            tx_id = _clean_id(tx_attr, is_tx=True)
        else:
            tx_id = _clean_id(raw_id or tx_attr, is_tx=True)
        if not tx_id:
            continue

        if preset in ("auto", "ensembl") and g_attr:
            par = _clean_id(g_attr)
        elif preset in ("auto", "ncbi") and lt_single:
            par = _clean_id(lt_attr)
        else:
            has_declared_link = any(
                _clean_id(d) in declared_genes for d in derives
            ) or any(
                _clean_id(pr) in declared_genes for pr in parents
            )
            if feat == "transcript" and declared_genes and not has_declared_link:
                # Skip polycistronic/operon transcript parents (e.g. BSGatlas-operon-*)
                # that do not map to any declared gene feature.
                continue
            par = _pick_parent(parents, derives, lt_attr if lt_single else tx_id)

        if not par:
            continue
        tx_to_parent[tx_id] = par
        _merge_gene_rec(par, attrs, feat, allow_comment=(feat != "transcript"))

    # Pass 3: map CDS attributes back to parent gene (supports gene->mRNA->CDS and gene->CDS).
    for raw_id, parents, derives, attrs in cds_records:
        lt_attr = _gff3_scalar(attrs, "locus_tag")
        lt_single = bool(lt_attr) and ("," not in lt_attr)
        if preset in ("auto", "ncbi") and lt_single:
            par = _clean_id(lt_attr)
        else:
            par = _pick_parent(parents, derives, lt_attr if lt_single else raw_id)
        cds_id = _clean_id(raw_id, is_tx=True)
        gid = tx_to_parent.get(par, par)
        if not gid:
            continue
        _merge_gene_rec(gid, attrs, "protein_coding")
        if par not in tx_to_parent:
            if cds_id and cds_id not in tx_to_parent:
                tx_to_parent[cds_id] = gid
            elif not cds_id and gid not in tx_to_parent:
                tx_to_parent[gid] = gid

    # Fallback when file contains gene features only
    if not tx_to_parent:
        for gid in genes:
            tx_to_parent[gid] = gid

    if not tx_to_parent and not genes:
        raise ValueError(f"No gene/transcript/CDS records found in GFF3 '{p}'")

    for gid in set(tx_to_parent.values()):
        if gid not in genes:
            genes[gid] = {"symbol": gid, "alias": "", "biotype": "unknown", "product": ""}

    # Stable column ordering: core fields -> functional fields -> expanded notes -> extras
    preferred_order = [
        "alias", "biotype", "product", "ec_number", "go_terms",
        "pfam", "interpro", "cazy", "merops", "busco", "cog", "eggnog", "uniprot", "kegg", "geneid",
        "dbxref", "note",
    ]
    info_cols = ["gene_id", "symbol"]
    for c in preferred_order:
        if c == "biotype" or c in seen_dynamic_set:
            if c not in info_cols:
                info_cols.append(c)
    for c in seen_dynamic_cols + extra_keys:
        if c not in info_cols:
            info_cols.append(c)

    info_rows = []
    for gid in sorted(genes.keys()):
        rec = genes[gid]
        row: dict[str, str] = {"gene_id": gid, "symbol": rec.get("symbol") or gid}
        for c in info_cols[2:]:
            if c == "biotype":
                row[c] = rec.get("biotype") or "unknown"
            else:
                row[c] = rec.get(c, "")
        info_rows.append(row)

    tx2gene_df = pd.DataFrame(sorted(tx_to_parent.items()), columns=["transcript_id", "gene_id"])
    gene_info_df = pd.DataFrame(info_rows, columns=info_cols)
    return tx2gene_df, gene_info_df


def write_gmt_from_gene_info(
    gene_info_df: pd.DataFrame,
    column: str,
    output_path: str | Path,
    *,
    gene_id_col: str = "gene_id",
    min_size: int = 3,
) -> int:
    """Build a standard GMT pathway file from a comma/semicolon-separated annotation column."""
    if column not in gene_info_df.columns:
        return 0
    if gene_id_col not in gene_info_df.columns:
        raise ValueError(f"gene_id_col '{gene_id_col}' not found in gene_info DataFrame")

    term_to_genes: dict[str, list[str]] = {}
    for gid, raw in zip(gene_info_df[gene_id_col].astype(str), gene_info_df[column]):
        if pd.isna(raw) or not str(raw).strip():
            continue
        for tok in _split_respecting_parens(str(raw), (",", ";")):
            term = tok.strip()
            if not term:
                continue
            # For BUSCO-like entries "16968at33183 [odb10] desc", keep concise leading ID
            if column.lower() == "busco":
                term = term.split()[0]
            if column.lower() == "merops":
                parts = term.split()
                term = parts[1] if len(parts) >= 2 else parts[0]
            term_to_genes.setdefault(term, []).append(gid)

    lines: list[str] = []
    for term in sorted(term_to_genes.keys()):
        members = sorted(set(term_to_genes[term]))
        if len(members) < int(min_size):
            continue
        lines.append(f"{term}\t{column}\t" + "\t".join(members) + "\n")

    if not lines:
        return 0
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return len(lines)


def _init_uns(
    rng_seed: int = 42,
    normalization: str = "none",
    transform: str = "log2",
    prior: float = 1.0,
    expression_unit: str = "tpm",
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "formula": "",
        "contrast_type": "total",
        "normalization": str(normalization),
        "transform": str(transform),
        "prior": float(prior),
        "expression_unit": str(expression_unit),
        "rng_seed": int(rng_seed),
        "dtw_window": None,
        "n_permutations": None,
        "small_n_warnings": [],
    }


def normalize_expression(
    raw: np.ndarray,
    *,
    method: str = "none",
    feature_mask: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a ``(n_samples, n_genes)`` non-negative expression matrix against composition bias.

    Supports:
    - ``"none"``: returns ``raw`` unchanged and unit size factors.
    - ``"median_of_ratios"``: DESeq2-style geometric-mean ratio scaling (with fallback to genes
      positive in ``>= 50%`` of samples if no feature is strictly positive across all samples).
    - ``"tmm"``: Robinson & Oshlack trimmed mean of M-values (30% M-trim, 5% A-trim).
    """
    n_obs, n_genes = raw.shape
    if method == "none":
        return np.asfortranarray(raw, dtype=np.float64), np.ones(n_obs, dtype=np.float64)
    if method not in ("median_of_ratios", "tmm"):
        raise ValueError(
            f"Unsupported normalize='{method}'; expected 'none', 'median_of_ratios', or 'tmm'"
        )

    mat = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
    if feature_mask is not None:
        fmask = np.asarray(feature_mask, dtype=bool)
        if fmask.shape != (n_genes,):
            raise ValueError(
                f"norm_feature_mask length ({len(fmask)}) must match number of genes ({n_genes})"
            )
        sub = mat[:, fmask]
    else:
        sub = mat

    if sub.shape[1] == 0:
        raise ValueError("norm_feature_mask selected zero features")

    if method == "median_of_ratios":
        pos = sub > 0.0
        all_pos = np.all(pos, axis=0)
        if int(np.sum(all_pos)) >= 10:
            use = all_pos
            with np.errstate(divide="ignore"):
                log_s = np.log(sub[:, use])
            ref = np.mean(log_s, axis=0)
            sf = np.exp(np.median(log_s - ref[None, :], axis=1))
        else:
            frac_pos = np.mean(pos, axis=0)
            use = frac_pos >= 0.5
            if int(np.sum(use)) < 1:
                return np.asfortranarray(mat, dtype=np.float64), np.ones(n_obs, dtype=np.float64)
            s_use = sub[:, use]
            with np.errstate(divide="ignore", invalid="ignore"):
                log_s = np.where(s_use > 0.0, np.log(s_use), np.nan)
            ref = np.nanmean(log_s, axis=0)
            sf = np.exp(np.nanmedian(log_s - ref[None, :], axis=1))
    else:
        # TMM (Robinson & Oshlack 2010): choose reference sample closest to mean 75th percentile
        lib = np.sum(sub, axis=1)
        lib = np.where(lib > 0.0, lib, 1.0)
        props = sub / lib[:, None]
        q75 = np.percentile(props, 75, axis=1)
        ref_idx = int(np.argmin(np.abs(q75 - np.mean(q75))))
        r_vec = props[ref_idx]
        sf = np.ones(n_obs, dtype=np.float64)
        for i in range(n_obs):
            if i == ref_idx:
                continue
            y_vec = props[i]
            keep = (y_vec > 0.0) & (r_vec > 0.0)
            if int(np.sum(keep)) < 10:
                continue
            yk = y_vec[keep]
            rk = r_vec[keep]
            m_val = np.log2(yk / rk)
            a_val = 0.5 * np.log2(yk * rk)
            m_lo, m_hi = np.percentile(m_val, [30.0, 70.0])
            a_lo, a_hi = np.percentile(a_val, [5.0, 95.0])
            sel = (m_val >= m_lo) & (m_val <= m_hi) & (a_val >= a_lo) & (a_val <= a_hi)
            if int(np.sum(sel)) < 3:
                sel = np.ones_like(m_val, dtype=bool)
            # Asymptotic precision weight (delta method approximation)
            w_tmm = (1.0 - yk[sel]) / np.maximum(yk[sel] * lib[i], 1e-12) + (
                1.0 - rk[sel]
            ) / np.maximum(rk[sel] * lib[ref_idx], 1e-12)
            w_tmm = 1.0 / np.maximum(w_tmm, 1e-12)
            log2_f = float(np.sum(w_tmm * m_val[sel]) / np.sum(w_tmm))
            sf[i] = (2.0 ** log2_f) * (lib[i] / lib[ref_idx])

    sf = np.where(np.isfinite(sf) & (sf > 0.0), sf, 1.0)
    gmean = float(np.exp(np.mean(np.log(sf))))
    if np.isfinite(gmean) and gmean > 0.0:
        sf = sf / gmean
    normed = np.asfortranarray(mat / sf[:, None], dtype=np.float64)
    return normed, sf


def from_length_scaled_tpm(
    tpm: pd.DataFrame | np.ndarray,
    obs: pd.DataFrame,
    var: pd.DataFrame | None = None,
    *,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    prior: float = 1.0,
    transform: str = "log2",
    normalize: str = "none",
    norm_feature_mask: Sequence[bool] | np.ndarray | None = None,
    samples_in_rows: bool = False,
    expression_unit: str = "tpm",
    true_tpm: pd.DataFrame | np.ndarray | None = None,
    gene_length: pd.Series | np.ndarray | None = None,
    sample_count_scale: pd.Series | np.ndarray | None = None,
    rng_seed: int = 42,
) -> ad.AnnData:
    """Create a validated ``AnnData`` from a ``lengthScaledTPM`` matrix.

    When ``tpm`` is a ``DataFrame``, sample IDs must match ``obs.index`` exactly
    (order may differ; alignment is performed by ID). Any missing or unexpected
    sample ID raises ``ValueError`` instead of silently scrambling metadata.
    """
    obs_df = obs.copy()
    obs_df.index = obs_df.index.astype(str)
    if not obs_df.index.is_unique:
        raise ValueError("obs.index must contain unique sample IDs")

    if isinstance(tpm, pd.DataFrame):
        df = tpm.copy()
        if not samples_in_rows:
            df.columns = df.columns.astype(str)
            df.index = df.index.astype(str)
            tpm_ids = list(df.columns)
            if len(tpm_ids) != len(set(tpm_ids)):
                raise ValueError("Duplicate sample column IDs found in tpm DataFrame")
            missing = sorted(set(obs_df.index) - set(tpm_ids))
            extra = sorted(set(tpm_ids) - set(obs_df.index))
            if missing or extra:
                raise ValueError(
                    f"Sample ID mismatch between tpm and obs. "
                    f"Missing from tpm: {missing[:10]}; extra in tpm: {extra[:10]}"
                )
            df = df[list(obs_df.index)].T
        else:
            df.index = df.index.astype(str)
            df.columns = df.columns.astype(str)
            tpm_ids = list(df.index)
            if len(tpm_ids) != len(set(tpm_ids)):
                raise ValueError("Duplicate sample row IDs found in tpm DataFrame")
            missing = sorted(set(obs_df.index) - set(tpm_ids))
            extra = sorted(set(tpm_ids) - set(obs_df.index))
            if missing or extra:
                raise ValueError(
                    f"Sample ID mismatch between tpm and obs. "
                    f"Missing from tpm: {missing[:10]}; extra in tpm: {extra[:10]}"
                )
            df = df.loc[list(obs_df.index)]
        raw = np.asfortranarray(df.to_numpy(dtype=np.float64, copy=True))
        gene_names = df.columns.astype(str)
        sample_names = df.index.astype(str)
    else:
        arr = np.asarray(tpm, dtype=np.float64)
        if not samples_in_rows:
            arr = arr.T
        raw = np.asfortranarray(arr)
        sample_names = obs_df.index
        gene_names = pd.Index([f"gene_{i:04d}" for i in range(raw.shape[1])])

    if raw.shape[0] != len(obs_df):
        raise ValueError(
            f"Sample count mismatch: tpm has {raw.shape[0]} samples, obs has {len(obs_df)}"
        )
    if not gene_names.is_unique:
        dups = gene_names[gene_names.duplicated()].unique().tolist()[:10]
        raise ValueError(f"Duplicate gene IDs found in tpm: {dups}")

    norm_raw, size_factors = normalize_expression(
        raw, method=normalize, feature_mask=norm_feature_mask
    )

    if transform == "log2":
        x = np.asfortranarray(np.log2(np.maximum(norm_raw, 0.0) + float(prior)), dtype=np.float64)
    elif transform == "none":
        x = np.asfortranarray(norm_raw.copy(), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported transform '{transform}'; expected 'log2' or 'none'")

    obs_df = obs_df.loc[sample_names].copy()
    obs_df[time_col] = obs_df[time_col].astype(np.float64)
    if normalize != "none":
        obs_df["ltx_size_factor"] = size_factors

    if var is None:
        var_df = pd.DataFrame(index=gene_names)
    else:
        var_df = var.copy()
        var_df.index = var_df.index.astype(str)
        if len(var_df) != len(gene_names):
            raise ValueError("var length must match number of genes in tpm")
        var_df = var_df.reindex(gene_names)

    adata = ad.AnnData(X=x, obs=obs_df, var=var_df)
    adata.layers["length_scaled_tpm"] = raw

    true_tpm_arr: np.ndarray | None = None
    if true_tpm is not None:
        if isinstance(true_tpm, pd.DataFrame):
            tt_df = true_tpm.copy()
            if not samples_in_rows:
                tt_df.columns = tt_df.columns.astype(str)
                tt_df.index = tt_df.index.astype(str)
                tt_df = tt_df.reindex(index=gene_names, columns=sample_names).fillna(0.0).T
            else:
                tt_df.index = tt_df.index.astype(str)
                tt_df.columns = tt_df.columns.astype(str)
                tt_df = tt_df.reindex(index=sample_names, columns=gene_names).fillna(0.0)
            true_tpm_arr = np.asfortranarray(tt_df.to_numpy(dtype=np.float64, copy=True))
        else:
            tt_raw = np.asarray(true_tpm, dtype=np.float64)
            if not samples_in_rows:
                tt_raw = tt_raw.T
            if tt_raw.shape != raw.shape:
                raise ValueError(
                    f"true_tpm shape {tt_raw.shape} does not match expression shape {raw.shape}"
                )
            true_tpm_arr = np.asfortranarray(tt_raw, dtype=np.float64)
        adata.layers["tpm"] = true_tpm_arr

    gl_arr: np.ndarray | None = None
    if gene_length is not None:
        if isinstance(gene_length, pd.Series):
            gl_s = gene_length.copy()
            gl_s.index = gl_s.index.astype(str)
            gl_arr = gl_s.reindex(gene_names).to_numpy(dtype=np.float64)
        else:
            gl_arr = np.asarray(gene_length, dtype=np.float64).ravel()
            if gl_arr.shape != (len(gene_names),):
                raise ValueError(
                    f"gene_length length ({len(gl_arr)}) must match number of genes ({len(gene_names)})"
                )
        adata.var["ltx_gene_length"] = gl_arr

    if gl_arr is not None and sample_count_scale is not None:
        if isinstance(sample_count_scale, pd.Series):
            sc_s = sample_count_scale.copy()
            sc_s.index = sc_s.index.astype(str)
            sc_arr = sc_s.reindex(sample_names).to_numpy(dtype=np.float64)
        else:
            sc_arr = np.asarray(sample_count_scale, dtype=np.float64).ravel()
            if sc_arr.shape != (len(sample_names),):
                raise ValueError(
                    f"sample_count_scale length ({len(sc_arr)}) must match number of samples ({len(sample_names)})"
                )
        r_vec = sc_arr / np.maximum(size_factors, 1e-12)
        pos_r = r_vec[np.isfinite(r_vec) & (r_vec > 0.0)]
        r_bar = float(np.median(pos_r)) if pos_r.size > 0 else 1.0
        valid_gl = np.isfinite(gl_arr) & (gl_arr > 0.0)
        tpm_scale = np.where(
            valid_gl,
            1.0 / np.maximum(gl_arr * r_bar, 1e-12),
            1.0,
        )
        adata.var["ltx_tpm_scale"] = np.asarray(tpm_scale, dtype=np.float64)
    elif true_tpm_arr is not None:
        n_genes = len(gene_names)
        tpm_scale = np.ones(n_genes, dtype=np.float64)
        for g_idx in range(n_genes):
            nr = norm_raw[:, g_idx]
            tt = true_tpm_arr[:, g_idx]
            pos = np.isfinite(nr) & np.isfinite(tt) & (nr > 0.0) & (tt > 0.0)
            if np.any(pos):
                tpm_scale[g_idx] = float(np.median(tt[pos] / nr[pos]))
        adata.var["ltx_tpm_scale"] = tpm_scale

    adata.uns["longitx"] = _init_uns(
        rng_seed=rng_seed,
        normalization=normalize,
        transform=transform,
        prior=float(prior),
        expression_unit=expression_unit,
    )
    adata.uns["longitx"]["has_true_tpm"] = bool(
        expression_unit == "tpm" or "ltx_tpm_scale" in adata.var.columns
    )
    validate_adata(
        adata,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        strict_contiguous=True,
    )
    return adata


def read_nfcore_rnaseq(
    tpm_tsv: str | Path,
    obs_csv: str | Path,
    *,
    gene_id_col: str | None = None,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    drop_cols: Sequence[str] = COMMON_ANNOTATION_COLS,
    prior: float = 1.0,
    transform: str = "log2",
    normalize: str = "none",
    norm_feature_mask: Sequence[bool] | np.ndarray | None = None,
    rng_seed: int = 42,
) -> ad.AnnData:
    """Ingest an ``nf-core/rnaseq`` ``salmon.merged.gene_tpm.tsv`` (or lengthScaledTPM) table."""
    tpm_df = pd.read_csv(tpm_tsv, sep=_detect_sep(tpm_tsv))
    if gene_id_col is None:
        gene_id_col = tpm_df.columns[0]
    tpm_df = tpm_df.set_index(gene_id_col)

    extra_meta = [c for c in drop_cols if c in tpm_df.columns]
    var_df = tpm_df[extra_meta].copy() if extra_meta else None
    tpm_df = tpm_df.drop(columns=extra_meta, errors="ignore")

    obs_df = pd.read_csv(obs_csv, sep=_detect_sep(obs_csv))
    if "sample_id" in obs_df.columns:
        obs_df = obs_df.set_index("sample_id")
    else:
        obs_df = obs_df.set_index(obs_df.columns[0])

    return from_length_scaled_tpm(
        tpm_df,
        obs_df,
        var=var_df,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        prior=prior,
        transform=transform,
        normalize=normalize,
        norm_feature_mask=norm_feature_mask,
        samples_in_rows=False,
        rng_seed=rng_seed,
    )


def _read_quant_collection(
    quant_paths: Mapping[str, str | Path],
    obs: pd.DataFrame,
    *,
    id_col: str,
    tpm_col: str,
    len_col: str,
    eff_len_col: str,
    counts_col: str,
    tx2gene: Mapping[str, str] | pd.DataFrame | None = None,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    prior: float = 1.0,
    transform: str = "log2",
    normalize: str = "none",
    norm_feature_mask: Sequence[bool] | np.ndarray | None = None,
    rng_seed: int = 42,
) -> ad.AnnData:
    tx_map: dict[str, str] | None = None
    if isinstance(tx2gene, pd.DataFrame):
        tx_map = dict(zip(tx2gene.iloc[:, 0].astype(str), tx2gene.iloc[:, 1].astype(str)))
    elif tx2gene is not None:
        tx_map = {str(k): str(v) for k, v in tx2gene.items()}

    dfs = {str(sid): pd.read_csv(path, sep="\t") for sid, path in quant_paths.items()}
    has_counts = bool(dfs) and all(counts_col in df.columns for df in dfs.values())

    if has_counts:
        # Exact tximport(..., countsFromAbundance="lengthScaledTPM") formulation:
        # 1. Gene TPM = sum(tx TPM)
        # 2. Sample-specific gene length = abundance-weighted mean(EffLen), fallback to unweighted mean
        # 3. Cross-sample gene length L_bar_g = mean_s(L_{g,s})
        # 4. lengthScaledTPM_{g,s} = TPM_{g,s} * L_bar_g, rescaled so sum_g == sum_g(counts_{g,s})
        tpm_cols: dict[str, pd.Series] = {}
        len_cols: dict[str, pd.Series] = {}
        cnt_cols: dict[str, pd.Series] = {}
        for sid, df in dfs.items():
            ids = df[id_col].astype(str)
            gene_ids = ids.map(lambda x: tx_map.get(x, x)) if tx_map is not None else ids
            tmp = pd.DataFrame(
                {
                    "gene": gene_ids,
                    "tpm": df[tpm_col].astype(np.float64),
                    "eff_len": df[eff_len_col].astype(np.float64),
                    "counts": df[counts_col].astype(np.float64),
                }
            )
            tmp["w_len"] = tmp["tpm"] * tmp["eff_len"]
            grouped = tmp.groupby("gene", sort=True)
            g_tpm = grouped["tpm"].sum()
            g_wlen = grouped["w_len"].sum()
            g_ulen = grouped["eff_len"].mean()
            g_cnt = grouped["counts"].sum()
            g_len = pd.Series(
                np.where(g_tpm > 0.0, g_wlen / np.maximum(g_tpm, 1e-30), g_ulen),
                index=g_tpm.index,
                dtype=np.float64,
            )
            tpm_cols[sid] = g_tpm
            len_cols[sid] = g_len
            cnt_cols[sid] = g_cnt

        tpm_mat = pd.DataFrame(tpm_cols).fillna(0.0)
        len_mat = pd.DataFrame(len_cols)
        cnt_mat = pd.DataFrame(cnt_cols).fillna(0.0)
        avg_len = len_mat.mean(axis=1).fillna(1.0)
        scaled = tpm_mat.mul(avg_len, axis=0)
        # Rescale each sample to match its total library mapped read count.
        sample_count_scale: dict[str, float] = {}
        for sid in scaled.columns:
            s_scaled = float(scaled[sid].sum())
            s_counts = float(cnt_mat[sid].sum())
            if s_scaled > 0.0 and s_counts > 0.0:
                fac = s_counts / s_scaled
                scaled[sid] = scaled[sid] * fac
                sample_count_scale[sid] = fac
            else:
                sample_count_scale[sid] = 1.0
        mat = scaled
        return from_length_scaled_tpm(
            mat,
            obs,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            prior=prior,
            transform=transform,
            normalize=normalize,
            norm_feature_mask=norm_feature_mask,
            samples_in_rows=False,
            expression_unit="length_scaled_counts",
            true_tpm=tpm_mat,
            gene_length=avg_len,
            sample_count_scale=pd.Series(sample_count_scale, dtype=np.float64),
            rng_seed=rng_seed,
        )
    else:
        # Fallback when counts column is unavailable: length/eff_len adjusted TPM.
        sample_series: dict[str, pd.Series] = {}
        for sid, df in dfs.items():
            ids = df[id_col].astype(str)
            tpm = df[tpm_col].astype(np.float64)
            length = df[len_col].astype(np.float64)
            eff_len = df[eff_len_col].astype(np.float64)
            ratio = np.where(eff_len > 0, length / eff_len, 1.0)
            lstpm = tpm * ratio
            tpm_sum = float(tpm.sum())
            lstpm_sum = float(lstpm.sum())
            if lstpm_sum > 0 and tpm_sum > 0:
                lstpm = lstpm * (tpm_sum / lstpm_sum)
            s = pd.Series(lstpm, index=ids, dtype=np.float64)
            if tx_map is not None:
                mapped = s.index.map(lambda x: tx_map.get(x, x))
                s = s.groupby(mapped).sum()
            sample_series[sid] = s
        mat = pd.DataFrame(sample_series).fillna(0.0)

        return from_length_scaled_tpm(
            mat,
            obs,
            time_col=time_col,
            group_col=group_col,
            subject_col=subject_col,
            prior=prior,
            transform=transform,
            normalize=normalize,
            norm_feature_mask=norm_feature_mask,
            samples_in_rows=False,
            expression_unit="tpm",
            rng_seed=rng_seed,
        )


def read_salmon_quant(
    quant_paths: Mapping[str, str | Path],
    obs: pd.DataFrame,
    *,
    tx2gene: Mapping[str, str] | pd.DataFrame | None = None,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    prior: float = 1.0,
    transform: str = "log2",
    normalize: str = "none",
    norm_feature_mask: Sequence[bool] | np.ndarray | None = None,
    rng_seed: int = 42,
) -> ad.AnnData:
    """Ingest per-sample Salmon ``quant.sf`` files into ``lengthScaledTPM`` ``AnnData``."""
    return _read_quant_collection(
        quant_paths,
        obs,
        id_col="Name",
        tpm_col="TPM",
        len_col="Length",
        eff_len_col="EffectiveLength",
        counts_col="NumReads",
        tx2gene=tx2gene,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        prior=prior,
        transform=transform,
        normalize=normalize,
        norm_feature_mask=norm_feature_mask,
        rng_seed=rng_seed,
    )


def read_kallisto_quant(
    abundance_paths: Mapping[str, str | Path],
    obs: pd.DataFrame,
    *,
    tx2gene: Mapping[str, str] | pd.DataFrame | None = None,
    time_col: str = "time",
    group_col: str = "group",
    subject_col: str = "subject_id",
    prior: float = 1.0,
    transform: str = "log2",
    normalize: str = "none",
    norm_feature_mask: Sequence[bool] | np.ndarray | None = None,
    rng_seed: int = 42,
) -> ad.AnnData:
    """Ingest per-sample kallisto ``abundance.tsv`` files into ``lengthScaledTPM`` ``AnnData``."""
    return _read_quant_collection(
        abundance_paths,
        obs,
        id_col="target_id",
        tpm_col="tpm",
        len_col="length",
        eff_len_col="eff_length",
        counts_col="est_counts",
        tx2gene=tx2gene,
        time_col=time_col,
        group_col=group_col,
        subject_col=subject_col,
        prior=prior,
        transform=transform,
        normalize=normalize,
        norm_feature_mask=norm_feature_mask,
        rng_seed=rng_seed,
    )


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read a GMT pathway file into ``{pathway_name: [gene_id, ...]}``."""
    gene_sets: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = [g.strip() for g in parts[2:] if g.strip()]
            if name and genes:
                gene_sets[name] = genes
    return gene_sets
