# Formatting Input Data

`longitx` is designed so you spend minutes—not hours—shaping metadata and expression matrices. Every file format accepts comma-separated (`.csv`) or tab-separated (`.tsv`, `.txt`, `.tab`) text, including gzip/bzip2/xz compression (`.gz`, `.bz2`, `.xz`).

## 1. Sample Metadata Sheet (`samples.csv`)

Every workflow starts with one flat sample table. The four required columns are customizable via CLI flags (`--sample-col`, `--subject-col`, `--group-col`, `--time-col`) or in `longitx.toml`.

```csv
sample_id,subject_id,group,time,batch,covariate_a
S1,subj_1,ctrl,0,B1,1.2
S2,subj_1,ctrl,6,B1,2.4
S3,subj_1,ctrl,12,B1,3.1
S4,subj_2,treated,0,B2,1.1
S5,subj_2,treated,6,B2,2.8
S6,subj_2,treated,12,B2,4.5
```

!!! tip "Rules checked automatically by `longitx check`"
    - `sample_id` values must be **unique** and match your expression matrix columns (or quant rows) exactly — order does not matter; `longitx` aligns by ID.
    - `time` must be **numeric** and finite (no `"0h"` text units — use `0`, `6`, `12`).
    - Each `subject_id` must belong to **a single `group`** for between-subject trajectory comparisons.
    - **Any extra columns** (numeric or categorical) are automatically preserved in `.obs` and can be passed to `--covariates col1,col2`.

### Auto-Scaffold Instead of Writing by Hand

```bash
# From an existing expression matrix (auto-skips gene annotation columns)
longitx init --from-matrix tpm.tsv -o samples.csv --with-config

# From a directory of Salmon quant.sf or kallisto abundance.tsv files
longitx init --from-dir quant_out/ -o samples.csv --with-config

# Or start from a blank 6-sample example
longitx init -o samples.csv --with-config
```

Then validate **before** fitting:

```bash
longitx check --samples samples.csv --matrix tpm.tsv --covariates batch,covariate_a
```

## 2. External Covariates (`--merge-covariates`)

If time-varying measurements live in a separate CSV/TSV (e.g., from a plate reader, clinical table, or instrument export), merge them without editing `samples.csv`:

=== "Joined by `sample_id`"

    ```csv
    sample_id,covariate_a,covariate_b
    S1,1.2,0.05
    S2,2.4,0.12
    ```

=== "Joined by `(subject_id, time)`"

    ```csv
    subject_id,time,covariate_a,covariate_b
    subj_1,0,1.2,0.05
    subj_1,6,2.4,0.12
    ```

```bash
longitx run --samples samples.csv --matrix tpm.tsv --merge-covariates covs.csv \
  --covariates covariate_a,covariate_b -o results/
```

`longitx` fails loudly on duplicate or unmatched keys so metadata never shifts silently.

## 3. Expression Inputs

### Option A: Merged TPM / RPKM Matrix (`--matrix`)

Genes in rows and samples in columns (default — compatible with `nf-core/rnaseq` `salmon.merged.gene_tpm.tsv` and GEO count/TPM/RPKM tables):

```tsv
gene_id	gene_name	biotype	S1	S2	S3	S4
ENSG00001	GENE1	protein_coding	12.4	18.2	22.1	40.5
ENSG00002	GENE2	protein_coding	0.5	1.1	0.9	4.2
```

- Common non-expression annotation columns (`gene_name`, `gene_symbol`, `symbol`, `biotype`, `gene_biotype`, `description`) are **automatically separated into `.var`**. Pass `--annotation-cols col1,col2` for any custom text columns.
- Use `--samples-in-rows` if your matrix is transposed (samples as rows, genes as columns).
- Use `--gene-id-col NAME` if the gene ID is not in the first column.

### Option B: Per-Sample Salmon or kallisto Files (`quant_file`)

Add a `quant_file` column to `samples.csv` (automatically populated by `longitx init --from-dir`):

```csv
sample_id,quant_file,subject_id,group,time
S1,quant/S1/abundance.tsv,subj_1,ctrl,0
S2,quant/S2/abundance.tsv,subj_1,ctrl,6
```

Relative paths are resolved relative to `samples.csv` first, then the current working directory. `longitx` auto-detects Salmon (`quant.sf`) vs kallisto (`abundance.tsv`) and computes exact `tximport(..., countsFromAbundance="lengthScaledTPM")` in pure Python.

Optional `--tx2gene tx2gene.tsv` aggregates transcripts to genes:

```tsv
transcript_id	gene_id	symbol
ENST00001.1	ENSG00001	GENE1
ENST00002.1	ENSG00001	GENE1
```

Any extra columns beyond the first two (such as `symbol` or `biotype`) are automatically attached to `.var`.

### Option C: Pre-built `.h5ad` (`--adata`)

If you already built or curated an `AnnData` object in Python (or via `longitx prepare`), pass `--adata data.h5ad`.

## 4. Gene Annotations (`--gene-info` & GFF3 `Name=` / `Alias=` / `product=`)

Attach readable gene symbols, aliases/locus tags, biotypes, products, and **any custom annotation columns** for the interactive HTML explorer (searchable & sortable!), `longitx table`, `longitx cluster`, static plots, and automatic GMT ID mapping:

```tsv
gene_id	symbol	alias	biotype	product
GENE001	ALPHA	old_locus_1,ALT_A	protein_coding	Example enzyme
GENE002	BETA	old_locus_2	ncRNA	Regulatory RNA
```

Generate `gene_info.tsv` directly from **standardized GFF3 annotations** (`funannotate2`, NCBI RefSeq, or Ensembl — `--preset auto|funannotate2|ncbi|ensembl`):

```bash
longitx tx2gene --gff3 genome.gff3 -o tx2gene.tsv --gene-info gene_info.tsv \
  --gmt-out gmt_sets/ --extra-attrs old_locus_tag
```

What `longitx tx2gene --gff3` extracts automatically:

| Format | Handled Automatically |
| :--- | :--- |
| **`funannotate2` / `gfftk`** | `Name=` → `symbol`, `Alias=` → `alias`, `product=`, `EC_number=` → `ec_number`, `Ontology_term=` → `go_terms`, `Dbxref=DB:ID` (promoted to `pfam`, `interpro`, `uniprot`, `kegg`, `geneid`), and **nested `Note=key:value,...`** pairs (`CAZy:`, `MEROPS:`, `BUSCO:`, `COG:`, `EggNog:`, etc.) expanded into their own columns |
| **NCBI RefSeq** | `locus_tag=` (strips `gene-`/`rna-`/`cds-` prefixes on `ID=`), `gene_synonym=` merged into `alias`, `product=`, `Dbxref=` |
| **Ensembl** | `gene_id=`/`transcript_id=` (strips `gene:`/`transcript:` prefixes), `Name=`, `biotype=`, `description=` |

Pass `--no-expand-notes` or `--no-expand-dbxref` to keep raw `Note=`/`Dbxref=` strings unexpanded, and `--gmt-out gmt_sets/` to automatically build ready-to-use `.gmt` pathway files from columns such as `go_terms`, `pfam`, `interpro`, `cazy`, `merops`, and `cog`.

Every column in `gene_info.tsv` flows through automatically:
- **Interactive `report.html` & `cluster_report.html`:** searchable in the search box, shown as badges/details in the gene banner & hover tooltip, up to 2 extra columns displayed directly in the sortable table, and **all** columns included in CSV export.
- **`longitx table` & `longitx cluster`:** all annotation columns are prepended in `stdout`, TSV exports, and `per_cluster/*.tsv`.
- **Static `pl.gene` plots:** displays `SYMBOL (gene_id | alias1, alias2)` in the title.

```bash
longitx prepare --samples samples.csv --matrix tpm.tsv --gene-info gene_info.tsv -o data.h5ad
```

## 5. Pathway Gene Sets (`.gmt`)

`longitx` is organism-agnostic and accepts standard tab-delimited GMT files (GO, KEGG, Reactome, MSigDB, or custom gene sets):

```text
PATHWAY_ALPHA	Optional description	GENE1	GENE2	GENE3	GENE4
PATHWAY_BETA	Optional description	GENE5	GENE6	GENE7	GENE8
```

!!! info "Automatic Symbol, Alias & Version-Stripped GMT Mapping"
    When you pass `--gmt pathways.gmt` (repeatable for multiple databases, e.g., `--gmt go.gmt --gmt pfam.gmt`), `longitx` matches against `.var_names` first, then falls back to version-stripped / case-insensitive `var_names` and `symbol`, `gene_name`, `gene_symbol`, or comma-separated `alias`/`aliases` columns (from `--gene-info`, `--tx2gene`, or your matrix header). You can also specify `--gmt-id-col COL` explicitly.

## 6. Reproducible `longitx.toml` Config

Keep project parameters under version control. Any explicit CLI flag overrides the value in `longitx.toml`:

```toml
[input]
samples = "samples.csv"
matrix = "tpm.tsv"
gene_info = "genes.tsv"
subject_col = "subject_id"
group_col = "group"
time_col = "time"
normalize = "median_of_ratios"   # none | median_of_ratios | tmm
prior = 1.0
transform = "log2"

[model]
df = "auto"                      # int | "auto" | "saturated"
weights = "voom"                 # none | voom
covariates = ["batch", "covariate_a"]
eval_domain = "overlap"          # overlap | full
amplitude_thresh = 0.25
qval_thresh = 0.05

[pathways]
gmt = "pathways.gmt"
pathway_method = "competitive"   # competitive | self_contained
use_vif = true
max_vif = 15.0

[output]
output = "results"
format = "auto"                  # auto | parquet | tsv
scale = "linear"                 # log2 | linear
max_report_genes = "auto"        # "auto" (all when <= 10,000), "all"/0, or int
```

Run with `longitx run --config longitx.toml` (or override a single option like `longitx run --config longitx.toml --scale log2`).
