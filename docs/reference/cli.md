# CLI Reference

Every command follows `longitx <subcommand> [options]` (also runnable via `python -m longitx <subcommand>`). Help and argument parsing load zero heavy scientific libraries so `longitx --help` returns instantly.

**Global flags:** `--version`, `--traceback` (prints full Python traceback on error).

**Exit codes:** `0` success · `1` validation check failed (`longitx check`) or unexpected runtime error · `2` missing file, invalid flag, or malformed input schema.

---

## `longitx init`

Scaffold a ready-to-fill sample sheet (`samples.csv`) and optional starter `longitx.toml`.

| Flag | Description |
| :--- | :--- |
| `--from-matrix PATH` | Extract sample IDs from a matrix header (auto-skips common annotation columns) |
| `--from-dir DIR` | Recursively discover Salmon `quant.sf` or kallisto `abundance.tsv` files |
| `--quant-format {auto,salmon,kallisto}` | Restrict discovery in `--from-dir` |
| `--samples-in-rows` | Read sample IDs from first column instead of header |
| `-o, --output PATH` | Output sample sheet path (default: `samples.csv`) |
| `--with-config [PATH]` | Also generate a commented starter TOML config (default: `longitx.toml`) |
| `--force` | Overwrite existing file(s) |

---

## `longitx check`

Preflight validator checking ID alignment, missing values, duplicate `(subject_id, time)` rows, constant/zero-variance covariates, negative/log-like matrix values, library-sum disparity (`>1.5×` with `normalize="none"`), alphabetical control-group `--reference-group` hints, replicate structure per group, multi-group subjects, time-range overlap, and recommended spline `df`.

| Flag | Description |
| :--- | :--- |
| `--adata` / `--samples` / `--matrix` | Input data sources (see [Formatting Input Data](../getting-started/input-formatting.md)) |
| `--merge-covariates PATH` | Verify external covariate merge keys before fitting |
| `--covariates A,B` | Check that requested covariate columns exist |
| `--json` | Emit machine-readable JSON to `stdout` |

---

## `longitx prepare`

Ingest, normalize, align, annotate, and validate inputs into one reusable `.h5ad` file.

| Flag | Description |
| :--- | :--- |
| Shared input flags | `--samples`, `--matrix`, `--quant-format`, `--quant-col`, `--tx2gene`, `--merge-covariates`, `--gene-info`, `--sample-col`, `--subject-col`, `--group-col`, `--time-col`, `--gene-id-col`, `--annotation-cols`, `--samples-in-rows`, `--normalize {none,median_of_ratios,tmm}`, `--prior`, `--transform {log2,none}`, `--seed` |
| `-o, --output PATH` | Required output `.h5ad` path |

---

## `longitx run`

One-command pipeline: ingest → fit REML/EB (auto dual-contrast if `--covariates` is supplied) → Sakoe–Chiba DTW decomposition → optional GMT pathways → Parquet/TSV bundle + self-contained interactive `report.html`.

| Group | Key Flags |
| :--- | :--- |
| **Config** | `--config PATH` (TOML file; explicit CLI flags always override config values) |
| **Input** | All shared flags from `prepare`, or `--adata PATH` |
| **Model** | `--df {int,auto,saturated}` (default `auto`), `--weights {none,voom}` (default `voom`), `--covariates A,B`, `--spline-covariates A`, `--dual-contrast` / `--no-dual-contrast`, `--reference-group G`, `--contrast-groups A,B`, `--all-pairwise` (multi-group), `--single-group`, `--test {omnibus,interaction,time}`, `--eb-trend`, `--n-permutations N`, `--use-perm-pvals`, `--min-expr-mean X`, `--threads N` |
| **DTW Shape** | `--eval-domain {overlap,full}` (default `overlap`), `--dtw-window W`, `--qval-thresh Q` (default `0.05`), `--phase-thresh T`, `--amplitude-thresh A` (default `0.25`) |
| **Pathways** | `--gmt PATH` (repeatable or comma-separated for multiple DBs), `--gmt-id-col COL`, `--pathway-key KEY` (default `default`), `--pathway-method {competitive,self_contained}`, `--min-pathway-size N` (default `3`), `--use-vif` / `--no-vif` (default `use_vif`), `--max-vif V` (default `15.0`) |
| **Output** | `-o, --output DIR` (required), `--format {auto,parquet,tsv}`, `--no-expression`, `--no-report`, `--float32`, `--scale {log2,linear}`, `--report-covariate COL`, `--max-report-genes LIMIT` (default `"auto"`: all genes when `≤ 10,000`, `"all"`/`0`, or int) |

Prints the active contrast sign convention (`reference` vs `comparison`) and warns when `--normalize none` is used on count-scale or imbalanced-depth inputs or when the alphabetical first group does not look like a control.

---

## `longitx pathways`

Run or re-run `.gmt` pathway enrichment on an existing bundle directory or `.h5ad` without refitting REML.

```bash
longitx pathways results/ --gmt reactome.gmt --key reactome --update-report
```

| Flag | Description |
| :--- | :--- |
| `input_path` | Bundle directory or fitted `.h5ad` |
| `--gmt PATH` | Required GMT file (repeatable or comma-separated for multiple databases) |
| `--contrast NAME` | Target contrast (default: first contrast) |
| `--key KEY` | Storage key inside `pathways/` (default: `default`) |
| `--gmt-id-col COL` | Explicit `.var` column for ID mapping |
| `--method {competitive,self_contained}` | Default: `competitive` |
| `--use-vif` / `--no-vif` | Regularized residual VIF (note: `--no-vif` works even on bundles without `expression.h5ad`) |
| `--max-vif V` | Upper cap for residual VIF (default: `15.0`) |
| `--update-bundle` | Write table back into the bundle |
| `--update-report` | Also rebuild `report.html` with the new pathway table |
| `-o, --output PATH` | Write TSV/CSV table instead of printing |

---

## `longitx report`

Rebuild or customize `report.html` from a bundle or fitted `.h5ad`.

| Flag | Description |
| :--- | :--- |
| `-o, --output PATH` | Default: `<bundle>/report.html` or `report.html` |
| `--scale {log2,linear}` | Default y-axis scale for trajectory plots |
| `--covariate COL` | Default covariate overlay on the right axis |
| `--max-genes LIMIT` | Max genes embedded in interactive HTML (`"auto"`: all genes when `≤ 10,000`, `"all"`/`0`, or int) |
| `--top-genes N` | Top genes shown in `--static` mode (default: `6`) |
| `--static` | Export PNG-only static HTML instead of interactive SVG explorer |
| `--gmt PATH` | Attach pathway dropdown filtering without re-running enrichment |
| `--title TEXT` | Custom HTML report title |

---

## `longitx plot`

Export static publication figures (PNG, PDF, or SVG).

| Flag | Description |
| :--- | :--- |
| `--kind` | `gene`, `grid`, `dynamics`, `qc`, `pathway`, or `dual` |
| `--genes A,B` | Required for `gene` and `grid` (accepts canonical gene IDs, symbols, or aliases, case-insensitive) |
| `--pathway NAME` | Required for `pathway` (uses stored gene sets or `--gmt`) |
| `--contrast`, `--contrast-b` | Select contrast(s) (used for `dual` or multi-contrast bundles) |
| `--scale {log2,linear}` | Expression y-axis scale (default: `log2`) |
| `--covariate COL` | Optional secondary-axis covariate overlay |
| `--baseline-center` | Subtract baseline ($t_0$) per curve |
| `--color-by {regime,qval,fstat}` | Coloring for `dynamics` |
| `--ext {png,pdf,svg}` | Format when `-o` is a directory (default: `png`) |
| `-o, --output PATH` | Output file path or directory |

---

## `longitx table`

Filter, sort, and print or export DE, DTW regime, or pathway tables.

| Flag | Description |
| :--- | :--- |
| `--contrast NAME` | Target contrast |
| `--pathways [KEY]` | Switch from gene table to pathway table (default key: `default`; falls back to first available key with a notice if `default` is absent) |
| `--genes A,B` | Filter to specific gene IDs, symbols, or aliases (case-insensitive) |
| `--direction A,B` | Filter genes by direction (`up`, `down`, `biphasic`, `none`) |
| `--regime A,B` | Filter genes by regime (`amplitude`, `timing`, `both`, `omnibus`, `null`) |
| `--status A,B` | Filter by status (`ok`, `underpowered_n`, `boundary_var`, `low_expr`) |
| `--max-q Q` | Maximum `ltx_qval` filter |
| `--cols SPEC` | Columns to display: `all` (default), `compact`, or comma-separated column names |
| `--sort COL` / `--desc` | Sort column and direction |
| `--top N` | Row limit (`0` = all, default: `25`) |
| `--format {pretty,tsv,csv,json}` | Output format (default: `pretty`) |
| `-o, --output PATH` | Write to file (defaults to `stdout`) |

---

## `longitx tx2gene`

Generate `tx2gene.tsv`, `gene_info.tsv` (auto-expanding `funannotate2` nested `Note=key:value`, `Dbxref=DB:ID`, `Ontology_term=`, `EC_number=`, NCBI `locus_tag=`/`gene_synonym=`, and Ensembl `gene:`/`transcript:` prefixes), and optional `.gmt` files from FASTA, GTF, or GFF3.

```bash
longitx tx2gene --fasta ref/cdna.fa.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv
longitx tx2gene --gtf ref/genes.gtf.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv --strip-version
longitx tx2gene --gff3 ref/genes.gff3.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv \
  --preset auto --gmt-out ref/gmt_sets/ --extra-attrs old_locus_tag
```

Key GFF3 flags: `--preset {auto,funannotate2,ncbi,ensembl}`, `--no-expand-notes`, `--no-expand-dbxref`, `--gmt-out DIR`, `--gmt-cols go_terms,pfam,interpro,cazy,merops,cog`, `--extra-attrs COL1,COL2`.

---

## `longitx cluster`

Cluster longitudinal expression trajectories by shape (z-scored fitted curves) and rank candidate genes within each cluster by amplitude (`tpm_amplitude`, `peak_tpm`, `mean_tpm`, `dynamic_range`, `fold_change`, or `corr_to_centroid`). Exports `cluster_report.html` (interactive offline explorer), `clusters_summary.tsv`, `clusters_ranked.tsv`, `per_cluster/<label>.tsv`, and `cluster_profiles.png`.

| Flag | Description |
| :--- | :--- |
| `--contrast NAME` | Target contrast (default: first) |
| `--mode {group,diff,joint}` | Profile a single/mean group curve, `B - A` difference, or concatenated `[A, B]` curve |
| `--group NAME` | Select condition when `--mode group` |
| `--n-clusters {auto,INT}` | Number of dynamic clusters (default: `auto` via Calinski–Harabasz) |
| `--min-dynamic-range X` | Log2 peak-to-trough cutoff separating `constitutive` from dynamic clusters (default: `0.5`) |
| `--no-constitutive` | Omit dedicated constitutive cluster |
| `--max-q Q` / `--min-peak-tpm X` / `--min-corr R` | Filter retained genes before ranking |
| `--rank-by METRIC` | Within-cluster ranking metric: `tpm_amplitude` (default), `peak_tpm`, `mean_tpm`, `dynamic_range`, `fold_change`, `corr_to_centroid`, `stability`, or `temporal_cv` |
| `--eval-domain {observed,full}` | Clip `mode=group` curves to observed group time window (default: `observed`) or evaluate the full grid (`full`) |
| `--plot-scale {zscore,log2,linear}` | Y-axis scale for `cluster_profiles.png` |
| `--top-per-cluster N` | Keep only top `N` ranked genes per cluster (`0` = all) |
| `--no-html` / `--max-html-genes-per-cluster LIMIT` | Skip `cluster_report.html` or adjust embedded limit (`"auto"`: all genes when `≤ 10,000`, `"all"`/`0`, or per-cluster int) |
| `-o, --output DIR` | Required output directory |

---

## `longitx demo`

Run a built-in synthetic longitudinal dataset end-to-end (~1 s) to preview bundles, interactive `report.html`, and `cluster_profiles.png`.

```bash
longitx demo -o demo_out/                                # dual-contrast (default)
longitx demo --mode amplitude_vs_timing -o demo_dtw/     # pure amplitude vs timing
longitx demo --mode single_group -o demo_1g/             # single-group time course
```
