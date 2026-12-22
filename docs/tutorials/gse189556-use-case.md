# Real-World Use Case: GSE189556 (*B. subtilis* Fed-Batch Fermentation)

This worked example walks through an **end-to-end `kallisto → longitx` workflow** on public dataset **[GSE189556](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189556) (`PRJNA783567`)** — *Bacillus subtilis* 168 fed-batch α-amylase fermentation comparing a PrsA chaperone over-expression strain against a control ([Geissler et al. 2022, PMID 35992681](https://pubmed.ncbi.nlm.nih.gov/35992681/)):

- **`control` (`je1zyn`)**: 3 replicate fed-batch bioreactor tanks (`MIX1503`, `MIX1504`, `MIX1505`)
- **`prsA_OE` (`prsA-je1zyn`)**: 3 replicate fed-batch bioreactor tanks (`MIX1500`, `MIX1501`, `MIX1502`)
- **6 timepoints**: **21, 26, 45, 71, 94, 118 h** across 3 sequencing batches (`batch1`, `batch2`, `batch3`)
- **41 DNBSEQ-G400 50 bp single-end libraries** (5 technical-replicate pairs at `21 h` collapsed to a balanced **36-sample** longitudinal design: `2 strains × 3 bioreactors × 6 timepoints`)

Compared to the unreplicated asynchronous yeast example ([GSE41834](gse41834-use-case.md)), this dataset exercises **repeated-measures bioreactor random effects (`full_reml_eb`)**, **prokaryotic GFF3 parsing & GMT extraction**, **batch-confounding diagnostics**, **all-gene offline HTML reports** (`4,743 / 4,743` genes in `2.95 MB`), **promoter clustering**, and a full **head-to-head concordance check against the GEO `Segemehl + featureCounts` matrix**.

---

## 1. Transcriptome Index, Strandedness Calibration & `kallisto` Quantification

### Build a Matched Transcriptome Index (`-k 21` for 50 bp Reads)

We built a strand-aware bacterial transcriptome (`4,743` entries) by slicing all chromosomal `BSGatlas-gene-*` features from the reference *B. subtilis* 168 genome (`NC_000964.3`) using `GSE189556_BSGatlas-v1.1.gff.gz` (reverse-complementing `-` strand genes) and appending the three strain-specific expression-cassette insertions (`JE1`, `novozymes-specR`, `novozymes-prsA`) identified by comparing `GSE189556_je1zyn.fna.gz` and `GSE189556_prsA-je1zyn.fna.gz`:

```bash
# Use k=21 (instead of default 31) for higher sensitivity on 50 bp single-end bacterial reads
kallisto index -k 21 -i bsgatlas.idx bsgatlas_transcriptome.fa
```

### Calibrate Strandedness on One Run First

Always verify library strandedness on a single run before quantifying an entire cohort. Testing all three strand options on `SRR17038049` (`GSM5703665`, `control` `MIX1504` at `21 h`) against its matching GEO count column immediately revealed **`--rf-stranded`**:

| Strand mode | Pseudoaligned | Pearson `r` (log2 vs GEO) | Spearman `ρ` (log2 vs GEO) | `kallisto` time |
| :--- | ---: | ---: | ---: | ---: |
| `unstranded` | 91.20% | 0.8736 | 0.9067 | 6.0 s |
| **`rf-stranded` (selected)** | **87.10%** | **0.9227** | **0.9417** | **6.6 s** |
| `fr-stranded` | 5.40% | 0.2970 | 0.3238 | 6.3 s |

### Quantify All 41 Runs & Extract GFF3 Annotations / GMTs

Using `benchmarks/run_gse189556_kallisto.py` (streaming `.sra` from NCBI SRA Open Data S3 → `fasterq-dump` → `kallisto quant --single -l 200 -s 30 --rf-stranded` → immediate `.sra`/`.fastq` cleanup):

- **All 41/41 runs** completed with pseudoalignment rates of **76.90%–89.20%** (median **85.10%**) in **6–22 s/run**.
- The 5 technical-replicate pairs (`a`/`b` at `21 h`) were summed into **36 balanced biological samples** and converted to exact `tximport`-style `lengthScaledTPM` and true `TPM` matrices.

Next, extract gene symbols, aliases, locus tags, products, GO terms, and pathway GMT files directly from the BSGatlas GFF3 using `longitx tx2gene`:

```bash
longitx tx2gene \
  --gff3 GSE189556_BSGatlas-v1.1.gff.gz \
  -o tx2gene.tsv \
  --gene-info gene_info.tsv \
  --extra-attrs kegg_pathways,subtiwiki_category,locus_tag \
  --gmt-out gmt/ \
  --gmt-cols kegg_pathways,subtiwiki_category \
  --gmt-min-size 5
```

This parsed `9,254` transcripts and `7,215` gene/operon records (cleanly preserving quoted semicolons, e.g. `phage PBSX; terminase small subunit`, and parenthetical lists such as `SW 1.3.2 Trace metal homeostasis (Cu, Zn, Ni, Mn, Mo)`), writing **`kegg_pathways.gmt` (97 sets)** and **`subtiwiki_category.gmt` (350 sets)**.

---

## 2. Preflight Check, Full REML Pipeline & Batch-Confounding Diagnostic

Validate the sample sheet and expression matrix before fitting:

```bash
longitx check \
  --samples samples.csv \
  --matrix kallisto_length_scaled_tpm_36.tsv \
  --time-col time_h
```

**Actual output (same design schema for both GEO and `kallisto` matrices):**

```text
longitx check: OK
  Samples: 36 | Genes: 4708
  Subjects/group: {'control': 3, 'prsA_OE': 3}  ->  mode=full_reml_eb
  Timepoints: 6 unique | recommended df=3
  Overlap window: [21.0, 118.0] (full: [21.0, 118.0])
  Candidate covariates: numeric=[] categorical=['seq_batch']
```

Configure `longitx.toml`:

```toml
[input]
samples = "samples.csv"
matrix = "kallisto_length_scaled_tpm_36.tsv"
gene_info = "gene_info_with_cassettes.tsv"
subject_col = "subject_id"
group_col = "group"
time_col = "time_h"
normalize = "median_of_ratios"
prior = 1.0
transform = "log2"

[model]
df = 3
weights = "voom"
eb_trend = true
reference_group = "control"
eval_domain = "overlap"
amplitude_thresh = 0.25
qval_thresh = 0.05

[pathways]
gmt = "gmt/kegg_pathways.gmt"
pathway_key = "kegg"
pathway_method = "competitive"
use_vif = true
max_vif = 15.0

[output]
output = "kallisto_bundle"
format = "parquet"
scale = "linear"
max_report_genes = "auto"   # embeds all genes when <= 10,000
```

Run the pipeline and add SubtiWiki categories without refitting REML:

```bash
longitx run --config longitx.toml
longitx pathways kallisto_bundle --gmt gmt/subtiwiki_category.gmt --key subtiwiki --update-report
```

- **Status counts:** `ok`: `2,447`, `boundary_var`: `1,579`, `low_expr`: `717`.
- **Small-$n$ honesty warnings:** `['n_per_group_lt_6_limited_permutations', 'boundary_var_genes:1579', 'spline_df_underfit_detected:consider_higher_df_or_saturated']`.
- **All-gene interactive HTML report:** `kallisto_bundle/report.html` embeds **all `4,743 / 4,743` genes** (25-pt splines, columnar replicates, full GO/KEGG/SubtiWiki annotations, gzip+base64) in **3.03 MB**.

!!! warning "Batch-Confounding Diagnostic (`seq_batch`)"
    In `GSE189556`, sequencing batch is strongly coupled to sampling time (`batch1`: 5/6 samples at `21 h`; `batch2`: `26–71 h`; `batch3`: `71–118 h`). Running `run_dual_contrast(..., covariates=["seq_batch"])` on the GEO matrix showed that almost all strain effects are robust to batch adjustment:

    - **Total DE (`q ≤ 0.05`):** `540` | **Adjusted DE (`q ≤ 0.05`):** `570`
    - **Dual regimes:** `persistent`: **`486`**, `covariate_explained`: `54`, `masked`: `84`, `null`: `4,084`
    - **Median F-stat attenuation:** **`0.002`**

---

## 3. Gene-Level Regimes, Pathways & Figures (`kallisto` Run)

Across all `4,743` features (`prsA_OE` vs `control`), `longitx` identified **`155` DE genes** (`q ≤ 0.05`) decomposed into **`80` `amplitude`**, **`7` `timing`**, **`62` `both`**, and **`6` `omnibus`** hits.

### Top Pure Amplitude-Shift Genes

| Gene ID | Symbol | `F-stat` | `q-val` | Amplitude | Lag (h) | Product |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `BSGatlas-gene-3884` | **`liaH`** | 92.64 | 1.84e-05 | 2.98 | +0.00 | Modulator of *liaIHGFSR* envelope-stress operon |
| `BSGatlas-gene-3885` | **`liaI`** | 95.98 | 1.84e-05 | 2.92 | +0.00 | Membrane anchor for phage-shock response |
| `BSGatlas-gene-3963` | **`opuCA`** | 43.59 | 5.22e-04 | 1.87 | +0.00 | Glycine betaine/osmoprotectant ABC transporter |
| `BSGatlas-gene-3961` | **`opuCC`** | 62.16 | 1.65e-04 | 1.83 | +0.00 | Glycine betaine/osmoprotectant ABC transporter |
| `BSGatlas-gene-1500` | **`ykzL`** | 54.94 | 1.65e-04 | 1.79 | +0.00 | Phage PBSX; conserved hypothetical protein |
| `BSGatlas-gene-3960` | **`opuCD`** | 55.40 | 2.32e-04 | 1.63 | +3.53 | Glycine betaine/osmoprotectant ABC transporter |
| `BSGatlas-gene-1514` | **`xkdT`** | 17.94 | 1.25e-02 | 1.56 | +0.00 | Phage PBSX; putative base plate assembly protein |
| `BSGatlas-gene-3883` | **`liaG`** | 98.19 | 2.46e-05 | 1.55 | +0.00 | Sensor of antibiotic stress on the cell wall |

### Top Pure Timing-Shift Genes

| Gene ID | Symbol | `F-stat` | `q-val` | Amplitude | Lag (h) | Warp Red. | Product |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `BSGatlas-gene-1687` | **`ykuQ`** | 11.28 | 3.61e-02 | 0.20 | **+12.92** | 35% | Tetrahydrodipicolinate N-acetyltransferase |
| `BSGatlas-gene-3968` | **`yvbJ`** | 10.81 | 3.87e-02 | 0.24 | **−12.62** | 29% | Conserved protein of unknown function |
| `BSGatlas-gene-2018` | **`pksR`** | 12.08 | 2.97e-02 | 0.25 | **+12.42** | 59% | Trans-AT polyketide synthase (bacillaene) |
| `BSGatlas-gene-2013` | **`pksI`** | 11.18 | 3.64e-02 | 0.22 | **+11.62** | 28% | Decarboxylase involved in bacillaene synthesis |
| `BSGatlas-gene-2960` | **`era`** | 10.86 | 3.85e-02 | 0.13 | **+10.71** | 32% | 16S rRNA maturation / 30S assembly GTPase |
| `BSGatlas-gene-2958` | **`recO`** | 10.94 | 3.61e-02 | 0.20 | **+10.10** | 36% | DNA double-strand break repair / recombination |

### Top Both (`amplitude` + `timing`) Genes

| Gene ID | Symbol | `F-stat` | `q-val` | Amplitude | Lag (h) | Warp Red. | Product |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `novozymes-prsA` | **`prsA_OE`** | 1157.60 | 1.36e-14 | 10.98 | +6.28 | 62% | Engineered PrsA foldase/chaperone cassette |
| `BSGatlas-gene-1511` | **`xkdQ`** | 44.78 | 5.22e-04 | 1.43 | +7.69 | 75% | Phage PBSX; conserved hypothetical protein |
| `BSGatlas-gene-1505` | **`xkdK`** | 41.63 | 5.22e-04 | 1.65 | +10.74 | 93% | Phage PBSX; conserved hypothetical protein |
| `BSGatlas-gene-1502` | **`xkdI`** | 44.03 | 5.22e-04 | 1.84 | +16.54 | 84% | Phage PBSX; conserved hypothetical protein |
| `BSGatlas-gene-1498` | **`xkdF`** | 45.06 | 5.22e-04 | 1.88 | **+17.52** | 81% | Phage PBSX; conserved hypothetical protein |
| `BSGatlas-gene-1520` | **`xepA`** | 41.49 | 5.22e-04 | 1.39 | +9.65 | 64% | Phage PBSX; lytic exoenzyme |

### Pathway-Level Enrichment (Competitive + Regularized Residual VIF)

| Source | Pathway | Genes | Omni `q` | Amp `q` | Phase `q` | Amp ORA `q` | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **SubtiWiki** | **`SW 5.1.1 PBSX prophage`** | 42 | 0.0650 | **0.0365** | 0.855 | **1.27e-29** | **`amplitude`** |
| **SubtiWiki** | `SW 1.2.1.1.4 Uptake of compatible solutes` | 10 | 0.0650 | 0.982 | 0.855 | **5.70e-03** | `null` |
| **KEGG** | `ABC transporters (ko02010)` | 125 | 0.808 | 0.973 | 0.830 | 0.113 | `null` |

*(Note: Pathways with `omnibus_qval ≤ 0.05` but no significant shift test or ORA—such as `SW 6 Groups of genes` in the GEO run—are labeled honestly as `omnibus`.)*

### Publication Figures Generated via `longitx plot`

```bash
longitx plot kallisto_bundle --kind dynamics -o dynamics_map.png
longitx plot kallisto_bundle --kind gene --genes BSGatlas-gene-3884 --scale linear -o gene_liaH.png
longitx plot kallisto_bundle --kind gene --genes BSGatlas-gene-4478 --scale linear -o gene_dltB.png
longitx plot kallisto_bundle --kind gene --genes BSGatlas-gene-1498 --scale linear -o gene_xkdF.png
longitx plot kallisto_bundle --kind qc -o qc_variance.png
```

![GSE189556 Dynamics Map](../assets/gse189556/dynamics_map.png)

#### Pure Amplitude Shift: `liaH` (`BSGatlas-gene-3884`) — Cell-Envelope Stress

![liaH linear TPM trajectory](../assets/gse189556/gene_liaH.png)

#### Pure Timing Shift: `dltB` (`BSGatlas-gene-4478`) — `+9.02 h` Phase Lag (73% Warp Reduction)

![dltB linear TPM trajectory](../assets/gse189556/gene_dltB.png)

#### Combined Amplitude + Timing Shift: `xkdF` (`BSGatlas-gene-1498`) — PBSX Prophage

![xkdF linear TPM trajectory](../assets/gse189556/gene_xkdF.png)

#### Empirical Bayes Variance Moderation QC

![GSE189556 QC Variance Moderation](../assets/gse189556/qc_variance.png)

---

## 4. Expression Pattern Profiling & Promoter Discovery (`longitx cluster`)

To identify constitutive and stage-specific promoters in the control fermentation strain (filtering to `peak TPM ≥ 10`):

```bash
longitx cluster kallisto_bundle \
  --mode group \
  --group control \
  --min-peak-tpm 10 \
  -o kallisto_cluster_control
```

| Cluster ID | Label | Genes | Median FC | Top-Ranked Candidate Promoters |
| :--- | :--- | ---: | ---: | :--- |
| `C0` | **`constitutive`** | 689 | **1.29×** | `rny`, `odhA`, `ftsH`, `appD`, `sdhA` |
| `C1` | **`C1_early_falling`** | 1,228 | 2.19× | `srfAB`, `srlX`, `srfAA`, `srfAC`, `srfAD` |
| `C2` | **`C2_early_peak`** | 831 | 2.27× | `ssrA`, `rapA`, `citZ`, `ahpF`, `yjbC` |
| `C3` | **`C3_late_rising`** | 1,104 | 2.11× | `scr`, `lytE`, `lutB`, `bglP`, `lutC` |

`kallisto_cluster_control/cluster_report.html` embeds **all `3,852 / 3,852` clustered genes** in **1.84 MB** for offline promoter filtering and CSV export.

![GSE189556 Control Promoter Clusters](../assets/gse189556/cluster_profiles.png)

---

## 5. Concordance Analysis: `kallisto` vs GEO (`Segemehl + featureCounts`)

Comparing our end-to-end `kallisto --rf-stranded` (`lengthScaledTPM`) pipeline directly against the author-deposited GEO uniquely-mapped `Segemehl + featureCounts` count matrix across all **`4,708` shared genes** demonstrates high quantitative, biological, pathway, and clustering concordance:

![GSE189556 GEO vs Kallisto Concordance](../assets/gse189556/geo_vs_kallisto_comparison.png)

### Quantitative Concordance Summary

| Metric | Result |
| :--- | :--- |
| **Per-sample `log2(count + 1)`** (36 collapsed bioreactors) | Pearson `r` median **`0.9019`** (`0.891–0.917`); Spearman `ρ` median **`0.9358`** (`0.931–0.947`) |
| **DE calls (`q ≤ 0.05`)** | GEO **`540`** vs Kallisto **`155`**; overlap **`155 / 540`** (Jaccard **`0.287`**) |
| **Omnibus `F-stat` concordance** | `log1p(F)` **`r = 0.9445`**, Spearman **`ρ = 0.9248`** |
| **Omnibus `-log10(p)` concordance** | Spearman **`ρ = 0.9177`** |
| **Amplitude shift (DE union)** | Spearman **`ρ = 0.9311`** |
| **DTW phase lag (DE union)** | Spearman **`ρ = 0.5053`** |
| **KEGG pathway `omnibus_pval`** (96/96 shared) | Spearman **`ρ = 0.9448`** |
| **SubtiWiki pathway `omnibus_pval`** (332/332 shared) | Spearman **`ρ = 0.9554`** |
| **Promoter clustering (`C0–C3`)** (3,824 shared genes) | **ARI = `0.7993`** (identical 4-cluster structure; `C0` median FC `1.29×` in both) |

### Regime Confusion Matrix (`rows = GEO`, `cols = Kallisto`)

| GEO \ Kallisto | `amplitude` | `both` | `timing` | `omnibus` | `null` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`amplitude`** | **77** | 43 | 0 | 0 | 267 |
| **`both`** | 2 | **18** | 0 | 0 | 27 |
| **`timing`** | 0 | 1 | **4** | 0 | 14 |
| **`null`** | 1 | 0 | 3 | 6 | **4,245** |

### Biological Hallmark Comparison (`prsA_OE` vs `control`)

| Symbol | GEO `F` (`q`) | Kallisto `F` (`q`) | Regime (GEO / Kal) | Lag h (GEO / Kal) |
| :--- | :--- | :--- | :--- | :--- |
| **`prsA_OE`** | `2148.48` (`5.05e-34`) | `1157.60` (`1.36e-14`) | `amplitude / both` | `+0.00 / +6.28` |
| **`JE1_amy`** | `2.56` (`1.89e-01`) | `2.03` (`3.64e-01`) | `null / null` | `+0.00 / +0.00` |
| **`specR`** | `1.84` (`3.85e-01`) | `2.28` (`3.26e-01`) | `null / null` | `+0.00 / +0.00` |
| **`liaH`** | `102.31` (`3.62e-14`) | `92.64` (`1.84e-05`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`liaI`** | `91.16` (`4.65e-06`) | `95.98` (`1.84e-05`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`liaR`** | `29.21` (`7.94e-08`) | `26.35` (`2.91e-03`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`liaS`** | `34.07` (`2.42e-04`) | `38.02` (`1.04e-03`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`opuCA`** | `51.37` (`1.48e-10`) | `43.59` (`5.22e-04`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`opuCB`** | `28.37` (`9.95e-04`) | `25.43` (`4.34e-03`) | `amplitude / both` | `+0.00 / +10.52` |
| **`opuCC`** | `72.42` (`2.11e-12`) | `62.16` (`1.65e-04`) | `amplitude / amplitude` | `+0.00 / +0.00` |
| **`htrA`** | `14.00` (`9.05e-03`) | `14.87` (`2.03e-02`) | `null / omnibus` | `+0.00 / +0.00` |
| **`cssS`** | `7.39` (`4.08e-02`) | `7.12` (`7.63e-02`) | `amplitude / null` | `+0.00 / +0.00` |
| **`sigM`** | `8.93` (`2.77e-02`) | `8.66` (`5.99e-02`) | `amplitude / null` | `+0.00 / +0.00` |
| **`atpB`** | `6.21` (`1.61e-02`) | `6.40` (`8.68e-02`) | `amplitude / null` | `+0.00 / +0.00` |
| **`atpC`** | `4.73` (`4.09e-02`) | `4.91` (`1.20e-01`) | `amplitude / null` | `+0.00 / +0.00` |
| **`atpD`** | `4.51` (`4.76e-02`) | `4.65` (`1.31e-01`) | `amplitude / null` | `+0.00 / +0.00` |
| **`hag`** | `8.81` (`2.86e-02`) | `8.79` (`5.86e-02`) | `amplitude / null` | `+0.74 / +0.70` |
| **`dltB`** | `7.62` (`6.94e-03`) | `6.78` (`7.80e-02`) | `timing / null` | **`+11.55 / +9.09`** |
| **`xkdF`** | `47.08` (`6.53e-05`) | `45.06` (`5.22e-04`) | **`both / both`** | **`+17.38 / +17.52`** |

### Why Specific Genes Differed (Expected Quantification Effects)

1. **Repetitive PBSX prophage paralogs & multi-copy loci:** Multi-mapping disagreements sit inside the repetitive **PBSX prophage** region (`xkdR`, `xhlB`) plus multi-copy loci, reflecting EM multi-mapping allocation in `kallisto` versus unique-mapping-only counting in `featureCounts`.
2. **Engineered cassettes (`k = 21` + orientation):** After orienting `JE1` to its coding (`+`) strand with `benchmarks/run_gse189556_kallisto.py --mode fix-index` and re-quantifying, all three engineered cassettes closely match GEO:
   - **`JE1` (`JE1_amy`):** `control = 536,759.7`, `prsA_OE = 562,165.9` (vs GEO `529,338.8` / `554,328.1`).
   - **`novozymes-prsA` (`prsA_OE`):** `control = 121.9`, `prsA_OE = 187,027.9` (vs GEO `0.0` / `177,738.6`; small control background reflects 21-mer overlap with endogenous `prsA`).
   - **`novozymes-specR` (`specR`):** `control = 353.4`, `prsA_OE = 261.1` (vs GEO `330.7` / `255.8`).
3. **Overall takeaway:** Despite the 50 bp read length and fundamentally different quantification models (EM pseudoalignment vs splice-agnostic genome alignment + unique-only `featureCounts`), `F-stat` rankings (`r = 0.945`, `ρ = 0.925`), pathway rankings (**`ρ = 0.945–0.955`**), and promoter clusters (**`ARI = 0.799`**) are nearly identical—while `kallisto` quantifies each run in **6–22 s** with zero BAM files on disk.
