# Real-World Use Case: GSE41834 (*S. cerevisiae* Fermentation)

This worked example walks through the **actual, end-to-end CLI run** on public dataset **GSE41834 (`SRP014755`)**—industrial bioethanol fermentation comparing two *S. cerevisiae* PE-2 time courses:

- **`typical`**: 6 samples (`TF1`–`TF6`) at **1, 4, 7, 10, 12, 15 h**
- **`flocculate`**: 7 samples (`FL1`–`FL7`) at **3, 6, 9, 12, 15, 18, 21 h**

This dataset is a great stress test because it is **unreplicated (`1 v 1`)** AND **asynchronous** (`typical` stops at 15 h while `flocculate` continues to 21 h)—showing how `longitx`'s honesty flags, extrapolation shading, DTW timing-vs-amplitude separation, and pathway enrichment work in practice.

## 1. Quantify Raw Reads with `kallisto`

All 13 Illumina GA II single-end runs (36 bp reads, 18.6M–30.1M reads/sample) were quantified with `kallisto 0.52.0` against the Ensembl R64-1-1 *S. cerevisiae* cDNA transcriptome (39.4%–69.8% pseudoaligned, ~18 s/sample):

```bash
kallisto index -i yeast_r64.idx Saccharomyces_cerevisiae.R64-1-1.cdna.all.fa.gz
kallisto quant -i yeast_r64.idx -o quant/TF1 --single -l 180 -s 30 -t 8 SRR535782.fastq
# ... repeated for all 13 runs -> quant/{TF1..TF6,FL1..FL7}/abundance.tsv
```

From the same Ensembl FASTA headers, generate `tx2gene.tsv` (6,612 transcripts → genes) and `gene_info.tsv` (`gene_id`, `symbol`, `biotype`), plus a symbol-keyed GMT file (`yeast_pathways.gmt`) with 8 curated yeast fermentation/stress pathway sets.

!!! note "Where do the demo pathway sets come from?"
    `longitx` is organism-agnostic and does not bundle biological pathway databases. For this walkthrough, `yeast_pathways.gmt` was built from Ensembl R64-1-1 `gene_symbol` prefixes (`FLO*`, `HSP*`, `RPL/RPS*`, `ERG*`, glycolytic/fermentation genes, etc.)—keyed by **gene symbol** rather than ORF ID to demonstrate automatic symbol-to-ORF mapping. For your own research, pass any standard GO, KEGG, Reactome, or MSigDB `.gmt` file.

## 2. Scaffold & Preflight Check with `longitx`

```bash
# Automatically discover all 13 abundance.tsv files and generate starter files
longitx init --from-dir quant/ -o samples.csv --with-config longitx.toml --force
```

After filling in `subject_id`, `condition`, and `hour` in `samples.csv`:

```csv
sample_id,quant_file,subject_id,condition,hour
FL1,quant/FL1/abundance.tsv,flocculate_run1,flocculate,3.0
FL2,quant/FL2/abundance.tsv,flocculate_run1,flocculate,6.0
...
TF1,quant/TF1/abundance.tsv,typical_run1,typical,1.0
TF6,quant/TF6/abundance.tsv,typical_run1,typical,15.0
```

Run `longitx check` before fitting:

```bash
longitx check --samples samples.csv --group-col condition --time-col hour
```

**Actual output:**

```text
longitx check: OK
  Samples: 13
  Subjects/group: {'flocculate': 1, 'typical': 1}  ->  mode=exploratory_fixed_effects_eb
  Timepoints: 11 unique | recommended df=3
  Overlap window: [3.0, 15.0] (full: [1.0, 21.0])
  WARNING: Unreplicated 1v1 design: exploratory / hypothesis-generating only.
  WARNING: Asynchronous time ranges: overlap=[3,15] vs full=[1,21] (DTW defaults to overlap window).
```

Notice how `longitx` immediately warns you about both the unreplicated `1 v 1` design and the asynchronous `[3, 15]` vs `[1, 21]` h time window *before* you fit a single gene.

## 3. Prepare & Run the Full Pipeline

First, materialize a validated `.h5ad` (optional—`longitx run` can also read `samples.csv` directly):

```bash
longitx prepare \
  --samples samples.csv \
  --tx2gene tx2gene.tsv \
  --gene-info gene_info.tsv \
  --group-col condition \
  --time-col hour \
  --normalize median_of_ratios \
  -o gse41834.h5ad
```

**Actual output:**

```text
longitx prepare: wrote gse41834.h5ad (13 samples x 6612 genes, normalize=median_of_ratios, obs_cols=['subject_id', 'condition', 'hour', 'ltx_size_factor'])
```

Configure `longitx.toml`:

```toml
[input]
samples = "samples.csv"
tx2gene = "tx2gene.tsv"
gene_info = "gene_info.tsv"
subject_col = "subject_id"
group_col = "condition"
time_col = "hour"
normalize = "median_of_ratios"
prior = 1.0
transform = "log2"

[model]
df = 2
weights = "voom"
eb_trend = true
reference_group = "typical"
eval_domain = "overlap"
amplitude_thresh = 0.25
qval_thresh = 0.05

[pathways]
gmt = "yeast_pathways.gmt"
pathway_method = "competitive"
use_vif = true
max_vif = 15.0

[output]
output = "results"
format = "parquet"
scale = "linear"
max_report_genes = "auto"
```

Execute the pipeline:

```bash
longitx run --config longitx.toml
```

**Actual output:**

```text
longitx: mapped 8/8 pathway(s) via var[symbol]
longitx run: saved parquet bundle to results
  [total] mode=exploratory_fixed_effects_eb regimes={'null': 5944, 'amplitude': 540, 'both': 124, 'timing': 4}
  [total] warnings=['exploratory_unreplicated_1v1_no_random_effect', 'hypothesis_generating_only_no_biological_replicates', 'asynchronous_time_range_extrapolation:overlap=[3,15]_vs_full=[1,21]']
  report: results/report.html
```

!!! note "Interpreting `1 v 1` Exploratory q-Values"
    Because GSE41834 has only one run per condition (`1 v 1`), subject random effects cannot be estimated and q-values serve strictly for **candidate ranking and hypothesis generation**—not population-level statistical inference without biological replicates.

## 4. Inspect Results by Regime & Pathway

```bash
longitx table results --regime timing --top 8
longitx table results --regime amplitude --top 8
longitx table results --regime both --top 8
longitx table results --pathways
```

### Top Pure Timing-Shift Genes (`flocculate` vs `typical`)

| Gene | Symbol | `F-stat` | `q-val` | Amplitude | Phase Lag (h) | Warp Reduction | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `YLR079W` | **`SIC1`** | 14.17 | 0.0152 | 0.20 | **−2.49** | 62% | `timing` |
| `YLR408C` | **`BLS1`** | 8.76 | 0.0375 | 0.25 | **−2.34** | 57% | `timing` |
| `YOR322C` | **`LDB19`** | 7.73 | 0.0470 | 0.23 | **−2.33** | 41% | `timing` |
| `YNL119W` | **`NCS2`** | 7.70 | 0.0472 | 0.24 | **−2.24** | 49% | `timing` |

### Top Pure Amplitude-Shift Genes

| Gene | Symbol | `F-stat` | `q-val` | Amplitude | Phase Lag (h) | Warp Reduction | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `YDR508C` | **`GNP1`** | 67.13 | 0.00057 | 2.65 | **0.00** | 0% | `amplitude` |
| `YGR055W` | **`MUP1`** | 63.75 | 0.00057 | 2.77 | **0.00** | 0% | `amplitude` |
| `YIL169C` | `YIL169C` | 65.61 | 0.00057 | 1.34 | **0.00** | 0% | `amplitude` |
| `YFR055W` | **`IRC7`** | 54.09 | 0.00078 | 2.60 | **0.00** | 0% | `amplitude` |
| `YIL162W` | **`SUC2`** | 51.47 | 0.00078 | 1.59 | **0.00** | 0% | `amplitude` |

### Top Both (`amplitude` + `timing`) Genes

| Gene | Symbol | `F-stat` | `q-val` | Amplitude | Phase Lag (h) | Warp Reduction | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `YOR074C` | **`CDC21`** | 27.41 | 0.0036 | 0.66 | +1.07 | 27% | `both` |
| `YDR465C` | **`RMT2`** | 25.28 | 0.0048 | 0.79 | −2.18 | 39% | `both` |
| `YHR197W` | **`RIX1`** | 24.18 | 0.0053 | 0.78 | −2.18 | 33% | `both` |
| `YER070W` | **`RNR1`** | 18.25 | 0.0090 | 0.74 | +1.28 | 30% | `both` |

### Pathway-Level Enrichment (Competitive + Regularized Residual VIF)

| Pathway | Genes | VIF | Omni `q` | Amp `q` | Phase `q` | Amp ORA (`n`, `q`) | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Glycolysis_Fermentation`** | 56 | 2.84 | **0.0466** | **0.0052** | 0.885 | **15** (0.0023) | **`amplitude`** |
| **`Ergosterol_ERG`** | 20 | 7.61 | 0.523 | 0.232 | 0.885 | **6** (0.0454) | `null` |
| `HeatShock_Stress` | 37 | 4.53 | 0.523 | 0.232 | 0.924 | 3 (1.00) | `null` |
| `AminoAcid_Biosynthesis` | 84 | 6.39 | 0.537 | 0.232 | 0.885 | 7 (1.00) | `null` |
| `Ribosome_RPL_RPS` | 138 | 15.00 | 0.537 | 0.240 | 0.885 | 13 (1.00) | `null` |
| `Flocculation_CellWall` | 67 | 4.49 | 0.537 | 0.418 | 0.885 | 9 (0.604) | `null` |

You can also add a second enrichment method without refitting REML:

```bash
longitx pathways results --gmt yeast_pathways.gmt --key yeast_self --method self_contained --update-report
```

## 5. Publication Figures Generated via `longitx plot`

```bash
longitx plot results --kind dynamics -o dynamics_map.png
longitx plot results --kind gene --genes YLR079W --scale linear -o gene_YLR079W.png
longitx plot results --kind gene --genes YDR508C --scale linear -o gene_YDR508C.png
longitx plot results --kind qc -o qc_variance.png
```

### Dynamics Map (Amplitude Shift vs Phase Lag)

Low-warp pure-amplitude hits stack cleanly along `x = 0`, while true timing-shifted and mixed (`both`) genes separate into negative (earlier in `flocculate`) and positive (later in `flocculate`) wings:

![GSE41834 Dynamics Map](../assets/gse41834/dynamics_map.png)

### Pure Timing Shift: `SIC1` (`YLR079W`) — *Why Extrapolation Shading Matters*

Gray shaded bands mark `[1, 3]` h and `[15, 21]` h where only one condition was sampled. Without shading, the upward spline extrapolation of `typical` past 15 h would look dramatic—inside the shared `[3, 15]` h overlap window, `SIC1` is a clean **−2.49 h phase shift** (62% warp reduction):

![SIC1 linear TPM trajectory with extrapolation shading](../assets/gse41834/gene_YLR079W.png)

### Pure Amplitude Shift: `GNP1` (`YDR508C`)

A strong, sustained magnitude difference (`amp = 2.65`, `phase_lag = 0.00`):

![GNP1 linear TPM trajectory](../assets/gse41834/gene_YDR508C.png)

### Empirical Bayes Variance Moderation QC

![GSE41834 QC Variance Moderation](../assets/gse41834/qc_variance.png)

## 6. Reproducibility Check: GEO RPKM vs End-to-End `kallisto`

Comparing this end-to-end `kallisto` run against the GEO-supplied RPKM matrix across 5,791 shared genes shows strong concordance:

- **`F-stat` Spearman ρ = 0.950**
- **`Amplitude shift` Spearman ρ = 0.940**
- **`Phase lag` Spearman ρ = 0.900**
- **`q ≤ 0.05` overlap:** 607 shared genes (**74.3% Jaccard**) with **0** pure `amplitude → timing` flips.
