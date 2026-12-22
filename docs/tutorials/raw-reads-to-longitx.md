# From Raw Sequencing Reads to `longitx`

This tutorial walks through going from raw FASTQ (or NCBI SRA) files through **kallisto** or **Salmon** quantification and straight into `longitx`—with zero R dependencies (`tximport`-equivalent `lengthScaledTPM` aggregation runs natively in pure Python).

```mermaid
flowchart LR
    A["Reference cDNA FASTA<br/>(Ensembl / GENCODE)"] --> B["Build index<br/>(kallisto / Salmon)"]
    A --> C["Parse FASTA headers<br/>tx2gene.tsv + gene_info.tsv"]
    D["Raw FASTQ / SRA"] --> E["Quantify per sample<br/>abundance.tsv / quant.sf"]
    B --> E
    E --> F["longitx init --from-dir"]
    C --> G["longitx check &amp; run"]
    F --> G
```

## 1. Prepare a Reference Transcriptome & Annotation Tables

Download your organism's cDNA FASTA (example: *S. cerevisiae* Ensembl R64-1-1; substitute human/mouse GENCODE or any organism's Ensembl cDNA FASTA):

```bash
mkdir -p ref quant
curl -fsSL \
  https://ftp.ensembl.org/pub/release-112/fasta/saccharomyces_cerevisiae/cdna/Saccharomyces_cerevisiae.R64-1-1.cdna.all.fa.gz \
  -o ref/cdna.fa.gz
```

Build the index with either **kallisto** or **Salmon**:

=== "kallisto"

    ```bash
    kallisto index -i ref/transcriptome.idx ref/cdna.fa.gz
    ```

=== "Salmon"

    ```bash
    salmon index -t ref/cdna.fa.gz -i ref/salmon_index -p 8
    ```

Extract `tx2gene.tsv` (for aggregating transcripts to genes) and `gene_info.tsv` (for readable gene symbols and biotypes in reports and automatic GMT mapping) in one command:

=== "From Ensembl / GENCODE cDNA FASTA"

    ```bash
    longitx tx2gene --fasta ref/cdna.fa.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv
    ```

=== "From Ensembl / GENCODE / NCBI GTF"

    ```bash
    longitx tx2gene --gtf ref/genes.gtf.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv
    ```

=== "From GFF3 (`funannotate2` / NCBI / Ensembl)"

    ```bash
    longitx tx2gene --gff3 ref/genes.gff3.gz -o ref/tx2gene.tsv --gene-info ref/gene_info.tsv \
      --gmt-out ref/gmt_sets/
    ```

    Automatically handles `funannotate2` nested `Note=key:value` (`CAZy:`, `MEROPS:`, `BUSCO:`, `COG:`, ...), `Dbxref=` (`PFAM:`, `InterPro:`, `UniProtKB/Swiss-Prot:`, ...), `Ontology_term=`, `EC_number=`, NCBI `locus_tag=`/`gene_synonym=`, and Ensembl `gene:`/`transcript:` prefixes. Pass `--extra-attrs ...` for any additional custom fields.

    If you have a non-model **genome FASTA + GFF3** without a prebuilt cDNA FASTA, extract transcript sequences first with `gffread`:

    ```bash
    gffread -w ref/transcripts.fa -g ref/genome.fa ref/genes.gff3
    ```

    Then build the kallisto/Salmon index from `ref/transcripts.fa` and pass `--gff3 ref/genes.gff3` to `longitx tx2gene`.

Add `--strip-version` if your transcript/gene IDs differ by version suffix (e.g., `ENST00001.1` vs `ENST00001`).

## 2. Download Raw Reads (Optional: NCBI SRA)

If pulling public data from SRA (e.g. `SRR535782`), NCBI's SRA Open Data mirror on AWS S3 or `prefetch` + `fasterq-dump` works reliably:

```bash
# Direct resumable download from AWS S3 + conversion to FASTQ
mkdir -p tmp_fastq
curl -fsSL -C - \
  https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR535782/SRR535782 \
  -o tmp_fastq/SRR535782.sra
fasterq-dump --threads 8 --outdir tmp_fastq tmp_fastq/SRR535782.sra
rm tmp_fastq/SRR535782.sra
```

## 3. Quantify Every Sample

Quantify each sample into its own subdirectory `quant/<SAMPLE_ID>/`.

=== "kallisto (Paired-end)"

    ```bash
    kallisto quant \
      -i ref/transcriptome.idx \
      -o quant/S1 \
      -t 8 \
      reads/S1_R1.fastq.gz reads/S1_R2.fastq.gz
    ```

=== "kallisto (Single-end)"

    ```bash
    # Single-end mode requires estimated fragment length (-l) and SD (-s)
    kallisto quant \
      -i ref/transcriptome.idx \
      -o quant/S1 \
      --single -l 180 -s 30 \
      -t 8 \
      tmp_fastq/SRR535782.fastq
    ```

=== "Salmon (Paired-end)"

    ```bash
    salmon quant \
      -i ref/salmon_index \
      -l A \
      -1 reads/S1_R1.fastq.gz -2 reads/S1_R2.fastq.gz \
      -p 8 --validateMappings \
      -o quant/S1
    ```

=== "Salmon (Single-end)"

    ```bash
    salmon quant \
      -i ref/salmon_index \
      -l A \
      -r tmp_fastq/SRR535782.fastq \
      -p 8 --validateMappings \
      -o quant/S1
    ```

Each directory now contains `abundance.tsv` (kallisto) or `quant.sf` (Salmon). You can delete the raw FASTQ files immediately after verifying the output file exists.

!!! tip "Library Strandedness"
    Salmon detects strandedness automatically with `-l A`. For **kallisto** with strand-specific libraries, pass `--rf-stranded` (most dUTP/Illumina reverse-stranded kits) or `--fr-stranded` (forward-stranded kits) to avoid antisense quantification drop-out.

!!! note "Already running `nf-core/rnaseq`?"
    Skip Step 3 and pass `--matrix results/star_salmon/salmon.merged.gene_tpm.tsv` (or `salmon.merged.gene_counts_length_scaled.tsv`) directly to `longitx init --from-matrix` and `longitx run`.

## 4. Scaffold Metadata & Validate with `longitx`

```bash
# Automatically discover every quant.sf / abundance.tsv under quant/
longitx init --from-dir quant/ -o samples.csv --with-config
```

Edit `samples.csv` to fill in your `subject_id`, `group`, `time`, and any optional covariate columns (numeric or categorical):

```csv
sample_id,quant_file,subject_id,group,time,batch
S1,quant/S1/abundance.tsv,subj_1,ctrl,0,B1
S2,quant/S2/abundance.tsv,subj_1,ctrl,6,B1
...
```

Validate before fitting:

```bash
longitx check --samples samples.csv --covariates batch
```

## 5. Run the End-to-End Analysis

You can run directly with flags or save everything in `longitx.toml`:

```bash
# Optional: materialize a reusable .h5ad first
longitx prepare \
  --samples samples.csv \
  --tx2gene ref/tx2gene.tsv \
  --gene-info ref/gene_info.tsv \
  --normalize median_of_ratios \
  -o dataset.h5ad

# Full analysis: fit -> DTW shape decomposition -> pathways -> bundle + HTML report
longitx run \
  --samples samples.csv \
  --tx2gene ref/tx2gene.tsv \
  --gene-info ref/gene_info.tsv \
  --normalize median_of_ratios \
  --df auto \
  --weights voom \
  --eval-domain overlap \
  --gmt pathways.gmt \
  --scale linear \
  -o results/
```

How `longitx` handles your quant files under the hood:

1. **Exact `lengthScaledTPM` aggregation (zero R):** computes abundance-weighted average effective transcript length across samples and rescales to each library's mapped count total (`NumReads` / `est_counts`), matching R's `tximport(..., countsFromAbundance="lengthScaledTPM")`. True length-normalized gene TPM is also preserved automatically in `.layers["tpm"]` alongside `.var["ltx_gene_length"]` and `.var["ltx_tpm_scale"]` so cross-gene promoter ranking and `scale="linear"` plots remain de-biased for gene length.
2. **Composition normalization (`--normalize median_of_ratios` or `tmm`):** required on count-scale `lengthScaledTPM` inputs to remove sequencing-depth and library-composition bias prior to `log2(x + prior)` (skipping it causes artificial shifts whenever mapped read counts differ across samples).
3. **`voom` precision weights (`--weights voom`):** captures the mean–variance relationship in RNA-seq data so low-abundance genes don't inflate noise variance.

## 6. Explore & Export Results

```bash
# Open results/report.html in any browser (100% offline, interactive SVG explorer)

# Filter top timing-shifted or amplitude-shifted genes in the terminal
longitx table results/ --regime timing --max-q 0.05 --top 15
longitx table results/ --pathways

# Re-run enrichment with a new GMT file without refitting REML
longitx pathways results/ --gmt reactome.gmt --key reactome --update-report

# Export publication-ready figures
longitx plot results/ --kind dynamics -o figs/dynamics.png
longitx plot results/ --kind gene --genes GENE1,GENE2 --scale linear -o figs/
```

See a complete, verified real-data run of this exact workflow in **[Real-World Use Case: GSE41834](gse41834-use-case.md)**.
