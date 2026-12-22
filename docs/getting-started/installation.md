# Installation

`longitx` is a mixed Python + Rust package with zero R dependencies. Building from source takes ~3 seconds after Rust and Python dependencies are installed.

## Requirements

- **Python** `>= 3.10`
- **Rust** (`rustc >= 1.82` and `cargo`) — install via [rustup](https://rustup.rs/)
- Optional: **`pyarrow`** (`longitx[parquet]`) for compact Zstandard-compressed Parquet bundles (otherwise `longitx` falls back cleanly to TSV)
- Optional: **`kallisto`** or **`salmon`** (plus **`sratoolkit`** if downloading raw SRA runs) for quantifying raw FASTQ reads

## Install `longitx`

=== "pixi (recommended)"

    ```bash
    git clone https://github.com/longitx/longitx.git
    cd longitx

    pixi install
    pixi run build
    ```

=== "uv"

    ```bash
    git clone https://github.com/longitx/longitx.git
    cd longitx

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python maturin numpy scipy pandas anndata matplotlib pyarrow pytest
    VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release
    ```

=== "pip"

    ```bash
    git clone https://github.com/longitx/longitx.git
    cd longitx

    python3 -m venv .venv
    source .venv/bin/activate
    pip install maturin numpy scipy pandas anndata matplotlib pyarrow
    maturin develop --release
    ```

## Optional Extras

| Extra | Purpose | Install |
| :--- | :--- | :--- |
| `parquet` | Compact Zstd Parquet output bundles | `pip install ".[parquet]"` |
| `docs` | Build/preview this MkDocs Material site locally | `pip install ".[docs]"` |
| `dev` | Test suite & reference parity checks (`statsmodels`, `scikit-learn`, `pytest`) | `pip install ".[dev]"` |

## Verify the Installation

```bash
.venv/bin/longitx --version
.venv/bin/longitx --help
```

You should see all 11 subcommands (`init`, `check`, `prepare`, `run`, `pathways`, `report`, `plot`, `table`, `tx2gene`, `cluster`, `demo`).

To verify the Rust core and Python test suite:

```bash
cargo test -p longitx-core
.venv/bin/pytest -m "not slow" -v
```

## Installing Read Quantifiers (Optional)

For going from raw FASTQ reads directly into `longitx` (see [Raw Reads to longitx](../tutorials/raw-reads-to-longitx.md)):

=== "macOS (Homebrew)"

    ```bash
    brew install kallisto sratoolkit
    ```

=== "Conda / Mamba"

    ```bash
    mamba install -c bioconda kallisto salmon sra-tools
    ```

## Building These Docs Locally

=== "pixi"

    ```bash
    pixi run docs-serve     # Live preview at http://127.0.0.1:8000
    pixi run docs-build     # Exact strict build used by GitHub Pages CI
    ```

=== "pip"

    ```bash
    pip install ".[docs]"
    mkdocs serve            # Live preview at http://127.0.0.1:8000
    mkdocs build --strict   # Exact command used by GitHub Pages CI
    ```
