# Introduction to Data Science — Group 13

## Project Overview

This project is developed for the Introduction to Data Science course. It focuses on collecting and processing arXiv research papers, extracting structured information from LaTeX sources, and performing reference matching according to the official project statement.

## Team Members

| Student ID | Name                 |
|------------|----------------      |
| 24127390   | Nguyen Huu Ngoc Hung |
| 24127456   | Luong Hoang Nam      |
| 24127101   | Thach Cao Phong      |
| 24127559   | Nguyen Thanh Toan    |
| 24127590   | Doan The Viet        |

## Project Structure

Intro-DS/
├── config/              # Shared configuration
├── data/
│   ├── raw/             # Original collected data
│   ├── interim/         # Intermediate data
│   └── processed/       # Cleaned and processed data
├── docs/                # Technical documentation
├── notebooks/           # Jupyter notebooks for milestones
├── src/
│   ├── crawling/        # arXiv paper crawling
│   ├── latexParser/     # LaTeX parsing
│   ├── matching/        # Reference matching
│   ├── preprocessing/   # Data preprocessing
│   └── utils/           # Shared utilities
├── tests/               # Automated tests
├── _config.yml
├── _toc.yml
├── .gitignore
├── README.md
└── requirements.txt
## Setup
Python **3.11** is required (same version as the CI workflow).
Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

The source/reference crawler reads the assigned ID ranges from
`config/aXirPaperID`. It resumes from existing checkpoints and writes raw outputs
and per-paper/per-version manifests under `data/raw`:

```bash
# Discover versions for assigned papers (reuses available history files)
python -m src.crawling.source_and_references --discover

# Fetch metadata for all discovered versions into one JSONL corpus
python -m src.crawling.source_and_references --metadata

# Download every version's source, retaining only .tex and .bib files
python -m src.crawling.source_and_references --source

# Query Semantic Scholar once per assigned paper
python -m src.crawling.source_and_references --semantic-scholar

# Build the Milestone 1 Parquet tables after crawling
python -m src.crawling.build_tables
```

Run all four stages together to discover missing version histories, fetch
metadata, download sources, and crawl references. Semantic Scholar runs in a
background thread while the arXiv stages run. For a small smoke run, add
`--limit 20`:

```bash
python -m src.crawling.source_and_references --discover --metadata --source --semantic-scholar --limit 20
```

Each member crawls only their own range with `--student-id` (see `config/aXirPaperID`).
Existing `arxiv_history_*.jsonl` and `arxiv_metadata_*_all_versions.jsonl` files are
reused if copied anywhere under `data/raw/`:

```bash
python -m src.crawling.source_and_references --discover --metadata --source --semantic-scholar --student-id 24127590
python -m src.crawling.build_tables --student-id 24127590
python -m src.utils.generate_report_stats --student-id 24127590 \
    --output-json data/processed/crawl_stats.json --problems-csv data/raw/problem_versions.csv
```

Versions recorded as `non_archive` or `error` are retried automatically when the
`--source` stage is run again. Single-file `.tex` submissions are stored as `main.tex`.

By default, arXiv and Semantic Scholar requests are paced at 3.1 seconds per
request. To request a Semantic Scholar API key, use the
[Semantic Scholar API key form](https://www.semanticscholar.org/product/api#api-key-form).
Set the key in the environment before running the crawler; with `S2_API_KEY`
set, Semantic Scholar requests use a 1.1-second interval:

```powershell
$env:S2_API_KEY = "your-api-key"
```

```bash
export S2_API_KEY="your-api-key"
```

Do not commit the key. Semantic Scholar can take many hours for all assigned
IDs. Run only one crawler instance at a time per shared network/IP to avoid
exceeding provider rate limits.

Source files are stored under `data/raw/sources/<arxiv_id>/v<version>/`.
`source_download_manifest.csv` distinguishes compressed archive size from the
uncompressed source size before and after filtering. Full Semantic Scholar
responses, including references without an arXiv ID, are stored in
`data/raw/semantic_scholar/<arxiv_id>.json`; the corresponding manifest records
request status and reference counts. Non-successful requests remain visible in
the manifests and can be retried by running the same command again. arXiv
metadata for all assigned versions is consolidated in
`arxiv_metadata_all_assignments.jsonl`; pre-existing per-range metadata is
reused as a checkpoint and copied into the consolidated file without duplicate
IDs. Metadata query status is recorded in `arxiv_metadata_manifest.csv`.
Semantic Scholar references use the paginated references endpoint so papers
with more than one page are not silently truncated. The builder writes
`data/processed/papers.parquet` and `data/processed/references.parquet` using
the Milestone 1 schemas; the references table includes only records with an
arXiv identifier, while all returned records remain in the raw JSON files. It
also consolidates the per-stage logs into `data/processed/crawl_manifest.csv`
for notebook coverage analysis.

Run the automatic reference matcher over every paper ID in
`config/aXirPaperID`. It writes one CSV per assigned ID, plus pool coverage and
manual-label evaluation reports:
This is a corpus-coverage analysis keyed by `reference_index`; it is not used for the
Milestone 3 labels, which come from `src.matching.auto_labeler` (keyed by `citation_key`).

```bash
python -m src.matching.run_auto_label
```

By default, per-paper output and reports are written under
`data/processed/labels/auto/<YYMM>/<paper-number>.csv`. For evaluation, place
manual CSV files in
`data/processed/labels/manual` or pass a CSV/directory with `--manual-labels`.
Manual files use the columns `arxiv_id`, `reference_index`, `label`, and
`matched_arxiv_id`; labels are `matched` or `no_match`, and matched rows must
identify the correct `matched_arxiv_id`. When no manual labels are available,
the evaluation report marks precision and recall as unavailable.
If an assigned paper has no Semantic Scholar JSON yet, its CSV contains only
the header; `coverage_report.csv` marks it as `missing_references`. This is
distinct from `no_match`, which is only assigned to an actual reference entry
that did not match a candidate.

To build the candidate table from more than one member's metadata corpus, pass
each JSONL input with a repeated `--metadata` option. For example:

```powershell
python -m src.crawling.build_tables `
  --metadata data\raw\Hung\arxiv_metadata_2603_all_versions.jsonl `
  --metadata data\raw\Nam\arxiv_metadata_2602_all_versions.jsonl
```

The matcher also reads DOI metadata from available member-level
`arxiv_metadata_*_all_versions.jsonl` files when matching against the default
candidate table.

## Data and Reproducibility

The shared configuration records the arXiv ID ranges assigned to each group member. Large generated datasets should be stored separately when necessary. Data processing and output formats will be documented as the pipeline is finalized.

## Project Deliverables

- Jupyter Book covering Milestones 1 and 2, with subsequent updates as required.
- GitHub repository containing the pipeline source code and documentation.
- Individual Hugging Face datasets for each member's assigned ID range.
- Final project poster.

### Milestone 2 — Hierarchical LaTeX & BibTeX Parser

Run the incremental two-pass parser (`src/latexParser/run.py`) to resolve multi-file `\input`/`\include` compilation paths, extract and deduplicate BibTeX entries across versions, rewrite renamed `\cite{}` keys, construct the per-version element hierarchy, and export `data/processed/elements.parquet`, `data/processed/hierarchy.parquet`, and `data/processed/bibtex.parquet`:

```bash
# Smoke test on the first 20 available papers
python -m src.latexParser.run --limit 20

# Parse an assigned student range with automatic resume from parse_manifest.csv
python -m src.latexParser.run --student-id 24127101

# Run in polling mode alongside the crawler as new papers finish downloading
python -m src.latexParser.run --poll

# Measure end-to-end runtime, RAM, and disk usage for Milestone 2
python -m src.utils.benchmark --label m2_parser --output-dir data/processed --n-items 5000 -- \
    python -m src.latexParser.run --student-id 24127101

```

### Milestone 3 — Reference matching

Requires `data/processed/{papers,references,elements,hierarchy,bibtex}.parquet` for your ID range.
Replace `<student_id>` with your own ID (see `config/aXirPaperID`).

```bash
python -m src.matching.select_publications --student-id <student_id> --num 7
python -m src.matching.label_sheets            # writes sheets to data/processed/labels/sheets/
# fill the column groundtruth_arxiv_id: 1/2/3 (candidate rank), an arXiv ID, or NONE
python -m src.matching.label_sheets --collect --members 1
python -m src.matching.auto_labeler --student-id <student_id> --fraction 0.10
python -m src.matching.split_data --members 1 --seed 42
python -m src.matching.train_ranker
python -m src.matching.export_hf_dataset --student-id <student_id> --repo-id <user>/<dataset>
python -m src.matching.upload_hf --repo-id <user>/<dataset>
python -m src.matching.verify_hf_dataset --repo-id <user>/<dataset>
```

Label format: `data/interim/matching/labels_{manual,auto}.csv` with columns
`arxiv_id, citation_key, groundtruth_arxiv_id, source` (empty ground truth = no true reference).
