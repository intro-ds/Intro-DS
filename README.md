# Introduction to Data Science — Group 13

## Project Overview

This project is developed for the Introduction to Data Science course. It collects and processes arXiv research papers, extracts structured information from their LaTeX sources, and matches the extracted bibliography entries to crawled reference metadata, following the official project statement.

- **Milestone 1 — Crawling:** discover every version of each assigned paper, download `.tex`/`.bib`/`.bbl` sources, and crawl paper and reference metadata.
- **Milestone 2 — Parsing:** build a per-version hierarchy of sentences, block formulas and figures, standardize the content, convert bibliographies to BibTeX, and deduplicate across versions.
- **Milestone 3 — Matching:** match each BibTeX entry to its reference with a learning-to-rank model evaluated by MRR@5, and publish six Parquet tables to Hugging Face.

## Team Members

| Student ID | Name                 |
|------------|----------------------|
| 24127390   | Nguyen Huu Ngoc Hung |
| 24127456   | Luong Hoang Nam      |
| 24127101   | Thach Cao Phong      |
| 24127559   | Nguyen Thanh Toan    |
| 24127590   | Doan The Viet        |

## Project Structure

```text
Intro-DS/
├── config/                 # Assigned arXiv ID ranges (aXirPaperID)
├── data/                   # Not committed (see .gitignore)
│   ├── raw/                # Crawler output: sources, manifests, Semantic Scholar JSON
│   ├── interim/            # Matching labels, split and metrics (data/interim/matching/)
│   └── processed/          # Parquet tables, manifests, benchmarks, Hugging Face folder
├── docs/                   # Technical documentation
├── notebooks/              # Jupyter Book chapters (intro, Milestone 1, Milestone 2)
├── src/
│   ├── crawling/           # arXiv crawling and table building
│   ├── latexParser/        # LaTeX parsing, BibTeX extraction and deduplication
│   ├── matching/           # Labeling, features, ranker, Hugging Face export
│   ├── preprocessing/      # Data preprocessing
│   ├── utils/              # Benchmark, table loader, report statistics
│   └── requirements.txt    # Dependencies to reproduce the environment
├── tests/                  # Automated tests (pytest)
├── .github/workflows/      # GitHub Pages deployment of the Jupyter Book
├── _config.yml
├── _toc.yml
├── requirements.txt
└── README.md
```

## Setup

Python **3.11** is required (same version as the CI workflow).

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r src/requirements.txt
```

`src/requirements.txt` and the root `requirements.txt` list the same packages (the root file is used by the CI workflow). Keep them identical when adding a package.

Run the automated tests:

```bash
pytest
```

## Usage

Run every command from the repository root. Each member can restrict a command to their own ID range with `--student-id` (see `config/aXirPaperID`); without it, all members' ranges are used.

### Milestone 1 — Data crawling

The crawler reads the assigned ID ranges from `config/aXirPaperID`, resumes from existing checkpoints, and writes raw outputs and per-stage manifests under `data/raw/`.

```bash
# Discover versions for assigned papers (reuses available history files)
python -m src.crawling.source_and_references --discover

# Fetch metadata for all discovered versions into one JSONL corpus
python -m src.crawling.source_and_references --metadata

# Download every version's source, keeping .tex, .bib and .bbl files
python -m src.crawling.source_and_references --source

# Query Semantic Scholar once per assigned paper
python -m src.crawling.source_and_references --semantic-scholar

# Build the Milestone 1 Parquet tables after crawling
python -m src.crawling.build_tables
```

Run all four stages together. Semantic Scholar runs in a background thread while the arXiv stages run. For a small smoke run, add `--limit 20`:

```bash
python -m src.crawling.source_and_references --discover --metadata --source --semantic-scholar --limit 20
```

For one member's range:

```bash
python -m src.crawling.source_and_references --discover --metadata --source --semantic-scholar --student-id 24127590
python -m src.crawling.build_tables --student-id 24127590
python -m src.utils.generate_report_stats --student-id 24127590 \
    --output-json data/processed/crawl_stats.json --problems-csv data/raw/problem_versions.csv
```

How the crawler works:

- **Version discovery:** the arXiv API `id_list` query is sent for 100 base IDs per request, and versions `v1..vN` are derived from the latest version suffix. IDs the API does not return fall back to parsing the `https://arxiv.org/abs/<id>` submission history. HTTP 404 is recorded as `not_found`.
- **Source download:** each version is fetched from `https://export.arxiv.org/src/<id>v<n>`. Only `.tex`, `.bib` and `.bbl` files are extracted (figures and other files are dropped). Single-file submissions, gzipped or plain, are stored as `main.tex`. A version is `success` when at least one `.tex` or `.bib` file is extracted. Other outcomes are kept as empty records: `no_source` (HTTP 404), `non_archive`, `no_tex_or_bib`. `error` is retried on the next run.
- **Rate limiting and retry:** requests are paced at 3.1 s, with up to 5 attempts, exponential back-off and `Retry-After` support on HTTP 429/5xx. Retry and wait time counts toward the runtime.
- **Semantic Scholar:** the paginated references endpoint is used. The request interval is 3.1 s, or 1.1 s when the `S2_API_KEY` environment variable is set. Request a key with the [Semantic Scholar API key form](https://www.semanticscholar.org/product/api#api-key-form) and never commit it:

  ```powershell
  $env:S2_API_KEY = "your-api-key"
  ```

  ```bash
  export S2_API_KEY="your-api-key"
  ```

  Run only one crawler instance at a time per network/IP to avoid rate limits.

Outputs:

- Sources: `data/raw/sources/<arxiv_id>/v<version>/`.
- Manifests (latest row per key is the current status): `arxiv_discovery_status_all.csv`, `arxiv_metadata_manifest.csv`, `source_download_manifest.csv`, `semantic_scholar_manifest.csv`.
- Semantic Scholar responses, including references without an arXiv ID: `data/raw/semantic_scholar/<arxiv_id>.json`.
- Metadata for all versions: `data/raw/arxiv_metadata_all_assignments.jsonl`. Existing per-member files `arxiv_history_*.jsonl` and `arxiv_metadata_*_all_versions.jsonl` anywhere under `data/raw/` are reused as checkpoints.
- Tables: `data/processed/papers.parquet`, `data/processed/references.parquet` (only references with an arXiv ID) and `data/processed/crawl_manifest.csv` (one row per paper version).

To build the tables from several members' metadata files, repeat `--metadata`:

```powershell
python -m src.crawling.build_tables `
  --metadata data\raw\Hung\arxiv_metadata_2603_all_versions.jsonl `
  --metadata data\raw\Nam\arxiv_metadata_2602_all_versions.jsonl
```

### Milestone 2 — Hierarchical parsing and standardization

The parser reads the sources in `data/raw/sources/<arxiv_id>/v<version>/`. For each version it finds the root file (the one with `\documentclass`), follows `\input`/`\include` transitively, builds the hierarchy, normalizes the content, and deduplicates elements and BibTeX entries across versions.

Main modules in `src/latexParser/`:

| Module | Role |
|---|---|
| `file_resolver.py` | `LatexFileResolver`: root detection, multi-file gathering, reports `missing_files` |
| `structure_extractor.py` | `PublicationHierarchyBuilder`: hierarchy, sentence splitting, cleanup, math normalization, element deduplication |
| `standardizer.py` | LaTeX cleanup helpers and `\bibitem` / `.bib` to BibTeX conversion |
| `bibtex_extractor.py` | Collects raw entries per version: `\bibitem`, then `.bib`, then `.bbl` as a fallback |
| `bibtex_dedup.py` | `dedup_bibtex` merges duplicate entries across versions, `rewrite_cites` renames dropped `\cite{}` keys |
| `run.py` | Two-pass runner that writes the tables and `parse_manifest.csv` |

Element kinds stored in `elements`: `document`, `heading`, `sentence`, `block_formula`, `figure`, `itemize`, `item`.

```bash
# Smoke test on the first 20 available papers
python -m src.latexParser.run --limit 20

# Parse one member's range (resumes automatically from parse_manifest.csv)
python -m src.latexParser.run --student-id 24127101

# Polling mode: run alongside the crawler as new papers finish downloading
python -m src.latexParser.run --poll
```

Outputs in `data/processed/`: `elements.parquet`, `hierarchy.parquet`, `bibtex.parquet` and `parse_manifest.csv` (status `parsed`, `empty` or `failed` per version, plus `bibtex_raw_count` and element counts). Intermediate `*.jsonl` files are written first and exported to Parquet at the end (use `--no-parquet` to skip the export).

### Milestone 3 — Reference matching

Requires `data/processed/{papers,references,elements,hierarchy,bibtex}.parquet` for your ID range. Replace `<student_id>` with your own ID (see `config/aXirPaperID`) and `<user>/<dataset>` with your Hugging Face repository.

```bash
# 1. Select publications for manual labeling
python -m src.matching.select_publications --student-id <student_id> --num 7

# 2. Generate labeling sheets (top-3 suggestions per entry) in data/processed/labels/sheets/
python -m src.matching.label_sheets

# 3. Fill the column groundtruth_arxiv_id in each sheet, then validate and collect
python -m src.matching.label_sheets --collect --members 1

# 4. Label a random sample (>= 10 %) of the remaining publications automatically
python -m src.matching.auto_labeler --student-id <student_id> --fraction 0.10

# 5. Split publications into train / valid / test
python -m src.matching.split_data --members 1 --seed 42

# 6. Train the ranker, evaluate MRR@5 and write predictions.parquet
python -m src.matching.train_ranker

# 7. Build, upload and verify the Hugging Face dataset
python -m src.matching.export_hf_dataset --student-id <student_id> --repo-id <user>/<dataset>
python -m src.matching.upload_hf --repo-id <user>/<dataset>
python -m src.matching.verify_hf_dataset --repo-id <user>/<dataset>
```

Uploading needs a Hugging Face write token: set the `HF_TOKEN` environment variable or run `hf auth login`. The submission needs a public dataset.

#### Labels

Labels are stored in `data/interim/matching/` as `labels_manual.csv` and `labels_auto.csv` (not committed). Each row labels one BibTeX entry of one publication.

| Column | Meaning |
|---|---|
| `arxiv_id` | Publication the entry belongs to |
| `citation_key` | BibTeX entry key |
| `groundtruth_arxiv_id` | arXiv ID of the true reference; empty when no crawled reference matches |
| `source` | `manual` or `auto` |
| `score`, `method` | (`labels_auto.csv` only) matcher score and rule that produced the label |

- **Manual labels:** edit the sheets generated by `label_sheets`. In `groundtruth_arxiv_id` write `1`, `2` or `3` (accept suggestion `cand_k`), a reference arXiv ID, `NONE` (no matching reference), or leave it blank (not labeled yet). `--collect` validates the values and checks the minimum quantities (publications and entries per member).
- **Automatic labels:** `auto_labeler.py` applies two rules in order. (1) The entry's `url`, `doi`, `journal` or `title` mentions the arXiv ID of a reference. (2) The weighted similarity 0.7 × title + 0.2 × author last names + 0.1 × year of the best reference is at least 0.80 and beats the runner-up by at least 0.05. Every entry of a selected publication is labeled.
- **Split:** `split_data.py` puts `k` manual and `k` automatic publications into each of valid and test (`k` = `--members`) and the rest into train.

#### Features and model

The task is framed as **learning to rank**: for each BibTeX entry, the candidates are all arXiv-keyed references of the same publication, and a LightGBM `LGBMRanker` (LambdaRank) orders them. Each entry is a query group. Training uses entries with a true reference, the positive pair, 30 hard negatives (highest TF-IDF similarity) and 10 random negatives. Early stopping uses the validation publications. The top-5 scores per entry form `cand_1`..`cand_5`.

| Feature | Idea |
|---|---|
| `title_jaccard` | Token overlap of normalized titles |
| `title_char_tfidf_cosine` | Character 3-5-gram TF-IDF cosine, robust to typos and LaTeX residue; also selects hard negatives |
| `title_fuzz_ratio` | Edit-based similarity of whole titles (rapidfuzz) |
| `title_fuzz_token_set` | Token-set ratio, robust to truncated titles or extra words |
| `title_len_diff`, `title_len_ratio` | Detects titles that are cut or padded |
| `first_author_last_name_match` | First author's last name agrees |
| `author_last_names_jaccard` | Overlap of all author last names |
| `year_diff`, `year_exact_match` | Publication year proximity (missing year stays unknown) |
| `doi_match` | The entry's DOI encodes the reference's arXiv ID (`10.48550/arXiv.<id>`) |
| `arxiv_id_match` | The reference's arXiv ID appears in the entry's text fields |
| `*_rank`, `*_diff_from_best` | For Jaccard, TF-IDF and token-set: rank of a reference within its entry and gap to the best one, so the model compares candidates instead of reading raw scores |

`doi_match` and `arxiv_id_match` mirror the first rule of the automatic labeler, so the automatic labels can be optimistic for them. The ablation `python -m src.matching.train_ranker --drop-leaky` removes both features and writes `metrics_drop_leaky.json` without touching the submitted predictions.

#### Evaluation and outputs

The metric is **MRR@5**: the reciprocal rank of the true reference among the top-5 candidates, 0 when it is missing. `metrics.json` reports `mrr5` (every labeled entry counts, entries without a true reference score 0) and `mrr5_positive_only`, plus Hit@1 and Hit@5, for the valid and test partitions, split by manual and automatic publications, and compared with a TF-IDF title-similarity baseline.

`data/processed/predictions.parquet` has one row per BibTeX entry of every split publication: `arxiv_id`, `partition` (`train`, `valid`, `test`), `citation_key`, `groundtruth_arxiv_id` and `cand_1`..`cand_5`.

#### Auxiliary corpus analysis

`src.matching.run_auto_label` (with `auto_matcher.py`) labels every Semantic Scholar reference against the local `papers` corpus, keyed by `reference_index`, and writes coverage and manual-evaluation reports under `data/processed/labels/auto/`. It is a corpus-coverage analysis and is **not** used for the Milestone 3 labels above.

```bash
python -m src.matching.run_auto_label
```

Manual files for its evaluation go in `data/processed/labels/manual/` with columns `arxiv_id`, `reference_index`, `label` (`matched` or `no_match`) and `matched_arxiv_id`.

### Benchmark

Wall time, peak and average RAM, disk and output size of any stage can be measured with `src/utils/benchmark.py`. Each run appends one row to `data/processed/benchmarks.csv`. Final benchmarks run on a CPU-only Google Colab instance, split into several sessions when the 12-hour limit is exceeded. Keep one row per session and aggregate afterwards:

```bash
# Milestone 1 session (n-items = papers processed in this session)
python -m src.utils.benchmark --label m1_crawl_s1 --n-items <papers> --output-dir data/raw -- \
    python -m src.crawling.source_and_references --discover --metadata --source --semantic-scholar

# Milestone 2 session
python -m src.utils.benchmark --label m2_parser_s1 --n-items <papers> --output-dir data/processed -- \
    python -m src.latexParser.run --student-id <student_id>

# Aggregate all sessions of a stage
python -m src.utils.benchmark_aggregate --prefix m1_crawl
python -m src.utils.benchmark_aggregate --prefix m2_parser
```

On Colab, clone the repository, run `pip install -r src/requirements.txt`, and keep `data/` on Google Drive so progress survives a session reset.

## Jupyter Book Report

The report for Milestones 1 and 2 is a Jupyter Book built from `notebooks/` (`_toc.yml`, `_config.yml`) and deployed to GitHub Pages by `.github/workflows/deploy-book.yml` on every push to `main`.

```bash
jupyter-book build .
```

The build does not execute notebooks (`execute_notebooks: off`) because the data is not in the repository. The notebooks are executed on a machine that has the data and committed with their outputs. To regenerate one:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_milestone1_crawling.ipynb
```

## Data and Reproducibility

`config/aXirPaperID` records the arXiv ID range assigned to each member. Raw and processed data are not committed (see `.gitignore`); crawl, parse and match them with the commands above. Seeds are fixed (`--seed 42`) for labeling, splitting and training.

## Project Deliverables

- Jupyter Book covering Milestones 1 and 2: `<GitHub Pages URL>`
- GitHub repository with the pipeline source code and documentation: this repository.
- Hugging Face datasets, one per member for their ID range: `<links>`
- Final project poster (single-page portrait A2 PPTX).