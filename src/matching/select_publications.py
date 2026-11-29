"""Publication selection for manual labelling (Milestone 3) and shared data loaders.

Reads the Milestone 2 table data/processed/bibtex.parquet and the Milestone 1 table
data/processed/references.parquet, computes per-publication statistics and picks the
publications that are the best candidates for manual labelling: many BibTeX entries
with a title AND many references that carry an arXiv ID.

Usage:
    python -m src.matching.select_publications --student-id <student_id> --num 7

Outputs (default directory data/interim/matching/):
    publication_stats.csv        statistics of every publication
    manual_publications.txt      selected arXiv IDs, one per line
"""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from tqdm import tqdm

from src.crawling.source_and_references import assigned_base_ids

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_BIBTEX_PATH = PROCESSED_DIR / "bibtex.parquet"
DEFAULT_REFERENCES_PATH = PROCESSED_DIR / "references.parquet"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "interim" / "matching"
MANUAL_PUBLICATIONS_FILE = "manual_publications.txt"
MANUAL_LABELS_FILE = "labels_manual.csv"
CSV_ENCODING = "utf-8-sig"  # BOM so that spreadsheet tools display accents correctly
STATS_FILE = "publication_stats.csv"
STATS_COLUMNS = [
    "arxiv_id",
    "n_bibtex",
    "n_bibtex_with_title",
    "n_arxiv_refs",
    "expected_matchable",
]


# ---------------------------------------------------------------------------
# Shared data loaders (parquet tables of Milestones 1 and 2)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _table(path: str, mtime_ns: int, size: int):
    """Read a parquet table once and index its rows by arxiv_id (cache keyed by file state)."""
    df = pd.read_parquet(path)
    return df, df.groupby("arxiv_id", sort=False).indices


def clear_cache() -> None:
    """Forget cached tables (used by tests that rewrite parquet files)."""
    _table.cache_clear()


def _py(value: Any) -> Any:
    """Convert numpy / pandas values into plain Python (NaN and NA become None)."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value is pd.NA or (isinstance(value, float) and value != value):
        return None
    return value


def _paper_rows(path: Path, arxiv_id: str) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    stat = path.stat()
    df, groups = _table(str(path), stat.st_mtime_ns, stat.st_size)
    idx = groups.get(arxiv_id)
    if idx is None:
        return []
    return [{k: _py(v) for k, v in row.items()} for row in df.iloc[idx].to_dict("records")]


def load_entries(arxiv_id: str, bibtex_path: Path = DEFAULT_BIBTEX_PATH) -> List[Dict[str, Any]]:
    """Load the unified BibTeX entries of one publication from bibtex.parquet."""
    return _paper_rows(bibtex_path, arxiv_id)


def load_references(arxiv_id: str, references_path: Path = DEFAULT_REFERENCES_PATH) -> List[Dict[str, Any]]:
    """Load the crawled references of one publication that carry an arXiv ID.

    Duplicated arXiv IDs are kept once.
    """
    seen: Set[str] = set()
    refs: List[Dict[str, Any]] = []
    for raw in _paper_rows(references_path, arxiv_id):
        ref_id = raw.get("ref_arxiv_id")
        if not ref_id or ref_id in seen:
            continue
        seen.add(ref_id)
        refs.append(
            {
                "ref_arxiv_id": str(ref_id),
                "ref_title": raw.get("ref_title") or "",
                "ref_authors": list(raw.get("ref_authors") or []),
                "ref_submission_date": raw.get("ref_submission_date") or "",
                "ref_s2_id": raw.get("ref_s2_id") or "",
            }
        )
    return refs


def list_publications(
    bibtex_path: Path = DEFAULT_BIBTEX_PATH,
    student_id: Optional[str] = None,
) -> List[str]:
    """List arXiv IDs that have BibTeX entries, optionally restricted to one member's range."""
    if not Path(bibtex_path).exists():
        return []
    present = set(pd.read_parquet(bibtex_path, columns=["arxiv_id"])["arxiv_id"].unique())
    if student_id:
        return [a for a in assigned_base_ids(student_id=student_id) if a in present]
    return sorted(present)


def read_id_file(path: Path) -> List[str]:
    """Read arXiv IDs from a text file (one per line, '#' lines and blanks ignored)."""
    if not path.exists():
        return []
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    return ids


# ---------------------------------------------------------------------------
# Statistics and selection
# ---------------------------------------------------------------------------


def compute_publication_stats(
    arxiv_ids: List[str],
    bibtex_path: Path = DEFAULT_BIBTEX_PATH,
    references_path: Path = DEFAULT_REFERENCES_PATH,
    show_progress: bool = False,
) -> List[Dict[str, Any]]:
    """Compute BibTeX / reference counts for each publication.

    expected_matchable = min(entries with a title, references with an arXiv ID): an upper
    bound of the number of positive (entry, reference) pairs a publication can offer.
    """
    stats: List[Dict[str, Any]] = []
    iterator = tqdm(arxiv_ids, desc="Computing publication stats", unit="paper") if show_progress else arxiv_ids
    for aid in iterator:
        entries = load_entries(aid, bibtex_path)
        refs = load_references(aid, references_path)
        n_titled = sum(1 for e in entries if (e.get("title") or "").strip())
        stats.append(
            {
                "arxiv_id": aid,
                "n_bibtex": len(entries),
                "n_bibtex_with_title": n_titled,
                "n_arxiv_refs": len(refs),
                "expected_matchable": min(n_titled, len(refs)),
            }
        )
    return stats


def select_publications(
    stats: List[Dict[str, Any]],
    num: int = 6,
    min_bibtex: int = 20,
    min_arxiv_refs: int = 10,
    max_bibtex: int = 150,
) -> List[Dict[str, Any]]:
    """Pick the best publications for manual labelling.

    Eligible: >= min_bibtex entries WITH a title, <= max_bibtex entries (keeps labelling
    feasible) and >= min_arxiv_refs references with an arXiv ID. Ranked by
    expected_matchable (descending), ties broken by arXiv ID.
    """
    eligible = [
        s
        for s in stats
        if s["n_bibtex_with_title"] >= min_bibtex
        and s["n_arxiv_refs"] >= min_arxiv_refs
        and s["n_bibtex"] <= max_bibtex
    ]
    eligible.sort(key=lambda s: (-s["expected_matchable"], s["arxiv_id"]))
    return eligible[:num]


def write_stats_csv(stats: List[Dict[str, Any]], path: Path) -> None:
    """Write publication statistics to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATS_COLUMNS)
        writer.writeheader()
        writer.writerows(stats)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Select publications for manual labelling")
    parser.add_argument("--student-id", default=None, help="Restrict to one member's range (default: all papers)")
    parser.add_argument("--bibtex", type=Path, default=DEFAULT_BIBTEX_PATH)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num", type=int, default=7, help="Publications to select (>=5 required, keep spares)")
    parser.add_argument("--min-bibtex", type=int, default=20, help="Min entries with a title")
    parser.add_argument("--min-arxiv-refs", type=int, default=10)
    parser.add_argument("--max-bibtex", type=int, default=150)
    args = parser.parse_args()

    ids = list_publications(args.bibtex, args.student_id)
    print(f"Publications with BibTeX entries: {len(ids)}")
    stats = compute_publication_stats(ids, args.bibtex, args.references, show_progress=True)
    write_stats_csv(stats, args.output_dir / STATS_FILE)

    selected = select_publications(stats, args.num, args.min_bibtex, args.min_arxiv_refs, args.max_bibtex)
    manual_path = args.output_dir / MANUAL_PUBLICATIONS_FILE
    manual_path.parent.mkdir(parents=True, exist_ok=True)
    manual_path.write_text("\n".join(s["arxiv_id"] for s in selected) + "\n", encoding="utf-8")

    print(f"\nSelected {len(selected)} publication(s) -> {manual_path}")
    for s in selected:
        print(
            f"  {s['arxiv_id']}  bibtex={s['n_bibtex']:4d}  titled={s['n_bibtex_with_title']:4d}"
            f"  arxiv_refs={s['n_arxiv_refs']:4d}  expected_matchable={s['expected_matchable']:4d}"
        )
    if len(selected) < 5:
        print("WARNING: fewer than 5 eligible publications; lower --min-bibtex / --min-arxiv-refs.")


if __name__ == "__main__":
    main()