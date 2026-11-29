"""Shared fixtures for the matching tests."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.matching.select_publications import clear_cache

BIBTEX_SCHEMA = pa.schema([
    ("arxiv_id", pa.string()), ("citation_key", pa.string()), ("entry_type", pa.string()),
    ("title", pa.string()), ("authors", pa.list_(pa.string())), ("year", pa.int32()),
    ("doi", pa.string()), ("journal", pa.string()), ("url", pa.string()),
])
REFERENCES_SCHEMA = pa.schema([
    ("arxiv_id", pa.string()), ("ref_arxiv_id", pa.string()), ("ref_title", pa.string()),
    ("ref_authors", pa.list_(pa.string())), ("ref_submission_date", pa.string()), ("ref_s2_id", pa.string()),
])

# Well-known papers with clearly different titles, used to build matched publications
PAPERS = [
    ("1706.03762", "Attention Is All You Need",
     ["Ashish Vaswani", "Noam Shazeer"], "2017-06-12"),
    ("1412.6980", "Adam: A Method for Stochastic Optimization",
     ["Diederik Kingma", "Jimmy Ba"], "2014-12-22"),
    ("1512.03385", "Deep Residual Learning for Image Recognition",
     ["Kaiming He", "Xiangyu Zhang"], "2015-12-10"),
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
     ["Jacob Devlin", "Ming-Wei Chang"], "2018-10-11"),
    ("1406.2661", "Generative Adversarial Networks",
     ["Ian Goodfellow", "Jean Pouget-Abadie"], "2014-06-10"),
]


class Workspace:
    """Temporary bibtex/references parquet tables and output directory."""

    def __init__(self, root: Path) -> None:
        self.bibtex_path = root / "bibtex.parquet"
        self.references_path = root / "references.parquet"
        self.output_dir = root / "matching"
        self._bibtex_rows: List[Dict[str, Any]] = []
        self._reference_rows: List[Dict[str, Any]] = []
        self._write()

    @staticmethod
    def entry(
        key: str,
        title: Optional[str] = None,
        authors: Optional[List[str]] = None,
        year: Optional[int] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Build one BibTeX entry dict (fields not given stay None)."""
        row: Dict[str, Any] = {
            "citation_key": key,
            "entry_type": "article",
            "title": title,
            "authors": list(authors or []),
            "year": year,
            "doi": None,
            "journal": None,
            "url": None,
        }
        row.update(extra)
        return row

    @staticmethod
    def ref(
        ref_arxiv_id: Optional[str],
        ref_title: str = "",
        ref_authors: Optional[List[str]] = None,
        ref_submission_date: str = "",
        ref_s2_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build one crawled reference dict (ref_arxiv_id=None simulates a non-arXiv reference)."""
        return {
            "ref_arxiv_id": ref_arxiv_id,
            "ref_title": ref_title,
            "ref_authors": list(ref_authors or []),
            "ref_submission_date": ref_submission_date,
            "ref_s2_id": ref_s2_id or f"s2_{ref_arxiv_id or ref_title}",
        }

    def add_publication(self, arxiv_id: str, entries: List[Dict[str, Any]], refs: List[Dict[str, Any]]) -> None:
        """Append one fake publication and rewrite both parquet tables."""
        for e in entries:
            row = {k: e.get(k) for k in BIBTEX_SCHEMA.names if k != "arxiv_id"}
            self._bibtex_rows.append({"arxiv_id": arxiv_id, **row})
        for r in refs:
            self._reference_rows.append({
                "arxiv_id": arxiv_id,
                "ref_arxiv_id": r["ref_arxiv_id"],
                "ref_title": r["ref_title"],
                "ref_authors": r["ref_authors"],
                "ref_submission_date": r["ref_submission_date"],
                "ref_s2_id": r["ref_s2_id"],
            })
        self._write()

    def _write(self) -> None:
        pq.write_table(pa.Table.from_pylist(self._bibtex_rows, schema=BIBTEX_SCHEMA), self.bibtex_path)
        pq.write_table(pa.Table.from_pylist(self._reference_rows, schema=REFERENCES_SCHEMA), self.references_path)
        clear_cache()


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """Fresh temporary tables for each test."""
    return Workspace(tmp_path)


@pytest.fixture
def matched_publication(workspace: Workspace) -> Callable[[str], None]:
    """Return a function that adds a publication whose 5 entries each match one reference."""

    def _add(arxiv_id: str) -> None:
        entries = [
            workspace.entry(f"key_{ref_id}", title, authors, int(date[:4]))
            for ref_id, title, authors, date in PAPERS
        ]
        refs = [workspace.ref(ref_id, title, authors, date) for ref_id, title, authors, date in PAPERS]
        workspace.add_publication(arxiv_id, entries, refs)

    return _add