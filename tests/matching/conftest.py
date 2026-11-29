"""Shared fixtures for the matching tests."""

from pathlib import Path
from typing import Any, Dict, List, Optional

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


class Workspace:
    """Temporary bibtex/references parquet tables and output directory."""

    def __init__(self, root: Path) -> None:
        self.bibtex_path = root / "bibtex.parquet"
        self.references_path = root / "references.parquet"
        self.output_dir = root / "matching"
        self._bibtex_rows: List[Dict[str, Any]] = []
        self._reference_rows: List[Dict[str, Any]] = []
        self._write()

    # entry() and ref() static methods: keep exactly as they are today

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

# keep the `workspace` fixture, PAPERS and `matched_publication` unchanged