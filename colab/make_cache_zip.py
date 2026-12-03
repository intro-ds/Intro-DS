"""Build the cache zip that is uploaded to Google Drive for the Colab benchmark.

The zip holds the data of ONE member that the Colab notebook needs:
  - data/raw/sources/<arxiv_id>/       extracted .tex/.bib/.bbl files of the member's IDs
  - data/raw/semantic_scholar/<id>.json  Semantic Scholar responses of the member's IDs
  - every .csv / .jsonl under data/raw  (manifests, version histories, metadata)

Paths inside the zip use "/" so that Linux (Colab) reads them correctly.

Usage (from the repository root):
    python colab/make_cache_zip.py --student-id <id>
"""
import argparse
import csv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "config" / "aXirPaperID"


def assigned_ids(student_id: str) -> list:
    """Expand the ID range of one member from config/aXirPaperID."""
    ids = []
    with CONFIG.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["student_id"] != student_id:
                continue
            prefix = row["start_month"].replace("-", "")[2:]
            ids += [f"{prefix}.{n:05d}" for n in range(int(row["start_id"]), int(row["end_id"]) + 1)]
    if not ids:
        raise SystemExit(f"student_id {student_id!r} not found in {CONFIG}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Colab cache zip of one member.")
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--output", type=Path, default=None, help="default: intro_ds_cache_<student_id>.zip")
    args = parser.parse_args()
    output = args.output or Path(f"intro_ds_cache_{args.student_id}.zip")

    files = []
    missing_sources = missing_s2 = 0
    for arxiv_id in assigned_ids(args.student_id):
        source_dir = RAW / "sources" / arxiv_id
        if source_dir.is_dir():
            files += [p for p in source_dir.rglob("*") if p.is_file()]
        else:
            missing_sources += 1
        s2_file = RAW / "semantic_scholar" / f"{arxiv_id}.json"
        if s2_file.is_file():
            files.append(s2_file)
        else:
            missing_s2 += 1
    for path in RAW.rglob("*"):
        parts = path.relative_to(RAW).parts
        if path.is_file() and path.suffix in {".csv", ".jsonl"} and parts[0] not in {"sources", "semantic_scholar"}:
            files.append(path)

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())

    print(f"files: {len(files):,} | zip: {output} ({output.stat().st_size / 1024 ** 2:,.0f} MiB)")
    print(f"IDs without a sources folder: {missing_sources:,} | IDs without a Semantic Scholar file: {missing_s2:,}")


if __name__ == "__main__":
    main()
