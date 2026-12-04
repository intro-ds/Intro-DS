"""
Nếu file của 5 thành viên đã nằm trong thư mục data/
python -m src.utils.count

Hoặc truyền đường dẫn cụ thể đến thư mục chứa dữ liệu 5 người
python -m src.utils.count --root "D:"
"""

import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Đếm tổng papers crawled và versions parsed.")
    parser.add_argument(
        "--root",
        type=str,
        default="data/members",
        help="Thư mục chứa dữ liệu của 5 thành viên (mặc định: data/members)",
    )
    args = parser.parse_args()
    root = Path(args.root)

    # 1. Tìm và gộp papers.parquet
    paper_files = sorted(root.rglob("papers.parquet"))
    if paper_files:
        print(f"Tìm thấy {len(paper_files)} file papers.parquet:")
        for f in paper_files:
            print(f"  - {f}")
        df_papers = pd.concat([pd.read_parquet(f) for f in paper_files], ignore_index=True)
        id_col = next((c for c in ["arxiv_id", "paper_id"] if c in df_papers.columns), df_papers.columns[0])
        total_papers = df_papers.drop_duplicates(subset=[id_col]).shape[0]
        print(f"=> Papers crawled (sau dedup theo '{id_col}'): {total_papers:,}\n")

    # 2. Tìm và gộp parse_manifest.csv
    manifest_files = sorted(root.rglob("parse_manifest.csv"))
    if manifest_files:
        print(f"Tìm thấy {len(manifest_files)} file parse_manifest.csv:")
        for f in manifest_files:
            print(f"  - {f}")
        df_manifest = pd.concat([pd.read_csv(f) for f in manifest_files], ignore_index=True)
        print(f"Các cột trong parse_manifest.csv: {df_manifest.columns.tolist()}")

        dedup_cols = [c for c in ["arxiv_id", "paper_id", "version", "version_id"] if c in df_manifest.columns]
        if dedup_cols:
            df_manifest = df_manifest.drop_duplicates(subset=dedup_cols)

        total_versions = len(df_manifest)
        total_parsed = (df_manifest["status"] == "parsed").sum()
        print(f"=> Tổng số versions (sau dedup theo {dedup_cols}): {total_versions:,}")
        print(f"=> Versions parsed: {total_parsed:,} ({total_parsed / total_versions * 100:.2f}%)")


if __name__ == "__main__":
    main()