"""
Đặt các file dữ liệu cần thiết vào thư mục data/members, sau đó chạy script này để gộp các file Parquet và CSV cần thiết cho matching.
Các file Parquet được gộp vào data/processed, các file CSV được gộp vào data/interim/matching. Các file gộp sẽ được dedup theo tất cả các cột.
Nếu muốn gộp dữ liệu từ một thư mục khác, truyền đường dẫn vào tham số --root (nếu có), ví dụ:
python -m src.utils.merge_for_matching --root "D:/data/members"
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def safe_drop_duplicates(df: pd.DataFrame, preferred_keys: list[str] | None = None) -> pd.DataFrame:
    if preferred_keys:
        keys = [c for c in preferred_keys if c in df.columns]
        if keys:
            return df.drop_duplicates(subset=keys)

    # Tự động lọc các cột có thể hash được (bỏ qua cột chứa list/ndarray/dict)
    hashable_cols = []
    for col in df.columns:
        sample = df[col].dropna()
        if sample.empty or not isinstance(sample.iloc[0], (np.ndarray, list, dict)):
            hashable_cols.append(col)

    return df.drop_duplicates(subset=hashable_cols) if hashable_cols else df


def merge_parquet(root: Path, filename: str, out_path: Path, preferred_keys: list[str] | None = None):
    files = sorted(root.rglob(filename))
    if not files:
        print(f"[!] Không tìm thấy {filename} trong {root}")
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    before = len(df)
    df = safe_drop_duplicates(df, preferred_keys)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[OK] {filename}: gộp {len(files)} file -> {len(df):,} dòng (bỏ {before - len(df):,} dòng trùng) -> {out_path}")


def merge_csv(root: Path, filename: str, out_path: Path):
    files = sorted(root.rglob(filename))
    if not files:
        print(f"[!] Không tìm thấy {filename} trong {root}")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    before = len(df)
    df = safe_drop_duplicates(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] {filename}: gộp {len(files)} file -> {len(df):,} dòng (bỏ {before - len(df):,} dòng trùng) -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Gộp dữ liệu và nhãn từ 5 thành viên.")
    parser.add_argument("--root", type=str, default="data/members", help="Thư mục chứa dữ liệu 5 thành viên")
    args = parser.parse_args()

    members_root = Path(args.root)
    processed_dir = Path("data/processed")
    matching_dir = Path("data/interim/matching")

    # 1. Gộp các bảng Parquet cần cho matching
    merge_parquet(members_root, "papers.parquet", processed_dir / "papers.parquet", preferred_keys=["arxiv_id"])
    merge_parquet(members_root, "bibtex.parquet", processed_dir / "bibtex.parquet")
    merge_parquet(members_root, "references.parquet", processed_dir / "references.parquet")

    # 2. Gộp 2 file tập nhãn
    merge_csv(members_root, "labels_manual.csv", matching_dir / "labels_manual.csv")
    merge_csv(members_root, "labels_auto.csv", matching_dir / "labels_auto.csv")


if __name__ == "__main__":
    main()