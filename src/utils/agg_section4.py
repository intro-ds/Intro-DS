import json
from pathlib import Path
import pandas as pd

# Sửa lại đường dẫn tới thư mục chứa 5 folder MSSV của bạn
BASE_DIR = Path("data/members")

member_dirs = sorted([p for p in BASE_DIR.iterdir() if p.is_dir() and (p / "labels_manual.csv").exists()])
print(f"Tìm thấy {len(member_dirs)} thành viên: {[p.name for p in member_dirs]}\n")

def get_paper_col(df):
    for col in ["paper_id", "source_paper_id", "arxiv_id", "pub_id", "publication_id"]:
        if col in df.columns:
            return col
    return df.columns[0]

def norm_id(series):
    return series.astype(str).str.strip()

tot_all_papers = 0
tot_eligible_papers = 0
tot_man_pubs = 0
tot_man_entries = 0
tot_auto_pubs = 0
tot_auto_entries = 0

split_papers = {"train": {"manual": 0, "auto": 0}, "valid": {"manual": 0, "auto": 0}, "test": {"manual": 0, "auto": 0}}
split_entries = {"train": {"manual": 0, "auto": 0}, "valid": {"manual": 0, "auto": 0}, "test": {"manual": 0, "auto": 0}}

for idx, d in enumerate(member_dirs):
    df_man = pd.read_csv(d / "labels_manual.csv", dtype=str)
    df_auto = pd.read_csv(d / "labels_auto.csv", dtype=str)
    df_papers = pd.read_parquet(d / "papers.parquet")
    df_bib = pd.read_parquet(d / "bibtex.parquet")
    with open(d / "split.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    if idx == 0:
        print("Cột labels_manual:", list(df_man.columns))
        print("Cột labels_auto:  ", list(df_auto.columns))
        print("Keys split.json:  ", list(sp.keys()), "\n")

    pcol_man = get_paper_col(df_man)
    pcol_auto = get_paper_col(df_auto)
    pcol_all = get_paper_col(df_papers)
    pcol_bib = get_paper_col(df_bib)

    df_man[pcol_man] = norm_id(df_man[pcol_man])
    df_auto[pcol_auto] = norm_id(df_auto[pcol_auto])

    man_ids = set(df_man[pcol_man].unique())
    auto_ids = set(df_auto[pcol_auto].unique())
    all_ids = set(norm_id(df_papers[pcol_all]).unique())
    bib_ids = set(norm_id(df_bib[pcol_bib]).unique())

    tot_all_papers += len(all_ids)
    tot_eligible_papers += len(bib_ids - man_ids)
    tot_man_pubs += len(man_ids)
    tot_man_entries += len(df_man)
    tot_auto_pubs += len(auto_ids)
    tot_auto_entries += len(df_auto)

    for part in ["train", "valid", "test"]:
        val = sp.get(part, [])
        if isinstance(val, dict):
            ids = {str(x).strip() for x in (val.get("manual", []) + val.get("auto", []))}
        else:
            ids = {str(x).strip() for x in val}

        split_papers[part]["manual"] += len(ids & man_ids)
        split_papers[part]["auto"] += len(ids & auto_ids)
        split_entries[part]["manual"] += int(df_man[pcol_man].isin(ids).sum())
        split_entries[part]["auto"] += int(df_auto[pcol_auto].isin(ids).sum())

pct_all = tot_auto_pubs / (tot_all_papers - tot_man_pubs) * 100
pct_elig = tot_auto_pubs / tot_eligible_papers * 100 if tot_eligible_papers else 0

print("=" * 60)
print("TỔNG HỢP CHÍNH XÁC CHO MỤC 4 (5 THÀNH VIÊN)")
print("=" * 60)
print(f"- Manual: {tot_man_pubs} pubs | {tot_man_entries:,} entries")
print(f"- Auto:   {tot_auto_pubs:,} pubs | {tot_auto_entries:,} entries")
print(f"          ({pct_elig:.1f}% pool có BibTeX [{tot_eligible_papers:,} pubs] | {pct_all:.1f}% toàn bộ [{tot_all_papers - tot_man_pubs:,} pubs])")
print("- Split:")
for part in ["train", "valid", "test"]:
    mp, ap = split_papers[part]["manual"], split_papers[part]["auto"]
    me, ae = split_entries[part]["manual"], split_entries[part]["auto"]
    print(f"  + {part:5s}: {mp+ap:4d} pubs (manual={mp}, auto={ap}) | {me+ae:6,d} entries (manual={me}, auto={ae})")