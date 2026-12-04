"""Pool the five members' result files and draw poster figures 3 and 4.

Input: one folder per member under --members-dir (default data/members/), named by the
student ID and holding the files from the "files to send" list (flat or nested, files
are found by name):

    data/members/24127390/{bibtex.parquet, references.parquet, labels_manual.csv,
        labels_auto.csv, split.json, metrics.json, metrics_drop_leaky.json,
        crawl_stats.json, benchmarks.csv, manual_publications.txt, ...}

Outputs (default data/processed/poster/):
    fig3_cosine_true_vs_false.png   poster figure 3 (title TF-IDF cosine, true vs false pairs)
    fig4_mrr5.png, fig4_mrr5.csv    poster figure 4 (pooled MRR@5, per-member dots)
    poster_numbers.json             pooled numbers for sections 2, 4, 6 and 7

Usage:
    python -m src.matching.poster_figures                     # everything
    python -m src.matching.poster_figures --only fig4         # fig3 | fig4 | numbers
    python -m src.matching.poster_figures --metric mrr5_positive_only

Pooling rules (all exact, no averaging of averages):
  * MRR@5: mean weighted by n_labeled; mrr5_positive_only, Hit@1, Hit@5 weighted by n_positive.
  * Crawl rates: sums of counts; averages weighted by the number of rows they were
    computed on (successful versions / papers with Semantic Scholar success).
  * Benchmark: wall time and output size are SUMMED over members (members ran on
    different machines), peak RAM is the MAX, average RAM is weighted by n_samples.
    Labels only need to be unique inside one member's benchmarks.csv.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEMBERS_DIR = ROOT / "data" / "members"
DEFAULT_OUT_DIR = ROOT / "data" / "processed" / "poster"

PARTS = ("valid", "test")
ORIGINS = ("manual", "auto")
# (key in the metrics json, legend name, file that holds it)
SERIES = [
    ("baseline_heuristic", "TF-IDF title baseline", "metrics.json"),
    ("model", "LightGBM ranker", "metrics.json"),
    ("model", "LightGBM without ID features", "metrics_drop_leaky.json"),
]
BENCH_PREFIXES = ("m1_crawl", "m2_parser", "m3_")


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------


def list_members(members_dir: Path) -> List[Path]:
    """Sub-folders of members_dir, one per member."""
    members = sorted(p for p in Path(members_dir).iterdir() if p.is_dir()) if Path(members_dir).is_dir() else []
    if not members:
        raise SystemExit(f"No member folders found in {members_dir}")
    return members


def find_file(member_dir: Path, name: str) -> Optional[Path]:
    """First file called `name` anywhere under member_dir (flat or nested zips both work)."""
    hits = sorted(Path(member_dir).rglob(name))
    return hits[0] if hits else None


def read_json(member_dir: Path, name: str) -> Optional[dict]:
    path = find_file(member_dir, name)
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def read_labels(member_dir: Path, name: str) -> pd.DataFrame:
    path = find_file(member_dir, name)
    if path is None:
        return pd.DataFrame(columns=["arxiv_id", "citation_key", "groundtruth_arxiv_id"])
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Pooling of metrics (figure 4 and headline numbers)
# ---------------------------------------------------------------------------


def weighted_mean(cells: Sequence[Dict[str, Any]], metric: str) -> Optional[float]:
    """Exact pooled mean of a per-member mean.

    mrr5 is a mean over n_labeled entries; mrr5_positive_only, hit@1 and hit@5 are means
    over the n_positive entries, so they are weighted by those counts.
    """
    weight = "n_labeled" if metric == "mrr5" else "n_positive"
    total = sum(c.get(weight, 0) for c in cells)
    return sum(c[metric] * c[weight] for c in cells) / total if total else None


def collect_cells(members: Sequence[Path]) -> Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    """cells[series][part][origin] -> list of per-member metric dicts (origin also has "all")."""
    cells: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {
        s[1]: {p: {o: [] for o in (*ORIGINS, "all")} for p in PARTS} for s in SERIES
    }
    for member in members:
        for key, name, file_name in SERIES:
            data = read_json(member, file_name)
            if not data or key not in data:
                continue
            for part in PARTS:
                for origin in (*ORIGINS, "all"):
                    cell = data[key].get(part, {}).get(origin)
                    if cell and cell.get("n_labeled", 0) > 0:
                        cells[name][part][origin].append({**cell, "member": member.name})
    return cells


def pooled_table(cells, metrics: Sequence[str] = ("mrr5", "mrr5_positive_only", "hit@1", "hit@5")) -> pd.DataFrame:
    rows = []
    for _, name, _ in SERIES:
        for part in PARTS:
            for origin in (*ORIGINS, "all"):
                group = cells[name][part][origin]
                if not group:
                    continue
                row = {
                    "series": name, "partition": part, "origin": origin, "members": len(group),
                    "n_labeled": sum(c["n_labeled"] for c in group),
                    "n_positive": sum(c["n_positive"] for c in group),
                }
                row.update({m: weighted_mean(group, m) for m in metrics})
                rows.append(row)
    return pd.DataFrame(rows)


def draw_fig4(cells, out_dir: Path, metric: str = "mrr5") -> Optional[Path]:
    """Grouped bars (valid / test x manual / auto), one bar per series, dots = members."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = pooled_table(cells)
    if table.empty:
        print("fig4: no metrics.json found, skipped")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "fig4_mrr5.csv", index=False)

    colors = ["#9AA3B2", "#1F2A44", "#B31B1B"]
    width = 0.26
    label = "MRR@5" if metric == "mrr5" else "MRR@5 (entries with a true reference only)"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, part in zip(axes, PARTS):
        for s_idx, (_, name, _) in enumerate(SERIES):
            for o_idx, origin in enumerate(ORIGINS):
                group = cells[name][part][origin]
                value = weighted_mean(group, metric)
                if value is None:
                    continue
                x = o_idx + (s_idx - 1) * width
                ax.bar(x, value, width * 0.92, color=colors[s_idx], label=name if o_idx == 0 else None)
                weight = "n_labeled" if metric == "mrr5" else "n_positive"
                dots = [c[metric] for c in group if c.get(weight, 0) > 0]
                ax.text(x, max([value] + dots) + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
                ax.scatter([x] * len(dots), dots, s=14, color="white", edgecolor="black", linewidth=0.8, zorder=3)
        ticks = []
        for origin in ORIGINS:
            n = sum(c["n_labeled"] for c in cells["LightGBM ranker"][part][origin])
            ticks.append(f"{origin}\n(n={n} entries)")
        ax.set_xticks(range(len(ORIGINS)))
        ax.set_xticklabels(ticks)
        ax.set_title(f"{part} partition")
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(label)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="lower center", ncol=len(names), fontsize=9)
    fig.suptitle("Pooled over members (bars = weighted mean, dots = single members)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = out_dir / "fig4_mrr5.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3: title cosine of true vs false pairs
# ---------------------------------------------------------------------------


def collect_cosines(member: Path, max_auto_pubs: int = 100, seed: int = 42) -> Dict[str, Dict[str, np.ndarray]]:
    """Title TF-IDF cosine of every (entry, reference) pair of the labelled publications.

    A pair is TRUE when the reference is the entry's ground truth, FALSE otherwise
    (including all pairs of entries labelled NONE). Auto publications are sampled
    (max_auto_pubs, seeded) to keep the run short.
    """
    from src.matching.features import publication_features
    from src.matching.select_publications import clear_cache, load_entries, load_references

    out = {o: {"pos": np.array([]), "neg": np.array([])} for o in ORIGINS}
    bib, ref = find_file(member, "bibtex.parquet"), find_file(member, "references.parquet")
    if bib is None or ref is None:
        return out
    clear_cache()
    for origin, name in (("manual", "labels_manual.csv"), ("auto", "labels_auto.csv")):
        labels = read_labels(member, name)
        pubs = sorted(labels["arxiv_id"].unique())
        if origin == "auto" and len(pubs) > max_auto_pubs:
            pubs = sorted(random.Random(seed).sample(pubs, max_auto_pubs))
        pos: List[np.ndarray] = []
        neg: List[np.ndarray] = []
        for aid in pubs:
            sub = labels[labels["arxiv_id"] == aid]
            truth = dict(zip(sub["citation_key"], sub["groundtruth_arxiv_id"]))
            entries, refs = load_entries(aid, bib), load_references(aid, ref)
            df = publication_features(entries, refs, aid)
            if df.empty:
                continue
            keys = np.array([e.get("citation_key", "") for e in entries], dtype=object)[df["entry_idx"].to_numpy()]
            labelled = np.array([k in truth for k in keys])
            truth_of_row = np.array([truth.get(k, "") for k in keys], dtype=object)
            is_true = labelled & (truth_of_row != "") & (truth_of_row == df["ref_arxiv_id"].to_numpy(dtype=object))
            cos = df["title_char_tfidf_cosine"].to_numpy(dtype=float)
            pos.append(cos[is_true])
            neg.append(cos[labelled & ~is_true])
        if pos:
            out[origin] = {"pos": np.concatenate(pos), "neg": np.concatenate(neg)}
    return out


def draw_fig3(members: Sequence[Path], out_dir: Path, max_auto_pubs: int = 100, seed: int = 42) -> Optional[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled = {o: {"pos": [], "neg": []} for o in ORIGINS}
    for member in members:
        found = collect_cosines(member, max_auto_pubs, seed)
        for origin in ORIGINS:
            for kind in ("pos", "neg"):
                pooled[origin][kind].append(found[origin][kind])
    data = {o: {k: np.concatenate(v) if v else np.array([]) for k, v in d.items()} for o, d in pooled.items()}
    if not any(len(d["pos"]) for d in data.values()):
        print("fig3: no labelled pairs found (need bibtex/references parquet and labels csv), skipped")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    titles = {"manual": "Manual labels", "auto": "Automatic labels (optimistic)"}
    bins = np.linspace(0, 1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, origin in zip(axes, ORIGINS):
        pos, neg = data[origin]["pos"], data[origin]["neg"]
        if len(neg):
            ax.hist(neg, bins=bins, weights=np.full(len(neg), 1 / len(neg)), color="#9AA3B2", alpha=0.85,
                    label=f"false pairs (n={len(neg):,}, median {np.median(neg):.2f})")
        if len(pos):
            ax.hist(pos, bins=bins, weights=np.full(len(pos), 1 / len(pos)), color="#B31B1B", alpha=0.65,
                    label=f"true pairs (n={len(pos):,}, median {np.median(pos):.2f})")
        ax.set_title(titles[origin])
        ax.set_xlabel("title similarity (char 3-5-gram TF-IDF cosine)")
        ax.legend(frameon=False, fontsize=8, loc="upper center")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of pairs in the class")
    fig.tight_layout()
    path = out_dir / "fig3_cosine_true_vs_false.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Pooled numbers: labels / split (section 4), crawl (section 2), benchmark (section 7)
# ---------------------------------------------------------------------------


def read_ids(path: Optional[Path]) -> List[str]:
    if path is None:
        return []
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def label_stats(member: Path) -> Dict[str, Any]:
    """Section 4 numbers of one member, computed from the label files themselves."""
    manual, auto = read_labels(member, "labels_manual.csv"), read_labels(member, "labels_auto.csv")
    per_pub = manual.groupby("arxiv_id").size() if len(manual) else pd.Series(dtype=int)
    qualifying = per_pub[per_pub >= 20]
    bib = find_file(member, "bibtex.parquet")
    pubs_with_bibtex = set(pd.read_parquet(bib, columns=["arxiv_id"])["arxiv_id"]) if bib else set()
    manual_ids = set(read_ids(find_file(member, "manual_publications.txt"))) or set(per_pub.index)
    pool = len(pubs_with_bibtex - manual_ids) if pubs_with_bibtex else None
    auto_pubs = int(auto["arxiv_id"].nunique()) if len(auto) else 0
    split = read_json(member, "split.json") or {}
    return {
        "manual_pubs": int(len(per_pub)),
        "manual_qualifying_pubs": int(len(qualifying)),
        "manual_entries": int(per_pub.sum()),
        "manual_qualifying_entries": int(qualifying.sum()),
        "manual_min_per_pub": int(per_pub.min()) if len(per_pub) else 0,
        "manual_positive": int((manual["groundtruth_arxiv_id"] != "").sum()) if len(manual) else 0,
        "manual_none": int((manual["groundtruth_arxiv_id"] == "").sum()) if len(manual) else 0,
        "auto_pubs": auto_pubs,
        "auto_entries": int(len(auto)),
        "auto_matched": int((auto["groundtruth_arxiv_id"] != "").sum()) if len(auto) else 0,
        "auto_pool": pool,
        "auto_share_of_pool": (auto_pubs / pool) if pool else None,
        "split_pubs": {p: {o: len(split.get(p, {}).get(o, [])) for o in ORIGINS} for p in ("train", "valid", "test")},
        # same thresholds as `label_sheets --collect` and `auto_labeler` (per member)
        "manual_requirement_met": bool(len(qualifying) >= 5 and qualifying.sum() >= 100),
        "auto_requirement_met": bool(pool and auto_pubs / pool >= 0.10 and auto_pubs >= 2),
    }


def pool_labels(per_member: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    keys = ["manual_pubs", "manual_entries", "manual_positive", "manual_none",
            "auto_pubs", "auto_entries", "auto_matched", "auto_pool"]
    total = {k: sum((m[k] or 0) for m in per_member.values()) for k in keys}
    total["auto_share_of_pool"] = total["auto_pubs"] / total["auto_pool"] if total["auto_pool"] else None
    total["split_pubs"] = {p: {o: sum(m["split_pubs"][p][o] for m in per_member.values()) for o in ORIGINS}
                           for p in ("train", "valid", "test")}
    total["all_members_meet_requirements"] = all(
        m["manual_requirement_met"] and m["auto_requirement_met"] for m in per_member.values())
    return total


def pool_crawl(stats_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool crawl_stats.json files (output of src.utils.generate_report_stats)."""
    def s(group: str, key: str) -> float:
        return sum((x[group].get(key) or 0) for x in stats_list)

    def wavg(group: str, key: str, weight_group: str, weight_key: str) -> Optional[float]:
        w = sum((x[weight_group].get(weight_key) or 0) for x in stats_list)
        return sum((x[group].get(key) or 0) * (x[weight_group].get(weight_key) or 0) for x in stats_list) / w if w else None

    before = sum((x["size"].get("avg_before_bytes") or 0) * (x["versions"].get("success") or 0) for x in stats_list)
    after = sum((x["size"].get("avg_after_bytes") or 0) * (x["versions"].get("success") or 0) for x in stats_list)
    expected = s("versions", "expected")
    return {
        "papers_assigned": s("papers", "assigned"), "papers_resolved": s("papers", "resolved"),
        "papers_with_tex": s("papers", "with_tex"),
        "versions_expected": expected, "versions_success": s("versions", "success"),
        "versions_empty": s("versions", "empty"), "versions_failed": s("versions", "failed"),
        "versions_tex_rate_pct": round(100 * s("versions", "success") / expected, 2) if expected else None,
        "size_reduction_pct": round(100 * (1 - after / before), 2) if before else None,
        "s2_success": s("semantic_scholar", "success"),
        "avg_refs_per_paper": wavg("semantic_scholar", "avg_refs_per_paper", "semantic_scholar", "success"),
        "avg_arxiv_refs_per_paper": wavg("semantic_scholar", "avg_arxiv_refs_per_paper", "semantic_scholar", "success"),
    }


def pool_benchmark(members: Sequence[Path], prefix: str) -> Optional[Dict[str, Any]]:
    """Pool benchmarks.csv rows whose label starts with `prefix` (see module docstring)."""
    wall = peak = out_mib = disk = samples = ram_weighted = 0.0
    papers = sessions = failed = 0
    platforms = set()
    for member in members:
        path = find_file(member, "benchmarks.csv")
        if path is None:
            continue
        df = pd.read_csv(path)
        df = df[df["label"].astype(str).str.startswith(prefix)].copy()
        if df.empty:
            continue
        for col in ("n_items", "n_samples", "returncode"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        by_label = df.groupby("label").agg(items=("n_items", "max"), out=("output_size_mib", "max"))
        papers += int(by_label["items"].sum())
        out_mib += float(by_label["out"].sum())
        wall += float(df["wall_time_s"].sum())
        peak = max(peak, float(df["peak_ram_mib"].max()))
        disk = max(disk, float(df["peak_disk_mib"].max()))
        samples += float(df["n_samples"].sum())
        ram_weighted += float((df["avg_ram_mib"] * df["n_samples"]).sum())
        sessions += len(df)
        failed += int((df["returncode"] != 0).sum())
        platforms.update(df["platform"].dropna().astype(str))
    if not sessions:
        return None
    return {
        "sessions": sessions, "failed_sessions": failed, "papers": papers,
        "wall_time_s_total_over_members": round(wall, 1),
        "seconds_per_paper": round(wall / papers, 4) if papers else None,
        "peak_ram_mib": round(peak, 1), "avg_ram_mib": round(ram_weighted / samples, 1) if samples else None,
        "output_size_mib_sum": round(out_mib, 1), "max_disk_mib_one_session": round(disk, 1),
        "platforms": sorted(platforms),
    }


def build_numbers(members: Sequence[Path]) -> Dict[str, Any]:
    per_member_labels = {m.name: label_stats(m) for m in members}
    crawl = [d for d in (read_json(m, "crawl_stats.json") for m in members) if d]
    cells = collect_cells(members)
    table = pooled_table(cells)
    headline = {}
    if not table.empty:
        row = table[(table.series == "LightGBM ranker") & (table.partition == "test") & (table.origin == "all")]
        if len(row):
            headline = {k: float(row.iloc[0][k]) for k in ("mrr5", "mrr5_positive_only", "hit@1", "hit@5")}
            headline.update(n_labeled=int(row.iloc[0]["n_labeled"]), n_positive=int(row.iloc[0]["n_positive"]))
    return {
        "members": [m.name for m in members],
        "members_with_crawl_stats": len(crawl),
        "crawl_pooled": pool_crawl(crawl) if crawl else None,
        "labels_per_member": per_member_labels,
        "labels_pooled": pool_labels(per_member_labels),
        "test_headline_lightgbm_all": headline,
        "benchmark_pooled": {p: pool_benchmark(members, p) for p in BENCH_PREFIXES},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pool member results and draw poster figures 3 and 4.")
    ap.add_argument("--members-dir", type=Path, default=DEFAULT_MEMBERS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--only", choices=["fig3", "fig4", "numbers", "all"], default="all")
    ap.add_argument("--metric", choices=["mrr5", "mrr5_positive_only"], default="mrr5",
                    help="metric drawn in figure 4 (mrr5 counts entries without a true reference as 0)")
    ap.add_argument("--max-auto-pubs", type=int, default=100, help="auto publications sampled per member in figure 3")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    members = list_members(args.members_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"members: {', '.join(m.name for m in members)}")
    if args.only in ("fig3", "all"):
        print("fig3:", draw_fig3(members, args.out_dir, args.max_auto_pubs, args.seed))
    if args.only in ("fig4", "all"):
        print("fig4:", draw_fig4(collect_cells(members), args.out_dir, args.metric))
    if args.only in ("numbers", "all"):
        numbers = build_numbers(members)
        path = args.out_dir / "poster_numbers.json"
        path.write_text(json.dumps(numbers, indent=2, default=float), encoding="utf-8")
        print(json.dumps(numbers, indent=2, default=float))
        print("numbers:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
