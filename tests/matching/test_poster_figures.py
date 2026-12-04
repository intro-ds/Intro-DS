"""Unit tests for the pooling helpers of poster_figures (no matplotlib needed)."""
import pandas as pd
import pytest

from src.matching.poster_figures import pool_benchmark, pool_crawl, weighted_mean


def test_weighted_mean_uses_the_right_weight() -> None:
    cells = [
        {"n_labeled": 10, "n_positive": 5, "mrr5": 0.5, "mrr5_positive_only": 1.0, "hit@1": 1.0},
        {"n_labeled": 30, "n_positive": 5, "mrr5": 0.9, "mrr5_positive_only": 0.5, "hit@1": 0.5},
    ]
    assert weighted_mean(cells, "mrr5") == pytest.approx((10 * 0.5 + 30 * 0.9) / 40)
    assert weighted_mean(cells, "mrr5_positive_only") == pytest.approx(0.75)
    assert weighted_mean([], "mrr5") is None


def test_pool_crawl_weights_averages_by_their_rows() -> None:
    def stats(success, before, after, s2, refs):
        return {"papers": {"assigned": 5000, "resolved": 5000, "with_tex": 1},
                "versions": {"expected": 100, "success": success, "empty": 0, "failed": 0},
                "size": {"avg_before_bytes": before, "avg_after_bytes": after},
                "semantic_scholar": {"success": s2, "avg_refs_per_paper": refs, "avg_arxiv_refs_per_paper": refs / 2}}
    pooled = pool_crawl([stats(90, 1000, 100, 10, 10), stats(10, 2000, 400, 30, 30)])
    assert pooled["papers_assigned"] == 10000
    assert pooled["size_reduction_pct"] == pytest.approx(100 * (1 - (9000 + 4000) / (90000 + 20000)), abs=0.01)
    assert pooled["avg_refs_per_paper"] == pytest.approx((10 * 10 + 30 * 30) / 40)


def test_pool_benchmark_sums_members_even_with_same_label(tmp_path) -> None:
    for sid, wall in (("a", 100.0), ("b", 50.0)):
        (tmp_path / sid).mkdir()
        pd.DataFrame([
            {"label": "m2_parser_s1", "n_items": 5000, "wall_time_s": wall, "peak_ram_mib": 10 + wall,
             "avg_ram_mib": 5, "output_size_mib": 700, "peak_disk_mib": 700, "n_samples": 10, "returncode": 0, "platform": "x"},
        ]).to_csv(tmp_path / sid / "benchmarks.csv", index=False)
    result = pool_benchmark([tmp_path / "a", tmp_path / "b"], "m2_parser")
    assert result["papers"] == 10000 and result["output_size_mib_sum"] == 1400
    assert result["wall_time_s_total_over_members"] == 150 and result["peak_ram_mib"] == 110
    assert pool_benchmark([tmp_path / "a"], "m1_crawl") is None
