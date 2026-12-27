"""Tests for stratified dataset generation, split balance, zero leakage, and StratifiedBatchSampler."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ocr_strata.config import ALL_STYLES, FREE_FONT_FAMILIES, MATH_SUBCATEGORIES, PROJECT_ROOT, StrataConfig
from ocr_strata.strata import (
    StratifiedBatchSampler,
    allocate_split_counts,
    build_stratified_dataset,
    expected_stratum_ids,
    load_manifest,
)
from ocr_strata.symbols import ALL_GREEK_SYMBOLS


def test_allocate_split_counts_guarantees_all_three_splits():
    for n in (3, 5, 10, 16, 20, 33, 100):
        tr, va, te = allocate_split_counts(n, 0.70, 0.15, 0.15)
        assert tr >= 1 and va >= 1 and te >= 1
        assert tr + va + te == n


def test_full_strata_enumeration():
    cfg = StrataConfig()
    ids = expected_stratum_ids(cfg)
    n_fonts = len(FREE_FONT_FAMILIES)
    n_math = len(MATH_SUBCATEGORIES)
    assert cfg.num_text_strata == n_fonts * 5 * 8
    assert cfg.num_greek_strata == n_fonts * 5 * 8
    assert cfg.num_math_strata == n_math * 5 * 8
    assert len(ids) == cfg.total_strata
    assert len(set(ids)) == cfg.total_strata


def test_mini_stratified_dataset_zero_leakage_and_complete_coverage(tmp_path: Path):
    cfg = StrataConfig(
        sizes=(14, 24),  # 2 sizes for fast test execution -> 256 strata total
        samples_per_text_stratum=4,
        samples_per_greek_stratum=4,
        samples_per_math_stratum=4,
        seed=99,
    )
    records, audit = build_stratified_dataset(tmp_path, cfg, fonts_dir=PROJECT_ROOT / "fonts", show_progress=False)

    n_fonts = len(FREE_FONT_FAMILIES)
    n_math = len(MATH_SUBCATEGORIES)
    assert audit["passed"] is True, f"Audit failed: {audit}"
    assert audit["expected_strata_count"] == (n_fonts * 2 * 8) + (n_fonts * 2 * 8) + (n_math * 2 * 8)
    assert audit["missing_strata_per_split"] == {"train": 0, "val": 0, "test": 0}
    assert audit["image_hash_overlap"]["train_val"] == 0
    assert audit["image_hash_overlap"]["train_test"] == 0
    assert audit["target_text_leakage"]["text"] == {
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }
    assert audit["target_text_leakage"]["math"] == {
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }
    for sp in ("train", "val", "test"):
        assert audit["greek_symbol_coverage"][sp]["covered"] == len(ALL_GREEK_SYMBOLS)

    # Verify StratifiedBatchSampler mixes all 3 domains inside mini-batches
    train_recs = load_manifest(tmp_path / "manifest_train.csv")
    sampler = StratifiedBatchSampler(train_recs, batch_size=24, seed=42)
    batches = list(sampler)
    assert sum(len(b) for b in batches) == len(train_recs)
    # First batch must contain all 3 domains (text, greek, math)
    first_domains = {train_recs[i].domain for i in batches[0]}
    assert first_domains == {"text", "greek", "math"}

    # Adaptive reweighting updates weights cleanly and yields valid batches
    sampler.update_stratum_weights({train_recs[0].stratum_id: 0.9, train_recs[-1].stratum_id: 0.1}, alpha=0.5)
    sampler.set_epoch(1)
    batches_w = list(sampler)
    assert sum(len(b) for b in batches_w) == len(train_recs)
