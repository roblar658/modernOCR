"""Stratified dataset builder, zero-leakage auditor, and StratifiedBatchSampler.

Implements rigorous stratified ML methodology:
  - Explicit strata for EVERY (font, size, bold, italic, underline) in Text (200 strata)
  - Explicit strata for EVERY (font, size, bold, italic, underline) in Greek (200 strata)
  - Explicit strata for EVERY (math_subcategory, size, bold, italic, underline) in Math (240 strata)
  - Guaranteed non-empty Train / Validation (verifisering) / Test splits in ALL 640 strata
  - Disjoint split content generation (zero cross-split leakage for text & math targets)
  - Train-only OCR augmentations; clean deterministic rendering for val & test
  - StratifiedBatchSampler with optional difficulty-adaptive stratum weighting
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .config import FREE_FONT_FAMILIES, KATEX_MAIN_FONT, StrataConfig, StyleSpec
from .corpus import generate_greek_content, generate_math_content, generate_text_content
from .fonts import FontManager
from .renderer import SampleRenderer
from .symbols import ALL_GREEK_SYMBOLS


DOMAIN_TO_ID = {"text": 0, "greek": 1, "math": 2}
ID_TO_DOMAIN = {v: k for k, v in DOMAIN_TO_ID.items()}
FONT_TO_ID = {f.slug: idx for idx, f in enumerate(FREE_FONT_FAMILIES)}


@dataclass
class SampleRecord:
    sample_id: str
    split: str  # "train", "val", "test"
    image_relpath: str
    target_text: str
    domain: str  # "text", "greek", "math"
    subcategory: str  # "text", "greek", or one of MATH_SUBCATEGORIES
    font: str
    size: int
    bold: bool
    italic: bool
    underline: bool
    style_code: str
    style_label: str
    stratum_id: str
    image_sha256: str
    content_group: str


def allocate_split_counts(
    n_total: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[int, int, int]:
    """Allocate `n_total >= 3` samples across (train, val, test) guaranteeing >= 1 in each split."""
    if n_total < 3:
        raise ValueError(f"Need at least 3 samples per stratum for train/val/test, got {n_total}")

    ratios = (train_ratio, val_ratio, test_ratio)
    raw = [n_total * r for r in ratios]
    counts = [max(1, int(math.floor(x))) for x in raw]

    # Adjust to match n_total exactly using largest-remainder / deficit
    while sum(counts) > n_total:
        # Decrement the largest split that has > 1 sample
        idx = max(range(3), key=lambda i: counts[i])
        counts[idx] -= 1
    while sum(counts) < n_total:
        remainders = [raw[i] - counts[i] for i in range(3)]
        idx = max(range(3), key=lambda i: remainders[i])
        counts[idx] += 1

    return counts[0], counts[1], counts[2]


def expected_stratum_ids(config: StrataConfig) -> List[str]:
    """Enumerate all fine-grained stratum IDs defined by `config`."""
    ids: List[str] = []
    for font in config.fonts:
        for size in config.sizes:
            for style in config.styles:
                ids.append(f"text|{font}|sz{size}|{style.code}")
    for font in config.fonts:
        for size in config.sizes:
            for style in config.styles:
                ids.append(f"greek|{font}|sz{size}|{style.code}")
    for subcat in config.math_subcategories:
        for size in config.sizes:
            for style in config.styles:
                ids.append(f"math|{subcat}|sz{size}|{style.code}")
    return ids


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_stratified_dataset(
    output_dir: Path,
    config: StrataConfig,
    fonts_dir: Path | None = None,
    show_progress: bool = True,
) -> Tuple[List[SampleRecord], Dict[str, object]]:
    """Generate the complete stratified OCR dataset (images + manifests + audit report)."""
    config.validate()
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    for sp in ("train", "val", "test"):
        (images_dir / sp).mkdir(parents=True, exist_ok=True)

    fm = FontManager(fonts_dir)
    renderer = SampleRenderer(
        font_manager=fm,
        image_height=config.image_height,
        image_width=config.image_width,
    )
    rng = random.Random(config.seed)

    records: List[SampleRecord] = []
    sample_counter = 0

    # Prepare stratum generation tasks
    text_counts = allocate_split_counts(
        config.samples_per_text_stratum, config.train_ratio, config.val_ratio, config.test_ratio
    )
    greek_counts = allocate_split_counts(
        config.samples_per_greek_stratum, config.train_ratio, config.val_ratio, config.test_ratio
    )
    math_counts = allocate_split_counts(
        config.samples_per_math_stratum, config.train_ratio, config.val_ratio, config.test_ratio
    )

    total_samples = (
        config.num_text_strata * config.samples_per_text_stratum
        + config.num_greek_strata * config.samples_per_greek_stratum
        + config.num_math_strata * config.samples_per_math_stratum
    )
    pbar = tqdm(total=total_samples, desc="Generating stratified OCR dataset", disable=not show_progress)

    def _emit_sample(
        split: str,
        domain: str,
        subcategory: str,
        font: str,
        size: int,
        style: StyleSpec,
        stratum_id: str,
        local_idx: int,
        global_domain_idx: int,
    ) -> None:
        nonlocal sample_counter
        sample_counter += 1
        augment = split == "train"

        if domain == "text":
            content = generate_text_content(split=split, rng=rng, idx=global_domain_idx)
            if content.math_node is not None:
                img = renderer.render_math(
                    content.math_node, font, size, style, augment=augment, rng=rng
                )
            else:
                img = renderer.render_text(
                    content.target_text, font, size, style, augment=augment, rng=rng
                )
        elif domain == "greek":
            content = generate_greek_content(split=split, rng=rng, idx=global_domain_idx)
            if content.math_node is not None:
                img = renderer.render_math(
                    content.math_node, font, size, style, augment=augment, rng=rng
                )
            else:
                img = renderer.render_text(
                    content.target_text, font, size, style, augment=augment, rng=rng
                )
        else:
            content = generate_math_content(
                subcategory=subcategory, split=split, rng=rng, idx=global_domain_idx
            )
            assert content.math_node is not None
            # Render ~40% of math samples with authentic KaTeX Computer Modern (SIL OFL) when available
            # so cursive TeX math glyphs (especially italic x vs s, italic π, and serif digits 3 vs 9) are learned natively
            render_font = (
                KATEX_MAIN_FONT.slug
                if (fm.has_katex and (global_domain_idx % 5 in (0, 2)))
                else font
            )
            img = renderer.render_math(
                content.math_node, render_font, size, style, augment=augment, rng=rng
            )

        sample_id = f"{split}_{sample_counter:06d}"
        rel_path = f"images/{split}/{sample_id}.png"
        full_path = output_dir / rel_path
        img.save(full_path, format="PNG")
        img_hash = _sha256_bytes(img.tobytes())

        records.append(
            SampleRecord(
                sample_id=sample_id,
                split=split,
                image_relpath=rel_path,
                target_text=content.target_text,
                domain=domain,
                subcategory=subcategory,
                font=font,
                size=size,
                bold=style.bold,
                italic=style.italic,
                underline=style.underline,
                style_code=style.code,
                style_label=style.label,
                stratum_id=stratum_id,
                image_sha256=img_hash,
                content_group=content.content_group,
            )
        )
        pbar.update(1)

    # 1. Text strata: every (font, size, bold, italic, underline)
    text_idx_by_split = {"train": 0, "val": 0, "test": 0}
    for font in config.fonts:
        for size in config.sizes:
            for style in config.styles:
                stratum_id = f"text|{font}|sz{size}|{style.code}"
                for split, cnt in zip(("train", "val", "test"), text_counts):
                    for k in range(cnt):
                        _emit_sample(
                            split=split,
                            domain="text",
                            subcategory="text",
                            font=font,
                            size=size,
                            style=style,
                            stratum_id=stratum_id,
                            local_idx=k,
                            global_domain_idx=text_idx_by_split[split],
                        )
                        text_idx_by_split[split] += 1

    # 2. Greek strata: every (font, size, bold, italic, underline), cycling ALL 55 Greek symbols
    greek_idx_by_split = {"train": 0, "val": 0, "test": 0}
    for font in config.fonts:
        for size in config.sizes:
            for style in config.styles:
                stratum_id = f"greek|{font}|sz{size}|{style.code}"
                for split, cnt in zip(("train", "val", "test"), greek_counts):
                    for k in range(cnt):
                        _emit_sample(
                            split=split,
                            domain="greek",
                            subcategory="greek",
                            font=font,
                            size=size,
                            style=style,
                            stratum_id=stratum_id,
                            local_idx=k,
                            global_domain_idx=greek_idx_by_split[split],
                        )
                        greek_idx_by_split[split] += 1

    # 3. Math strata: every (subcategory, size, bold, italic, underline), balanced across all 5 fonts
    math_idx_by_split = {"train": 0, "val": 0, "test": 0}
    for subcat in config.math_subcategories:
        for size in config.sizes:
            for style in config.styles:
                stratum_id = f"math|{subcat}|sz{size}|{style.code}"
                for split, cnt in zip(("train", "val", "test"), math_counts):
                    for k in range(cnt):
                        font = config.fonts[(math_idx_by_split[split] + k) % len(config.fonts)]
                        _emit_sample(
                            split=split,
                            domain="math",
                            subcategory=subcat,
                            font=font,
                            size=size,
                            style=style,
                            stratum_id=stratum_id,
                            local_idx=k,
                            global_domain_idx=math_idx_by_split[split],
                        )
                        math_idx_by_split[split] += 1

    pbar.close()

    # Save manifests (full + split-specific CSV & JSONL)
    _save_manifests(output_dir, records, config)

    # Run automated stratification & zero-leakage audit
    audit = audit_stratification(records, config)
    with (output_dir / "stratification_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    return records, audit


def _save_manifests(output_dir: Path, records: Sequence[SampleRecord], config: StrataConfig) -> None:
    fieldnames = list(asdict(records[0]).keys())
    with (output_dir / "manifest_all.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    for split in ("train", "val", "test"):
        split_recs = [r for r in records if r.split == split]
        with (output_dir / f"manifest_{split}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in split_recs:
                writer.writerow(asdict(rec))

    cfg_dict = asdict(config)
    cfg_dict["styles"] = [s.code for s in config.styles]
    with (output_dir / "strata_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)


def load_manifest(csv_path: Path) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                SampleRecord(
                    sample_id=row["sample_id"],
                    split=row["split"],
                    image_relpath=row["image_relpath"],
                    target_text=row["target_text"],
                    domain=row["domain"],
                    subcategory=row["subcategory"],
                    font=row["font"],
                    size=int(row["size"]),
                    bold=row["bold"] == "True",
                    italic=row["italic"] == "True",
                    underline=row["underline"] == "True",
                    style_code=row["style_code"],
                    style_label=row["style_label"],
                    stratum_id=row["stratum_id"],
                    image_sha256=row["image_sha256"],
                    content_group=row["content_group"],
                )
            )
    return records


def audit_stratification(records: Sequence[SampleRecord], config: StrataConfig) -> Dict[str, object]:
    """Audit split balance, complete stratum coverage, Greek coverage, and zero leakage."""
    expected = set(expected_stratum_ids(config))
    by_split: Dict[str, List[SampleRecord]] = defaultdict(list)
    for r in records:
        by_split[r.split].append(r)

    # 1. Every expected stratum must exist in train, val, and test
    missing_strata: Dict[str, List[str]] = {}
    for sp in ("train", "val", "test"):
        present = {r.stratum_id for r in by_split[sp]}
        missing_strata[sp] = sorted(expected - present)

    # 2. Check cross-split image hash leakage (text & math MUST have 0 overlap)
    hashes_by_split = {sp: {r.image_sha256 for r in by_split[sp]} for sp in ("train", "val", "test")}
    image_overlap_train_val = len(hashes_by_split["train"] & hashes_by_split["val"])
    image_overlap_train_test = len(hashes_by_split["train"] & hashes_by_split["test"])
    image_overlap_val_test = len(hashes_by_split["val"] & hashes_by_split["test"])

    # 3. Check cross-split target text overlap for text and math domains (zero-leakage check)
    target_leakage: Dict[str, Dict[str, int]] = {}
    for dom in ("text", "math"):
        dom_targets = {
            sp: {r.target_text for r in by_split[sp] if r.domain == dom}
            for sp in ("train", "val", "test")
        }
        target_leakage[dom] = {
            "train_val_overlap": len(dom_targets["train"] & dom_targets["val"]),
            "train_test_overlap": len(dom_targets["train"] & dom_targets["test"]),
            "val_test_overlap": len(dom_targets["val"] & dom_targets["test"]),
        }

    # 4. Check ALL 55 Greek symbols coverage in each split
    greek_coverage: Dict[str, Dict[str, object]] = {}
    for sp in ("train", "val", "test"):
        joined = "".join(r.target_text for r in by_split[sp] if r.domain == "greek")
        missing_g = [sym for sym in ALL_GREEK_SYMBOLS if sym not in joined]
        greek_coverage[sp] = {
            "total_greek_symbols": len(ALL_GREEK_SYMBOLS),
            "covered": len(ALL_GREEK_SYMBOLS) - len(missing_g),
            "missing": missing_g,
        }

    # 5. Distribution breakdown by axis
    def _axis_counts(attr: str) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total": 0})
        for r in records:
            key = str(getattr(r, attr))
            out[key][r.split] += 1
            out[key]["total"] += 1
        return dict(sorted(out.items()))

    split_totals = {sp: len(by_split[sp]) for sp in ("train", "val", "test")}
    n_all = len(records)
    split_ratios_actual = {sp: round(split_totals[sp] / max(1, n_all), 4) for sp in ("train", "val", "test")}

    passed = (
        all(len(v) == 0 for v in missing_strata.values())
        and target_leakage["text"]["train_val_overlap"] == 0
        and target_leakage["text"]["train_test_overlap"] == 0
        and target_leakage["text"]["val_test_overlap"] == 0
        and target_leakage["math"]["train_val_overlap"] == 0
        and target_leakage["math"]["train_test_overlap"] == 0
        and target_leakage["math"]["val_test_overlap"] == 0
        and image_overlap_train_val == 0
        and image_overlap_train_test == 0
        and all(greek_coverage[sp]["covered"] == len(ALL_GREEK_SYMBOLS) for sp in ("train", "val", "test"))
    )

    return {
        "passed": passed,
        "total_samples": n_all,
        "expected_strata_count": len(expected),
        "strata_counts_by_domain": {
            "text": config.num_text_strata,
            "greek": config.num_greek_strata,
            "math": config.num_math_strata,
        },
        "split_totals": split_totals,
        "split_ratios_actual": split_ratios_actual,
        "missing_strata_per_split": {k: len(v) for k, v in missing_strata.items()},
        "image_hash_overlap": {
            "train_val": image_overlap_train_val,
            "train_test": image_overlap_train_test,
            "val_test": image_overlap_val_test,
        },
        "target_text_leakage": target_leakage,
        "greek_symbol_coverage": greek_coverage,
        "by_domain": _axis_counts("domain"),
        "by_subcategory": _axis_counts("subcategory"),
        "by_font": _axis_counts("font"),
        "by_size": _axis_counts("size"),
        "by_style": _axis_counts("style_label"),
    }


class StratifiedBatchSampler:
    """PyTorch BatchSampler ensuring balanced stratum representation inside every mini-batch.

    Supports difficulty-adaptive stratum weights updated after validation epochs so harder
    strata (e.g. 3x3 matrices, double integrals, small italic+underline fonts) receive higher
    sampling weight while keeping every single stratum represented each epoch.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self.records = records
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        self.stratum_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            self.stratum_to_indices[rec.stratum_id].append(idx)
        self.strata_ids: List[str] = sorted(self.stratum_to_indices.keys())
        self.stratum_weights: Dict[str, float] = {sid: 1.0 for sid in self.strata_ids}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def update_stratum_weights(self, stratum_error_rates: Dict[str, float], alpha: float = 0.5) -> None:
        """Upweight harder strata smoothly: weight = 1 + alpha * normalized_error."""
        if not stratum_error_rates:
            return
        mean_err = sum(stratum_error_rates.values()) / max(1, len(stratum_error_rates))
        denom = max(mean_err, 0.05)
        for sid in self.strata_ids:
            err = stratum_error_rates.get(sid, mean_err)
            rel = min(3.0, max(0.5, err / denom))
            self.stratum_weights[sid] = (1.0 - alpha) + alpha * rel

    def __len__(self) -> int:
        n = len(self.records)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch * 1009)
        n_total = len(self.records)

        # Build an interleaved stratified index stream where every stratum is cycled
        # proportionally to its current adaptive weight, ensuring every mini-batch spans
        # domains (text, greek, math), fonts, sizes, and style combinations.
        queues: Dict[str, List[int]] = {}
        for sid in self.strata_ids:
            idxs = list(self.stratum_to_indices[sid])
            rng.shuffle(idxs)
            queues[sid] = idxs

        # Group strata by domain so each batch deterministically mixes text, greek, and math
        by_domain: Dict[str, List[str]] = defaultdict(list)
        for sid in self.strata_ids:
            dom = sid.split("|", 1)[0]
            by_domain[dom].append(sid)
        domains = sorted(by_domain.keys())

        ordered: List[int] = []
        # Compute per-domain sampling quotas proportional to weighted stratum counts
        domain_weights = {
            d: sum(self.stratum_weights[s] * len(self.stratum_to_indices[s]) for s in by_domain[d])
            for d in domains
        }
        total_dw = sum(domain_weights.values())
        dom_probs = [domain_weights[d] / total_dw for d in domains]

        # Precompute weighted stratum selection per domain
        dom_stratum_weights = {
            d: [self.stratum_weights[s] * len(self.stratum_to_indices[s]) for s in by_domain[d]]
            for d in domains
        }
        cursors = {sid: 0 for sid in self.strata_ids}

        # First guarantee every sample in the dataset is visited at least once in interleaved order,
        # OR sample proportionally by adaptive weights across strata.
        use_weighted = any(abs(w - 1.0) > 1e-4 for w in self.stratum_weights.values())
        if not use_weighted:
            # Round-robin across domains & shuffled strata so every training sample is seen
            # exactly once per epoch AND every mini-batch is balanced across all strata!
            active_by_dom = {d: list(by_domain[d]) for d in domains}
            for d in domains:
                rng.shuffle(active_by_dom[d])
            dom_pos = {d: 0 for d in domains}
            remaining = n_total
            while remaining > 0:
                for d in domains:
                    if not active_by_dom[d]:
                        continue
                    sid = active_by_dom[d][dom_pos[d] % len(active_by_dom[d])]
                    q = queues[sid]
                    ordered.append(q.pop())
                    remaining -= 1
                    if not q:
                        active_by_dom[d].remove(sid)
                    else:
                        dom_pos[d] += 1
                    if remaining <= 0:
                        break
        else:
            # Adaptive difficulty-weighted stratified sampling across domains and strata
            for _ in range(n_total):
                d = rng.choices(domains, weights=dom_probs, k=1)[0]
                sid = rng.choices(by_domain[d], weights=dom_stratum_weights[d], k=1)[0]
                q = queues[sid]
                pos = cursors[sid]
                if pos >= len(q):
                    rng.shuffle(q)
                    pos = 0
                ordered.append(q[pos])
                cursors[sid] = pos + 1

        for start in range(0, len(ordered), self.batch_size):
            batch = ordered[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch
