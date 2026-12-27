"""Diagnostic visualization sheets for fonts, Greek/Math strata, training curves, and test heatmaps."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .config import ALL_STYLES, DEFAULT_FONT_SIZES, FREE_FONT_FAMILIES, MATH_SUBCATEGORIES, StyleSpec
from .corpus import generate_math_content
from .fonts import FontManager
from .metrics import PredictionItem
from .renderer import SampleRenderer
from .symbols import ALL_GREEK_SYMBOLS


def generate_font_style_matrix(
    output_path: Path,
    fonts_dir: Optional[Path] = None,
) -> Path:
    """Render a visual sheet showing all 5 free-license fonts x all 8 bold/italic/underline styles."""
    fm = FontManager(fonts_dir)
    renderer = SampleRenderer(fm, image_height=72, image_width=320)

    n_rows = len(FREE_FONT_FAMILIES)
    n_cols = len(ALL_STYLES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, max(9.5, 1.85 * n_rows)), dpi=140)
    fig.suptitle(
        f"{n_rows} Free-License Fonts x All 8 Combinations (Bold / Italic / Underline) + Norwegian & Greek",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    sample_text = "Æøå 42 αβΩ"
    for r, fam in enumerate(FREE_FONT_FAMILIES):
        for c, style in enumerate(ALL_STYLES):
            ax = axes[r, c]
            img = renderer.render_text(sample_text, fam.slug, size=24, style=style, augment=False)
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(style.label, fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{fam.name}\n({fam.category})", fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def generate_greek_and_math_showcase(
    output_path: Path,
    fonts_dir: Optional[Path] = None,
) -> Path:
    """Render a visual showcase of ALL 55 Greek symbols and all 6 2D Math categories across styles."""
    fm = FontManager(fonts_dir)
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    rng = random.Random(123)

    rows_data: List[tuple[str, Image.Image]] = []

    # 3 rows covering ALL 55 Greek symbols across styles
    greek_chunks = [
        ("Greek Upper (Α-Ω) [regular]", "".join(ALL_GREEK_SYMBOLS[:24]), ALL_STYLES[0]),
        ("Greek Lower (α-ω,ς) [bold+italic]", "".join(ALL_GREEK_SYMBOLS[24:49]), StyleSpec(True, True, False)),
        ("Greek Math Variants [bold+italic+under]", " ".join(ALL_GREEK_SYMBOLS[49:]), StyleSpec(True, True, True)),
    ]
    for title, text, style in greek_chunks:
        img = renderer.render_text(text, "DejaVuSans", size=20, style=style, augment=False)
        rows_data.append((title, img))

    # 2 examples per each of the 6 math subcategories with varying sizes & styles
    style_cycle = list(ALL_STYLES)
    size_cycle = list(DEFAULT_FONT_SIZES)
    font_cycle = [f.slug for f in FREE_FONT_FAMILIES]
    k = 0
    for subcat in MATH_SUBCATEGORIES:
        for j in range(2):
            style = style_cycle[k % len(style_cycle)]
            size = size_cycle[(k + 2) % len(size_cycle)]
            font = font_cycle[k % len(font_cycle)]
            content = generate_math_content(subcat, split="val", rng=rng, idx=k * 3 + j)
            assert content.math_node is not None
            img = renderer.render_math(content.math_node, font, size, style, augment=False)
            rows_data.append((f"{subcat} | {font} sz{size} | {style.label}", img))
            k += 1

    n_items = len(rows_data)
    ncols = 3
    nrows = (n_items + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 2.5 * nrows), dpi=140)
    axes_flat = axes.flatten()
    fig.suptitle(
        "ALL 55 Greek Symbols + 2D Math Expressions (Integrals, Double Integrals, Matrices, Vectors, Fractions)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    for idx, ax in enumerate(axes_flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if idx < n_items:
            title, img = rows_data[idx]
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=8.5)
        else:
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_training_curves(history_path: Path, output_path: Path) -> Path:
    """Plot training/validation loss, validation CER/TER/Exact Match, and per-domain Exact Match."""
    with Path(history_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    hist = data["history"]
    epochs = [h["epoch"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    fig.suptitle("Stratified OCR Training & Validation (Verifisering) Curves", fontsize=13, fontweight="bold")

    # Panel 1: Loss
    axes[0].plot(epochs, [h["train_loss"] for h in hist], label="Train Loss", marker="o", ms=3)
    axes[0].plot(epochs, [h["val_loss"] for h in hist], label="Val Loss", marker="s", ms=3)
    axes[0].set_title("Cross-Entropy + Aux Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Panel 2: Val CER / TER / Exact Match
    axes[1].plot(epochs, [h["val_cer"] for h in hist], label="Val CER", marker="o", ms=3)
    axes[1].plot(epochs, [h["val_ter"] for h in hist], label="Val TER", marker="s", ms=3)
    axes[1].plot(epochs, [h["val_exact_match"] for h in hist], label="Val Exact Match", marker="^", ms=3)
    axes[1].set_title("Validation OCR Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Rate (0..1)")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # Panel 3: Per-domain Exact Match
    for dom in ("text", "greek", "math"):
        vals = [h["val_domain_em"].get(dom, 0.0) for h in hist]
        axes[2].plot(epochs, vals, label=f"{dom.capitalize()} EM", marker="o", ms=3)
    axes[2].set_title("Validation Exact Match by Domain")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Exact Match Accuracy")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_strata_performance_dashboard(report: Dict[str, object], output_path: Path) -> Path:
    """Multi-panel heatmap & bar breakdown of test performance across fonts, styles, sizes, and math."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8), dpi=140)
    split_title = str(report.get("split", "test")).upper()
    overall = report["overall"]
    fig.suptitle(
        f"{split_title} Stratified Performance | TER={overall['ter']:.4f}, CER={overall['cer']:.4f}, "
        f"Exact Match={overall['exact_match']*100:.1f}%",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Font x Style Exact Match Heatmap
    fonts = [f.slug for f in FREE_FONT_FAMILIES]
    styles = [s.label for s in ALL_STYLES]
    fs_map: Dict[str, Dict[str, float]] = report["by_font_style"]  # type: ignore[assignment]
    mat1 = np.zeros((len(fonts), len(styles)), dtype=np.float32)
    for r, fn in enumerate(fonts):
        for c, st in enumerate(styles):
            mat1[r, c] = fs_map.get(f"{fn}|{st}", {}).get("exact_match", 0.0) * 100.0
    im1 = axes[0].imshow(mat1, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    axes[0].set_title("Exact Match (%) — Font x Style")
    axes[0].set_xticks(range(len(styles)))
    axes[0].set_xticklabels(styles, rotation=38, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(fonts)))
    axes[0].set_yticklabels(fonts, fontsize=9)
    for r in range(len(fonts)):
        for c in range(len(styles)):
            axes[0].text(c, r, f"{mat1[r, c]:.0f}", ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 2: Domain x Font Size Exact Match Heatmap
    domains = ["text", "greek", "math"]
    sizes = list(DEFAULT_FONT_SIZES)
    ds_map: Dict[str, Dict[str, float]] = report["by_domain_size"]  # type: ignore[assignment]
    mat2 = np.zeros((len(domains), len(sizes)), dtype=np.float32)
    for r, dom in enumerate(domains):
        for c, sz in enumerate(sizes):
            mat2[r, c] = ds_map.get(f"{dom}|sz{sz}", {}).get("exact_match", 0.0) * 100.0
    im2 = axes[1].imshow(mat2, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    axes[1].set_title("Exact Match (%) — Domain x Font Size")
    axes[1].set_xticks(range(len(sizes)))
    axes[1].set_xticklabels([f"{s}px" for s in sizes], fontsize=9)
    axes[1].set_yticks(range(len(domains)))
    axes[1].set_yticklabels([d.capitalize() for d in domains], fontsize=9)
    for r in range(len(domains)):
        for c in range(len(sizes)):
            axes[1].text(c, r, f"{mat2[r, c]:.1f}%", ha="center", va="center", fontsize=8.5, color="black")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Subcategory Exact Match & (1 - TER) bar chart
    sub_map: Dict[str, Dict[str, float]] = report["by_subcategory"]  # type: ignore[assignment]
    subcats = list(sub_map.keys())
    em_vals = [sub_map[k]["exact_match"] * 100.0 for k in subcats]
    tok_acc = [(1.0 - sub_map[k]["ter"]) * 100.0 for k in subcats]
    y_pos = np.arange(len(subcats))
    axes[2].barh(y_pos - 0.18, em_vals, height=0.35, label="Exact Match %", color="#2b8cbe")
    axes[2].barh(y_pos + 0.18, tok_acc, height=0.35, label="Token Acc (1-TER) %", color="#74c476")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(subcats, fontsize=8.5)
    axes[2].set_xlim(0, 108)
    axes[2].set_xlabel("Percentage (%)")
    axes[2].set_title("Performance by Text / Greek / Math Subcategory")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_prediction_gallery(
    data_dir: Path,
    predictions: Sequence[PredictionItem],
    output_path: Path,
    n_samples: int = 18,
    seed: int = 42,
) -> Path:
    """Render a visual gallery of held-out test images with Ground Truth vs OCR Prediction."""
    rng = random.Random(seed)
    # Sample balanced examples across text, greek, and every math subcategory
    by_sub: Dict[str, List[PredictionItem]] = {}
    for p in predictions:
        by_sub.setdefault(p.record.subcategory, []).append(p)
    selected: List[PredictionItem] = []
    sub_keys = sorted(by_sub.keys())
    idx = 0
    while len(selected) < min(n_samples, len(predictions)) and sub_keys:
        k = sub_keys[idx % len(sub_keys)]
        pool = by_sub[k]
        if pool:
            pick = pool[rng.randrange(len(pool))]
            if pick not in selected:
                selected.append(pick)
        idx += 1
        if idx > n_samples * 5:
            break

    ncols = 3
    nrows = max(1, (len(selected) + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 2.7 * nrows), dpi=140)
    axes_flat = np.atleast_1d(axes).flatten()
    fig.suptitle("Held-Out Test Predictions Gallery (Green = Exact Match, Red = Error)", fontsize=13, fontweight="bold")

    for i, ax in enumerate(axes_flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= len(selected):
            ax.axis("off")
            continue
        item = selected[i]
        img = Image.open(Path(data_dir) / item.record.image_relpath).convert("L")
        ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
        ok = item.prediction == item.record.target_text
        color = "#1b7837" if ok else "#b2182b"
        gt = item.record.target_text[:42]
        pr = item.prediction[:42]
        ax.set_title(
            f"[{item.record.subcategory} | {item.record.font} sz{item.record.size} {item.record.style_label}]\n"
            f"GT: {gt}\nPR: {pr}",
            fontsize=7.5,
            color=color,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_self_feedback_curves(history_path: Path, output_path: Path) -> Path:
    """Plot closed-loop self-feedback progression: probe accuracy, self-correction rate, and val metrics."""
    with Path(history_path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    base = data["baseline_val"]
    rounds = data["rounds"]
    xs = [0] + [r["round"] for r in rounds]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=140)
    fig.suptitle(
        "Closed-Loop Self-Feedback OCR Training (Generate -> Render -> OCR -> Verify -> Learn)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Probe Exact Match & Immediate Self-Correction Rate
    r_nums = [r["round"] for r in rounds]
    axes[0].plot(r_nums, [r["probe_exact_match"] * 100.0 for r in rounds], label="Probe Exact Match %", marker="o")
    axes[0].plot(r_nums, [r["self_correction_rate"] * 100.0 for r in rounds], label="Self-Correction Rate %", marker="s")
    axes[0].set_title("Self-Audit & Immediate Error Correction")
    axes[0].set_xlabel("Self-Feedback Round")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Panel 2: Fixed Validation CER, TER & Exact Match (Round 0 = Baseline)
    val_cer = [base["cer"] * 100.0] + [r["val_cer"] * 100.0 for r in rounds]
    val_ter = [base["ter"] * 100.0] + [r["val_ter"] * 100.0 for r in rounds]
    val_em = [base["exact_match"] * 100.0] + [r["val_exact_match"] * 100.0 for r in rounds]
    ax2_r = axes[1].twinx()
    l1 = axes[1].plot(xs, val_cer, label="Val CER (%)", color="#d95f02", marker="o")
    l2 = axes[1].plot(xs, val_ter, label="Val TER (%)", color="#7570b3", marker="s")
    l3 = ax2_r.plot(xs, val_em, label="Val Exact Match (%)", color="#1b9e77", marker="^")
    axes[1].set_title("Fixed Validation Set (3,120 Unseen Samples)")
    axes[1].set_xlabel("Round (0 = Pre-Feedback Baseline)")
    axes[1].set_ylabel("Error Rate (%)")
    ax2_r.set_ylabel("Exact Match (%)")
    axes[1].grid(alpha=0.3)
    lines = l1 + l2 + l3
    axes[1].legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)

    # Panel 3: Per-domain Validation Exact Match
    for dom in ("text", "greek", "math"):
        b_em = base.get("by_domain_em", {}).get(dom, 0.0) * 100.0
        vals = [b_em] + [r["val_domain_em"].get(dom, 0.0) * 100.0 for r in rounds]
        axes[2].plot(xs, vals, label=f"{dom.capitalize()} EM %", marker="o")
    axes[2].set_title("Validation Exact Match by Domain")
    axes[2].set_xlabel("Round (0 = Pre-Feedback Baseline)")
    axes[2].set_ylabel("Exact Match (%)")
    axes[2].set_ylim(50, 100)
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
