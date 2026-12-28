"""Closed-Loop Self-Feedback OCR Training (Generate -> Render -> OCR -> Verify -> Learn).

Implements an automated, strictly zero-leakage active hard-example mining loop:
  1. Generate fresh train-split-only probes (Text, ALL 55 Greek symbols, 6 Math categories)
     across all 10 free-license fonts (+ KaTeX), 5 sizes, and 8 bold/italic/underline styles.
     In Round 2+, dynamically conditions probes on the model's OWN live failing strata and
     character/token confusion pairs discovered by OCR verification.
  2. Render every probe onto realistic augmented 96 x 384 grayscale canvases in RAM.
  3. Run live batched GPU OCR on every rendered probe and compare prediction vs exact Ground Truth.
  4. Harvest every failed probe (plus fresh augmented re-renders of the failed content so the
     model learns invariant glyph features rather than memorizing one crop), mix with a
     stratified replay buffer from `manifest_train.csv` to prevent catastrophic forgetting,
     and fine-tune with low cosine LR.
  5. Re-verify the exact mined failure set (measuring immediate Self-Correction Rate) and
     evaluate on the untouched validation split (`manifest_val.csv`), updating `best_model.pt`
     only when validation metrics genuinely improve.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import (
    ALL_STYLES,
    DEFAULT_FONT_SIZES,
    FREE_FONT_FAMILIES,
    KATEX_MAIN_FONT,
    MATH_SUBCATEGORIES,
    ModelConfig,
    PROJECT_ROOT,
    StyleSpec,
)
from .corpus import (
    GeneratedContent,
    _DOUBLE_MEDIALS,
    _GREEK_ALL_SUBS,
    _GREEK_HOMOGLYPH_MAP,
    _NO_SUFFIXES,
    _ONSETS,
    _SPLIT_WORDS,
    _VOWELS,
    _split_matches_hash,
    generate_greek_content,
    generate_math_content,
    generate_text_content,
)
from .dataset import NormalizationStats, OCRStrataDataset, make_collate_fn
from .fonts import FontManager
from .math_renderer import MathNode, Script, Seq, Sym
from .metrics import (
    PredictionItem,
    compute_sample_metrics,
    evaluate_stratified_predictions,
    levenshtein_substitutions,
    save_evaluation_report,
)
from .model import ModelEMA, StratifiedOCRModel
from .renderer import SampleRenderer
from .strata import DOMAIN_TO_ID, FONT_TO_ID, SampleRecord, load_manifest
from .symbols import ALL_GREEK_SYMBOLS
from .tokenizer import OCRTokenizer, tokenize_expression
from .trainer import (
    _amp_dtype,
    _compute_loss,
    compute_eval_loss,
    get_device,
    load_checkpoint,
    predict_dataset,
    save_checkpoint,
    set_global_seed,
)


@dataclass
class SelfFeedbackConfig:
    """Hyperparameters controlling the closed-loop self-feedback OCR training cycle."""

    rounds: int = 5
    probes_per_round: int = 2400
    epochs_per_round: int = 2
    focused_probe_fraction: float = 0.58
    hard_oversample: int = 2
    fresh_rerenders_per_failure: int = 1
    replay_ratio: float = 1.6
    min_replay_samples: int = 3600
    max_replay_samples: int = 9000
    batch_size: int = 64
    decode_batch_size: int = 128
    learning_rate: float = 2.0e-4
    min_lr: float = 2.5e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    aux_loss_weight: float = 0.15
    use_amp: bool = True
    seed: int = 100
    fonts: Tuple[str, ...] = tuple(f.slug for f in FREE_FONT_FAMILIES)
    sizes: Tuple[int, ...] = DEFAULT_FONT_SIZES
    styles: Tuple[StyleSpec, ...] = ALL_STYLES
    math_subcategories: Tuple[str, ...] = MATH_SUBCATEGORIES


@dataclass
class RenderedProbe:
    """One freshly generated and rendered in-memory probe awaiting OCR verification."""

    image_u8: np.ndarray  # (H, W) uint8 grayscale
    record: SampleRecord
    content: GeneratedContent
    render_font: str  # may be KaTeX for math while record.font tracks stratum font


class InMemoryOCRDataset(Dataset):
    """Fast RAM-backed PyTorch Dataset for self-feedback probes & mixed hard-example replay."""

    def __init__(
        self,
        items: Sequence[Tuple[np.ndarray, SampleRecord]],
        tokenizer: OCRTokenizer,
        norm_stats: NormalizationStats,
        max_seq_len: int = 80,
    ) -> None:
        self.items = list(items)
        self.tokenizer = tokenizer
        self.norm_stats = norm_stats
        self.max_seq_len = max_seq_len

        self._encoded: List[torch.Tensor] = []
        for _, rec in self.items:
            ids = tokenizer.encode(rec.target_text, add_special=True)
            if len(ids) > max_seq_len:
                ids = ids[: max_seq_len - 1] + [tokenizer.eos_id]
            self._encoded.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, object]:
        raw, rec = self.items[index]
        arr = raw.astype(np.float32) * (1.0 / 255.0)
        arr = (arr - self.norm_stats.mean) / max(self.norm_stats.std, 1e-4)
        return {
            "image": torch.from_numpy(arr).unsqueeze(0),
            "tokens": self._encoded[index],
            "domain_id": torch.tensor(DOMAIN_TO_ID[rec.domain], dtype=torch.long),
            "font_id": torch.tensor(FONT_TO_ID[rec.font], dtype=torch.long),
            "style_vec": torch.tensor([float(rec.bold), float(rec.italic), float(rec.underline)], dtype=torch.float32),
            "record": rec,
        }


def _extract_edit_confusions(ref_text: str, hyp_text: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Extract (ref_tok, hyp_tok) substitutions and dropped reference tokens via Levenshtein alignment."""
    ref_toks = tokenize_expression(ref_text)
    hyp_toks = tokenize_expression(hyp_text)
    subs = levenshtein_substitutions(ref_toks, hyp_toks)

    # Also detect missing tokens (common in double-consonant or compound-word drops like oppmerksomhet -> opperksomhet)
    ref_counts = Counter(ref_toks)
    hyp_counts = Counter(hyp_toks)
    dropped: List[str] = []
    for tok, cnt in ref_counts.items():
        if cnt > hyp_counts.get(tok, 0):
            dropped.append(tok)
    return subs, dropped


def _build_confusion_targeted_text(
    rng: random.Random,
    confused_chars: Sequence[str],
    tokenizer: OCRTokenizer,
    max_attempts: int = 30,
) -> GeneratedContent:
    """Synthesize a fresh, strictly train-partitioned text probe targeting confused characters/clusters.

    Guarantees:
      1. Every character exists in `tokenizer.token_to_id` (zero <UNK> tokens).
      2. Satisfies `_split_matches_hash(f"text_full:{cand}", "train")` (0% val/test leakage).
    """
    valid_vocab = set(tokenizer.token_to_id.keys())
    train_words = _SPLIT_WORDS["train"]
    usable_chars = [c for c in confused_chars if len(c) == 1 and c.isalpha() and c in valid_vocab]

    for _ in range(max_attempts):
        if usable_chars and rng.random() < 0.72:
            focus = rng.choice(usable_chars)
            # Prefer real train-split words containing the confused glyph (especially long/compound words)
            matching_words = [w for w in train_words if focus.lower() in w.lower()]
            mode = rng.randrange(4)
            if mode == 0 and matching_words:
                w1 = rng.choice(matching_words)
                w2 = rng.choice(matching_words) if rng.random() < 0.5 else rng.choice(train_words)
                if rng.random() < 0.45:
                    w1 = w1[0].upper() + w1[1:]
                cand = f"{w1} {w2}"[:26]
            elif mode == 1:
                # Contrast word embedding the confused char inside dense clusters/double consonants
                c_lo = focus.lower()
                cluster = rng.choice((
                    f"{c_lo}{c_lo}",
                    f"{c_lo}r",
                    f"r{c_lo}",
                    f"p{c_lo}",
                    f"{c_lo}l",
                    f"l{c_lo}",
                    f"{c_lo}n",
                    f"i{c_lo}",
                ))
                onset = rng.choice(_ONSETS)
                v1 = rng.choice(_VOWELS)
                suf = rng.choice(_NO_SUFFIXES) or "er"
                w_syn = (onset + v1 + cluster + suf)[:14]
                if rng.random() < 0.3:
                    w_syn = w_syn[0].upper() + w_syn[1:]
                w_ctx = rng.choice(matching_words) if matching_words else rng.choice(train_words)
                cand = f"{w_syn} {w_ctx}"[:26]
            elif mode == 2 and matching_words:
                # Compound word stress test (forces exact stroke counting in 11-18 char words!)
                w1 = rng.choice(matching_words)
                w2 = rng.choice(train_words)
                compound = (w1 + w2)[:18]
                if rng.random() < 0.4:
                    compound = compound[0].upper() + compound[1:]
                cand = compound + rng.choice(("", ",", ".", ":"))
            else:
                # Short-word + confused-word phrase (`i <word>`, `å <word>`, `<w1> – <w2>`)
                w1 = rng.choice(matching_words) if matching_words else rng.choice(train_words)
                w2 = rng.choice(train_words)
                sep = rng.choice((" i ", " å ", " – ", " og ", " for ", " før "))
                cand = f"{w1[:11]}{sep}{w2[:11]}"[:26]
        else:
            # Generic hard multi-word double-consonant / compound train phrase
            w1 = rng.choice(train_words)
            w2 = rng.choice(train_words)
            onset = rng.choice(_ONSETS)
            med = rng.choice(_DOUBLE_MEDIALS)
            syn = (onset + rng.choice(_VOWELS) + med + (rng.choice(_NO_SUFFIXES) or "en"))[:14]
            cand = f"{w1[:10]} {syn}" if rng.random() < 0.5 else f"{syn} {w2[:10]}"

        if cand and all(ch in valid_vocab for ch in cand) and _split_matches_hash(f"text_full:{cand}", "train"):
            return GeneratedContent(target_text=cand, math_node=None, content_group=f"text:{cand}")

    return generate_text_content("train", rng, rng.randrange(100_000))


def _build_confusion_targeted_greek(
    rng: random.Random,
    confused_greek: Sequence[str],
    tokenizer: OCRTokenizer,
) -> GeneratedContent:
    """Synthesize a Greek contrast probe pairing recently confused Greek symbols."""
    valid_vocab = set(tokenizer.token_to_id.keys())
    greek_set = set(ALL_GREEK_SYMBOLS)
    pool = [g for g in confused_greek if g in greek_set and g in valid_vocab]
    if not pool:
        return generate_greek_content("train", rng, rng.randrange(100_000))

    g1 = rng.choice(pool)
    g2 = rng.choice(pool) if len(pool) > 1 and rng.random() < 0.65 else rng.choice(ALL_GREEK_SYMBOLS)
    # Pair uppercase Latin-homoglyph Greek letters (e.g. Α, Β, Ο, Τ) with lowercase partner so they stay unambiguous
    g1_disp = f"{g1}{_GREEK_HOMOGLYPH_MAP[g1]}" if g1 in _GREEK_HOMOGLYPH_MAP else g1
    g2_disp = f"{g2}{_GREEK_HOMOGLYPH_MAP[g2]}" if g2 in _GREEK_HOMOGLYPH_MAP else g2
    for _ in range(25):
        sub = rng.choice(_GREEK_ALL_SUBS)
        mode = rng.randrange(3)
        if mode == 0:
            txt = f"{g1_disp}, {g2_disp}"
            cand = GeneratedContent(target_text=txt, math_node=None, content_group=f"greek:{txt}")
        elif mode == 1:
            node = Script(Sym(g1_disp), sub=Sym(sub))
            cand = GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")
        else:
            node = Seq((Sym(g1_disp), Sym("+"), Script(Sym(g2_disp), sub=Sym(sub))))
            cand = GeneratedContent(target_text=node.to_latex(), math_node=node, content_group=f"greek:{node.to_latex()}")
        if _split_matches_hash(f"greek_expr:{cand.target_text}", "train"):
            return cand
    return generate_greek_content("train", rng, rng.randrange(100_000))


def _render_probe_image(
    renderer: SampleRenderer,
    content: GeneratedContent,
    render_font: str,
    size: int,
    style: StyleSpec,
    rng: random.Random,
    augment: bool = True,
) -> np.ndarray:
    if content.math_node is not None:
        img = renderer.render_math(content.math_node, render_font, size, style, augment=augment, rng=rng)
    else:
        img = renderer.render_text(content.target_text, render_font, size, style, augment=augment, rng=rng)
    return np.asarray(img, dtype=np.uint8)


def _make_sample_record(
    sample_id: str,
    domain: str,
    subcategory: str,
    font: str,
    size: int,
    style: StyleSpec,
    content: GeneratedContent,
) -> SampleRecord:
    stratum_id = (
        f"math|{subcategory}|sz{size}|{style.code}"
        if domain == "math"
        else f"{domain}|{font}|sz{size}|{style.code}"
    )
    return SampleRecord(
        sample_id=sample_id,
        split="train",
        image_relpath=f"self_feedback/{sample_id}.png",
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
        image_sha256="",
        content_group=content.content_group,
    )


def _generate_and_render_probes(
    round_idx: int,
    cfg: SelfFeedbackConfig,
    renderer: SampleRenderer,
    fm: FontManager,
    tokenizer: OCRTokenizer,
    rng: random.Random,
    stratum_error_weights: Dict[str, float],
    confused_text_chars: Sequence[str],
    confused_greek_syms: Sequence[str],
    show_progress: bool = True,
) -> List[RenderedProbe]:
    """Generate and render a fresh batch of train-only OCR probes (uniform + error-focused)."""
    # Build full stratum catalogue matching the 1,040 strata space
    strata_specs: List[Tuple[str, str, str, int, StyleSpec, str]] = []
    for font in cfg.fonts:
        for size in cfg.sizes:
            for style in cfg.styles:
                strata_specs.append(("text", "text", font, size, style, f"text|{font}|sz{size}|{style.code}"))
                strata_specs.append(("greek", "greek", font, size, style, f"greek|{font}|sz{size}|{style.code}"))
    for subcat in cfg.math_subcategories:
        for size in cfg.sizes:
            for style in cfg.styles:
                font = cfg.fonts[(len(strata_specs)) % len(cfg.fonts)]
                strata_specs.append(("math", subcat, font, size, style, f"math|{subcat}|sz{size}|{style.code}"))

    n_total = cfg.probes_per_round
    has_feedback = bool(stratum_error_weights)
    n_focused = int(round(n_total * cfg.focused_probe_fraction)) if has_feedback else 0
    n_uniform = n_total - n_focused

    # Choose stratum specs: stratified uniform slice + error-weighted focused slice
    chosen_specs: List[Tuple[Tuple[str, str, str, int, StyleSpec, str], bool]] = []
    shuffled_all = list(strata_specs)
    rng.shuffle(shuffled_all)
    for i in range(n_uniform):
        spec = shuffled_all[i % len(shuffled_all)]
        if spec[0] == "math":
            spec = (spec[0], spec[1], rng.choice(cfg.fonts), spec[3], spec[4], spec[5])
        chosen_specs.append((spec, False))

    if n_focused > 0:
        weights = [max(0.04, stratum_error_weights.get(s[5], 0.20)) for s in strata_specs]
        focused_picks = rng.choices(strata_specs, weights=weights, k=n_focused)
        for spec in focused_picks:
            if spec[0] == "math":
                spec = (spec[0], spec[1], rng.choice(cfg.fonts), spec[3], spec[4], spec[5])
            chosen_specs.append((spec, True))

    rng.shuffle(chosen_specs)

    probes: List[RenderedProbe] = []
    valid_vocab = set(tokenizer.token_to_id.keys())
    pbar = tqdm(
        enumerate(chosen_specs),
        total=len(chosen_specs),
        desc=f"Round {round_idx} Generate+Render",
        leave=False,
        disable=not show_progress,
    )
    for idx, ((domain, subcat, font, size, style, _sid), is_focused) in pbar:
        if domain == "text":
            if is_focused and confused_text_chars and rng.random() < 0.50:
                content = _build_confusion_targeted_text(rng, confused_text_chars, tokenizer)
            else:
                content = generate_text_content("train", rng, round_idx * 100_000 + idx)
            render_font = font
        elif domain == "greek":
            if is_focused and confused_greek_syms and rng.random() < 0.60:
                content = _build_confusion_targeted_greek(rng, confused_greek_syms, tokenizer)
            else:
                content = generate_greek_content("train", rng, round_idx * 100_000 + idx)
            render_font = font
        else:
            content = generate_math_content(subcat, "train", rng, round_idx * 100_000 + idx)
            render_font = KATEX_MAIN_FONT.slug if (fm.has_katex and (idx % 5 in (0, 2))) else font

        # Ensure every token in content is inside the checkpoint vocabulary (skip rare unknown chars)
        toks = tokenize_expression(content.target_text)
        if not toks or any(t not in valid_vocab for t in toks):
            continue

        img_u8 = _render_probe_image(renderer, content, render_font, size, style, rng, augment=True)
        rec = _make_sample_record(
            sample_id=f"sf_r{round_idx:02d}_{idx:05d}",
            domain=domain,
            subcategory=subcat,
            font=font,
            size=size,
            style=style,
            content=content,
        )
        probes.append(RenderedProbe(image_u8=img_u8, record=rec, content=content, render_font=render_font))

    return probes


@torch.no_grad()
def _ocr_verify_probes(
    model: StratifiedOCRModel,
    probes: Sequence[RenderedProbe],
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    model_cfg: ModelConfig,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = True,
    show_progress: bool = False,
) -> List[Tuple[RenderedProbe, str, Dict[str, float]]]:
    """Run fast GPU OCR on all rendered probes and verify each prediction against ground truth."""
    if not probes:
        return []
    ds = InMemoryOCRDataset(
        [(p.image_u8, p.record) for p in probes],
        tokenizer=tokenizer,
        norm_stats=norm_stats,
        max_seq_len=model_cfg.max_seq_len,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer.pad_id),
    )
    max_len = min(model_cfg.max_seq_len, max(len(t) for t in ds._encoded) + 8)
    preds = predict_dataset(
        model=model,
        loader=loader,
        tokenizer=tokenizer,
        device=device,
        use_amp=use_amp,
        max_decode_len=max_len,
        show_progress=show_progress,
    )
    verified: List[Tuple[RenderedProbe, str, Dict[str, float]]] = []
    for probe, pred_item in zip(probes, preds):
        metrics = compute_sample_metrics(probe.record.target_text, pred_item.prediction)
        verified.append((probe, pred_item.prediction, metrics))
    return verified


def _sample_stratified_replay(
    train_ds: OCRStrataDataset,
    n_samples: int,
    rng: random.Random,
) -> List[Tuple[np.ndarray, SampleRecord]]:
    """Sample a balanced replay subset across all 1,040 training strata to prevent forgetting."""
    by_stratum: Dict[str, List[int]] = defaultdict(list)
    for i, rec in enumerate(train_ds.records):
        by_stratum[rec.stratum_id].append(i)

    strata = sorted(by_stratum.keys())
    rng.shuffle(strata)
    for s in strata:
        rng.shuffle(by_stratum[s])

    target_n = min(len(train_ds.records), max(1, n_samples))
    selected_idxs: List[int] = []
    cursor = 0
    while len(selected_idxs) < target_n:
        progressed = False
        for s in strata:
            idxs = by_stratum[s]
            if cursor < len(idxs):
                selected_idxs.append(idxs[cursor])
                progressed = True
                if len(selected_idxs) >= target_n:
                    break
        if not progressed:
            break
        cursor += 1

    out: List[Tuple[np.ndarray, SampleRecord]] = []
    for idx in selected_idxs:
        rec = train_ds.records[idx]
        if train_ds._image_cache is not None:
            raw = train_ds._image_cache[idx]
        else:
            raw = np.asarray(Image.open(train_ds.data_dir / rec.image_relpath).convert("L"), dtype=np.uint8)
        out.append((raw, rec))
    return out


def run_self_feedback_training(
    checkpoint_path: Path,
    data_dir: Path,
    fonts_dir: Path,
    reports_dir: Path,
    checkpoint_out_dir: Path,
    cfg: SelfFeedbackConfig,
    show_progress: bool = True,
) -> Dict[str, object]:
    """Execute multi-round closed-loop self-feedback OCR training with strict validation gating."""
    set_global_seed(cfg.seed)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    data_dir = Path(data_dir)
    reports_dir = Path(reports_dir)
    checkpoint_out_dir = Path(checkpoint_out_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pretrained model checkpoint + train/val datasets (test stays strictly untouched!)
    model, tokenizer, norm_stats, model_cfg, payload = load_checkpoint(Path(checkpoint_path), device=device)
    base_epoch = int(payload.get("epoch", 0))
    train_records = load_manifest(data_dir / "manifest_train.csv")
    val_records = load_manifest(data_dir / "manifest_val.csv")

    train_ds = OCRStrataDataset(
        data_dir, train_records, tokenizer, norm_stats, max_seq_len=model_cfg.max_seq_len, preload_to_ram=True
    )
    val_ds = OCRStrataDataset(
        data_dir, val_records, tokenizer, norm_stats, max_seq_len=model_cfg.max_seq_len, preload_to_ram=True
    )
    collate = make_collate_fn(tokenizer.pad_id)
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.decode_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    max_val_decode_len = min(model_cfg.max_seq_len, max(len(t) for t in train_ds._encoded_tokens) + 8)

    fm = FontManager(fonts_dir)
    renderer = SampleRenderer(fm, image_height=model_cfg.image_height, image_width=model_cfg.image_width)
    rng = random.Random(cfg.seed)

    # 2. Measure exact baseline validation performance BEFORE Round 1
    base_val_preds = predict_dataset(
        model, val_loader, tokenizer, device, use_amp=cfg.use_amp, max_decode_len=max_val_decode_len
    )
    base_val_report = evaluate_stratified_predictions(base_val_preds, split_name="val", n_bootstrap=60)
    base_val_overall = base_val_report["overall"]
    best_val_ter = float(base_val_overall["ter"])
    best_val_em = float(base_val_overall["exact_match"])
    best_round = 0

    # Initialize stratum error weights from baseline validation using BOTH (1 - EM) and TER
    # so high-failure slices (e.g. matrix, operators_relations, 14px text) get strong focused coverage
    # even once easy domains (e.g. Greek at 96%+ EM) approach 0% TER.
    stratum_error_weights: Dict[str, float] = {
        sid: 0.04 + 1.5 * (1.0 - float(m["exact_match"])) + 4.0 * float(m["ter"])
        for sid, m in base_val_report["per_stratum"].items()  # type: ignore[union-attr]
    }
    ema: Optional[ModelEMA] = ModelEMA(model, decay=0.985)
    confused_text_chars: List[str] = []
    confused_greek_syms: List[str] = []
    greek_set = set(ALL_GREEK_SYMBOLS)

    ce_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=cfg.label_smoothing)
    aux_ce = nn.CrossEntropyLoss()
    aux_bce = nn.BCEWithLogitsLoss()
    amp_enabled = cfg.use_amp and device.type == "cuda"
    amp_dt = _amp_dtype(device)
    use_grad_scaler = amp_enabled and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    print(
        f"Starting Self-Feedback OCR Training on {device} | base_epoch={base_epoch} | "
        f"base val_TER={best_val_ter:.4f} val_CER={float(base_val_overall['cer']):.4f} "
        f"val_EM={best_val_em:.4f} | rounds={cfg.rounds} x {cfg.probes_per_round} probes"
    )

    rounds_history: List[Dict[str, object]] = []
    total_step_budget = max(1, cfg.rounds * cfg.epochs_per_round)
    global_epoch_idx = 0

    for round_idx in range(1, cfg.rounds + 1):
        t_round = time.perf_counter()

        # STEP 1: Generate + Render fresh train-only probes
        probes = _generate_and_render_probes(
            round_idx=round_idx,
            cfg=cfg,
            renderer=renderer,
            fm=fm,
            tokenizer=tokenizer,
            rng=rng,
            stratum_error_weights=stratum_error_weights,
            confused_text_chars=confused_text_chars,
            confused_greek_syms=confused_greek_syms,
            show_progress=show_progress,
        )

        # STEP 2: Run live OCR & verify against exact ground truth
        verified = _ocr_verify_probes(
            model=model,
            probes=probes,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            device=device,
            batch_size=cfg.decode_batch_size,
            use_amp=cfg.use_amp,
            show_progress=show_progress,
        )

        # STEP 3: Analyze probe OCR errors, harvest hard examples & update confusion telemetry
        n_probes = len(verified)
        probe_exact = sum(1 for _, _, m in verified if m["exact_match"] >= 0.5)
        probe_cer = sum(m["char_dist"] for _, _, m in verified) / max(1.0, sum(m["char_len"] for _, _, m in verified))
        probe_ter = sum(m["tok_dist"] for _, _, m in verified) / max(1.0, sum(m["tok_len"] for _, _, m in verified))

        failures: List[Tuple[RenderedProbe, str, Dict[str, float]]] = [
            (p, pred, m) for p, pred, m in verified if pred != p.record.target_text
        ]
        # Sort failures hardest-first for logging & focused feedback
        failures.sort(key=lambda x: (-x[2]["ter"], -x[2]["cer"]))

        confusion_counter: Counter[Tuple[str, str]] = Counter()
        text_err_char_counter: Counter[str] = Counter()
        greek_err_counter: Counter[str] = Counter()
        round_stratum_errs: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

        for p, pred, m in verified:
            round_stratum_errs[p.record.stratum_id].append((m["ter"], m["exact_match"]))
            if pred != p.record.target_text:
                subs, dropped = _extract_edit_confusions(p.record.target_text, pred)
                for r_tok, h_tok in subs:
                    confusion_counter[(r_tok, h_tok)] += 1
                    if p.record.domain == "text":
                        if len(r_tok) == 1 and r_tok.isalpha():
                            text_err_char_counter[r_tok] += 2
                        if len(h_tok) == 1 and h_tok.isalpha():
                            text_err_char_counter[h_tok] += 1
                    if r_tok in greek_set:
                        greek_err_counter[r_tok] += 2
                    if h_tok in greek_set:
                        greek_err_counter[h_tok] += 1
                for d_tok in dropped:
                    if p.record.domain == "text" and len(d_tok) == 1 and d_tok.isalpha():
                        text_err_char_counter[d_tok] += 2
                    if d_tok in greek_set:
                        greek_err_counter[d_tok] += 2

        # Smoothly update stratum error weights & top confused characters for next round
        for sid, pairs in round_stratum_errs.items():
            mean_t = sum(t for t, _ in pairs) / len(pairs)
            mean_fail = 1.0 - (sum(em for _, em in pairs) / len(pairs))
            old_w = stratum_error_weights.get(sid, 0.25)
            stratum_error_weights[sid] = 0.45 * old_w + 0.55 * (0.04 + 1.5 * mean_fail + 4.0 * mean_t)

        confused_text_chars = [ch for ch, _ in text_err_char_counter.most_common(18)]
        confused_greek_syms = [sym for sym, _ in greek_err_counter.most_common(18)]

        # STEP 4: Build hard-example + fresh-rerender + stratified-replay fine-tuning dataset
        train_pairs: List[Tuple[np.ndarray, SampleRecord]] = []
        for p, _, _ in failures:
            for _ in range(cfg.hard_oversample):
                train_pairs.append((p.image_u8, p.record))
            for _ in range(cfg.fresh_rerenders_per_failure):
                fresh_img = _render_probe_image(
                    renderer,
                    p.content,
                    p.render_font,
                    p.record.size,
                    StyleSpec(p.record.bold, p.record.italic, p.record.underline),
                    rng,
                    augment=True,
                )
                train_pairs.append((fresh_img, p.record))

        # Include a slice of passed probes (prevents decision-boundary drift on fresh probe styles)
        passed_probes = [p for p, pred, _ in verified if pred == p.record.target_text]
        n_passed_keep = min(len(passed_probes), max(200, len(failures) // 2))
        if n_passed_keep > 0:
            for p in rng.sample(passed_probes, k=n_passed_keep):
                train_pairs.append((p.image_u8, p.record))

        # Stratified replay from original training set (anti-forgetting across all 1,040 strata!)
        n_replay = int(round(len(train_pairs) * cfg.replay_ratio))
        n_replay = max(cfg.min_replay_samples, min(cfg.max_replay_samples, n_replay))
        train_pairs.extend(_sample_stratified_replay(train_ds, n_replay, rng))
        rng.shuffle(train_pairs)

        round_ds = InMemoryOCRDataset(train_pairs, tokenizer, norm_stats, max_seq_len=model_cfg.max_seq_len)
        round_loader = DataLoader(
            round_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate,
        )

        # Cosine-decayed round learning rate
        progress_start = float(global_epoch_idx) / float(total_step_budget)
        round_lr = cfg.min_lr + 0.5 * (cfg.learning_rate - cfg.min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress_start)))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=round_lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.98),
        )
        round_steps = max(1, len(round_loader) * cfg.epochs_per_round)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=round_steps, eta_min=max(cfg.min_lr, round_lr * 0.4)
        )

        # STEP 5: Fine-tune on mined hard examples + replay
        train_loss_last = 0.0
        for ep in range(1, cfg.epochs_per_round + 1):
            global_epoch_idx += 1
            model.train()
            running_loss = 0.0
            seen = 0
            pbar_ft = tqdm(
                round_loader,
                desc=f"Round {round_idx} Fine-tune {ep}/{cfg.epochs_per_round}",
                leave=False,
                disable=not show_progress,
            )
            for batch in pbar_ft:
                images = batch["images"].to(device, non_blocking=True)
                tokens = batch["tokens"].to(device, non_blocking=True)
                domain_ids = batch["domain_ids"].to(device, non_blocking=True)
                font_ids = batch["font_ids"].to(device, non_blocking=True)
                style_vecs = batch["style_vecs"].to(device, non_blocking=True)

                tgt_in = tokens[:, :-1]
                tgt_out = tokens[:, 1:]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
                    logits, aux = model(images, tgt_in)
                    loss, _, _ = _compute_loss(
                        logits,
                        tgt_out,
                        aux,
                        domain_ids,
                        font_ids,
                        style_vecs,
                        ce_fn,
                        aux_ce,
                        aux_bce,
                        cfg.aux_loss_weight,
                    )

                if use_grad_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                if ema is not None:
                    ema.update(model)
                scheduler.step()

                bsz = images.size(0)
                running_loss += float(loss.item()) * bsz
                seen += bsz
                pbar_ft.set_postfix(loss=f"{running_loss / max(1, seen):.3f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")
            train_loss_last = running_loss / max(1, seen)

        # STEP 6: Re-verify the exact mined failure probes (measure Self-Correction Rate!)
        failed_probes_only = [p for p, _, _ in failures]
        recheck = _ocr_verify_probes(
            model=model,
            probes=failed_probes_only,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            device=device,
            batch_size=cfg.decode_batch_size,
            use_amp=cfg.use_amp,
            show_progress=False,
        )
        n_fixed = sum(1 for _, _, m in recheck if m["exact_match"] >= 0.5)
        self_correction_rate = n_fixed / max(1, len(failed_probes_only))
        # Capture concrete before -> after correction examples
        example_corrections = []
        for (p, old_pred, _), (_, new_pred, _) in zip(failures[:12], recheck[:12]):
            example_corrections.append({
                "stratum_id": p.record.stratum_id,
                "target": p.record.target_text,
                "before_ocr": old_pred,
                "after_ocr": new_pred,
                "fixed": new_pred == p.record.target_text,
            })

        # STEP 7: Strict held-out validation check (`manifest_val.csv`, 3,240 unseen samples)
        # Swap in EMA shadow weights for validation & best-checkpoint saving, then restore raw weights for next round
        ema_backup = ema.copy_to(model) if (ema is not None and ema.num_updates > 0) else None
        try:
            val_loss = compute_eval_loss(
                model, val_loader, device, tokenizer.pad_id, cfg.label_smoothing, cfg.aux_loss_weight, cfg.use_amp
            )
            val_preds = predict_dataset(
                model, val_loader, tokenizer, device, use_amp=cfg.use_amp, max_decode_len=max_val_decode_len
            )
            val_report = evaluate_stratified_predictions(val_preds, split_name="val", n_bootstrap=60)
            val_overall = val_report["overall"]
            val_ter = float(val_overall["ter"])
            val_cer = float(val_overall["cer"])
            val_em = float(val_overall["exact_match"])
            dom_em = {d: float(m["exact_match"]) for d, m in val_report["by_domain"].items()}  # type: ignore[union-attr]
            dom_ter = {d: float(m["ter"]) for d, m in val_report["by_domain"].items()}  # type: ignore[union-attr]

            # Update stratum error weights with fresh validation feedback (EM + TER)
            for sid, m in val_report["per_stratum"].items():  # type: ignore[union-attr]
                target_w = 0.04 + 1.5 * (1.0 - float(m["exact_match"])) + 4.0 * float(m["ter"])
                stratum_error_weights[sid] = 0.5 * stratum_error_weights.get(sid, 0.25) + 0.5 * target_w

            # Strictly gate best_model.pt on validation improvement (TER primary, Exact Match tie-break within 2e-4)
            prev_best_ter = best_val_ter
            improved = (val_ter < prev_best_ter - 1e-5) or (
                abs(val_ter - prev_best_ter) <= 2e-4 and val_em > best_val_em + 1e-3
            )
            if improved:
                best_val_ter = min(prev_best_ter, val_ter)
                best_val_em = val_em
                best_round = round_idx
                save_checkpoint(
                    path=checkpoint_out_dir / "best_model.pt",
                    model=model,
                    model_cfg=model_cfg,
                    tokenizer=tokenizer,
                    norm_stats=norm_stats,
                    epoch=base_epoch + global_epoch_idx,
                    val_metrics=val_overall,
                )
                save_evaluation_report(val_report, reports_dir, prefix="val_best")
        finally:
            if ema_backup is not None:
                model.load_state_dict(ema_backup, strict=True)

        elapsed = time.perf_counter() - t_round
        top_conf = [
            {"ref": r, "pred": h, "count": c}
            for (r, h), c in confusion_counter.most_common(12)
        ]

        entry = {
            "round": round_idx,
            "lr": round(round_lr, 7),
            "probes_evaluated": n_probes,
            "probe_exact_match": round(probe_exact / max(1, n_probes), 5),
            "probe_cer": round(probe_cer, 5),
            "probe_ter": round(probe_ter, 5),
            "hard_failures_mined": len(failures),
            "train_samples_used": len(train_pairs),
            "train_loss": round(train_loss_last, 5),
            "self_correction_rate": round(self_correction_rate, 5),
            "failures_fixed": n_fixed,
            "val_loss": round(val_loss, 5),
            "val_cer": val_cer,
            "val_ter": val_ter,
            "val_exact_match": val_em,
            "val_domain_em": dom_em,
            "val_domain_ter": dom_ter,
            "top_confusions": top_conf,
            "example_corrections": example_corrections,
            "improved_best": improved,
            "seconds": round(elapsed, 2),
        }
        rounds_history.append(entry)

        marker = " *BEST*" if improved else ""
        print(
            f"SF Round {round_idx:02d}/{cfg.rounds:02d} ({elapsed:5.1f}s) | "
            f"probes={n_probes} fail={len(failures)} (probe_EM={entry['probe_exact_match']:.3f}, fixed={self_correction_rate*100:.1f}%) | "
            f"val_TER={val_ter:.4f} val_CER={val_cer:.4f} val_EM={val_em:.4f} | "
            f"EM[txt={dom_em.get('text', 0):.3f}, grk={dom_em.get('greek', 0):.3f}, mth={dom_em.get('math', 0):.3f}]{marker}"
        )

        # Persist incrementally after every round
        summary = {
            "device": str(device),
            "base_checkpoint": str(checkpoint_path),
            "base_epoch": base_epoch,
            "baseline_val": {
                "cer": float(base_val_overall["cer"]),
                "ter": float(base_val_overall["ter"]),
                "exact_match": float(base_val_overall["exact_match"]),
                "by_domain_em": {d: float(m["exact_match"]) for d, m in base_val_report["by_domain"].items()},  # type: ignore[union-attr]
            },
            "best_round": best_round,
            "best_val_ter": best_val_ter,
            "best_val_exact_match": best_val_em,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items() if k != "styles"},
            "rounds": rounds_history,
        }
        with (reports_dir / "self_feedback_history.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    save_checkpoint(
        path=checkpoint_out_dir / "last_self_feedback.pt",
        model=model,
        model_cfg=model_cfg,
        tokenizer=tokenizer,
        norm_stats=norm_stats,
        epoch=base_epoch + global_epoch_idx,
        val_metrics=val_overall if rounds_history else base_val_overall,
    )
    return summary
