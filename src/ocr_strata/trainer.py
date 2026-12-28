"""Stratified OCR training engine, evaluation loop, and single-image inference.

Key methodological guarantees:
  - Tokenizer vocabulary and image normalization stats are fit STRICTLY on the training split.
  - Training uses StratifiedBatchSampler with optional difficulty-adaptive stratum reweighting.
  - Validation (verifiseringsdata) drives checkpoint selection and early stopping.
  - Test data is strictly isolated until final evaluation of the best checkpoint.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import FREE_FONT_FAMILIES, ModelConfig, TrainConfig
from .dataset import NormalizationStats, OCRStrataDataset, compute_train_normalization, make_collate_fn
from .layout import (
    DocumentBlock,
    LayoutChunk,
    draw_document_regions_overlay,
    draw_layout_overlay,
    format_ascii_box,
    format_ascii_table,
    segment_document_image,
    segment_document_regions,
)
from .metrics import PredictionItem, evaluate_stratified_predictions, save_evaluation_report
from .model import ModelEMA, StratifiedOCRModel
from .strata import ID_TO_DOMAIN, SampleRecord, StratifiedBatchSampler, load_manifest
from .tokenizer import OCRTokenizer


ID_TO_FONT = {idx: f.slug for idx, f in enumerate(FREE_FONT_FAMILIES)}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    domain_ids: torch.Tensor,
    font_ids: torch.Tensor,
    style_vecs: torch.Tensor,
    ce_loss_fn: nn.Module,
    aux_ce_fn: nn.Module,
    aux_bce_fn: nn.Module,
    aux_weight: float,
) -> Tuple[torch.Tensor, float, float]:
    vocab_size = logits.size(-1)
    seq_loss = ce_loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))
    aux_loss = torch.tensor(0.0, device=logits.device)
    if aux and aux_weight > 0.0:
        l_dom = aux_ce_fn(aux["domain_logits"], domain_ids)
        l_font = aux_ce_fn(aux["font_logits"], font_ids)
        l_style = aux_bce_fn(aux["style_logits"], style_vecs)
        aux_loss = (l_dom + l_font + l_style) / 3.0
    total = seq_loss + aux_weight * aux_loss
    return total, float(seq_loss.item()), float(aux_loss.item())


def _build_decoder_guards(tokenizer: OCRTokenizer) -> Tuple[Dict[int, int], set]:
    """Build structural LaTeX guards preventing unmatched `\\end{...}` repetition loops."""
    t2i = tokenizer.token_to_id
    end_to_begin: Dict[int, int] = {}
    no_repeat: set = set()
    structural = {r"\\", "&", r"\frac", r"\sqrt", r"\sum", r"\prod", r"\lim", r"\left", r"\right"}
    for tok, tid in t2i.items():
        if tok.startswith(r"\end{"):
            b_tok = r"\begin{" + tok[5:]
            if b_tok in t2i:
                end_to_begin[tid] = t2i[b_tok]
            no_repeat.add(tid)
        elif tok.startswith(r"\begin{") or tok in structural:
            no_repeat.add(tid)
    return end_to_begin, no_repeat


def _sanitize_ocr_latex(text: str) -> str:
    """Strip unmatched stray `\\end{...}` tags if any slip through decoding."""
    if r"\end{" not in text:
        return text
    out: List[str] = []
    open_envs: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(r"\begin{", i):
            cb = text.find("}", i + 7)
            if cb != -1:
                open_envs.append(text[i + 7 : cb])
                out.append(text[i : cb + 1])
                i = cb + 1
                continue
        if text.startswith(r"\end{", i):
            cb = text.find("}", i + 5)
            if cb != -1:
                name = text[i + 5 : cb]
                if name in open_envs:
                    idx = len(open_envs) - 1 - open_envs[::-1].index(name)
                    del open_envs[idx:]
                    out.append(text[i : cb + 1])
                i = cb + 1
                continue
        out.append(text[i])
        i += 1
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


@torch.no_grad()
def predict_dataset(
    model: StratifiedOCRModel,
    loader: DataLoader,
    tokenizer: OCRTokenizer,
    device: torch.device,
    use_amp: bool = True,
    max_decode_len: int = 96,
    show_progress: bool = False,
) -> List[PredictionItem]:
    """Run batched greedy OCR decoding across a DataLoader."""
    model.eval()
    items: List[PredictionItem] = []
    amp_enabled = use_amp and device.type == "cuda"
    dtype = _amp_dtype(device)
    end_to_begin, no_repeat = _build_decoder_guards(tokenizer)

    for batch in tqdm(loader, desc="Decoding OCR", leave=False, disable=not show_progress):
        images = batch["images"].to(device, non_blocking=True)
        records: List[SampleRecord] = batch["records"]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=amp_enabled):
            pred_ids, aux = model.greedy_decode(
                images,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                max_len=max_decode_len,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )

        pred_ids_cpu = pred_ids.cpu().tolist()
        dom_preds = aux["domain_logits"].argmax(dim=-1).cpu().tolist() if "domain_logits" in aux else None
        font_preds = aux["font_logits"].argmax(dim=-1).cpu().tolist() if "font_logits" in aux else None
        style_preds = (torch.sigmoid(aux["style_logits"]) >= 0.5).cpu().tolist() if "style_logits" in aux else None

        for i, rec in enumerate(records):
            text_pred = tokenizer.decode(pred_ids_cpu[i], stop_at_eos=True)
            items.append(
                PredictionItem(
                    record=rec,
                    prediction=text_pred,
                    pred_domain=ID_TO_DOMAIN[dom_preds[i]] if dom_preds is not None else None,
                    pred_font=ID_TO_FONT[font_preds[i]] if font_preds is not None else None,
                    pred_bold=bool(style_preds[i][0]) if style_preds is not None else None,
                    pred_italic=bool(style_preds[i][1]) if style_preds is not None else None,
                    pred_underline=bool(style_preds[i][2]) if style_preds is not None else None,
                )
            )
    return items


@torch.no_grad()
def compute_eval_loss(
    model: StratifiedOCRModel,
    loader: DataLoader,
    device: torch.device,
    pad_id: int,
    label_smoothing: float,
    aux_weight: float,
    use_amp: bool = True,
) -> float:
    model.eval()
    ce_fn = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    aux_ce = nn.CrossEntropyLoss()
    aux_bce = nn.BCEWithLogitsLoss()
    amp_enabled = use_amp and device.type == "cuda"
    dtype = _amp_dtype(device)

    total_loss = 0.0
    total_n = 0
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        tokens = batch["tokens"].to(device, non_blocking=True)
        domain_ids = batch["domain_ids"].to(device, non_blocking=True)
        font_ids = batch["font_ids"].to(device, non_blocking=True)
        style_vecs = batch["style_vecs"].to(device, non_blocking=True)

        tgt_in = tokens[:, :-1]
        tgt_out = tokens[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=amp_enabled):
            logits, aux = model(images, tgt_in)
            loss, _, _ = _compute_loss(
                logits, tgt_out, aux, domain_ids, font_ids, style_vecs, ce_fn, aux_ce, aux_bce, aux_weight
            )
        bsz = images.size(0)
        total_loss += float(loss.item()) * bsz
        total_n += bsz
    return total_loss / max(1, total_n)


def train_stratified_ocr(
    data_dir: Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    show_progress: bool = True,
    resume_from: Optional[Path] = None,
) -> Dict[str, object]:
    """Full stratified OCR training loop with validation early stopping, resume & best checkpointing."""
    set_global_seed(train_cfg.seed)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    data_dir = Path(data_dir)
    ckpt_dir = Path(train_cfg.checkpoint_dir)
    reports_dir = Path(train_cfg.reports_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load train and validation manifests ONLY (test remains untouched during training)
    train_records = load_manifest(data_dir / "manifest_train.csv")
    val_records = load_manifest(data_dir / "manifest_val.csv")
    if not train_records or not val_records:
        raise RuntimeError(f"Missing or empty train/val manifests in {data_dir}")

    # 2. Fit tokenizer & pixel normalization strictly on TRAINING split ONLY (or load from checkpoint when resuming)
    history: List[Dict[str, object]] = []
    start_epoch = 1
    best_val_ter = float("inf")
    best_epoch = 0

    if resume_from is not None:
        model, tokenizer, norm_stats, model_cfg, payload = load_checkpoint(Path(resume_from), device=device)
        start_epoch = int(payload.get("epoch", 0)) + 1
        prev_val = payload.get("val_metrics") or {}
        if "ter" in prev_val:
            best_val_ter = float(prev_val["ter"])
            best_epoch = int(payload.get("epoch", 0))
        # Expand vocabulary smoothly if the training split introduces new symbols (e.g. '•')
        fresh_tok = OCRTokenizer.fit([r.target_text for r in train_records])
        new_tokens = [t for t in fresh_tok.token_to_id if t not in tokenizer.token_to_id]
        if new_tokens:
            old_vocab = len(tokenizer)
            merged_map = dict(tokenizer.token_to_id)
            for tok in new_tokens:
                merged_map[tok] = len(merged_map)
            tokenizer = OCRTokenizer(merged_map)
            new_vocab = len(tokenizer)
            # Expand embedding & lm_head preserving all pretrained weights and matching scale for new rows
            old_emb = model.tok_emb.weight.data
            new_emb = nn.Embedding(new_vocab, model_cfg.d_model, padding_idx=tokenizer.pad_id).to(device)
            new_emb.weight.data[:old_vocab].copy_(old_emb)
            new_emb.weight.data[old_vocab:].normal_(0.0, max(0.02, float(old_emb.std().item())))
            model.tok_emb = new_emb

            old_lm = model.lm_head
            new_lm = nn.Linear(model_cfg.d_model, new_vocab).to(device)
            new_lm.weight.data[:old_vocab].copy_(old_lm.weight.data)
            new_lm.weight.data[old_vocab:].normal_(0.0, max(0.02, float(old_lm.weight.data.std().item())))
            new_lm.bias.data[:old_vocab].copy_(old_lm.bias.data)
            new_lm.bias.data[old_vocab:].zero_()
            model.lm_head = new_lm
            model.vocab_size = new_vocab
            print(f"Expanded resumed vocabulary by {len(new_tokens)} new token(s): {new_tokens}")
            best_val_ter = float("inf")
        tokenizer.save(ckpt_dir / "tokenizer.json")
        hist_file = reports_dir / "training_history.json"
        if hist_file.is_file():
            with hist_file.open("r", encoding="utf-8") as f:
                history = list(json.load(f).get("history", []))
    else:
        tokenizer = OCRTokenizer.fit([r.target_text for r in train_records])
        norm_stats = compute_train_normalization(data_dir, train_records)
        tokenizer.save(ckpt_dir / "tokenizer.json")
        norm_stats.save(ckpt_dir / "norm_stats.json")
        model = StratifiedOCRModel(vocab_size=len(tokenizer), pad_id=tokenizer.pad_id, config=model_cfg).to(device)

    train_ds = OCRStrataDataset(
        data_dir,
        train_records,
        tokenizer,
        norm_stats,
        max_seq_len=model_cfg.max_seq_len,
        preload_to_ram=train_cfg.preload_to_ram,
    )
    val_ds = OCRStrataDataset(
        data_dir,
        val_records,
        tokenizer,
        norm_stats,
        max_seq_len=model_cfg.max_seq_len,
        preload_to_ram=train_cfg.preload_to_ram,
    )
    max_val_decode_len = min(
        model_cfg.max_seq_len,
        max(len(t) for t in train_ds._encoded_tokens) + 8,
    )

    collate = make_collate_fn(tokenizer.pad_id)
    batch_sampler = StratifiedBatchSampler(
        records=train_records,
        batch_size=train_cfg.batch_size,
        seed=train_cfg.seed,
        drop_last=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=train_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size * 2,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    if resume_from is not None:
        base_preds = predict_dataset(
            model, val_loader, tokenizer, device, use_amp=train_cfg.use_amp, max_decode_len=max_val_decode_len
        )
        base_rep = evaluate_stratified_predictions(base_preds, split_name="val", n_bootstrap=30)
        base_ov = base_rep["overall"]
        best_val_ter = float(base_ov["ter"])
        print(
            f"Resumed baseline on current val split: "
            f"val_TER={best_val_ter:.4f} val_CER={float(base_ov['cer']):.4f} "
            f"val_EM={float(base_ov['exact_match']):.4f}"
        )

    # 3. Initialize optimizer, warmup+cosine scheduler, AMP scaler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.98),
    )

    total_steps = max(1, len(train_loader) * train_cfg.epochs)
    warmup_epochs_eff = 0 if resume_from is not None else train_cfg.warmup_epochs
    warmup_steps = min(total_steps // 4, max(0, len(train_loader) * warmup_epochs_eff))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        min_ratio = train_cfg.min_lr / max(train_cfg.learning_rate, 1e-8)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ce_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=train_cfg.label_smoothing)
    aux_ce = nn.CrossEntropyLoss()
    aux_bce = nn.BCEWithLogitsLoss()

    amp_enabled = train_cfg.use_amp and device.type == "cuda"
    amp_dt = _amp_dtype(device)
    use_grad_scaler = amp_enabled and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    ema = ModelEMA(model, decay=train_cfg.ema_decay) if train_cfg.use_ema else None

    patience_counter = 0
    end_epoch = start_epoch + train_cfg.epochs - 1
    val_overall: Dict[str, object] = {}

    print(
        f"Training StratifiedOCRModel ({model.num_parameters():,} params) on {device} | "
        f"grid={getattr(model_cfg, 'vertical_grid', 4)}x{384 // getattr(model_cfg, 'horizontal_stride', 4)} | "
        f"vocab={len(tokenizer)} | train={len(train_records)} | val={len(val_records)} | "
        f"strata={len(batch_sampler.strata_ids)} | epochs={start_epoch}..{end_epoch} | "
        f"amp={amp_enabled} ({amp_dt}) | ema={train_cfg.use_ema}"
    )

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.perf_counter()
        batch_sampler.set_epoch(epoch)
        model.train()

        running_loss = 0.0
        running_seq = 0.0
        running_aux = 0.0
        seen = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{end_epoch:02d}",
            leave=False,
            disable=not show_progress,
        )
        for batch in pbar:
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
                loss, seq_l, aux_l = _compute_loss(
                    logits,
                    tgt_out,
                    aux,
                    domain_ids,
                    font_ids,
                    style_vecs,
                    ce_fn,
                    aux_ce,
                    aux_bce,
                    train_cfg.aux_loss_weight,
                )

            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.step()

            if ema is not None:
                ema.update(model)

            scheduler.step()

            bsz = images.size(0)
            running_loss += float(loss.item()) * bsz
            running_seq += seq_l * bsz
            running_aux += aux_l * bsz
            seen += bsz
            pbar.set_postfix(loss=f"{running_loss / max(1, seen):.3f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        train_loss = running_loss / max(1, seen)
        train_seq_loss = running_seq / max(1, seen)
        train_aux_loss = running_aux / max(1, seen)

        # Validation pass (verifiseringsdata) — evaluate EMA weights once warmed up for smoother generalization
        use_ema_eval = ema is not None and (epoch - start_epoch) >= 2
        raw_backup = ema.copy_to(model) if use_ema_eval else None
        try:
            val_loss = compute_eval_loss(
                model, val_loader, device, tokenizer.pad_id, train_cfg.label_smoothing, train_cfg.aux_loss_weight, train_cfg.use_amp
            )
            val_preds = predict_dataset(
                model, val_loader, tokenizer, device, use_amp=train_cfg.use_amp, max_decode_len=max_val_decode_len
            )
            val_report = evaluate_stratified_predictions(val_preds, split_name="val", n_bootstrap=60)
            val_overall = val_report["overall"]
            val_ter = float(val_overall["ter"])
            val_cer = float(val_overall["cer"])
            val_em = float(val_overall["exact_match"])

            improved = val_ter < best_val_ter - 1e-5
            if improved:
                best_val_ter = val_ter
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(
                    path=ckpt_dir / "best_model.pt",
                    model=model,
                    model_cfg=model_cfg,
                    tokenizer=tokenizer,
                    norm_stats=norm_stats,
                    epoch=epoch,
                    val_metrics=val_overall,
                )
                save_evaluation_report(val_report, reports_dir, prefix="val_best")
            else:
                patience_counter += 1
        finally:
            if raw_backup is not None:
                model.load_state_dict(raw_backup, strict=True)

        # Difficulty-adaptive stratum reweighting after warmup epochs
        if train_cfg.adaptive_strata_reweighting and epoch >= max(2, train_cfg.warmup_epochs):
            stratum_ter = {
                sid: float(m["ter"])
                for sid, m in val_report["per_stratum"].items()  # type: ignore[union-attr]
            }
            batch_sampler.update_stratum_weights(stratum_ter, alpha=train_cfg.adaptive_reweight_alpha)

        elapsed = time.perf_counter() - t0
        dom_em = {
            d: float(m["exact_match"])
            for d, m in val_report["by_domain"].items()  # type: ignore[union-attr]
        }
        dom_ter = {
            d: float(m["ter"])
            for d, m in val_report["by_domain"].items()  # type: ignore[union-attr]
        }

        epoch_entry = {
            "epoch": epoch,
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "train_loss": round(train_loss, 5),
            "train_seq_loss": round(train_seq_loss, 5),
            "train_aux_loss": round(train_aux_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_cer": val_cer,
            "val_ter": val_ter,
            "val_exact_match": val_em,
            "val_domain_em": dom_em,
            "val_domain_ter": dom_ter,
            "ema_eval": use_ema_eval,
            "seconds": round(elapsed, 2),
        }
        history.append(epoch_entry)

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{end_epoch:02d} ({elapsed:5.1f}s) | "
            f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"val_TER={val_ter:.4f} val_CER={val_cer:.4f} val_EM={val_em:.4f} | "
            f"EM[txt={dom_em.get('text', 0):.3f}, grk={dom_em.get('greek', 0):.3f}, mth={dom_em.get('math', 0):.3f}]{marker}"
        )

        # Persist history incrementally after every epoch so progress survives interruptions
        with (reports_dir / "training_history.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "device": str(device),
                    "num_parameters": model.num_parameters(),
                    "vocab_size": len(tokenizer),
                    "best_epoch": best_epoch,
                    "best_val_ter": best_val_ter,
                    "norm_stats": asdict(norm_stats),
                    "history": history,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        if patience_counter >= train_cfg.early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}, best val_TER={best_val_ter:.4f}).")
            break

    save_checkpoint(
        path=ckpt_dir / "last_model.pt",
        model=model,
        model_cfg=model_cfg,
        tokenizer=tokenizer,
        norm_stats=norm_stats,
        epoch=history[-1]["epoch"] if history else 0,
        val_metrics=val_overall if history else {},
    )

    summary = {
        "device": str(device),
        "num_parameters": model.num_parameters(),
        "vocab_size": len(tokenizer),
        "best_epoch": best_epoch,
        "best_val_ter": best_val_ter,
        "norm_stats": asdict(norm_stats),
        "history": history,
    }
    with (reports_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def save_checkpoint(
    path: Path,
    model: StratifiedOCRModel,
    model_cfg: ModelConfig,
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    epoch: int,
    val_metrics: Dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": asdict(model_cfg),
            "token_to_id": tokenizer.token_to_id,
            "norm_stats": asdict(norm_stats),
            "epoch": epoch,
            "val_metrics": val_metrics,
        },
        path,
    )


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[StratifiedOCRModel, OCRTokenizer, NormalizationStats, ModelConfig, Dict[str, object]]:
    device = device or get_device()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_mcfg = dict(payload["model_config"])
    # Preserve backward compatibility when loading legacy stride_w=8 or 4x96 checkpoints
    raw_mcfg.setdefault("horizontal_stride", 8)
    raw_mcfg.setdefault("vertical_grid", 6 if raw_mcfg["horizontal_stride"] == 8 else 4)
    model_cfg = ModelConfig(**raw_mcfg)
    tokenizer = OCRTokenizer(payload["token_to_id"])
    norm_stats = NormalizationStats(**payload["norm_stats"])
    model = StratifiedOCRModel(vocab_size=len(tokenizer), pad_id=tokenizer.pad_id, config=model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tokenizer, norm_stats, model_cfg, payload


def evaluate_checkpoint_on_split(
    checkpoint_path: Path,
    data_dir: Path,
    split: str = "test",
    reports_dir: Optional[Path] = None,
    batch_size: int = 64,
    n_bootstrap: int = 300,
    show_progress: bool = True,
) -> Tuple[Dict[str, object], List[PredictionItem]]:
    """Evaluate a saved checkpoint on `val` or held-out `test` split with full per-stratum metrics."""
    device = get_device()
    model, tokenizer, norm_stats, model_cfg, _ = load_checkpoint(checkpoint_path, device=device)
    records = load_manifest(Path(data_dir) / f"manifest_{split}.csv")
    ds = OCRStrataDataset(Path(data_dir), records, tokenizer, norm_stats, max_seq_len=model_cfg.max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer.pad_id),
    )
    preds = predict_dataset(
        model, loader, tokenizer, device, use_amp=True, max_decode_len=model_cfg.max_seq_len, show_progress=show_progress
    )
    report = evaluate_stratified_predictions(preds, split_name=split, n_bootstrap=n_bootstrap)
    if reports_dir is not None:
        save_evaluation_report(report, Path(reports_dir), prefix=split)
    return report, preds


def preprocess_ocr_image(
    pil_image: Image.Image,
    target_height: int = 96,
    target_width: int = 384,
    auto_invert: bool = True,
    auto_crop: bool = True,
    contrast_stretch: bool = True,
    upscale_small_text: bool = False,
    preserve_vertical_bounds: bool = False,
) -> Image.Image:
    """Prepare an arbitrary RGB/RGBA/L image (including Windows screenshots) for OCR inference."""
    # Composite alpha onto white paper background if transparent
    if pil_image.mode in ("RGBA", "LA") or (pil_image.mode == "P" and "transparency" in pil_image.info):
        rgba = pil_image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = pil_image.convert("L")

    arr = np.asarray(gray, dtype=np.float32)

    # Detect dark-mode screenshots (light text on dark background) and invert to dark-on-light
    if auto_invert and float(np.median(arr)) < 128.0:
        arr = 255.0 - arr

    # If image is already exact model canvas size and auto_crop is disabled, return cleanly
    if not auto_crop and gray.size == (target_width, target_height):
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

    # Estimate background level from border/percentile
    bg_level = float(np.percentile(arr, 90))
    min_level = float(np.percentile(arr, 1))

    if contrast_stretch and (bg_level - min_level) > 12.0:
        # Map [min_level, bg_level] -> [15, 250] to match clean training distribution
        arr = 15.0 + (arr - min_level) * (235.0 / (bg_level - min_level))
        arr = np.clip(arr, 0.0, 255.0)
        bg_level = 250.0

    # Auto-crop empty margins around foreground ink (optionally preserving vertical line height
    # so small standalone list bullets '•' or '-' keep their true scale relative to full text lines!)
    if auto_crop:
        ink_mask = arr < (bg_level - 28.0)
        ys, xs = np.where(ink_mask)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            if preserve_vertical_bounds:
                y0, y1 = 0, arr.shape[0]
                pad = max(3, int(round(0.08 * max(arr.shape[0], 12))))
            else:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                pad = max(3, int(round(0.08 * max(y1 - y0, 12))))
                y0 = max(0, y0 - pad)
                y1 = min(arr.shape[0], y1 + pad)
            x0 = max(0, x0 - pad)
            x1 = min(arr.shape[1], x1 + pad)
            arr = arr[y0:y1, x0:x1]

    cropped = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    w, h = cropped.size
    pad_x, pad_y = 12, 6
    max_w = target_width - 2 * pad_x
    max_h = target_height - 2 * pad_y

    # Preserve natural scale when it fits nicely; shrink oversized screenshots, upscale small text chunks
    # so actual glyph height (crop minus ~14% vertical padding) lands at the model's 30px peak (~38px crop)
    if w > max_w or h > max_h:
        scale = min(max_w / max(1, w), max_h / max(1, h))
    elif upscale_small_text and h <= 36 and w <= 310:
        target_h_text = 34.0 if h < 20 else 38.0
        scale = min(1.85, target_h_text / max(1, h), max_w / max(1, w))
    elif h < 18 and w < max_w // 2:
        scale = min(28.0 / max(1, h), max_w / max(1, w))
    else:
        scale = 1.0

    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        cropped = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        w, h = new_w, new_h

    canvas = Image.new("L", (target_width, target_height), 250)
    canvas.paste(cropped, ((target_width - w) // 2, (target_height - h) // 2))
    return canvas


@torch.no_grad()
def infer_pil_image(
    model: StratifiedOCRModel,
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    model_cfg: ModelConfig,
    pil_image: Image.Image,
    device: torch.device,
    beam_size: int = 4,
    auto_invert: bool = True,
    auto_crop: bool = True,
    contrast_stretch: bool = True,
    upscale_small_text: bool = False,
) -> Tuple[Dict[str, object], Image.Image]:
    """Run OCR inference on an in-memory PIL image using an already-loaded model."""
    t0 = time.perf_counter()
    preprocessed = preprocess_ocr_image(
        pil_image=pil_image,
        target_height=model_cfg.image_height,
        target_width=model_cfg.image_width,
        auto_invert=auto_invert,
        auto_crop=auto_crop,
        contrast_stretch=contrast_stretch,
        upscale_small_text=upscale_small_text,
    )

    arr = np.asarray(preprocessed, dtype=np.float32) / 255.0
    arr = (arr - norm_stats.mean) / max(norm_stats.std, 1e-4)
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    amp_enabled = device.type == "cuda"
    amp_dt = _amp_dtype(device)
    end_to_begin, no_repeat = _build_decoder_guards(tokenizer)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
        if beam_size > 1:
            seq_ids, aux = model.beam_search_decode(
                tensor,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                beam_size=beam_size,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
        else:
            ids_t, aux = model.greedy_decode(
                tensor,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
            seq_ids = ids_t[0].cpu().tolist()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = _sanitize_ocr_latex(tokenizer.decode(seq_ids, stop_at_eos=True))
    result: Dict[str, object] = {
        "text": text,
        "inference_ms": round(elapsed_ms, 1),
        "device": str(device),
    }
    if "domain_logits" in aux:
        dom_id = int(aux["domain_logits"].argmax(dim=-1).item())
        font_id = int(aux["font_logits"].argmax(dim=-1).item())
        style_probs = torch.sigmoid(aux["style_logits"][0]).float().cpu().tolist()
        result["predicted_domain"] = ID_TO_DOMAIN[dom_id]
        result["predicted_font"] = ID_TO_FONT[font_id]
        result["predicted_style"] = {
            "bold": style_probs[0] >= 0.5,
            "italic": style_probs[1] >= 0.5,
            "underline": style_probs[2] >= 0.5,
            "probabilities": {
                "bold": round(style_probs[0], 3),
                "italic": round(style_probs[1], 3),
                "underline": round(style_probs[2], 3),
            },
        }
    return result, preprocessed


@torch.no_grad()
def infer_document_image(
    model: StratifiedOCRModel,
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    model_cfg: ModelConfig,
    pil_image: Image.Image,
    device: torch.device,
    beam_size: int = 4,
    auto_invert: bool = True,
    contrast_stretch: bool = True,
) -> Tuple[Dict[str, object], Image.Image]:
    """Run full multi-line / mixed text + 2D math + ASCII table + ASCII box OCR on a screenshot.

    Automatically segments paragraphs, text lines, word-group chunks, centered display math
    formulas, tables (reconstructed as ASCII tables), and framed boxes/cards (reconstructed
    as ASCII boxes), runs OCR across all chunks, and stitches the full document in reading order.
    """
    t0 = time.perf_counter()
    blocks, norm_pil = segment_document_regions(
        pil_image=pil_image,
        target_height=model_cfg.image_height,
        target_width=model_cfg.image_width,
        auto_invert=auto_invert,
        contrast_stretch=contrast_stretch,
    )
    if not blocks:
        return {
            "text": "",
            "mode": "document",
            "num_lines": 0,
            "num_chunks": 0,
            "num_tables": 0,
            "num_boxes": 0,
            "chunks": [],
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": str(device),
        }, norm_pil

    # Single plain-line, single-chunk screenshot: delegate cleanly and return exact 384x96 preview
    if len(blocks) == 1 and blocks[0].kind == "lines" and len(blocks[0].chunks) == 1:
        ch = blocks[0].chunks[0]
        res, prep = infer_pil_image(
            model=model,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            pil_image=ch.crop,
            device=device,
            beam_size=beam_size,
            auto_invert=False,
            auto_crop=True,
            contrast_stretch=False,
            upscale_small_text=(not ch.is_display_math_candidate),
        )
        res["mode"] = "single"
        res["num_lines"] = 1
        res["num_chunks"] = 1
        res["num_tables"] = 0
        res["num_boxes"] = 0
        res["chunks"] = [{"index": 1, "line_index": 0, "bbox": list(ch.bbox), "text": res["text"]}]
        return res, prep

    # Flatten all LayoutChunks across lines, tables, and boxes while tracking provenance
    flat_chunks: List[LayoutChunk] = []
    # Map (block_idx, sub_key) -> list of flat indices
    block_chunk_refs: Dict[int, List[int]] = {}
    table_cell_refs: Dict[Tuple[int, int, int], List[int]] = {}
    num_tables = 0
    num_boxes = 0

    for b_idx, blk in enumerate(blocks):
        if blk.kind == "table" and blk.table is not None:
            num_tables += 1
            for r_idx, row_cells in enumerate(blk.table.cell_chunks):
                for c_idx, cell_chs in enumerate(row_cells):
                    refs: List[int] = []
                    for ch in cell_chs:
                        refs.append(len(flat_chunks))
                        flat_chunks.append(ch)
                    table_cell_refs[(b_idx, r_idx, c_idx)] = refs
        elif blk.kind == "box" and blk.box is not None:
            num_boxes += 1
            refs = []
            for ch in blk.box.chunks:
                refs.append(len(flat_chunks))
                flat_chunks.append(ch)
            block_chunk_refs[b_idx] = refs
        else:
            refs = []
            for ch in blk.chunks:
                refs.append(len(flat_chunks))
                flat_chunks.append(ch)
            block_chunk_refs[b_idx] = refs

    if not flat_chunks:
        return {
            "text": "",
            "mode": "document",
            "num_lines": 0,
            "num_chunks": 0,
            "num_tables": num_tables,
            "num_boxes": num_boxes,
            "chunks": [],
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": str(device),
        }, norm_pil

    # Prepare normalized tensors for all flattened chunks
    tensors: List[torch.Tensor] = []
    for ch in flat_chunks:
        prep = preprocess_ocr_image(
            pil_image=ch.crop,
            target_height=model_cfg.image_height,
            target_width=model_cfg.image_width,
            auto_invert=False,
            auto_crop=True,
            contrast_stretch=False,
            upscale_small_text=(not ch.is_display_math_candidate),
            preserve_vertical_bounds=(not ch.is_display_math_candidate),
        )
        arr = np.asarray(prep, dtype=np.float32) / 255.0
        arr = (arr - norm_stats.mean) / max(norm_stats.std, 1e-4)
        tensors.append(torch.from_numpy(arr).unsqueeze(0))

    amp_enabled = device.type == "cuda"
    amp_dt = _amp_dtype(device)
    end_to_begin, no_repeat = _build_decoder_guards(tokenizer)
    chunk_results: List[Dict[str, object]] = []

    if beam_size <= 1:
        batch_t = torch.stack(tensors, dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
            pred_ids, aux = model.greedy_decode(
                batch_t,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
        pred_ids_cpu = pred_ids.cpu().tolist()
        dom_preds = aux["domain_logits"].argmax(dim=-1).cpu().tolist() if "domain_logits" in aux else None
        font_preds = aux["font_logits"].argmax(dim=-1).cpu().tolist() if "font_logits" in aux else None
        style_probs = torch.sigmoid(aux["style_logits"]).float().cpu().tolist() if "style_logits" in aux else None

        for i, ch in enumerate(flat_chunks):
            txt = _sanitize_ocr_latex(tokenizer.decode(pred_ids_cpu[i], stop_at_eos=True).strip())
            entry: Dict[str, object] = {
                "index": i + 1,
                "line_index": ch.line_index,
                "chunk_in_line": ch.chunk_in_line,
                "paragraph_break_before": ch.paragraph_break_before,
                "is_display_math": ch.is_display_math_candidate,
                "bbox": list(ch.bbox),
                "text": txt,
            }
            if dom_preds is not None and font_preds is not None and style_probs is not None:
                entry["predicted_domain"] = ID_TO_DOMAIN[dom_preds[i]]
                entry["predicted_font"] = ID_TO_FONT[font_preds[i]]
                entry["predicted_style"] = {
                    "bold": style_probs[i][0] >= 0.5,
                    "italic": style_probs[i][1] >= 0.5,
                    "underline": style_probs[i][2] >= 0.5,
                    "probabilities": {
                        "bold": round(style_probs[i][0], 3),
                        "italic": round(style_probs[i][1], 3),
                        "underline": round(style_probs[i][2], 3),
                    },
                }
            chunk_results.append(entry)
    else:
        for i, ch in enumerate(flat_chunks):
            t_in = tensors[i].unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
                seq_ids, aux = model.beam_search_decode(
                    t_in,
                    bos_id=tokenizer.bos_id,
                    eos_id=tokenizer.eos_id,
                    beam_size=beam_size,
                    end_to_begin_ids=end_to_begin,
                    no_repeat_ids=no_repeat,
                )
            txt = _sanitize_ocr_latex(tokenizer.decode(seq_ids, stop_at_eos=True).strip())
            entry = {
                "index": i + 1,
                "line_index": ch.line_index,
                "chunk_in_line": ch.chunk_in_line,
                "paragraph_break_before": ch.paragraph_break_before,
                "is_display_math": ch.is_display_math_candidate,
                "bbox": list(ch.bbox),
                "text": txt,
            }
            if "domain_logits" in aux:
                dom_id = int(aux["domain_logits"].argmax(dim=-1).item())
                font_id = int(aux["font_logits"].argmax(dim=-1).item())
                sp = torch.sigmoid(aux["style_logits"][0]).float().cpu().tolist()
                entry["predicted_domain"] = ID_TO_DOMAIN[dom_id]
                entry["predicted_font"] = ID_TO_FONT[font_id]
                entry["predicted_style"] = {
                    "bold": sp[0] >= 0.5,
                    "italic": sp[1] >= 0.5,
                    "underline": sp[2] >= 0.5,
                    "probabilities": {
                        "bold": round(sp[0], 3),
                        "italic": round(sp[1], 3),
                        "underline": round(sp[2], 3),
                    },
                }
            chunk_results.append(entry)

    def _stitch_refs(indices: Sequence[int]) -> Tuple[str, int]:
        lmap: Dict[int, List[Dict[str, object]]] = {}
        for flat_i in indices:
            cr = chunk_results[flat_i]
            lmap.setdefault(int(cr["line_index"]), []).append(cr)
        parts: List[str] = []
        for idx_pos, l_idx in enumerate(sorted(lmap.keys())):
            l_chunks = lmap[l_idx]
            l_txt = " ".join(str(c["text"]) for c in l_chunks if str(c["text"]).strip())
            if idx_pos > 0:
                sep = "\n\n" if bool(l_chunks[0]["paragraph_break_before"]) else "\n"
                parts.append(sep + l_txt)
            else:
                parts.append(l_txt)
        return "".join(parts), len(lmap)

    # Reconstruct each block in top-to-bottom reading order
    doc_blocks_text: List[str] = []
    total_lines = 0
    for b_idx, blk in enumerate(blocks):
        if blk.kind == "table" and blk.table is not None:
            grid: List[List[str]] = []
            for r_idx in range(blk.table.n_rows):
                row_vals: List[str] = []
                for c_idx in range(blk.table.n_cols):
                    cell_txt, _ = _stitch_refs(table_cell_refs.get((b_idx, r_idx, c_idx), []))
                    row_vals.append(cell_txt)
                grid.append(row_vals)
            tbl_ascii = format_ascii_table(grid, has_header=blk.table.has_header)
            if tbl_ascii:
                doc_blocks_text.append(tbl_ascii)
                total_lines += blk.table.n_rows
        elif blk.kind == "box" and blk.box is not None:
            inner_txt, n_ln = _stitch_refs(block_chunk_refs.get(b_idx, []))
            if inner_txt.strip():
                doc_blocks_text.append(format_ascii_box(inner_txt))
                total_lines += max(1, n_ln)
        else:
            lines_txt, n_ln = _stitch_refs(block_chunk_refs.get(b_idx, []))
            if lines_txt.strip():
                doc_blocks_text.append(lines_txt)
                total_lines += n_ln

    full_text = "\n\n".join(doc_blocks_text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate domain / font / style summary across chunks
    doms = [str(c["predicted_domain"]) for c in chunk_results if "predicted_domain" in c]
    fonts = [str(c["predicted_font"]) for c in chunk_results if "predicted_font" in c]
    unique_doms = sorted(set(doms))
    dom_summary = " + ".join(unique_doms) if len(unique_doms) > 1 else (unique_doms[0] if unique_doms else "text")
    font_summary = max(set(fonts), key=fonts.count) if fonts else "—"

    style_summary: Optional[Dict[str, object]] = None
    styles = [c["predicted_style"] for c in chunk_results if "predicted_style" in c]
    if styles:
        p_b = sum(float(s["probabilities"]["bold"]) for s in styles) / len(styles)  # type: ignore[index]
        p_i = sum(float(s["probabilities"]["italic"]) for s in styles) / len(styles)  # type: ignore[index]
        p_u = sum(float(s["probabilities"]["underline"]) for s in styles) / len(styles)  # type: ignore[index]
        style_summary = {
            "bold": any(bool(s["bold"]) for s in styles),  # type: ignore[index]
            "italic": any(bool(s["italic"]) for s in styles),  # type: ignore[index]
            "underline": any(bool(s["underline"]) for s in styles),  # type: ignore[index]
            "probabilities": {
                "bold": round(p_b, 3),
                "italic": round(p_i, 3),
                "underline": round(p_u, 3),
            },
        }

    overlay = draw_document_regions_overlay(norm_pil, blocks)
    result: Dict[str, object] = {
        "text": full_text,
        "mode": "document",
        "num_lines": total_lines,
        "num_chunks": len(chunk_results),
        "num_tables": num_tables,
        "num_boxes": num_boxes,
        "inference_ms": round(elapsed_ms, 1),
        "device": str(device),
        "predicted_domain": dom_summary,
        "predicted_font": font_summary,
        "chunks": chunk_results,
    }
    if style_summary is not None:
        result["predicted_style"] = style_summary
    return result, overlay


def infer_image_file(
    checkpoint_path: Path,
    image_path: Path,
    beam_size: int = 4,
    auto_invert: bool = True,
    auto_crop: bool = False,
    document_mode: bool = False,
) -> Dict[str, object]:
    """Run OCR inference on an arbitrary grayscale/RGB image file (single-line or multi-line document)."""
    device = get_device()
    model, tokenizer, norm_stats, model_cfg, _ = load_checkpoint(checkpoint_path, device=device)
    img = Image.open(image_path)

    # Auto-enable document mode for screenshots significantly taller or wider than a single line
    is_exact_canvas = img.size == (model_cfg.image_width, model_cfg.image_height)
    use_doc = document_mode or (not is_exact_canvas and (img.height > 120 or img.width > 420))

    if use_doc:
        result, _ = infer_document_image(
            model=model,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            pil_image=img,
            device=device,
            beam_size=beam_size,
            auto_invert=auto_invert,
            contrast_stretch=True,
        )
    else:
        use_crop = auto_crop or (not is_exact_canvas)
        result, _ = infer_pil_image(
            model=model,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            pil_image=img,
            device=device,
            beam_size=beam_size,
            auto_invert=auto_invert,
            auto_crop=use_crop,
            contrast_stretch=use_crop,
        )
    result["image"] = str(image_path)
    return result
