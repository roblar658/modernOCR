"""PyTorch Dataset, train-only normalization statistics, and batch collation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .strata import DOMAIN_TO_ID, FONT_TO_ID, SampleRecord
from .tokenizer import OCRTokenizer


@dataclass(frozen=True)
class NormalizationStats:
    """Pixel normalization stats fit strictly on the training split ONLY."""

    mean: float
    std: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"mean": self.mean, "std": self.std}, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "NormalizationStats":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(mean=float(data["mean"]), std=float(data["std"]))


def compute_train_normalization(
    data_dir: Path,
    train_records: Sequence[SampleRecord],
    max_samples: int = 2000,
) -> NormalizationStats:
    """Compute grayscale pixel mean/std strictly on training images (never val/test)."""
    step = max(1, len(train_records) // max_samples)
    subset = train_records[::step]
    sum_px = 0.0
    sum_sq = 0.0
    total_px = 0
    for rec in subset:
        img = Image.open(data_dir / rec.image_relpath).convert("L")
        arr = np.asarray(img, dtype=np.float64) / 255.0
        sum_px += float(arr.sum())
        sum_sq += float((arr * arr).sum())
        total_px += arr.size
    mean = sum_px / max(1, total_px)
    var = max(1e-6, (sum_sq / max(1, total_px)) - mean * mean)
    return NormalizationStats(mean=mean, std=float(np.sqrt(var)))


class OCRStrataDataset(Dataset):
    """Dataset returning normalized grayscale images, encoded targets, and auxiliary metadata."""

    def __init__(
        self,
        data_dir: Path,
        records: Sequence[SampleRecord],
        tokenizer: OCRTokenizer,
        norm_stats: NormalizationStats,
        max_seq_len: int = 64,
        preload_to_ram: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.records = list(records)
        self.tokenizer = tokenizer
        self.norm_stats = norm_stats
        self.max_seq_len = max_seq_len

        # Pre-encode token sequences once for fast DataLoader collation
        self._encoded_tokens: List[torch.Tensor] = []
        for rec in self.records:
            token_ids = self.tokenizer.encode(rec.target_text, add_special=True)
            if len(token_ids) > self.max_seq_len:
                token_ids = token_ids[: self.max_seq_len - 1] + [self.tokenizer.eos_id]
            self._encoded_tokens.append(torch.tensor(token_ids, dtype=torch.long))

        # Optional RAM cache of uint8 grayscale images (~37 KB/image -> ~330 MB for 9k images)
        self._image_cache: np.ndarray | None = None
        if preload_to_ram and self.records:
            first = np.asarray(Image.open(self.data_dir / self.records[0].image_relpath).convert("L"), dtype=np.uint8)
            cache = np.empty((len(self.records), first.shape[0], first.shape[1]), dtype=np.uint8)
            cache[0] = first
            for i in range(1, len(self.records)):
                cache[i] = np.asarray(
                    Image.open(self.data_dir / self.records[i].image_relpath).convert("L"), dtype=np.uint8
                )
            self._image_cache = cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[index]
        if self._image_cache is not None:
            raw = self._image_cache[index]
        else:
            raw = np.asarray(Image.open(self.data_dir / rec.image_relpath).convert("L"), dtype=np.uint8)
        arr = raw.astype(np.float32) * (1.0 / 255.0)
        arr = (arr - self.norm_stats.mean) / max(self.norm_stats.std, 1e-4)
        image_tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

        style_vec = torch.tensor(
            [float(rec.bold), float(rec.italic), float(rec.underline)],
            dtype=torch.float32,
        )
        return {
            "image": image_tensor,
            "tokens": self._encoded_tokens[index],
            "domain_id": torch.tensor(DOMAIN_TO_ID[rec.domain], dtype=torch.long),
            "font_id": torch.tensor(FONT_TO_ID[rec.font], dtype=torch.long),
            "style_vec": style_vec,
            "record": rec,
        }


def make_collate_fn(pad_id: int):
    """Create a collate function that right-pads token sequences with `pad_id`."""

    def collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        images = torch.stack([b["image"] for b in batch], dim=0)  # (B, 1, H, W)
        seqs = [b["tokens"] for b in batch]
        max_len = max(s.size(0) for s in seqs)
        padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, : s.size(0)] = s

        return {
            "images": images,
            "tokens": padded,
            "domain_ids": torch.stack([b["domain_id"] for b in batch], dim=0),
            "font_ids": torch.stack([b["font_id"] for b in batch], dim=0),
            "style_vecs": torch.stack([b["style_vec"] for b in batch], dim=0),
            "records": [b["record"] for b in batch],
        }

    return collate
