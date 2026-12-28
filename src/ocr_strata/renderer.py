"""Unified image renderer for Text, Greek, and 2D Math samples + train-only OCR augmentations."""

from __future__ import annotations

import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .config import StyleSpec
from .fonts import FontManager
from .math_renderer import MathNode, RenderBox, add_underline_to_box, render_math_node, render_styled_text_box


class SampleRenderer:
    """Renders text, Greek, and 2D Math AST nodes onto standardized grayscale canvases."""

    def __init__(
        self,
        font_manager: FontManager,
        image_height: int = 96,
        image_width: int = 384,
    ) -> None:
        self.font_manager = font_manager
        self.image_height = image_height
        self.image_width = image_width

    def _box_to_canvas(
        self,
        box: RenderBox,
        augment: bool,
        rng: random.Random,
        font_size: int = 24,
    ) -> Image.Image:
        """Place ink mask onto standardized grayscale canvas (black ink on light paper).

        Preserves true font size whenever the box fits inside the canvas; only scales down
        proportionally when tall/wide 2D expressions exceed available canvas margins.
        """
        ink = box.ink
        pad_x = 12
        pad_y = 6
        max_w = self.image_width - 2 * pad_x
        max_h = self.image_height - 2 * pad_y

        w, h = ink.size
        scale = min(1.0, max_w / max(1, w), max_h / max(1, h))
        if scale < 1.0:
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            ink = ink.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
            w, h = new_w, new_h

        # Optional mild rotation on training split ONLY
        if augment and rng.random() < 0.55:
            angle = rng.uniform(-2.0, 2.0)
            ink = ink.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
            bb = ink.getbbox()
            if bb is not None:
                ink = ink.crop(bb)
            w, h = ink.size
            scale2 = min(1.0, max_w / max(1, w), max_h / max(1, h))
            if scale2 < 1.0:
                ink = ink.resize(
                    (max(1, int(round(w * scale2))), max(1, int(round(h * scale2)))),
                    resample=Image.Resampling.LANCZOS,
                )
                w, h = ink.size

        # Position on canvas: centered cleanly for val/test, jittered for train
        avail_x = max(0, max_w - w)
        avail_y = max(0, max_h - h)
        if augment:
            offset_x = pad_x + (rng.randint(0, avail_x) if avail_x > 0 else 0)
            offset_y = pad_y + (rng.randint(0, avail_y) if avail_y > 0 else 0)
        else:
            offset_x = pad_x + avail_x // 2
            offset_y = pad_y + avail_y // 2

        full_ink = Image.new("L", (self.image_width, self.image_height), 0)
        full_ink.paste(ink, (offset_x, offset_y))

        is_tiny = (font_size <= 15) or (h <= 18)

        # Optional mild morphological bleed/thinning on training split ONLY
        # Avoid heavy 3x3 MaxFilter dilation on tiny 14px glyphs where 1px thickening blurs thin strokes
        if augment and rng.random() < (0.08 if is_tiny else 0.15):
            if (not is_tiny) and rng.random() < 0.5:
                full_ink = full_ink.filter(ImageFilter.MaxFilter(3))
            else:
                full_ink = full_ink.filter(ImageFilter.GaussianBlur(0.30 if is_tiny else 0.45))

        ink_arr = np.asarray(full_ink, dtype=np.float32) / 255.0

        # Subtle font-rendering gamma variation simulating Windows ClearType / browser antialiasing
        if augment and rng.random() < 0.30:
            gamma = rng.uniform(0.84, 1.18)
            ink_arr = np.power(np.clip(ink_arr, 0.0, 1.0), gamma)

        if augment:
            bg_val = rng.uniform(226.0, 255.0)
            ink_val = rng.uniform(5.0, 58.0)
        else:
            bg_val = 250.0
            ink_val = 15.0

        img_arr = bg_val - ink_arr * (bg_val - ink_val)

        if augment:
            # Subtle horizontal/vertical illumination gradient
            if rng.random() < 0.35:
                gx = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), self.image_width, dtype=np.float32)
                img_arr = img_arr + gx[None, :]
            # Subtle sensor Gaussian noise
            if rng.random() < 0.65:
                sigma = rng.uniform(0.8, 3.8 if is_tiny else 5.5)
                np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
                img_arr = img_arr + np_rng.normal(0.0, sigma, size=img_arr.shape).astype(np.float32)

        img_arr = np.clip(img_arr, 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(img_arr, mode="L")

        if augment:
            # Simulate downscaled/soft Windows screenshots (gentler on 14px so tiny glyphs stay legible)
            if rng.random() < (0.20 if is_tiny else 0.32):
                ds = rng.uniform(0.80, 0.94) if is_tiny else rng.uniform(0.58, 0.86)
                dw = max(32, int(round(self.image_width * ds)))
                dh = max(16, int(round(self.image_height * ds)))
                out = out.resize((dw, dh), resample=Image.Resampling.BILINEAR).resize(
                    (self.image_width, self.image_height), resample=Image.Resampling.BILINEAR
                )
            if rng.random() < (0.25 if is_tiny else 0.35):
                out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.15, 0.40 if is_tiny else 0.70)))

        return out

    def render_text(
        self,
        text: str,
        family_slug: str,
        size: int,
        style: StyleSpec,
        augment: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Image.Image:
        rng = rng or random.Random(0)
        box = render_styled_text_box(
            text=text,
            font_manager=self.font_manager,
            family_slug=family_slug,
            size=size,
            bold=style.bold,
            italic=style.italic,
        )
        if style.underline:
            box = add_underline_to_box(box, size=size, bold=style.bold)
        return self._box_to_canvas(box, augment=augment, rng=rng, font_size=size)

    def render_math(
        self,
        node: MathNode,
        family_slug: str,
        size: int,
        style: StyleSpec,
        augment: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Image.Image:
        rng = rng or random.Random(0)
        box = render_math_node(
            node=node,
            font_manager=self.font_manager,
            family_slug=family_slug,
            size=size,
            style=style,
        )
        return self._box_to_canvas(box, augment=augment, rng=rng, font_size=size)
