"""Pure-Python 2D Math AST & Pillow Typesetting Engine.

Renders integrals, double/triple/contour integrals, matrices (pmatrix/bmatrix/vmatrix),
vectors (arrow, wide arrow, hat, bar, norm, column vectors), fractions, sums, products,
limits, roots, and scripts with full support for all 8 (bold, italic, underline) style
combinations across all 5 free-license fonts and multiple font sizes.

Every AST node simultaneously produces:
  1. Exact canonical LaTeX/Unicode ground-truth transcription (`.to_latex()`)
  2. Pixel-crisp 2D ink-mask Box aligned on the mathematical axis (`.render(...)`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import StyleSpec
from .fonts import FontManager


@dataclass
class RenderBox:
    """Grayscale ink mask (0 = background, 255 = full ink) with math axis alignment."""

    ink: Image.Image  # mode 'L'
    axis_y: int  # vertical math axis coordinate from top

    @property
    def width(self) -> int:
        return self.ink.width

    @property
    def height(self) -> int:
        return self.ink.height

    @property
    def descent(self) -> int:
        return self.height - self.axis_y


def _max_composite(dst: Image.Image, src: Image.Image, xy: Tuple[int, int]) -> None:
    """Paste ink mask `src` onto `dst` using per-pixel max to preserve antialiasing."""
    x, y = xy
    if src.width == 0 or src.height == 0:
        return
    # Clip cleanly within destination bounds
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(dst.width, x + src.width)
    y1 = min(dst.height, y + src.height)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    dst_crop = np.asarray(dst.crop((x0, y0, x1, y1)), dtype=np.uint8)
    src_crop = np.asarray(src.crop((sx0, sy0, sx1, sy1)), dtype=np.uint8)
    merged = np.maximum(dst_crop, src_crop)
    dst.paste(Image.fromarray(merged, mode="L"), (x0, y0))


def _apply_synthetic_bold(ink: Image.Image, strength: int = 1) -> Image.Image:
    """Horizontal 1-2px emboldening for single-weight math fallback glyphs."""
    arr = np.asarray(ink, dtype=np.uint8)
    pad = max(1, strength)
    out = np.zeros((arr.shape[0], arr.shape[1] + pad), dtype=np.uint8)
    out[:, : arr.shape[1]] = arr
    for shift in range(1, pad + 1):
        out[:, shift : shift + arr.shape[1]] = np.maximum(
            out[:, shift : shift + arr.shape[1]], arr
        )
    return Image.fromarray(out, mode="L")


def _apply_synthetic_italic(ink: Image.Image, shear: float = 0.21) -> Image.Image:
    """Affine horizontal italic slant (~12 deg) for fallback glyphs lacking an italic file."""
    w, h = ink.size
    extra = int(round(abs(shear) * h)) + 2
    # Shift top right relative to bottom: x_src = x_dst + shear * (y_dst - h)
    # PIL AFFINE maps output (x, y) -> input (a*x + b*y + c, d*x + e*y + f)
    new_w = w + extra
    coeffs = (1.0, shear, -shear * h, 0.0, 1.0, 0.0)
    return ink.transform((new_w, h), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)


def render_styled_text_box(
    text: str,
    font_manager: FontManager,
    family_slug: str,
    size: int,
    bold: bool,
    italic: bool,
    extra_tracking: int = 0,
) -> RenderBox:
    """Render any Unicode string (Latin, Norwegian, Greek, Math) with per-glyph fallback."""
    if not text:
        return RenderBox(Image.new("L", (1, max(8, size)), 0), axis_y=max(4, size // 2))

    # Measure primary font metrics to establish a consistent baseline and math axis
    prim_var = font_manager.get_variant(family_slug, bold=bold, italic=italic)
    prim_font = font_manager.get_pil_font(prim_var.path, size)
    ascent, descent = prim_font.getmetrics()
    ascent = max(ascent, int(size * 0.75))
    descent = max(descent, int(size * 0.25))

    # Group consecutive runs that resolve to the same (variant, synth_bold, synth_italic)
    # for natural kerning while falling back cleanly per character when needed.
    runs: List[Tuple[str, Path, bool, bool]] = []
    for ch in text:
        if ch == " ":
            if runs and runs[-1][1] == prim_var.path and not runs[-1][2] and not runs[-1][3]:
                runs[-1] = (runs[-1][0] + ch, runs[-1][1], runs[-1][2], runs[-1][3])
            else:
                runs.append((ch, prim_var.path, False, False))
            continue
        var, sb, si = font_manager.resolve_char_font(ch, family_slug, bold=bold, italic=italic)
        if runs and runs[-1][1] == var.path and runs[-1][2] == sb and runs[-1][3] == si:
            runs[-1] = (runs[-1][0] + ch, var.path, sb, si)
        else:
            runs.append((ch, var.path, sb, si))

    # Render each run onto a generous temporary canvas anchored at a shared baseline
    pad_top = max(8, size)
    pad_bot = max(8, size // 2)
    baseline_y = pad_top + ascent
    temp_h = baseline_y + descent + pad_bot

    run_images: List[Tuple[Image.Image, int]] = []
    total_w = 0
    for seg, fpath, sb, si in runs:
        fnt = font_manager.get_pil_font(fpath, size)
        bbox = fnt.getbbox(seg, anchor="ls")
        adv = int(round(fnt.getlength(seg)))
        if bbox is None:
            w = max(adv, max(2, size // 3))
            img = Image.new("L", (w, temp_h), 0)
            run_images.append((img, w))
            total_w += w + extra_tracking
            continue
        left, top, right, bottom = bbox
        x_off = max(0, -left) + 2
        w_canvas = max(right + x_off + 4, adv + x_off + 2)
        img = Image.new("L", (w_canvas, temp_h), 0)
        draw = ImageDraw.Draw(img)
        draw.text((x_off, baseline_y), seg, fill=255, font=fnt, anchor="ls")
        if sb:
            img = _apply_synthetic_bold(img, strength=max(1, size // 22))
        if si:
            img = _apply_synthetic_italic(img, shear=0.20)
        # Advance width should accommodate glyph ink without clipping
        used_bbox = img.getbbox()
        eff_adv = max(adv, (used_bbox[2] - x_off + 1) if used_bbox else adv)
        run_images.append((img, max(eff_adv, 1)))
        total_w += max(eff_adv, 1) + extra_tracking

    canvas_w = max(4, total_w + 12)
    canvas = Image.new("L", (canvas_w, temp_h), 0)
    cursor_x = 4
    for img, eff_adv in run_images:
        _max_composite(canvas, img, (cursor_x - 2, 0))
        cursor_x += eff_adv + extra_tracking

    # Trim horizontal & vertical empty space while keeping minimum vertical room
    bb = canvas.getbbox()
    if bb is None:
        h = max(8, ascent + descent)
        return RenderBox(Image.new("L", (max(4, total_w), h), 0), axis_y=int(h * 0.52))

    # Math axis sits ~0.34*ascent above the text baseline (center of '+' and '=')
    raw_axis_y = baseline_y - int(round(ascent * 0.34))
    y0 = max(0, min(bb[1] - 1, raw_axis_y - max(4, int(size * 0.35))))
    y1 = min(temp_h, max(bb[3] + 1, baseline_y + max(2, descent // 2)))
    x0 = max(0, bb[0] - 1)
    x1 = min(canvas_w, bb[2] + 1)
    cropped = canvas.crop((x0, y0, x1, y1))
    return RenderBox(cropped, axis_y=raw_axis_y - y0)


def add_underline_to_box(box: RenderBox, size: int, bold: bool) -> RenderBox:
    """Draw a crisp underline beneath the rendered box, scaling stroke width with size & bold."""
    thickness = max(1, int(round(size * (0.095 if bold else 0.062))))
    gap = max(2, int(round(size * 0.10)))
    new_h = box.height + gap + thickness + 1
    out = Image.new("L", (box.width, new_h), 0)
    out.paste(box.ink, (0, 0))
    draw = ImageDraw.Draw(out)
    y_top = box.height + gap
    draw.rectangle((0, y_top, max(0, box.width - 1), y_top + thickness - 1), fill=255)
    return RenderBox(out, axis_y=box.axis_y)


# ---------------------------------------------------------------------------
# 2D Math AST Nodes
# ---------------------------------------------------------------------------


class MathNode:
    """Base node for 2D mathematical expressions."""

    def to_latex(self) -> str:
        raise NotImplementedError

    def render(
        self,
        font_manager: FontManager,
        family_slug: str,
        size: int,
        bold: bool,
        italic: bool,
    ) -> RenderBox:
        raise NotImplementedError


@dataclass(frozen=True)
class Sym(MathNode):
    """Atomic text/symbol/number/Greek sequence with optional font/style override."""

    display: str
    latex: Optional[str] = None
    force_italic: Optional[bool] = None
    force_bold: Optional[bool] = None
    force_font: Optional[str] = None

    def to_latex(self) -> str:
        return self.latex if self.latex is not None else self.display

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        b = self.force_bold if self.force_bold is not None else bold
        i = self.force_italic if self.force_italic is not None else italic
        fam = self.force_font if (self.force_font is not None and (self.force_font, b, i) in font_manager._variants) else family_slug
        return render_styled_text_box(self.display, font_manager, fam, size, bold=b, italic=i)


@dataclass(frozen=True)
class Seq(MathNode):
    """Horizontal sequence aligned along the mathematical axis."""

    items: Tuple[MathNode, ...]
    spacing_ratio: float = 0.14
    latex_sep: str = " "

    def to_latex(self) -> str:
        parts = [it.to_latex() for it in self.items]
        return self.latex_sep.join(parts)

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        boxes = [it.render(font_manager, family_slug, size, bold, italic) for it in self.items]
        gap = max(1, int(round(size * self.spacing_ratio)))
        return _hstack_boxes(boxes, gap=gap)


def _hstack_boxes(boxes: Sequence[RenderBox], gap: int = 2) -> RenderBox:
    if not boxes:
        return RenderBox(Image.new("L", (1, 10), 0), axis_y=5)
    top = max(b.axis_y for b in boxes)
    bot = max(b.descent for b in boxes)
    total_w = sum(b.width for b in boxes) + gap * max(0, len(boxes) - 1)
    canvas = Image.new("L", (max(1, total_w), max(1, top + bot)), 0)
    x = 0
    for b in boxes:
        _max_composite(canvas, b.ink, (x, top - b.axis_y))
        x += b.width + gap
    return RenderBox(canvas, axis_y=top)


@dataclass(frozen=True)
class Frac(MathNode):
    """2D Fraction: numerator centered above bar, denominator centered below."""

    num: MathNode
    den: MathNode

    def to_latex(self) -> str:
        return f"\\frac{{{self.num.to_latex()}}}{{{self.den.to_latex()}}}"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        sub_sz = max(10, int(round(size * 0.78)))
        num_box = self.num.render(font_manager, family_slug, sub_sz, bold, italic)
        den_box = self.den.render(font_manager, family_slug, sub_sz, bold, italic)

        bar_h = max(1, int(round(size * (0.095 if bold else 0.062))))
        pad_x = max(3, int(round(size * 0.16)))
        gap_y = max(2, int(round(size * 0.11)))

        w = max(num_box.width, den_box.width) + 2 * pad_x
        h = num_box.height + gap_y + bar_h + gap_y + den_box.height
        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)

        _max_composite(canvas, num_box.ink, ((w - num_box.width) // 2, 0))
        bar_y = num_box.height + gap_y
        draw.rectangle((1, bar_y, w - 2, bar_y + bar_h - 1), fill=255)
        _max_composite(canvas, den_box.ink, ((w - den_box.width) // 2, bar_y + bar_h + gap_y))

        axis_y = bar_y + bar_h // 2
        return RenderBox(canvas, axis_y=axis_y)


@dataclass(frozen=True)
class Script(MathNode):
    """Base with optional subscript and/or superscript."""

    base: MathNode
    sub: Optional[MathNode] = None
    sup: Optional[MathNode] = None

    def to_latex(self) -> str:
        out = self.base.to_latex()
        if self.sub is not None:
            out += f"_{{{self.sub.to_latex()}}}"
        if self.sup is not None:
            out += f"^{{{self.sup.to_latex()}}}"
        return out

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        base_box = self.base.render(font_manager, family_slug, size, bold, italic)
        sub_sz = max(9, int(round(size * 0.62)))
        sub_box = self.sub.render(font_manager, family_slug, sub_sz, bold, italic) if self.sub else None
        sup_box = self.sup.render(font_manager, family_slug, sub_sz, bold, italic) if self.sup else None

        script_w = max(sub_box.width if sub_box else 0, sup_box.width if sup_box else 0)
        gap_x = max(1, size // 18)

        # Compute vertical placement relative to base_box top = 0
        sup_y = -(sup_box.height // 2) if sup_box else 0
        sub_y = base_box.height - (sub_box.height // 2) if sub_box else base_box.height
        # Prevent overlap if both sub and sup exist
        if sup_box and sub_box:
            sup_bottom = sup_y + sup_box.height
            if sub_y <= sup_bottom + 1:
                mid = (sup_bottom + sub_y) // 2
                sup_y = mid - sup_box.height - 1
                sub_y = mid + 1

        min_y = min(0, sup_y if sup_box else 0)
        max_y = max(base_box.height, (sub_y + sub_box.height) if sub_box else base_box.height)

        w = base_box.width + (gap_x + script_w if script_w > 0 else 0)
        h = max_y - min_y
        canvas = Image.new("L", (w, h), 0)
        shift_y = -min_y
        _max_composite(canvas, base_box.ink, (0, shift_y))
        if sup_box:
            _max_composite(canvas, sup_box.ink, (base_box.width + gap_x, sup_y + shift_y))
        if sub_box:
            _max_composite(canvas, sub_box.ink, (base_box.width + gap_x, sub_y + shift_y))

        return RenderBox(canvas, axis_y=base_box.axis_y + shift_y)


def _draw_closed_integral_loop(
    base_ink: Image.Image,
    n_stems: int,
    size: int,
    bold: bool,
) -> Image.Image:
    """Overlay a smooth 2x-supersampled closed circle/oval loop around 1, 2, or 3 integral stems."""
    w, h = base_ink.size
    stroke = max(1, int(round(size * (0.092 if bold else 0.062))))
    ss = 2
    pad_x = max(2, stroke + 1)
    out_w = w + 2 * pad_x
    canvas = Image.new("L", (out_w, h), 0)
    _max_composite(canvas, base_ink, (pad_x, 0))

    loop_hi = Image.new("L", (out_w * ss, h * ss), 0)
    draw = ImageDraw.Draw(loop_hi)
    cx = (out_w * ss) / 2.0
    cy = (h * ss) / 2.0
    if n_stems <= 1:
        rx = max(4.0 * ss, min(w * 0.44, h * 0.21) * ss)
        ry = rx
    else:
        rx = max(5.0 * ss, (w * 0.48) * ss)
        ry = max(4.0 * ss, min(h * 0.22, size * 0.34) * ss)
    bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
    draw.ellipse(bbox, outline=255, width=max(2, stroke * ss))
    loop_img = loop_hi.resize((out_w, h), resample=Image.Resampling.LANCZOS)
    _max_composite(canvas, loop_img, (0, 0))
    return canvas


def _render_composite_integral_glyph(
    kind: str,
    font_manager: FontManager,
    family_slug: str,
    op_size: int,
    size: int,
    bold: bool,
    italic: bool,
) -> RenderBox:
    """Render authentic LaTeX/KaTeX multi-integrals (∫∫, ∫∫∫, ∫∫∫∫, ∫⋯∫) and closed loops (∮, ∯, ∰)."""
    single_raw = render_styled_text_box("∫", font_manager, family_slug, op_size, bold=bold, italic=italic)
    if kind == "int":
        return RenderBox(single_raw.ink, axis_y=single_raw.height // 2)

    if kind == "idotsint":
        dots_sz = max(10, int(round(size * 0.95)))
        dots_box = render_styled_text_box("⋯", font_manager, family_slug, dots_sz, bold=bold, italic=False)
        s_box = RenderBox(single_raw.ink, axis_y=single_raw.height // 2)
        d_box = RenderBox(dots_box.ink, axis_y=dots_box.height // 2)
        return _hstack_boxes([s_box, d_box, s_box], gap=max(1, size // 12))

    stem_counts = {
        "iint": (2, False),
        "iiint": (3, False),
        "iiiint": (4, False),
        "oint": (1, True),
        "oiint": (2, True),
        "oiiint": (3, True),
    }
    n_stems, is_closed = stem_counts[kind]
    sw, sh = single_raw.ink.size
    # Tight horizontal overlap matching LaTeX \!\! kerning while keeping every integral stem distinct
    step_x = max(4, int(round(sw * (0.60 if n_stems >= 3 else 0.62))))
    total_w = sw + step_x * (n_stems - 1)
    stems_img = Image.new("L", (total_w, sh), 0)
    for k in range(n_stems):
        _max_composite(stems_img, single_raw.ink, (k * step_x, 0))

    if is_closed:
        stems_img = _draw_closed_integral_loop(stems_img, n_stems=n_stems, size=size, bold=bold)
    return RenderBox(stems_img, axis_y=stems_img.height // 2)


@dataclass(frozen=True)
class Integral(MathNode):
    """Single, double, triple, quadruple, n-fold, or closed contour/surface/volume integral."""

    kind: str  # "int", "iint", "iiint", "iiiint", "idotsint", "oint", "oiint", "oiiint"
    lower: Optional[MathNode] = None
    upper: Optional[MathNode] = None
    body: Optional[MathNode] = None
    limits_below: bool = False
    composite: Optional[bool] = None

    _GLYPH_MAP = {
        "int": ("∫", r"\int"),
        "iint": ("∬", r"\iint"),
        "iiint": ("∭", r"\iiint"),
        "iiiint": ("⨌", r"\iiiint"),
        "idotsint": ("∫⋯∫", r"\idotsint"),
        "oint": ("∮", r"\oint"),
        "oiint": ("∯", r"\oiint"),
        "oiiint": ("∰", r"\oiiint"),
    }

    def to_latex(self) -> str:
        _, cmd = self._GLYPH_MAP[self.kind]
        out = cmd
        if self.lower is not None:
            out += f"_{{{self.lower.to_latex()}}}"
        if self.upper is not None:
            out += f"^{{{self.upper.to_latex()}}}"
        if self.body is not None:
            out += " " + self.body.to_latex()
        return out

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        glyph, _ = self._GLYPH_MAP[self.kind]
        op_size = max(16, int(round(size * 1.55)))
        use_composite = (
            self.composite
            if self.composite is not None
            else (self.kind == "idotsint" or (family_slug == "KaTeX" and self.kind != "int"))
        )
        if use_composite:
            op_box = _render_composite_integral_glyph(
                self.kind, font_manager, family_slug, op_size, size, bold, italic
            )
        else:
            op_raw = render_styled_text_box(glyph, font_manager, family_slug, op_size, bold=bold, italic=italic)
            op_box = RenderBox(op_raw.ink, axis_y=op_raw.height // 2)

        lim_sz = max(9, int(round(size * 0.58)))
        low_box = self.lower.render(font_manager, family_slug, lim_sz, bold, italic) if self.lower else None
        up_box = self.upper.render(font_manager, family_slug, lim_sz, bold, italic) if self.upper else None

        if low_box or up_box:
            if self.limits_below and up_box is None and low_box is not None:
                # Display-style centered domain subscript directly underneath integral(s), e.g. \iint_S, \oiint_{\partial V}
                gap_y = max(1, size // 14)
                w = max(op_box.width, low_box.width)
                h = op_box.height + gap_y + low_box.height
                canvas = Image.new("L", (w, h), 0)
                _max_composite(canvas, op_box.ink, ((w - op_box.width) // 2, 0))
                _max_composite(canvas, low_box.ink, ((w - low_box.width) // 2, op_box.height + gap_y))
                op_full = RenderBox(canvas, axis_y=op_box.axis_y)
            else:
                gap = max(1, size // 14)
                # Measure actual right ink edge of top vs bottom of slanted integral glyph so
                # lower limits tuck closely next to the lower stem just like authentic KaTeX/LaTeX!
                op_arr = np.asarray(op_box.ink, dtype=np.uint8)
                oh, ow = op_arr.shape
                top_band = op_arr[: max(1, oh // 3), :]
                bot_band = op_arr[max(0, (oh * 2) // 3) :, :]
                top_cols = np.where(top_band > 24)[1]
                bot_cols = np.where(bot_band > 24)[1]
                top_right = (int(top_cols.max()) + 1) if len(top_cols) > 0 else ow
                bot_right = (int(bot_cols.max()) + 1) if len(bot_cols) > 0 else ow

                up_x = top_right + gap
                low_x = bot_right + gap
                # Place upper limit next to top-right hook and lower limit next to bottom stem
                up_y = -max(0, up_box.height // 5) if up_box else 0
                low_y = op_box.height - (low_box.height * 4 // 5) if low_box else op_box.height
                min_y = min(0, up_y if up_box else 0)
                max_y = max(op_box.height, (low_y + low_box.height) if low_box else op_box.height)

                w = max(
                    ow,
                    (up_x + up_box.width) if up_box else 0,
                    (low_x + low_box.width) if low_box else 0,
                )
                h = max_y - min_y
                canvas = Image.new("L", (w, h), 0)
                sy = -min_y
                _max_composite(canvas, op_box.ink, (0, sy))
                if up_box:
                    _max_composite(canvas, up_box.ink, (up_x, up_y + sy))
                if low_box:
                    _max_composite(canvas, low_box.ink, (low_x, low_y + sy))
                op_full = RenderBox(canvas, axis_y=op_box.axis_y + sy)
        else:
            op_full = op_box

        if self.body is None:
            return op_full
        body_box = self.body.render(font_manager, family_slug, size, bold, italic)
        return _hstack_boxes([op_full, body_box], gap=max(3, size // 5))


@dataclass(frozen=True)
class BigOp(MathNode):
    """Big operator (sum, product, limit) with stacked below/above limits."""

    kind: str  # "sum", "prod", "lim"
    lower: Optional[MathNode] = None
    upper: Optional[MathNode] = None
    body: Optional[MathNode] = None

    _OP_MAP = {
        "sum": ("∑", r"\sum", 1.38),
        "prod": ("∏", r"\prod", 1.38),
        "lim": ("lim", r"\lim", 1.00),
    }

    def to_latex(self) -> str:
        _, cmd, _ = self._OP_MAP[self.kind]
        out = cmd
        if self.lower is not None:
            out += f"_{{{self.lower.to_latex()}}}"
        if self.upper is not None:
            out += f"^{{{self.upper.to_latex()}}}"
        if self.body is not None:
            out += " " + self.body.to_latex()
        return out

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        glyph, _, scale = self._OP_MAP[self.kind]
        op_sz = max(12, int(round(size * scale)))
        op_raw = render_styled_text_box(glyph, font_manager, family_slug, op_sz, bold=bold, italic=italic)
        op_box = RenderBox(op_raw.ink, axis_y=op_raw.height // 2 if self.kind != "lim" else op_raw.axis_y)

        lim_sz = max(9, int(round(size * 0.58)))
        low_box = self.lower.render(font_manager, family_slug, lim_sz, bold, italic) if self.lower else None
        up_box = self.upper.render(font_manager, family_slug, lim_sz, bold, italic) if self.upper else None

        gap_y = max(1, size // 12)
        w = max(op_box.width, low_box.width if low_box else 0, up_box.width if up_box else 0)
        up_h = (up_box.height + gap_y) if up_box else 0
        low_h = (low_box.height + gap_y) if low_box else 0
        h = up_h + op_box.height + low_h
        canvas = Image.new("L", (w, h), 0)
        if up_box:
            _max_composite(canvas, up_box.ink, ((w - up_box.width) // 2, 0))
        _max_composite(canvas, op_box.ink, ((w - op_box.width) // 2, up_h))
        if low_box:
            _max_composite(canvas, low_box.ink, ((w - low_box.width) // 2, up_h + op_box.height + gap_y))
        op_full = RenderBox(canvas, axis_y=up_h + op_box.axis_y)

        if self.body is None:
            return op_full
        body_box = self.body.render(font_manager, family_slug, size, bold, italic)
        return _hstack_boxes([op_full, body_box], gap=max(3, size // 5))


def _draw_delimiter(kind: str, side: str, height: int, size: int, bold: bool) -> Image.Image:
    """Draw crisp scalable matrix delimiter ('pmatrix', 'bmatrix', 'vmatrix')."""
    stroke = max(1, int(round(size * (0.095 if bold else 0.062))))
    h = max(12, height)

    if kind == "vmatrix":
        w = max(4, stroke + 4)
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        cx = w // 2
        draw.rectangle((cx - stroke // 2, 1, cx - stroke // 2 + stroke - 1, h - 2), fill=255)
        return img

    if kind == "bmatrix":
        arm = max(4, int(round(size * 0.25)))
        w = arm + stroke + 2
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        if side == "left":
            x = 1
            draw.rectangle((x, 1, x + stroke - 1, h - 2), fill=255)
            draw.rectangle((x, 1, x + arm, 1 + stroke - 1), fill=255)
            draw.rectangle((x, h - 1 - stroke, x + arm, h - 2), fill=255)
        else:
            x = w - 1 - stroke
            draw.rectangle((x, 1, x + stroke - 1, h - 2), fill=255)
            draw.rectangle((w - 1 - arm, 1, w - 2, 1 + stroke - 1), fill=255)
            draw.rectangle((w - 1 - arm, h - 1 - stroke, w - 2, h - 2), fill=255)
        return img

    # Smooth curved parenthesis drawn at 2x supersampling for clean antialiasing
    ss = 2
    w = max(6, int(round(max(size * 0.30, h * 0.14)))) + stroke
    W, H = w * ss, h * ss
    img_hi = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img_hi)
    pts: List[Tuple[float, float]] = []
    steps = max(16, h)
    margin = stroke * ss + 1
    for idx in range(steps + 1):
        t = idx / steps  # 0..1
        # Quadratic curve bowing outward at t=0.5
        bend = 4.0 * t * (1.0 - t)
        if side == "left":
            x = (W - margin) - bend * (W - 2 * margin)
        else:
            x = margin + bend * (W - 2 * margin)
        y = margin + t * (H - 2 * margin)
        pts.append((x, y))
    draw.line(pts, fill=255, width=max(2, stroke * ss), joint="curve")
    return img_hi.resize((w, h), resample=Image.Resampling.LANCZOS)


@dataclass(frozen=True)
class Matrix(MathNode):
    """2D Matrix / Column Vector / Determinant with scalable delimiters."""

    rows: Tuple[Tuple[MathNode, ...], ...]
    delim: str = "pmatrix"  # "pmatrix", "bmatrix", "vmatrix"

    def to_latex(self) -> str:
        row_strs = [" & ".join(cell.to_latex() for cell in row) for row in self.rows]
        inner = r" \\ ".join(row_strs)
        return f"\\begin{{{self.delim}}} {inner} \\end{{{self.delim}}}"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        n_rows = len(self.rows)
        n_cols = len(self.rows[0])
        cell_sz = max(10, int(round(size * (0.72 if n_rows >= 3 else 0.80))))

        rendered: List[List[RenderBox]] = [
            [cell.render(font_manager, family_slug, cell_sz, bold, italic) for cell in row]
            for row in self.rows
        ]
        col_w = [max(rendered[r][c].width for r in range(n_rows)) for c in range(n_cols)]
        row_top = [max(rendered[r][c].axis_y for c in range(n_cols)) for r in range(n_rows)]
        row_bot = [max(rendered[r][c].descent for c in range(n_cols)) for r in range(n_rows)]
        row_h = [row_top[r] + row_bot[r] for r in range(n_rows)]

        gap_x = max(5, int(round(cell_sz * 0.48)))
        gap_y = max(3, int(round(cell_sz * 0.24)))

        grid_w = sum(col_w) + gap_x * max(0, n_cols - 1)
        grid_h = sum(row_h) + gap_y * max(0, n_rows - 1)
        pad_y = max(2, cell_sz // 6)
        delim_h = grid_h + 2 * pad_y

        left_d = _draw_delimiter(self.delim, "left", delim_h, cell_sz, bold)
        right_d = _draw_delimiter(self.delim, "right", delim_h, cell_sz, bold)
        pad_d = max(2, cell_sz // 6)

        total_w = left_d.width + pad_d + grid_w + pad_d + right_d.width
        canvas = Image.new("L", (total_w, delim_h), 0)
        _max_composite(canvas, left_d, (0, 0))
        _max_composite(canvas, right_d, (total_w - right_d.width, 0))

        y = pad_y
        for r in range(n_rows):
            x = left_d.width + pad_d
            for c in range(n_cols):
                b = rendered[r][c]
                cx = x + (col_w[c] - b.width) // 2
                cy = y + (row_top[r] - b.axis_y)
                _max_composite(canvas, b.ink, (cx, cy))
                x += col_w[c] + gap_x
            y += row_h[r] + gap_y

        return RenderBox(canvas, axis_y=delim_h // 2)


@dataclass(frozen=True)
class Vector(MathNode):
    """Vector accents & notation: \\vec, \\overrightarrow, \\hat, \\bar, \\mathbf, norm."""

    inner: MathNode
    style: str = "vec"  # "vec", "overrightarrow", "hat", "bar", "mathbf", "norm"

    def to_latex(self) -> str:
        s = self.inner.to_latex()
        if self.style == "norm":
            return f"\\|{s}\\|"
        return f"\\{self.style}{{{s}}}"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        if self.style == "mathbf":
            return self.inner.render(font_manager, family_slug, size, bold=True, italic=italic)

        inner_box = self.inner.render(font_manager, family_slug, size, bold, italic)
        stroke = max(1, int(round(size * (0.09 if bold else 0.06))))

        if self.style == "norm":
            bar_gap = max(2, stroke + 1)
            side_w = 2 * stroke + bar_gap + 2
            h = inner_box.height + 2
            w = side_w + 2 + inner_box.width + 2 + side_w
            canvas = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(canvas)
            for x0 in (1, 1 + stroke + bar_gap, w - 1 - side_w + 1, w - 1 - side_w + 1 + stroke + bar_gap):
                draw.rectangle((x0, 1, x0 + stroke - 1, h - 2), fill=255)
            _max_composite(canvas, inner_box.ink, (side_w + 2, 1))
            return RenderBox(canvas, axis_y=inner_box.axis_y + 1)

        # Top accents (vec / overrightarrow / hat / bar) drawn cleanly with 2x supersampling
        ss = 2
        accent_h = max(5, int(round(size * 0.24)))
        gap = max(1, int(round(size * 0.06)))
        w = max(inner_box.width + 2, max(8, size // 2))
        acc_hi = Image.new("L", (w * ss, accent_h * ss), 0)
        draw = ImageDraw.Draw(acc_hi)
        W, H = w * ss, accent_h * ss
        sw = max(2, stroke * ss)

        if self.style in ("vec", "overrightarrow"):
            cy = H // 2
            x_left = max(2, ss)
            x_right = W - max(3, ss * 2)
            head = max(4, int(round(H * 0.38)))
            draw.line([(x_left, cy), (x_right, cy)], fill=255, width=sw)
            draw.line([(x_right - head, cy - head), (x_right, cy), (x_right - head, cy + head)], fill=255, width=sw, joint="curve")
        elif self.style == "hat":
            pad = max(2, W // 6)
            draw.line([(pad, H - sw), (W // 2, sw), (W - pad, H - sw)], fill=255, width=sw, joint="curve")
        elif self.style == "bar":
            cy = H // 2
            draw.line([(ss, cy), (W - ss, cy)], fill=255, width=sw)

        acc_img = acc_hi.resize((w, accent_h), resample=Image.Resampling.LANCZOS)
        total_h = accent_h + gap + inner_box.height
        canvas = Image.new("L", (w, total_h), 0)
        _max_composite(canvas, acc_img, (0, 0))
        _max_composite(canvas, inner_box.ink, ((w - inner_box.width) // 2, accent_h + gap))
        return RenderBox(canvas, axis_y=accent_h + gap + inner_box.axis_y)


@dataclass(frozen=True)
class Sqrt(MathNode):
    """Square root or n-th root with exact overbar spanning the radicand."""

    radicand: MathNode
    index: Optional[MathNode] = None

    def to_latex(self) -> str:
        if self.index is not None:
            return f"\\sqrt[{self.index.to_latex()}]{{{self.radicand.to_latex()}}}"
        return f"\\sqrt{{{self.radicand.to_latex()}}}"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        rad_box = self.radicand.render(font_manager, family_slug, size, bold, italic)
        stroke = max(1, int(round(size * (0.09 if bold else 0.06))))
        top_pad = max(3, stroke + max(2, size // 12))
        rad_w = max(8, int(round(size * 0.45)))

        idx_box = None
        if self.index is not None:
            idx_sz = max(8, int(round(size * 0.50)))
            idx_box = self.index.render(font_manager, family_slug, idx_sz, bold, italic)
            rad_w = max(rad_w, idx_box.width + 4)

        w = rad_w + rad_box.width + max(2, size // 10)
        h = top_pad + rad_box.height + 2
        ss = 2
        hi = Image.new("L", (w * ss, h * ss), 0)
        draw = ImageDraw.Draw(hi)
        sw = max(2, stroke * ss)

        # Radical hook + diagonal + overbar
        p0 = (2 * ss, int(h * 0.56 * ss))
        p1 = (int(rad_w * 0.30 * ss), int(h * 0.52 * ss))
        p2 = (int(rad_w * 0.52 * ss), (h - 2) * ss)
        p3 = (rad_w * ss, (stroke + 1) * ss)
        p4 = ((w - 1) * ss, (stroke + 1) * ss)
        draw.line([p0, p1, p2, p3, p4], fill=255, width=sw, joint="curve")
        canvas = hi.resize((w, h), resample=Image.Resampling.LANCZOS)

        _max_composite(canvas, rad_box.ink, (rad_w + 1, top_pad))
        if idx_box is not None:
            ix = max(0, int(rad_w * 0.45) - idx_box.width)
            iy = max(0, int(h * 0.46) - idx_box.height)
            _max_composite(canvas, idx_box.ink, (ix, iy))

        return RenderBox(canvas, axis_y=top_pad + rad_box.axis_y)


@dataclass(frozen=True)
class CopyIcon(MathNode):
    """Web copy / copy-paste UI icon rendered in 6 authentic SVG styles -> canonical `[COPY]`."""

    variant: str = "sheets_br"  # sheets_br | sheets_tr | sheets_lines | clipboard | clipboard_lines | clipboard_sheet
    with_button: bool = False
    stroke_scale: float = 1.0
    shade: int = 255  # 145..255 simulates muted gray web icons vs crisp black text

    def to_latex(self) -> str:
        return "[COPY]"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        # Scale icon smoothly to match line text height (~0.92x..1.10x cap height)
        icon_s = max(13, int(round(size * 0.96)))
        pad = max(3, int(round(size * 0.16))) if self.with_button else 1
        w = icon_s + 2 * pad
        h = icon_s + 2 * pad
        ss = 3
        W, H = w * ss, h * ss
        hi = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(hi)

        ink_val = max(125, min(255, int(self.shade)))
        sw = max(2, int(round(max(1.0, size * (0.095 if bold else 0.068) * self.stroke_scale) * ss)))
        ox = pad * ss
        oy = pad * ss
        S = icon_s * ss
        rad = max(2, int(round(S * 0.12)))

        if self.with_button:
            btn_ink = max(90, int(ink_val * 0.65))
            btn_sw = max(2, sw // 2)
            draw.rounded_rectangle(
                (btn_sw, btn_sw, W - 1 - btn_sw, H - 1 - btn_sw),
                radius=max(3, int(round(S * 0.18))),
                outline=btn_ink,
                width=btn_sw,
            )

        if self.variant in ("sheets_br", "sheets_lines"):
            # Lucide / ChatGPT / Gemini / Feather: back sheet top-left, front rounded sheet bottom-right
            box_w = int(round(S * 0.64))
            box_h = int(round(S * 0.70))
            bx0, by0 = ox + int(round(S * 0.06)), oy + int(round(S * 0.04))
            bx1, by1 = bx0 + box_w, by0 + box_h
            fx0, fy0 = ox + S - box_w - int(round(S * 0.04)), oy + S - box_h - int(round(S * 0.04))
            fx1, fy1 = fx0 + box_w, fy0 + box_h
            # Back sheet outline
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=rad, outline=ink_val, width=sw)
            # Clear interior behind front sheet so overlapping front sheet stays crisp and opaque
            draw.rounded_rectangle((fx0, fy0, fx1, fy1), radius=rad, fill=0, outline=ink_val, width=sw)
            if self.variant == "sheets_lines":
                lx0 = fx0 + max(sw + 2, int(round(box_w * 0.22)))
                lx1 = fx1 - max(sw + 2, int(round(box_w * 0.22)))
                l_sw = max(2, int(round(sw * 0.72)))
                if lx1 > lx0 + 2:
                    for frac in (0.36, 0.56, 0.76):
                        ly = fy0 + int(round(box_h * frac))
                        end_x = lx1 if frac < 0.7 else lx0 + int(round((lx1 - lx0) * 0.72))
                        draw.line([(lx0, ly), (end_x, ly)], fill=ink_val, width=l_sw)
        elif self.variant == "sheets_tr":
            # GitHub Primer / Material content_copy / VS Code: back sheet bottom-left, front sheet top-right
            box_w = int(round(S * 0.64))
            box_h = int(round(S * 0.70))
            bx0, by0 = ox + int(round(S * 0.05)), oy + S - box_h - int(round(S * 0.04))
            bx1, by1 = bx0 + box_w, by0 + box_h
            fx0, fy0 = ox + S - box_w - int(round(S * 0.05)), oy + int(round(S * 0.04))
            fx1, fy1 = fx0 + box_w, fy0 + box_h
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=rad, outline=ink_val, width=sw)
            draw.rounded_rectangle((fx0, fy0, fx1, fy1), radius=rad, fill=0, outline=ink_val, width=sw)
        else:
            # Bootstrap / Heroicons / FontAwesome clipboard with top clasp (optional text lines or inner sheet)
            bx0 = ox + int(round(S * 0.14))
            bx1 = ox + S - int(round(S * 0.14))
            by0 = oy + int(round(S * 0.16))
            by1 = oy + S - int(round(S * 0.05))
            draw.rounded_rectangle((bx0, by0, bx1, by1), radius=rad, outline=ink_val, width=sw)
            # Top clasp centered across top border
            cw = max(sw * 3, int(round((bx1 - bx0) * 0.48)))
            cx0 = (bx0 + bx1 - cw) // 2
            cx1 = cx0 + cw
            cy0 = oy + int(round(S * 0.04))
            cy1 = by0 + max(sw + 1, int(round(S * 0.13)))
            draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=max(2, rad // 2), fill=0, outline=ink_val, width=sw)
            if self.variant == "clipboard_lines":
                lx0 = bx0 + max(sw + 2, int(round((bx1 - bx0) * 0.22)))
                lx1 = bx1 - max(sw + 2, int(round((bx1 - bx0) * 0.22)))
                l_sw = max(2, int(round(sw * 0.75)))
                if lx1 > lx0 + 2:
                    for frac in (0.45, 0.63, 0.80):
                        ly = by0 + int(round((by1 - by0) * frac))
                        end_x = lx1 if frac < 0.75 else lx0 + int(round((lx1 - lx0) * 0.68))
                        draw.line([(lx0, ly), (end_x, ly)], fill=ink_val, width=l_sw)
            elif self.variant == "clipboard_sheet":
                # Small overlapping paste document tucked at bottom-right of clipboard
                sx0 = ox + int(round(S * 0.44))
                sy0 = oy + int(round(S * 0.44))
                sx1 = ox + S - int(round(S * 0.06))
                sy1 = oy + S - int(round(S * 0.04))
                draw.rounded_rectangle((sx0, sy0, sx1, sy1), radius=max(2, rad // 2), fill=0, outline=ink_val, width=sw)

        img = hi.resize((w, h), resample=Image.Resampling.LANCZOS)
        return RenderBox(img, axis_y=h // 2)


@dataclass(frozen=True)
class Checkbox(MathNode):
    """Drawn square checkbox / hollow box ('rute') -> pure ASCII `[ ]` or `[x]`."""

    checked: bool = False
    variant: str = "empty"  # empty | rounded | check | filled_check | cross
    stroke_scale: float = 1.0

    def to_latex(self) -> str:
        return "[x]" if self.checked else "[ ]"

    def render(self, font_manager: FontManager, family_slug: str, size: int, bold: bool, italic: bool) -> RenderBox:
        box_s = max(11, int(round(size * 0.78)))
        w = box_s + 2
        h = box_s + 2
        ss = 3
        W, H = w * ss, h * ss
        hi = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(hi)

        sw = max(2, int(round(max(1.0, size * (0.10 if bold else 0.072) * self.stroke_scale) * ss)))
        x0, y0 = ss, ss
        x1, y1 = W - 1 - ss, H - 1 - ss
        rad = max(2, int(round(box_s * ss * 0.16))) if self.variant in ("rounded", "filled_check") else 0

        if self.checked and self.variant == "filled_check":
            draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=235, outline=255, width=max(2, sw // 2))
            # Punch crisp white/background checkmark through solid box
            p1 = (x0 + int(round((x1 - x0) * 0.22)), y0 + int(round((y1 - y0) * 0.54)))
            p2 = (x0 + int(round((x1 - x0) * 0.43)), y0 + int(round((y1 - y0) * 0.76)))
            p3 = (x0 + int(round((x1 - x0) * 0.80)), y0 + int(round((y1 - y0) * 0.28)))
            draw.line([p1, p2, p3], fill=0, width=max(3, int(round(sw * 1.15))), joint="curve")
        else:
            if rad > 0:
                draw.rounded_rectangle((x0, y0, x1, y1), radius=rad, outline=255, width=sw)
            else:
                draw.rectangle((x0, y0, x1, y1), outline=255, width=sw)
            if self.checked:
                if self.variant == "cross":
                    pad_c = max(sw + 1, int(round((x1 - x0) * 0.22)))
                    draw.line([(x0 + pad_c, y0 + pad_c), (x1 - pad_c, y1 - pad_c)], fill=255, width=sw)
                    draw.line([(x1 - pad_c, y0 + pad_c), (x0 + pad_c, y1 - pad_c)], fill=255, width=sw)
                else:
                    p1 = (x0 + int(round((x1 - x0) * 0.20)), y0 + int(round((y1 - y0) * 0.55)))
                    p2 = (x0 + int(round((x1 - x0) * 0.42)), y0 + int(round((y1 - y0) * 0.78)))
                    p3 = (x0 + int(round((x1 - x0) * 0.82)), y0 + int(round((y1 - y0) * 0.25)))
                    draw.line([p1, p2, p3], fill=255, width=max(2, sw), joint="curve")

        img = hi.resize((w, h), resample=Image.Resampling.LANCZOS)
        return RenderBox(img, axis_y=h // 2)


def render_math_node(
    node: MathNode,
    font_manager: FontManager,
    family_slug: str,
    size: int,
    style: StyleSpec,
) -> RenderBox:
    """Render any MathNode with full (bold, italic, underline) styling."""
    box = node.render(
        font_manager=font_manager,
        family_slug=family_slug,
        size=size,
        bold=style.bold,
        italic=style.italic,
    )
    if style.underline:
        box = add_underline_to_box(box, size=size, bold=style.bold)
    return box
