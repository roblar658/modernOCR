"""Tests for text, Greek, and 2D math rendering across all 8 style combos and sizes."""

from __future__ import annotations

import random

import numpy as np

from ocr_strata.config import ALL_STYLES, DEFAULT_FONT_SIZES, FREE_FONT_FAMILIES, MATH_SUBCATEGORIES, PROJECT_ROOT, StyleSpec
from ocr_strata.corpus import generate_greek_content, generate_math_content
from ocr_strata.fonts import FontManager
from ocr_strata.math_renderer import Frac, Integral, Matrix, Seq, Sym, Vector
from ocr_strata.renderer import SampleRenderer


def _ink_amount(img) -> float:
    arr = np.asarray(img, dtype=np.float32)
    bg = float(np.median(arr))
    return float(np.clip(bg - arr, 0.0, 255.0).sum())


def test_all_eight_style_combinations_produce_distinct_renders():
    fm = FontManager(PROJECT_ROOT / "fonts")
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    rendered = {}
    for style in ALL_STYLES:
        img = renderer.render_text("Test αβΩ", "Roboto", size=24, style=style, augment=False)
        assert img.size == (384, 96)
        arr = np.asarray(img)
        assert _ink_amount(img) > 1000.0
        rendered[style.code] = arr

    # Verify bold has more ink than regular, underline adds ink, and italic differs spatially
    assert _ink_amount(rendered["b1_i0_u0"]) > _ink_amount(rendered["b0_i0_u0"])
    assert _ink_amount(rendered["b0_i0_u1"]) > _ink_amount(rendered["b0_i0_u0"])
    assert not np.array_equal(rendered["b0_i1_u0"], rendered["b0_i0_u0"])
    assert not np.array_equal(rendered["b1_i1_u1"], rendered["b1_i1_u0"])


def test_multiple_sizes_preserve_visual_scale():
    fm = FontManager(PROJECT_ROOT / "fonts")
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    small = renderer.render_text("Fysikk", "OpenSans", size=DEFAULT_FONT_SIZES[0], style=StyleSpec(False, False, False))
    large = renderer.render_text("Fysikk", "OpenSans", size=DEFAULT_FONT_SIZES[-1], style=StyleSpec(False, False, False))
    assert _ink_amount(large) > _ink_amount(small) * 2.0


def test_all_six_math_subcategories_render_cleanly_across_styles():
    fm = FontManager(PROJECT_ROOT / "fonts")
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    rng = random.Random(7)

    for subcat in MATH_SUBCATEGORIES:
        for style in (StyleSpec(False, False, False), StyleSpec(True, True, True)):
            content = generate_math_content(subcat, split="train", rng=rng, idx=3)
            assert content.math_node is not None
            assert len(content.target_text) > 0
            img = renderer.render_math(content.math_node, "NotoSerif", size=24, style=style, augment=False)
            assert img.size == (384, 96)
            assert _ink_amount(img) > 500.0


def test_explicit_2d_math_constructs_latex_and_rendering():
    fm = FontManager(PROJECT_ROOT / "fonts")
    renderer = SampleRenderer(fm, image_height=96, image_width=384)

    nodes = [
        Integral("int", lower=Sym("0"), upper=Sym("1"), body=Seq((Sym("x"), Sym("dx")))),
        Integral("iint", lower=Sym("D"), body=Seq((Sym("f(x,y)"), Sym("dx"), Sym("dy")))),
        Integral("iiint", lower=Sym("V"), body=Seq((Sym("ρ"), Sym("dV"))), limits_below=True),
        Integral("iiiint", lower=Sym("W"), body=Seq((Sym("f"), Sym("dx"), Sym("dy"), Sym("dz"), Sym("dt"))), composite=True),
        Integral("idotsint", lower=Sym("Ω"), body=Seq((Sym("f"), Sym("dV")))),
        Integral("oint", lower=Sym("C"), body=Seq((Vector(Sym("F"), "vec"), Sym("·", latex=r"\cdot"), Sym("dr"))), composite=True),
        Integral("oiint", lower=Sym("S"), body=Seq((Vector(Sym("E"), "vec"), Sym("·", latex=r"\cdot"), Sym("dS"))), limits_below=True, composite=True),
        Integral("oiiint", lower=Sym("V"), body=Seq((Sym("ρ"), Sym("dV"))), composite=True),
        Matrix(((Sym("1"), Sym("2")), (Sym("3"), Sym("4"))), delim="pmatrix"),
        Vector(Sym("v"), style="vec"),
        Frac(Sym("a + b"), Sym("c - d")),
    ]
    for node in nodes:
        ltx = node.to_latex()
        assert len(ltx) >= 3
        for fam in FREE_FONT_FAMILIES:
            img = renderer.render_math(node, fam.slug, size=22, style=StyleSpec(True, False, True), augment=False)
            assert _ink_amount(img) > 500.0


def test_greek_samples_render_across_all_55_symbols():
    fm = FontManager(PROJECT_ROOT / "fonts")
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    rng = random.Random(11)
    seen = ""
    for i in range(55):
        content = generate_greek_content("val", rng, i)
        seen += content.target_text
        if content.math_node is not None:
            img = renderer.render_math(content.math_node, "DejaVuSans", 20, StyleSpec(True, True, True))
        else:
            img = renderer.render_text(content.target_text, "DejaVuSans", 20, StyleSpec(True, True, True))
        assert _ink_amount(img) > 200.0
    assert len(seen) >= 55


def test_katex_greek_uses_math_italic_and_integral_limits_tuck():
    fm = FontManager(PROJECT_ROOT / "fonts")
    if fm.has_katex:
        var_pi, sb, si = fm.resolve_char_font("π", "KaTeX", bold=False, italic=False)
        assert var_pi.path.name == "KaTeX_Math-Italic.ttf", f"Expected KaTeX_Math-Italic for π, got {var_pi.path.name}"
        assert not sb and not si

    # Verify matrix function with compound cells and named definite integral render cleanly
    renderer = SampleRenderer(fm, image_height=96, image_width=384)
    from ocr_strata.math_renderer import Script
    mat_fn = Seq((
        Sym("A(t)", force_italic=True),
        Sym("="),
        Matrix((
            (Sym("2t"), Script(Sym("e"), sup=Sym("3t"))),
            (Sym("cos(t)", latex=r"\cos(t)"), Frac(Sym("1"), Sym("t+1"))),
        ), delim="pmatrix"),
    ))
    int_fn = Seq((Sym("I", force_italic=True), Sym("="), Integral("int", lower=Sym("0"), upper=Sym("π"), body=Seq((Sym("A(t)"), Sym("dt"))))))
    for node in (mat_fn, int_fn):
        img = renderer.render_math(node, "KaTeX" if fm.has_katex else "NotoSerif", size=22, style=StyleSpec(False, False, False))
        assert img.size == (384, 96)
        assert _ink_amount(img) > 500.0
