"""Tests verifying all 5 free-license fonts, 4 styles each, Greek & Math glyph coverage."""

from __future__ import annotations

from ocr_strata.config import ALL_STYLES, FREE_FONT_FAMILIES, PROJECT_ROOT
from ocr_strata.fonts import FontManager
from ocr_strata.symbols import (
    ALL_GREEK_SYMBOLS,
    DIGITS,
    GREEK_LOWER,
    GREEK_MATH_VARIANTS,
    GREEK_UPPER,
    LATIN_LOWER,
    LATIN_UPPER,
    MATH_UNICODE_SYMBOLS,
    PUNCTUATION,
)


def test_free_license_fonts_present_with_four_variants():
    assert len(FREE_FONT_FAMILIES) >= 10
    fm = FontManager(PROJECT_ROOT / "fonts")
    for fam in FREE_FONT_FAMILIES:
        for bold in (False, True):
            for italic in (False, True):
                var = fm.get_variant(fam.slug, bold=bold, italic=italic)
                assert var.path.is_file(), f"Missing {var.path}"
                assert len(var.codepoints) > 200
    assert fm.has_katex is True


def test_all_eight_style_combinations_enumerated():
    assert len(ALL_STYLES) == 8
    combos = {(s.bold, s.italic, s.underline) for s in ALL_STYLES}
    assert len(combos) == 8


def test_complete_greek_inventory():
    assert len(GREEK_UPPER) == 24
    assert len(GREEK_LOWER) == 25  # includes final sigma ς
    assert len(GREEK_MATH_VARIANTS) == 6
    assert len(ALL_GREEK_SYMBOLS) == 55
    assert len(set(ALL_GREEK_SYMBOLS)) == 55


def test_zero_missing_glyphs_across_all_fonts_styles_greek_and_math():
    fm = FontManager(PROJECT_ROOT / "fonts")
    all_chars = (
        LATIN_UPPER
        + LATIN_LOWER
        + DIGITS
        + PUNCTUATION
        + "".join(ALL_GREEK_SYMBOLS)
        + "".join(MATH_UNICODE_SYMBOLS)
    )
    audit = fm.audit_coverage(all_chars)
    for fam, stats in audit.items():
        assert stats["resolved_with_fallback"] == stats["total_unique_chars"], (
            f"Font {fam} failed full glyph resolution: {stats}"
        )
