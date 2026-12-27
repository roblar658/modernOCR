"""Font loading, license metadata, and fontTools cmap-verified glyph fallback.

Guarantees zero missing-glyph boxes ('tofu') across all 5 free-license font families,
all 4 weight/slant variants, all 55 Greek symbols, and all math symbols.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

from fontTools.ttLib import TTFont
from PIL import ImageFont

from .config import FREE_FONT_FAMILIES, KATEX_MAIN_FONT, MATH_FALLBACK_FONT, FontFamilySpec, PROJECT_ROOT


@dataclass(frozen=True)
class LoadedFontVariant:
    family_slug: str
    bold: bool
    italic: bool
    path: Path
    codepoints: FrozenSet[int]
    is_synthetic_bold: bool = False
    is_synthetic_italic: bool = False


class FontManager:
    """Manages the 5 free-license font families + STIX Two Math fallback with cmap inspection."""

    def __init__(self, fonts_dir: Path | None = None) -> None:
        self.fonts_dir = Path(fonts_dir) if fonts_dir is not None else (PROJECT_ROOT / "fonts")
        self.families: Dict[str, FontFamilySpec] = {f.slug: f for f in FREE_FONT_FAMILIES}
        self._variants: Dict[Tuple[str, bool, bool], LoadedFontVariant] = {}
        self._fallback_math: Dict[Tuple[bool, bool], LoadedFontVariant] = {}
        self._katex_variants: Dict[Tuple[bool, bool], LoadedFontVariant] = {}
        self._katex_size2: Optional[LoadedFontVariant] = None
        self._pil_cache: Dict[Tuple[Path, int], ImageFont.FreeTypeFont] = {}
        self._load_all()

    def _read_cmap(self, font_path: Path) -> FrozenSet[int]:
        with TTFont(str(font_path), lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
            return frozenset(cmap.keys())

    def _load_all(self) -> None:
        missing: List[str] = []
        for spec in FREE_FONT_FAMILIES:
            for bold in (False, True):
                for italic in (False, True):
                    filename = spec.style_filename(bold=bold, italic=italic)
                    path = self.fonts_dir / spec.slug / filename
                    if not path.is_file():
                        missing.append(str(path))
                        continue
                    self._variants[(spec.slug, bold, italic)] = LoadedFontVariant(
                        family_slug=spec.slug,
                        bold=bold,
                        italic=italic,
                        path=path,
                        codepoints=self._read_cmap(path),
                    )
        if missing:
            raise FileNotFoundError(
                "Missing required free-license font files. Run `python scripts/download_fonts.py` first.\n"
                + "\n".join(f"  - {m}" for m in missing)
            )

        for bold in (False, True):
            for italic in (False, True):
                stix_path = self.fonts_dir / MATH_FALLBACK_FONT.slug / MATH_FALLBACK_FONT.style_filename(bold=bold, italic=italic)
                if stix_path.is_file():
                    self._fallback_math[(bold, italic)] = LoadedFontVariant(
                        family_slug=MATH_FALLBACK_FONT.slug,
                        bold=bold,
                        italic=italic,
                        path=stix_path,
                        codepoints=self._read_cmap(stix_path),
                    )
                katex_path = self.fonts_dir / KATEX_MAIN_FONT.slug / KATEX_MAIN_FONT.style_filename(bold=bold, italic=italic)
                if katex_path.is_file():
                    v = LoadedFontVariant(
                        family_slug=KATEX_MAIN_FONT.slug,
                        bold=bold,
                        italic=italic,
                        path=katex_path,
                        codepoints=self._read_cmap(katex_path),
                    )
                    self._katex_variants[(bold, italic)] = v
                    self._variants[(KATEX_MAIN_FONT.slug, bold, italic)] = v

        ks2_path = self.fonts_dir / KATEX_MAIN_FONT.slug / "KaTeX_Size2-Regular.ttf"
        if ks2_path.is_file():
            self._katex_size2 = LoadedFontVariant(
                family_slug=KATEX_MAIN_FONT.slug,
                bold=False,
                italic=False,
                path=ks2_path,
                codepoints=self._read_cmap(ks2_path),
            )

    @property
    def has_katex(self) -> bool:
        return len(self._katex_variants) == 4

    def get_pil_font(self, path: Path, size: int) -> ImageFont.FreeTypeFont:
        size = max(8, int(size))
        key = (path, size)
        font = self._pil_cache.get(key)
        if font is None:
            font = ImageFont.truetype(str(path), size=size)
            self._pil_cache[key] = font
        return font

    def get_variant(self, family_slug: str, bold: bool, italic: bool) -> LoadedFontVariant:
        return self._variants[(family_slug, bold, italic)]

    def resolve_char_font(
        self,
        ch: str,
        family_slug: str,
        bold: bool,
        italic: bool,
    ) -> Tuple[LoadedFontVariant, bool, bool]:
        """Return (variant, need_synth_bold, need_synth_italic) guaranteeing glyph coverage.

        Fallback order:
          1. Requested free-license font family (exact bold/italic file)
          2. DejaVu Sans (exact bold/italic file — broad Greek & Math coverage)
          3. STIX Two Math (SIL OFL — comprehensive Unicode math coverage)
        """
        cp = ord(ch)
        if family_slug == KATEX_MAIN_FONT.slug and self._katex_size2 is not None and ch in ("∫", "∬", "∭", "∮", "∑", "∏"):
            if cp in self._katex_size2.codepoints:
                return self._katex_size2, bold, False

        primary = self._variants[(family_slug, bold, italic)]
        if cp in primary.codepoints:
            return primary, False, False

        # For KaTeX math:
        #   - When italic=True, digits/parens/operators live in KaTeX_Main-Regular/Bold
        #   - When italic=False, lowercase Greek (π, α, β, λ, θ, ω, ...) lives in KaTeX_Math-Italic/BoldItalic
        if family_slug == KATEX_MAIN_FONT.slug:
            alt_katex = self._katex_variants.get((bold, not italic))
            if alt_katex is not None and cp in alt_katex.codepoints:
                return alt_katex, False, False
            # Prefer serif STIXGeneral over sans-serif DejaVuSans for KaTeX math symbols
            stix_exact = self._fallback_math.get((bold, italic))
            if stix_exact is not None and cp in stix_exact.codepoints:
                return stix_exact, False, False

        dejavu = self._variants[("DejaVuSans", bold, italic)]
        if cp in dejavu.codepoints:
            return dejavu, False, False

        stix_exact = self._fallback_math.get((bold, italic))
        if stix_exact is not None and cp in stix_exact.codepoints:
            return stix_exact, False, False

        stix_reg = self._fallback_math.get((False, False))
        if stix_reg is not None and cp in stix_reg.codepoints:
            return stix_reg, bold, italic

        # Last resort: check regular variant of DejaVu
        dejavu_reg = self._variants[("DejaVuSans", False, False)]
        if cp in dejavu_reg.codepoints:
            return dejavu_reg, bold, italic

        raise ValueError(
            f"Character {ch!r} (U+{cp:04X}) is not covered by {family_slug}, DejaVuSans, or STIXGeneral."
        )

    def supports_all(self, chars: str, family_slug: str, bold: bool, italic: bool) -> List[str]:
        """Return list of characters missing from primary font (before fallback)."""
        variant = self._variants[(family_slug, bold, italic)]
        return [ch for ch in chars if ord(ch) not in variant.codepoints]

    def audit_coverage(self, chars: str) -> Dict[str, Dict[str, int]]:
        """Audit primary and fallback glyph coverage across all 5 font families."""
        report: Dict[str, Dict[str, int]] = {}
        unique_chars = sorted(set(chars))
        for spec in FREE_FONT_FAMILIES:
            primary_supported = 0
            resolved_supported = 0
            for ch in unique_chars:
                if all(ord(ch) in self._variants[(spec.slug, b, i)].codepoints for b in (False, True) for i in (False, True)):
                    primary_supported += 1
                try:
                    for b in (False, True):
                        for i in (False, True):
                            self.resolve_char_font(ch, spec.slug, b, i)
                    resolved_supported += 1
                except ValueError:
                    pass
            report[spec.slug] = {
                "total_unique_chars": len(unique_chars),
                "primary_all_4_styles": primary_supported,
                "resolved_with_fallback": resolved_supported,
            }
        return report
