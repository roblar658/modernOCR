"""Download and verify all 10 free-license font families + KaTeX Computer Modern math fonts.

Every primary family includes all 4 static weight/slant TTF files (Regular, Bold, Italic, BoldItalic):
  1. Roboto        - SIL Open Font License 1.1 (sans-serif)
  2. Open Sans     - SIL Open Font License 1.1 (sans-serif)
  3. Noto Sans     - SIL Open Font License 1.1 (universal sans-serif)
  4. Noto Serif    - SIL Open Font License 1.1 (universal serif)
  5. DejaVu Sans   - Bitstream Vera / DejaVu Free License (scientific sans)
  6. Inter         - SIL Open Font License 1.1 (modern UI / web sans)
  7. Lato          - SIL Open Font License 1.1 (humanist sans)
  8. Ubuntu        - Ubuntu Font Licence 1.0 (humanist sans)
  9. DejaVu Serif  - Bitstream Vera / DejaVu Free License (classic serif)
 10. STIX General  - SIL Open Font License 1.1 (publication / math serif)
  +  KaTeX (CMU)   - SIL Open Font License 1.1 (authentic LaTeX/KaTeX Computer Modern math)
"""

from __future__ import annotations

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_strata.config import FREE_FONT_FAMILIES, KATEX_MAIN_FONT  # noqa: E402


USER_AGENT = "ocr-strata-trainer/1.1 (https://github.com/google/fonts)"

DIRECT_URLS: Dict[str, Dict[str, List[str]]] = {
    "Roboto": {
        "Roboto-Regular.ttf": [
            "https://raw.githubusercontent.com/googlefonts/roboto-2/main/src/hinted/Roboto-Regular.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/static/Roboto-Regular.ttf",
        ],
        "Roboto-Bold.ttf": [
            "https://raw.githubusercontent.com/googlefonts/roboto-2/main/src/hinted/Roboto-Bold.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/static/Roboto-Bold.ttf",
        ],
        "Roboto-Italic.ttf": [
            "https://raw.githubusercontent.com/googlefonts/roboto-2/main/src/hinted/Roboto-Italic.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/static/Roboto-Italic.ttf",
        ],
        "Roboto-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/googlefonts/roboto-2/main/src/hinted/Roboto-BoldItalic.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/static/Roboto-BoldItalic.ttf",
        ],
    },
    "OpenSans": {
        "OpenSans-Regular.ttf": [
            "https://raw.githubusercontent.com/googlefonts/opensans/main/fonts/ttf/OpenSans-Regular.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/static/OpenSans-Regular.ttf",
        ],
        "OpenSans-Bold.ttf": [
            "https://raw.githubusercontent.com/googlefonts/opensans/main/fonts/ttf/OpenSans-Bold.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/static/OpenSans-Bold.ttf",
        ],
        "OpenSans-Italic.ttf": [
            "https://raw.githubusercontent.com/googlefonts/opensans/main/fonts/ttf/OpenSans-Italic.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/static/OpenSans-Italic.ttf",
        ],
        "OpenSans-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/googlefonts/opensans/main/fonts/ttf/OpenSans-BoldItalic.ttf",
            "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/static/OpenSans-BoldItalic.ttf",
        ],
    },
    "NotoSans": {
        "NotoSans-Regular.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf",
        ],
        "NotoSans-Bold.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Bold.ttf",
        ],
        "NotoSans-Italic.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Italic.ttf",
        ],
        "NotoSans-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-BoldItalic.ttf",
        ],
    },
    "NotoSerif": {
        "NotoSerif-Regular.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSerif/NotoSerif-Regular.ttf",
        ],
        "NotoSerif-Bold.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSerif/NotoSerif-Bold.ttf",
        ],
        "NotoSerif-Italic.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSerif/NotoSerif-Italic.ttf",
        ],
        "NotoSerif-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/notofonts/noto-fonts/main/hinted/ttf/NotoSerif/NotoSerif-BoldItalic.ttf",
        ],
    },
    "Lato": {
        "Lato-Regular.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf",
        ],
        "Lato-Bold.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Bold.ttf",
        ],
        "Lato-Italic.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Italic.ttf",
        ],
        "Lato-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-BoldItalic.ttf",
        ],
    },
    "Ubuntu": {
        "Ubuntu-Regular.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ufl/ubuntu/Ubuntu-Regular.ttf",
        ],
        "Ubuntu-Bold.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ufl/ubuntu/Ubuntu-Bold.ttf",
        ],
        "Ubuntu-Italic.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ufl/ubuntu/Ubuntu-Italic.ttf",
        ],
        "Ubuntu-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/google/fonts/main/ufl/ubuntu/Ubuntu-BoldItalic.ttf",
        ],
    },
    "KaTeX": {
        "KaTeX_Main-Regular.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Main-Regular.ttf",
        ],
        "KaTeX_Main-Bold.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Main-Bold.ttf",
        ],
        "KaTeX_Main-Italic.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Main-Italic.ttf",
        ],
        "KaTeX_Main-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Main-BoldItalic.ttf",
        ],
        "KaTeX_Math-Italic.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Math-Italic.ttf",
        ],
        "KaTeX_Math-BoldItalic.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Math-BoldItalic.ttf",
        ],
        "KaTeX_Size2-Regular.ttf": [
            "https://raw.githubusercontent.com/KaTeX/KaTeX/main/fonts/KaTeX_Size2-Regular.ttf",
        ],
    },
}

INTER_ZIP_URL = "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip"

MPL_BUNDLED_FAMILIES: Dict[str, tuple[str, ...]] = {
    "DejaVuSans": (
        "DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique.ttf",
    ),
    "DejaVuSerif": (
        "DejaVuSerif.ttf",
        "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic.ttf",
    ),
    "STIXGeneral": (
        "STIXGeneral.ttf",
        "STIXGeneralBol.ttf",
        "STIXGeneralItalic.ttf",
        "STIXGeneralBolIta.ttf",
    ),
}


def _download_file(urls: List[str], dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 5_000:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes) from {url}")
            dest.write_bytes(data)
            return url
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {dest.name} from all candidate URLs. Last error: {last_err}")


def _install_inter(fonts_dir: Path, force: bool = False) -> None:
    target_dir = fonts_dir / "Inter"
    target_dir.mkdir(parents=True, exist_ok=True)
    wanted = {
        "Inter-Regular.ttf": ("Inter_18pt-Regular.ttf", "Inter-Regular.ttf"),
        "Inter-Bold.ttf": ("Inter_18pt-Bold.ttf", "Inter-Bold.ttf"),
        "Inter-Italic.ttf": ("Inter_18pt-Italic.ttf", "Inter-Italic.ttf"),
        "Inter-BoldItalic.ttf": ("Inter_18pt-BoldItalic.ttf", "Inter-BoldItalic.ttf"),
    }
    if not force and all((target_dir / fn).is_file() for fn in wanted):
        print("[OK] Inter already present.")
        return

    print(f"[DL] Downloading Inter 4.1 (SIL OFL 1.1) from {INTER_ZIP_URL} ...")
    req = urllib.request.Request(INTER_ZIP_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        for out_name, candidates in wanted.items():
            matched = None
            for cand in candidates:
                for member in names:
                    if Path(member).name == cand:
                        matched = member
                        break
                if matched:
                    break
            if not matched:
                raise RuntimeError(f"Could not locate {out_name} inside Inter release archive.")
            (target_dir / out_name).write_bytes(zf.read(matched))
    print("[OK] Inter (4 static styles, SIL OFL 1.1) extracted.")


def _install_mpl_bundled(fonts_dir: Path, force: bool = False) -> None:
    import matplotlib

    mpl_ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for family_slug, files in MPL_BUNDLED_FAMILIES.items():
        target_dir = fonts_dir / family_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        needed = [f for f in files if force or not (target_dir / f).is_file()]
        if not needed:
            print(f"[OK] {family_slug} already present.")
            continue
        for f in needed:
            src = mpl_ttf_dir / f
            if not src.is_file():
                raise RuntimeError(f"Expected bundled free font {src} in matplotlib data.")
            shutil.copy2(src, target_dir / f)
        if family_slug == "STIXGeneral" and (mpl_ttf_dir / "LICENSE_STIX").is_file():
            shutil.copy2(mpl_ttf_dir / "LICENSE_STIX", target_dir / "LICENSE_STIX")
        print(f"[OK] {family_slug} ({len(files)} styles) copied from official matplotlib free font bundle.")


def _write_licenses_doc(fonts_dir: Path) -> None:
    lines = [
        "# Free-License Fonts Used in OCR Strata Trainer",
        "",
        "All fonts included in this project use permissive free / open-source licenses:",
        "",
        "| # | Font Family | Category | License | Style Files |",
        "|---|---|---|---|---|",
    ]
    for idx, spec in enumerate(FREE_FONT_FAMILIES, start=1):
        files = ", ".join([spec.regular, spec.bold, spec.italic, spec.bold_italic])
        lines.append(
            f"| {idx} | **{spec.name}** | {spec.category} | [{spec.license_name}]({spec.license_url}) | `{files}` |"
        )
    k_files = ", ".join(
        [KATEX_MAIN_FONT.regular, KATEX_MAIN_FONT.bold, KATEX_MAIN_FONT.italic, KATEX_MAIN_FONT.bold_italic, "KaTeX_Size2-Regular.ttf"]
    )
    lines.append(
        f"| Math | **{KATEX_MAIN_FONT.name}** | {KATEX_MAIN_FONT.category} | "
        f"[{KATEX_MAIN_FONT.license_name}]({KATEX_MAIN_FONT.license_url}) | `{k_files}` |"
    )
    lines.append("")
    (fonts_dir / "LICENSES.md").write_text("\n".join(lines), encoding="utf-8")


def download_all_fonts(fonts_dir: Path | None = None, force: bool = False) -> None:
    fonts_dir = Path(fonts_dir) if fonts_dir is not None else (PROJECT_ROOT / "fonts")
    fonts_dir.mkdir(parents=True, exist_ok=True)

    for family_slug, file_map in DIRECT_URLS.items():
        for filename, urls in file_map.items():
            dest = fonts_dir / family_slug / filename
            if dest.is_file() and not force:
                print(f"[OK] {family_slug}/{filename} already present.")
                continue
            print(f"[DL] {family_slug}/{filename} ...")
            src = _download_file(urls, dest)
            print(f"     -> saved ({dest.stat().st_size:,} bytes) from {src}")

    _install_inter(fonts_dir, force=force)
    _install_mpl_bundled(fonts_dir, force=force)
    _write_licenses_doc(fonts_dir)

    from ocr_strata.fonts import FontManager
    from ocr_strata.symbols import (
        ALL_GREEK_SYMBOLS,
        DIGITS,
        LATIN_LOWER,
        LATIN_UPPER,
        MATH_UNICODE_SYMBOLS,
        PUNCTUATION,
    )

    fm = FontManager(fonts_dir)
    all_chars = (
        LATIN_UPPER
        + LATIN_LOWER
        + DIGITS
        + PUNCTUATION
        + "".join(ALL_GREEK_SYMBOLS)
        + "".join(MATH_UNICODE_SYMBOLS)
    )
    audit = fm.audit_coverage(all_chars)
    print(f"\n=== Font Glyph Coverage Audit ({len(FREE_FONT_FAMILIES)} Free-License Families + KaTeX Math) ===")
    for fam, stats in audit.items():
        print(
            f"  {fam:12s}: primary(all 4 styles)={stats['primary_all_4_styles']}/{stats['total_unique_chars']} "
            f"| resolved(with free fallback)={stats['resolved_with_fallback']}/{stats['total_unique_chars']}"
        )
        if stats["resolved_with_fallback"] != stats["total_unique_chars"]:
            raise RuntimeError(f"Incomplete glyph resolution for {fam}: {stats}")
    print(f"KaTeX Computer Modern math fonts available: {fm.has_katex}")
    print("All free-license font families verified with 100% glyph coverage!")


if __name__ == "__main__":
    download_all_fonts(force="--force" in sys.argv)
