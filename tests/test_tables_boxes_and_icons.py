"""Unit tests for ASCII tables, ASCII boxes ('ruter'), checkboxes, web [COPY] icons, and mixed math+Greek."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw

from ocr_strata.config import PROJECT_ROOT, StyleSpec
from ocr_strata.corpus import (
    _COPY_ICON_VARIANTS,
    generate_text_content,
)
from ocr_strata.fonts import FontManager
from ocr_strata.layout import (
    draw_document_regions_overlay,
    format_ascii_box,
    format_ascii_table,
    segment_document_regions,
)
from ocr_strata.math_renderer import (
    Checkbox,
    CopyIcon,
    Frac,
    Matrix,
    Seq,
    Sym,
    render_math_node,
    render_styled_text_box,
)
from ocr_strata.tokenizer import tokenize_expression


def _paste_ink(canvas: Image.Image, ink: Image.Image, xy: tuple[int, int], fg: int = 18) -> None:
    arr = np.asarray(canvas, dtype=np.float32)
    iarr = np.asarray(ink, dtype=np.float32) / 255.0
    x, y = xy
    h, w = iarr.shape
    y1 = min(arr.shape[0], y + h)
    x1 = min(arr.shape[1], x + w)
    if y1 <= y or x1 <= x:
        return
    sub = arr[y:y1, x:x1]
    alpha = iarr[: y1 - y, : x1 - x]
    arr[y:y1, x:x1] = sub * (1.0 - alpha) + fg * alpha
    canvas.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L"))


def test_copy_icon_and_checkbox_render_and_tokenize() -> None:
    fm = FontManager(PROJECT_ROOT / "fonts")
    assert tokenize_expression("[COPY]") == ["[COPY]"]
    assert tokenize_expression("python [COPY]") == ["p", "y", "t", "h", "o", "n", " ", "[COPY]"]
    assert tokenize_expression("[ ] Beregn λ") == ["[", " ", "]", " ", "B", "e", "r", "e", "g", "n", " ", "λ"]
    assert tokenize_expression("[x] Ferdig") == ["[", "x", "]", " ", "F", "e", "r", "d", "i", "g"]

    style = StyleSpec(False, False, False)
    for var in _COPY_ICON_VARIANTS:
        for with_btn in (False, True):
            node = CopyIcon(variant=var, with_button=with_btn, shade=190)
            assert node.to_latex() == "[COPY]"
            box = render_math_node(node, fm, "Inter", size=24, style=style)
            arr = np.asarray(box.ink)
            assert box.width >= 12 and box.height >= 12
            assert int((arr > 40).sum()) >= 25, f"CopyIcon {var} button={with_btn} rendered blank"

    for checked, var in (
        (False, "empty"),
        (False, "rounded"),
        (True, "check"),
        (True, "filled_check"),
        (True, "cross"),
    ):
        cb = Checkbox(checked=checked, variant=var)
        assert cb.to_latex() == ("[x]" if checked else "[ ]")
        box = render_math_node(cb, fm, "Roboto", size=22, style=style)
        arr = np.asarray(box.ink)
        assert box.width >= 10 and box.height >= 10
        assert int((arr > 40).sum()) >= 20


def test_format_ascii_table_and_box() -> None:
    tbl = format_ascii_table(
        [
            ["Parameter", "Verdi", "Enhet"],
            ["λ", "532", "nm"],
            ["θ", "45°", "deg"],
        ],
        has_header=True,
    )
    lines = tbl.splitlines()
    assert lines[0] == "+-----------+-------+-------+"
    assert lines[1] == "| Parameter | Verdi | Enhet |"
    assert lines[2] == "+===========+=======+=======+"
    assert lines[3] == "| λ         | 532   | nm    |"
    assert lines[4] == "+-----------+-------+-------+"
    assert lines[5] == "| θ         | 45°   | deg   |"
    assert lines[6] == "+-----------+-------+-------+"

    box = format_ascii_box("Formel: E = mc^{2}\nder m er massen")
    blines = box.splitlines()
    assert blines[0] == "+--------------------+"
    assert blines[1] == "| Formel: E = mc^{2} |"
    assert blines[2] == "| der m er massen    |"
    assert blines[3] == "+--------------------+"


def test_detect_bordered_grid_table_with_gray_web_lines() -> None:
    """Detect a 3x3 bordered table (even with subtle light-gray web gridlines) + heading text above."""
    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (640, 260), 252)
    draw = ImageDraw.Draw(canvas)

    # Heading line above table
    hdr = render_styled_text_box("Oversikt over målinger:", fm, "Inter", size=20, bold=True, italic=False)
    _paste_ink(canvas, hdr.ink, (30, 14))

    # 3x3 bordered table with light-gray web borders (gray=185 on bg=252 -> diff=67)
    xs = [30, 230, 410, 590]
    ys = [64, 112, 162, 212]
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=185, width=2)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=185, width=2)

    cells = [
        ["Parameter", "Verdi", "Enhet"],
        ["Bølgelengde λ", "532", "nm"],
        ["Vinkel θ", "45", "deg"],
    ]
    for r, row in enumerate(cells):
        for c, txt in enumerate(row):
            b = render_styled_text_box(txt, fm, "Inter", size=18, bold=(r == 0), italic=False)
            _paste_ink(canvas, b.ink, (xs[c] + 14, ys[r] + 14))

    blocks, norm_pil = segment_document_regions(canvas)
    kinds = [b.kind for b in blocks]
    assert kinds == ["lines", "table"], f"Expected ['lines', 'table'], got {kinds}"
    tbl = blocks[1].table
    assert tbl is not None
    assert tbl.n_rows == 3 and tbl.n_cols == 3
    # Every cell must have at least one segmented OCR chunk
    for r in range(3):
        for c in range(3):
            assert len(tbl.cell_chunks[r][c]) >= 1, f"Missing chunk in cell ({r}, {c})"
    overlay = draw_document_regions_overlay(norm_pil, blocks)
    assert overlay.size == canvas.size


def test_detect_horizontal_rule_markdown_table() -> None:
    """Detect a borderless-sides Markdown / ChatGPT / booktabs table (horizontal rules only)."""
    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (640, 220), 252)
    draw = ImageDraw.Draw(canvas)

    # Header row ABOVE the first horizontal rule, then two data rows with horizontal rules
    rows = [
        ("Symbol", "Betydning", "Verdi"),
        ("α", "Vinkel", "0.5"),
        ("λ", "Egenverdi", "3.0"),
    ]
    col_xs = [40, 210, 430]
    row_ys = [24, 74, 124]
    for r, row in enumerate(rows):
        for c, txt in enumerate(row):
            b = render_styled_text_box(txt, fm, "Inter", size=18, bold=(r == 0), italic=False)
            _paste_ink(canvas, b.ink, (col_xs[c], row_ys[r]))
    # Horizontal rules beneath header, row 1, and row 2 (NO vertical rules at all!)
    for ry in (58, 108, 158):
        draw.line([(32, ry), (560, ry)], fill=175, width=2)

    blocks, _ = segment_document_regions(canvas)
    table_blocks = [b for b in blocks if b.kind == "table"]
    assert len(table_blocks) == 1, f"Expected 1 horizontal-rule table, got {[b.kind for b in blocks]}"
    tbl = table_blocks[0].table
    assert tbl is not None
    assert tbl.n_rows == 3 and tbl.n_cols == 3


def test_detect_single_header_rule_markdown_table_and_code_box_with_header_divider() -> None:
    """Detect a 1-rule Markdown table AND a bordered web code box with an internal header divider."""
    fm = FontManager(PROJECT_ROOT / "fonts")

    # 1. Single horizontal header-rule table
    c1 = Image.new("L", (620, 210), 252)
    d1 = ImageDraw.Draw(c1)
    rows = [("Navn", "Type", "Verdi"), ("α", "Gresk", "0.5"), ("λ", "Egenverdi", "4.0")]
    col_xs = [40, 220, 420]
    row_ys = [24, 76, 122]
    for r, row in enumerate(rows):
        for c, txt in enumerate(row):
            b = render_styled_text_box(txt, fm, "Inter", size=18, bold=(r == 0), italic=False)
            _paste_ink(c1, b.ink, (col_xs[c], row_ys[r]))
    d1.line([(32, 58), (560, 58)], fill=165, width=2)  # ONLY 1 rule!

    blocks1, _ = segment_document_regions(c1)
    t_blocks = [b for b in blocks1 if b.kind == "table"]
    assert len(t_blocks) == 1, f"Expected 1 single-rule table, got {[b.kind for b in blocks1]}"
    assert t_blocks[0].table is not None
    assert t_blocks[0].table.n_rows == 3 and t_blocks[0].table.n_cols == 3

    # 2. Bordered web code box with an internal header divider (`python [COPY]` / code line)
    c2 = Image.new("L", (600, 190), 252)
    d2 = ImageDraw.Draw(c2)
    d2.rounded_rectangle((30, 20, 560, 165), radius=8, outline=150, width=2)
    d2.line([(32, 66), (558, 66)], fill=185, width=1)  # internal header divider
    h_txt = render_styled_text_box("python", fm, "Roboto", size=18, bold=True, italic=False)
    ico = render_math_node(CopyIcon(variant="sheets_tr", shade=170), fm, "Roboto", size=20, style=StyleSpec(False, False, False))
    body = render_styled_text_box("print(42)", fm, "Roboto", size=19, bold=False, italic=False)
    _paste_ink(c2, h_txt.ink, (48, 34))
    _paste_ink(c2, ico.ink, (520, 32))
    _paste_ink(c2, body.ink, (48, 98))

    blocks2, _ = segment_document_regions(c2)
    b_blocks = [b for b in blocks2 if b.kind == "box"]
    assert len(b_blocks) == 1, f"Expected 1 full code box, got {[b.kind for b in blocks2]}"
    assert b_blocks[0].box is not None
    assert len(b_blocks[0].box.chunks) >= 3  # python + [COPY] + print(42)


def test_detect_bordered_and_shaded_boxes_rute() -> None:
    """Detect both a bordered rectangular box and a shaded web code card ('rute') with a CopyIcon."""
    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (620, 310), 252)
    draw = ImageDraw.Draw(canvas)

    # 1. Bordered rectangular callout box (top)
    draw.rounded_rectangle((35, 22, 575, 118), radius=8, outline=140, width=2)
    b1 = render_styled_text_box("Setning: a + b = c", fm, "Inter", size=20, bold=False, italic=False)
    b2 = render_styled_text_box("for alle x og y", fm, "Inter", size=20, bold=False, italic=False)
    _paste_ink(canvas, b1.ink, (55, 40))
    _paste_ink(canvas, b2.ink, (55, 76))

    # 2. Shaded gray web code card (bottom) with header `python` + CopyIcon
    draw.rounded_rectangle((35, 150, 575, 278), radius=10, fill=232)
    h_txt = render_styled_text_box("python", fm, "Roboto", size=18, bold=True, italic=False)
    c_ico = render_math_node(CopyIcon(variant="sheets_br", shade=175), fm, "Roboto", size=20, style=StyleSpec(False, False, False))
    code_ln = render_styled_text_box("x = 2 + 3", fm, "Roboto", size=19, bold=False, italic=False)
    _paste_ink(canvas, h_txt.ink, (54, 166))
    _paste_ink(canvas, c_ico.ink, (532, 164))
    _paste_ink(canvas, code_ln.ink, (54, 214))

    blocks, _ = segment_document_regions(canvas)
    assert [b.kind for b in blocks] == ["box", "box"], f"Expected exact ['box', 'box'], got {[b.kind for b in blocks]}"
    box_blocks = blocks
    assert len(box_blocks[0].box.chunks) >= 2
    assert len(box_blocks[1].box.chunks) >= 3  # python + [COPY] + code line


def test_no_false_positive_table_or_box_on_prose_lists_and_matrix() -> None:
    """Ensure normal prose, lists, matrices, and single window-edge borders stay plain lines."""
    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (640, 260), 250)
    draw = ImageDraw.Draw(canvas)
    # Single dark vertical browser edge on the far right (should be stripped, NOT a box!)
    draw.line([(637, 0), (637, 259)], fill=40, width=2)

    lines = [
        "1. Grunnleggende regning (2×2)",
        "2. Finn egenverdiene λ for matrisen:",
    ]
    for i, txt in enumerate(lines):
        b = render_styled_text_box(txt, fm, "Inter", size=20, bold=False, italic=False)
        _paste_ink(canvas, b.ink, (24, 20 + i * 38))

    mat = Seq(
        (
            Sym("A"),
            Sym("="),
            Matrix(rows=((Sym("2"), Sym("-1")), (Sym("4"), Sym("3"))), delim="pmatrix"),
        )
    )
    mb = render_math_node(mat, fm, "KaTeX", size=26, style=StyleSpec(False, False, False))
    _paste_ink(canvas, mb.ink, (210, 120))

    blocks, _ = segment_document_regions(canvas)
    assert all(b.kind == "lines" for b in blocks), f"Unexpected structural detection: {[b.kind for b in blocks]}"


def test_enriched_corpus_zero_leakage_and_copy_checkbox_coverage() -> None:
    """Verify enriched text corpus covers [COPY], [ ], [x], mixed Greek/math with 0 cross-split leakage."""
    seen: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split, seed in (("train", 11), ("val", 22), ("test", 33)):
        rng = random.Random(seed)
        for i in range(600):
            c = generate_text_content(split, rng, i)
            seen[split].add(c.target_text)

    assert len(seen["train"] & seen["val"]) == 0
    assert len(seen["train"] & seen["test"]) == 0
    assert len(seen["val"] & seen["test"]) == 0
    assert "[COPY]" in seen["train"]
    assert "[ ]" in seen["train"]
    assert "[x]" in seen["train"]
    assert any("[COPY]" in s for s in seen["val"])
    assert any("[ ]" in s or "[x]" in s for s in seen["test"])
    assert any("\\frac" in s or "\\vec" in s or "λ" in s or "θ" in s for s in seen["test"])
