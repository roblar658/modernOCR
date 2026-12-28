"""Tests for tokenizer round-trip, OCR model forward/decode, metrics, and mini train+eval."""

from __future__ import annotations

from pathlib import Path

import torch

from ocr_strata.config import ModelConfig, PROJECT_ROOT, StrataConfig, TrainConfig
from ocr_strata.metrics import compute_sample_metrics, evaluate_stratified_predictions
from ocr_strata.model import StratifiedOCRModel
from ocr_strata.strata import build_stratified_dataset
from ocr_strata.tokenizer import OCRTokenizer, tokenize_expression
from ocr_strata.trainer import evaluate_checkpoint_on_split, infer_image_file, train_stratified_ocr


def test_tokenizer_atomic_latex_and_greek_roundtrip():
    samples = [
        "Fysikk 2026 ÆØÅæøå",
        "Αα Ββ ΓΔΘΛΞΠΣΦΨΩ αβγδεζηθικλμνξοπρςστυφχψω ϵϑϕϖϱϰ",
        r"\iint_{D} f(x,y) dx dy",
        r"\iiiint_{W} f(x,y,z,t) dx dy dz dt",
        r"\idotsint_{\Omega} f dV",
        r"\iint_{S} (\nabla \times \vec{F}) \cdot d\vec{S} = \oint_{\partial S} \vec{F} \cdot d\vec{r}",
        r"\iiint_{V} (\nabla \cdot \vec{F}) dV = \oiint_{\partial V} \vec{F} \cdot d\vec{S}",
        r"\oiiint_{V} \rho dV",
        r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
        r"\frac{\partial f}{\partial x} + \vec{v}",
    ]
    tok = OCRTokenizer.fit(samples)
    assert r"\iint" in tok.token_to_id
    assert r"\iiiint" in tok.token_to_id
    assert r"\oiint" in tok.token_to_id
    assert r"\oiiint" in tok.token_to_id
    assert r"\idotsint" in tok.token_to_id
    assert r"\begin{pmatrix}" in tok.token_to_id
    assert r"\frac" in tok.token_to_id
    assert r"\vec" in tok.token_to_id
    assert "Ω" in tok.token_to_id
    assert "ς" in tok.token_to_id

    for s in samples:
        ids = tok.encode(s, add_special=True)
        decoded = tok.decode(ids, stop_at_eos=True)
        assert decoded == s


def test_model_forward_and_decoding_shapes():
    cfg = ModelConfig(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128)
    model = StratifiedOCRModel(vocab_size=50, pad_id=0, config=cfg)
    imgs = torch.randn(2, 1, 96, 384)
    tgt = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, 0]], dtype=torch.long)

    feat = model.cnn(imgs)
    assert feat.shape == (2, 64, 6, 96), f"Expected 6x96 high-res 2D grid, got {feat.shape}"

    logits, aux = model(imgs, tgt[:, :-1])
    assert logits.shape == (2, 4, 50)
    assert aux["domain_logits"].shape == (2, 3)
    assert aux["style_logits"].shape == (2, 3)
    assert aux["font_logits"].shape == (2, cfg.num_fonts)

    greedy, _ = model.greedy_decode(imgs, bos_id=1, eos_id=2, max_len=10)
    assert greedy.size(0) == 2
    assert greedy.size(1) <= 10

    beam_seq, _ = model.beam_search_decode(imgs[:1], bos_id=1, eos_id=2, beam_size=2, max_len=10)
    assert beam_seq[0] == 1

    # Verify legacy 4x96 and 6x48 architectures stay 100% backward-compatible
    cfg_4x96 = ModelConfig(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, horizontal_stride=4, vertical_grid=4)
    assert StratifiedOCRModel(vocab_size=50, pad_id=0, config=cfg_4x96).cnn(imgs).shape == (2, 64, 4, 96)

    cfg_leg = ModelConfig(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, horizontal_stride=8)
    model_leg = StratifiedOCRModel(vocab_size=50, pad_id=0, config=cfg_leg)
    assert model_leg.cnn(imgs).shape == (2, 64, 6, 48)

    # Verify ModelEMA tracks weights smoothly
    from ocr_strata.model import ModelEMA
    ema = ModelEMA(model, decay=0.99)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    ema.update(model)
    backup = ema.copy_to(model)
    model.load_state_dict(backup)


def test_metrics_computation():
    m_exact = compute_sample_metrics(r"\iint_{D} f(x,y) dx dy", r"\iint_{D} f(x,y) dx dy")
    assert m_exact["cer"] == 0.0 and m_exact["ter"] == 0.0 and m_exact["exact_match"] == 1.0

    m_diff = compute_sample_metrics(r"\iint_{D}", r"\int_{D}")
    assert m_diff["exact_match"] == 0.0
    assert m_diff["ter"] > 0.0


def test_mini_end_to_end_train_eval_and_infer(tmp_path: Path):
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    rep_dir = tmp_path / "reports"

    scfg = StrataConfig(
        fonts=("Roboto", "DejaVuSans"),
        sizes=(18,),
        math_subcategories=("integral", "fraction"),
        samples_per_text_stratum=3,
        samples_per_greek_stratum=3,
        samples_per_math_stratum=3,
        seed=7,
    )
    records, _ = build_stratified_dataset(data_dir, scfg, fonts_dir=PROJECT_ROOT / "fonts", show_progress=False)

    mcfg = ModelConfig(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, max_seq_len=48)
    tcfg = TrainConfig(
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        warmup_epochs=1,
        use_amp=False,
        checkpoint_dir=ckpt_dir,
        reports_dir=rep_dir,
        data_dir=data_dir,
        seed=7,
    )
    summary = train_stratified_ocr(data_dir, mcfg, tcfg, show_progress=False)
    assert (ckpt_dir / "best_model.pt").is_file()
    assert len(summary["history"]) == 1

    report, preds = evaluate_checkpoint_on_split(
        ckpt_dir / "best_model.pt", data_dir, split="test", reports_dir=rep_dir, batch_size=16, n_bootstrap=20, show_progress=False
    )
    assert len(preds) > 0
    assert (rep_dir / "test_evaluation_summary.json").is_file()
    assert (rep_dir / "test_per_stratum_metrics.csv").is_file()

    # Single-image inference test
    first_test = next(r for r in records if r.split == "test")
    inf = infer_image_file(ckpt_dir / "best_model.pt", data_dir / first_test.image_relpath, beam_size=2)
    assert "text" in inf
    assert "predicted_style" in inf


def test_preprocess_ocr_image_handles_dark_mode_rgba_and_margins():
    import numpy as np
    from PIL import Image, ImageDraw
    from ocr_strata.trainer import preprocess_ocr_image

    # Dark-mode screenshot (light text on dark background) with wide margins
    dark = Image.new("RGBA", (600, 220), (24, 24, 28, 255))
    draw = ImageDraw.Draw(dark)
    draw.rectangle((220, 80, 380, 130), fill=(240, 240, 245, 255))

    out = preprocess_ocr_image(dark, target_height=96, target_width=384, auto_invert=True, auto_crop=True)
    assert out.size == (384, 96)
    arr = np.asarray(out, dtype=np.float32)
    # After dark-mode auto-inversion, background must be bright (>200) and foreground ink dark (<80)
    assert float(np.median(arr)) > 200.0
    assert float(arr.min()) < 80.0


def test_cli_run_all_and_gui_subcommand_args():
    import subprocess, sys

    # Verify `run-all --help` exposes `--resume` and `gui --help` works cleanly
    for cmd in (
        [sys.executable, "-m", "ocr_strata.cli", "run-all", "--help"],
        [sys.executable, "-m", "ocr_strata.cli", "gui", "--help"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert proc.returncode == 0
    proc_all = subprocess.run(
        [sys.executable, "-m", "ocr_strata.cli", "run-all", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--resume" in proc_all.stdout


def test_tkinter_gui_smoke():
    import tkinter as tk
    from PIL import Image
    from ocr_strata.gui import OCRTestGUI

    root = tk.Tk()
    root.withdraw()
    try:
        # Pass a non-existent dummy checkpoint path so smoke test doesn't spawn GPU model load
        app = OCRTestGUI(root, checkpoint_path=Path("nonexistent_test_ckpt.pt"))
        app.var_auto_run.set(False)
        img = Image.new("RGB", (200, 80), (255, 255, 255))
        app._set_input_image(img, source_label="SmokeTest")
        assert app.current_image is not None
        app.clear_current()
        assert app.current_image is None
    finally:
        root.destroy()


def test_multiline_document_layout_segmentation_with_display_math():
    from PIL import Image
    from ocr_strata.config import StyleSpec
    from ocr_strata.fonts import FontManager
    from ocr_strata.layout import segment_document_image
    from ocr_strata.math_renderer import Integral, Script, Seq, Sym, render_math_node, render_styled_text_box

    fm = FontManager(PROJECT_ROOT / "fonts")
    # Build a synthetic multi-line screenshot mimicking Norwegian exercise + centered polynomial integral
    canvas = Image.new("L", (960, 290), 250)

    def _paste_box(box, x, y):
        inv = Image.eval(box.ink, lambda p: max(15, 250 - p))
        canvas.paste(inv, (x, y))

    l1 = render_styled_text_box(
        "Her har du en integraloppgave i norsk stil. Si ifra hvis du vil ha den lettere",
        fm, "Roboto", size=22, bold=False, italic=False,
    )
    l2 = render_styled_text_box("Oppgave:", fm, "Roboto", size=22, bold=True, italic=False)
    l3 = render_styled_text_box("Beregn det ubestemte integralet:", fm, "Roboto", size=22, bold=False, italic=False)
    poly_int = Integral(
        "int",
        body=Seq((
            Sym("("),
            Seq((Sym("3"), Script(Sym("x"), sup=Sym("2")), Sym("−", latex="-"), Sym("4x"), Sym("+"), Sym("5")), spacing_ratio=0.1),
            Sym(")"),
            Sym("dx"),
        )),
    )
    m_box = render_math_node(poly_int, fm, "NotoSerif", size=28, style=StyleSpec(False, False, False))
    l4 = render_styled_text_box("Vil du løse den selv først?", fm, "Roboto", size=22, bold=False, italic=False)

    _paste_box(l1, 20, 15)
    _paste_box(l2, 20, 68)
    _paste_box(l3, 20, 102)
    _paste_box(m_box, (960 - m_box.width) // 2, 150)
    _paste_box(l4, 20, 245)

    chunks, _ = segment_document_image(canvas)
    line_indices = sorted({c.line_index for c in chunks})
    assert len(line_indices) == 5, f"Expected 5 lines, got {line_indices}"
    # Long first line should be split into multiple word chunks
    line0_chunks = [c for c in chunks if c.line_index == 0]
    assert len(line0_chunks) >= 2
    # Centered integral line (line 3) should be kept intact as 1 display-math chunk
    math_chunks = [c for c in chunks if c.line_index == 3]
    assert len(math_chunks) == 1
    assert math_chunks[0].is_display_math_candidate is True
    # Paragraph break detected before display math and final line
    assert math_chunks[0].paragraph_break_before is True
    assert any(c.paragraph_break_before for c in chunks if c.line_index == 4)


def test_window_border_stripping_does_not_merge_lines():
    from PIL import Image, ImageDraw
    from ocr_strata.fonts import FontManager
    from ocr_strata.layout import segment_document_image
    from ocr_strata.math_renderer import render_styled_text_box

    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (680, 220), 250)
    draw = ImageDraw.Draw(canvas)
    # Dark vertical window border along right edge spanning full height
    draw.rectangle((676, 0, 678, 219), fill=35)
    for idx, txt in enumerate(["Oppgave:", "Beregn det ubestemte integralet:", "Vil du løse den selv?"]):
        box = render_styled_text_box(txt, fm, "Roboto", size=20, bold=False, italic=False)
        inv = Image.eval(box.ink, lambda p: max(15, 250 - p))
        canvas.paste(inv, (20, 20 + idx * 65))

    chunks, _ = segment_document_image(canvas)
    lines = sorted({c.line_index for c in chunks})
    assert len(lines) == 3, f"Window border merged lines! Got {lines}"


def test_wide_tab_indent_splits_numbered_list_cleanly():
    from PIL import Image
    from ocr_strata.fonts import FontManager
    from ocr_strata.layout import segment_document_image
    from ocr_strata.math_renderer import render_styled_text_box

    fm = FontManager(PROJECT_ROOT / "fonts")
    canvas = Image.new("L", (500, 70), 250)
    b1 = render_styled_text_box("1.", fm, "Inter", size=22, bold=False, italic=False)
    b2 = render_styled_text_box("2A - B", fm, "STIXGeneral", size=22, bold=False, italic=True)
    canvas.paste(Image.eval(b1.ink, lambda p: max(15, 250 - p)), (20, 20))
    canvas.paste(Image.eval(b2.ink, lambda p: max(15, 250 - p)), (95, 20))

    chunks, _ = segment_document_image(canvas)
    assert len(chunks) == 2, f"Expected numbered list + formula to split at tab gap, got {len(chunks)} chunks"


def test_self_feedback_closed_loop_and_zero_leakage(tmp_path: Path):
    import random
    import subprocess
    import sys
    from ocr_strata.corpus import _split_matches_hash
    from ocr_strata.self_feedback import (
        SelfFeedbackConfig,
        _build_confusion_targeted_text,
        run_self_feedback_training,
    )
    from ocr_strata.visualize import plot_self_feedback_curves

    # 1. Verify CLI `self-feedback --help` works cleanly
    proc = subprocess.run(
        [sys.executable, "-m", "ocr_strata.cli", "self-feedback", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--probes-per-round" in proc.stdout

    # 2. Mini dataset + 1-epoch base checkpoint
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    rep_dir = tmp_path / "reports"
    scfg = StrataConfig(
        fonts=("Roboto", "DejaVuSans"),
        sizes=(18,),
        math_subcategories=("integral", "fraction"),
        samples_per_text_stratum=3,
        samples_per_greek_stratum=3,
        samples_per_math_stratum=3,
        seed=11,
    )
    build_stratified_dataset(data_dir, scfg, fonts_dir=PROJECT_ROOT / "fonts", show_progress=False)
    mcfg = ModelConfig(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, max_seq_len=48)
    tcfg = TrainConfig(
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        warmup_epochs=1,
        use_amp=False,
        checkpoint_dir=ckpt_dir,
        reports_dir=rep_dir,
        data_dir=data_dir,
        seed=11,
    )
    train_stratified_ocr(data_dir, mcfg, tcfg, show_progress=False)

    # 3. Verify confusion-targeted text probes strictly obey train-split zero-leakage hashing
    tok = OCRTokenizer.load(ckpt_dir / "tokenizer.json")
    rng = random.Random(99)
    for _ in range(30):
        cand = _build_confusion_targeted_text(rng, ["m", "r", "l", "n", "ø"], tok)
        assert _split_matches_hash(f"text_full:{cand.target_text}", "train")

    # 4. Run 2 rounds of closed-loop Generate -> Render -> OCR -> Verify -> Fine-tune
    sf_cfg = SelfFeedbackConfig(
        rounds=2,
        probes_per_round=24,
        epochs_per_round=1,
        min_replay_samples=20,
        max_replay_samples=40,
        batch_size=16,
        decode_batch_size=32,
        use_amp=False,
        fonts=("Roboto", "DejaVuSans"),
        sizes=(18,),
        math_subcategories=("integral", "fraction"),
        seed=11,
    )
    summary = run_self_feedback_training(
        checkpoint_path=ckpt_dir / "best_model.pt",
        data_dir=data_dir,
        fonts_dir=PROJECT_ROOT / "fonts",
        reports_dir=rep_dir,
        checkpoint_out_dir=ckpt_dir,
        cfg=sf_cfg,
        show_progress=False,
    )
    assert len(summary["rounds"]) == 2
    assert (rep_dir / "self_feedback_history.json").is_file()
    assert summary["rounds"][0]["probes_evaluated"] > 0
    assert 0.0 <= summary["rounds"][0]["self_correction_rate"] <= 1.0

    # 5. Verify visualization renders cleanly
    out_png = plot_self_feedback_curves(rep_dir / "self_feedback_history.json", rep_dir / "self_feedback_curves.png")
    assert out_png.is_file() and out_png.stat().st_size > 1000
