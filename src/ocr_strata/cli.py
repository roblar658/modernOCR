"""Command-Line Interface for OCR Strata Trainer.

Subcommands:
  - download-fonts : Download & verify the 5 free-license fonts + STIX Two Math fallback
  - generate       : Generate stratified Train / Validation (verifisering) / Test dataset
  - inspect-strata : Audit stratification balance, Greek/Math coverage, and zero leakage
  - train          : Train 2D CNN-Transformer OCR with StratifiedBatchSampler
  - evaluate       : Evaluate checkpoint on val/test with per-stratum metrics & visualizations
  - infer          : Run OCR inference on a single image
  - run-all        : End-to-end pipeline (fonts -> dataset -> train -> test evaluation -> plots)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_FONT_SIZES, ModelConfig, PROJECT_ROOT, StrataConfig, TrainConfig
from .self_feedback import SelfFeedbackConfig, run_self_feedback_training
from .strata import audit_stratification, build_stratified_dataset, load_manifest
from .trainer import evaluate_checkpoint_on_split, infer_image_file, train_stratified_ocr
from .visualize import (
    generate_font_style_matrix,
    generate_greek_and_math_showcase,
    plot_prediction_gallery,
    plot_self_feedback_curves,
    plot_strata_performance_dashboard,
    plot_training_curves,
)


def _run_download_fonts(fonts_dir: Path, force: bool = False) -> None:
    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from download_fonts import download_all_fonts  # type: ignore

    download_all_fonts(fonts_dir=fonts_dir, force=force)


def _build_strata_config(args: argparse.Namespace) -> StrataConfig:
    sizes = tuple(int(x) for x in args.sizes.split(",")) if getattr(args, "sizes", None) else DEFAULT_FONT_SIZES
    n_base = args.samples_per_stratum
    return StrataConfig(
        sizes=sizes,
        samples_per_text_stratum=getattr(args, "samples_per_text_stratum", None) or n_base,
        samples_per_greek_stratum=getattr(args, "samples_per_greek_stratum", None) or n_base,
        samples_per_math_stratum=getattr(args, "samples_per_math_stratum", None) or n_base,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocr-strata",
        description="Stratified OCR training suite for 5 free-license fonts, all size & bold/italic/underline styles, Greek, and 2D math.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # download-fonts
    p_dl = sub.add_parser("download-fonts", help="Download and verify 5 free-license fonts + math fallback")
    p_dl.add_argument("--fonts-dir", type=Path, default=PROJECT_ROOT / "fonts")
    p_dl.add_argument("--force", action="store_true")

    # generate
    p_gen = sub.add_parser("generate", help="Generate stratified Train / Validation / Test OCR dataset")
    p_gen.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_gen.add_argument("--fonts-dir", type=Path, default=PROJECT_ROOT / "fonts")
    p_gen.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    p_gen.add_argument("--samples-per-stratum", type=int, default=16)
    p_gen.add_argument("--samples-per-text-stratum", type=int, default=None)
    p_gen.add_argument("--samples-per-greek-stratum", type=int, default=None)
    p_gen.add_argument("--samples-per-math-stratum", type=int, default=None)
    p_gen.add_argument("--sizes", type=str, default="14,18,24,30,38")
    p_gen.add_argument("--train-ratio", type=float, default=0.70)
    p_gen.add_argument("--val-ratio", type=float, default=0.15)
    p_gen.add_argument("--test-ratio", type=float, default=0.15)
    p_gen.add_argument("--seed", type=int, default=42)

    # inspect-strata
    p_ins = sub.add_parser("inspect-strata", help="Audit an existing dataset for stratification & zero leakage")
    p_ins.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")

    # train
    p_tr = sub.add_parser("train", help="Train the 2D CNN-Transformer OCR model")
    p_tr.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_tr.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p_tr.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--d-model", type=int, default=256)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--no-amp", action="store_true")
    p_tr.add_argument("--no-adaptive-strata", action="store_true")
    p_tr.add_argument("--resume", type=Path, default=None, help="Resume training from a saved checkpoint (.pt)")

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Evaluate saved checkpoint on val or held-out test split")
    p_ev.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best_model.pt")
    p_ev.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_ev.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    p_ev.add_argument("--split", choices=["val", "test"], default="test")
    p_ev.add_argument("--batch-size", type=int, default=64)
    p_ev.add_argument("--bootstrap", type=int, default=300)

    # infer
    p_inf = sub.add_parser("infer", help="Run OCR inference on a single image or multi-line screenshot")
    p_inf.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best_model.pt")
    p_inf.add_argument("--image", type=Path, required=True)
    p_inf.add_argument("--beam-size", type=int, default=4)
    p_inf.add_argument("--document", action="store_true", help="Force multi-line document layout segmentation")

    # gui
    p_gui = sub.add_parser("gui", help="Launch interactive Windows Tkinter OCR test GUI (Ctrl+V clipboard support)")
    p_gui.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best_model.pt")
    p_gui.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")

    # self-feedback
    p_sf = sub.add_parser(
        "self-feedback",
        help="Closed-loop self-feedback training: generate -> render -> OCR -> verify -> learn from mistakes",
    )
    p_sf.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "best_model.pt")
    p_sf.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_sf.add_argument("--fonts-dir", type=Path, default=PROJECT_ROOT / "fonts")
    p_sf.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p_sf.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    p_sf.add_argument("--rounds", type=int, default=5)
    p_sf.add_argument("--probes-per-round", type=int, default=2400)
    p_sf.add_argument("--epochs-per-round", type=int, default=2)
    p_sf.add_argument("--batch-size", type=int, default=64)
    p_sf.add_argument("--lr", type=float, default=2e-4)
    p_sf.add_argument("--seed", type=int, default=100)
    p_sf.add_argument("--no-amp", action="store_true")

    # run-all
    p_all = sub.add_parser("run-all", help="Run full pipeline: fonts -> stratified dataset -> train -> test eval -> plots")
    p_all.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p_all.add_argument("--fonts-dir", type=Path, default=PROJECT_ROOT / "fonts")
    p_all.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    p_all.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    p_all.add_argument("--samples-per-stratum", type=int, default=16)
    p_all.add_argument("--sizes", type=str, default="14,18,24,30,38")
    p_all.add_argument("--train-ratio", type=float, default=0.70)
    p_all.add_argument("--val-ratio", type=float, default=0.15)
    p_all.add_argument("--test-ratio", type=float, default=0.15)
    p_all.add_argument("--epochs", type=int, default=30)
    p_all.add_argument("--batch-size", type=int, default=64)
    p_all.add_argument("--lr", type=float, default=1e-3)
    p_all.add_argument("--d-model", type=int, default=256)
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--resume", type=Path, default=None, help="Optional checkpoint (.pt) to resume training from")

    args = parser.parse_args(argv)

    if args.command == "download-fonts":
        _run_download_fonts(args.fonts_dir, force=args.force)
        return 0

    if args.command == "generate":
        cfg = _build_strata_config(args)
        _, audit = build_stratified_dataset(args.data_dir, cfg, fonts_dir=args.fonts_dir)
        generate_font_style_matrix(args.reports_dir / "font_style_matrix.png", fonts_dir=args.fonts_dir)
        generate_greek_and_math_showcase(args.reports_dir / "greek_and_math_showcase.png", fonts_dir=args.fonts_dir)
        print(json.dumps({k: audit[k] for k in ("passed", "total_samples", "expected_strata_count", "split_totals", "split_ratios_actual", "target_text_leakage", "image_hash_overlap")}, indent=2))
        return 0 if audit["passed"] else 1

    if args.command == "inspect-strata":
        with (args.data_dir / "strata_config.json").open("r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        cfg = StrataConfig(
            fonts=tuple(raw_cfg["fonts"]),
            sizes=tuple(raw_cfg["sizes"]),
            math_subcategories=tuple(raw_cfg["math_subcategories"]),
            samples_per_text_stratum=raw_cfg["samples_per_text_stratum"],
            samples_per_greek_stratum=raw_cfg["samples_per_greek_stratum"],
            samples_per_math_stratum=raw_cfg["samples_per_math_stratum"],
            train_ratio=raw_cfg["train_ratio"],
            val_ratio=raw_cfg["val_ratio"],
            test_ratio=raw_cfg["test_ratio"],
            seed=raw_cfg["seed"],
        )
        records = load_manifest(args.data_dir / "manifest_all.csv")
        audit = audit_stratification(records, cfg)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0 if audit["passed"] else 1

    if args.command == "train":
        mcfg = ModelConfig(d_model=args.d_model)
        tcfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            use_amp=not args.no_amp,
            adaptive_strata_reweighting=not args.no_adaptive_strata,
            checkpoint_dir=args.checkpoint_dir,
            reports_dir=args.reports_dir,
            data_dir=args.data_dir,
        )
        train_stratified_ocr(args.data_dir, mcfg, tcfg, resume_from=getattr(args, "resume", None))
        plot_training_curves(args.reports_dir / "training_history.json", args.reports_dir / "training_curves.png")
        return 0

    if args.command == "evaluate":
        report, preds = evaluate_checkpoint_on_split(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            split=args.split,
            reports_dir=args.reports_dir,
            batch_size=args.batch_size,
            n_bootstrap=args.bootstrap,
        )
        plot_strata_performance_dashboard(report, args.reports_dir / f"{args.split}_strata_performance.png")
        plot_prediction_gallery(args.data_dir, preds, args.reports_dir / f"{args.split}_prediction_gallery.png")
        print(json.dumps({k: report[k] for k in ("split", "overall", "confidence_intervals_95", "by_domain", "by_subcategory")}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "infer":
        res = infer_image_file(args.checkpoint, args.image, beam_size=args.beam_size, document_mode=args.document)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "gui":
        from .gui import launch_gui

        launch_gui(checkpoint_path=args.checkpoint, data_dir=args.data_dir)
        return 0

    if args.command == "self-feedback":
        sf_cfg = SelfFeedbackConfig(
            rounds=args.rounds,
            probes_per_round=args.probes_per_round,
            epochs_per_round=args.epochs_per_round,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            use_amp=not args.no_amp,
            seed=args.seed,
        )
        summary = run_self_feedback_training(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            fonts_dir=args.fonts_dir,
            reports_dir=args.reports_dir,
            checkpoint_out_dir=args.checkpoint_dir,
            cfg=sf_cfg,
        )
        plot_self_feedback_curves(
            args.reports_dir / "self_feedback_history.json",
            args.reports_dir / "self_feedback_curves.png",
        )
        print(json.dumps({
            "baseline_val": summary["baseline_val"],
            "best_round": summary["best_round"],
            "best_val_ter": summary["best_val_ter"],
            "best_val_exact_match": summary["best_val_exact_match"],
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run-all":
        _run_download_fonts(args.fonts_dir, force=False)
        scfg = _build_strata_config(args)
        _, audit = build_stratified_dataset(args.data_dir, scfg, fonts_dir=args.fonts_dir)
        if not audit["passed"]:
            print("Stratification audit failed!", file=sys.stderr)
            return 1
        generate_font_style_matrix(args.reports_dir / "font_style_matrix.png", fonts_dir=args.fonts_dir)
        generate_greek_and_math_showcase(args.reports_dir / "greek_and_math_showcase.png", fonts_dir=args.fonts_dir)

        mcfg = ModelConfig(d_model=args.d_model)
        tcfg = TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            reports_dir=args.reports_dir,
            data_dir=args.data_dir,
            fonts_dir=args.fonts_dir,
        )
        train_stratified_ocr(args.data_dir, mcfg, tcfg, resume_from=getattr(args, "resume", None))
        plot_training_curves(args.reports_dir / "training_history.json", args.reports_dir / "training_curves.png")

        # Final held-out test evaluation (touched only after training finishes)
        test_report, test_preds = evaluate_checkpoint_on_split(
            checkpoint_path=args.checkpoint_dir / "best_model.pt",
            data_dir=args.data_dir,
            split="test",
            reports_dir=args.reports_dir,
            batch_size=args.batch_size,
            n_bootstrap=300,
        )
        plot_strata_performance_dashboard(test_report, args.reports_dir / "test_strata_performance.png")
        plot_prediction_gallery(args.data_dir, test_preds, args.reports_dir / "test_prediction_gallery.png")
        print("\n=== FINAL HELD-OUT TEST SUMMARY ===")
        print(json.dumps({k: test_report[k] for k in ("overall", "confidence_intervals_95", "by_domain", "by_subcategory", "by_font", "by_size", "by_style")}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
