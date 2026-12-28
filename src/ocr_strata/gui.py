"""User-friendly Windows Tkinter GUI for interactive OCR testing from clipboard screenshots.

Features:
  - Instant Ctrl+V clipboard screenshot paste (Win+Shift+S / PrintScreen / copied image files)
  - Open local image files or draw random held-out test samples (with Ground Truth comparison)
  - Smart screenshot preprocessing (auto-crop margins, auto-invert dark mode, contrast normalization)
  - Dual preview: Original pasted image + exact preprocessed 384x96 model input
  - Fast GPU/CPU inference in background thread (model stays loaded in memory)
  - Copyable OCR result, predicted domain/font/bold/italic/underline badges, and session history
"""

from __future__ import annotations

import random
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

import torch
from PIL import Image, ImageGrab, ImageTk

from .config import PROJECT_ROOT
from .metrics import compute_sample_metrics
from .strata import SampleRecord, load_manifest
from .trainer import get_device, infer_document_image, infer_pil_image, load_checkpoint


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

DOMAIN_LABELS_NO = {
    "text": "Tekst",
    "greek": "Greske symboler",
    "math": "Matematikk (2D)",
}


@dataclass
class HistoryEntry:
    timestamp: str
    source_label: str
    image: Image.Image
    preprocessed: Optional[Image.Image]
    result: Dict[str, object]
    ground_truth: Optional[str] = None


def grab_windows_clipboard_image() -> Optional[Image.Image]:
    """Read an image from Windows clipboard (supports Snipping Tool bitmap AND copied image files)."""
    clip = ImageGrab.grabclipboard()
    if isinstance(clip, Image.Image):
        return clip.copy()
    if isinstance(clip, list):
        for item in clip:
            p = Path(str(item))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                with Image.open(p) as im:
                    return im.copy()
    return None


def _fit_photo(pil_img: Image.Image, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """Resize PIL image proportionally to fit inside preview canvas while keeping crispness."""
    img = pil_img.convert("RGB")
    w, h = img.size
    scale = min(max_w / max(1, w), max_h / max(1, h), 2.5)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(resized)


class OCRTestGUI:
    """Interactive Tkinter desktop application for clipboard & file OCR testing."""

    def __init__(
        self,
        root: tk.Tk,
        checkpoint_path: Path | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.root = root
        self.root.title("OCR Strata Tester — Utklippstavle & Skjermbilde OCR")
        self.root.geometry("1180x780")
        self.root.minsize(980, 680)

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else (PROJECT_ROOT / "checkpoints" / "best_model.pt")
        self.data_dir = Path(data_dir) if data_dir else (PROJECT_ROOT / "data")
        self.device = get_device()

        # Loaded model state (persisted in memory for fast 30-60ms inference)
        self.model = None
        self.tokenizer = None
        self.norm_stats = None
        self.model_cfg = None
        self.model_lock = threading.Lock()
        self.is_busy = False

        # Current sample & session history
        self.current_image: Optional[Image.Image] = None
        self.current_preprocessed: Optional[Image.Image] = None
        self.current_source: str = ""
        self.current_ground_truth: Optional[str] = None
        self.history: List[HistoryEntry] = []
        self._test_records: Optional[List[SampleRecord]] = None

        # Keep strong references to PhotoImages so Tk GC does not discard them
        self._orig_photo: Optional[ImageTk.PhotoImage] = None
        self._prep_photo: Optional[ImageTk.PhotoImage] = None

        # Tk variables
        self.var_ckpt = tk.StringVar(value=str(self.checkpoint_path))
        self.var_beam = tk.IntVar(value=4)
        self.var_auto_run = tk.BooleanVar(value=True)
        self.var_doc_mode = tk.BooleanVar(value=True)
        self.var_auto_crop = tk.BooleanVar(value=True)
        self.var_auto_invert = tk.BooleanVar(value=True)
        self.var_contrast = tk.BooleanVar(value=True)
        self.var_status = tk.StringVar(value="Klar — trykk Win+Shift+S for skjermbilde og Ctrl+V for å lime inn.")
        self.var_device_badge = tk.StringVar(value=self._format_device_text())
        self.var_domain = tk.StringVar(value="—")
        self.var_font = tk.StringVar(value="—")
        self.var_timing = tk.StringVar(value="—")
        self.var_gt_banner = tk.StringVar(value="")

        self._setup_style()
        self._build_ui()
        self._bind_shortcuts()

        # Auto-load model in background on startup if checkpoint exists
        if self.checkpoint_path.is_file():
            self.load_model_async(self.checkpoint_path)
        else:
            self.var_status.set(
                f"Fant ikke modellfil ({self.checkpoint_path}). Velg en .pt-fil eller tren modellen først."
            )

    def _format_device_text(self) -> str:
        if self.device.type == "cuda":
            return f"GPU: {torch.cuda.get_device_name(0)}"
        return "CPU"

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        available = style.theme_names()
        for preferred in ("vista", "xpnative", "clam"):
            if preferred in available:
                style.theme_use(preferred)
                break
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.configure("Action.TButton", font=("Segoe UI", 9), padding=(9, 5))
        style.configure("Header.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Subtle.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("BadgeOff.TLabel", font=("Segoe UI", 9), padding=(8, 3), background="#e9ecef", foreground="#555555")
        style.configure("BadgeOn.TLabel", font=("Segoe UI", 9, "bold"), padding=(8, 3), background="#d1fae5", foreground="#065f46")

    def _build_ui(self) -> None:
        # 1. Top Toolbar
        toolbar = ttk.Frame(self.root, padding=(12, 10, 12, 6))
        toolbar.pack(fill=tk.X)

        ttk.Button(
            toolbar,
            text="Lim inn skjermbilde (Ctrl+V)",
            style="Primary.TButton",
            command=self.paste_from_clipboard,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            toolbar,
            text="Åpne bilde (Ctrl+O)",
            style="Action.TButton",
            command=self.open_image_file,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            toolbar,
            text="Tilfeldig testbilde",
            style="Action.TButton",
            command=self.load_random_test_sample,
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.btn_run = ttk.Button(
            toolbar,
            text="Kjør OCR (F5)",
            style="Action.TButton",
            command=self.run_ocr_async,
        )
        self.btn_run.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            toolbar,
            text="Kopier resultat",
            style="Action.TButton",
            command=self.copy_result_to_clipboard,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            toolbar,
            text="Tøm",
            style="Action.TButton",
            command=self.clear_current,
        ).pack(side=tk.LEFT)

        ttk.Label(toolbar, textvariable=self.var_device_badge, style="BadgeOn.TLabel").pack(side=tk.RIGHT)

        # 2. Model & Preprocessing Options Bar
        opt_frame = ttk.LabelFrame(self.root, text="Modell og bildebehandling", padding=(10, 6))
        opt_frame.pack(fill=tk.X, padx=12, pady=(0, 8))

        row1 = ttk.Frame(opt_frame)
        row1.pack(fill=tk.X, pady=(0, 5))
        ttk.Label(row1, text="Modellfil (.pt):").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_ckpt, width=62).pack(side=tk.LEFT, padx=(6, 4), fill=tk.X, expand=True)
        ttk.Button(row1, text="Velg...", command=self.browse_checkpoint, width=8).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row1, text="Last modell", command=self._reload_selected_checkpoint, width=12).pack(side=tk.LEFT)

        row2 = ttk.Frame(opt_frame)
        row2.pack(fill=tk.X)
        ttk.Checkbutton(row2, text="Auto-kjør OCR ved Ctrl+V", variable=self.var_auto_run).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            row2,
            text="Dokumentmodus (linjer, formler, ASCII-tabell & -rute)",
            variable=self.var_doc_mode,
            command=self._on_preproc_option_changed,
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            row2,
            text="Auto-beskjær",
            variable=self.var_auto_crop,
            command=self._on_preproc_option_changed,
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            row2,
            text="Auto-inverter mørk",
            variable=self.var_auto_invert,
            command=self._on_preproc_option_changed,
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            row2,
            text="Kontrast",
            variable=self.var_contrast,
            command=self._on_preproc_option_changed,
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(row2, text="Beam-søk:").pack(side=tk.LEFT)
        ttk.Spinbox(row2, from_=1, to=6, textvariable=self.var_beam, width=4).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Label(row2, text="(1 = raskest, 4 = anbefalt)", style="Subtle.TLabel").pack(side=tk.LEFT)

        # 3. Main Workspace (Left: Image previews + OCR result | Right: Session History)
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        left_col = ttk.Frame(main_pane)
        right_col = ttk.Frame(main_pane, width=250)
        main_pane.add(left_col, weight=4)
        main_pane.add(right_col, weight=1)

        # 3a. Dual Preview Frames
        preview_row = ttk.Frame(left_col)
        preview_row.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        orig_frame = ttk.LabelFrame(preview_row, text="Originalbilde (Utklippstavle / Fil)", padding=6)
        orig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.lbl_orig = tk.Label(
            orig_frame,
            text="Ingen bilde limt inn ennå.\n\n1. Trykk Win + Shift + S i Windows for å klippe tekst eller matteformel.\n2. Klikk her eller trykk Ctrl + V for å kjøre OCR.",
            bg="#f8f9fa",
            fg="#495057",
            font=("Segoe UI", 10),
            justify=tk.CENTER,
            relief=tk.SOLID,
            bd=1,
        )
        self.lbl_orig.pack(fill=tk.BOTH, expand=True)

        self.prep_frame = ttk.LabelFrame(preview_row, text="Oppdaget layout / Modell-input", padding=6)
        self.prep_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.lbl_prep = tk.Label(
            self.prep_frame,
            text="Oppdaget dokumentlayout (linjer/formler)\neller forbehandlet 384×96 vises her.",
            bg="#f8f9fa",
            fg="#6c757d",
            font=("Segoe UI", 9),
            justify=tk.CENTER,
            relief=tk.SOLID,
            bd=1,
        )
        self.lbl_prep.pack(fill=tk.BOTH, expand=True)

        # 3b. OCR Output Panel
        out_frame = ttk.LabelFrame(
            left_col,
            text="OCR-resultat (Tekst / Gresk / LaTeX / ASCII-tabell & -rute)",
            padding=(10, 8),
        )
        out_frame.pack(fill=tk.BOTH, expand=False)

        txt_wrap = ttk.Frame(out_frame)
        txt_wrap.pack(fill=tk.X, pady=(0, 6))
        self.txt_result = tk.Text(
            txt_wrap,
            height=9,
            font=("Consolas", 11),
            wrap=tk.NONE,
            bg="#ffffff",
            fg="#111827",
            relief=tk.SOLID,
            bd=1,
            padx=8,
            pady=6,
        )
        txt_vscroll = ttk.Scrollbar(txt_wrap, orient=tk.VERTICAL, command=self.txt_result.yview)
        txt_hscroll = ttk.Scrollbar(txt_wrap, orient=tk.HORIZONTAL, command=self.txt_result.xview)
        self.txt_result.configure(yscrollcommand=txt_vscroll.set, xscrollcommand=txt_hscroll.set)
        self.txt_result.grid(row=0, column=0, sticky="nsew")
        txt_vscroll.grid(row=0, column=1, sticky="ns")
        txt_hscroll.grid(row=1, column=0, sticky="ew")
        txt_wrap.columnconfigure(0, weight=1)
        txt_wrap.rowconfigure(0, weight=1)

        # Ground-truth comparison line (visible when using Random Test Sample)
        self.lbl_gt = ttk.Label(out_frame, textvariable=self.var_gt_banner, font=("Consolas", 10))
        self.lbl_gt.pack(fill=tk.X, pady=(0, 6))

        # Predicted Metadata & Style Badges
        meta_row = ttk.Frame(out_frame)
        meta_row.pack(fill=tk.X)

        ttk.Label(meta_row, text="Domene:", style="Subtle.TLabel").pack(side=tk.LEFT)
        ttk.Label(meta_row, textvariable=self.var_domain, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Label(meta_row, text="Skrifttype:", style="Subtle.TLabel").pack(side=tk.LEFT)
        ttk.Label(meta_row, textvariable=self.var_font, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(4, 14))

        ttk.Label(meta_row, text="Stil:", style="Subtle.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.badge_bold = ttk.Label(meta_row, text="Fet", style="BadgeOff.TLabel")
        self.badge_bold.pack(side=tk.LEFT, padx=(0, 5))
        self.badge_italic = ttk.Label(meta_row, text="Kursiv", style="BadgeOff.TLabel")
        self.badge_italic.pack(side=tk.LEFT, padx=(0, 5))
        self.badge_under = ttk.Label(meta_row, text="Understrek", style="BadgeOff.TLabel")
        self.badge_under.pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(meta_row, textvariable=self.var_timing, style="Subtle.TLabel").pack(side=tk.RIGHT)

        # 3c. Right Column: Session History
        hist_frame = ttk.LabelFrame(right_col, text="Historikk (denne økten)", padding=6)
        hist_frame.pack(fill=tk.BOTH, expand=True)

        self.lst_history = tk.Listbox(
            hist_frame,
            font=("Segoe UI", 9),
            activestyle="dotbox",
            selectmode=tk.SINGLE,
            bg="#ffffff",
            relief=tk.SOLID,
            bd=1,
        )
        self.lst_history.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        hist_scroll = ttk.Scrollbar(hist_frame, orient=tk.VERTICAL, command=self.lst_history.yview)
        hist_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.lst_history.configure(yscrollcommand=hist_scroll.set)
        self.lst_history.bind("<<ListboxSelect>>", self._on_history_select)

        # 4. Status Bar
        status_bar = ttk.Frame(self.root, padding=(12, 4, 12, 8))
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(status_bar, textvariable=self.var_status, style="Subtle.TLabel").pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=140)
        self.progress.pack(side=tk.RIGHT)

    def _bind_shortcuts(self) -> None:
        self.root.bind_all("<Control-v>", lambda _e: self._handle_ctrl_v())
        self.root.bind_all("<Control-V>", lambda _e: self._handle_ctrl_v())
        self.root.bind_all("<Control-o>", lambda _e: self.open_image_file())
        self.root.bind_all("<Control-O>", lambda _e: self.open_image_file())
        self.root.bind_all("<F5>", lambda _e: self.run_ocr_async())

    def _handle_ctrl_v(self) -> Optional[str]:
        # Allow normal text paste inside checkpoint path Entry, otherwise paste clipboard image
        focused = self.root.focus_get()
        if isinstance(focused, ttk.Entry):
            return None
        self.paste_from_clipboard()
        return "break"

    def _set_busy(self, busy: bool, status_msg: Optional[str] = None) -> None:
        self.is_busy = busy
        if status_msg is not None:
            self.var_status.set(status_msg)
        if busy:
            self.progress.start(12)
            self.btn_run.configure(state=tk.DISABLED)
        else:
            self.progress.stop()
            self.btn_run.configure(state=tk.NORMAL)

    def browse_checkpoint(self) -> None:
        selected = filedialog.askopenfilename(
            title="Velg trent OCR-modell (.pt)",
            initialdir=str(self.checkpoint_path.parent if self.checkpoint_path.parent.is_dir() else PROJECT_ROOT),
            filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("Alle filer", "*.*")],
        )
        if selected:
            self.var_ckpt.set(selected)
            self.load_model_async(Path(selected))

    def _reload_selected_checkpoint(self) -> None:
        path = Path(self.var_ckpt.get().strip())
        if not path.is_file():
            messagebox.showerror("Fil ikke funnet", f"Fant ikke modellfil:\n{path}")
            return
        self.load_model_async(path)

    def load_model_async(self, path: Path) -> None:
        self._set_busy(True, f"Laster OCR-modell fra {path.name} ...")

        def worker() -> None:
            try:
                t0 = time.perf_counter()
                model, tok, norm, cfg, payload = load_checkpoint(path, device=self.device)
                with self.model_lock:
                    self.model = model
                    self.tokenizer = tok
                    self.norm_stats = norm
                    self.model_cfg = cfg
                    self.checkpoint_path = path
                dt = time.perf_counter() - t0
                ep = payload.get("epoch", "?")
                msg = (
                    f"Modell lastet ({path.name}, epoke {ep}, {len(tok)} tokens) på {dt:.2f}s — "
                    "klar for Ctrl+V skjermbilde!"
                )
                self.root.after(0, lambda: self._set_busy(False, msg))
            except Exception as exc:
                self.root.after(0, lambda err=exc: self._on_error(f"Kunne ikke laste modell: {err}"))

        threading.Thread(target=worker, daemon=True).start()

    def _set_input_image(self, img: Image.Image, source_label: str, ground_truth: Optional[str] = None) -> None:
        self.current_image = img.copy()
        self.current_source = source_label
        self.current_ground_truth = ground_truth
        self.var_gt_banner.set(f"Fasit (GT): {ground_truth}" if ground_truth else "")

        # Update original image preview immediately
        self._orig_photo = _fit_photo(self.current_image, max_w=420, max_h=240)
        self.lbl_orig.configure(image=self._orig_photo, text="")
        w, h = self.current_image.size
        self.var_status.set(f"Innlastet: {source_label} ({w} × {h} px)")

        if self.var_auto_run.get():
            self.run_ocr_async()

    def paste_from_clipboard(self) -> None:
        try:
            img = grab_windows_clipboard_image()
        except Exception as exc:
            messagebox.showerror("Utklippstavlefeil", f"Klarte ikke lese bilde fra utklippstavlen:\n{exc}")
            return

        if img is None:
            self.var_status.set(
                "Ingen bilde funnet på utklippstavlen. Bruk Win+Shift+S (eller kopier en bildefil) og prøv Ctrl+V igjen."
            )
            return

        self._set_input_image(img, source_label="Utklippstavle (Ctrl+V)", ground_truth=None)

    def open_image_file(self) -> None:
        initial = self.data_dir / "images" / "test"
        if not initial.is_dir():
            initial = PROJECT_ROOT
        selected = filedialog.askopenfilename(
            title="Velg bildefil for OCR",
            initialdir=str(initial),
            filetypes=[("Bilder", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("Alle filer", "*.*")],
        )
        if not selected:
            return
        try:
            with Image.open(selected) as im:
                img = im.copy()
            self._set_input_image(img, source_label=Path(selected).name, ground_truth=None)
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne bilde", str(exc))

    def load_random_test_sample(self) -> None:
        manifest = self.data_dir / "manifest_test.csv"
        if not manifest.is_file():
            messagebox.showinfo(
                "Ingen testmanifest funnet",
                f"Fant ikke {manifest}.\nKjør `generate` først for å opprette testdata.",
            )
            return
        if self._test_records is None:
            self._test_records = load_manifest(manifest)
        if not self._test_records:
            return
        rec = random.choice(self._test_records)
        img_path = self.data_dir / rec.image_relpath
        if not img_path.is_file():
            messagebox.showerror("Bilde mangler", f"Fant ikke {img_path}")
            return
        with Image.open(img_path) as im:
            img = im.copy()
        label = f"Test [{rec.subcategory} | {rec.font} sz{rec.size} {rec.style_label}]"
        self._set_input_image(img, source_label=label, ground_truth=rec.target_text)

    def _on_preproc_option_changed(self) -> None:
        if self.current_image is not None and self.var_auto_run.get() and not self.is_busy:
            self.run_ocr_async()

    def run_ocr_async(self) -> None:
        if self.current_image is None:
            self.var_status.set("Lim inn et bilde (Ctrl+V) eller åpne en fil først.")
            return
        if self.model is None:
            self.var_status.set("Modellen er ikke lastet ennå.")
            return
        if self.is_busy:
            return

        img_copy = self.current_image.copy()
        source = self.current_source
        gt = self.current_ground_truth
        beam = max(1, min(6, int(self.var_beam.get())))
        doc_mode = bool(self.var_doc_mode.get())
        auto_crop = bool(self.var_auto_crop.get())
        auto_invert = bool(self.var_auto_invert.get())
        contrast = bool(self.var_contrast.get())

        # Keep synthetic single-crop test images exact against their ground truth
        is_synthetic_single = gt is not None and img_copy.size == (self.model_cfg.image_width, self.model_cfg.image_height)
        if is_synthetic_single:
            doc_mode = False
            auto_crop = False
            contrast = False

        mode_label = "Dokument-OCR" if doc_mode else "Enkeltlinje-OCR"
        self._set_busy(True, f"Kjører {mode_label} (beam={beam}) ...")

        def worker() -> None:
            try:
                with self.model_lock:
                    if doc_mode:
                        res, prep_img = infer_document_image(
                            model=self.model,
                            tokenizer=self.tokenizer,
                            norm_stats=self.norm_stats,
                            model_cfg=self.model_cfg,
                            pil_image=img_copy,
                            device=self.device,
                            beam_size=beam,
                            auto_invert=auto_invert,
                            contrast_stretch=contrast,
                        )
                    else:
                        res, prep_img = infer_pil_image(
                            model=self.model,
                            tokenizer=self.tokenizer,
                            norm_stats=self.norm_stats,
                            model_cfg=self.model_cfg,
                            pil_image=img_copy,
                            device=self.device,
                            beam_size=beam,
                            auto_invert=auto_invert,
                            auto_crop=auto_crop,
                            contrast_stretch=contrast,
                        )
                entry = HistoryEntry(
                    timestamp=time.strftime("%H:%M:%S"),
                    source_label=source,
                    image=img_copy,
                    preprocessed=prep_img,
                    result=res,
                    ground_truth=gt,
                )
                self.root.after(0, lambda: self._display_result(entry, record_history=True))
            except Exception as exc:
                self.root.after(0, lambda err=exc: self._on_error(f"OCR feilet: {err}"))

        threading.Thread(target=worker, daemon=True).start()

    def _display_result(self, entry: HistoryEntry, record_history: bool) -> None:
        self._set_busy(False)
        self.current_image = entry.image
        self.current_preprocessed = entry.preprocessed
        self.current_source = entry.source_label
        self.current_ground_truth = entry.ground_truth

        self._orig_photo = _fit_photo(entry.image, max_w=460, max_h=240)
        self.lbl_orig.configure(image=self._orig_photo, text="")
        if entry.preprocessed is not None:
            self._prep_photo = _fit_photo(entry.preprocessed, max_w=460, max_h=240)
            self.lbl_prep.configure(image=self._prep_photo, text="")

        n_lines = entry.result.get("num_lines")
        n_chunks = entry.result.get("num_chunks")
        if isinstance(n_lines, int) and isinstance(n_chunks, int) and n_chunks > 1:
            self.prep_frame.configure(text=f"Oppdaget layout ({n_lines} linjer, {n_chunks} blokker — blå=tekst, grønn=matte)")
        else:
            self.prep_frame.configure(text="Modell-input (Forbehandlet 384 × 96)")

        pred_text = str(entry.result.get("text", ""))
        self.txt_result.delete("1.0", tk.END)
        self.txt_result.insert("1.0", pred_text)

        # Ground truth comparison banner if available
        if entry.ground_truth is not None:
            m = compute_sample_metrics(entry.ground_truth, pred_text)
            if m["exact_match"] >= 1.0:
                self.var_gt_banner.set(f"EXACT MATCH!  Fasit: {entry.ground_truth}")
                self.lbl_gt.configure(foreground="#065f46")
            else:
                self.var_gt_banner.set(
                    f"Fasit: {entry.ground_truth}   (CER={m['cer']*100:.1f}%, TER={m['ter']*100:.1f}%)"
                )
                self.lbl_gt.configure(foreground="#b91c1c")
        else:
            self.var_gt_banner.set("")

        # Update metadata badges
        dom = str(entry.result.get("predicted_domain", "—"))
        self.var_domain.set(DOMAIN_LABELS_NO.get(dom, dom))
        self.var_font.set(str(entry.result.get("predicted_font", "—")))
        ms = entry.result.get("inference_ms", "?")
        self.var_timing.set(f"Tid: {ms} ms")

        style_info = entry.result.get("predicted_style")
        if isinstance(style_info, dict):
            probs = style_info.get("probabilities", {})
            self._update_style_badge(self.badge_bold, "Fet", bool(style_info.get("bold")), float(probs.get("bold", 0.0)))
            self._update_style_badge(
                self.badge_italic, "Kursiv", bool(style_info.get("italic")), float(probs.get("italic", 0.0))
            )
            self._update_style_badge(
                self.badge_under, "Understrek", bool(style_info.get("underline")), float(probs.get("underline", 0.0))
            )

        if record_history:
            self.history.insert(0, entry)
            preview = pred_text.replace("\n", " ")[:28]
            self.lst_history.insert(0, f"[{entry.timestamp}] {preview or '(tomt)'}")
            self.lst_history.selection_clear(0, tk.END)
            self.lst_history.selection_set(0)

        self.var_status.set(f"Ferdig ({ms} ms) — {entry.source_label}")

    def _update_style_badge(self, widget: ttk.Label, name: str, active: bool, prob: float) -> None:
        widget.configure(
            text=f"{name} ({prob*100:.0f}%)",
            style="BadgeOn.TLabel" if active else "BadgeOff.TLabel",
        )

    def _on_history_select(self, _event: object) -> None:
        sel = self.lst_history.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.history):
            self._display_result(self.history[idx], record_history=False)

    def copy_result_to_clipboard(self) -> None:
        text = self.txt_result.get("1.0", tk.END).strip()
        if not text:
            self.var_status.set("Ingen OCR-tekst å kopiere ennå.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self.var_status.set("OCR-resultatet ble kopiert til utklippstavlen!")

    def clear_current(self) -> None:
        self.current_image = None
        self.current_preprocessed = None
        self.current_ground_truth = None
        self._orig_photo = None
        self._prep_photo = None
        self.lbl_orig.configure(
            image="",
            text="Ingen bilde limt inn ennå.\n\n1. Trykk Win + Shift + S i Windows for å klippe tekst eller matteformel.\n2. Klikk her eller trykk Ctrl + V for å kjøre OCR.",
        )
        self.lbl_prep.configure(image="", text="Forbehandlet bilde vises her\nnår OCR kjøres.")
        self.txt_result.delete("1.0", tk.END)
        self.var_gt_banner.set("")
        self.var_domain.set("—")
        self.var_font.set("—")
        self.var_timing.set("—")
        for widget, name in ((self.badge_bold, "Fet"), (self.badge_italic, "Kursiv"), (self.badge_under, "Understrek")):
            widget.configure(text=name, style="BadgeOff.TLabel")
        self.var_status.set("Tømt — klar for nytt skjermbilde (Ctrl+V).")

    def _on_error(self, message: str) -> None:
        self._set_busy(False, message)
        messagebox.showerror("Feil", message)


def launch_gui(checkpoint_path: Path | None = None, data_dir: Path | None = None) -> None:
    """Start the Tkinter Windows Clipboard OCR Test GUI."""
    root = tk.Tk()
    OCRTestGUI(root, checkpoint_path=checkpoint_path, data_dir=data_dir)
    root.mainloop()
