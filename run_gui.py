"""Quick launcher for the Windows Tkinter Clipboard OCR Test GUI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ocr_strata.gui import launch_gui  # noqa: E402


if __name__ == "__main__":
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "checkpoints" / "best_model.pt")
    launch_gui(checkpoint_path=ckpt, data_dir=ROOT / "data")
