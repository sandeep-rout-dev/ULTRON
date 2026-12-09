"""ULTRON's desktop window.

  python scripts/app.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402, F401  (before Qt: on Windows its DLLs may otherwise fail to load)
from PySide6.QtWidgets import QApplication  # noqa: E402

from ultron.interface.theme import STYLE  # noqa: E402
from ultron.interface.window import Window  # noqa: E402
from ultron.paths import CHAT_MODEL, MEMORY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CHAT_MODEL))
    ap.add_argument("--memory", default=str(MEMORY), help="memory file")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Window(Path(args.checkpoint), Path(args.memory))
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
