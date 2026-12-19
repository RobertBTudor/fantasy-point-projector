"""Put src/ on the import path so the scripts run without relying on the editable install.

(macOS can hide the venv's .pth file, which makes `pip install -e .` silently stop working.)
"""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
