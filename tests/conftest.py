"""Pytest configuration ensuring backend package and Windows DLL paths resolve cleanly."""

import os
import sys
from pathlib import Path

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    for candidate in (
        os.path.join(sys.prefix, "Scripts"),
        sys.prefix,
        sys.base_prefix,
    ):
        if os.path.isdir(candidate):
            os.add_dll_directory(candidate)

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
