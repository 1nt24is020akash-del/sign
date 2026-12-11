"""Backend package initialization with Windows virtualenv DLL directory support."""

import os
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    for candidate in (
        os.path.join(sys.prefix, "Scripts"),
        sys.prefix,
        sys.base_prefix,
    ):
        if os.path.isdir(candidate):
            os.add_dll_directory(candidate)
