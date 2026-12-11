"""Hugging Face / ASGI compatibility entrypoint for the WaferAI backend."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Make this module also act as the backend `app` package for ASGI discovery.
_root_module = sys.modules[__name__]
_root_module.__path__ = [str(BACKEND_DIR / "app")]
_root_module.__package__ = "app"

from app.main import app

__all__ = ["app"]
