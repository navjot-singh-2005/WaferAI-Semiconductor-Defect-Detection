"""
WaferAI Backend Entrypoint (`backend/main.py`).
Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 7860
"""
from app.main import app

__all__ = ["app"]
