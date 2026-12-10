"""
WaferAI Model Loading Module (`backend/model.py`).
Provides direct access to the trained WM-811K 1-channel ResNet18 architecture
and singleton checkpoint manager.
"""
from pathlib import Path

from app.core.config import ATTACHED_CHECKPOINT_PATH, CLASS_NAMES
from app.models.classifier import (
    WaferClassifierManager,
    build_wm811k_resnet18 as WaferResNet18,
    classifier_manager,
)

WM811K_CLASSES = list(CLASS_NAMES)
DEFAULT_MODEL_PATH = ATTACHED_CHECKPOINT_PATH


def load_wafer_model(checkpoint_path: Path = DEFAULT_MODEL_PATH) -> WaferClassifierManager:
    """Loads the attached PyTorch wafer checkpoint into evaluation mode once."""
    classifier_manager.checkpoint_path = checkpoint_path
    classifier_manager.load_checkpoint()
    return classifier_manager


def get_classifier_manager() -> WaferClassifierManager:
    return classifier_manager


__all__ = [
    "WaferResNet18",
    "WaferClassifierManager",
    "WM811K_CLASSES",
    "DEFAULT_MODEL_PATH",
    "load_wafer_model",
    "get_classifier_manager",
]
