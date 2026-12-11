import os
from pathlib import Path
from typing import List, Optional

BACKEND_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BACKEND_DIR / "app"
MODELS_DIR = BACKEND_DIR / "models"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
TRAINING_DIR = BACKEND_DIR / "training"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Primary attached trained WM-811K classifier checkpoint (preserved via env override)
_ENV_CLS_CKPT = os.getenv("WAFERAI_CLASSIFIER_CHECKPOINT")
ATTACHED_CHECKPOINT_PATH = (
    Path(_ENV_CLS_CKPT) if _ENV_CLS_CKPT else MODELS_DIR / "best_wafer_model.pth"
)
FALLBACK_CHECKPOINT_PATH = ARTIFACTS_DIR / "best_model.pt"
CHECKPOINT_PATH = (
    ATTACHED_CHECKPOINT_PATH if ATTACHED_CHECKPOINT_PATH.exists() else FALLBACK_CHECKPOINT_PATH
)

METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
TRAINING_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"

# Official Anomalib PatchCore (Wide ResNet50-2) configuration matching Kaggle training setup
PATCHCORE_BACKBONE = "wide_resnet50_2"
PATCHCORE_LAYERS = ("layer2", "layer3")
PATCHCORE_CORESET_RATIO = 0.1
PATCHCORE_NUM_NEIGHBORS = 9
PATCHCORE_DEFAULT_IMAGE_SIZE = (512, 512)
PATCHCORE_LEGACY_META_SIZE = (256, 256)

PATCHCORE_CHECKPOINT_CANDIDATES = (
    MODELS_DIR / "patchcore_trained.pt",
    BACKEND_DIR.parent / "models" / "patchcore_trained.pt",
    MODELS_DIR / "patchcore_wide_resnet50_2.ckpt",
    MODELS_DIR / "patchcore.ckpt",
    MODELS_DIR / "best_patchcore_model.ckpt",
    MODELS_DIR / "model.ckpt",
    MODELS_DIR / "patchcore_wide_resnet50_2.pt",
    MODELS_DIR / "patchcore_model.pt",
    MODELS_DIR / "patchcore.pt",
    MODELS_DIR / "patchcore.pth",
    ARTIFACTS_DIR / "patchcore_trained.pt",
    ARTIFACTS_DIR / "patchcore_wide_resnet50_2.ckpt",
    ARTIFACTS_DIR / "patchcore.ckpt",
    ARTIFACTS_DIR / "patchcore_model.pt",
    ARTIFACTS_DIR / "patchcore_memory_bank.pt",
)


def resolve_patchcore_checkpoint() -> Path:
    """
    Resolves the trained PatchCore checkpoint without exposing host directories.
    Priority: WAFERAI_PATCHCORE_CHECKPOINT env var -> patchcore_trained.pt ->
    known Anomalib filenames -> first *.ckpt in backend/models or backend/artifacts -> default target path.
    """
    env_ckpt = os.getenv("WAFERAI_PATCHCORE_CHECKPOINT")
    if env_ckpt:
        return Path(env_ckpt)

    for candidate in PATCHCORE_CHECKPOINT_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate

    for folder in (MODELS_DIR, ARTIFACTS_DIR):
        ckpts = sorted(folder.glob("*.ckpt"))
        if ckpts:
            return ckpts[0]

    return MODELS_DIR / "patchcore_trained.pt"


def safe_artifact_label(path: Optional[Path]) -> str:
    """Returns only the checkpoint filename so internal host paths are never exposed."""
    if path is None:
        return "unconfigured"
    return path.name


ANOMALY_CHECKPOINT_PATH = resolve_patchcore_checkpoint()
ANOMALY_CALIBRATION_PATH = ARTIFACTS_DIR / "anomaly_calibration.json"
ANOMALY_METRICS_PATH = ARTIFACTS_DIR / "anomaly_metrics.json"
ANOMALY_INFO_PATH = ARTIFACTS_DIR / "anomaly_training_info.json"

DATABASE_URL = os.getenv(
    "WAFERAI_DATABASE_URL",
    f"sqlite:///{(ARTIFACTS_DIR / 'waferai.db').as_posix()}",
)

# Exact class ordering verified from training notebook (__notebook_source__.ipynb)
CLASS_NAMES: List[str] = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-Full",
    "Random",
    "Scratch",
    "None",
]

CLASS_SEVERITY_MAP = {
    "Center": "High",
    "Donut": "High",
    "Edge-Loc": "Medium",
    "Edge-Ring": "Critical",
    "Loc": "Medium",
    "Near-Full": "Critical",
    "Random": "Low",
    "Scratch": "High",
    "None": "Low",
    "Normal": "Low",
}

INPUT_IMAGE_SIZE = 64
INPUT_IMAGE_CHANNELS = 1
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/x-png",
    "image/jpeg",
    "image/jpg",
    "image/pjpeg",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
    "image/tiff",
    "image/x-tiff",
    "application/octet-stream",
}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "MPO", "WEBP", "BMP", "TIFF"}
DEFAULT_CONFIDENCE_THRESHOLD = 0.85
# Calibration threshold comes from the PatchCore checkpoint when available;
# only used if user explicitly requests a normalized override.
DEFAULT_ANOMALY_THRESHOLD: Optional[float] = None

_ENV_CORS = os.getenv("WAFERAI_CORS_ORIGINS")
CORS_ORIGINS = (
    [origin.strip() for origin in _ENV_CORS.split(",") if origin.strip()]
    if _ENV_CORS
    else ["*"]
)
