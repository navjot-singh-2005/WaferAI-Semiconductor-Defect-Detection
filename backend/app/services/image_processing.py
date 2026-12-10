from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from app.core.config import OUTPUTS_DIR


def save_inspection_visuals(
    inspection_id: str,
    original_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    heatmap_rgba: np.ndarray,
) -> Tuple[str, str, str]:
    """
    Saves original wafer image, standalone Grad-CAM RGBA heatmap, and blended overlay PNGs
    under backend/outputs/ and returns their relative URL paths.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    orig_name = f"{inspection_id}_original.png"
    heatmap_name = f"{inspection_id}_heatmap.png"
    overlay_name = f"{inspection_id}_gradcam.png"

    Image.fromarray(original_rgb, mode="RGB").save(OUTPUTS_DIR / orig_name, format="PNG")
    Image.fromarray(heatmap_rgba, mode="RGBA").save(OUTPUTS_DIR / heatmap_name, format="PNG")
    Image.fromarray(overlay_rgb, mode="RGB").save(OUTPUTS_DIR / overlay_name, format="PNG")

    return (
        f"/outputs/{orig_name}",
        f"/outputs/{heatmap_name}",
        f"/outputs/{overlay_name}",
    )


def delete_inspection_visuals(inspection_id: str) -> None:
    for suffix in (
        "_original.png",
        "_heatmap.png",
        "_gradcam.png",
        "_anomaly_heatmap.png",
        "_anomaly_overlay.png",
    ):
        target: Path = OUTPUTS_DIR / f"{inspection_id}{suffix}"
        if target.exists():
            target.unlink(missing_ok=True)
