"""
WaferAI PatchCore Anomaly Detector Module (`backend/patchcore_detector.py`).
Loads the trained Anomalib PatchCore checkpoint (`patchcore_trained.pt`), restores the
1,000 x 1,536 coreset memory bank and Wide ResNet50-2 backbone weights once at startup,
preprocesses grayscale/RGB wafer images, computes anomaly scores and pixel anomaly maps,
and generates visual heatmaps + defect localization overlays on GPU or CPU.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sqlalchemy.orm import Session

from app.core.config import ANOMALY_CHECKPOINT_PATH, DEFAULT_ANOMALY_THRESHOLD
from app.models.anomaly import PatchCoreAnomalyManager, anomaly_manager
from app.services.inference import run_anomaly_inference
from app.services.localization import localize_suspicious_regions
from app.services.preprocessing import preprocess_for_anomalib_bytes


class PatchCoreDetector:
    """High-level wrapper over the singleton Anomalib PatchCore manager."""

    def __init__(self, manager: PatchCoreAnomalyManager = anomaly_manager) -> None:
        self.manager = manager

    @property
    def is_loaded(self) -> bool:
        return self.manager.is_loaded

    @property
    def device(self) -> torch.device:
        return self.manager.device

    @property
    def memory_bank_shape(self) -> Optional[Tuple[int, ...]]:
        if self.manager.memory_bank is None:
            return None
        return tuple(self.manager.memory_bank.shape)

    def load(self, checkpoint_path: Optional[Path] = None) -> bool:
        """Loads the trained PatchCore checkpoint and verifies [N, 1536] memory bank."""
        ok = self.manager.load_checkpoint(path_override=checkpoint_path)
        if ok and self.manager.backend_kind == "anomalib" and self.manager.memory_bank is not None:
            mb = self.manager.memory_bank
            if mb.ndim != 2 or mb.shape[1] != 1536:
                raise RuntimeError(
                    f"Unexpected PatchCore memory bank shape {tuple(mb.shape)}; expected (*, 1536)."
                )
        return ok

    def extract_features(self, image_tensor_0_1: torch.Tensor) -> torch.Tensor:
        """Runs Anomalib preprocessor + layer2/layer3 WideResNet50-2 feature extraction."""
        if not self.manager.is_loaded or self.manager.anomalib_module is None:
            raise RuntimeError(self.manager.status_message)
        module = self.manager.anomalib_module
        core = module.model
        tensor = image_tensor_0_1.to(self.manager.device)
        with torch.inference_mode():
            pre = module.pre_processor(tensor) if module.pre_processor else tensor
            feats = core.feature_extractor(pre)
            pooled = {k: core.feature_pooler(v) for k, v in feats.items()}
            emb = core.generate_embedding(pooled)
            return core.reshape_embedding(emb)

    def predict_bytes(
        self,
        raw_bytes: bytes,
        threshold_override: Optional[float] = DEFAULT_ANOMALY_THRESHOLD,
    ) -> Tuple[Dict[str, Any], List[Dict[str, object]], np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs standalone PatchCore inference on image bytes without touching database state.
        Returns (prediction_dict, regions_list, original_rgb, overlay_rgb, heatmap_rgba).
        """
        tensor, original_rgb, width, height = preprocess_for_anomalib_bytes(raw_bytes)
        pred = self.manager.predict(
            image_tensor_0_1=tensor,
            original_width=width,
            original_height=height,
            threshold_override=threshold_override,
        )
        active_thr = pred["threshold"]
        pmap = pred["pixel_anomaly_map"]
        if active_thr is not None and 0.0 < float(active_thr) <= 1.0:
            contour_thr = max(0.45, min(0.85, float(active_thr)))
        else:
            p90 = float(np.percentile(pmap, 90)) if getattr(pmap, "size", 0) > 0 else 0.78
            contour_thr = max(0.74, min(0.90, p90))
        regions, overlay_rgb, heatmap_rgba = localize_suspicious_regions(
            pixel_anomaly_map=pmap,
            original_rgb=original_rgb,
            pixel_threshold=contour_thr,
        )
        return pred, regions, original_rgb, overlay_rgb, heatmap_rgba

    def predict_and_persist(
        self,
        db: Session,
        raw_bytes: bytes,
        filename: str,
        wafer_id: str = "WFR-300-0001A",
        lot_id: str = "LOT-DEFAULT",
        fab_line: str = "FAB-01 / Bay C",
        process_step: str = "ETCH-POLY-04",
        notes: Optional[str] = None,
        anomaly_threshold: Optional[float] = DEFAULT_ANOMALY_THRESHOLD,
    ):
        """Runs full PatchCore inference, generates PNG artifacts, and stores SQLite record."""
        return run_anomaly_inference(
            db=db,
            raw_bytes=raw_bytes,
            filename=filename,
            wafer_id=wafer_id,
            lot_id=lot_id,
            fab_line=fab_line,
            process_step=process_step,
            notes=notes,
            anomaly_threshold=anomaly_threshold,
        )


patchcore_detector = PatchCoreDetector(anomaly_manager)


def load_patchcore_detector(checkpoint_path: Path = ANOMALY_CHECKPOINT_PATH) -> PatchCoreDetector:
    patchcore_detector.load(checkpoint_path=checkpoint_path)
    return patchcore_detector


def get_patchcore_detector() -> PatchCoreDetector:
    return patchcore_detector


__all__ = [
    "PatchCoreDetector",
    "PatchCoreAnomalyManager",
    "patchcore_detector",
    "anomaly_manager",
    "load_patchcore_detector",
    "get_patchcore_detector",
]
