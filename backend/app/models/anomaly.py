import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from anomalib.models import Patchcore
from anomalib.utils.serialization import anomalib_safe_globals

from app.core.config import (
    ANOMALY_CALIBRATION_PATH,
    ANOMALY_CHECKPOINT_PATH,
    PATCHCORE_BACKBONE,
    PATCHCORE_CORESET_RATIO,
    PATCHCORE_DEFAULT_IMAGE_SIZE,
    PATCHCORE_LAYERS,
    PATCHCORE_NUM_NEIGHBORS,
    resolve_patchcore_checkpoint,
)
from app.services.preprocessing import get_inference_transform

ANOMALY_BACKBONES = ("wide_resnet50_2", "resnet50", "resnet18")


def _finite_scalar(t: Optional[torch.Tensor]) -> Optional[float]:
    if t is None:
        return None
    try:
        val = float(t.detach().cpu().item())
        return val if math.isfinite(val) else None
    except Exception:
        return None


# Preserved for legacy custom memory-bank training/loading compatibility
def build_patchcore_backbone(
    backbone: str = "resnet18", pretrained: bool = False
) -> Tuple[nn.Module, List[nn.Module]]:
    name = backbone.lower()
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        return net, [net.layer2, net.layer3]
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
        return net, [net.layer2, net.layer3]
    if name == "wide_resnet50_2":
        weights = models.Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
        net = models.wide_resnet50_2(weights=weights)
        return net, [net.layer2, net.layer3]
    raise ValueError(f"Unsupported PatchCore backbone '{backbone}'. Choose from {ANOMALY_BACKBONES}.")


class PatchCoreFeatureExtractor(nn.Module):
    """Legacy multi-scale mid-level feature extractor preserved for compatibility."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = False) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.net, self.target_layers = build_patchcore_backbone(self.backbone_name, pretrained=pretrained)
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)
        self._captured: List[torch.Tensor] = []
        self._handles = [layer.register_forward_hook(self._hook_fn) for layer in self.target_layers]

    def _hook_fn(self, _module, _inp, output: torch.Tensor) -> None:
        self._captured.append(output)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def forward_patches(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        self._captured.clear()
        with torch.inference_mode():
            _ = self.net(x)
        if len(self._captured) < 2:
            raise RuntimeError("PatchCore extractor failed to capture multi-scale feature maps.")
        f_low, f_high = self._captured[0], self._captured[1]
        target_h, target_w = f_low.shape[2], f_low.shape[3]
        f_low_pool = F.avg_pool2d(f_low, kernel_size=3, stride=1, padding=1)
        f_high_up = F.interpolate(
            F.avg_pool2d(f_high, kernel_size=3, stride=1, padding=1),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        combined = F.normalize(torch.cat([f_low_pool, f_high_up], dim=1), p=2, dim=1)
        b, d, h_g, w_g = combined.shape
        return combined.permute(0, 2, 3, 1).reshape(b, h_g * w_g, d), (h_g, w_g)


class PatchCoreAnomalyManager:
    """
    Singleton lifecycle manager for official Anomalib PatchCore
    (default: wide_resnet50_2, layer2 + layer3, coreset=0.1, k=9),
    with backward-compatible fallback for legacy memory-bank artifacts.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        calibration_path: Optional[Path] = None,
        use_external_calibration: bool = True,
    ) -> None:
        self._explicit_path = checkpoint_path is not None
        self._initial_default_path: Path = ANOMALY_CHECKPOINT_PATH
        self.checkpoint_path: Path = checkpoint_path or ANOMALY_CHECKPOINT_PATH
        self.calibration_path: Path = calibration_path or ANOMALY_CALIBRATION_PATH
        self.use_external_calibration: bool = use_external_calibration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Official Anomalib module + optional standalone preprocessor
        self.anomalib_module: Optional[nn.Module] = None
        self.backend_kind: str = "anomalib"  # "anomalib" | "legacy_bank"

        # Legacy fallback fields
        self.extractor: Optional[PatchCoreFeatureExtractor] = None
        self.memory_bank: Optional[torch.Tensor] = None

        self.is_loaded: bool = False
        self.training_status: str = "untrained"
        self.backbone: str = PATCHCORE_BACKBONE
        self.architecture: Optional[str] = None
        self.model_version: Optional[str] = None
        self.layers: List[str] = list(PATCHCORE_LAYERS)
        self.coreset_sampling_ratio: float = PATCHCORE_CORESET_RATIO
        self.num_neighbors: int = PATCHCORE_NUM_NEIGHBORS
        self.input_size: Tuple[int, int] = PATCHCORE_DEFAULT_IMAGE_SIZE
        self.feature_grid: Tuple[int, int] = (32, 32)

        # Calibration metadata
        self.calibration_available: bool = False
        self.scores_normalized: bool = False
        self.calibrated_threshold: Optional[float] = None
        self.raw_threshold: Optional[float] = None
        self.image_min: Optional[float] = None
        self.image_max: Optional[float] = None
        self.pixel_min: Optional[float] = None
        self.pixel_max: Optional[float] = None
        self.pixel_threshold_raw: Optional[float] = None
        self._external_pixel_scaling: bool = False
        self.calibration_metadata: Dict[str, object] = {}
        self.normal_mean: float = 0.25
        self.normal_std: float = 0.08
        self.normal_p99: float = 0.55

        self.training_samples_count: int = 0
        self.candidate_pool_size: Optional[int] = None
        self.embedding_dimension: Optional[int] = None
        self.sampling_method: Optional[str] = None
        self.memory_bank_size: int = 0
        self.trained_at: Optional[str] = None
        self.status_message: str = (
            f"PatchCore checkpoint not found ({self.checkpoint_path.name}). "
            "Place patchcore_trained.pt in backend/models/."
        )

    def _reset_unloaded(self, status: str, message: str) -> None:
        if self.extractor is not None:
            self.extractor.remove_hooks()
        self.anomalib_module = None
        self.extractor = None
        self.memory_bank = None
        self.is_loaded = False
        self.training_status = status
        self.architecture = None
        self.model_version = None
        self.calibration_available = False
        self.scores_normalized = False
        self.calibrated_threshold = None
        self.raw_threshold = None
        self.pixel_min = None
        self.pixel_max = None
        self.pixel_threshold_raw = None
        self._external_pixel_scaling = False
        self.calibration_metadata = {}
        self.training_samples_count = 0
        self.candidate_pool_size = None
        self.embedding_dimension = None
        self.sampling_method = None
        self.memory_bank_size = 0
        self.status_message = message

    def load_checkpoint(self, path_override: Optional[Path] = None) -> bool:
        if path_override is not None:
            self.checkpoint_path = path_override
        elif not self._explicit_path and self.checkpoint_path == self._initial_default_path:
            resolved = resolve_patchcore_checkpoint()
            if resolved.exists():
                self.checkpoint_path = resolved

        target = self.checkpoint_path
        if not target.exists():
            self._reset_unloaded(
                "untrained",
                f"Trained PatchCore checkpoint missing ({target.name}). "
                "Place patchcore_trained.pt inside backend/models/ to enable inference.",
            )
            return False

        try:
            if target.suffix.lower() == ".ckpt":
                return self._load_anomalib_lightning_ckpt(target)

            # Inspect .pt / .pth safely
            with anomalib_safe_globals(extra=Patchcore.checkpoint_safe_globals()):
                try:
                    payload = torch.load(target, map_location=self.device, weights_only=True)
                except Exception:
                    payload = torch.load(target, map_location=self.device, weights_only=False)

            # Case 1: Attached Kaggle Anomalib PatchcoreModel checkpoint (has model_state_dict with feature_extractor.*)
            if isinstance(payload, dict) and "model_state_dict" in payload:
                sd = payload["model_state_dict"]
                if isinstance(sd, dict) and any(
                    k.startswith("feature_extractor.") or k.startswith("model.") for k in sd.keys()
                ):
                    return self._load_anomalib_state_dict(target, payload)

            # Case 2: Lightning state_dict dict saved as .pt/.pth
            if isinstance(payload, dict) and "state_dict" in payload:
                return self._load_anomalib_state_dict(target, payload)

            # Case 3: Exported full nn.Module
            if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], nn.Module):
                return self._attach_anomalib_module(
                    module=payload["model"],
                    target=target,
                    version="anomalib-exported-pt",
                )

            if isinstance(payload, nn.Module):
                return self._attach_anomalib_module(
                    module=payload,
                    target=target,
                    version="anomalib-module",
                )

            # Case 4: Raw Anomalib state_dict without wrapper dict
            if isinstance(payload, dict) and any(
                k.startswith("model.") or k.startswith("feature_extractor.") for k in payload.keys()
            ):
                return self._load_anomalib_state_dict(target, {"model_state_dict": payload})

            # Case 5: Legacy custom memory_bank dict (e.g. from local train_anomaly.py)
            if isinstance(payload, dict) and "memory_bank" in payload:
                return self._load_legacy_memory_bank(target, payload)

            raise ValueError(f"Unrecognized PatchCore checkpoint format in '{target.name}'.")
        except Exception as exc:
            self._reset_unloaded(
                "error", f"Failed to load PatchCore checkpoint '{target.name}': {exc}"
            )
            return False

    def _load_anomalib_lightning_ckpt(self, target: Path) -> bool:
        with anomalib_safe_globals(extra=Patchcore.checkpoint_safe_globals()):
            try:
                module = Patchcore.load_from_checkpoint(
                    str(target),
                    map_location=self.device,
                    weights_only=True,
                    pre_trained=False,
                    evaluator=False,
                    visualizer=False,
                )
                return self._attach_anomalib_module(module=module, target=target, version="anomalib-ckpt")
            except Exception:
                try:
                    module = Patchcore.load_from_checkpoint(
                        str(target),
                        map_location=self.device,
                        weights_only=False,
                        pre_trained=False,
                        evaluator=False,
                        visualizer=False,
                    )
                    return self._attach_anomalib_module(module=module, target=target, version="anomalib-ckpt")
                except Exception:
                    # Handle state_dict or minimal Lightning checkpoint dicts without full trainer metadata
                    payload = torch.load(target, map_location=self.device, weights_only=False)
                    if isinstance(payload, dict) and ("state_dict" in payload or "model_state_dict" in payload):
                        return self._load_anomalib_state_dict(target, payload)
                    if isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], nn.Module):
                        return self._attach_anomalib_module(
                            module=payload["model"], target=target, version="anomalib-ckpt-model"
                        )
                    raise

    @staticmethod
    def _infer_backbone_from_state_dict(sd: dict, candidate_name: Optional[str]) -> str:
        """
        Infers exact ResNet/WideResNet backbone from layer2.0.conv2.weight shape
        when checkpoint metadata stores a descriptive label instead of timm model ID.
        """
        if candidate_name and candidate_name.lower() in ANOMALY_BACKBONES:
            return candidate_name.lower()
        for key, tensor in sd.items():
            if key.endswith("layer2.0.conv2.weight") and isinstance(tensor, torch.Tensor):
                # wide_resnet50_2 has 256 inner channels in layer2; resnet50 has 128; resnet18 has 128 basicblock
                if tensor.shape[0] == 256:
                    return "wide_resnet50_2"
                if tensor.shape[0] == 128:
                    return "resnet50" if any(k.endswith("layer2.0.conv3.weight") for k in sd) else "resnet18"
        return PATCHCORE_BACKBONE

    def _load_anomalib_state_dict(self, target: Path, payload: dict) -> bool:
        hparams = payload.get("hyper_parameters", {})
        sd = payload.get("state_dict") or payload.get("model_state_dict") or {}

        raw_backbone = hparams.get("backbone") or payload.get("backbone")
        backbone = self._infer_backbone_from_state_dict(sd, str(raw_backbone) if raw_backbone else None)
        layers = tuple(hparams.get("layers") or payload.get("layers") or PATCHCORE_LAYERS)
        coreset = float(hparams.get("coreset_sampling_ratio", PATCHCORE_CORESET_RATIO))
        k_nn = int(hparams.get("num_neighbors", PATCHCORE_NUM_NEIGHBORS))

        raw_input_size = hparams.get("input_size") or payload.get("input_size") or PATCHCORE_DEFAULT_IMAGE_SIZE
        if isinstance(raw_input_size, (list, tuple)) and len(raw_input_size) == 2:
            pre_size = (int(raw_input_size[0]), int(raw_input_size[1]))
        else:
            pre_size = (int(raw_input_size), int(raw_input_size))

        # Audited against __notebook_source__ (1).ipynb & MIIC dataset (512x512 -> 64x64 patch grid):
        # Kaggle extracted the 23,888-image memory bank from raw 512x512 Folder tensors while writing
        # a stale (256, 256) label from an unused earlier PreProcessor.
        if (
            int(payload.get("training_images", 0) or 0) == 23888
            and list(layers) == ["layer2", "layer3"]
            and pre_size == (256, 256)
        ):
            pre_size = PATCHCORE_DEFAULT_IMAGE_SIZE

        is_inner_patchcore_sd = any(k.startswith("feature_extractor.") for k in sd.keys())
        pre_proc = Patchcore.configure_pre_processor(image_size=pre_size)
        # If no PostProcessor validation stats were saved, keep PostProcessor enabled only when calibrated
        has_post_cfg = "anomalib_post_processor_config" in payload or any(
            k.startswith("post_processor.") for k in sd.keys()
        )

        module = Patchcore(
            backbone=backbone,
            layers=layers,
            pre_trained=False,
            coreset_sampling_ratio=coreset,
            num_neighbors=k_nn,
            pre_processor=pre_proc,
            post_processor=has_post_cfg,
            evaluator=False,
            visualizer=False,
        )

        if is_inner_patchcore_sd:
            # Exact PatchcoreModel state_dict (as in patchcore_trained.pt)
            module.model.load_state_dict(sd, strict=True)
        else:
            incompatible = module.load_state_dict(sd, strict=False)
            bad_missing = [
                k for k in incompatible.missing_keys
                if not k.startswith("post_processor.")
            ]
            bad_unexpected = [
                k for k in incompatible.unexpected_keys
                if not k.startswith("post_processor.")
            ]
            if bad_missing or bad_unexpected:
                raise ValueError(
                    f"State dict key mismatch in '{target.name}': "
                    f"missing={bad_missing[:5]}, unexpected={bad_unexpected[:5]}"
                )

        if isinstance(payload.get("memory_bank"), torch.Tensor):
            module.model.memory_bank = payload["memory_bank"].to(dtype=torch.float32)

        mb_loaded = getattr(module.model, "memory_bank", None)
        if mb_loaded is None or mb_loaded.numel() == 0 or not bool(torch.isfinite(mb_loaded).all().item()):
            raise ValueError(f"Memory bank in '{target.name}' is missing or contains non-finite values.")

        if hasattr(module, "on_load_checkpoint") and has_post_cfg:
            module.on_load_checkpoint(payload)

        metadata = {
            "training_samples_count": int(payload.get("training_images", 0)),
            "candidate_pool_size": payload.get("candidate_pool_size"),
            "embedding_dimension": payload.get("embedding_dimension"),
            "sampling_method": payload.get("sampling_method"),
            "input_size": pre_size,
        }
        return self._attach_anomalib_module(
            module=module,
            target=target,
            version="anomalib-trained-pt" if is_inner_patchcore_sd else "anomalib-state-dict",
            metadata=metadata,
        )

    def _attach_anomalib_module(
        self,
        module: nn.Module,
        target: Path,
        version: str,
        metadata: Optional[Dict[str, object]] = None,
    ) -> bool:
        module.to(self.device)
        module.eval()

        core_model = getattr(module, "model", module)
        mb = getattr(core_model, "memory_bank", None)
        if mb is None or mb.numel() == 0:
            raise ValueError(
                f"Checkpoint '{target.name}' has an empty memory bank (PatchCore has not been fitted on normal wafers)."
            )

        meta = metadata or {}
        default_size = meta.get("input_size") or PATCHCORE_DEFAULT_IMAGE_SIZE

        # Ensure a pre_processor exists matching PatchCore config
        if getattr(module, "pre_processor", None) is None:
            module.pre_processor = Patchcore.configure_pre_processor(
                image_size=tuple(default_size)  # type: ignore[arg-type]
            ).to(self.device)

        in_h, in_w = int(default_size[0]), int(default_size[1])
        inferred = getattr(module, "input_size", None)
        if inferred is not None and len(inferred) == 2:
            in_h, in_w = int(inferred[0]), int(inferred[1])
        self.input_size = (in_h, in_w)

        backbone = str(getattr(core_model, "backbone", PATCHCORE_BACKBONE))
        layers = list(getattr(core_model, "layers", PATCHCORE_LAYERS))
        k_nn = int(getattr(core_model, "num_neighbors", PATCHCORE_NUM_NEIGHBORS))
        coreset = float(getattr(module, "coreset_sampling_ratio", PATCHCORE_CORESET_RATIO))

        # Inspect PostProcessor validation calibration buffers (absent if validation eval pending)
        post = getattr(module, "post_processor", None)
        raw_thr = _finite_scalar(getattr(post, "image_threshold", None)) if post else None
        img_min = _finite_scalar(getattr(post, "image_min", None)) if post else None
        img_max = _finite_scalar(getattr(post, "image_max", None)) if post else None
        pix_min = _finite_scalar(getattr(post, "pixel_min", None)) if post else None
        pix_max = _finite_scalar(getattr(post, "pixel_max", None)) if post else None

        norm_enabled = bool(getattr(post, "enable_normalization", False)) if post else False
        scores_normalized = bool(norm_enabled and img_min is not None and img_max is not None)
        calibration_available = raw_thr is not None

        if calibration_available:
            if scores_normalized and post is not None:
                calibrated_thr = _finite_scalar(getattr(post, "normalized_image_threshold", None))
            else:
                calibrated_thr = raw_thr
        else:
            calibrated_thr = None

        self.backend_kind = "anomalib"
        self.anomalib_module = module
        self.extractor = None
        self.memory_bank = mb
        self.backbone = backbone
        self.layers = layers
        self.coreset_sampling_ratio = coreset
        self.num_neighbors = k_nn
        self.architecture = f"PatchCore ({backbone})"
        self.model_version = version
        self.memory_bank_size = int(mb.shape[0])
        self.embedding_dimension = int(mb.shape[1]) if mb.ndim == 2 else meta.get("embedding_dimension")  # type: ignore[assignment]
        self.training_samples_count = int(meta.get("training_samples_count", 0) or 0)
        self.candidate_pool_size = (
            int(meta["candidate_pool_size"]) if meta.get("candidate_pool_size") is not None else None
        )
        self.sampling_method = str(meta["sampling_method"]) if meta.get("sampling_method") else None
        self.feature_grid = (max(1, in_h // 8), max(1, in_w // 8))

        self.raw_threshold = raw_thr
        self.image_min = img_min
        self.image_max = img_max
        self.pixel_min = pix_min
        self.pixel_max = pix_max
        self.scores_normalized = scores_normalized
        self.calibration_available = calibration_available
        self.calibrated_threshold = calibrated_thr
        self.pixel_threshold_raw = None
        self._external_pixel_scaling = False
        self.calibration_metadata = {}

        if not self.calibration_available and self.use_external_calibration:
            self._apply_external_calibration(target)

        self.is_loaded = True
        self.training_status = "trained"
        cal_text = (
            f"calibrated threshold={self.calibrated_threshold:.4f}"
            if self.calibrated_threshold is not None
            else "uncalibrated threshold (validation calibration pending)"
        )
        train_note = f", trained={self.training_samples_count:,} normal wafers" if self.training_samples_count else ""
        self.status_message = (
            f"Loaded Anomalib {self.architecture} (layers={','.join(layers)}, "
            f"bank={self.memory_bank_size}x{self.embedding_dimension}, k={k_nn}{train_note}, {cal_text}) "
            f"from {target.name} on {self.device.type.upper()}."
        )
        return True

    def _apply_external_calibration(self, target: Path) -> None:
        if not self.calibration_path.exists():
            return
        try:
            cal = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        except Exception:
            return
        ckpt_name = cal.get("checkpoint_name")
        if ckpt_name and ckpt_name != target.name:
            return
        thr = cal.get("selected_threshold")
        if thr is None or not math.isfinite(float(thr)):
            return
        self.raw_threshold = float(thr)
        self.calibrated_threshold = float(thr)
        self.scores_normalized = bool(cal.get("scores_normalized", False))
        self.calibration_available = True
        if cal.get("pixel_min") is not None and cal.get("pixel_max") is not None:
            p_min = float(cal["pixel_min"])
            p_max = float(cal["pixel_max"])
            if p_max > p_min:
                self.pixel_min = p_min
                self.pixel_max = p_max
                self._external_pixel_scaling = True
        if cal.get("pixel_threshold_raw") is not None:
            self.pixel_threshold_raw = float(cal["pixel_threshold_raw"])
        self.calibration_metadata = {
            "calibration_dataset": cal.get("calibration_dataset"),
            "calibrated_at": cal.get("calibrated_at"),
            "threshold_selection_method": cal.get("threshold_selection_method"),
            "normal_validation_samples": cal.get("normal_validation_samples"),
            "abnormal_validation_samples": cal.get("abnormal_validation_samples"),
            "validation_metrics": cal.get("validation_metrics"),
        }

    def _load_legacy_memory_bank(self, target: Path, ckpt: dict) -> bool:
        backbone = str(ckpt.get("architecture", "resnet18"))
        input_size = int(ckpt.get("input_size", 224))
        memory_bank = ckpt["memory_bank"].to(self.device).float()

        if self.extractor is not None:
            self.extractor.remove_hooks()

        extractor = PatchCoreFeatureExtractor(backbone=backbone, pretrained=False).to(self.device)
        if "backbone_state_dict" in ckpt:
            extractor.net.load_state_dict(ckpt["backbone_state_dict"])
        extractor.eval()

        self.backend_kind = "legacy_bank"
        self.anomalib_module = None
        self.extractor = extractor
        self.memory_bank = memory_bank
        self.backbone = backbone
        self.layers = ["layer2", "layer3"]
        self.coreset_sampling_ratio = PATCHCORE_CORESET_RATIO
        self.num_neighbors = 1
        self.architecture = f"PatchCore-{backbone}"
        self.model_version = str(ckpt.get("model_version", "patchcore-legacy"))
        self.input_size = (input_size, input_size)
        grid = ckpt.get("feature_grid", (input_size // 8, input_size // 8))
        self.feature_grid = (int(grid[0]), int(grid[1]))

        self.raw_threshold = float(ckpt.get("calibrated_threshold", 0.65))
        self.normal_mean = float(ckpt.get("normal_mean", 0.25))
        self.normal_std = max(1e-5, float(ckpt.get("normal_std", 0.08)))
        self.normal_p99 = float(ckpt.get("normal_p99", self.raw_threshold))
        self.scores_normalized = True
        self.calibration_available = True
        self.calibrated_threshold = 0.50

        self.training_samples_count = int(ckpt.get("training_samples_count", 0))
        self.memory_bank_size = int(memory_bank.shape[0])
        self.trained_at = ckpt.get("trained_at")

        self.is_loaded = True
        self.training_status = "trained"
        self.status_message = (
            f"Loaded legacy {self.architecture} ({self.model_version}) with "
            f"{self.memory_bank_size} coreset patches from {target.name} on {self.device.type.upper()}."
        )
        return True

    def calibrate_legacy_score(self, raw_score: float) -> float:
        thr = self.raw_threshold or 0.65
        scale = max(thr * 2.0, self.normal_mean + 6.0 * self.normal_std, 1e-4)
        baseline = max(0.0, self.normal_mean - self.normal_std)
        norm = (raw_score - baseline) / max(scale - baseline, 1e-4)
        return float(np.clip(norm, 0.0, 1.0))

    def predict(
        self,
        image_tensor_0_1: torch.Tensor,
        original_width: int,
        original_height: int,
        threshold_override: Optional[float] = None,
    ) -> Dict[str, object]:
        if not self.is_loaded:
            raise RuntimeError(self.status_message)

        if self.backend_kind == "anomalib" and self.anomalib_module is not None:
            return self._predict_anomalib(
                image_tensor_0_1=image_tensor_0_1,
                original_width=original_width,
                original_height=original_height,
                threshold_override=threshold_override,
            )

        return self._predict_legacy(
            image_tensor_0_1=image_tensor_0_1,
            original_width=original_width,
            original_height=original_height,
            threshold_override=threshold_override,
        )

    def _predict_anomalib(
        self,
        image_tensor_0_1: torch.Tensor,
        original_width: int,
        original_height: int,
        threshold_override: Optional[float] = None,
    ) -> Dict[str, object]:
        assert self.anomalib_module is not None
        module = self.anomalib_module
        tensor = image_tensor_0_1.to(self.device)

        with torch.inference_mode():
            # Pre-process identically to training
            preprocessed = module.pre_processor(tensor) if getattr(module, "pre_processor", None) else tensor
            raw_out = module.model(preprocessed)
            raw_score = float(raw_out.pred_score.reshape(-1)[0].detach().cpu().item())

            post = getattr(module, "post_processor", None)
            if post is not None:
                post_out = post(raw_out)
                score_val = float(post_out.pred_score.reshape(-1)[0].detach().cpu().item())
                amap_tensor = post_out.anomaly_map
            else:
                score_val = raw_score
                amap_tensor = raw_out.anomaly_map

        amap_np = amap_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
        if amap_np.ndim > 2:
            amap_np = amap_np[0]

        # Upsample pixel map back to original upload dimensions
        upsampled = cv2.resize(
            amap_np, (original_width, original_height), interpolation=cv2.INTER_CUBIC
        )

        # Never run per-image min-max normalization.
        # 1. External validation calibration active -> scale linearly using fixed validation [pixel_min, pixel_max]
        #    (pixel_threshold_raw 65.050514 maps to 0.50).
        # 2. Official PostProcessor active -> clamp Anomalib [0, 1] map.
        # 3. Uncalibrated -> keep zero pixel map so contours/heatmaps are never fabricated.
        if self._external_pixel_scaling and self.pixel_min is not None and self.pixel_max is not None:
            denom = max(float(self.pixel_max) - float(self.pixel_min), 1e-6)
            pixel_anomaly_map = np.clip((upsampled - float(self.pixel_min)) / denom, 0.0, 1.0)
        elif self.pixel_min is not None and self.pixel_max is not None:
            pixel_anomaly_map = np.clip(upsampled, 0.0, 1.0)
        else:
            pixel_anomaly_map = np.zeros_like(upsampled, dtype=np.float32)

        # Threshold logic: use explicit override if given, else validation-calibrated threshold.
        if threshold_override is not None:
            active_threshold: Optional[float] = float(threshold_override)
            threshold_source = "user_override"
            anomaly_detected: Optional[bool] = bool(score_val >= active_threshold)
        elif self.calibration_available and self.calibrated_threshold is not None:
            active_threshold = float(self.calibrated_threshold)
            threshold_source = "checkpoint_calibrated"
            anomaly_detected = bool(score_val >= active_threshold)
        else:
            active_threshold = None
            threshold_source = "uncalibrated"
            anomaly_detected = None

        if anomaly_detected is None:
            anomaly_status = "Uncalibrated (Threshold Not Set)"
            anomaly_severity = "Medium"
        elif anomaly_detected:
            critical_gate = active_threshold + (0.20 if self.scores_normalized else max(0.15, active_threshold * 0.25))
            if score_val >= critical_gate:
                anomaly_status = "Critical Anomaly"
                anomaly_severity = "Critical"
            else:
                anomaly_status = "Anomaly Detected"
                high_gate = active_threshold + (0.10 if self.scores_normalized else max(0.08, active_threshold * 0.12))
                anomaly_severity = "High" if score_val >= high_gate else "Medium"
        else:
            anomaly_status = "Normal"
            anomaly_severity = "Low"

        return {
            "raw_score": round(raw_score, 6),
            "anomaly_score": round(score_val, 4),
            "threshold": round(active_threshold, 4) if active_threshold is not None else None,
            "threshold_source": threshold_source,
            "calibration_available": self.calibration_available,
            "anomaly_detected": anomaly_detected,
            "anomaly_status": anomaly_status,
            "anomaly_severity": anomaly_severity,
            "pixel_anomaly_map": pixel_anomaly_map,
            "pixel_calibrated": bool(
                self._external_pixel_scaling or (self.pixel_min is not None and self.pixel_max is not None)
            ),
        }

    def _predict_legacy(
        self,
        image_tensor_0_1: torch.Tensor,
        original_width: int,
        original_height: int,
        threshold_override: Optional[float] = None,
    ) -> Dict[str, object]:
        if self.extractor is None or self.memory_bank is None:
            raise RuntimeError(self.status_message)

        # Convert [0,1] tensor to PIL-compatible ImageNet transform size for legacy extractor
        size = self.input_size[0]
        arr_uint8 = (
            image_tensor_0_1.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
        )
        from PIL import Image

        pil_rgb = Image.fromarray(arr_uint8, mode="RGB")
        tensor = get_inference_transform(size)(pil_rgb).unsqueeze(0).to(self.device)

        patches, (h_g, w_g) = self.extractor.forward_patches(tensor)
        patch_vecs = patches.squeeze(0)
        with torch.inference_mode():
            dists = torch.cdist(patch_vecs, self.memory_bank, p=2)
            min_dists, _ = torch.min(dists, dim=1)

        patch_map = min_dists.reshape(h_g, w_g).detach().cpu().numpy().astype(np.float32)
        flat_sorted = np.sort(patch_map.ravel())[::-1]
        top_k = max(1, int(len(flat_sorted) * 0.02))
        raw_image_score = float(np.mean(flat_sorted[:top_k]))
        calibrated_score = self.calibrate_legacy_score(raw_image_score)

        upsampled = cv2.resize(
            patch_map, (original_width, original_height), interpolation=cv2.INTER_CUBIC
        )
        upsampled = cv2.GaussianBlur(upsampled, (0, 0), sigmaX=4.0, sigmaY=4.0)

        thr = self.raw_threshold or 0.65
        scale = max(thr * 2.0, self.normal_mean + 6.0 * self.normal_std, 1e-4)
        baseline = max(0.0, self.normal_mean - self.normal_std)
        pixel_anomaly_map = np.clip((upsampled - baseline) / max(scale - baseline, 1e-4), 0.0, 1.0)

        active_threshold = float(threshold_override) if threshold_override is not None else 0.50
        threshold_source = "user_override" if threshold_override is not None else "checkpoint_calibrated"
        anomaly_detected = bool(calibrated_score >= active_threshold)

        if calibrated_score >= min(0.95, active_threshold + 0.25):
            anomaly_status = "Critical Anomaly"
            anomaly_severity = "Critical"
        elif anomaly_detected:
            anomaly_status = "Anomaly Detected"
            anomaly_severity = "High" if calibrated_score >= active_threshold + 0.12 else "Medium"
        else:
            anomaly_status = "Normal"
            anomaly_severity = "Low"

        return {
            "raw_score": round(raw_image_score, 6),
            "anomaly_score": round(calibrated_score, 4),
            "threshold": round(active_threshold, 4),
            "threshold_source": threshold_source,
            "calibration_available": True,
            "anomaly_detected": anomaly_detected,
            "anomaly_status": anomaly_status,
            "anomaly_severity": anomaly_severity,
            "pixel_anomaly_map": pixel_anomaly_map,
            "pixel_calibrated": True,
        }


anomaly_manager = PatchCoreAnomalyManager()
