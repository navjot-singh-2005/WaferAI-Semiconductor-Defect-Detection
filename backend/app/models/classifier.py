from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models

from app.core.config import (
    ATTACHED_CHECKPOINT_PATH,
    CHECKPOINT_PATH,
    CLASS_NAMES,
    INPUT_IMAGE_CHANNELS,
    INPUT_IMAGE_SIZE,
)

SUPPORTED_ARCHITECTURES = (
    "resnet18",
    "resnet18_wm811k_1ch",
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v3_large",
)


def build_wm811k_resnet18(num_classes: int = len(CLASS_NAMES), pretrained: bool = False) -> nn.Module:
    """
    Reconstructs the exact 1-channel 64x64 ResNet18 architecture from the user's
    WM-811K training notebook:
      - conv1: Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
      - fc: Sequential(Dropout(0.35), Linear(512, num_classes))
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Sequential(
        nn.Dropout(0.35),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def build_wafer_model(
    architecture: str = "resnet18_wm811k_1ch",
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = False,
) -> nn.Module:
    arch = architecture.lower()
    if arch in ("resnet18", "resnet18_wm811k_1ch"):
        return build_wm811k_resnet18(num_classes=num_classes, pretrained=pretrained)

    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported architecture '{architecture}'. Choose from {SUPPORTED_ARCHITECTURES}."
    )


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Returns the final spatial convolutional layer for Grad-CAM hooks."""
    arch = architecture.lower()
    if arch in ("resnet18", "resnet18_wm811k_1ch", "resnet50"):
        return model.layer4[-1]  # type: ignore[return-value]
    if arch in ("efficientnet_b0", "mobilenet_v3_large"):
        return model.features[-1]  # type: ignore[return-value]
    raise ValueError(f"Grad-CAM target layer not configured for '{architecture}'.")


class WaferClassifierManager:
    """
    Manages singleton PyTorch model lifecycle: startup loading, device selection,
    checkpoint inspection (both raw OrderedDict state_dicts and wrapped dicts),
    and thread-safe torch.inference_mode() predictions.
    """

    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None
        self.is_loaded: bool = False
        self.architecture: Optional[str] = None
        self.model_version: Optional[str] = None
        self.class_names: List[str] = list(CLASS_NAMES)
        self.input_size: int = INPUT_IMAGE_SIZE
        self.in_channels: int = INPUT_IMAGE_CHANNELS
        self.training_status: str = "untrained"
        self.status_message: str = (
            f"No trained checkpoint found at {checkpoint_path.name}."
        )

    def load_checkpoint(self) -> bool:
        target = self.checkpoint_path
        if not target.exists() and ATTACHED_CHECKPOINT_PATH.exists():
            target = ATTACHED_CHECKPOINT_PATH

        if not target.exists():
            self.model = None
            self.is_loaded = False
            self.training_status = "untrained"
            self.status_message = (
                f"Checkpoint missing ({target.name}). Place best_wafer_model.pth in backend/models/ "
                "or train via backend/training/train.py."
            )
            return False

        try:
            loaded = torch.load(target, map_location=self.device, weights_only=False)

            # Case 1: Full nn.Module saved directly
            if isinstance(loaded, nn.Module):
                model = loaded.to(self.device)
                model.eval()
                self.model = model
                self.architecture = model.__class__.__name__
                self.model_version = "wm811k-direct"
                self.class_names = list(CLASS_NAMES)
                self.input_size = INPUT_IMAGE_SIZE
                self.in_channels = INPUT_IMAGE_CHANNELS
                self.is_loaded = True
                self.training_status = "trained"
                self.status_message = f"Loaded {self.architecture} from {target.name} on {self.device.type.upper()}."
                return True

            if not isinstance(loaded, dict):
                raise ValueError(f"Unsupported checkpoint payload type: {type(loaded)}")

            # Case 2: Raw state_dict (e.g. best_wafer_model.pth OrderedDict) vs wrapped dict
            if "model_state_dict" in loaded or "state_dict" in loaded:
                state_dict = loaded.get("model_state_dict") or loaded.get("state_dict")
                arch = str(loaded.get("architecture", "resnet18_wm811k_1ch"))
                class_names = list(loaded.get("class_names", CLASS_NAMES))
                input_size = int(loaded.get("input_size", INPUT_IMAGE_SIZE))
                in_channels = int(loaded.get("in_channels", 1 if "wm811k" in arch else 3))
                model_version = str(loaded.get("model_version", "1.0.0"))
            else:
                state_dict = loaded
                conv1_w = state_dict.get("conv1.weight")
                fc1_w = state_dict.get("fc.1.weight")
                if conv1_w is not None and len(conv1_w.shape) == 4 and conv1_w.shape[1] == 1:
                    arch = "resnet18_wm811k_1ch"
                    in_channels = 1
                    input_size = 64
                    num_out = int(fc1_w.shape[0]) if fc1_w is not None else len(CLASS_NAMES)
                    class_names = list(CLASS_NAMES[:num_out])
                    model_version = "wm811k-resnet18-v1"
                else:
                    arch = "mobilenet_v3_large"
                    in_channels = 3
                    input_size = 224
                    class_names = list(CLASS_NAMES)
                    model_version = "1.0.0"

            model = build_wafer_model(
                architecture=arch,
                num_classes=len(class_names),
                pretrained=False,
            )
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()

            self.model = model
            self.architecture = arch
            self.class_names = class_names
            self.input_size = input_size
            self.in_channels = in_channels
            self.model_version = model_version
            self.is_loaded = True
            self.training_status = "trained"
            self.status_message = (
                f"Loaded {arch} ({model_version}, {in_channels}ch {input_size}x{input_size}) "
                f"from {target.name} on {self.device.type.upper()}."
            )
            return True
        except Exception as exc:
            self.model = None
            self.is_loaded = False
            self.training_status = "error"
            self.status_message = f"Failed to load checkpoint '{target.name}': {exc}"
            return False

    def predict(self, input_tensor: torch.Tensor) -> Tuple[str, int, float, Dict[str, float]]:
        if not self.is_loaded or self.model is None:
            raise RuntimeError(self.status_message)

        tensor = input_tensor.to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

        top_idx = int(torch.argmax(probs).item())
        top_conf = float(probs[top_idx].item())
        predicted_class = self.class_names[top_idx]
        prob_map = {
            name: round(float(probs[i].item()), 6)
            for i, name in enumerate(self.class_names)
        }
        return predicted_class, top_idx, top_conf, prob_map


classifier_manager = WaferClassifierManager()
