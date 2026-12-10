from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from app.models.classifier import get_gradcam_target_layer


class GradCAMGenerator:
    """
    Computes Grad-CAM class activation maps using forward and backward hooks
    on the final spatial convolutional layer.
    """

    def __init__(self, model: nn.Module, architecture: str, device: torch.device) -> None:
        self.model = model
        self.architecture = architecture
        self.device = device
        self.target_layer = get_gradcam_target_layer(model, architecture)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: int,
        original_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            overlay_rgb: Blended Grad-CAM overlay (H, W, 3) uint8 RGB
            heatmap_rgba: Standalone transparent thermal heatmap (H, W, 4) uint8 RGBA
        """
        activations = []
        gradients = []

        def forward_hook(_module, _inp, output):
            activations.append(output.detach())

        def backward_hook(_module, _grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

        try:
            self.model.zero_grad(set_to_none=True)
            tensor = input_tensor.to(self.device).requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(tensor)
                score = logits[0, target_class_idx]
                score.backward()

            if not activations or not gradients:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

            act = activations[0].squeeze(0)  # (C, h, w)
            grad = gradients[0].squeeze(0)  # (C, h, w)

            weights = torch.mean(grad, dim=(1, 2))  # (C,)
            cam = torch.sum(weights[:, None, None] * act, dim=0)
            cam = torch.relu(cam)

            cam_np = cam.cpu().numpy()
            max_val = float(np.max(cam_np))
            if max_val > 1e-8:
                cam_np = cam_np / max_val
            else:
                cam_np = np.zeros_like(cam_np)

            orig_h, orig_w = original_rgb.shape[:2]
            cam_resized = cv2.resize(cam_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)

            cam_uint8 = np.uint8(255 * cam_resized)
            heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            # Blended overlay for direct presentation
            overlay_rgb = cv2.addWeighted(original_rgb, 0.58, heatmap_rgb, 0.42, 0)

            # Standalone RGBA heatmap for interactive opacity blending in frontend
            alpha = np.uint8(np.clip(cam_resized * 225.0, 0, 225))
            heatmap_rgba = np.dstack([heatmap_rgb, alpha])

            return overlay_rgb, heatmap_rgba
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)
