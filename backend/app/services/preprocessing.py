import io
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.core.config import INPUT_IMAGE_SIZE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_wm811k_array(wafer_gray: np.ndarray, img_size: int = INPUT_IMAGE_SIZE) -> torch.Tensor:
    """
    Reproduces the exact preprocessing pipeline from the WM-811K training notebook:
      1. Aspect-ratio-preserving resize with cv2.INTER_NEAREST
      2. Center zero-padding onto (img_size, img_size) canvas
      3. Float32 conversion + scaling into [0.0, 1.0]:
         - Direct WM-811K {0, 1, 2} arrays divide by 2.0
         - Standard 0..255 grayscale PNG/JPG images divide by 255.0
    Returns tensor of shape (1, 1, img_size, img_size).
    """
    arr = np.asarray(wafer_gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    h, w = arr.shape[:2]
    scale = img_size / max(h, w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))

    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    max_val = float(np.max(resized)) if resized.size > 0 else 0.0
    if max_val <= 2.0:
        canvas = np.zeros((img_size, img_size), dtype=np.float32)
        y = (img_size - new_h) // 2
        x = (img_size - new_w) // 2
        canvas[y : y + new_h, x : x + new_w] = resized.astype(np.float32) / 2.0
    else:
        canvas = np.zeros((img_size, img_size), dtype=np.float32)
        y = (img_size - new_h) // 2
        x = (img_size - new_w) // 2
        canvas[y : y + new_h, x : x + new_w] = resized.astype(np.float32) / 255.0

    return torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)


def decode_bytes_to_rgb(raw_bytes: bytes) -> Tuple[np.ndarray, int, int]:
    """
    Safely decodes grayscale (L, I;16, I, F), palette, RGB, and transparent RGBA/LA images
    (PNG, JPEG, WEBP, BMP, TIFF) into an uint8 (H, W, 3) RGB numpy array plus (width, height).
    - High-bit-depth grayscale SEM captures (I;16/I/F) are normalized cleanly instead of clipping at 255.
    - Transparent PNG/WEBP images are composited onto a clean neutral substrate instead of zero-black fill.
    """
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.load()
        width, height = img.size

        if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
            raw_arr = np.asarray(img, dtype=np.float32)
            finite_mask = np.isfinite(raw_arr)
            if finite_mask.any():
                lo = float(np.min(raw_arr[finite_mask]))
                hi = float(np.max(raw_arr[finite_mask]))
                if hi > 255.0 or lo < 0.0:
                    span = max(hi - lo, 1e-6)
                    scaled = np.clip((raw_arr - lo) / span * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    scaled = np.clip(raw_arr, 0.0, 255.0).astype(np.uint8)
            else:
                scaled = np.zeros((height, width), dtype=np.uint8)
            rgb_img = Image.fromarray(scaled, mode="L").convert("RGB")
        elif img.mode in ("RGBA", "LA") or ("transparency" in img.info and img.mode == "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb_img = img.convert("RGB")

        original_rgb = np.array(rgb_img, dtype=np.uint8)
    return original_rgb, width, height


def preprocess_wafer_bytes(
    raw_bytes: bytes,
    image_size: int = INPUT_IMAGE_SIZE,
    in_channels: int = 1,
) -> Tuple[torch.Tensor, np.ndarray, int, int]:
    """
    Decodes raw uploaded image bytes using Pillow.
    Returns (batched_tensor, original_rgb_numpy, width, height).
    """
    original_rgb, width, height = decode_bytes_to_rgb(raw_bytes)

    if in_channels == 1:
        gray_arr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
        tensor = preprocess_wm811k_array(gray_arr, img_size=image_size)
    else:
        transform = get_inference_transform(image_size)
        tensor = transform(Image.fromarray(original_rgb)).unsqueeze(0)

    return tensor, original_rgb, width, height


def is_semiconductor_microscopy(original_rgb: np.ndarray) -> bool:
    """
    Validates continuous-tone semiconductor IC / wafer microscopy captures across
    arbitrary valid resolutions, wide/tall aspect ratios, dark-field/bright-field SEM,
    and single-channel or low-chroma RGB microscopy.
    Rejects vivid multi-hue natural photos (fruits, animals, cars, landscapes),
    uncorrelated random noise, and blank constant frames BEFORE model execution.
    """
    if original_rgb.ndim not in (2, 3):
        return False
    h, w = original_rgb.shape[:2]
    if min(h, w) < 8:
        return False

    if original_rgb.ndim == 2:
        gray = original_rgb
        mean_chroma = 0.0
        p95_chroma = 0.0
        sat_frac = 0.0
    else:
        r = original_rgb[:, :, 0].astype(np.int16)
        g = original_rgb[:, :, 1].astype(np.int16)
        b = original_rgb[:, :, 2].astype(np.int16)
        ch_diff = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
        mean_chroma = float(ch_diff.mean())
        p95_chroma = float(np.percentile(ch_diff, 95))

        hsv = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2HSV)
        sat_mask = (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 45)
        sat_frac = float(np.mean(sat_mask))
        gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)

    # Reject blank / solid constant images
    if float(gray.std()) < 1.5:
        return False

    # Reject vivid multi-hue natural photos / colorful objects (fruits, cars, outdoor scenes)
    if mean_chroma > 22.0 or p95_chroma > 45.0 or sat_frac > 0.12:
        return False

    # Preserve aspect ratio when downsampling for fast autocorrelation check on huge SEM captures
    max_dim = max(h, w)
    if max_dim > 256:
        scale = 256.0 / max_dim
        g_small = cv2.resize(
            gray,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
    else:
        g_small = gray.astype(np.float32)

    # Reject uncorrelated random white noise via horizontal + vertical spatial autocorrelation
    corr_vals = []
    if g_small.shape[1] >= 4:
        a = g_small[:, :-1].ravel()
        b_x = g_small[:, 1:].ravel()
        if a.std() > 1e-5 and b_x.std() > 1e-5:
            corr_vals.append(float(np.corrcoef(a, b_x)[0, 1]))
    if g_small.shape[0] >= 4:
        c = g_small[:-1, :].ravel()
        d_y = g_small[1:, :].ravel()
        if c.std() > 1e-5 and d_y.std() > 1e-5:
            corr_vals.append(float(np.corrcoef(c, d_y)[0, 1]))

    if not corr_vals or max(corr_vals) < 0.15:
        return False

    return True


def preprocess_for_anomalib_bytes(
    raw_bytes: bytes,
) -> Tuple[torch.Tensor, np.ndarray, int, int]:
    """
    Decodes uploaded grayscale, RGBA, or RGB semiconductor image safely and returns:
      - batched_tensor: (1, 3, H, W) float32 tensor in [0.0, 1.0] ready for
        Anomalib Patchcore.pre_processor (reproducing exact training preprocessing).
      - original_rgb: (H, W, 3) uint8 numpy array for visual overlay generation.
      - width, height: original pixel dimensions.
    """
    original_rgb, width, height = decode_bytes_to_rgb(raw_bytes)

    tensor = (
        torch.from_numpy(original_rgb)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(dtype=torch.float32)
        .div_(255.0)
    )
    return tensor, original_rgb, width, height


def detect_input_domain(original_rgb: np.ndarray) -> Dict[str, object]:
    """
    Strictly validates uploaded image domain before any AI model inference:
      - wm811k_wafer_map (supported -> ResNet18)
      - optical_wafer_macro (supported with domain-shift caution & circular wafer ROI masking)
      - semiconductor_microscopy (supported -> PatchCore)
      - unsupported (rejected with HTTP 422 before model inference)
    """
    from app.services.localization import detect_optical_wafer_roi, is_discrete_wafer_map

    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY) if original_rgb.ndim == 3 else original_rgb
    h, w = gray.shape[:2]

    if is_discrete_wafer_map(gray):
        return {
            "supported": True,
            "input_domain": "wm811k_wafer_map",
            "classifier_in_domain": True,
            "classifier_domain_note": (
                "Input matches discrete WM-811K ternary wafer-map structure expected by ResNet18 (1x64x64)."
            ),
            "anomaly_in_domain": False,
            "anomaly_domain_note": (
                "Domain notice: Discrete WM-811K wafer map is outside PatchCore's MIIC continuous-tone microscopy domain; anomaly score is advisory only."
            ),
            "optical_roi_applied": False,
        }

    optical_roi = detect_optical_wafer_roi(original_rgb)
    if optical_roi is not None:
        _, center_xy, radius_px = optical_roi
        return {
            "supported": True,
            "input_domain": "optical_wafer_macro",
            "classifier_in_domain": False,
            "classifier_domain_note": (
                "Domain warning: Full-wafer optical photo is outside ResNet18's WM-811K ternary map domain — classifier labels are not validated for optical wafers."
            ),
            "anomaly_in_domain": False,
            "anomaly_domain_note": (
                f"Domain caution: Circular macro wafer (center={center_xy}, r={radius_px}px) differs from MIIC die-level microscopy; optical disk ROI mask suppressed border artifacts."
            ),
            "optical_roi_applied": True,
        }

    if is_semiconductor_microscopy(original_rgb):
        return {
            "supported": True,
            "input_domain": "semiconductor_microscopy",
            "classifier_in_domain": False,
            "classifier_domain_note": (
                "Domain warning: Continuous-tone semiconductor surface/microscopy image is outside ResNet18's WM-811K ternary map domain — rely on PatchCore anomaly score for surface inspection."
            ),
            "anomaly_in_domain": True,
            "anomaly_domain_note": (
                f"Input ({w}x{h}) matches continuous-tone semiconductor microscopy domain supported by MIIC PatchCore (3x512x512)."
            ),
            "optical_roi_applied": False,
        }

    return {
        "supported": False,
        "input_domain": "unsupported",
        "classifier_in_domain": False,
        "classifier_domain_note": (
            "Unsupported Image: Image does not match a valid WM-811K wafer map or semiconductor microscopy signature."
        ),
        "anomaly_in_domain": False,
        "anomaly_domain_note": (
            "Unsupported Image: Image does not match a valid semiconductor microscopy or wafer capture."
        ),
        "optical_roi_applied": False,
    }
