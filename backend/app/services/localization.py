from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import OUTPUTS_DIR
from PIL import Image


def is_discrete_wafer_map(gray: np.ndarray) -> bool:
    """Identifies discrete WM-811K ternary/quantized wafer die maps with valid wafer geometry."""
    h, w = gray.shape[:2]
    if min(h, w) < 16:
        return False

    # Raw WM-811K ternary PNGs often store class indices {0, 1, 2} directly instead of {0, 127, 255}
    work = gray.astype(np.float32)
    if float(work.max()) <= 2.0:
        if float(work.std()) < 0.15:
            return False
        work = np.clip(work * 127.0, 0.0, 255.0)
    elif float(work.std()) < 8.0:
        return False

    work_u8 = np.rint(work).astype(np.uint8)
    unique_vals = np.unique(work_u8)
    hist, _ = np.histogram(work_u8, bins=32, range=(0, 256))
    top4 = int(np.sort(hist)[-4:].sum()) / max(1, work_u8.size)
    is_quantized = (len(unique_vals) <= 24) or (top4 >= 0.96 and len(unique_vals) <= 64)
    if not is_quantized:
        return False

    # Centered circular wafer die disk (WM-811K standard structure)
    m = max(2, min(h, w) // 10)
    corners = np.concatenate(
        [
            work_u8[:m, :m].ravel(),
            work_u8[:m, -m:].ravel(),
            work_u8[-m:, :m].ravel(),
            work_u8[-m:, -m:].ravel(),
        ]
    )
    bg_val = float(np.median(corners))
    if float(corners.std()) <= 18.0:
        fg = np.abs(work - bg_val) > 15.0
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0)
        r = min(h, w) * 0.48
        in_disk = dist <= r * 0.90
        out_disk = dist >= min(h, w) * 0.56
        in_fill = float(fg[in_disk].mean()) if in_disk.any() else 0.0
        out_fill = float(fg[out_disk].mean()) if out_disk.any() else 0.0
        if in_fill >= 0.55 and out_fill <= 0.12:
            return True

    # Strictly axis-aligned discrete die calibration pattern with uniform outer frame (<= 8 discrete levels)
    mc = min(6, max(2, min(h, w) // 20))
    outer_corners = np.concatenate(
        [
            work_u8[:mc, :mc].ravel(),
            work_u8[:mc, -mc:].ravel(),
            work_u8[-mc:, :mc].ravel(),
            work_u8[-mc:, -mc:].ravel(),
        ]
    )
    if float(outer_corners.std()) <= 18.0 and len(unique_vals) <= 8:
        gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        strong = mag > 20.0
        if int(strong.sum()) > 10:
            ang = np.degrees(np.arctan2(np.abs(gy[strong]), np.abs(gx[strong])))
            if float(np.mean((ang <= 10.0) | (ang >= 80.0))) >= 0.88:
                return True

    return False


def detect_optical_wafer_roi(
    original_rgb: np.ndarray,
) -> Optional[Tuple[np.ndarray, Tuple[float, float], float]]:
    """
    Detects a centered circular silicon macro wafer over a uniform extreme border (black/white stage).
    Requires die-grid crispness and bounded natural chroma so arbitrary circular photos (e.g. fruits, wheels)
    are NOT treated as optical wafers. Returns None for MIIC microscopy crops and WM-811K wafer maps.
    """
    if original_rgb.ndim != 3:
        return None
    gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if min(h, w) < 64 or is_discrete_wafer_map(gray):
        return None

    m = max(8, min(h, w) // 12)
    corners = [gray[:m, :m], gray[:m, -m:], gray[-m:, :m], gray[-m:, -m:]]
    c_means = [float(c.mean()) for c in corners]
    c_stds = [float(c.std()) for c in corners]
    bg_mean = float(np.mean(c_means))
    if not (bg_mean <= 25.0 or bg_mean >= 225.0):
        return None
    if max(c_stds) > 15.0 or (max(c_means) - min(c_means)) > 18.0:
        return None

    center_patch = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    if abs(float(center_patch.mean()) - bg_mean) < 20.0:
        return None

    fg = (
        (gray < min(bg_mean - 18.0, 232.0)).astype(np.uint8) * 255
        if bg_mean >= 225.0
        else (gray > max(bg_mean + 18.0, 22.0)).astype(np.uint8) * 255
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perim = float(cv2.arcLength(largest, True))
    if perim <= 1.0 or area < 0.22 * (h * w):
        return None

    circularity = (4.0 * np.pi * area) / (perim * perim)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    if circularity < 0.62:
        return None
    if radius < 0.25 * min(h, w) or radius > 0.65 * max(h, w):
        return None
    if abs(cx - w / 2.0) > 0.16 * w or abs(cy - h / 2.0) > 0.16 * h:
        return None

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    disk = dist <= radius * 0.90

    g256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    dx = np.abs(np.diff(g256, axis=1))
    dy = np.abs(np.diff(g256, axis=0))
    crisp = float((dx > 15).mean() + (dy > 15).mean())

    hsv = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2HSV)
    disk_sat = float(hsv[:, :, 1][disk].mean()) / 255.0 if disk.any() else 1.0
    ch_diff = np.max(
        [
            np.abs(original_rgb[:, :, 0].astype(np.int16) - original_rgb[:, :, 1].astype(np.int16)),
            np.abs(original_rgb[:, :, 1].astype(np.int16) - original_rgb[:, :, 2].astype(np.int16)),
            np.abs(original_rgb[:, :, 0].astype(np.int16) - original_rgb[:, :, 2].astype(np.int16)),
        ],
        axis=0,
    )
    disk_chroma = float(ch_diff[disk].mean()) if disk.any() else 255.0
    if crisp < 0.28 or disk_sat > 0.38 or disk_chroma > 42.0:
        return None

    # Suppress external background & outermost 1.5% bezel transition while preserving genuine wafer-edge defects
    roi_mask = (dist <= radius * 0.985).astype(np.float32)
    return roi_mask, (round(float(cx), 1), round(float(cy), 1)), round(float(radius), 1)


def localize_suspicious_regions(
    pixel_anomaly_map: np.ndarray,
    original_rgb: np.ndarray,
    pixel_threshold: float = 0.50,
    min_area_ratio: float = 0.0025,
    max_regions: int = 12,
    apply_optical_roi_mask: bool = True,
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray]:
    """
    Performs contour / connected-component localization on a calibrated [0, 1] pixel anomaly map.
    Note: Connected-component contours reflect thresholded model anomaly response,
    not supervised pixel-accurate defect segmentation.

    Returns:
        regions: List of suspicious region metadata dicts
        overlay_rgb: Original RGB image blended with thermal anomaly map + bounding boxes
        heatmap_rgba: Standalone transparent RGBA anomaly heatmap
    """
    orig_h, orig_w = original_rgb.shape[:2]
    total_area = float(max(1, orig_h * orig_w))

    effective_map = pixel_anomaly_map
    if apply_optical_roi_mask:
        roi_detected = detect_optical_wafer_roi(original_rgb)
        if roi_detected is not None:
            roi_mask, _center, _radius = roi_detected
            if roi_mask.shape == effective_map.shape:
                effective_map = effective_map * roi_mask

    # Build thermal heatmap
    heat_uint8 = np.uint8(np.clip(effective_map, 0.0, 1.0) * 255.0)
    heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    alpha = np.uint8(np.clip(effective_map * 225.0, 0, 225))
    heatmap_rgba = np.dstack([heat_rgb, alpha])

    overlay_rgb = cv2.addWeighted(original_rgb, 0.62, heat_rgb, 0.38, 0)

    # Threshold and clean morphological mask for region extraction
    binary_mask = (effective_map >= pixel_threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area_px = max(16.0, total_area * min_area_ratio)
    candidates: List[Dict[str, object]] = []

    for cnt in contours:
        area_px = float(cv2.contourArea(cnt))
        if area_px < min_area_px:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        roi = effective_map[y : y + h, x : x + w]
        max_score = float(np.max(roi)) if roi.size > 0 else 0.0
        mean_score = float(np.mean(roi)) if roi.size > 0 else 0.0

        cx = x + w / 2.0
        cy = y + h / 2.0
        candidates.append(
            {
                "x_px": int(x),
                "y_px": int(y),
                "width_px": int(w),
                "height_px": int(h),
                "x": round(x / orig_w, 4),
                "y": round(y / orig_h, 4),
                "width": round(w / orig_w, 4),
                "height": round(h / orig_h, 4),
                "centroid_x": round(cx / orig_w, 4),
                "centroid_y": round(cy / orig_h, 4),
                "area_px": int(round(area_px)),
                "area_percent": round((area_px / total_area) * 100.0, 2),
                "anomaly_score": round(max_score, 4),
                "mean_score": round(mean_score, 4),
                "severity": (
                    "Critical"
                    if max_score >= 0.85
                    else "High"
                    if max_score >= 0.65
                    else "Medium"
                ),
            }
        )

    candidates.sort(key=lambda r: float(r["anomaly_score"]), reverse=True)
    regions = candidates[:max_regions]

    # Annotate bounding boxes on overlay_rgb
    for idx, reg in enumerate(regions):
        reg_id = f"R{idx + 1}"
        reg["id"] = reg_id
        reg["label"] = f"Suspicious Zone {reg_id}"

        x1 = int(reg["x_px"])
        y1 = int(reg["y_px"])
        x2 = x1 + int(reg["width_px"])
        y2 = y1 + int(reg["height_px"])

        color = (220, 38, 38) if reg["severity"] == "Critical" else (245, 158, 11)
        cv2.rectangle(overlay_rgb, (x1, y1), (x2, y2), color, 2)

        tag = f"{reg_id} {int(round(float(reg['anomaly_score']) * 100))}%"
        cv2.rectangle(overlay_rgb, (x1, max(0, y1 - 18)), (x1 + len(tag) * 7 + 8, y1), color, -1)
        cv2.putText(
            overlay_rgb,
            tag,
            (x1 + 4, max(13, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return regions, overlay_rgb, heatmap_rgba


def save_anomaly_visuals(
    inspection_id: str,
    original_rgb: np.ndarray,
    overlay_rgb: np.ndarray,
    heatmap_rgba: np.ndarray,
) -> Tuple[str, str, str]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_name = f"{inspection_id}_original.png"
    hm_name = f"{inspection_id}_anomaly_heatmap.png"
    ov_name = f"{inspection_id}_anomaly_overlay.png"

    orig_path = OUTPUTS_DIR / orig_name
    if not orig_path.exists():
        Image.fromarray(original_rgb, mode="RGB").save(orig_path, format="PNG")
    Image.fromarray(heatmap_rgba, mode="RGBA").save(OUTPUTS_DIR / hm_name, format="PNG")
    Image.fromarray(overlay_rgb, mode="RGB").save(OUTPUTS_DIR / ov_name, format="PNG")

    return f"/outputs/{orig_name}", f"/outputs/{hm_name}", f"/outputs/{ov_name}"
