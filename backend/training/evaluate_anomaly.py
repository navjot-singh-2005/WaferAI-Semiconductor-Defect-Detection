import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ANOMALY_CHECKPOINT_PATH, ANOMALY_METRICS_PATH, ARTIFACTS_DIR
from app.models.anomaly import PatchCoreAnomalyManager
from app.services.preprocessing import preprocess_for_anomalib_bytes
from training.dataset import IMAGE_EXTENSIONS, normalize_label


def compute_pro_score(
    masks: np.ndarray, scores: np.ndarray, num_thresholds: int = 40
) -> float:
    """
    Computes Per-Region Overlap (PRO) score across connected components in ground-truth masks.
    Only invoked when ground-truth pixel anomaly masks are actually provided.
    """
    thresholds = np.linspace(0.0, 1.0, num_thresholds)
    fprs = []
    pros = []

    bg_mask = masks == 0
    total_bg = max(1, int(np.sum(bg_mask)))

    for thr in thresholds:
        pred = (scores >= thr).astype(np.uint8)
        fp = int(np.sum(pred[bg_mask]))
        fpr = fp / total_bg
        if fpr > 0.30:
            continue

        region_overlaps = []
        for idx in range(masks.shape[0]):
            gt = (masks[idx] > 0).astype(np.uint8)
            if np.sum(gt) == 0:
                continue
            num_labels, labels_map = cv2.connectedComponents(gt)
            for comp_id in range(1, num_labels):
                comp = labels_map == comp_id
                comp_area = max(1, int(np.sum(comp)))
                overlap = int(np.sum(pred[idx][comp])) / comp_area
                region_overlaps.append(overlap)

        if region_overlaps:
            fprs.append(fpr)
            pros.append(float(np.mean(region_overlaps)))

    if len(fprs) < 2:
        return 0.0
    order = np.argsort(fprs)
    area = float(np.trapz(np.array(pros)[order], np.array(fprs)[order]))
    max_fpr = max(1e-6, float(np.max(fprs)))
    return round(min(1.0, area / max_fpr), 4)


def save_anomaly_evaluation_plots(
    y_true: List[int],
    y_scores: List[float],
    threshold: Optional[float] = None,
    output_dir: Path = ARTIFACTS_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.array(y_true)
    y_scores_arr = np.array(y_scores)

    plt.figure(figsize=(8, 4.5))
    plt.hist(y_scores_arr[y_true_arr == 0], bins=28, alpha=0.65, label="Normal (Test)", color="#0D9488")
    plt.hist(y_scores_arr[y_true_arr == 1], bins=28, alpha=0.65, label="Anomalous (Test)", color="#DC2626")
    if threshold is not None:
        plt.axvline(threshold, color="#2563EB", linestyle="--", lw=2, label=f"Calibrated Thr = {threshold:.4f}")
    plt.title("PatchCore Untouched Test Score Distribution")
    plt.xlabel("PatchCore Anomaly Score")
    plt.ylabel("Image Count")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_dir / "anomaly_score_distribution.png", dpi=150)
    plt.close()

    if len(set(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true_arr, y_scores_arr)
        auc_val = roc_auc_score(y_true_arr, y_scores_arr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="#2563EB", lw=2, label=f"Image ROC (AUROC = {auc_val:.4f})")
        plt.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--")
        plt.title("PatchCore Test ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(output_dir / "anomaly_roc_curve.png", dpi=150)
        plt.close()

        prec, rec, _ = precision_recall_curve(y_true_arr, y_scores_arr)
        ap_val = average_precision_score(y_true_arr, y_scores_arr)
        plt.figure(figsize=(6, 5))
        plt.plot(rec, prec, color="#0D9488", lw=2, label=f"Image PR (AUPR = {ap_val:.4f})")
        plt.title("PatchCore Test Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(output_dir / "anomaly_pr_curve.png", dpi=150)
        plt.close()


def _collect_manifest_samples(
    dataset_root: Path, manifest_path: Path, split: str = "test"
) -> List[Tuple[Path, int, Optional[Path]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sec = manifest[split]
    samples: List[Tuple[Path, int, Optional[Path]]] = []
    for fname in sec["normal"]:
        samples.append((dataset_root / "normal_img" / fname, 0, None))
    for fname in sec["abnormal"]:
        mpath = dataset_root / "abnormal_mask" / (Path(fname).stem + "_mask.jpg")
        samples.append((dataset_root / "abnormal_img" / fname, 1, mpath if mpath.exists() else None))
    return samples


def _collect_dir_samples(
    test_dir: Path, masks_dir: Optional[Path]
) -> List[Tuple[Path, int, Optional[Path]]]:
    samples: List[Tuple[Path, int, Optional[Path]]] = []
    for cls_dir in sorted(test_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        canonical = normalize_label(cls_dir.name)
        is_anomaly = 0 if canonical in ("None", "Normal") else 1
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            mask_path: Optional[Path] = None
            if masks_dir is not None and is_anomaly == 1:
                cand = masks_dir / cls_dir.name / img_path.name
                if not cand.exists():
                    cand = masks_dir / img_path.name
                if cand.exists():
                    mask_path = cand
            samples.append((img_path, is_anomaly, mask_path))
    return samples


def evaluate_patchcore(
    test_dir: Optional[Path] = None,
    masks_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    dataset_root: Optional[Path] = None,
    split: str = "test",
    checkpoint_path: Path = ANOMALY_CHECKPOINT_PATH,
    metrics_path: Path = ANOMALY_METRICS_PATH,
) -> Dict[str, object]:
    manager = PatchCoreAnomalyManager(checkpoint_path=checkpoint_path)
    if not manager.load_checkpoint():
        raise RuntimeError(manager.status_message)

    if manifest_path is not None and dataset_root is not None:
        samples = _collect_manifest_samples(dataset_root, manifest_path, split=split)
    elif test_dir is not None:
        samples = _collect_dir_samples(test_dir, masks_dir)
    else:
        raise RuntimeError("Provide either (--test-dir) or (--dataset-root and --manifest).")

    if not samples:
        raise RuntimeError("No evaluation images found.")

    y_true: List[int] = []
    y_scores: List[float] = []
    y_pred_bin: List[int] = []
    pixel_gt_list: List[np.ndarray] = []
    pixel_score_list: List[np.ndarray] = []
    infer_times: List[float] = []

    use_masks = any(m is not None for _, _, m in samples)

    for idx, (img_path, label, mask_path) in enumerate(samples):
        raw_bytes = img_path.read_bytes()
        tensor, _rgb, width, height = preprocess_for_anomalib_bytes(raw_bytes)
        t0 = time.perf_counter()
        res = manager.predict(tensor, width, height)
        infer_times.append((time.perf_counter() - t0) * 1000.0)

        y_true.append(label)
        y_scores.append(float(res["anomaly_score"]))
        det = res["anomaly_detected"]
        if isinstance(det, bool):
            y_pred_bin.append(1 if det else 0)

        if use_masks:
            pmap = res["pixel_anomaly_map"]
            if mask_path is not None and mask_path.exists():
                m_img = np.array(Image.open(mask_path).convert("L").resize((width, height)))
                m_bin = (m_img > 127).astype(np.uint8)
            else:
                m_bin = np.zeros((height, width), dtype=np.uint8)
            pixel_gt_list.append(m_bin)
            pixel_score_list.append(pmap)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(samples):
            print(f"Evaluated {idx + 1}/{len(samples)} test images...", flush=True)

    has_both_classes = len(set(y_true)) == 2
    image_auroc = round(float(roc_auc_score(y_true, y_scores)), 4) if has_both_classes else None
    image_ap = round(float(average_precision_score(y_true, y_scores)), 4) if has_both_classes else None

    threshold_metrics: Dict[str, Optional[float]] = {}
    confusion_matrix_dict: Optional[Dict[str, int]] = None
    active_thr = manager.calibrated_threshold
    if len(y_pred_bin) == len(y_true) and active_thr is not None:
        yt = np.array(y_true, dtype=np.int32)
        yp = np.array(y_pred_bin, dtype=np.int32)
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        acc = (tp + tn) / max(len(yt), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)
        threshold_metrics = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "false_positive_rate": round(float(fpr), 4),
            "false_negative_rate": round(float(fnr), 4),
            "calibrated_threshold": round(float(active_thr), 4),
        }
        confusion_matrix_dict = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}

    has_pixel_masks = (
        use_masks
        and len(pixel_gt_list) == len(samples)
        and any(np.sum(m) > 0 for m in pixel_gt_list)
    )

    pixel_auroc: Optional[float] = None
    pixel_ap: Optional[float] = None
    pixel_f1_at_050: Optional[float] = None
    pixel_iou_at_050: Optional[float] = None
    pro_score: Optional[float] = None

    if has_pixel_masks:
        # Evaluate pixel localization strictly on the anomalous ground-truth mask subset + full test stack
        gt_stack = np.stack([cv2.resize(m, (128, 128), interpolation=cv2.INTER_NEAREST) for m in pixel_gt_list])
        sc_stack = np.stack([cv2.resize(s, (128, 128), interpolation=cv2.INTER_LINEAR) for s in pixel_score_list])
        gt_flat = gt_stack.ravel()
        sc_flat = sc_stack.ravel()
        pixel_auroc = round(float(roc_auc_score(gt_flat, sc_flat)), 4)
        pixel_ap = round(float(average_precision_score(gt_flat, sc_flat)), 4)
        pro_score = compute_pro_score(gt_stack, sc_stack)

        pred_b = sc_flat >= 0.50
        tp_p = int((pred_b & (gt_flat == 1)).sum())
        fp_p = int((pred_b & (gt_flat == 0)).sum())
        fn_p = int((~pred_b & (gt_flat == 1)).sum())
        pixel_f1_at_050 = round(2.0 * tp_p / max(2 * tp_p + fp_p + fn_p, 1), 4)
        pixel_iou_at_050 = round(tp_p / max(tp_p + fp_p + fn_p, 1), 4)

    save_anomaly_evaluation_plots(y_true, y_scores, threshold=active_thr, output_dir=metrics_path.parent)

    payload: Dict[str, object] = {
        "evaluated": True,
        "architecture": manager.architecture,
        "model_version": manager.model_version,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_split": f"MIIC Anomaly_test ({split} split, untouched during calibration)" if manifest_path else str(test_dir),
        "input_dimensions": [3, manager.input_size[0], manager.input_size[1]],
        "test_samples_total": len(samples),
        "normal_samples": int(sum(1 for y in y_true if y == 0)),
        "anomalous_samples": int(sum(1 for y in y_true if y == 1)),
        "ground_truth_masks_available": has_pixel_masks,
        "confusion_matrix": confusion_matrix_dict,
        "metrics": {
            "image_auroc": image_auroc,
            "image_average_precision": image_ap,
            "pixel_auroc": pixel_auroc,
            "pixel_average_precision": pixel_ap,
            "pro_score": pro_score,
            "pixel_f1_at_calibrated_thr": pixel_f1_at_050,
            "pixel_iou_at_calibrated_thr": pixel_iou_at_050,
            **threshold_metrics,
        },
        "mean_inference_time_ms": round(float(np.mean(infer_times)), 2),
        "note": (
            "Pixel-level AUROC, Pixel AP, and PRO score require ground-truth anomaly masks (--masks-dir)."
            if not has_pixel_masks
            else "All image-level and pixel-level metrics computed from untouched test ground truth & masks."
        ),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PatchCore anomaly detector on untouched test split.")
    parser.add_argument("--test-dir", type=Path, default=None, help="Test dataset root with class folders")
    parser.add_argument("--masks-dir", type=Path, default=None, help="Optional directory with binary pixel masks")
    parser.add_argument("--dataset-root", type=Path, default=None, help="MIIC Anomaly_test root directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Stratified split_manifest.json path")
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    args = parser.parse_args()

    res = evaluate_patchcore(
        test_dir=args.test_dir,
        masks_dir=args.masks_dir,
        manifest_path=args.manifest,
        dataset_root=args.dataset_root,
        split=args.split,
    )
    print(json.dumps(res, indent=2))
