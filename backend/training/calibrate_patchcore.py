import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

from app.core.config import ANOMALY_CALIBRATION_PATH, ANOMALY_CHECKPOINT_PATH, ARTIFACTS_DIR
from app.models.anomaly import PatchCoreAnomalyManager


def compute_binary_metrics(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> Dict[str, object]:
    preds = (y_scores >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    accuracy = (tp + tn) / max(len(y_true), 1)
    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(float(fpr), 4),
        "false_negative_rate": round(float(fnr), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def save_calibration_plots(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    selected_threshold: float,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.hist(y_scores[y_true == 0], bins=28, alpha=0.65, label="Normal (Validation)", color="#0D9488")
    plt.hist(y_scores[y_true == 1], bins=28, alpha=0.65, label="Abnormal (Validation)", color="#DC2626")
    plt.axvline(selected_threshold, color="#2563EB", linestyle="--", lw=2, label=f"Calibrated Thr = {selected_threshold:.4f}")
    plt.title("PatchCore Validation Score Distribution (512x512 PreProcessor)")
    plt.xlabel("Raw PatchCore Anomaly Score")
    plt.ylabel("Image Count")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_dir / "anomaly_validation_distribution.png", dpi=150)
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auroc = roc_auc_score(y_true, y_scores)
    prec, rec, _ = precision_recall_curve(y_true, y_scores)
    aupr = average_precision_score(y_true, y_scores)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUROC = {auroc:.4f}")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", linestyle="--")
    axes[0].set_title("Validation ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(rec, prec, color="#0D9488", lw=2, label=f"AUPR = {aupr:.4f}")
    axes[1].set_title("Validation Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(output_dir / "anomaly_validation_roc_pr.png", dpi=150)
    plt.close()


def calibrate_on_validation(
    dataset_root: Path,
    manifest_path: Path,
    checkpoint_path: Path = ANOMALY_CHECKPOINT_PATH,
    calibration_output: Path = ANOMALY_CALIBRATION_PATH,
    batch_size: int = 8,
) -> Dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_norm = [dataset_root / "normal_img" / f for f in manifest["validation"]["normal"]]
    val_abn = [
        (dataset_root / "abnormal_img" / f, dataset_root / "abnormal_mask" / (Path(f).stem + "_mask.jpg"))
        for f in manifest["validation"]["abnormal"]
    ]

    # Load model WITHOUT previous external calibration so raw validation distributions are measured cleanly
    manager = PatchCoreAnomalyManager(checkpoint_path=checkpoint_path, use_external_calibration=False)
    if not manager.load_checkpoint() or manager.anomalib_module is None:
        raise RuntimeError(f"Unable to load PatchCore Anomalib module: {manager.status_message}")

    ckpt_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest().upper()
    core = manager.anomalib_module.model.eval()
    pre = manager.anomalib_module.pre_processor.eval()
    device = manager.device

    def load_tensor_batch(paths: List[Path]) -> torch.Tensor:
        items = []
        for p in paths:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            items.append(torch.from_numpy(arr).permute(2, 0, 1))
        return torch.stack(items, dim=0).to(device)

    y_true_list: List[int] = []
    y_scores_list: List[float] = []
    norm_pix_p5: List[float] = []
    abn_pix_maps: List[np.ndarray] = []
    abn_gt_masks: List[np.ndarray] = []

    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(val_norm), batch_size):
            batch_paths = val_norm[start : start + batch_size]
            bx = pre(load_tensor_batch(batch_paths))
            out = core(bx)
            sc = out.pred_score.reshape(-1).cpu().numpy()
            amaps = out.anomaly_map.squeeze(1).cpu().numpy()
            for s_val, m in zip(sc, amaps):
                y_true_list.append(0)
                y_scores_list.append(float(s_val))
                norm_pix_p5.append(float(np.percentile(m, 5)))

        for start in range(0, len(val_abn), batch_size):
            chunk = val_abn[start : start + batch_size]
            bx = pre(load_tensor_batch([p for p, _ in chunk]))
            out = core(bx)
            sc = out.pred_score.reshape(-1).cpu().numpy()
            amaps = out.anomaly_map.squeeze(1).cpu().numpy()
            for idx, (s_val, m) in enumerate(zip(sc, amaps)):
                y_true_list.append(1)
                y_scores_list.append(float(s_val))
                gt = (np.asarray(Image.open(chunk[idx][1]).convert("L")) > 127).astype(np.uint8)
                abn_pix_maps.append(m.astype(np.float32))
                abn_gt_masks.append(gt)

    y_true = np.array(y_true_list, dtype=np.int32)
    y_scores = np.array(y_scores_list, dtype=np.float64)
    auroc = float(roc_auc_score(y_true, y_scores))
    aupr = float(average_precision_score(y_true, y_scores))

    fpr, tpr, roc_thrs = roc_curve(y_true, y_scores)
    prec, rec, pr_thrs = precision_recall_curve(y_true, y_scores)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_f1_thr = float(pr_thrs[int(np.argmax(f1s))])
    youden_thr = float(roc_thrs[int(np.argmax(tpr - fpr))])
    fpr10_idx = int(np.where(fpr <= 0.10)[0][-1])
    fpr10_thr = float(roc_thrs[fpr10_idx])
    fpr5_idx = int(np.where(fpr <= 0.05)[0][-1])
    fpr5_thr = float(roc_thrs[fpr5_idx])

    # Pixel calibration from normal p5 baseline & validation abnormal pixel best-F1 threshold
    pixel_min = float(np.median(norm_pix_p5))
    pix_preds = np.concatenate([m.reshape(-1) for m in abn_pix_maps])
    pix_gt = np.concatenate([g.reshape(-1) for g in abn_gt_masks])
    pix_auroc = float(roc_auc_score(pix_gt, pix_preds))
    pix_aupr = float(average_precision_score(pix_gt, pix_preds))

    best_pix_f1 = 0.0
    best_pix_iou = 0.0
    best_pix_thr = float(np.median(y_scores[y_true == 0]))
    for thr in np.linspace(pixel_min + 8.0, float(np.max(pix_preds)) * 0.9, 60):
        pred_b = pix_preds >= thr
        tp_p = int((pred_b & (pix_gt == 1)).sum())
        fp_p = int((pred_b & (pix_gt == 0)).sum())
        fn_p = int((~pred_b & (pix_gt == 1)).sum())
        f1_p = 2.0 * tp_p / max(2 * tp_p + fp_p + fn_p, 1)
        if f1_p > best_pix_f1:
            best_pix_f1 = f1_p
            best_pix_iou = tp_p / max(tp_p + fp_p + fn_p, 1)
            best_pix_thr = float(thr)

    # Center pixel normalization so raw pixel_threshold_raw maps to 0.50 on [0, 1] heatmap scale
    pixel_max = best_pix_thr + (best_pix_thr - pixel_min)

    candidates = {
        "best_f1": compute_binary_metrics(y_true, y_scores, best_f1_thr),
        "fpr_le_10pct": compute_binary_metrics(y_true, y_scores, fpr10_thr),
        "fpr_le_5pct": compute_binary_metrics(y_true, y_scores, fpr5_thr),
        "youden_j": compute_binary_metrics(y_true, y_scores, youden_thr),
    }
    selected_thr = round(best_f1_thr, 6)
    selected_metrics = candidates["best_f1"]

    save_calibration_plots(y_true, y_scores, selected_thr, calibration_output.parent)

    norm_s = y_scores[y_true == 0]
    abn_s = y_scores[y_true == 1]
    payload: Dict[str, object] = {
        "calibration_available": True,
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_sha256": ckpt_sha,
        "calibration_dataset": str(manifest.get("dataset", "MIIC Anomaly_test")) + " [validation split only]",
        "split_seed": manifest.get("seed", 42),
        "normal_validation_samples": int((y_true == 0).sum()),
        "abnormal_validation_samples": int((y_true == 1).sum()),
        "verified_input_size": list(manager.input_size),
        "preprocessing": "Anomalib Resize((512, 512), bilinear, antialias=True) + ImageNet Normalize",
        "scores_normalized": False,
        "selected_threshold": selected_thr,
        "threshold_selection_method": (
            "Validation Precision-Recall Max-F1 (selected strictly on labeled 555-image validation split; "
            "833-image test split kept untouched)"
        ),
        "pixel_min": round(pixel_min, 6),
        "pixel_max": round(pixel_max, 6),
        "pixel_threshold_raw": round(best_pix_thr, 6),
        "score_distributions": {
            "normal": {
                "min": round(float(norm_s.min()), 4),
                "p5": round(float(np.percentile(norm_s, 5)), 4),
                "median": round(float(np.median(norm_s)), 4),
                "mean": round(float(norm_s.mean()), 4),
                "std": round(float(norm_s.std()), 4),
                "p95": round(float(np.percentile(norm_s, 95)), 4),
                "max": round(float(norm_s.max()), 4),
            },
            "abnormal": {
                "min": round(float(abn_s.min()), 4),
                "p5": round(float(np.percentile(abn_s, 5)), 4),
                "median": round(float(np.median(abn_s)), 4),
                "mean": round(float(abn_s.mean()), 4),
                "std": round(float(abn_s.std()), 4),
                "p95": round(float(np.percentile(abn_s, 95)), 4),
                "max": round(float(abn_s.max()), 4),
            },
        },
        "validation_metrics": {
            "image_auroc": round(auroc, 4),
            "image_aupr": round(aupr, 4),
            "selected_operating_point": selected_metrics,
            "pixel_auroc": round(pix_auroc, 4),
            "pixel_aupr": round(pix_aupr, 4),
            "pixel_best_f1": round(best_pix_f1, 4),
            "pixel_best_iou": round(best_pix_iou, 4),
            "duration_sec": round(time.perf_counter() - started, 2),
        },
        "candidate_thresholds": candidates,
    }
    calibration_output.parent.mkdir(parents=True, exist_ok=True)
    calibration_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate PatchCore threshold on labeled validation split.")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/miic/Anomaly_test"))
    parser.add_argument("--manifest", type=Path, default=Path("datasets/miic/split_manifest.json"))
    parser.add_argument("--checkpoint", type=Path, default=ANOMALY_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=ANOMALY_CALIBRATION_PATH)
    args = parser.parse_args()

    result = calibrate_on_validation(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        calibration_output=args.output,
    )
    print(json.dumps(result, indent=2))
