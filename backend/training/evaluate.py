import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import ARTIFACTS_DIR, CLASS_NAMES, METRICS_PATH


def save_training_plots(
    history: List[Dict[str, float]],
    cm: np.ndarray,
    class_names: List[str],
    output_dir: Path = ARTIFACTS_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]

    # Accuracy curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, [h["train_acc"] * 100 for h in history], label="Train Accuracy", marker="o")
    plt.plot(epochs, [h["val_acc"] * 100 for h in history], label="Val Accuracy", marker="s")
    plt.title("WaferAI Model Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_accuracy_curve.png", dpi=150)
    plt.close()

    # Loss curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o")
    plt.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s")
    plt.title("WaferAI Model Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss_curve.png", dpi=150)
    plt.close()

    # Confusion Matrix plot
    plt.figure(figsize=(8.5, 7))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("WaferAI Test Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=9)
    plt.yticks(tick_marks, class_names, fontsize=9)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    architecture: str,
    model_version: str,
    dataset_summary: Dict[str, object],
    training_history: List[Dict[str, float]],
    class_names: List[str] = CLASS_NAMES,
    metrics_path: Path = METRICS_PATH,
) -> Dict[str, object]:
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    total_samples = 0
    total_infer_sec = 0.0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            t0 = time.perf_counter()
            logits = model(images)
            total_infer_sec += time.perf_counter() - t0
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())
            total_samples += images.size(0)

    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(all_targets, all_preds))
    prec_macro = float(
        precision_score(all_targets, all_preds, labels=label_indices, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(all_targets, all_preds, labels=label_indices, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(all_targets, all_preds, labels=label_indices, average="macro", zero_division=0)
    )

    cm = confusion_matrix(all_targets, all_preds, labels=label_indices)
    report_dict = classification_report(
        all_targets,
        all_preds,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = []
    for cname in class_names:
        c_stats = report_dict.get(cname, {})
        per_class_metrics.append(
            {
                "category": cname,
                "precision": round(float(c_stats.get("precision", 0.0)), 4),
                "recall": round(float(c_stats.get("recall", 0.0)), 4),
                "f1": round(float(c_stats.get("f1-score", 0.0)), 4),
                "support": int(c_stats.get("support", 0)),
            }
        )

    mean_infer_ms = round((total_infer_sec / max(1, total_samples)) * 1000.0, 2)

    save_training_plots(training_history, cm, class_names, output_dir=metrics_path.parent)

    payload = {
        "architecture": architecture,
        "model_version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": dataset_summary,
        "overall_metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec_macro, 4),
            "recall": round(rec_macro, 4),
            "f1_score": round(f1_macro, 4),
        },
        "mean_inference_time_ms": mean_infer_ms,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_metrics,
        "training_history": training_history,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
