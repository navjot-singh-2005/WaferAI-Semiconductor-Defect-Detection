import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import (
    ARTIFACTS_DIR,
    CHECKPOINT_PATH,
    CLASS_NAMES,
    INPUT_IMAGE_SIZE,
    TRAINING_HISTORY_PATH,
)
from app.models.classifier import SUPPORTED_ARCHITECTURES, build_wafer_model
from training.dataset import (
    WaferImageDataset,
    build_imbalance_handlers,
    get_eval_transforms,
    get_train_transforms,
    inspect_and_collect_image_dataset,
)
from training.evaluate import evaluate_model


def train_pipeline(
    data_dir: Path,
    architecture: str = "mobilenet_v3_large",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    patience: int = 5,
    image_size: int = INPUT_IMAGE_SIZE,
    model_version: str = "1.0.0",
    inspect_only: bool = False,
) -> None:
    print(f"[WaferAI] Inspecting dataset at: {data_dir}")
    splits, dataset_summary = inspect_and_collect_image_dataset(data_dir)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "dataset_inspection.json").write_text(
        json.dumps(dataset_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(dataset_summary, indent=2))

    if inspect_only:
        print("[WaferAI] Inspection complete (--inspect-only enabled).")
        return

    train_samples = splits["train"]
    val_samples = splits["val"]
    test_samples = splits["test"]

    if not train_samples or not val_samples:
        raise RuntimeError("Dataset split resulted in empty train or validation set.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WaferAI] Training architecture={architecture} on device={device.type.upper()}")

    train_ds = WaferImageDataset(train_samples, get_train_transforms(image_size))
    val_ds = WaferImageDataset(val_samples, get_eval_transforms(image_size))
    test_ds = WaferImageDataset(test_samples, get_eval_transforms(image_size))

    sampler, class_weights = build_imbalance_handlers(train_samples, len(CLASS_NAMES))

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_wafer_model(
        architecture=architecture,
        num_classes=len(CLASS_NAMES),
        pretrained=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += int((preds == labels).sum().item())
            train_total += images.size(0)

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.inference_mode():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss_sum += float(loss.item()) * images.size(0)
                preds = torch.argmax(logits, dim=1)
                val_correct += int((preds == labels).sum().item())
                val_total += images.size(0)

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "lr": float(current_lr),
            }
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": architecture,
                    "model_version": model_version,
                    "class_names": CLASS_NAMES,
                    "input_size": image_size,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "model_state_dict": model.state_dict(),
                },
                CHECKPOINT_PATH,
            )
            print(f"  -> Saved new best checkpoint to {CHECKPOINT_PATH}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[WaferAI] Early stopping triggered after {epoch} epochs.")
                break

    TRAINING_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best checkpoint and run full test evaluation
    best_ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    metrics = evaluate_model(
        model=model,
        loader=test_loader,
        device=device,
        architecture=architecture,
        model_version=model_version,
        dataset_summary=dataset_summary,
        training_history=history,
    )
    print("[WaferAI] Test Evaluation Complete:")
    print(json.dumps(metrics["overall_metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WaferAI defect classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to wafer dataset")
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v3_large",
        choices=list(SUPPORTED_ARCHITECTURES),
        help="Backbone architecture (resnet50, efficientnet_b0, mobilenet_v3_large)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--inspect-only", action="store_true")

    args = parser.parse_args()
    train_pipeline(
        data_dir=args.data_dir,
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        model_version=args.version,
        inspect_only=args.inspect_only,
    )
