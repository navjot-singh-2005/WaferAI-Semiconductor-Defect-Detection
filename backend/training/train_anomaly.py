import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import (
    ANOMALY_CHECKPOINT_PATH,
    ANOMALY_INFO_PATH,
    INPUT_IMAGE_SIZE,
)
from app.models.anomaly import ANOMALY_BACKBONES, PatchCoreFeatureExtractor
from training.dataset import IMAGE_EXTENSIONS, get_eval_transforms


class NormalWaferDataset(Dataset):
    def __init__(self, paths: List[Path], image_size: int = 224) -> None:
        self.paths = paths
        self.transform = get_eval_transforms(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def collect_normal_wafer_images(data_dir: Path) -> Tuple[List[Path], dict]:
    """
    Finds normal wafer images under data_dir/Normal, data_dir/train/Normal,
    data_dir/none, or directly inside data_dir if flat.
    """
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Normal wafer directory not found: {data_dir}")

    candidates = [
        data_dir / "train" / "Normal",
        data_dir / "train" / "none",
        data_dir / "Normal",
        data_dir / "normal",
        data_dir / "none",
        data_dir,
    ]

    search_root = None
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            imgs = [p for p in cand.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if imgs:
                search_root = cand
                break

    if search_root is None:
        raise RuntimeError(
            f"No normal wafer images found in {data_dir}. "
            "Place normal images in <data_dir>/Normal/ or <data_dir>/train/Normal/."
        )

    valid_paths: List[Path] = []
    corrupted = 0
    for p in sorted(search_root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(p) as img:
                img.verify()
            valid_paths.append(p)
        except (UnidentifiedImageError, OSError, ValueError):
            corrupted += 1

    if len(valid_paths) < 5:
        raise RuntimeError(
            f"At least 5 valid normal wafer images are required for PatchCore training & calibration (found {len(valid_paths)})."
        )

    return valid_paths, {
        "source_dir": str(search_root),
        "valid_normal_images": len(valid_paths),
        "corrupted_images": corrupted,
    }


def greedy_coreset_subsample(
    features: torch.Tensor, max_samples: int, seed: int = 42
) -> torch.Tensor:
    """
    Greedy k-center coreset subsampling on L2-normalized patch features.
    """
    n = features.shape[0]
    if n <= max_samples:
        return features

    rng = np.random.default_rng(seed)
    # Pre-sample candidate pool if massive to keep CPU coreset selection fast
    if n > max_samples * 8:
        perm = rng.choice(n, size=max_samples * 8, replace=False)
        features = features[torch.from_numpy(perm).long()]
        n = features.shape[0]

    selected_indices = [int(rng.integers(0, n))]
    min_dists = torch.cdist(features, features[selected_indices[0] : selected_indices[0] + 1]).squeeze(1)

    for _ in range(1, max_samples):
        next_idx = int(torch.argmax(min_dists).item())
        selected_indices.append(next_idx)
        new_dists = torch.cdist(features, features[next_idx : next_idx + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, new_dists)

    return features[selected_indices].contiguous()


def train_patchcore(
    data_dir: Path,
    backbone: str = "resnet18",
    max_bank_size: int = 2048,
    batch_size: int = 16,
    image_size: int = 224,
    model_version: str = "patchcore-1.0.0",
    checkpoint_path: Path = ANOMALY_CHECKPOINT_PATH,
    info_path: Path = ANOMALY_INFO_PATH,
    pretrained: bool = True,
) -> dict:
    paths, summary = collect_normal_wafer_images(data_dir)
    train_paths, val_paths = train_test_split(paths, test_size=0.20, random_state=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WaferAI-PatchCore] Training {backbone} on {len(train_paths)} normal wafers ({device.type.upper()})")

    extractor = PatchCoreFeatureExtractor(backbone=backbone, pretrained=pretrained).to(device)
    extractor.eval()

    train_loader = DataLoader(NormalWaferDataset(train_paths, image_size), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(NormalWaferDataset(val_paths, image_size), batch_size=batch_size, shuffle=False)

    patch_batches: List[torch.Tensor] = []
    grid_size = (28, 28)

    with torch.inference_mode():
        for batch in train_loader:
            patches, grid_size = extractor.forward_patches(batch.to(device))
            patch_batches.append(patches.reshape(-1, patches.shape[-1]).cpu())

    all_patches = torch.cat(patch_batches, dim=0)
    memory_bank = greedy_coreset_subsample(all_patches, max_samples=max_bank_size)
    memory_bank_dev = memory_bank.to(device)

    # Calibrate threshold using held-out normal validation wafers
    val_scores: List[float] = []
    with torch.inference_mode():
        for batch in val_loader:
            patches, (hg, wg) = extractor.forward_patches(batch.to(device))
            for i in range(patches.shape[0]):
                dists = torch.cdist(patches[i], memory_bank_dev, p=2)
                min_d, _ = torch.min(dists, dim=1)
                sorted_d, _ = torch.sort(min_d, descending=True)
                top_k = max(1, int(sorted_d.numel() * 0.02))
                val_scores.append(float(torch.mean(sorted_d[:top_k]).item()))

    extractor.remove_hooks()

    val_arr = np.array(val_scores, dtype=np.float64)
    normal_mean = float(np.mean(val_arr))
    normal_std = float(np.std(val_arr))
    normal_p95 = float(np.percentile(val_arr, 95))
    normal_p99 = float(np.percentile(val_arr, 99))
    calibrated_threshold = max(normal_p99, normal_mean + 3.0 * normal_std)

    trained_at = datetime.now(timezone.utc).isoformat()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": backbone,
            "model_version": model_version,
            "input_size": image_size,
            "feature_grid": list(grid_size),
            "memory_bank": memory_bank.cpu(),
            "backbone_state_dict": extractor.net.state_dict(),
            "normal_mean": normal_mean,
            "normal_std": normal_std,
            "normal_p95": normal_p95,
            "normal_p99": normal_p99,
            "calibrated_threshold": calibrated_threshold,
            "training_samples_count": len(train_paths),
            "validation_samples_count": len(val_paths),
            "trained_at": trained_at,
        },
        checkpoint_path,
    )

    info = {
        "architecture": f"PatchCore-{backbone}",
        "backbone": backbone,
        "model_version": model_version,
        "trained_at": trained_at,
        "input_dimensions": [3, image_size, image_size],
        "feature_grid": list(grid_size),
        "memory_bank_size": int(memory_bank.shape[0]),
        "feature_dim": int(memory_bank.shape[1]),
        "dataset_summary": summary,
        "calibration": {
            "train_normal_count": len(train_paths),
            "val_normal_count": len(val_paths),
            "normal_mean": round(normal_mean, 6),
            "normal_std": round(normal_std, 6),
            "normal_p95": round(normal_p95, 6),
            "normal_p99": round(normal_p99, 6),
            "calibrated_threshold": round(calibrated_threshold, 6),
        },
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[WaferAI-PatchCore] Saved memory bank ({memory_bank.shape}) -> {checkpoint_path}")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PatchCore normal-wafer anomaly detector.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with Normal wafer images")
    parser.add_argument("--arch", type=str, default="resnet18", choices=list(ANOMALY_BACKBONES))
    parser.add_argument("--max-bank-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--version", type=str, default="patchcore-1.0.0")
    args = parser.parse_args()

    train_patchcore(
        data_dir=args.data_dir,
        backbone=args.arch,
        max_bank_size=args.max_bank_size,
        batch_size=args.batch_size,
        model_version=args.version,
    )
