import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import CLASS_NAMES, INPUT_IMAGE_SIZE
from app.services.preprocessing import IMAGENET_MEAN, IMAGENET_STD

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Map common dataset label variants (e.g. WM-811K) to canonical WaferAI classes
LABEL_ALIASES: Dict[str, str] = {
    "center": "Center",
    "donut": "Donut",
    "edge-ring": "Edge-Ring",
    "edge_ring": "Edge-Ring",
    "edgering": "Edge-Ring",
    "edge-loc": "Edge-Loc",
    "edge_loc": "Edge-Loc",
    "edgeloc": "Edge-Loc",
    "loc": "Loc",
    "scratch": "Scratch",
    "random": "Random",
    "near-full": "Near-Full",
    "near_full": "Near-Full",
    "nearfull": "Near-Full",
    "normal": "None",
    "none": "None",
}


def normalize_label(raw_label: str) -> Optional[str]:
    key = raw_label.strip().lower()
    return LABEL_ALIASES.get(key)


def inspect_and_collect_image_dataset(data_dir: Path) -> Tuple[
    Dict[str, List[Tuple[Path, int]]],
    Dict[str, object],
]:
    """
    Adapts automatically to either:
      1) Pre-split folders: data_dir/train/<Class>/* and data_dir/test/<Class>/* (+ optional val/)
      2) Unsplit class folders: data_dir/<Class>/* (stratified 70/15/15 split)
    Validates every image file, detects corrupted images, dimensions, formats, and class distribution.
    """
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    subdirs = {p.name.lower(): p for p in data_dir.iterdir() if p.is_dir()}

    has_train = "train" in subdirs
    has_test = "test" in subdirs
    has_val = "val" in subdirs or "valid" in subdirs

    formats_counter: Counter = Counter()
    dimensions_counter: Counter = Counter()
    corrupted_files: List[str] = []
    unmapped_dirs: List[str] = []

    def scan_class_root(root: Path) -> List[Tuple[Path, int]]:
        collected: List[Tuple[Path, int]] = []
        for cls_dir in sorted(root.iterdir()):
            if not cls_dir.is_dir():
                continue
            canonical = normalize_label(cls_dir.name)
            if canonical is None or canonical not in class_to_idx:
                unmapped_dirs.append(str(cls_dir.name))
                continue
            label_idx = class_to_idx[canonical]
            for file_path in cls_dir.rglob("*"):
                if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    with Image.open(file_path) as img2:
                        fmt = img2.format or file_path.suffix.upper().lstrip(".")
                        dims = f"{img2.width}x{img2.height}"
                        formats_counter[fmt] += 1
                        dimensions_counter[dims] += 1
                    collected.append((file_path, label_idx))
                except (UnidentifiedImageError, OSError, ValueError):
                    corrupted_files.append(str(file_path))
        return collected

    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    if has_train:
        layout = "pre_split"
        train_all = scan_class_root(subdirs["train"])
        if has_val:
            val_dir = subdirs.get("val") or subdirs.get("valid")
            splits["val"] = scan_class_root(val_dir)  # type: ignore[arg-type]
            splits["train"] = train_all
        else:
            if len(train_all) >= 20:
                labels = [y for _, y in train_all]
                tr, vl = train_test_split(
                    train_all, test_size=0.15, stratify=labels, random_state=42
                )
                splits["train"] = tr
                splits["val"] = vl
            else:
                splits["train"] = train_all
                splits["val"] = train_all

        if has_test:
            splits["test"] = scan_class_root(subdirs["test"])
        else:
            splits["test"] = splits["val"]
    else:
        layout = "single_root_stratified"
        all_samples = scan_class_root(data_dir)
        if not all_samples:
            raise RuntimeError(
                f"No valid wafer class images found in {data_dir}. "
                f"Expected subfolders matching {CLASS_NAMES}."
            )
        labels = [y for _, y in all_samples]
        min_count = min(Counter(labels).values()) if labels else 0
        can_stratify_outer = min_count >= 2 and int(len(all_samples) * 0.30) >= len(set(labels))
        tr, temp = train_test_split(
            all_samples,
            test_size=0.30,
            stratify=labels if can_stratify_outer else None,
            random_state=42,
        )
        temp_labels = [y for _, y in temp]
        min_temp = min(Counter(temp_labels).values()) if temp_labels else 0
        can_stratify_inner = min_temp >= 2 and int(len(temp) * 0.50) >= len(set(temp_labels))
        vl, ts = train_test_split(
            temp,
            test_size=0.50,
            stratify=temp_labels if can_stratify_inner else None,
            random_state=42,
        )
        splits["train"] = tr
        splits["val"] = vl
        splits["test"] = ts

    all_valid = splits["train"] + splits["val"] + splits["test"]
    class_counts = {name: 0 for name in CLASS_NAMES}
    for _, idx in all_valid:
        class_counts[CLASS_NAMES[idx]] += 1

    report: Dict[str, object] = {
        "data_dir": str(data_dir),
        "detected_layout": layout,
        "total_valid_images": len(all_valid),
        "corrupted_images_count": len(corrupted_files),
        "corrupted_sample_paths": corrupted_files[:10],
        "unmapped_subfolders": sorted(set(unmapped_dirs)),
        "image_formats": dict(formats_counter),
        "top_dimensions": dict(dimensions_counter.most_common(10)),
        "class_distribution": class_counts,
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    return splits, report


def get_train_transforms(image_size: int = INPUT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = INPUT_IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class WaferImageDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, label


def build_imbalance_handlers(
    train_samples: List[Tuple[Path, int]], num_classes: int = len(CLASS_NAMES)
) -> Tuple[WeightedRandomSampler, torch.Tensor]:
    """
    Creates both a WeightedRandomSampler and inverse-frequency class weights tensor
    to mitigate wafer dataset class imbalance (e.g. Normal vs Near-Full).
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, y in train_samples:
        counts[y] += 1.0

    safe_counts = np.maximum(counts, 1.0)
    class_weights = np.sum(safe_counts) / (num_classes * safe_counts)
    class_weights = class_weights / np.mean(class_weights)

    sample_weights = [float(class_weights[y]) for _, y in train_samples]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler, torch.tensor(class_weights, dtype=torch.float32)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a wafer defect image dataset.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root dataset folder")
    args = parser.parse_args()

    _, summary = inspect_and_collect_image_dataset(args.data_dir)
    print(json.dumps(summary, indent=2))
