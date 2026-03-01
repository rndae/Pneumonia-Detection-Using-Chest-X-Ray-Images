from pathlib import Path
from typing import Optional, Tuple, List, Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


def _collate_fn(batch: List[Tuple[torch.Tensor, int, Path]]) -> Tuple[torch.Tensor, torch.Tensor, List[Path]]:
    tensors = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    paths = [b[2] for b in batch]
    return tensors, labels, paths


class ChestXRayDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        image_size: int = 224,
        train: bool = False,
        strong_aug: bool = True,
    ) -> None:
        self.root = Path(root) / split
        self.split = split
        self.train = train
        self.strong_aug = strong_aug
        self.classes = ["NORMAL", "PNEUMONIA"]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples: list[Tuple[Path, int]] = []
        for class_name in self.classes:
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for path in sorted(class_dir.glob("*.jpeg")):
                self.samples.append((path, self.class_to_idx[class_name]))
            for path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((path, self.class_to_idx[class_name]))

        self.transform = self._build_transform(image_size)

    def _build_transform(self, image_size: int):
        if self.train:
            if self.strong_aug:
                return transforms.Compose([
                    transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(20),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                    transforms.ColorJitter(brightness=0.25, contrast=0.25),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
                ])
            return transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Path]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, label, path


def validate_data_root(data_root: Path) -> None:
    data_root = Path(data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Data root not found: {data_root}\n"
            "Download from https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia "
            "and extract so that data_root contains train/, val/, test/ with NORMAL/ and PNEUMONIA/ subfolders."
        )
    for split in ("train", "val", "test"):
        split_dir = data_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Split folder missing: {split_dir}\nExpected structure: data_root/{split}/NORMAL/, data_root/{split}/PNEUMONIA/"
            )
        for cls in ("NORMAL", "PNEUMONIA"):
            cls_dir = split_dir / cls
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Class folder missing: {cls_dir}")
            n = len(list(cls_dir.glob("*.jpeg"))) + len(list(cls_dir.glob("*.jpg")))
            if n == 0:
                raise FileNotFoundError(f"No .jpeg/.jpg images in {cls_dir}")


def get_dataloaders(
    data_root: Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    strong_aug: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    validate_data_root(data_root)
    train_ds = ChestXRayDataset(data_root, "train", image_size, train=True, strong_aug=strong_aug)
    val_ds = ChestXRayDataset(data_root, "val", image_size, train=False)
    test_ds = ChestXRayDataset(data_root, "test", image_size, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_fn,
    )
    return train_loader, val_loader, test_loader
